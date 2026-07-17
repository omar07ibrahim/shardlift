"""Crash-consistent, torch-free checkpoint publication for one local store.

The writer owns the compare-and-swap fence, derives the next generation while
holding the exclusive cooperating-writer lock, constructs the authoritative
commit record, and does not treat ``LATEST`` as authority.  Immutable records
use no-replace installation; the pointer alone uses atomic replacement.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from enum import StrEnum
from types import TracebackType
from typing import Final, Never

from shardlift.checkpoint_authority import (
    MAX_AUTHORITY_GENERATIONS,
    CheckpointCandidate,
    CheckpointCorruptionError,
    CheckpointExpectations,
    EmptyAuthority,
    MissingCheckpoint,
    PointerStatus,
    RecoveryResult,
    RollbackAnchors,
    SelectedAuthority,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
    validate_recovery_inputs,
    verify_manifest,
)
from shardlift.checkpoint_faults import (
    CheckpointBarrier,
    CheckpointFaultEmitter,
    CheckpointFaultError,
    CheckpointFaultOperationError,
    FaultCallback,
)
from shardlift.checkpoint_fs import (
    CheckpointLifecycleError,
    CheckpointOperationError,
    PinnedCheckpointRoot,
)
from shardlift.checkpoint_schema import (
    MAX_SCHEMA_INTEGER,
    CheckpointCommit,
    CheckpointManifest,
    CheckpointSchemaError,
    CommitLocator,
    LatestPointer,
    ManifestLocator,
    ObjectLocator,
    TensorObject,
    commit_sha256,
    decode_manifest,
    decode_object_frame,
    encode_commit,
    encode_latest,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
    object_sha256,
)
from shardlift.checkpoint_store import (
    CheckpointScanLimits,
    _CheckpointInventory,
    _LockedLayout,
    _read_latest_after_authority_with_count,
    _read_latest_for_repair_with_count,
    _scan_installed_with_inventory,
    _snapshot_limits,
    _WireBudget,
)
from shardlift.checkpoint_write_io import (
    close_descriptor,
    create_private_directory,
    create_regular_file,
    ensure_managed_directory,
    exact_regular_exists,
    fsync_descriptor,
    install_immutable,
    remove_owned_directory,
    replace_relative,
    unlink_regular,
    write_all,
)

MAX_NONCE_ATTEMPTS: Final = 8

_LOWER_HEX: Final = frozenset("0123456789abcdef")
_WRITER_CONSTRUCTION_TOKEN: Final = object()


class CheckpointWriterError(RuntimeError):
    """Base class for checkpoint publication failures."""


class CheckpointWriteValidationError(CheckpointWriterError, ValueError):
    """The publication plan cannot extend the verified selected authority."""


class CheckpointFenceMismatch(CheckpointWriterError):
    """The caller's two-parent compare-and-swap fence is stale or malformed."""


class CheckpointCapacityExceeded(CheckpointWriterError):
    """One more transaction would exceed a caller-selected recovery bound."""


class PublicationPhase(StrEnum):
    """Monotonic publication phases used to classify failures."""

    INPUT_SNAPSHOTTED = "input_snapshotted"
    EXCLUSIVE_LOCKED = "exclusive_locked"
    AUTHORITY_VERIFIED = "authority_verified"
    FENCE_VERIFIED = "fence_verified"
    STAGING_READY = "staging_ready"
    OBJECTS_INSTALLED = "objects_installed"
    MANIFEST_INSTALLED = "manifest_installed"
    COMMIT_PREPARED = "commit_prepared"
    COMMIT_VISIBLE_UNSYNCED = "commit_visible_unsynced"
    COMMITTED = "committed"
    POINTER_ATTEMPTED = "pointer_attempted"
    DONE = "done"


class LatestWritePhase(StrEnum):
    """The last completed or attempted step of the best-effort pointer write."""

    NOT_STARTED = "not_started"
    TEMP_CREATED = "temp_created"
    MID_WRITE = "mid_write"
    FILE_FSYNCED = "file_fsynced"
    REPLACED = "replaced"
    DIRECTORY_FSYNCED = "directory_fsynced"


class PointerReplacementStatus(StrEnum):
    """What the writer can prove about the final pointer name after a failure."""

    NOT_REPLACED = "not_replaced"
    REPLACED = "replaced"
    UNKNOWN = "unknown"


def _error_number(error: BaseException) -> int | None:
    if isinstance(error, (CheckpointOperationError, CheckpointFaultOperationError)):
        return error.error_number
    if isinstance(error, OSError):
        return error.errno
    return None


class CheckpointPublicationError(CheckpointWriterError):
    """Publication failed before the authoritative commit became visible."""

    def __init__(
        self,
        message: str,
        *,
        phase: PublicationPhase,
        generation: int,
        error_number: int | None,
        cleanup_warning: str | None = None,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.generation = generation
        self.error_number = error_number
        self.head_unchanged = True
        self.cleanup_warning = cleanup_warning


class CommitOutcomeUncertain(CheckpointWriterError):
    """The commit may be visible but its directory fsync was not confirmed."""

    def __init__(
        self,
        *,
        generation: int,
        commit_sha256: str,
        manifest_sha256: str,
        error_number: int | None,
        cleanup_warning: str | None = None,
    ) -> None:
        super().__init__("commit outcome is uncertain; perform fresh recovery before any retry")
        self.generation = generation
        self.commit_sha256 = commit_sha256
        self.manifest_sha256 = manifest_sha256
        self.error_number = error_number
        self.cleanup_warning = cleanup_warning


class CheckpointCommittedError(CheckpointWriterError):
    """The commit is durable, but a non-pointer protocol step failed afterward."""

    def __init__(
        self,
        *,
        generation: int,
        commit_sha256: str,
        manifest_sha256: str,
        error_number: int | None,
        cleanup_warning: str | None = None,
    ) -> None:
        super().__init__("checkpoint is committed; do not retry with the previous parent fence")
        self.generation = generation
        self.commit_sha256 = commit_sha256
        self.manifest_sha256 = manifest_sha256
        self.error_number = error_number
        self.cleanup_warning = cleanup_warning


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpectedParent:
    """The caller's independent two-digest compare-and-swap fence."""

    commit_sha256: str | None
    manifest_sha256: str | None

    def __post_init__(self) -> None:
        if type(self) is not ExpectedParent:
            raise CheckpointWriteValidationError("expected parent must be exact ExpectedParent")
        if (self.commit_sha256 is None) != (self.manifest_sha256 is None):
            raise CheckpointWriteValidationError(
                "expected parent commit and manifest must both be null or both be digests"
            )
        for name, value in (
            ("commit_sha256", self.commit_sha256),
            ("manifest_sha256", self.manifest_sha256),
        ):
            if value is not None and (
                type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX
            ):
                raise CheckpointWriteValidationError(
                    f"expected parent {name} must be a lowercase SHA-256 digest"
                )


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointWritePlan:
    """Generation-bound manifest and objects; the authoritative commit is writer-owned."""

    manifest: CheckpointManifest
    objects: tuple[TensorObject, ...]

    def __post_init__(self) -> None:
        if type(self) is not CheckpointWritePlan:
            raise CheckpointWriteValidationError("write plan must be exact CheckpointWritePlan")
        if type(self.manifest) is not CheckpointManifest:
            raise CheckpointWriteValidationError("write plan manifest has an invalid type")
        if type(self.objects) is not tuple or not all(
            type(item) is TensorObject for item in self.objects
        ):
            raise CheckpointWriteValidationError(
                "write plan objects must be an immutable tuple of exact TensorObjects"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class PointerUpdateWarning:
    """Structured evidence that authority committed but LATEST did not fully finish."""

    phase: LatestWritePhase
    error_type: str
    error_number: int | None
    replacement_status: PointerReplacementStatus

    def __post_init__(self) -> None:
        if type(self) is not PointerUpdateWarning:
            raise CheckpointWriteValidationError("pointer warning has an invalid type")
        if type(self.phase) is not LatestWritePhase:
            raise CheckpointWriteValidationError("pointer warning phase is invalid")
        if type(self.error_type) is not str or not self.error_type:
            raise CheckpointWriteValidationError("pointer warning error type is invalid")
        if self.error_number is not None and (
            type(self.error_number) is not int or self.error_number <= 0
        ):
            raise CheckpointWriteValidationError("pointer warning errno is invalid")
        if type(self.replacement_status) is not PointerReplacementStatus:
            raise CheckpointWriteValidationError("pointer warning replacement status is invalid")


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointPublishResult:
    """A verified new head plus non-authoritative pointer/cleanup diagnostics."""

    head: VerifiedCheckpointHead
    pointer_warning: PointerUpdateWarning | None
    cleanup_warning: str | None

    def __post_init__(self) -> None:
        if type(self) is not CheckpointPublishResult:
            raise CheckpointWriteValidationError("publish result has an invalid type")
        if type(self.head) is not VerifiedCheckpointHead:
            raise CheckpointWriteValidationError("publish result head is not factory-verified")
        if self.pointer_warning is not None and type(self.pointer_warning) is not (
            PointerUpdateWarning
        ):
            raise CheckpointWriteValidationError("publish pointer warning has an invalid type")
        if self.cleanup_warning is not None and type(self.cleanup_warning) is not str:
            raise CheckpointWriteValidationError("publish cleanup warning has an invalid type")


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointLatestRepairResult:
    """Verified recovery evidence after one explicit LATEST repair attempt."""

    recovery: RecoveryResult
    changed: bool
    pointer_warning: PointerUpdateWarning | None

    def __post_init__(self) -> None:
        if type(self) is not CheckpointLatestRepairResult:
            raise CheckpointWriteValidationError("repair result has an invalid type")
        if type(self.recovery) not in (MissingCheckpoint, VerifiedCheckpointHead):
            raise CheckpointWriteValidationError("repair result is not factory-verified")
        if type(self.changed) is not bool:
            raise CheckpointWriteValidationError("repair changed flag must be an exact boolean")
        if self.pointer_warning is not None and type(self.pointer_warning) is not (
            PointerUpdateWarning
        ):
            raise CheckpointWriteValidationError("repair pointer warning has an invalid type")


class CheckpointLatestRepairError(CheckpointWriterError):
    """LATEST could not be repaired into a recoverable diagnostic pointer."""

    def __init__(self, warning: PointerUpdateWarning | None) -> None:
        super().__init__("LATEST repair did not leave a recoverable diagnostic pointer")
        self.warning = warning


@dataclass(frozen=True, slots=True)
class _PlanSnapshot:
    manifest: CheckpointManifest
    objects: tuple[TensorObject, ...]
    manifest_bytes: bytes
    object_bytes: tuple[bytes, ...]


@dataclass(frozen=True, slots=True)
class _PreparedPublication:
    candidate: CheckpointCandidate
    commit_bytes: bytes
    manifest_bytes: bytes
    object_bytes: tuple[bytes, ...]
    latest_bytes: bytes
    commit_locator: CommitLocator
    manifest_locator: ManifestLocator


def _snapshot_plan(
    plan: CheckpointWritePlan,
    expectations: CheckpointExpectations,
) -> _PlanSnapshot:
    if type(plan) is not CheckpointWritePlan:
        raise CheckpointWriteValidationError("write plan must be exact CheckpointWritePlan")
    plan.__post_init__()
    try:
        object_bytes = tuple(encode_object_frame(item) for item in plan.objects)
        objects = tuple(
            decode_object_frame(encoded, expected_sha256=object_sha256(encoded))
            for encoded in object_bytes
        )
        manifest_bytes = encode_manifest(plan.manifest)
        manifest = decode_manifest(
            manifest_bytes,
            model_spec=expectations.model_spec,
            expected_sha256=manifest_sha256(manifest_bytes),
        )
        verify_manifest(manifest, objects, expectations)
    except (AttributeError, CheckpointSchemaError, TypeError, ValueError) as error:
        raise CheckpointWriteValidationError(
            "write plan failed independent canonical snapshot verification"
        ) from error
    return _PlanSnapshot(
        manifest=manifest,
        objects=objects,
        manifest_bytes=manifest_bytes,
        object_bytes=object_bytes,
    )


def _snapshot_expected_parent(value: ExpectedParent) -> ExpectedParent:
    if type(value) is not ExpectedParent:
        raise CheckpointWriteValidationError("expected parent must be exact ExpectedParent")
    value.__post_init__()
    return ExpectedParent(
        commit_sha256=value.commit_sha256,
        manifest_sha256=value.manifest_sha256,
    )


def _nonce() -> str:
    return secrets.token_hex(16)


def _validated_nonce(value: object) -> str:
    if type(value) is not str or len(value) != 32 or not set(value) <= _LOWER_HEX:
        raise CheckpointWriteValidationError("nonce source returned an invalid value")
    return value


def _create_unique_staging(
    layout: _LockedLayout,
    *,
    run_id: str,
    generation: int,
) -> tuple[str, int]:
    for _attempt in range(MAX_NONCE_ATTEMPTS):
        name = f"{run_id}-{generation:020d}-{_validated_nonce(_nonce())}"
        try:
            descriptor = create_private_directory(
                layout.staging_fd,
                name,
                expected_uid=layout.expected_uid,
                root_device=layout.root_device,
                label=f"staging transaction {name}",
            )
        except FileExistsError:
            continue
        return name, descriptor
    raise CheckpointCapacityExceeded("could not allocate a unique staging transaction name")


def _create_unique_latest_temp(layout: _LockedLayout) -> tuple[str, int]:
    for _attempt in range(MAX_NONCE_ATTEMPTS):
        name = f".LATEST-{_validated_nonce(_nonce())}.tmp"
        try:
            descriptor = create_regular_file(
                layout.refs_fd,
                name,
                expected_uid=layout.expected_uid,
                root_device=layout.root_device,
                label=f"refs/{name}",
            )
        except FileExistsError:
            continue
        return name, descriptor
    raise CheckpointCapacityExceeded("could not allocate a unique LATEST temp name")


def _selected_parent(
    authority: EmptyAuthority | SelectedAuthority,
    expected_parent: ExpectedParent,
) -> tuple[int, str | None, str | None]:
    if type(authority) is EmptyAuthority:
        if expected_parent.commit_sha256 is not None:
            raise CheckpointFenceMismatch("genesis requires both expected parents to be null")
        return 0, None, None
    if type(authority) is not SelectedAuthority:
        raise CheckpointWriteValidationError("writer received invalid authority evidence")
    if len(authority.chain) >= MAX_AUTHORITY_GENERATIONS:
        raise CheckpointCapacityExceeded("checkpoint authority reached 65,536 generations")
    head = authority.head
    selected_commit = head.commit_sha256
    selected_manifest = head.verified_manifest.manifest_sha256
    if (
        expected_parent.commit_sha256 != selected_commit
        or expected_parent.manifest_sha256 != selected_manifest
    ):
        raise CheckpointFenceMismatch(
            "expected parent commit and manifest do not match the selected head"
        )
    if head.generation >= MAX_SCHEMA_INTEGER:
        raise CheckpointCapacityExceeded("checkpoint generation cannot advance further")
    return head.generation + 1, selected_commit, selected_manifest


def _prepare_publication(
    plan: _PlanSnapshot,
    *,
    generation: int,
    parent_commit_sha256: str | None,
    parent_manifest_sha256: str | None,
    expectations: CheckpointExpectations,
) -> _PreparedPublication:
    manifest = plan.manifest
    if manifest.generation != generation:
        raise CheckpointWriteValidationError(
            "write plan generation differs from the generation derived under lock"
        )
    if manifest.parent_manifest_sha256 != parent_manifest_sha256:
        raise CheckpointWriteValidationError(
            "write plan manifest does not bind the selected parent manifest"
        )
    commit = CheckpointCommit(
        run_id=expectations.run_id,
        generation=generation,
        parent_commit_sha256=parent_commit_sha256,
        parent_manifest_sha256=parent_manifest_sha256,
        manifest_sha256=manifest_sha256(plan.manifest_bytes),
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    candidate = CheckpointCandidate(
        commit=commit,
        manifest=manifest,
        objects=plan.objects,
    )
    commit_bytes = encode_commit(commit)
    commit_locator = CommitLocator(
        generation=generation,
        commit_sha256=commit_sha256(commit_bytes),
    )
    manifest_locator = ManifestLocator(
        generation=generation,
        manifest_sha256=manifest_sha256(plan.manifest_bytes),
    )
    latest_bytes = encode_latest(
        LatestPointer(
            run_id=expectations.run_id,
            generation=generation,
            commit_sha256=commit_locator.commit_sha256,
            manifest_sha256=manifest_locator.manifest_sha256,
        )
    )
    return _PreparedPublication(
        candidate=candidate,
        commit_bytes=commit_bytes,
        manifest_bytes=plan.manifest_bytes,
        object_bytes=plan.object_bytes,
        latest_bytes=latest_bytes,
        commit_locator=commit_locator,
        manifest_locator=manifest_locator,
    )


def _reserve_capacity(
    inventory: _CheckpointInventory,
    limits: CheckpointScanLimits,
    budget: _WireBudget,
    prepared: _PreparedPublication,
    latest_before: bytes | None,
) -> bool:
    current_object_names = {
        fanout: frozenset(names) for fanout, names in inventory.object_names_by_fanout
    }
    required_names: dict[str, set[str]] = {}
    for encoded in prepared.object_bytes:
        locator = ObjectLocator(object_sha256=object_sha256(encoded))
        required_names.setdefault(locator.fanout, set()).add(locator.object_name)
    new_names = {
        fanout: names - current_object_names.get(fanout, frozenset())
        for fanout, names in required_names.items()
    }
    object_count = sum(len(names) for names in new_names.values())
    manifest_count = int(prepared.manifest_locator.filename not in inventory.manifest_names)
    candidate_bytes = (
        len(prepared.commit_bytes)
        + len(prepared.manifest_bytes)
        + sum(len(item) for item in prepared.object_bytes)
    )
    checks = (
        (
            inventory.commit_entries + 1 <= limits.max_commit_entries,
            "commit entry",
        ),
        (
            inventory.manifest_entries + manifest_count <= limits.max_manifest_entries,
            "manifest entry",
        ),
        (
            inventory.object_entries + object_count <= limits.max_total_object_entries,
            "object entry",
        ),
        (
            inventory.staging_entries + 1 <= limits.max_staging_entries,
            "staging transaction",
        ),
        (
            inventory.staged_entries + 1 <= limits.max_total_staged_entries,
            "aggregate staged entry",
        ),
        (candidate_bytes <= budget.remaining, "content-read byte"),
    )
    for fits, label in checks:
        if not fits:
            raise CheckpointCapacityExceeded(f"publication would exceed the {label} recovery limit")
    current_counts = dict(inventory.object_entries_by_fanout)
    required_fanouts = set(required_names)
    current_fanouts = set(current_counts)
    if len(current_fanouts | required_fanouts) > limits.max_object_fanout_entries:
        raise CheckpointCapacityExceeded(
            "publication would exceed the object fanout recovery limit"
        )
    for fanout, names in new_names.items():
        if current_counts.get(fanout, 0) + len(names) > limits.max_object_entries_per_fanout:
            raise CheckpointCapacityExceeded(
                f"publication would exceed the object fanout {fanout} entry recovery limit"
            )
    previous_latest_bytes = 0 if latest_before is None else len(latest_before)
    return candidate_bytes + len(prepared.latest_bytes) <= budget.remaining + previous_latest_bytes


def _emit_object(
    emitter: CheckpointFaultEmitter,
    barrier: CheckpointBarrier,
    checkpoint_object: TensorObject,
    generation: int,
) -> None:
    emitter.emit(
        barrier,
        generation,
        ordinal=checkpoint_object.header.ordinal,
        object_kind=checkpoint_object.header.object_kind,
    )


def _emit_simple(
    emitter: CheckpointFaultEmitter,
    barrier: CheckpointBarrier,
    generation: int,
) -> None:
    emitter.emit(barrier, generation)


def _write_object(
    layout: _LockedLayout,
    staging_fd: int,
    checkpoint_object: TensorObject,
    encoded: bytes,
    emitter: CheckpointFaultEmitter,
    generation: int,
) -> str:
    locator = ObjectLocator(object_sha256=object_sha256(encoded))
    staged_name = f"object-{locator.object_sha256}.tmp"
    file_fd = create_regular_file(
        staging_fd,
        staged_name,
        expected_uid=layout.expected_uid,
        root_device=layout.root_device,
        label=f"staged object {locator.object_sha256}",
    )
    try:
        write_all(
            file_fd,
            encoded,
            label=f"staged object {locator.object_sha256}",
            after_strict_prefix=lambda: _emit_object(
                emitter,
                CheckpointBarrier.OBJECT_MID_WRITE,
                checkpoint_object,
                generation,
            ),
        )
        fsync_descriptor(file_fd, label=f"staged object {locator.object_sha256}")
        _emit_object(
            emitter,
            CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
            checkpoint_object,
            generation,
        )
    except BaseException:
        close_descriptor(
            file_fd,
            operation=f"aborting staged object {locator.object_sha256}",
            suppress_errors=True,
        )
        raise
    close_descriptor(file_fd, operation=f"writing staged object {locator.object_sha256}")

    fanout_fd = ensure_managed_directory(
        layout.objects_sha256_fd,
        locator.fanout,
        expected_uid=layout.expected_uid,
        root_device=layout.root_device,
    )
    try:
        fsync_descriptor(layout.objects_sha256_fd, label="objects/sha256")
        install_immutable(
            staging_fd,
            staged_name,
            fanout_fd,
            locator.object_name,
            encoded,
            expected_uid=layout.expected_uid,
            root_device=layout.root_device,
            label=f"object {locator.fanout}/{locator.object_name}",
        )
        _emit_object(
            emitter,
            CheckpointBarrier.OBJECT_AFTER_INSTALL,
            checkpoint_object,
            generation,
        )
        fsync_descriptor(fanout_fd, label=f"object fanout {locator.fanout}")
        _emit_object(
            emitter,
            CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
            checkpoint_object,
            generation,
        )
    except BaseException:
        close_descriptor(
            fanout_fd,
            operation=f"aborting object fanout {locator.fanout}",
            suppress_errors=True,
        )
        raise
    close_descriptor(fanout_fd, operation=f"publishing object {locator.object_sha256}")
    return staged_name


def _write_manifest(
    layout: _LockedLayout,
    staging_fd: int,
    prepared: _PreparedPublication,
    emitter: CheckpointFaultEmitter,
) -> str:
    staged_name = f"manifest-{prepared.manifest_locator.manifest_sha256}.json.tmp"
    file_fd = create_regular_file(
        staging_fd,
        staged_name,
        expected_uid=layout.expected_uid,
        root_device=layout.root_device,
        label=f"staged manifest {prepared.manifest_locator.manifest_sha256}",
    )
    try:
        write_all(file_fd, prepared.manifest_bytes, label="staged manifest")
        fsync_descriptor(file_fd, label="staged manifest")
        emitter.emit(
            CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC,
            prepared.candidate.commit.generation,
        )
    except BaseException:
        close_descriptor(
            file_fd,
            operation="aborting staged manifest",
            suppress_errors=True,
        )
        raise
    close_descriptor(file_fd, operation="writing staged manifest")
    fsync_descriptor(staging_fd, label="staging transaction")
    install_immutable(
        staging_fd,
        staged_name,
        layout.manifests_fd,
        prepared.manifest_locator.filename,
        prepared.manifest_bytes,
        expected_uid=layout.expected_uid,
        root_device=layout.root_device,
        label=f"manifest {prepared.manifest_locator.filename}",
    )
    emitter.emit(
        CheckpointBarrier.MANIFEST_AFTER_RENAME,
        prepared.candidate.commit.generation,
    )
    fsync_descriptor(layout.manifests_fd, label="manifests")
    emitter.emit(
        CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
        prepared.candidate.commit.generation,
    )
    return staged_name


def _write_commit_file(
    layout: _LockedLayout,
    staging_fd: int,
    prepared: _PreparedPublication,
    emitter: CheckpointFaultEmitter,
) -> str:
    staged_name = f"commit-{prepared.commit_locator.commit_sha256}.json.tmp"
    file_fd = create_regular_file(
        staging_fd,
        staged_name,
        expected_uid=layout.expected_uid,
        root_device=layout.root_device,
        label=f"staged commit {prepared.commit_locator.commit_sha256}",
    )
    try:
        write_all(
            file_fd,
            prepared.commit_bytes,
            label="staged commit",
            after_strict_prefix=lambda: _emit_simple(
                emitter,
                CheckpointBarrier.COMMIT_MID_WRITE,
                prepared.candidate.commit.generation,
            ),
        )
        fsync_descriptor(file_fd, label="staged commit")
        emitter.emit(
            CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            prepared.candidate.commit.generation,
        )
    except BaseException:
        close_descriptor(
            file_fd,
            operation="aborting staged commit",
            suppress_errors=True,
        )
        raise
    close_descriptor(file_fd, operation="writing staged commit")
    fsync_descriptor(staging_fd, label="staging transaction")
    return staged_name


def _cleanup_staging(
    layout: _LockedLayout,
    staging_name: str,
    staging_fd: int,
    staged_names: set[str],
) -> str | None:
    try:
        for name in tuple(staged_names):
            unlink_regular(
                staging_fd,
                name,
                expected_uid=layout.expected_uid,
                root_device=layout.root_device,
                label=f"staging transaction {staging_name}/{name}",
                missing_ok=True,
            )
        remove_owned_directory(
            layout.staging_fd,
            staging_name,
            staging_fd,
            expected_uid=layout.expected_uid,
            root_device=layout.root_device,
            label=f"staging transaction {staging_name}",
        )
        fsync_descriptor(layout.staging_fd, label="staging")
    except (KeyboardInterrupt, MemoryError, SystemExit):
        raise
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None


def _cleanup_error_warning(error: BaseException) -> str:
    try:
        message = str(error)
    except BaseException:
        message = "<unprintable cleanup failure>"
    return f"{type(error).__name__}: {message}"


def _pointer_warning(
    error: BaseException,
    *,
    phase: LatestWritePhase,
    replacement_status: PointerReplacementStatus,
) -> PointerUpdateWarning:
    return PointerUpdateWarning(
        phase=phase,
        error_type=type(error).__name__,
        error_number=_error_number(error),
        replacement_status=replacement_status,
    )


def _resolve_pointer_warning(
    warning: PointerUpdateWarning | None,
    pointer_status: PointerStatus,
) -> PointerUpdateWarning | None:
    if warning is None or warning.replacement_status is not PointerReplacementStatus.UNKNOWN:
        return warning
    replacement_status = (
        PointerReplacementStatus.REPLACED
        if pointer_status is PointerStatus.CURRENT
        else PointerReplacementStatus.NOT_REPLACED
    )
    return PointerUpdateWarning(
        phase=warning.phase,
        error_type=warning.error_type,
        error_number=warning.error_number,
        replacement_status=replacement_status,
    )


def _attempt_latest(
    layout: _LockedLayout,
    latest_bytes: bytes,
    generation: int,
    emitter: CheckpointFaultEmitter,
    *,
    ref_entries: int,
    limits: CheckpointScanLimits,
    content_capacity_reserved: bool,
) -> PointerUpdateWarning | None:
    if not content_capacity_reserved or ref_entries + 1 > limits.max_ref_entries:
        return PointerUpdateWarning(
            phase=LatestWritePhase.NOT_STARTED,
            error_type="CheckpointCapacityExceeded",
            error_number=None,
            replacement_status=PointerReplacementStatus.NOT_REPLACED,
        )
    phase = LatestWritePhase.NOT_STARTED
    replacement_status = PointerReplacementStatus.NOT_REPLACED
    temp_name: str | None = None
    temp_fd = -1

    def after_strict_prefix() -> None:
        nonlocal phase
        phase = LatestWritePhase.MID_WRITE
        _emit_simple(
            emitter,
            CheckpointBarrier.LATEST_MID_WRITE,
            generation,
        )

    try:
        temp_name, temp_fd = _create_unique_latest_temp(layout)
        phase = LatestWritePhase.TEMP_CREATED
        write_all(
            temp_fd,
            latest_bytes,
            label=f"refs/{temp_name}",
            after_strict_prefix=after_strict_prefix,
        )
        phase = LatestWritePhase.MID_WRITE
        fsync_descriptor(temp_fd, label=f"refs/{temp_name}")
        phase = LatestWritePhase.FILE_FSYNCED
        emitter.emit(
            CheckpointBarrier.LATEST_AFTER_FILE_FSYNC,
            generation,
        )
        descriptor_to_close = temp_fd
        temp_fd = -1
        close_descriptor(descriptor_to_close, operation=f"writing refs/{temp_name}")
        try:
            replace_relative(
                layout.refs_fd,
                temp_name,
                layout.refs_fd,
                "LATEST",
                label="refs/LATEST",
            )
        except BaseException:
            replacement_status = PointerReplacementStatus.UNKNOWN
            raise
        replacement_status = PointerReplacementStatus.REPLACED
        phase = LatestWritePhase.REPLACED
        emitter.emit(
            CheckpointBarrier.LATEST_AFTER_RENAME,
            generation,
        )
        fsync_descriptor(layout.refs_fd, label="refs")
        phase = LatestWritePhase.DIRECTORY_FSYNCED
        emitter.emit(
            CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC,
            generation,
        )
    except CheckpointFaultError:
        if temp_fd >= 0:
            close_descriptor(
                temp_fd,
                operation="aborting LATEST fault event",
                suppress_errors=True,
            )
        raise
    except (KeyboardInterrupt, MemoryError, SystemExit):
        if temp_fd >= 0:
            close_descriptor(
                temp_fd,
                operation="aborting cancelled LATEST update",
                suppress_errors=True,
            )
        raise
    except Exception as error:
        if temp_fd >= 0:
            close_descriptor(
                temp_fd,
                operation="aborting LATEST update",
                suppress_errors=True,
            )
        if temp_name is not None and replacement_status is PointerReplacementStatus.NOT_REPLACED:
            try:
                unlink_regular(
                    layout.refs_fd,
                    temp_name,
                    expected_uid=layout.expected_uid,
                    root_device=layout.root_device,
                    label=f"refs/{temp_name}",
                    missing_ok=True,
                )
            except BaseException:
                pass
        return _pointer_warning(
            error,
            phase=phase,
            replacement_status=replacement_status,
        )
    return None


def _recover_installed(
    layout: _LockedLayout,
    expectations: CheckpointExpectations,
    anchors: RollbackAnchors | None,
    limits: CheckpointScanLimits,
) -> RecoveryResult:
    """Re-read installed evidence while retaining the writer's exclusive lock."""
    budget = _WireBudget(limits.max_total_content_read_bytes)
    candidates, _inventory = _scan_installed_with_inventory(
        layout,
        expectations,
        limits,
        budget,
    )
    authority = select_authority(candidates, expectations, anchors)
    latest, _ref_entries = _read_latest_after_authority_with_count(
        layout,
        limits,
        budget,
    )
    return finalize_recovery(authority, latest)


def _recover_installed_head(
    layout: _LockedLayout,
    expectations: CheckpointExpectations,
    anchors: RollbackAnchors | None,
    limits: CheckpointScanLimits,
) -> VerifiedCheckpointHead:
    result = _recover_installed(layout, expectations, anchors, limits)
    if type(result) is not VerifiedCheckpointHead:
        raise CheckpointWriteValidationError(
            "installed publication did not recover as a verified checkpoint head"
        )
    return result


class CheckpointWriter:
    """Owned pinned root for serialized transactional checkpoint mutations."""

    __slots__ = ("_closed", "_pid", "_root")

    def __init__(
        self,
        root: PinnedCheckpointRoot,
        *,
        _factory_token: object | None = None,
    ) -> None:
        if _factory_token is not _WRITER_CONSTRUCTION_TOKEN:
            raise CheckpointLifecycleError(
                "checkpoint writers must be created by CheckpointWriter.open"
            )
        if type(root) is not PinnedCheckpointRoot:
            raise CheckpointLifecycleError(
                "checkpoint writer root must be exact PinnedCheckpointRoot"
            )
        self._root = root
        self._pid = os.getpid()
        self._closed = False

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> CheckpointWriter:
        """Pin one already-initialized checkpoint root without mutating it."""
        if cls is not CheckpointWriter:
            raise CheckpointLifecycleError("CheckpointWriter.open does not permit subclasses")
        root = PinnedCheckpointRoot(path)
        try:
            root.validate_initialized()
            return cls(root, _factory_token=_WRITER_CONSTRUCTION_TOKEN)
        except BaseException:
            try:
                root.close()
            except BaseException:
                pass
            raise

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_live(self) -> None:
        if self._closed:
            raise CheckpointLifecycleError("checkpoint writer is closed")
        if os.getpid() != self._pid:
            raise CheckpointLifecycleError("checkpoint writer cannot be reused after fork")
        self._root.fileno()

    def repair_latest(
        self,
        expectations: CheckpointExpectations,
        *,
        limits: CheckpointScanLimits,
        anchors: RollbackAnchors | None = None,
        lock_timeout_seconds: float = 10.0,
        fault_callback: FaultCallback | None = None,
    ) -> CheckpointLatestRepairResult:
        """Repair only the non-authoritative LATEST hint after full verification."""
        self._require_live()
        recovery_inputs = validate_recovery_inputs(expectations, anchors)
        selected_expectations = recovery_inputs.expectations
        selected_anchors = recovery_inputs.anchors
        selected_limits = _snapshot_limits(limits)
        emitter = CheckpointFaultEmitter(fault_callback)

        with self._root.acquire_lock(
            "exclusive",
            timeout_seconds=lock_timeout_seconds,
        ) as lock:
            with _LockedLayout(lock) as layout:
                budget = _WireBudget(selected_limits.max_total_content_read_bytes)
                candidates, _inventory = _scan_installed_with_inventory(
                    layout,
                    selected_expectations,
                    selected_limits,
                    budget,
                )
                authority = select_authority(
                    candidates,
                    selected_expectations,
                    selected_anchors,
                )
                latest_before, latest_present, ref_entries = _read_latest_for_repair_with_count(
                    layout,
                    selected_limits,
                    budget,
                )

                if type(authority) is EmptyAuthority:
                    if not latest_present:
                        recovery = finalize_recovery(authority, None)
                        return CheckpointLatestRepairResult(
                            recovery=recovery,
                            changed=False,
                            pointer_warning=None,
                        )
                    unlink_regular(
                        layout.refs_fd,
                        "LATEST",
                        expected_uid=layout.expected_uid,
                        root_device=layout.root_device,
                        label="refs/LATEST",
                        missing_ok=True,
                    )
                    fsync_descriptor(layout.refs_fd, label="refs")
                    recovery = _recover_installed(
                        layout,
                        selected_expectations,
                        selected_anchors,
                        selected_limits,
                    )
                    return CheckpointLatestRepairResult(
                        recovery=recovery,
                        changed=True,
                        pointer_warning=None,
                    )

                if type(authority) is not SelectedAuthority:
                    raise CheckpointCorruptionError(
                        "LATEST repair requires factory-selected authority"
                    )
                selected_head = authority.head
                latest_bytes = encode_latest(
                    LatestPointer(
                        run_id=selected_head.commit.run_id,
                        generation=selected_head.generation,
                        commit_sha256=selected_head.commit_sha256,
                        manifest_sha256=(selected_head.verified_manifest.manifest_sha256),
                    )
                )
                try:
                    recovery_before = finalize_recovery(authority, latest_before)
                except CheckpointCorruptionError:
                    recovery_before = None
                if (
                    type(recovery_before) is VerifiedCheckpointHead
                    and recovery_before.pointer_status is PointerStatus.CURRENT
                ):
                    return CheckpointLatestRepairResult(
                        recovery=recovery_before,
                        changed=False,
                        pointer_warning=None,
                    )

                previous_latest_bytes = 0 if latest_before is None else len(latest_before)
                content_capacity_reserved = (
                    len(latest_bytes) <= budget.remaining + previous_latest_bytes
                )
                pointer_warning = _attempt_latest(
                    layout,
                    latest_bytes,
                    selected_head.generation,
                    emitter,
                    ref_entries=ref_entries,
                    limits=selected_limits,
                    content_capacity_reserved=content_capacity_reserved,
                )
                try:
                    recovery = _recover_installed(
                        layout,
                        selected_expectations,
                        selected_anchors,
                        selected_limits,
                    )
                except CheckpointCorruptionError as error:
                    raise CheckpointLatestRepairError(pointer_warning) from error
                if type(recovery) is not VerifiedCheckpointHead:
                    raise CheckpointLatestRepairError(pointer_warning)
                pointer_warning = _resolve_pointer_warning(
                    pointer_warning,
                    recovery.pointer_status,
                )
                if pointer_warning is None and recovery.pointer_status is not PointerStatus.CURRENT:
                    raise CheckpointLatestRepairError(None)
                changed = (
                    latest_before != latest_bytes
                    and recovery.pointer_status is PointerStatus.CURRENT
                )
                return CheckpointLatestRepairResult(
                    recovery=recovery,
                    changed=changed,
                    pointer_warning=pointer_warning,
                )

    def publish(
        self,
        plan: CheckpointWritePlan,
        expectations: CheckpointExpectations,
        *,
        expected_parent: ExpectedParent,
        limits: CheckpointScanLimits,
        anchors: RollbackAnchors | None = None,
        lock_timeout_seconds: float = 10.0,
        fault_callback: FaultCallback | None = None,
    ) -> CheckpointPublishResult:
        """Publish one verified next generation under an exclusive two-parent fence."""
        self._require_live()
        recovery_inputs = validate_recovery_inputs(expectations, anchors)
        selected_expectations = recovery_inputs.expectations
        selected_anchors = recovery_inputs.anchors
        selected_limits = _snapshot_limits(limits)
        selected_parent = _snapshot_expected_parent(expected_parent)
        selected_plan = _snapshot_plan(plan, selected_expectations)
        emitter = CheckpointFaultEmitter(fault_callback)
        published_result: CheckpointPublishResult | None = None
        published_prepared: _PreparedPublication | None = None
        try:
            with self._root.acquire_lock(
                "exclusive",
                timeout_seconds=lock_timeout_seconds,
            ) as lock:
                with _LockedLayout(lock) as layout:
                    budget = _WireBudget(selected_limits.max_total_content_read_bytes)
                    candidates, inventory = _scan_installed_with_inventory(
                        layout,
                        selected_expectations,
                        selected_limits,
                        budget,
                    )
                    authority = select_authority(
                        candidates,
                        selected_expectations,
                        selected_anchors,
                    )
                    latest_before, ref_entries = _read_latest_after_authority_with_count(
                        layout,
                        selected_limits,
                        budget,
                    )
                    # Ordinary publication refuses corrupt pointer content before mutation.
                    finalize_recovery(authority, latest_before)
                    generation, parent_commit, parent_manifest = _selected_parent(
                        authority,
                        selected_parent,
                    )
                    prepared = _prepare_publication(
                        selected_plan,
                        generation=generation,
                        parent_commit_sha256=parent_commit,
                        parent_manifest_sha256=parent_manifest,
                        expectations=selected_expectations,
                    )
                    extended_authority = select_authority(
                        (*candidates, prepared.candidate),
                        selected_expectations,
                        selected_anchors,
                    )
                    if type(extended_authority) is not SelectedAuthority:
                        raise CheckpointWriteValidationError(
                            "publication candidate did not form a selected authority"
                        )
                    pointer_content_capacity_reserved = _reserve_capacity(
                        inventory,
                        selected_limits,
                        budget,
                        prepared,
                        latest_before,
                    )
                    published_prepared = prepared
                    published_result = self._publish_locked(
                        layout,
                        prepared,
                        expectations=selected_expectations,
                        anchors=selected_anchors,
                        ref_entries=ref_entries,
                        limits=selected_limits,
                        pointer_content_capacity_reserved=(pointer_content_capacity_reserved),
                        emitter=emitter,
                    )
        except BaseException as error:
            if published_result is not None and published_prepared is not None:
                raise CheckpointCommittedError(
                    generation=published_prepared.candidate.commit.generation,
                    commit_sha256=published_prepared.commit_locator.commit_sha256,
                    manifest_sha256=(published_prepared.manifest_locator.manifest_sha256),
                    error_number=_error_number(error),
                    cleanup_warning=published_result.cleanup_warning,
                ) from error
            raise
        if published_result is None:
            raise CheckpointWriteValidationError("publication completed without a committed result")
        return published_result

    @staticmethod
    def _publish_locked(
        layout: _LockedLayout,
        prepared: _PreparedPublication,
        *,
        expectations: CheckpointExpectations,
        anchors: RollbackAnchors | None,
        ref_entries: int,
        limits: CheckpointScanLimits,
        pointer_content_capacity_reserved: bool,
        emitter: CheckpointFaultEmitter,
    ) -> CheckpointPublishResult:
        phase = PublicationPhase.FENCE_VERIFIED
        commit_visible = False
        committed = False
        staging_name = ""
        staging_fd = -1
        staged_names: set[str] = set()
        cleanup_warning: str | None = None
        cleanup_started = False
        writer_pid = os.getpid()
        try:
            staging_name, staging_fd = _create_unique_staging(
                layout,
                run_id=prepared.candidate.commit.run_id,
                generation=prepared.candidate.commit.generation,
            )
            fsync_descriptor(layout.staging_fd, label="staging")
            phase = PublicationPhase.STAGING_READY
            emitter.emit(
                CheckpointBarrier.STAGING_CREATED,
                prepared.candidate.commit.generation,
            )
            for checkpoint_object, encoded in zip(
                prepared.candidate.objects,
                prepared.object_bytes,
                strict=True,
            ):
                staged_names.add(f"object-{object_sha256(encoded)}.tmp")
                _write_object(
                    layout,
                    staging_fd,
                    checkpoint_object,
                    encoded,
                    emitter,
                    prepared.candidate.commit.generation,
                )
                staged_names.discard(f"object-{object_sha256(encoded)}.tmp")
            phase = PublicationPhase.OBJECTS_INSTALLED

            manifest_staged = f"manifest-{prepared.manifest_locator.manifest_sha256}.json.tmp"
            staged_names.add(manifest_staged)
            _write_manifest(layout, staging_fd, prepared, emitter)
            staged_names.discard(manifest_staged)
            phase = PublicationPhase.MANIFEST_INSTALLED

            commit_staged = f"commit-{prepared.commit_locator.commit_sha256}.json.tmp"
            staged_names.add(commit_staged)
            _write_commit_file(layout, staging_fd, prepared, emitter)
            phase = PublicationPhase.COMMIT_PREPARED
            try:
                install_immutable(
                    staging_fd,
                    commit_staged,
                    layout.commits_fd,
                    prepared.commit_locator.filename,
                    prepared.commit_bytes,
                    expected_uid=layout.expected_uid,
                    root_device=layout.root_device,
                    label=f"commit {prepared.commit_locator.filename}",
                )
                commit_visible = True
                phase = PublicationPhase.COMMIT_VISIBLE_UNSYNCED
                staged_names.discard(commit_staged)
            except BaseException:
                try:
                    visible = exact_regular_exists(
                        layout.commits_fd,
                        prepared.commit_locator.filename,
                        prepared.commit_bytes,
                        expected_uid=layout.expected_uid,
                        root_device=layout.root_device,
                        label=f"commit {prepared.commit_locator.filename}",
                        missing_ok=True,
                    )
                except BaseException:
                    commit_visible = True
                else:
                    commit_visible = visible
                if commit_visible:
                    phase = PublicationPhase.COMMIT_VISIBLE_UNSYNCED
                raise
            emitter.emit(
                CheckpointBarrier.COMMIT_AFTER_RENAME,
                prepared.candidate.commit.generation,
            )
            fsync_descriptor(layout.commits_fd, label="commits")
            committed = True
            phase = PublicationPhase.COMMITTED
            emitter.emit(
                CheckpointBarrier.COMMIT_AFTER_DIRECTORY_FSYNC,
                prepared.candidate.commit.generation,
            )

            pointer_warning = _attempt_latest(
                layout,
                prepared.latest_bytes,
                prepared.candidate.commit.generation,
                emitter,
                ref_entries=ref_entries,
                limits=limits,
                content_capacity_reserved=pointer_content_capacity_reserved,
            )
            phase = PublicationPhase.POINTER_ATTEMPTED
            head = _recover_installed_head(
                layout,
                expectations,
                anchors,
                limits,
            )
            pointer_warning = _resolve_pointer_warning(
                pointer_warning,
                head.pointer_status,
            )
            cleanup_started = True
            cleanup_warning = _cleanup_staging(
                layout,
                staging_name,
                staging_fd,
                staged_names,
            )
            descriptor_to_close = staging_fd
            staging_fd = -1
            close_descriptor(
                descriptor_to_close,
                operation="closing completed staging transaction",
                suppress_errors=cleanup_warning is not None,
            )
            phase = PublicationPhase.DONE
            return CheckpointPublishResult(
                head=head,
                pointer_warning=pointer_warning,
                cleanup_warning=cleanup_warning,
            )
        except BaseException as error:
            if staging_fd >= 0:
                descriptor_to_close = staging_fd
                staging_fd = -1
                same_process = os.getpid() == writer_pid
                if same_process and not cleanup_started:
                    try:
                        cleanup_warning = _cleanup_staging(
                            layout,
                            staging_name,
                            descriptor_to_close,
                            staged_names,
                        )
                    except BaseException as cleanup_error:
                        cleanup_warning = _cleanup_error_warning(cleanup_error)
                elif cleanup_started and cleanup_warning is None:
                    cleanup_warning = _cleanup_error_warning(error)
                elif not same_process:
                    cleanup_warning = "CheckpointLifecycleError: staging cleanup skipped after fork"
                try:
                    close_descriptor(
                        descriptor_to_close,
                        operation="closing failed staging transaction",
                        suppress_errors=True,
                    )
                except BaseException as close_error:
                    if cleanup_warning is None:
                        cleanup_warning = _cleanup_error_warning(close_error)
            if committed:
                if isinstance(error, CheckpointCommittedError):
                    raise
                raise CheckpointCommittedError(
                    generation=prepared.candidate.commit.generation,
                    commit_sha256=prepared.commit_locator.commit_sha256,
                    manifest_sha256=prepared.manifest_locator.manifest_sha256,
                    error_number=_error_number(error),
                    cleanup_warning=cleanup_warning,
                ) from error
            if commit_visible:
                raise CommitOutcomeUncertain(
                    generation=prepared.candidate.commit.generation,
                    commit_sha256=prepared.commit_locator.commit_sha256,
                    manifest_sha256=prepared.manifest_locator.manifest_sha256,
                    error_number=_error_number(error),
                    cleanup_warning=cleanup_warning,
                ) from error
            raise CheckpointPublicationError(
                "checkpoint publication failed before commit visibility",
                phase=phase,
                generation=prepared.candidate.commit.generation,
                error_number=_error_number(error),
                cleanup_warning=cleanup_warning,
            ) from error

    def close(self) -> None:
        """Idempotently close the writer's pinned root."""
        if self._closed:
            return
        self._closed = True
        self._root.close()

    def __copy__(self) -> Never:
        raise TypeError("checkpoint writers cannot be copied")

    def __deepcopy__(self, memo: object) -> Never:
        del memo
        raise TypeError("checkpoint writers cannot be deep-copied")

    def __reduce__(self) -> Never:
        raise TypeError("checkpoint writers cannot be serialized")

    def __reduce_ex__(self, protocol: object) -> Never:
        del protocol
        raise TypeError("checkpoint writers cannot be serialized")

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            self._root.close()
        except BaseException:
            pass

    def __enter__(self) -> CheckpointWriter:
        self._require_live()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception, traceback
        if exception_type is None:
            self.close()
            return
        if self._closed:
            return
        self._closed = True
        try:
            self._root.close()
        except BaseException:
            pass


__all__ = [
    "MAX_NONCE_ATTEMPTS",
    "CheckpointCapacityExceeded",
    "CheckpointCommittedError",
    "CheckpointFenceMismatch",
    "CheckpointLatestRepairError",
    "CheckpointLatestRepairResult",
    "CheckpointPublicationError",
    "CheckpointPublishResult",
    "CheckpointWritePlan",
    "CheckpointWriteValidationError",
    "CheckpointWriter",
    "CheckpointWriterError",
    "CommitOutcomeUncertain",
    "ExpectedParent",
    "LatestWritePhase",
    "PointerReplacementStatus",
    "PointerUpdateWarning",
    "PublicationPhase",
]
