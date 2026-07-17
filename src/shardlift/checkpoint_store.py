"""Bounded, torch-free recovery from one local ShardLift checkpoint store.

The store is deliberately read-only in this module.  It pins an already
initialized root, acquires one shared cooperating-writer lock, validates every
managed namespace through directory file descriptors, verifies all installed
commit authority and reachable dependencies, and inspects ``refs/LATEST`` only
after authority selection.  It never initializes, publishes, repairs, or
deletes checkpoint state.

Orphan transaction directories are scanned without decoding their content.
Their direct children are bounded and restricted to exact mode-0600 staged
object, manifest, or commit names; nested directories and other inode types are
corruption.

The v0.1 authority representation retains decoded objects for every installed
generation.  This adapter supports the protocol's 65,536-generation ceiling
while separately bounding cumulative content-read wire bytes.  That budget
includes commits, reachable manifests and objects, and the optional final
``LATEST`` pointer; it is not a claim about exact Python heap use.
"""

from __future__ import annotations

import errno
import os
from dataclasses import dataclass
from types import TracebackType
from typing import Final, Never

from shardlift.checkpoint_authority import (
    MAX_AUTHORITY_GENERATIONS,
    CheckpointCandidate,
    CheckpointCorruptionError,
    CheckpointExpectations,
    RecoveryResult,
    RollbackAnchors,
    finalize_recovery,
    select_authority,
    validate_candidate_manifest,
    validate_recovery_inputs,
    verify_manifest,
)
from shardlift.checkpoint_fs import (
    CheckpointLifecycleError,
    CheckpointLock,
    CheckpointMetadataError,
    CheckpointOperationError,
    PinnedCheckpointRoot,
    _close_fds,
    _fstat_directory,
    _fstat_regular,
    _open_directory_at,
    validate_safe_component,
)
from shardlift.checkpoint_schema import (
    COMMIT_MAX_BYTES,
    LATEST_MAX_BYTES,
    MANIFEST_MAX_BYTES,
    MAX_SCHEMA_INTEGER,
    OBJECT_HEADER_MAX_BYTES,
    OBJECT_PAYLOAD_MAX_BYTES,
    CheckpointCommit,
    CheckpointManifest,
    CheckpointSchemaError,
    CommitLocator,
    ManifestLocator,
    ObjectLocator,
    TensorObject,
    decode_commit,
    decode_manifest,
    decode_object_frame,
    decode_object_prefix,
)

MAX_MATERIALIZED_GENERATIONS: Final = MAX_AUTHORITY_GENERATIONS
MAX_MANIFEST_SCAN_ENTRIES: Final = 65_536
MAX_OBJECT_FANOUT_SCAN_ENTRIES: Final = 256
MAX_OBJECT_SCAN_ENTRIES_PER_FANOUT: Final = 65_536
MAX_TOTAL_OBJECT_SCAN_ENTRIES: Final = 1_000_000
MAX_STAGING_SCAN_ENTRIES: Final = 65_536
MAX_STAGED_SCAN_ENTRIES_PER_TRANSACTION: Final = 65_536
MAX_TOTAL_STAGED_SCAN_ENTRIES: Final = 1_000_000
MAX_REF_SCAN_ENTRIES: Final = 65_536
MAX_TOTAL_CONTENT_READ_BYTES: Final = 512 * 1024 * 1024

_OBJECT_PREFIX_BYTES: Final = 24
_OBJECT_FRAME_MAX_BYTES: Final = (
    _OBJECT_PREFIX_BYTES + OBJECT_HEADER_MAX_BYTES + OBJECT_PAYLOAD_MAX_BYTES
)
_READ_CHUNK_BYTES: Final = 64 * 1024
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_ASCII_DIGITS: Final = frozenset("0123456789")
_REGULAR_OPEN_FLAGS: Final = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW
_REGULAR_PATH_FLAGS: Final = os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW
_DIRECTORY_OPEN_FLAGS: Final = (
    os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
)
_CORRUPT_PATH_ERRNOS: Final = frozenset(
    (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENXIO, errno.ENODEV)
)
_STORE_CONSTRUCTION_TOKEN: Final = object()


class CheckpointScanLimitError(ValueError):
    """Raised when caller-supplied scan limits are malformed or unsupported."""


class CheckpointScanLimitExceeded(RuntimeError):
    """Raised before a namespace or content-read budget would be exceeded."""


def _plain_limit(value: object, *, name: str, maximum: int) -> int:
    if type(value) is not int or value < 1 or value > maximum:
        raise CheckpointScanLimitError(f"{name} must be a plain integer in [1, {maximum}]")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointScanLimits:
    """Caller-selected hard bounds for every specified variable namespace."""

    max_commit_entries: int = 128
    max_manifest_entries: int = 512
    max_object_fanout_entries: int = 256
    max_object_entries_per_fanout: int = 65_536
    max_total_object_entries: int = 262_144
    max_staging_entries: int = 1_024
    max_staged_entries_per_transaction: int = 4_096
    max_total_staged_entries: int = 262_144
    max_ref_entries: int = 1_024
    max_total_content_read_bytes: int = 256 * 1024 * 1024

    def __post_init__(self) -> None:
        if type(self) is not CheckpointScanLimits:
            raise CheckpointScanLimitError("limits must be exact CheckpointScanLimits")
        _plain_limit(
            self.max_commit_entries,
            name="max_commit_entries",
            maximum=MAX_MATERIALIZED_GENERATIONS,
        )
        _plain_limit(
            self.max_manifest_entries,
            name="max_manifest_entries",
            maximum=MAX_MANIFEST_SCAN_ENTRIES,
        )
        _plain_limit(
            self.max_object_fanout_entries,
            name="max_object_fanout_entries",
            maximum=MAX_OBJECT_FANOUT_SCAN_ENTRIES,
        )
        _plain_limit(
            self.max_object_entries_per_fanout,
            name="max_object_entries_per_fanout",
            maximum=MAX_OBJECT_SCAN_ENTRIES_PER_FANOUT,
        )
        _plain_limit(
            self.max_total_object_entries,
            name="max_total_object_entries",
            maximum=MAX_TOTAL_OBJECT_SCAN_ENTRIES,
        )
        _plain_limit(
            self.max_staging_entries,
            name="max_staging_entries",
            maximum=MAX_STAGING_SCAN_ENTRIES,
        )
        _plain_limit(
            self.max_staged_entries_per_transaction,
            name="max_staged_entries_per_transaction",
            maximum=MAX_STAGED_SCAN_ENTRIES_PER_TRANSACTION,
        )
        _plain_limit(
            self.max_total_staged_entries,
            name="max_total_staged_entries",
            maximum=MAX_TOTAL_STAGED_SCAN_ENTRIES,
        )
        _plain_limit(
            self.max_ref_entries,
            name="max_ref_entries",
            maximum=MAX_REF_SCAN_ENTRIES,
        )
        _plain_limit(
            self.max_total_content_read_bytes,
            name="max_total_content_read_bytes",
            maximum=MAX_TOTAL_CONTENT_READ_BYTES,
        )


def _snapshot_limits(value: CheckpointScanLimits) -> CheckpointScanLimits:
    if type(value) is not CheckpointScanLimits:
        raise CheckpointScanLimitError("limits must be exact CheckpointScanLimits")
    try:
        value.__post_init__()
        return CheckpointScanLimits(
            max_commit_entries=value.max_commit_entries,
            max_manifest_entries=value.max_manifest_entries,
            max_object_fanout_entries=value.max_object_fanout_entries,
            max_object_entries_per_fanout=value.max_object_entries_per_fanout,
            max_total_object_entries=value.max_total_object_entries,
            max_staging_entries=value.max_staging_entries,
            max_staged_entries_per_transaction=value.max_staged_entries_per_transaction,
            max_total_staged_entries=value.max_total_staged_entries,
            max_ref_entries=value.max_ref_entries,
            max_total_content_read_bytes=value.max_total_content_read_bytes,
        )
    except AttributeError as error:
        raise CheckpointScanLimitError("limits fields are missing") from error


class _WireBudget:
    __slots__ = ("_consumed", "_maximum")

    def __init__(self, maximum: int) -> None:
        self._maximum = maximum
        self._consumed = 0

    def consume(self, size: int, *, label: str) -> None:
        if size < 0 or size > self._maximum - self._consumed:
            raise CheckpointScanLimitExceeded(
                f"reading {label} would exceed max_total_content_read_bytes"
            )
        self._consumed += size

    @property
    def consumed(self) -> int:
        return self._consumed

    @property
    def remaining(self) -> int:
        return self._maximum - self._consumed


@dataclass(frozen=True, slots=True)
class _CheckpointInventory:
    commit_entries: int
    manifest_entries: int
    manifest_names: tuple[str, ...]
    object_fanout_entries: int
    object_entries: int
    object_entries_by_fanout: tuple[tuple[str, int], ...]
    object_names_by_fanout: tuple[tuple[str, tuple[str, ...]], ...]
    staging_entries: int
    staged_entries: int


class _LockedLayout:
    """Owned fixed-directory descriptors tied to one still-live checkpoint lock."""

    __slots__ = (
        "_closed",
        "_expected_uid",
        "_lock",
        "_objects_fd",
        "_root_device",
        "commits_fd",
        "manifests_fd",
        "objects_sha256_fd",
        "refs_fd",
        "staging_fd",
    )

    def __init__(self, lock: CheckpointLock) -> None:
        if type(lock) is not CheckpointLock:
            raise CheckpointLifecycleError("locked layout requires an exact CheckpointLock")
        root = lock.root
        root.validate_initialized()
        expected_uid = os.geteuid()
        root_device = root.device
        root_fd = root.fileno()
        opened: dict[str, int] = {}
        objects_sha256_fd = -1
        try:
            for name in ("objects", "manifests", "commits", "staging", "refs"):
                opened[name] = _open_directory_at(
                    root_fd,
                    name,
                    expected_uid=expected_uid,
                    root_device=root_device,
                )
            objects_sha256_fd = _open_directory_at(
                opened["objects"],
                "sha256",
                expected_uid=expected_uid,
                root_device=root_device,
            )
        except BaseException:
            _close_fds(
                (objects_sha256_fd, *reversed(tuple(opened.values()))),
                operation="aborting locked checkpoint layout open",
                suppress_errors=True,
            )
            raise
        self._lock = lock
        self._expected_uid = expected_uid
        self._root_device = root_device
        self._objects_fd = opened["objects"]
        self.manifests_fd = opened["manifests"]
        self.commits_fd = opened["commits"]
        self.staging_fd = opened["staging"]
        self.refs_fd = opened["refs"]
        self.objects_sha256_fd = objects_sha256_fd
        self._closed = False

    @property
    def expected_uid(self) -> int:
        self._require_live()
        return self._expected_uid

    @property
    def root_device(self) -> int:
        self._require_live()
        return self._root_device

    def _require_live(self) -> None:
        if self._closed:
            raise CheckpointLifecycleError("locked checkpoint layout is closed")
        if self._lock.mode not in ("shared", "exclusive"):
            raise CheckpointLifecycleError("locked checkpoint layout has an invalid lock mode")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close_fds(
            (
                self.objects_sha256_fd,
                self.refs_fd,
                self.staging_fd,
                self.commits_fd,
                self.manifests_fd,
                self._objects_fd,
            ),
            operation="closing locked checkpoint layout",
            suppress_errors=False,
        )

    def _close_after_error(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close_fds(
            (
                self.objects_sha256_fd,
                self.refs_fd,
                self.staging_fd,
                self.commits_fd,
                self.manifests_fd,
                self._objects_fd,
            ),
            operation="closing locked checkpoint layout after an exception",
            suppress_errors=True,
        )

    def __enter__(self) -> _LockedLayout:
        self._require_live()
        return self

    def __copy__(self) -> Never:
        raise TypeError("locked checkpoint layouts cannot be copied")

    def __deepcopy__(self, memo: object) -> Never:
        del memo
        raise TypeError("locked checkpoint layouts cannot be deep-copied")

    def __reduce__(self) -> Never:
        raise TypeError("locked checkpoint layouts cannot be serialized")

    def __reduce_ex__(self, protocol: object) -> Never:
        del protocol
        raise TypeError("locked checkpoint layouts cannot be serialized")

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
        self._close_after_error()

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            _close_fds(
                (
                    self.objects_sha256_fd,
                    self.refs_fd,
                    self.staging_fd,
                    self.commits_fd,
                    self.manifests_fd,
                    self._objects_fd,
                ),
                operation="finalizing locked checkpoint layout",
                suppress_errors=True,
            )
        except BaseException:
            pass


def _operation_error(message: str, error: OSError) -> CheckpointOperationError:
    return CheckpointOperationError(message, error_number=error.errno)


def _raise_metadata_failure(error: CheckpointMetadataError, *, label: str) -> Never:
    cause = error.__cause__
    if isinstance(cause, OSError):
        raise _operation_error(f"cannot inspect {label}", cause) from error
    raise CheckpointCorruptionError(f"{label} metadata is invalid") from error


def _open_variable_directory(
    layout: _LockedLayout,
    parent_fd: int,
    name: str,
    *,
    label: str,
) -> int:
    layout._require_live()
    component = validate_safe_component(name)
    try:
        directory_fd = os.open(component, _DIRECTORY_OPEN_FLAGS, dir_fd=parent_fd)
    except OSError as error:
        if error.errno in _CORRUPT_PATH_ERRNOS:
            raise CheckpointCorruptionError(f"{label} is missing or unsafe") from error
        raise _operation_error(f"cannot open {label}", error) from error
    try:
        _fstat_directory(
            directory_fd,
            label=label,
            expected_uid=layout.expected_uid,
            root_device=layout.root_device,
        )
    except CheckpointMetadataError as error:
        _close_fds(
            (directory_fd,),
            operation=f"rejecting {label}",
            suppress_errors=True,
        )
        _raise_metadata_failure(error, label=label)
    except BaseException:
        _close_fds(
            (directory_fd,),
            operation=f"aborting {label} open",
            suppress_errors=True,
        )
        raise
    return directory_fd


def _open_regular_path(
    layout: _LockedLayout,
    parent_fd: int,
    name: str,
    *,
    label: str,
) -> tuple[int, os.stat_result]:
    layout._require_live()
    component = validate_safe_component(name)
    try:
        path_fd = os.open(component, _REGULAR_PATH_FLAGS, dir_fd=parent_fd)
    except OSError as error:
        if error.errno in _CORRUPT_PATH_ERRNOS:
            raise CheckpointCorruptionError(f"{label} is missing or unsafe") from error
        raise _operation_error(f"cannot inspect {label}", error) from error
    try:
        metadata = _fstat_regular(
            path_fd,
            label=label,
            expected_uid=layout.expected_uid,
            root_device=layout.root_device,
        )
    except CheckpointMetadataError as error:
        _close_fds(
            (path_fd,),
            operation=f"rejecting {label}",
            suppress_errors=True,
        )
        _raise_metadata_failure(error, label=label)
    except BaseException:
        _close_fds(
            (path_fd,),
            operation=f"aborting {label} metadata preflight",
            suppress_errors=True,
        )
        raise
    return path_fd, metadata


def _open_regular(
    layout: _LockedLayout,
    parent_fd: int,
    name: str,
    *,
    label: str,
) -> tuple[int, os.stat_result]:
    path_fd, path_metadata = _open_regular_path(
        layout,
        parent_fd,
        name,
        label=label,
    )
    component = validate_safe_component(name)
    file_fd = -1
    try:
        try:
            file_fd = os.open(component, _REGULAR_OPEN_FLAGS, dir_fd=parent_fd)
        except OSError as error:
            if error.errno in _CORRUPT_PATH_ERRNOS:
                raise CheckpointCorruptionError(
                    f"{label} changed after metadata preflight"
                ) from error
            raise _operation_error(f"cannot open {label} for reading", error) from error
        try:
            metadata = _fstat_regular(
                file_fd,
                label=label,
                expected_uid=layout.expected_uid,
                root_device=layout.root_device,
            )
        except CheckpointMetadataError as error:
            _raise_metadata_failure(error, label=label)
        if (metadata.st_dev, metadata.st_ino, metadata.st_size) != (
            path_metadata.st_dev,
            path_metadata.st_ino,
            path_metadata.st_size,
        ):
            raise CheckpointCorruptionError(f"{label} changed after metadata preflight")
    except BaseException:
        _close_fds(
            (file_fd, path_fd),
            operation=f"aborting {label} readable open",
            suppress_errors=True,
        )
        raise
    try:
        _close_one(
            path_fd,
            operation=f"finishing {label} metadata preflight",
            suppress_errors=False,
        )
    except BaseException:
        _close_one(
            file_fd,
            operation=f"aborting {label} after metadata preflight",
            suppress_errors=True,
        )
        raise
    return file_fd, metadata


def _close_one(file_fd: int, *, operation: str, suppress_errors: bool) -> None:
    _close_fds((file_fd,), operation=operation, suppress_errors=suppress_errors)


def _bounded_names(directory_fd: int, *, maximum: int, label: str) -> tuple[str, ...]:
    names: list[str] = []
    try:
        with os.scandir(directory_fd) as iterator:
            for entry in iterator:
                if len(names) == maximum:
                    raise CheckpointScanLimitExceeded(f"{label} exceeds its entry limit")
                name = entry.name
                if type(name) is not str:
                    raise CheckpointCorruptionError(
                        f"{label} returned a non-string directory entry"
                    )
                names.append(name)
    except (CheckpointCorruptionError, CheckpointScanLimitExceeded):
        raise
    except OSError as error:
        raise _operation_error(f"cannot enumerate {label}", error) from error
    except (AttributeError, TypeError) as error:
        raise CheckpointOperationError(f"cannot enumerate {label}") from error
    return tuple(sorted(names))


def _validate_regular_entry(
    layout: _LockedLayout,
    parent_fd: int,
    name: str,
    *,
    label: str,
) -> None:
    path_fd, _metadata = _open_regular_path(layout, parent_fd, name, label=label)
    _close_one(path_fd, operation=f"validating {label}", suppress_errors=False)


def _read_once(file_fd: int, size: int, *, label: str) -> bytes:
    while True:
        try:
            chunk = os.read(file_fd, size)
        except InterruptedError:
            continue
        except OSError as error:
            raise _operation_error(f"cannot read {label}", error) from error
        if type(chunk) is not bytes or len(chunk) > size:
            raise CheckpointOperationError(f"read returned invalid bytes for {label}")
        return chunk


def _read_exact(file_fd: int, size: int, *, label: str) -> bytes:
    remaining = size
    chunks: list[bytes] = []
    while remaining:
        chunk = _read_once(file_fd, min(remaining, _READ_CHUNK_BYTES), label=label)
        if not chunk:
            raise CheckpointCorruptionError(f"{label} is truncated")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _verify_read_end(
    layout: _LockedLayout,
    file_fd: int,
    before: os.stat_result,
    *,
    label: str,
) -> None:
    trailing = _read_once(file_fd, 1, label=label)
    if trailing:
        raise CheckpointCorruptionError(f"{label} grew or has trailing bytes")
    try:
        after = _fstat_regular(
            file_fd,
            label=label,
            expected_uid=layout.expected_uid,
            root_device=layout.root_device,
        )
    except CheckpointMetadataError as error:
        _raise_metadata_failure(error, label=label)
    if (after.st_dev, after.st_ino, after.st_size) != (
        before.st_dev,
        before.st_ino,
        before.st_size,
    ):
        raise CheckpointCorruptionError(f"{label} identity or size changed during read")


def _read_regular(
    layout: _LockedLayout,
    parent_fd: int,
    name: str,
    *,
    label: str,
    maximum_bytes: int,
    budget: _WireBudget,
) -> bytes:
    file_fd, metadata = _open_regular(layout, parent_fd, name, label=label)
    try:
        size = metadata.st_size
        if size < 1 or size > maximum_bytes:
            raise CheckpointCorruptionError(f"{label} exceeds its wire byte budget")
        budget.consume(size, label=label)
        data = _read_exact(file_fd, size, label=label)
        _verify_read_end(layout, file_fd, metadata, label=label)
    except BaseException:
        _close_one(
            file_fd,
            operation=f"aborting {label} read",
            suppress_errors=True,
        )
        raise
    _close_one(file_fd, operation=f"reading {label}", suppress_errors=False)
    return data


def _read_object(
    layout: _LockedLayout,
    locator: ObjectLocator,
    *,
    budget: _WireBudget,
) -> TensorObject:
    fanout_fd = _open_variable_directory(
        layout,
        layout.objects_sha256_fd,
        locator.fanout,
        label=f"object fanout {locator.fanout}",
    )
    label = f"object {locator.object_sha256}"
    try:
        file_fd, metadata = _open_regular(
            layout,
            fanout_fd,
            locator.object_name,
            label=label,
        )
        try:
            size = metadata.st_size
            if size < _OBJECT_PREFIX_BYTES or size > _OBJECT_FRAME_MAX_BYTES:
                raise CheckpointCorruptionError(f"{label} exceeds its frame byte budget")
            budget.consume(size, label=label)
            prefix = _read_exact(file_fd, _OBJECT_PREFIX_BYTES, label=label)
            try:
                decode_object_prefix(prefix, size)
            except CheckpointSchemaError as error:
                raise CheckpointCorruptionError(f"{label} has an invalid frame prefix") from error
            remainder = _read_exact(file_fd, size - _OBJECT_PREFIX_BYTES, label=label)
            _verify_read_end(layout, file_fd, metadata, label=label)
        except BaseException:
            _close_one(
                file_fd,
                operation=f"aborting {label} read",
                suppress_errors=True,
            )
            raise
        _close_one(file_fd, operation=f"reading {label}", suppress_errors=False)
    except BaseException:
        _close_one(
            fanout_fd,
            operation=f"aborting {label} fanout access",
            suppress_errors=True,
        )
        raise
    _close_one(fanout_fd, operation=f"reading {label} fanout", suppress_errors=False)
    try:
        return decode_object_frame(
            prefix + remainder,
            expected_sha256=locator.object_sha256,
        )
    except CheckpointSchemaError as error:
        raise CheckpointCorruptionError(f"{label} failed verification") from error


def _parse_commit_locator(name: str) -> CommitLocator:
    try:
        return CommitLocator.parse(name)
    except CheckpointSchemaError as error:
        raise CheckpointCorruptionError(f"installed commit name {name!r} is invalid") from error


def _parse_manifest_locator(name: str) -> ManifestLocator:
    try:
        return ManifestLocator.parse(name)
    except CheckpointSchemaError as error:
        raise CheckpointCorruptionError(f"installed manifest name {name!r} is invalid") from error


def _parse_object_locator(fanout: str, name: str) -> ObjectLocator:
    try:
        return ObjectLocator.parse(fanout, name)
    except CheckpointSchemaError as error:
        raise CheckpointCorruptionError(
            f"installed object name {fanout}/{name} is invalid"
        ) from error


def _scan_commits(
    layout: _LockedLayout,
    expectations: CheckpointExpectations,
    limits: CheckpointScanLimits,
    budget: _WireBudget,
) -> tuple[CheckpointCommit, ...]:
    names = _bounded_names(
        layout.commits_fd,
        maximum=limits.max_commit_entries,
        label="commits",
    )
    records: list[CheckpointCommit] = []
    for name in names:
        locator = _parse_commit_locator(name)
        encoded = _read_regular(
            layout,
            layout.commits_fd,
            name,
            label=f"commit {name}",
            maximum_bytes=COMMIT_MAX_BYTES,
            budget=budget,
        )
        try:
            commit = decode_commit(encoded, expected_sha256=locator.commit_sha256)
        except CheckpointSchemaError as error:
            raise CheckpointCorruptionError(
                f"installed commit {name} failed verification"
            ) from error
        if commit.generation != locator.generation:
            raise CheckpointCorruptionError(
                f"installed commit {name} generation differs from its filename"
            )
        if commit.run_id != expectations.run_id:
            raise CheckpointCorruptionError(
                f"installed commit {name} run ID differs from expectations"
            )
        records.append(commit)
    return tuple(records)


def _inventory_manifests(
    layout: _LockedLayout,
    limits: CheckpointScanLimits,
) -> tuple[str, ...]:
    names = _bounded_names(
        layout.manifests_fd,
        maximum=limits.max_manifest_entries,
        label="manifests",
    )
    for name in names:
        _parse_manifest_locator(name)
        _validate_regular_entry(
            layout,
            layout.manifests_fd,
            name,
            label=f"manifest {name}",
        )
    return names


def _fanout_name(name: str) -> str:
    if type(name) is not str or len(name) != 2 or not set(name) <= _LOWER_HEX:
        raise CheckpointCorruptionError(f"installed object fanout name {name!r} is invalid")
    return name


def _inventory_objects(
    layout: _LockedLayout,
    limits: CheckpointScanLimits,
) -> tuple[
    int,
    int,
    tuple[tuple[str, int], ...],
    tuple[tuple[str, tuple[str, ...]], ...],
]:
    fanouts = _bounded_names(
        layout.objects_sha256_fd,
        maximum=limits.max_object_fanout_entries,
        label="objects/sha256",
    )
    total_entries = 0
    entries_by_fanout: list[tuple[str, int]] = []
    names_by_fanout: list[tuple[str, tuple[str, ...]]] = []
    for raw_fanout in fanouts:
        fanout = _fanout_name(raw_fanout)
        fanout_fd = _open_variable_directory(
            layout,
            layout.objects_sha256_fd,
            fanout,
            label=f"object fanout {fanout}",
        )
        try:
            remaining_total = limits.max_total_object_entries - total_entries
            names = _bounded_names(
                fanout_fd,
                maximum=min(
                    limits.max_object_entries_per_fanout,
                    remaining_total,
                ),
                label=f"object fanout {fanout}",
            )
            total_entries += len(names)
            entries_by_fanout.append((fanout, len(names)))
            names_by_fanout.append((fanout, names))
            for name in names:
                _parse_object_locator(fanout, name)
                _validate_regular_entry(
                    layout,
                    fanout_fd,
                    name,
                    label=f"object {fanout}/{name}",
                )
        except BaseException:
            _close_one(
                fanout_fd,
                operation=f"aborting object fanout {fanout} inventory",
                suppress_errors=True,
            )
            raise
        _close_one(
            fanout_fd,
            operation=f"inventorying object fanout {fanout}",
            suppress_errors=False,
        )
    return (
        len(fanouts),
        total_entries,
        tuple(entries_by_fanout),
        tuple(names_by_fanout),
    )


def _validate_staging_name(name: str) -> None:
    if type(name) is not str or len(name) != 118 or name[64] != "-" or name[85] != "-":
        raise CheckpointCorruptionError(f"staging entry name {name!r} is invalid")
    run_id = name[:64]
    generation_text = name[65:85]
    nonce = name[86:]
    if (
        not set(run_id) <= _LOWER_HEX
        or not set(generation_text) <= _ASCII_DIGITS
        or not set(nonce) <= _LOWER_HEX
        or len(nonce) != 32
    ):
        raise CheckpointCorruptionError(f"staging entry name {name!r} is invalid")
    generation = int(generation_text)
    if generation > MAX_SCHEMA_INTEGER or f"{generation:020d}" != generation_text:
        raise CheckpointCorruptionError(f"staging entry generation {name!r} is invalid")


def _validate_staged_file_name(name: str) -> None:
    patterns = (
        ("object-", ".tmp"),
        ("manifest-", ".json.tmp"),
        ("commit-", ".json.tmp"),
    )
    for prefix, suffix in patterns:
        if name.startswith(prefix) and name.endswith(suffix):
            digest = name[len(prefix) : len(name) - len(suffix)]
            if len(digest) == 64 and set(digest) <= _LOWER_HEX:
                return
            break
    raise CheckpointCorruptionError(f"staged file name {name!r} is invalid")


def _inventory_staging(
    layout: _LockedLayout,
    limits: CheckpointScanLimits,
) -> tuple[int, int]:
    names = _bounded_names(
        layout.staging_fd,
        maximum=limits.max_staging_entries,
        label="staging",
    )
    total_staged_entries = 0
    for name in names:
        _validate_staging_name(name)
        directory_fd = _open_variable_directory(
            layout,
            layout.staging_fd,
            name,
            label=f"staging transaction {name}",
        )
        try:
            remaining_total = limits.max_total_staged_entries - total_staged_entries
            staged_names = _bounded_names(
                directory_fd,
                maximum=min(
                    limits.max_staged_entries_per_transaction,
                    remaining_total,
                ),
                label=f"staging transaction {name}",
            )
            total_staged_entries += len(staged_names)
            for staged_name in staged_names:
                _validate_staged_file_name(staged_name)
                _validate_regular_entry(
                    layout,
                    directory_fd,
                    staged_name,
                    label=f"staging transaction {name}/{staged_name}",
                )
        except BaseException:
            _close_one(
                directory_fd,
                operation=f"aborting staging transaction {name} inventory",
                suppress_errors=True,
            )
            raise
        _close_one(
            directory_fd,
            operation=f"inventorying staging transaction {name}",
            suppress_errors=False,
        )
    return len(names), total_staged_entries


def _decode_reachable_manifest(
    layout: _LockedLayout,
    commit: CheckpointCommit,
    expectations: CheckpointExpectations,
    budget: _WireBudget,
) -> tuple[CheckpointManifest, tuple[TensorObject, ...]]:
    locator = ManifestLocator(
        generation=commit.generation,
        manifest_sha256=commit.manifest_sha256,
    )
    encoded = _read_regular(
        layout,
        layout.manifests_fd,
        locator.filename,
        label=f"manifest {locator.filename}",
        maximum_bytes=MANIFEST_MAX_BYTES,
        budget=budget,
    )
    try:
        manifest = decode_manifest(
            encoded,
            model_spec=expectations.model_spec,
            expected_sha256=locator.manifest_sha256,
        )
    except CheckpointSchemaError as error:
        raise CheckpointCorruptionError(
            f"reachable manifest {locator.filename} failed verification"
        ) from error
    if manifest.generation != locator.generation:
        raise CheckpointCorruptionError(
            f"reachable manifest {locator.filename} generation differs from its filename"
        )
    validate_candidate_manifest(commit, manifest, expectations)
    objects: list[TensorObject] = []
    for chunk in manifest.chunks:
        for digest in (
            chunk.parameter_object_sha256,
            chunk.first_moment_object_sha256,
            chunk.second_moment_object_sha256,
        ):
            objects.append(
                _read_object(
                    layout,
                    ObjectLocator(object_sha256=digest),
                    budget=budget,
                )
            )
    return manifest, tuple(objects)


def _scan_installed(
    layout: _LockedLayout,
    expectations: CheckpointExpectations,
    limits: CheckpointScanLimits,
    budget: _WireBudget,
) -> tuple[CheckpointCandidate, ...]:
    candidates, _inventory = _scan_installed_with_inventory(
        layout,
        expectations,
        limits,
        budget,
    )
    return candidates


def _scan_installed_with_inventory(
    layout: _LockedLayout,
    expectations: CheckpointExpectations,
    limits: CheckpointScanLimits,
    budget: _WireBudget,
) -> tuple[tuple[CheckpointCandidate, ...], _CheckpointInventory]:
    commits = _scan_commits(layout, expectations, limits, budget)
    manifest_names = _inventory_manifests(layout, limits)
    (
        object_fanout_entries,
        object_entries,
        object_entries_by_fanout,
        object_names_by_fanout,
    ) = _inventory_objects(layout, limits)
    staging_entries, staged_entries = _inventory_staging(layout, limits)
    candidates: list[CheckpointCandidate] = []
    for commit in commits:
        manifest, objects = _decode_reachable_manifest(
            layout,
            commit,
            expectations,
            budget,
        )
        candidate = CheckpointCandidate(
            commit=commit,
            manifest=manifest,
            objects=objects,
        )
        verify_manifest(candidate.manifest, candidate.objects, expectations)
        candidates.append(candidate)
    return tuple(candidates), _CheckpointInventory(
        commit_entries=len(commits),
        manifest_entries=len(manifest_names),
        manifest_names=manifest_names,
        object_fanout_entries=object_fanout_entries,
        object_entries=object_entries,
        object_entries_by_fanout=object_entries_by_fanout,
        object_names_by_fanout=object_names_by_fanout,
        staging_entries=staging_entries,
        staged_entries=staged_entries,
    )


def _is_latest_temp(name: str) -> bool:
    return (
        type(name) is str
        and len(name) == 44
        and name.startswith(".LATEST-")
        and name.endswith(".tmp")
        and set(name[8:40]) <= _LOWER_HEX
    )


def _read_latest_after_authority(
    layout: _LockedLayout,
    limits: CheckpointScanLimits,
    budget: _WireBudget,
) -> bytes | None:
    latest, _ref_entries = _read_latest_after_authority_with_count(
        layout,
        limits,
        budget,
    )
    return latest


def _read_latest_after_authority_with_count(
    layout: _LockedLayout,
    limits: CheckpointScanLimits,
    budget: _WireBudget,
) -> tuple[bytes | None, int]:
    names = _bounded_names(
        layout.refs_fd,
        maximum=limits.max_ref_entries,
        label="refs",
    )
    has_latest = False
    for name in names:
        if name == "LATEST":
            has_latest = True
        elif not _is_latest_temp(name):
            raise CheckpointCorruptionError(f"refs entry name {name!r} is invalid")
        _validate_regular_entry(layout, layout.refs_fd, name, label=f"refs/{name}")
    if not has_latest:
        return None, len(names)
    return (
        _read_regular(
            layout,
            layout.refs_fd,
            "LATEST",
            label="refs/LATEST",
            maximum_bytes=LATEST_MAX_BYTES,
            budget=budget,
        ),
        len(names),
    )


def _read_latest_for_repair_with_count(
    layout: _LockedLayout,
    limits: CheckpointScanLimits,
    budget: _WireBudget,
) -> tuple[bytes | None, bool, int]:
    """Inspect refs for repair without granting malformed LATEST bytes veto power."""
    names = _bounded_names(
        layout.refs_fd,
        maximum=limits.max_ref_entries,
        label="refs",
    )
    latest_size: int | None = None
    for name in names:
        if name != "LATEST" and not _is_latest_temp(name):
            raise CheckpointCorruptionError(f"refs entry name {name!r} is invalid")
        path_fd, metadata = _open_regular_path(
            layout,
            layout.refs_fd,
            name,
            label=f"refs/{name}",
        )
        _close_one(path_fd, operation=f"validating refs/{name}", suppress_errors=False)
        if name == "LATEST":
            latest_size = metadata.st_size
    if latest_size is None:
        return None, False, len(names)
    if latest_size < 1 or latest_size > LATEST_MAX_BYTES or latest_size > budget.remaining:
        return None, True, len(names)
    return (
        _read_regular(
            layout,
            layout.refs_fd,
            "LATEST",
            label="refs/LATEST",
            maximum_bytes=LATEST_MAX_BYTES,
            budget=budget,
        ),
        True,
        len(names),
    )


class CheckpointStore:
    """Owned pinned root for repeatable, read-only checkpoint recovery operations."""

    __slots__ = ("_closed", "_pid", "_root")

    def __init__(
        self,
        root: PinnedCheckpointRoot,
        *,
        _factory_token: object | None = None,
    ) -> None:
        if _factory_token is not _STORE_CONSTRUCTION_TOKEN:
            raise CheckpointLifecycleError(
                "checkpoint stores must be created by CheckpointStore.open"
            )
        if type(root) is not PinnedCheckpointRoot:
            raise CheckpointLifecycleError(
                "checkpoint store root must be exact PinnedCheckpointRoot"
            )
        self._root = root
        self._pid = os.getpid()
        self._closed = False

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> CheckpointStore:
        """Pin and validate one already-initialized root without mutating it."""
        if cls is not CheckpointStore:
            raise CheckpointLifecycleError("CheckpointStore.open does not permit subclasses")
        root = PinnedCheckpointRoot(path)
        try:
            root.validate_initialized()
            return cls(root, _factory_token=_STORE_CONSTRUCTION_TOKEN)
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
            raise CheckpointLifecycleError("checkpoint store is closed")
        if os.getpid() != self._pid:
            raise CheckpointLifecycleError("checkpoint store cannot be reused after fork")
        self._root.fileno()

    def recover(
        self,
        expectations: CheckpointExpectations,
        *,
        limits: CheckpointScanLimits,
        anchors: RollbackAnchors | None = None,
        lock_timeout_seconds: float = 10.0,
    ) -> RecoveryResult:
        """Verify the sole installed authority and return its torch-free recovery result."""
        self._require_live()
        selected_limits = _snapshot_limits(limits)
        recovery_inputs = validate_recovery_inputs(expectations, anchors)
        selected_expectations = recovery_inputs.expectations
        selected_anchors = recovery_inputs.anchors
        budget = _WireBudget(selected_limits.max_total_content_read_bytes)
        with self._root.acquire_lock(
            "shared",
            timeout_seconds=lock_timeout_seconds,
        ) as lock:
            with _LockedLayout(lock) as layout:
                candidates = _scan_installed(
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
                latest = _read_latest_after_authority(
                    layout,
                    selected_limits,
                    budget,
                )
                return finalize_recovery(authority, latest)

    def close(self) -> None:
        """Idempotently close the owned pinned root descriptor."""
        if self._closed:
            return
        self._closed = True
        self._root.close()

    def __copy__(self) -> Never:
        raise TypeError("checkpoint stores cannot be copied")

    def __deepcopy__(self, memo: object) -> Never:
        del memo
        raise TypeError("checkpoint stores cannot be deep-copied")

    def __reduce__(self) -> Never:
        raise TypeError("checkpoint stores cannot be serialized")

    def __reduce_ex__(self, protocol: object) -> Never:
        del protocol
        raise TypeError("checkpoint stores cannot be serialized")

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            self._root.close()
        except BaseException:
            pass

    def __enter__(self) -> CheckpointStore:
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
    "MAX_MANIFEST_SCAN_ENTRIES",
    "MAX_MATERIALIZED_GENERATIONS",
    "MAX_OBJECT_FANOUT_SCAN_ENTRIES",
    "MAX_OBJECT_SCAN_ENTRIES_PER_FANOUT",
    "MAX_REF_SCAN_ENTRIES",
    "MAX_STAGED_SCAN_ENTRIES_PER_TRANSACTION",
    "MAX_STAGING_SCAN_ENTRIES",
    "MAX_TOTAL_CONTENT_READ_BYTES",
    "MAX_TOTAL_OBJECT_SCAN_ENTRIES",
    "MAX_TOTAL_STAGED_SCAN_ENTRIES",
    "CheckpointScanLimitError",
    "CheckpointScanLimitExceeded",
    "CheckpointScanLimits",
    "CheckpointStore",
]
