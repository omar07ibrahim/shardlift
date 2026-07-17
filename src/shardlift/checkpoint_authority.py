"""Torch-free checkpoint authority selection over locally decoded schema records.

This module is the semantic boundary between untrusted checkpoint records and
the filesystem store.  It binds manifests to caller-owned expectations and raw
objects, proves the complete supplied commit chain, applies rollback anchors,
and only then classifies the rebuildable ``LATEST`` pointer.  Strict pathname,
metadata, and locator-digest provenance remain the store adapter's
responsibility.

The v0.1 API intentionally consumes already-materialized candidates and retains
their proof objects in the selected chain.  A filesystem recovery layer must not
claim bounded aggregate-memory scanning for 65,536 generations until it adds a
compact verified-node representation or a selected-head replay pass.
"""

from __future__ import annotations

import hmac
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final, TypeAlias, cast

from shardlift.adamw import AdamWHyperparameters
from shardlift.checkpoint_schema import (
    MAX_SCHEMA_INTEGER,
    CheckpointCommit,
    CheckpointManifest,
    CheckpointSchemaError,
    LatestPointer,
    ManifestObjectState,
    TensorObject,
    commit_sha256,
    decode_latest,
    encode_data_cursor,
    encode_latest,
    manifest_sha256,
    validate_commit_manifest_link,
    validate_latest_link,
    validate_manifest_objects,
)
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.model_spec import ModelSpec
from shardlift.runtime_policy import RuntimePolicy

MAX_AUTHORITY_GENERATIONS: Final = 65_536

_LOWER_HEX: Final = frozenset("0123456789abcdef")
_VERIFIED_MANIFEST_SEAL: Final = object()
_VERIFIED_NODE_SEAL: Final = object()
_SELECTED_AUTHORITY_SEAL: Final = object()
_EMPTY_AUTHORITY_SEAL: Final = object()
_MISSING_CHECKPOINT_SEAL: Final = object()
_VERIFIED_HEAD_SEAL: Final = object()
_RECOVERY_INPUT_SNAPSHOT_SEAL: Final = object()


class CheckpointAuthorityError(ValueError):
    """Base class for pure checkpoint-authority failures."""


class CheckpointExpectationError(CheckpointAuthorityError):
    """Raised when trusted caller inputs are malformed or unsupported."""


class CheckpointCorruptionError(CheckpointAuthorityError):
    """Raised when supplied checkpoint evidence cannot form one authority chain."""


class RollbackDetected(CheckpointAuthorityError):
    """Raised when valid authority evidence does not satisfy an external anchor."""


def _digest(value: object, *, name: str, error_type: type[CheckpointAuthorityError]) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise error_type(f"{name} must be a 64-character lowercase SHA-256 digest")
    return value


def _plain_generation(
    value: object,
    *,
    name: str,
    error_type: type[CheckpointAuthorityError],
) -> int:
    if type(value) is not int or value < 0 or value > MAX_SCHEMA_INTEGER:
        raise error_type(f"{name} must be a plain integer in [0, {MAX_SCHEMA_INTEGER}]")
    return value


def _snapshot_sequence(value: object, *, name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise CheckpointCorruptionError(f"{name} must be a sequence")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class _LedgerSnapshot:
    sample_ids: tuple[int, ...]
    run_seed: int
    config_sha256: str
    dataset_sha256: str
    ledger_sha256: str
    sample_ids_sha256: str
    initial_envelope: bytes


def _ledger_sample_ids(ledger: DataLedger) -> tuple[int, ...]:
    raw_sample_ids = getattr(ledger, "_sample_ids", None)
    if type(raw_sample_ids) is not tuple or not all(type(item) is int for item in raw_sample_ids):
        raise CheckpointExpectationError("ledger semantic sample IDs are not an immutable tuple")
    return cast(tuple[int, ...], raw_sample_ids)


def _ledger_fingerprint(ledger: DataLedger) -> _LedgerSnapshot:
    if type(ledger) is not DataLedger:
        raise CheckpointExpectationError("ledger must be an exact DataLedger")
    try:
        sample_ids = _ledger_sample_ids(ledger)
        rebuilt = DataLedger(
            sample_ids,
            run_seed=ledger.run_seed,
            config_sha256=ledger.config_sha256,
            dataset_sha256=ledger.dataset_sha256,
        )
        initial_cursor = DataLedger.initial_cursor()
        initial_envelope = ledger.encode_cursor(initial_cursor)
        rebuilt_envelope = rebuilt.encode_cursor(initial_cursor)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointExpectationError("ledger identity is not usable") from error
    try:
        declared_identity = (
            ledger.ledger_sha256,
            ledger.sample_ids_sha256,
            initial_envelope,
        )
    except AttributeError as error:
        raise CheckpointExpectationError("ledger identity is not usable") from error
    rebuilt_identity = (
        rebuilt.ledger_sha256,
        rebuilt.sample_ids_sha256,
        rebuilt_envelope,
    )
    if declared_identity != rebuilt_identity:
        raise CheckpointExpectationError("ledger cached identity differs from its semantic source")
    return _LedgerSnapshot(
        sample_ids=sample_ids,
        run_seed=rebuilt.run_seed,
        config_sha256=rebuilt.config_sha256,
        dataset_sha256=rebuilt.dataset_sha256,
        ledger_sha256=rebuilt.ledger_sha256,
        sample_ids_sha256=rebuilt.sample_ids_sha256,
        initial_envelope=rebuilt_envelope,
    )


def _validate_ledger_snapshot(ledger: DataLedger, snapshot: _LedgerSnapshot) -> None:
    if type(snapshot) is not _LedgerSnapshot:
        raise CheckpointExpectationError("ledger snapshot has an invalid runtime type")
    try:
        current = (
            _ledger_sample_ids(ledger),
            ledger.run_seed,
            ledger.config_sha256,
            ledger.dataset_sha256,
            ledger.ledger_sha256,
            ledger.sample_ids_sha256,
            ledger.encode_cursor(DataLedger.initial_cursor()),
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointExpectationError(
            "ledger identity changed after expectations were created"
        ) from error
    expected = (
        snapshot.sample_ids,
        snapshot.run_seed,
        snapshot.config_sha256,
        snapshot.dataset_sha256,
        snapshot.ledger_sha256,
        snapshot.sample_ids_sha256,
        snapshot.initial_envelope,
    )
    if current != expected:
        raise CheckpointExpectationError("ledger identity changed after expectations were created")


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointExpectations:
    """Exact trusted identities supplied independently of checkpoint storage."""

    run_id: str
    config_sha256: str
    dataset_sha256: str
    ledger: DataLedger
    model_spec: ModelSpec = field(default_factory=ModelSpec)
    optimizer: AdamWHyperparameters = field(default_factory=AdamWHyperparameters)
    runtime_policy: RuntimePolicy = field(default_factory=RuntimePolicy)
    _ledger_identity: _LedgerSnapshot = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_expectation_fields(self)
        object.__setattr__(self, "_ledger_identity", _ledger_fingerprint(self.ledger))


def _validate_expectation_fields(value: CheckpointExpectations) -> None:
    if type(value) is not CheckpointExpectations:
        raise CheckpointExpectationError("expectations must be exact CheckpointExpectations")
    run_id = getattr(value, "run_id", None)
    config_sha256 = getattr(value, "config_sha256", None)
    dataset_sha256 = getattr(value, "dataset_sha256", None)
    model_spec = getattr(value, "model_spec", None)
    optimizer = getattr(value, "optimizer", None)
    runtime_policy = getattr(value, "runtime_policy", None)
    ledger = getattr(value, "ledger", None)
    _digest(run_id, name="run_id", error_type=CheckpointExpectationError)
    _digest(
        config_sha256,
        name="config_sha256",
        error_type=CheckpointExpectationError,
    )
    _digest(
        dataset_sha256,
        name="dataset_sha256",
        error_type=CheckpointExpectationError,
    )
    if type(model_spec) is not ModelSpec or model_spec != ModelSpec():
        raise CheckpointExpectationError("model_spec must be the exact frozen v0.1 ModelSpec")
    if type(optimizer) is not AdamWHyperparameters or optimizer != AdamWHyperparameters():
        raise CheckpointExpectationError(
            "optimizer must be the exact default v0.1 AdamW configuration"
        )
    if type(runtime_policy) is not RuntimePolicy:
        raise CheckpointExpectationError("runtime_policy must be an exact RuntimePolicy")
    try:
        RuntimePolicy.__post_init__(runtime_policy)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointExpectationError(
            "runtime_policy must match the frozen v0.1 policy"
        ) from error
    if type(ledger) is not DataLedger:
        raise CheckpointExpectationError("ledger must be an exact DataLedger")
    try:
        if ledger.config_sha256 != config_sha256:
            raise CheckpointExpectationError(
                "ledger configuration digest does not match expectations"
            )
        if ledger.dataset_sha256 != dataset_sha256:
            raise CheckpointExpectationError("ledger dataset digest does not match expectations")
    except AttributeError as error:
        raise CheckpointExpectationError("ledger identity fields are missing") from error


def _validate_expectations(value: CheckpointExpectations) -> None:
    _validate_expectation_fields(value)
    ledger = getattr(value, "ledger", None)
    snapshot = getattr(value, "_ledger_identity", None)
    if snapshot is None:
        raise CheckpointExpectationError("ledger snapshot is missing")
    if type(ledger) is not DataLedger:
        raise CheckpointExpectationError("ledger must be an exact DataLedger")
    _validate_ledger_snapshot(ledger, snapshot)


def _expectations_identity(value: CheckpointExpectations) -> tuple[object, ...]:
    _validate_expectations(value)
    ledger_identity = value._ledger_identity
    return (
        value.run_id,
        value.config_sha256,
        value.dataset_sha256,
        value.model_spec.sha256,
        tuple(sorted(value.optimizer.canonical_digest_input().items())),
        (
            value.runtime_policy.profile,
            value.runtime_policy.deterministic_algorithms,
            value.runtime_policy.deterministic_warn_only,
            value.runtime_policy.intra_op_threads,
            value.runtime_policy.inter_op_threads,
            value.runtime_policy.mkldnn_deterministic,
            value.runtime_policy.cpu_rng_state,
            value.runtime_policy.metric_accumulators,
        ),
        ledger_identity.sample_ids,
        ledger_identity.run_seed,
        ledger_identity.config_sha256,
        ledger_identity.dataset_sha256,
        ledger_identity.ledger_sha256,
        ledger_identity.sample_ids_sha256,
        ledger_identity.initial_envelope,
    )


def _snapshot_expectations(value: CheckpointExpectations) -> CheckpointExpectations:
    """Rebuild trusted inputs while detecting source changes across the copy."""
    before = _expectations_identity(value)
    source_ledger = value.ledger
    ledger_identity = _ledger_fingerprint(source_ledger)
    try:
        rebuilt_ledger = DataLedger(
            ledger_identity.sample_ids,
            run_seed=ledger_identity.run_seed,
            config_sha256=ledger_identity.config_sha256,
            dataset_sha256=ledger_identity.dataset_sha256,
        )
        snapshot = CheckpointExpectations(
            run_id=value.run_id,
            config_sha256=value.config_sha256,
            dataset_sha256=value.dataset_sha256,
            ledger=rebuilt_ledger,
            model_spec=ModelSpec(),
            optimizer=AdamWHyperparameters(),
            runtime_policy=RuntimePolicy(),
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointExpectationError(
            "expectations changed while their independent snapshot was built"
        ) from error
    try:
        after = _expectations_identity(value)
        snapshot_identity = _expectations_identity(snapshot)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointExpectationError(
            "expectations changed while their independent snapshot was built"
        ) from error
    if value.ledger is not source_ledger or after != before or snapshot_identity != before:
        raise CheckpointExpectationError(
            "expectations changed while their independent snapshot was built"
        )
    return snapshot


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointCandidate:
    """Neutral pre-store-adapter evidence for one commit and resolved dependencies.

    This bundle does not prove installed pathname or locator provenance.  The
    filesystem adapter validates strict names, metadata, canonical bytes, and
    locator digests before supplying candidates to authority selection.
    """

    commit: CheckpointCommit
    manifest: CheckpointManifest
    objects: tuple[TensorObject, ...]

    def __post_init__(self) -> None:
        commit = getattr(self, "commit", None)
        manifest = getattr(self, "manifest", None)
        objects = getattr(self, "objects", None)
        if type(commit) is not CheckpointCommit:
            raise CheckpointCorruptionError("candidate commit must be an exact CheckpointCommit")
        if type(manifest) is not CheckpointManifest:
            raise CheckpointCorruptionError(
                "candidate manifest must be an exact CheckpointManifest"
            )
        if type(objects) is not tuple or not all(type(item) is TensorObject for item in objects):
            raise CheckpointCorruptionError(
                "candidate objects must be an immutable tuple of exact TensorObjects"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class RollbackAnchors:
    """Optional external lower-bound and ancestor rollback evidence."""

    minimum_generation: int | None = None
    required_ancestor_commit_sha256: str | None = None

    def __post_init__(self) -> None:
        _validate_anchors(self)


def _validate_anchors(value: RollbackAnchors) -> None:
    if type(value) is not RollbackAnchors:
        raise CheckpointExpectationError("anchors must be exact RollbackAnchors")
    minimum_generation = getattr(value, "minimum_generation", object())
    required_ancestor = getattr(value, "required_ancestor_commit_sha256", object())
    if minimum_generation is not None:
        _plain_generation(
            minimum_generation,
            name="minimum_generation",
            error_type=CheckpointExpectationError,
        )
    if required_ancestor is not None:
        _digest(
            required_ancestor,
            name="required_ancestor_commit_sha256",
            error_type=CheckpointExpectationError,
        )


def _snapshot_anchors(value: RollbackAnchors) -> RollbackAnchors:
    _validate_anchors(value)
    before = (
        getattr(value, "minimum_generation", None),
        getattr(value, "required_ancestor_commit_sha256", None),
    )
    snapshot = RollbackAnchors(
        minimum_generation=cast(int | None, getattr(value, "minimum_generation", None)),
        required_ancestor_commit_sha256=cast(
            str | None,
            getattr(value, "required_ancestor_commit_sha256", None),
        ),
    )
    _validate_anchors(value)
    after = (
        getattr(value, "minimum_generation", None),
        getattr(value, "required_ancestor_commit_sha256", None),
    )
    if (
        after != before
        or (
            snapshot.minimum_generation,
            snapshot.required_ancestor_commit_sha256,
        )
        != before
    ):
        raise CheckpointExpectationError("rollback anchors changed while being snapshotted")
    return snapshot


@dataclass(frozen=True, slots=True, init=False)
class RecoveryInputSnapshot:
    """Factory-owned independent trusted inputs for one recovery operation."""

    expectations: CheckpointExpectations
    anchors: RollbackAnchors
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError(
            "RecoveryInputSnapshot values are created only by validate_recovery_inputs()"
        )


def _new_recovery_input_snapshot(
    expectations: CheckpointExpectations,
    anchors: RollbackAnchors,
) -> RecoveryInputSnapshot:
    result = object.__new__(RecoveryInputSnapshot)
    object.__setattr__(result, "expectations", expectations)
    object.__setattr__(result, "anchors", anchors)
    object.__setattr__(result, "_seal", _RECOVERY_INPUT_SNAPSHOT_SEAL)
    return result


def _validate_recovery_input_snapshot(value: RecoveryInputSnapshot) -> None:
    if type(value) is not RecoveryInputSnapshot or getattr(value, "_seal", None) is not (
        _RECOVERY_INPUT_SNAPSHOT_SEAL
    ):
        raise CheckpointExpectationError("recovery inputs are not factory-snapshotted")
    expectations = getattr(value, "expectations", None)
    anchors = getattr(value, "anchors", None)
    if type(expectations) is not CheckpointExpectations:
        raise CheckpointExpectationError("recovery expectations snapshot has an invalid type")
    if type(anchors) is not RollbackAnchors:
        raise CheckpointExpectationError("recovery anchor snapshot has an invalid type")
    _validate_expectations(expectations)
    _validate_anchors(anchors)


def validate_recovery_inputs(
    expectations: CheckpointExpectations,
    anchors: RollbackAnchors | None = None,
) -> RecoveryInputSnapshot:
    """Return factory-owned independent expectations and rollback-anchor snapshots."""
    source_identity = _expectations_identity(expectations)
    expectations_snapshot = _snapshot_expectations(expectations)
    anchors_snapshot = _snapshot_anchors(RollbackAnchors() if anchors is None else anchors)
    try:
        final_source_identity = _expectations_identity(expectations)
        snapshot_identity = _expectations_identity(expectations_snapshot)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointExpectationError(
            "expectations changed while their independent snapshot was built"
        ) from error
    if final_source_identity != source_identity or snapshot_identity != source_identity:
        raise CheckpointExpectationError(
            "expectations changed while their independent snapshot was built"
        )
    result = _new_recovery_input_snapshot(expectations_snapshot, anchors_snapshot)
    _validate_recovery_input_snapshot(result)
    return result


@dataclass(frozen=True, slots=True, init=False)
class VerifiedManifest:
    """Factory-only proof binding trusted expectations, objects, and one manifest."""

    manifest: CheckpointManifest
    manifest_sha256: str
    run_id: str
    generation: int
    logical_state_sha256: str
    object_state: ManifestObjectState
    _objects: tuple[TensorObject, ...] = field(repr=False, compare=False)
    _expectations: CheckpointExpectations = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("VerifiedManifest values are created only by verify_manifest()")


def _new_verified_manifest(
    *,
    manifest: CheckpointManifest,
    objects: tuple[TensorObject, ...],
    object_state: ManifestObjectState,
    expectations: CheckpointExpectations,
) -> VerifiedManifest:
    result = object.__new__(VerifiedManifest)
    object.__setattr__(result, "manifest", manifest)
    object.__setattr__(result, "manifest_sha256", manifest_sha256(manifest))
    object.__setattr__(result, "run_id", manifest.run_id)
    object.__setattr__(result, "generation", manifest.generation)
    object.__setattr__(result, "logical_state_sha256", manifest.roots.logical_state_sha256)
    object.__setattr__(result, "object_state", object_state)
    object.__setattr__(result, "_objects", objects)
    object.__setattr__(result, "_expectations", expectations)
    object.__setattr__(result, "_seal", _VERIFIED_MANIFEST_SEAL)
    return result


def _validate_manifest_expectations(
    manifest: CheckpointManifest,
    expectations: CheckpointExpectations,
) -> None:
    _validate_expectations(expectations)
    if type(manifest) is not CheckpointManifest:
        raise CheckpointCorruptionError("manifest must be an exact CheckpointManifest")
    try:
        CheckpointManifest.__post_init__(manifest)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError("manifest no longer satisfies its local schema") from error
    if not hmac.compare_digest(manifest.run_id, expectations.run_id):
        raise CheckpointCorruptionError("manifest run ID does not match expectations")
    if not hmac.compare_digest(manifest.config_sha256, expectations.config_sha256):
        raise CheckpointCorruptionError("manifest configuration does not match expectations")
    if not hmac.compare_digest(manifest.dataset_sha256, expectations.dataset_sha256):
        raise CheckpointCorruptionError("manifest dataset does not match expectations")
    if not hmac.compare_digest(manifest.model_schema_sha256, expectations.model_spec.sha256):
        raise CheckpointCorruptionError("manifest model schema does not match expectations")
    if manifest.optimizer != expectations.optimizer:
        raise CheckpointCorruptionError("manifest optimizer does not match expectations")
    if manifest.runtime_state != expectations.runtime_policy:
        raise CheckpointCorruptionError("manifest runtime policy does not match expectations")
    try:
        cursor = expectations.ledger.decode_cursor(encode_data_cursor(manifest.data_cursor))
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError(
            "manifest data cursor does not belong to the expected ledger"
        ) from error
    if type(cursor) is not LedgerCursor or cursor != manifest.data_cursor.cursor:
        raise CheckpointCorruptionError("manifest data cursor changed during ledger verification")


def _validate_verified_manifest(value: VerifiedManifest, *, recheck_objects: bool) -> None:
    if type(value) is not VerifiedManifest or getattr(value, "_seal", None) is not (
        _VERIFIED_MANIFEST_SEAL
    ):
        raise CheckpointCorruptionError("manifest evidence is not factory-verified")
    manifest = getattr(value, "manifest", None)
    object_state = getattr(value, "object_state", None)
    objects = getattr(value, "_objects", None)
    expectations = getattr(value, "_expectations", None)
    if (
        type(manifest) is not CheckpointManifest
        or type(object_state) is not ManifestObjectState
        or type(objects) is not tuple
        or not all(type(item) is TensorObject for item in objects)
        or type(expectations) is not CheckpointExpectations
    ):
        raise CheckpointCorruptionError("verified manifest evidence has invalid runtime types")
    try:
        _validate_manifest_expectations(manifest, expectations)
    except CheckpointExpectationError as error:
        raise CheckpointCorruptionError(
            "verified manifest trusted expectations were altered"
        ) from error
    try:
        expected_identity = (
            manifest_sha256(manifest),
            manifest.run_id,
            manifest.generation,
            manifest.roots.logical_state_sha256,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError("verified manifest identity no longer validates") from error
    actual_identity = (
        getattr(value, "manifest_sha256", None),
        getattr(value, "run_id", None),
        getattr(value, "generation", None),
        getattr(value, "logical_state_sha256", None),
    )
    if actual_identity != expected_identity:
        raise CheckpointCorruptionError("verified manifest identity fields were altered")
    if recheck_objects:
        try:
            expected_state = validate_manifest_objects(
                manifest,
                objects,
                model_spec=expectations.model_spec,
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise CheckpointCorruptionError(
                "verified manifest object proof no longer validates"
            ) from error
        try:
            ManifestObjectState.__post_init__(object_state)
            state_matches = expected_state == object_state
        except (AttributeError, TypeError, ValueError) as error:
            raise CheckpointCorruptionError(
                "verified manifest object state no longer validates"
            ) from error
        if not state_matches:
            raise CheckpointCorruptionError("verified manifest object state was altered")


def verify_manifest(
    manifest: CheckpointManifest,
    objects: Sequence[TensorObject],
    expectations: CheckpointExpectations,
) -> VerifiedManifest:
    """Bind one manifest to trusted expectations and its complete raw object state."""
    _validate_expectations(expectations)
    _validate_manifest_expectations(manifest, expectations)
    raw_objects = _snapshot_sequence(objects, name="objects")
    if not all(type(item) is TensorObject for item in raw_objects):
        raise CheckpointCorruptionError("objects must contain only exact TensorObject values")
    typed_objects = cast(tuple[TensorObject, ...], raw_objects)
    try:
        state = validate_manifest_objects(
            manifest,
            typed_objects,
            model_spec=expectations.model_spec,
        )
    except (AttributeError, CheckpointSchemaError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError("manifest objects failed complete verification") from error
    if type(state) is not ManifestObjectState:
        raise CheckpointCorruptionError("schema returned an invalid manifest object state")
    return _new_verified_manifest(
        manifest=manifest,
        objects=typed_objects,
        object_state=state,
        expectations=expectations,
    )


def validate_candidate_manifest(
    commit: CheckpointCommit,
    manifest: CheckpointManifest,
    expectations: CheckpointExpectations,
) -> None:
    """Preflight one commit and manifest against trusted inputs without reading objects."""
    _validate_expectations(expectations)
    if type(commit) is not CheckpointCommit:
        raise CheckpointCorruptionError("commit must be an exact CheckpointCommit")
    try:
        run_id_matches = hmac.compare_digest(commit.run_id, expectations.run_id)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError("candidate commit run ID is malformed") from error
    if not run_id_matches:
        raise CheckpointCorruptionError(
            "candidate commit run ID does not match trusted expectations"
        )
    try:
        validate_commit_manifest_link(commit, manifest)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError(
            "candidate commit does not bind its locally validated manifest"
        ) from error
    _validate_manifest_expectations(manifest, expectations)


@dataclass(frozen=True, slots=True, init=False)
class VerifiedCommitNode:
    """Factory-only proof for one commit, manifest, objects, and parent transition."""

    commit: CheckpointCommit
    commit_sha256: str
    verified_manifest: VerifiedManifest
    generation: int
    parent_commit_sha256: str | None
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("VerifiedCommitNode values are created only by verify_commit_node()")


def _new_verified_commit_node(
    *,
    commit: CheckpointCommit,
    verified_manifest: VerifiedManifest,
) -> VerifiedCommitNode:
    result = object.__new__(VerifiedCommitNode)
    object.__setattr__(result, "commit", commit)
    object.__setattr__(result, "commit_sha256", commit_sha256(commit))
    object.__setattr__(result, "verified_manifest", verified_manifest)
    object.__setattr__(result, "generation", commit.generation)
    object.__setattr__(result, "parent_commit_sha256", commit.parent_commit_sha256)
    object.__setattr__(result, "_seal", _VERIFIED_NODE_SEAL)
    return result


def _validate_verified_commit_node(
    value: VerifiedCommitNode,
    *,
    recheck_objects: bool,
) -> None:
    if type(value) is not VerifiedCommitNode or getattr(value, "_seal", None) is not (
        _VERIFIED_NODE_SEAL
    ):
        raise CheckpointCorruptionError("commit node is not factory-verified")
    commit = getattr(value, "commit", None)
    verified_manifest = getattr(value, "verified_manifest", None)
    if type(commit) is not CheckpointCommit:
        raise CheckpointCorruptionError("verified commit node contains an invalid commit")
    if (
        type(verified_manifest) is not VerifiedManifest
        or getattr(verified_manifest, "_seal", None) is not _VERIFIED_MANIFEST_SEAL
    ):
        raise CheckpointCorruptionError("commit node manifest is not factory-verified")
    manifest = getattr(verified_manifest, "manifest", None)
    if type(manifest) is not CheckpointManifest:
        raise CheckpointCorruptionError("verified commit node contains an invalid manifest")
    try:
        validate_commit_manifest_link(commit, manifest)
        expected = (
            commit_sha256(commit),
            commit.generation,
            commit.parent_commit_sha256,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError(
            "verified commit no longer binds its verified manifest"
        ) from error
    actual = (
        getattr(value, "commit_sha256", None),
        getattr(value, "generation", None),
        getattr(value, "parent_commit_sha256", None),
    )
    if actual != expected:
        raise CheckpointCorruptionError("verified commit node identity fields were altered")
    _validate_verified_manifest(verified_manifest, recheck_objects=recheck_objects)


def _validate_commit_transition(
    commit: CheckpointCommit,
    verified_manifest: VerifiedManifest,
    parent: VerifiedCommitNode,
) -> None:
    try:
        validate_commit_manifest_link(
            commit,
            verified_manifest.manifest,
            parent_commit=parent.commit,
            parent_manifest=parent.verified_manifest.manifest,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError("commit parent transition is invalid") from error
    if verified_manifest.manifest.lineage.operation == "offline_reshard" and (
        verified_manifest.object_state.model_chunks
        != parent.verified_manifest.object_state.model_chunks
        or verified_manifest.object_state.optimizer_states
        != parent.verified_manifest.object_state.optimizer_states
    ):
        raise CheckpointCorruptionError("offline_reshard changed exact raw p/m/v state")


def verify_commit_node(
    commit: CheckpointCommit,
    verified_manifest: VerifiedManifest,
    *,
    parent: VerifiedCommitNode | None = None,
) -> VerifiedCommitNode:
    """Prove one commit link, requiring object proof and parent proof when non-genesis."""
    if type(commit) is not CheckpointCommit:
        raise CheckpointCorruptionError("commit must be an exact CheckpointCommit")
    generation = getattr(commit, "generation", None)
    if type(generation) is not int:
        raise CheckpointCorruptionError("commit generation is missing or invalid")
    _validate_verified_manifest(verified_manifest, recheck_objects=True)
    if generation == 0:
        if parent is not None:
            raise CheckpointCorruptionError("genesis commit must not receive parent authority")
        try:
            validate_commit_manifest_link(commit, verified_manifest.manifest)
        except (AttributeError, TypeError, ValueError) as error:
            raise CheckpointCorruptionError(
                "genesis commit does not bind verified state"
            ) from error
        return _new_verified_commit_node(commit=commit, verified_manifest=verified_manifest)

    if parent is None:
        raise CheckpointCorruptionError("non-genesis commit requires verified parent authority")
    _validate_verified_commit_node(parent, recheck_objects=True)
    if _expectations_identity(verified_manifest._expectations) != _expectations_identity(
        parent.verified_manifest._expectations
    ):
        raise CheckpointCorruptionError("parent and child use different trusted expectations")
    _validate_commit_transition(commit, verified_manifest, parent)
    return _new_verified_commit_node(commit=commit, verified_manifest=verified_manifest)


@dataclass(frozen=True, slots=True)
class _PreparedCandidate:
    candidate: CheckpointCandidate
    verified_manifest: VerifiedManifest
    commit_sha256: str


@dataclass(frozen=True, slots=True, init=False)
class SelectedAuthority:
    """The one fully verified, anchored supplied genesis-to-head authority chain."""

    chain: tuple[VerifiedCommitNode, ...]
    head: VerifiedCommitNode
    _expectations: CheckpointExpectations = field(repr=False, compare=False)
    _anchors: RollbackAnchors = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("SelectedAuthority values are created only by select_authority()")

    def node_for_commit(self, digest: str) -> VerifiedCommitNode | None:
        """Return the exact selected chain node for ``digest``, if present."""
        wanted = _digest(digest, name="commit_sha256", error_type=CheckpointCorruptionError)
        for node in self.chain:
            if hmac.compare_digest(node.commit_sha256, wanted):
                return node
        return None


def _new_selected_authority(
    chain: tuple[VerifiedCommitNode, ...],
    expectations: CheckpointExpectations,
    anchors: RollbackAnchors,
) -> SelectedAuthority:
    result = object.__new__(SelectedAuthority)
    object.__setattr__(result, "chain", chain)
    object.__setattr__(result, "head", chain[-1])
    object.__setattr__(result, "_expectations", expectations)
    object.__setattr__(result, "_anchors", anchors)
    object.__setattr__(result, "_seal", _SELECTED_AUTHORITY_SEAL)
    return result


def _validate_selected_authority(value: SelectedAuthority) -> None:
    if type(value) is not SelectedAuthority or getattr(value, "_seal", None) is not (
        _SELECTED_AUTHORITY_SEAL
    ):
        raise CheckpointCorruptionError("authority is not factory-selected")
    chain = getattr(value, "chain", None)
    head = getattr(value, "head", None)
    if (
        type(chain) is not tuple
        or not chain
        or len(chain) > MAX_AUTHORITY_GENERATIONS
        or head is not chain[-1]
    ):
        raise CheckpointCorruptionError("selected authority chain is invalid")
    authority_expectations = getattr(value, "_expectations", None)
    if type(authority_expectations) is not CheckpointExpectations:
        raise CheckpointCorruptionError("selected authority expectations were altered")
    try:
        selected_expectations = _expectations_identity(authority_expectations)
    except (AttributeError, CheckpointExpectationError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError("selected authority expectations were altered") from error
    authority_anchors = getattr(value, "_anchors", None)
    if type(authority_anchors) is not RollbackAnchors:
        raise CheckpointCorruptionError("selected authority rollback anchors were altered")
    try:
        _validate_anchors(authority_anchors)
    except (AttributeError, CheckpointExpectationError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError(
            "selected authority rollback anchors were altered"
        ) from error
    previous: VerifiedCommitNode | None = None
    for expected_generation, node in enumerate(chain):
        _validate_verified_commit_node(node, recheck_objects=True)
        try:
            node_expectations = _expectations_identity(node.verified_manifest._expectations)
        except (AttributeError, CheckpointExpectationError, TypeError, ValueError) as error:
            raise CheckpointCorruptionError(
                "selected authority node expectations were altered"
            ) from error
        if node_expectations != selected_expectations:
            raise CheckpointCorruptionError(
                "selected authority node uses different trusted expectations"
            )
        if node.generation != expected_generation:
            raise CheckpointCorruptionError("selected authority generations are not contiguous")
        if previous is not None:
            if node.parent_commit_sha256 != previous.commit_sha256:
                raise CheckpointCorruptionError("selected authority parent order was altered")
            _validate_commit_transition(node.commit, node.verified_manifest, previous)
        previous = node
    _apply_anchors(value, authority_anchors)


@dataclass(frozen=True, slots=True, init=False)
class EmptyAuthority:
    """Factory-only proof that the supplied commit authority set is empty."""

    _expectations: CheckpointExpectations = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("EmptyAuthority values are created only by select_authority()")


def _new_empty_authority(expectations: CheckpointExpectations) -> EmptyAuthority:
    result = object.__new__(EmptyAuthority)
    object.__setattr__(result, "_expectations", expectations)
    object.__setattr__(result, "_seal", _EMPTY_AUTHORITY_SEAL)
    return result


def _validate_empty_authority(value: EmptyAuthority) -> None:
    if type(value) is not EmptyAuthority or getattr(value, "_seal", None) is not (
        _EMPTY_AUTHORITY_SEAL
    ):
        raise CheckpointCorruptionError("empty authority is not factory-selected")
    expectations = getattr(value, "_expectations", None)
    if type(expectations) is not CheckpointExpectations:
        raise CheckpointCorruptionError("empty authority expectations were altered")
    try:
        _validate_expectations(expectations)
    except (AttributeError, CheckpointExpectationError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError("empty authority expectations were altered") from error


AuthoritySelection: TypeAlias = SelectedAuthority | EmptyAuthority


def _prepare_candidates(
    candidates: tuple[CheckpointCandidate, ...],
    expectations: CheckpointExpectations,
) -> tuple[_PreparedCandidate, ...]:
    preflight: list[tuple[CheckpointCandidate, str]] = []
    for candidate in candidates:
        if type(candidate) is not CheckpointCandidate:
            raise CheckpointCorruptionError(
                "candidates must contain only exact CheckpointCandidate values"
            )
        candidate.__post_init__()
        validate_candidate_manifest(candidate.commit, candidate.manifest, expectations)
        try:
            digest = commit_sha256(candidate.commit)
        except (AttributeError, TypeError, ValueError) as error:
            raise CheckpointCorruptionError(
                "candidate commit digest could not be reproduced after preflight"
            ) from error
        preflight.append((candidate, digest))

    prepared: list[_PreparedCandidate] = []
    for candidate, digest in preflight:
        verified_manifest = verify_manifest(
            candidate.manifest,
            candidate.objects,
            expectations,
        )
        prepared.append(
            _PreparedCandidate(
                candidate=candidate,
                verified_manifest=verified_manifest,
                commit_sha256=digest,
            )
        )
    return tuple(prepared)


def _ordered_prepared_chain(
    prepared: tuple[_PreparedCandidate, ...],
) -> tuple[_PreparedCandidate, ...]:
    by_commit: dict[str, _PreparedCandidate] = {}
    by_generation: dict[int, _PreparedCandidate] = {}
    for item in prepared:
        generation = item.candidate.commit.generation
        if item.commit_sha256 in by_commit:
            raise CheckpointCorruptionError("duplicate supplied commit digest")
        if generation in by_generation:
            raise CheckpointCorruptionError("duplicate supplied commit generation")
        by_commit[item.commit_sha256] = item
        by_generation[generation] = item

    genesis = tuple(item for item in prepared if item.candidate.commit.generation == 0)
    if len(genesis) != 1:
        raise CheckpointCorruptionError("authority graph must contain exactly one genesis")

    parent_by_child: dict[str, str] = {}
    children_by_parent: dict[str, list[str]] = {digest: [] for digest in by_commit}
    for digest, item in by_commit.items():
        commit = item.candidate.commit
        if commit.generation == 0:
            continue
        parent_digest = commit.parent_commit_sha256
        if parent_digest is None or parent_digest not in by_commit:
            raise CheckpointCorruptionError("authority graph has a missing parent commit")
        if hmac.compare_digest(parent_digest, digest):
            raise CheckpointCorruptionError("authority graph contains a self-cycle")
        parent_by_child[digest] = parent_digest
        children_by_parent[parent_digest].append(digest)

    visit_state: dict[str, int] = {}
    for start in by_commit:
        if visit_state.get(start) == 2:
            continue
        path: list[str] = []
        current = start
        while True:
            state = visit_state.get(current, 0)
            if state == 2:
                break
            if state == 1:
                raise CheckpointCorruptionError("authority graph contains a cycle")
            visit_state[current] = 1
            path.append(current)
            next_parent = parent_by_child.get(current)
            if next_parent is None:
                break
            current = next_parent
        for digest in path:
            visit_state[digest] = 2

    for child_digest, parent_digest in parent_by_child.items():
        child = by_commit[child_digest].candidate.commit
        parent = by_commit[parent_digest].candidate.commit
        if parent.generation == MAX_SCHEMA_INTEGER or child.generation != parent.generation + 1:
            raise CheckpointCorruptionError("authority graph generation does not increment by one")
    if any(len(children) > 1 for children in children_by_parent.values()):
        raise CheckpointCorruptionError("authority graph contains a fork")

    heads = tuple(digest for digest, children in children_by_parent.items() if not children)
    if len(heads) != 1:
        raise CheckpointCorruptionError("authority graph must contain exactly one head")
    reverse_chain: list[_PreparedCandidate] = []
    current = heads[0]
    while True:
        reverse_chain.append(by_commit[current])
        next_parent_digest = parent_by_child.get(current)
        if next_parent_digest is None:
            break
        current = next_parent_digest
    ordered = tuple(reversed(reverse_chain))
    if len(ordered) != len(prepared) or ordered[0] is not genesis[0]:
        raise CheckpointCorruptionError("authority graph contains a disconnected commit")
    return ordered


def _apply_anchors(authority: SelectedAuthority, anchors: RollbackAnchors) -> None:
    _validate_anchors(anchors)
    minimum_generation = anchors.minimum_generation
    if minimum_generation is not None and authority.head.generation < minimum_generation:
        raise RollbackDetected("checkpoint head is below minimum_generation")
    required = anchors.required_ancestor_commit_sha256
    if required is not None and authority.node_for_commit(required) is None:
        raise RollbackDetected("required ancestor commit is absent from the selected chain")


def select_authority(
    candidates: Sequence[CheckpointCandidate],
    expectations: CheckpointExpectations,
    anchors: RollbackAnchors | None = None,
) -> AuthoritySelection:
    """Verify every candidate, prove one chain, then apply conjunctive rollback anchors."""
    recovery_inputs = validate_recovery_inputs(expectations, anchors)
    selected_expectations = recovery_inputs.expectations
    selected_anchors = recovery_inputs.anchors
    raw_candidates = _snapshot_sequence(candidates, name="candidates")
    if len(raw_candidates) > MAX_AUTHORITY_GENERATIONS:
        raise CheckpointCorruptionError("authority scan exceeds 65,536 supplied generations")
    if not all(type(item) is CheckpointCandidate for item in raw_candidates):
        raise CheckpointCorruptionError(
            "candidates must contain only exact CheckpointCandidate values"
        )
    typed_candidates = cast(tuple[CheckpointCandidate, ...], raw_candidates)
    if not typed_candidates:
        if (
            selected_anchors.minimum_generation is not None
            or selected_anchors.required_ancestor_commit_sha256 is not None
        ):
            raise RollbackDetected("empty checkpoint authority cannot satisfy rollback anchors")
        return _new_empty_authority(selected_expectations)

    prepared = _prepare_candidates(typed_candidates, selected_expectations)
    ordered_prepared = _ordered_prepared_chain(prepared)
    nodes: list[VerifiedCommitNode] = []
    for item in ordered_prepared:
        parent = nodes[-1] if nodes else None
        nodes.append(
            verify_commit_node(
                item.candidate.commit,
                item.verified_manifest,
                parent=parent,
            )
        )
    authority = _new_selected_authority(
        tuple(nodes),
        selected_expectations,
        selected_anchors,
    )
    _validate_selected_authority(authority)
    return authority


class PointerStatus(StrEnum):
    """Diagnostic status of non-authoritative ``LATEST`` after chain selection."""

    CURRENT = "current"
    STALE = "stale"
    MISSING = "missing"


@dataclass(frozen=True, slots=True, init=False)
class MissingCheckpoint:
    """Explicit recovery result for an unanchored empty store with no LATEST."""

    run_id: str
    config_sha256: str
    dataset_sha256: str
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("MissingCheckpoint values are created only by finalize_recovery()")


def _new_missing_checkpoint(authority: EmptyAuthority) -> MissingCheckpoint:
    result = object.__new__(MissingCheckpoint)
    object.__setattr__(result, "run_id", authority._expectations.run_id)
    object.__setattr__(result, "config_sha256", authority._expectations.config_sha256)
    object.__setattr__(result, "dataset_sha256", authority._expectations.dataset_sha256)
    object.__setattr__(result, "_seal", _MISSING_CHECKPOINT_SEAL)
    return result


@dataclass(frozen=True, slots=True, init=False)
class VerifiedCheckpointHead:
    """Final immutable head returned only after authority and pointer inspection."""

    head: VerifiedCommitNode
    chain: tuple[VerifiedCommitNode, ...]
    pointer_status: PointerStatus
    latest: LatestPointer | None
    _authority: SelectedAuthority = field(repr=False, compare=False)
    _chain_commit_sha256s: tuple[str, ...] = field(repr=False, compare=False)
    _head_commit_sha256: str = field(repr=False, compare=False)
    _pointer_status_snapshot: PointerStatus = field(repr=False, compare=False)
    _latest_bytes: bytes | None = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("VerifiedCheckpointHead values are created only by finalize_recovery()")

    @property
    def manifest(self) -> CheckpointManifest:
        """Return the fully verified selected manifest."""
        return self.head.verified_manifest.manifest

    @property
    def object_state(self) -> ManifestObjectState:
        """Return the selected head's immutable raw model and optimizer state."""
        return self.head.verified_manifest.object_state


def _new_verified_head(
    authority: SelectedAuthority,
    *,
    pointer_status: PointerStatus,
    latest: LatestPointer | None,
) -> VerifiedCheckpointHead:
    result = object.__new__(VerifiedCheckpointHead)
    object.__setattr__(result, "head", authority.head)
    object.__setattr__(result, "chain", authority.chain)
    object.__setattr__(result, "pointer_status", pointer_status)
    object.__setattr__(result, "latest", latest)
    object.__setattr__(result, "_authority", authority)
    object.__setattr__(
        result,
        "_chain_commit_sha256s",
        tuple(node.commit_sha256 for node in authority.chain),
    )
    object.__setattr__(result, "_head_commit_sha256", authority.head.commit_sha256)
    object.__setattr__(result, "_pointer_status_snapshot", pointer_status)
    object.__setattr__(result, "_latest_bytes", None if latest is None else encode_latest(latest))
    object.__setattr__(result, "_seal", _VERIFIED_HEAD_SEAL)
    return result


RecoveryResult: TypeAlias = MissingCheckpoint | VerifiedCheckpointHead
LatestInput: TypeAlias = LatestPointer | bytes | None


def _decode_latest_input(latest: LatestInput) -> LatestPointer | None:
    if latest is None:
        return None
    if type(latest) is bytes:
        try:
            return decode_latest(latest)
        except (AttributeError, ValueError) as error:
            raise CheckpointCorruptionError("LATEST is malformed or non-canonical") from error
    if type(latest) is not LatestPointer:
        raise CheckpointCorruptionError("LATEST must be exact bytes, LatestPointer, or absent")
    try:
        encode_latest(latest)
    except (AttributeError, ValueError) as error:
        raise CheckpointCorruptionError("LATEST is malformed") from error
    return latest


def finalize_recovery(authority: AuthoritySelection, latest: LatestInput) -> RecoveryResult:
    """Inspect LATEST only after authority selection and return the final recovery result."""
    if type(authority) is EmptyAuthority:
        _validate_empty_authority(authority)
        if latest is not None:
            raise CheckpointCorruptionError("an empty checkpoint authority must not have LATEST")
        return _new_missing_checkpoint(authority)
    if type(authority) is not SelectedAuthority:
        raise CheckpointCorruptionError("recovery requires factory-selected authority")
    _validate_selected_authority(authority)
    pointer = _decode_latest_input(latest)
    if pointer is None:
        return _new_verified_head(
            authority,
            pointer_status=PointerStatus.MISSING,
            latest=None,
        )

    node = authority.node_for_commit(pointer.commit_sha256)
    if node is None:
        raise CheckpointCorruptionError("LATEST identifies no commit in the selected authority")
    try:
        validate_latest_link(
            pointer,
            node.commit,
            node.verified_manifest.manifest,
        )
    except (AttributeError, ValueError) as error:
        raise CheckpointCorruptionError(
            "LATEST fields do not identify one exact selected authority node"
        ) from error
    status = PointerStatus.CURRENT if node is authority.head else PointerStatus.STALE
    return _new_verified_head(authority, pointer_status=status, latest=pointer)


def validate_verified_checkpoint_head(
    value: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
) -> VerifiedCheckpointHead:
    """Revalidate and independently rebuild one factory-returned recovery head.

    Frozen dataclasses are not an integrity boundary against low-level attribute
    replacement. Retained authority plus creation-time mirrors detect ordinary
    post-return corruption before downstream code consumes recovered bytes.
    Rollback resistance against malicious in-process replacement still requires
    a fresh store recovery under caller-owned external anchors.
    """
    if type(value) is not VerifiedCheckpointHead or getattr(value, "_seal", None) is not (
        _VERIFIED_HEAD_SEAL
    ):
        raise CheckpointCorruptionError("checkpoint head is not factory-verified")
    authority = getattr(value, "_authority", None)
    if type(authority) is not SelectedAuthority:
        raise CheckpointCorruptionError("checkpoint head selected authority was altered")
    _validate_selected_authority(authority)
    try:
        authority_chain_digests = tuple(node.commit_sha256 for node in authority.chain)
        retained_chain_digests = getattr(value, "_chain_commit_sha256s", None)
        retained_head_digest = getattr(value, "_head_commit_sha256", None)
        retained_pointer_status = getattr(value, "_pointer_status_snapshot", None)
        retained_latest_bytes = getattr(value, "_latest_bytes", None)
        current_latest_bytes = None if value.latest is None else encode_latest(value.latest)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError(
            "checkpoint head creation-time identity was altered"
        ) from error
    if (
        type(retained_chain_digests) is not tuple
        or authority_chain_digests != retained_chain_digests
        or retained_head_digest != authority.head.commit_sha256
        or retained_pointer_status is not value.pointer_status
        or retained_latest_bytes != current_latest_bytes
    ):
        raise CheckpointCorruptionError("checkpoint head creation-time identity was altered")
    try:
        supplied_identity = _expectations_identity(expectations)
        authority_identity = _expectations_identity(authority._expectations)
    except (AttributeError, CheckpointExpectationError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError(
            "checkpoint head expectations could not be revalidated"
        ) from error
    if supplied_identity != authority_identity:
        raise CheckpointCorruptionError("checkpoint head belongs to different expectations")
    if value.chain is not authority.chain or value.head is not authority.head:
        raise CheckpointCorruptionError("checkpoint head or chain was altered after recovery")
    try:
        rebuilt = finalize_recovery(authority, value.latest)
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointCorruptionError(
            "checkpoint head pointer evidence was altered after recovery"
        ) from error
    if type(rebuilt) is not VerifiedCheckpointHead:
        raise CheckpointCorruptionError("checkpoint head unexpectedly rebuilt as missing")
    if (
        rebuilt.pointer_status is not value.pointer_status
        or rebuilt.latest != value.latest
        or rebuilt.head is not authority.head
        or rebuilt.chain is not authority.chain
    ):
        raise CheckpointCorruptionError("checkpoint head diagnostics were altered after recovery")
    return rebuilt


__all__ = [
    "MAX_AUTHORITY_GENERATIONS",
    "AuthoritySelection",
    "CheckpointAuthorityError",
    "CheckpointCandidate",
    "CheckpointCorruptionError",
    "CheckpointExpectationError",
    "CheckpointExpectations",
    "EmptyAuthority",
    "LatestInput",
    "MissingCheckpoint",
    "PointerStatus",
    "RecoveryInputSnapshot",
    "RecoveryResult",
    "RollbackAnchors",
    "RollbackDetected",
    "SelectedAuthority",
    "VerifiedCheckpointHead",
    "VerifiedCommitNode",
    "VerifiedManifest",
    "finalize_recovery",
    "select_authority",
    "validate_candidate_manifest",
    "validate_recovery_inputs",
    "validate_verified_checkpoint_head",
    "verify_commit_node",
    "verify_manifest",
]
