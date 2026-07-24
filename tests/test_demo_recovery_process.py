from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError, fields, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from helpers.checkpoint_fixture import (
    initialize_store_root,
    install_candidate,
    install_latest,
    make_candidate,
    make_latest,
)

import shardlift.demo_recovery_process as process_module
import shardlift.fashion_mnist as fashion_mnist_module
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.checkpoint_authority import CheckpointExpectations
from shardlift.checkpoint_schema import commit_sha256, manifest_sha256
from shardlift.demo_recovery_process import (
    EXIT_RUNTIME_FAILURE,
    EXIT_SUCCESS,
    EXIT_USAGE_ERROR,
    RECOVERY_CONFIG_MAX_BYTES,
    RECOVERY_CONFIG_SCHEMA,
    RECOVERY_EVIDENCE_MAX_BYTES,
    RECOVERY_EVIDENCE_SCHEMA,
    DemoRecoveryConfig,
    DemoRecoveryEvidence,
    DemoRecoveryProcessError,
    DemoRecoveryProcessUsageError,
    decode_recovery_config,
    decode_recovery_evidence,
    encode_recovery_config,
    encode_recovery_evidence,
    main,
    recovery_argv,
    recovery_config_sha256,
    validate_recovery_evidence,
)
from shardlift.fashion_mnist import FASHION_MNIST_COMMIT, FashionMNISTSplit
from shardlift.killer_demo import DemoCrashBarrier
from shardlift.ledger import DataLedger, LedgerCursor, step_cursor_sha256
from shardlift.workload import FashionMNISTWorkload


def _config(tmp_path: Path, **changes: object) -> DemoRecoveryConfig:
    values: dict[str, object] = {
        "barrier": DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
        "checkpoint_root": tmp_path / "checkpoint",
        "cache_directory": tmp_path / "cache",
        "run_id": "a" * 64,
        "run_seed": 211,
        "model_seed": 307,
        "subset_count": 9_600,
        "dataset_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "workload_sha256": "d" * 64,
        "minimum_generation": 0,
        "required_ancestor_commit_sha256": "e" * 64,
        "genesis_commit_sha256": "e" * 64,
        "genesis_manifest_sha256": "f" * 64,
        "expected_generation": 0,
        "expected_global_step": 1,
        "expected_world_size": 4,
        "expected_pointer_status": "current",
        "expected_commit_sha256": "e" * 64,
        "expected_manifest_sha256": "f" * 64,
        "expected_logical_state_sha256": "1" * 64,
        "expected_latest_commit_sha256": "e" * 64,
        "expected_latest_manifest_sha256": "f" * 64,
        "expected_replayed_batches": 1,
    }
    values.update(changes)
    return DemoRecoveryConfig(**values)  # type: ignore[arg-type]


def _postrename_config(tmp_path: Path, **changes: object) -> DemoRecoveryConfig:
    values: dict[str, object] = {
        "barrier": DemoCrashBarrier.COMMIT_AFTER_RENAME,
        "minimum_generation": 1,
        "required_ancestor_commit_sha256": "2" * 64,
        "expected_generation": 1,
        "expected_global_step": 2,
        "expected_pointer_status": "stale",
        "expected_commit_sha256": "2" * 64,
        "expected_manifest_sha256": "3" * 64,
        "expected_replayed_batches": 0,
    }
    values.update(changes)
    return _config(tmp_path, **values)


def _config_document(config: DemoRecoveryConfig) -> dict[str, JSONValue]:
    decoded = decode_canonical_json(encode_recovery_config(config))
    assert type(decoded) is dict
    return decoded


def _evidence(**changes: object) -> DemoRecoveryEvidence:
    values: dict[str, object] = {
        "process_pid": 123,
        "barrier": DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
        "recovery_config_sha256": "3" * 64,
        "run_id": "a" * 64,
        "dataset_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "workload_sha256": "d" * 64,
        "minimum_generation": 0,
        "required_ancestor_commit_sha256": "e" * 64,
        "genesis_commit_sha256": "e" * 64,
        "genesis_manifest_sha256": "f" * 64,
        "generation": 0,
        "global_step": 1,
        "world_size": 4,
        "pointer_status": "current",
        "commit_sha256": "e" * 64,
        "manifest_sha256": "f" * 64,
        "logical_state_sha256": "1" * 64,
        "cursor_epoch": 0,
        "cursor_batch": 1,
        "cursor_sha256": "2" * 64,
        "replayed_batches": 1,
        "chain_length": 1,
        "latest_generation": 0,
        "latest_commit_sha256": "e" * 64,
        "latest_manifest_sha256": "f" * 64,
    }
    values.update(changes)
    return DemoRecoveryEvidence(**values)  # type: ignore[arg-type]


def _evidence_document(evidence: DemoRecoveryEvidence) -> dict[str, JSONValue]:
    decoded = decode_canonical_json(encode_recovery_evidence(evidence))
    assert type(decoded) is dict
    return decoded


def _bound_evidence(config: DemoRecoveryConfig, *, process_pid: int = 123) -> DemoRecoveryEvidence:
    ledger = DataLedger(
        tuple(range(config.subset_count)),
        run_seed=config.run_seed,
        dataset_sha256=config.dataset_sha256,
        config_sha256=config.config_sha256,
    )
    cursor = DataLedger.initial_cursor()
    for _ in range(config.expected_global_step):
        cursor = ledger.next_cursor(cursor)
    return DemoRecoveryEvidence(
        process_pid=process_pid,
        barrier=config.barrier,
        recovery_config_sha256=recovery_config_sha256(config),
        run_id=config.run_id,
        dataset_sha256=config.dataset_sha256,
        config_sha256=config.config_sha256,
        workload_sha256=config.workload_sha256,
        minimum_generation=config.minimum_generation,
        required_ancestor_commit_sha256=config.required_ancestor_commit_sha256,
        genesis_commit_sha256=config.genesis_commit_sha256,
        genesis_manifest_sha256=config.genesis_manifest_sha256,
        generation=config.expected_generation,
        global_step=config.expected_global_step,
        world_size=config.expected_world_size,
        pointer_status=config.expected_pointer_status,
        commit_sha256=config.expected_commit_sha256,
        manifest_sha256=config.expected_manifest_sha256,
        logical_state_sha256=config.expected_logical_state_sha256,
        cursor_epoch=cursor.epoch,
        cursor_batch=cursor.batch,
        cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        replayed_batches=config.expected_replayed_batches,
        chain_length=config.expected_generation + 1,
        latest_generation=0,
        latest_commit_sha256=config.expected_latest_commit_sha256,
        latest_manifest_sha256=config.expected_latest_manifest_sha256,
    )


def test_recovery_config_has_one_closed_canonical_round_trip(tmp_path: Path) -> None:
    config = _config(tmp_path)
    encoded = encode_recovery_config(config)

    assert decode_recovery_config(encoded) == config
    assert encode_recovery_config(decode_recovery_config(encoded)) == encoded
    assert _config_document(config) == {
        "schema": RECOVERY_CONFIG_SCHEMA,
        "barrier": DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC.value,
        "checkpoint_root": str(tmp_path / "checkpoint"),
        "cache_directory": str(tmp_path / "cache"),
        "run_id": "a" * 64,
        "run_seed": 211,
        "model_seed": 307,
        "subset_count": 9_600,
        "dataset_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "workload_sha256": "d" * 64,
        "minimum_generation": 0,
        "required_ancestor_commit_sha256": "e" * 64,
        "genesis_commit_sha256": "e" * 64,
        "genesis_manifest_sha256": "f" * 64,
        "expected_generation": 0,
        "expected_global_step": 1,
        "expected_world_size": 4,
        "expected_pointer_status": "current",
        "expected_commit_sha256": "e" * 64,
        "expected_manifest_sha256": "f" * 64,
        "expected_logical_state_sha256": "1" * 64,
        "expected_latest_commit_sha256": "e" * 64,
        "expected_latest_manifest_sha256": "f" * 64,
        "expected_replayed_batches": 1,
    }
    with pytest.raises(FrozenInstanceError):
        config.run_seed = 1  # type: ignore[misc]


def test_postrename_config_is_the_only_other_crash_outcome(tmp_path: Path) -> None:
    config = _postrename_config(tmp_path)
    assert decode_recovery_config(encode_recovery_config(config)) == config


def test_recovery_config_digest_hashes_exact_canonical_bytes(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert recovery_config_sha256(config) == sha256(encode_recovery_config(config)).hexdigest()
    assert recovery_config_sha256(config) != recovery_config_sha256(_postrename_config(tmp_path))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"checkpoint_root": "relative"}, "checkpoint_root"),
        ({"cache_directory": 7}, "cache_directory"),
        ({"barrier": "commit-after-file-fsync"}, "barrier"),
        ({"subset_count": True}, "subset_count"),
        ({"run_seed": True}, "run_seed"),
        ({"model_seed": 1 << 63}, "model_seed"),
        ({"minimum_generation": True}, "minimum_generation"),
        ({"expected_generation": True}, "expected_generation"),
        ({"expected_global_step": True}, "expected_global_step"),
        ({"expected_world_size": True}, "expected_world_size"),
        ({"expected_replayed_batches": True}, "expected_replayed_batches"),
        ({"expected_pointer_status": True}, "expected_pointer_status"),
        ({"run_id": "A" * 64}, "run_id"),
        ({"expected_manifest_sha256": "0" * 63}, "expected_manifest_sha256"),
    ],
)
def test_recovery_config_rejects_noncanonical_fields_and_bool_integers(
    tmp_path: Path,
    changes: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match=match):
        _config(tmp_path, **changes)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"minimum_generation": 1}, "minimum_generation"),
        ({"expected_global_step": 2}, "barrier"),
        ({"expected_pointer_status": "stale"}, "barrier"),
        ({"expected_replayed_batches": 0}, "barrier"),
        ({"required_ancestor_commit_sha256": "3" * 64}, "rollback ancestor"),
        ({"expected_latest_commit_sha256": "4" * 64}, "LATEST"),
        ({"genesis_manifest_sha256": "4" * 64}, "LATEST"),
    ],
)
def test_config_rejects_internally_inconsistent_crash_claims(
    tmp_path: Path,
    changes: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match=match):
        _config(tmp_path, **changes)


@pytest.mark.parametrize(
    ("checkpoint_suffix", "cache_suffix"),
    [
        ("shared", "shared"),
        ("shared", "shared/cache"),
        ("shared/checkpoint", "shared"),
    ],
)
def test_recovery_config_rejects_lexically_overlapping_roots(
    tmp_path: Path,
    checkpoint_suffix: str,
    cache_suffix: str,
) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="contain one another"):
        _config(
            tmp_path,
            checkpoint_root=tmp_path / checkpoint_suffix,
            cache_directory=tmp_path / cache_suffix,
        )


def test_recovery_config_rejects_resolved_aliases_but_allows_siblings(
    tmp_path: Path,
) -> None:
    physical = tmp_path / "physical"
    physical.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(physical, target_is_directory=True)

    overlapping_pairs = (
        (alias / "authority", physical / "authority"),
        (alias / "authority", physical / "authority" / "cache"),
        (alias / "authority" / "checkpoint", physical / "authority"),
    )
    for checkpoint_root, cache_directory in overlapping_pairs:
        with pytest.raises(DemoRecoveryProcessUsageError, match="contain one another"):
            _config(
                tmp_path,
                checkpoint_root=checkpoint_root,
                cache_directory=cache_directory,
            )

    config = _config(
        tmp_path,
        checkpoint_root=alias / "checkpoint",
        cache_directory=physical / "cache",
    )
    assert config.checkpoint_root == alias / "checkpoint"
    assert config.cache_directory == physical / "cache"


def test_recovery_config_normalizes_path_resolution_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_resolution(self: Path, *, strict: bool = False) -> Path:
        del self, strict
        raise OSError("synthetic resolution failure")

    monkeypatch.setattr(Path, "resolve", fail_resolution)
    with pytest.raises(DemoRecoveryProcessUsageError, match="resolved safely"):
        _config(tmp_path)


def test_path_guards_reject_empty_oversized_and_unencodable_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="non-empty"):
        process_module._path("", name="path")
    with pytest.raises(DemoRecoveryProcessUsageError, match="byte budget"):
        process_module._path("/" + "a" * 4_097, name="path")

    def unencodable(value: str) -> bytes:
        raise UnicodeEncodeError("utf-8", value, 0, 1, "test")

    monkeypatch.setattr(os, "fsencode", unencodable)
    with pytest.raises(DemoRecoveryProcessUsageError, match="filesystem-encodable"):
        process_module._path("/absolute", name="path")


def test_exact_runtime_types_and_subset_shape_are_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="exact type"):
        DemoRecoveryConfig.__post_init__(cast(DemoRecoveryConfig, object()))
    with pytest.raises(DemoRecoveryProcessUsageError, match="exact type"):
        DemoRecoveryEvidence.__post_init__(cast(DemoRecoveryEvidence, object()))
    with pytest.raises(DemoRecoveryProcessUsageError, match="divisible"):
        _config(tmp_path, subset_count=97)
    assert (
        process_module._barrier(
            DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
            name="barrier",
        )
        is DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC
    )
    with pytest.raises(DemoRecoveryProcessUsageError, match="barrier"):
        process_module._barrier("not-a-barrier", name="barrier")


def test_config_rejects_selected_genesis_identity_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="selected and genesis"):
        _config(
            tmp_path,
            required_ancestor_commit_sha256="2" * 64,
            expected_commit_sha256="2" * 64,
        )
    with pytest.raises(DemoRecoveryProcessUsageError, match="generation-one"):
        _postrename_config(
            tmp_path,
            required_ancestor_commit_sha256="e" * 64,
            expected_commit_sha256="e" * 64,
        )


def test_encoder_revalidates_a_deliberately_changed_frozen_config(tmp_path: Path) -> None:
    config = _config(tmp_path)
    object.__setattr__(config, "expected_global_step", 2)
    with pytest.raises(DemoRecoveryProcessUsageError, match="barrier"):
        encode_recovery_config(config)


@pytest.mark.parametrize("document", ["config", "evidence"])
def test_encoders_translate_unexpected_canonical_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    document: str,
) -> None:
    config = _config(tmp_path)
    evidence = _evidence()

    def fail(*args: object, **kwargs: object) -> bytes:
        del args, kwargs
        raise TypeError("synthetic canonical failure")

    monkeypatch.setattr(process_module, "encode_canonical_json", fail)
    if document == "config":
        with pytest.raises(DemoRecoveryProcessUsageError, match="config cannot"):
            encode_recovery_config(config)
    else:
        with pytest.raises(DemoRecoveryProcessUsageError, match="evidence cannot"):
            encode_recovery_evidence(evidence)


@pytest.mark.parametrize(
    "config",
    [
        lambda path: _config(path, barrier=DemoCrashBarrier.COMMIT_AFTER_RENAME),
        lambda path: _postrename_config(path, barrier=DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC),
    ],
)
def test_barrier_cannot_mislabel_an_otherwise_coherent_outcome(
    tmp_path: Path,
    config: Callable[[Path], DemoRecoveryConfig],
) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="barrier"):
        config(tmp_path)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda document: document.update({"extra": 1}), "closed"),
        (lambda document: document.pop("run_id"), "closed"),
        (lambda document: document.__setitem__("schema", "v2"), "unsupported"),
        (lambda document: document.__setitem__("barrier", True), "barrier"),
        (lambda document: document.__setitem__("run_seed", True), "run_seed"),
        (
            lambda document: document.__setitem__("checkpoint_root", "relative"),
            "checkpoint_root",
        ),
        (
            lambda document: document.__setitem__(
                "cache_directory",
                str(document["checkpoint_root"]) + "/cache",
            ),
            "contain one another",
        ),
    ],
)
def test_config_decoder_rejects_every_closed_schema_violation(
    tmp_path: Path,
    mutation: Callable[[dict[str, JSONValue]], object],
    match: str,
) -> None:
    document = _config_document(_config(tmp_path))
    mutation(document)
    with pytest.raises(DemoRecoveryProcessUsageError, match=match):
        decode_recovery_config(encode_canonical_json(document))


@pytest.mark.parametrize(
    "encoded",
    [
        b"",
        b"{}\n",
        b'{"schema":"duplicate","schema":"duplicate"}',
        b"x" * (RECOVERY_CONFIG_MAX_BYTES + 1),
    ],
)
def test_config_decoder_rejects_empty_noncanonical_duplicate_and_oversized_bytes(
    encoded: bytes,
) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError):
        decode_recovery_config(encoded)


def test_evidence_has_one_closed_canonical_round_trip() -> None:
    evidence = _evidence()
    encoded = encode_recovery_evidence(evidence)

    assert decode_recovery_evidence(encoded) == evidence
    assert encode_recovery_evidence(decode_recovery_evidence(encoded)) == encoded
    assert _evidence_document(evidence)["schema"] == RECOVERY_EVIDENCE_SCHEMA


def test_evidence_rejects_barrier_latest_and_genesis_identity_edge_cases(
    tmp_path: Path,
) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="barrier"):
        _evidence(barrier="commit-after-file-fsync")
    with pytest.raises(DemoRecoveryProcessUsageError, match="latest_generation"):
        _evidence(latest_generation=1)

    postrename = _bound_evidence(_postrename_config(tmp_path))
    with pytest.raises(DemoRecoveryProcessUsageError, match="generation-one"):
        replace(
            postrename,
            required_ancestor_commit_sha256=postrename.genesis_commit_sha256,
            commit_sha256=postrename.genesis_commit_sha256,
        )


def test_evidence_encoder_revalidates_a_deliberately_changed_frozen_value() -> None:
    evidence = _evidence()
    object.__setattr__(evidence, "global_step", 2)
    with pytest.raises(DemoRecoveryProcessUsageError, match="barrier"):
        encode_recovery_evidence(evidence)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("process_pid", True),
        ("minimum_generation", True),
        ("generation", True),
        ("global_step", True),
        ("world_size", True),
        ("cursor_epoch", True),
        ("cursor_batch", True),
        ("replayed_batches", True),
        ("chain_length", True),
        ("latest_generation", True),
    ],
)
def test_evidence_rejects_bool_for_every_integer_field(field: str, value: object) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match=field):
        _evidence(**{field: value})


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda document: document.update({"extra": 1}), "closed"),
        (lambda document: document.pop("commit_sha256"), "closed"),
        (lambda document: document.__setitem__("schema", "v2"), "unsupported"),
        (lambda document: document.__setitem__("barrier", True), "barrier"),
        (lambda document: document.__setitem__("global_step", True), "global_step"),
    ],
)
def test_evidence_decoder_rejects_closed_schema_and_exact_type_violations(
    mutation: Callable[[dict[str, JSONValue]], object],
    match: str,
) -> None:
    document = _evidence_document(_evidence())
    mutation(document)
    with pytest.raises(DemoRecoveryProcessUsageError, match=match):
        decode_recovery_evidence(encode_canonical_json(document))


@pytest.mark.parametrize(
    "encoded",
    [b"", b"{}\n", b"x" * (RECOVERY_EVIDENCE_MAX_BYTES + 1)],
)
def test_evidence_decoder_enforces_its_byte_and_canonical_limits(encoded: bytes) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError):
        decode_recovery_evidence(encoded)


@pytest.mark.parametrize("postrename", [False, True])
def test_parent_binder_accepts_only_exact_config_and_observed_pid(
    tmp_path: Path,
    postrename: bool,
) -> None:
    config = _postrename_config(tmp_path) if postrename else _config(tmp_path)
    evidence = _bound_evidence(config, process_pid=321)

    assert validate_recovery_evidence(evidence, config, 321) is evidence
    with pytest.raises(DemoRecoveryProcessError, match="differs"):
        validate_recovery_evidence(evidence, config, 322)


def test_parent_binder_rejects_wrong_runtime_types_and_pid(tmp_path: Path) -> None:
    config = _config(tmp_path)
    evidence = _bound_evidence(config)
    with pytest.raises(DemoRecoveryProcessError, match="evidence must use"):
        validate_recovery_evidence(cast(DemoRecoveryEvidence, object()), config, 123)
    with pytest.raises(DemoRecoveryProcessError, match="config must use"):
        validate_recovery_evidence(evidence, cast(DemoRecoveryConfig, object()), 123)
    with pytest.raises(DemoRecoveryProcessError, match="bound"):
        validate_recovery_evidence(evidence, config, True)


def test_parent_binder_checks_every_evidence_field(tmp_path: Path) -> None:
    config = _config(tmp_path)
    original = _bound_evidence(config)

    for definition in fields(DemoRecoveryEvidence):
        evidence = _bound_evidence(config)
        current = getattr(evidence, definition.name)
        if type(current) is DemoCrashBarrier:
            changed: object = DemoCrashBarrier.COMMIT_AFTER_RENAME
        elif type(current) is int:
            changed = current + 1
        elif definition.name == "pointer_status":
            changed = "stale"
        else:
            changed = "0" * 64 if current != "0" * 64 else "1" * 64
        object.__setattr__(evidence, definition.name, changed)
        with pytest.raises(DemoRecoveryProcessError):
            validate_recovery_evidence(evidence, config, original.process_pid)


def test_decoder_is_structural_and_binder_rejects_impossible_cursor(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    cursor_epoch = 1
    cursor_batch = 1
    impossible = replace(
        _bound_evidence(config),
        cursor_epoch=cursor_epoch,
        cursor_batch=cursor_batch,
        cursor_sha256=step_cursor_sha256(epoch=cursor_epoch, batch=cursor_batch),
    )

    decoded = decode_recovery_evidence(encode_recovery_evidence(impossible))
    assert decoded == impossible
    with pytest.raises(DemoRecoveryProcessError, match="differs"):
        validate_recovery_evidence(decoded, config, decoded.process_pid)


def test_parent_binder_rejects_wrong_config_hash_and_genesis_latest_binding(
    tmp_path: Path,
) -> None:
    config = _postrename_config(tmp_path)
    evidence = _bound_evidence(config)
    wrong_hash = replace(evidence, recovery_config_sha256="0" * 64)
    with pytest.raises(DemoRecoveryProcessError, match="differs"):
        validate_recovery_evidence(wrong_hash, config, evidence.process_pid)

    object.__setattr__(evidence, "latest_commit_sha256", "4" * 64)
    with pytest.raises(DemoRecoveryProcessError):
        validate_recovery_evidence(evidence, config, evidence.process_pid)


def test_exact_direct_exec_argv_contains_only_one_canonical_config(tmp_path: Path) -> None:
    config = _config(tmp_path)
    argv = recovery_argv(config)

    assert argv == (
        sys.executable,
        "-I",
        "-B",
        "-m",
        "shardlift.demo_recovery_process",
        "--config-hex",
        encode_recovery_config(config).hex(),
    )
    assert process_module._arguments(argv[-2:]) == config
    assert "tensor" not in " ".join(argv)
    assert "manifest" not in " ".join(argv[:-1])
    with pytest.raises(DemoRecoveryProcessUsageError, match="argument vector"):
        process_module._arguments([argv[-1], "--config-hex"])
    with pytest.raises(DemoRecoveryProcessUsageError, match="argument vector"):
        process_module._arguments([*argv[-2:], "secret"])


@pytest.mark.parametrize("raw", ["", "0", "AA", "abc", "00" * 8_193])
def test_config_hex_is_bounded_even_length_lowercase(raw: str) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="hexadecimal"):
        process_module._config_hex(raw)


def test_internal_failure_and_output_guards_cover_defensive_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(DemoRecoveryProcessError, match="sentinel"):
        process_module._require(False, "sentinel")
    with pytest.raises(DemoRecoveryProcessUsageError, match="exact type"):
        process_module._recover(cast(DemoRecoveryConfig, object()))

    isolated_sys = SimpleNamespace(
        flags=SimpleNamespace(isolated=1),
        dont_write_bytecode=True,
    )
    monkeypatch.setattr(process_module, "sys", isolated_sys)
    process_module._require_isolated_invocation()

    def no_progress(descriptor: int, encoded: bytes) -> int:
        del descriptor, encoded
        return 0

    monkeypatch.setattr(os, "write", no_progress)
    with pytest.raises(DemoRecoveryProcessError, match="no progress"):
        process_module._stdout(b"evidence")

    def broken_output(descriptor: int, encoded: bytes) -> int:
        del descriptor, encoded
        raise OSError("closed")

    monkeypatch.setattr(os, "write", broken_output)
    process_module._stderr(f"hidden-{tmp_path.name}")


def test_nonisolated_in_process_invocation_fails_before_recovery(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    encoded = encode_recovery_config(_config(tmp_path))

    assert main(["--config-hex", encoded.hex()]) == EXIT_USAGE_ERROR
    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == "shardlift-demo-recovery: invalid invocation\n"


def test_main_emits_only_canonical_evidence_on_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfdbinary: pytest.CaptureFixture[bytes],
) -> None:
    config = _config(tmp_path)
    evidence = _bound_evidence(config, process_pid=os.getpid())
    monkeypatch.setattr(process_module, "_require_isolated_invocation", lambda: None)
    monkeypatch.setattr(process_module, "_recover", lambda observed: evidence)

    assert main(["--config-hex", encode_recovery_config(config).hex()]) == EXIT_SUCCESS
    captured = capfdbinary.readouterr()
    assert captured.out == encode_recovery_evidence(evidence)
    assert captured.err == b""


@pytest.mark.parametrize("failure", ["pid", "config"])
def test_main_rejects_unbound_evidence_before_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfdbinary: pytest.CaptureFixture[bytes],
    failure: str,
) -> None:
    config = _config(tmp_path)
    evidence = _bound_evidence(config, process_pid=os.getpid())
    if failure == "pid":
        evidence = replace(evidence, process_pid=os.getpid() + 1)
    else:
        evidence = replace(evidence, recovery_config_sha256="0" * 64)
    monkeypatch.setattr(process_module, "_require_isolated_invocation", lambda: None)
    monkeypatch.setattr(process_module, "_recover", lambda observed: evidence)

    assert main(["--config-hex", encode_recovery_config(config).hex()]) == EXIT_RUNTIME_FAILURE
    captured = capfdbinary.readouterr()
    assert captured.out == b""
    assert captured.err == b"shardlift-demo-recovery: runtime failure\n"


def test_main_runtime_failure_is_generic_bounded_and_does_not_leak_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfdbinary: pytest.CaptureFixture[bytes],
) -> None:
    secret_path = tmp_path / "secret-marker"
    config = _config(tmp_path, checkpoint_root=secret_path)
    monkeypatch.setattr(process_module, "_require_isolated_invocation", lambda: None)

    def fail(observed: DemoRecoveryConfig) -> DemoRecoveryEvidence:
        raise RuntimeError(f"do not leak {observed.checkpoint_root}")

    monkeypatch.setattr(process_module, "_recover", fail)

    assert main(["--config-hex", encode_recovery_config(config).hex()]) == EXIT_RUNTIME_FAILURE
    captured = capfdbinary.readouterr()
    assert captured.out == b""
    assert captured.err == b"shardlift-demo-recovery: runtime failure\n"
    assert os.fsencode(secret_path) not in captured.err


def test_isolated_invalid_invocation_is_bounded_and_has_no_traceback(tmp_path: Path) -> None:
    secret = "must-not-be-echoed"
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "shardlift.demo_recovery_process",
            "--config-hex",
            secret,
        ],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=30.0,
    )

    assert completed.returncode == EXIT_USAGE_ERROR
    assert completed.stdout == b""
    assert completed.stderr == b"shardlift-demo-recovery: invalid invocation\n"
    assert secret.encode() not in completed.stderr
    assert b"Traceback" not in completed.stderr


def test_isolated_runtime_failure_does_not_leak_absolute_paths(tmp_path: Path) -> None:
    secret_root = tmp_path / "private-checkpoint-marker"
    config = _config(tmp_path, checkpoint_root=secret_root)
    completed = subprocess.run(
        recovery_argv(config),
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=30.0,
    )

    assert completed.returncode == EXIT_RUNTIME_FAILURE
    assert completed.stdout == b""
    assert completed.stderr == b"shardlift-demo-recovery: runtime failure\n"
    assert os.fsencode(secret_root) not in completed.stderr
    assert b"Traceback" not in completed.stderr


def test_encode_rejects_wrong_public_types() -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="exact type"):
        encode_recovery_config(cast(DemoRecoveryConfig, object()))
    with pytest.raises(DemoRecoveryProcessUsageError, match="exact type"):
        encode_recovery_evidence(cast(DemoRecoveryEvidence, object()))


def test_dataclass_replace_revalidates_all_fields(tmp_path: Path) -> None:
    with pytest.raises(DemoRecoveryProcessUsageError, match="barrier"):
        replace(_config(tmp_path), expected_global_step=2)
    with pytest.raises(DemoRecoveryProcessUsageError, match="barrier"):
        replace(_evidence(), generation=1)


@pytest.mark.parametrize("generation", [0, 1])
def test_recovery_rebuilds_workload_opens_real_store_and_derives_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generation: int,
) -> None:
    sample_count = 192
    train = FashionMNISTSplit(
        name="train",
        count=sample_count,
        rows=28,
        columns=28,
        pixels=bytes(index % 251 for index in range(sample_count * 28 * 28)),
        labels=bytes(index % 10 for index in range(sample_count)),
    )
    dataset = SimpleNamespace(
        source_commit=FASHION_MNIST_COMMIT,
        train=train,
        test=SimpleNamespace(count=10_000),
    )
    monkeypatch.setattr(process_module, "DEMO_MAX_SAMPLE_COUNT", sample_count)
    monkeypatch.setattr(fashion_mnist_module, "load_fashion_mnist", lambda path: dataset)
    workload = FashionMNISTWorkload(
        train,
        tuple(range(sample_count)),
        run_seed=211,
        model_seed=307,
        source_commit=FASHION_MNIST_COMMIT,
    )
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    expectations = CheckpointExpectations(
        run_id="a" * 64,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    genesis = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(epoch=0, batch=1),
        target_world_size=4,
    )
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(epoch=1, batch=0),
        target_world_size=4,
        parameter_value=0.5,
        first_moment_value=0.1,
        second_moment_value=0.2,
        parent=genesis,
    )
    checkpoint_root = tmp_path / "checkpoint"
    initialize_store_root(checkpoint_root)
    install_candidate(checkpoint_root, genesis)
    if generation == 1:
        install_candidate(checkpoint_root, child)
    install_latest(checkpoint_root, make_latest(genesis))
    selected = genesis if generation == 0 else child
    selected_commit = commit_sha256(selected.commit)
    selected_manifest = manifest_sha256(selected.manifest)
    config = DemoRecoveryConfig(
        barrier=(
            DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC
            if generation == 0
            else DemoCrashBarrier.COMMIT_AFTER_RENAME
        ),
        checkpoint_root=checkpoint_root,
        cache_directory=tmp_path / "cache",
        run_id=expectations.run_id,
        run_seed=workload.run_seed,
        model_seed=workload.model_seed,
        subset_count=sample_count,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
        workload_sha256=workload.workload_sha256,
        minimum_generation=generation,
        required_ancestor_commit_sha256=selected_commit,
        genesis_commit_sha256=commit_sha256(genesis.commit),
        genesis_manifest_sha256=manifest_sha256(genesis.manifest),
        expected_generation=generation,
        expected_global_step=generation + 1,
        expected_world_size=4,
        expected_pointer_status="current" if generation == 0 else "stale",
        expected_commit_sha256=selected_commit,
        expected_manifest_sha256=selected_manifest,
        expected_logical_state_sha256=selected.manifest.roots.logical_state_sha256,
        expected_latest_commit_sha256=commit_sha256(genesis.commit),
        expected_latest_manifest_sha256=manifest_sha256(genesis.manifest),
        expected_replayed_batches=1 - generation,
    )

    evidence = process_module._recover(config)

    assert evidence.generation == generation
    assert evidence.global_step == generation + 1
    assert evidence.replayed_batches == 1 - generation
    assert evidence.cursor_sha256 == step_cursor_sha256(
        epoch=selected.manifest.data_cursor.cursor.epoch,
        batch=selected.manifest.data_cursor.cursor.batch,
    )
    assert evidence.commit_sha256 == selected_commit
    assert evidence.manifest_sha256 == selected_manifest
    assert decode_recovery_evidence(encode_recovery_evidence(evidence)) == evidence
