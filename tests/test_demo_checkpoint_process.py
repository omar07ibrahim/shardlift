from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import cast

import pytest

import shardlift.demo_checkpoint_process as process_module
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.demo_checkpoint_process import (
    EXIT_USAGE_ERROR,
    MAX_CONTROL_FD,
    PUBLISHER_CONFIG_MAX_BYTES,
    PUBLISHER_CONFIG_SCHEMA,
    DemoCheckpointProcessUsageError,
    DemoPublisherConfig,
    decode_publisher_config,
    encode_publisher_config,
    main,
)


def _config(tmp_path: Path, **changes: object) -> DemoPublisherConfig:
    values: dict[str, object] = {
        "checkpoint_root": tmp_path / "checkpoint",
        "cache_directory": tmp_path / "cache",
        "run_id": "a" * 64,
        "run_seed": 211,
        "model_seed": 307,
        "subset_count": 9_600,
        "dataset_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "workload_sha256": "d" * 64,
        "parent_commit_sha256": "e" * 64,
        "parent_manifest_sha256": "f" * 64,
        "expected_candidate_commit_sha256": "1" * 64,
        "expected_candidate_manifest_sha256": "2" * 64,
        "expected_candidate_logical_state_sha256": "3" * 64,
    }
    values.update(changes)
    return DemoPublisherConfig(**values)  # type: ignore[arg-type]


def _document(config: DemoPublisherConfig) -> dict[str, JSONValue]:
    decoded = decode_canonical_json(encode_publisher_config(config))
    assert type(decoded) is dict
    return decoded


def test_publisher_config_has_one_closed_canonical_round_trip(tmp_path: Path) -> None:
    config = _config(tmp_path)
    encoded = encode_publisher_config(config)

    assert decode_publisher_config(encoded) == config
    assert encode_publisher_config(decode_publisher_config(encoded)) == encoded
    assert _document(config) == {
        "schema": PUBLISHER_CONFIG_SCHEMA,
        "checkpoint_root": str(tmp_path / "checkpoint"),
        "cache_directory": str(tmp_path / "cache"),
        "run_id": "a" * 64,
        "run_seed": 211,
        "model_seed": 307,
        "subset_count": 9_600,
        "dataset_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "workload_sha256": "d" * 64,
        "parent_commit_sha256": "e" * 64,
        "parent_manifest_sha256": "f" * 64,
        "expected_candidate_commit_sha256": "1" * 64,
        "expected_candidate_manifest_sha256": "2" * 64,
        "expected_candidate_logical_state_sha256": "3" * 64,
    }
    with pytest.raises(FrozenInstanceError):
        config.run_seed = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"checkpoint_root": "relative"}, "checkpoint_root"),
        ({"cache_directory": "relative"}, "cache_directory"),
        ({"checkpoint_root": 7}, "checkpoint_root"),
        ({"subset_count": True}, "subset_count"),
        ({"subset_count": 95}, "subset_count"),
        ({"subset_count": 60_096}, "subset_count"),
        ({"run_seed": -1}, "run_seed"),
        ({"model_seed": 1 << 63}, "model_seed"),
        ({"run_id": "A" * 64}, "run_id"),
        ({"dataset_sha256": "0" * 63}, "dataset_sha256"),
    ],
)
def test_publisher_config_rejects_noncanonical_fields(
    tmp_path: Path,
    changes: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(DemoCheckpointProcessUsageError, match=match):
        _config(tmp_path, **changes)


def test_publisher_config_keeps_cache_and_checkpoint_roots_separate(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    with pytest.raises(DemoCheckpointProcessUsageError, match="must differ"):
        _config(tmp_path, checkpoint_root=shared, cache_directory=shared)


def test_encoder_revalidates_a_deliberately_changed_frozen_config(tmp_path: Path) -> None:
    config = _config(tmp_path)
    object.__setattr__(config, "subset_count", 95)
    with pytest.raises(DemoCheckpointProcessUsageError, match="subset_count"):
        encode_publisher_config(config)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda document: document.update({"extra": 1}), "closed"),
        (lambda document: document.pop("run_id"), "closed"),
        (lambda document: document.__setitem__("schema", "v2"), "unsupported"),
        (lambda document: document.__setitem__("run_seed", True), "run_seed"),
        (lambda document: document.__setitem__("checkpoint_root", "relative"), "checkpoint_root"),
    ],
)
def test_decoder_rejects_every_closed_schema_violation(
    tmp_path: Path,
    mutation: Callable[[dict[str, JSONValue]], object],
    match: str,
) -> None:
    document = _document(_config(tmp_path))
    mutation(document)
    encoded = encode_canonical_json(document)
    with pytest.raises(DemoCheckpointProcessUsageError, match=match):
        decode_publisher_config(encoded)


@pytest.mark.parametrize(
    "encoded",
    [
        b"",
        b"{}\n",
        b'{"schema":"duplicate","schema":"duplicate"}',
        b"x" * (PUBLISHER_CONFIG_MAX_BYTES + 1),
    ],
)
def test_decoder_rejects_empty_noncanonical_duplicate_and_oversized_bytes(encoded: bytes) -> None:
    with pytest.raises(DemoCheckpointProcessUsageError):
        decode_publisher_config(encoded)


@pytest.mark.parametrize(
    "raw",
    ["", "0", "02", "-1", "true", "3" * 11, str(MAX_CONTROL_FD + 1)],
)
def test_control_descriptor_uses_bounded_canonical_decimal(raw: str) -> None:
    with pytest.raises(DemoCheckpointProcessUsageError, match="control fd"):
        process_module._control_fd(raw)


def test_internal_argument_vector_has_one_exact_order(tmp_path: Path) -> None:
    encoded = encode_publisher_config(_config(tmp_path))
    argv = ["--config-hex", encoded.hex(), "--control-fd", "17"]

    config, descriptor = process_module._arguments(argv)

    assert config == _config(tmp_path)
    assert descriptor == 17
    with pytest.raises(DemoCheckpointProcessUsageError, match="argument vector"):
        process_module._arguments([argv[2], argv[3], argv[0], argv[1]])
    with pytest.raises(DemoCheckpointProcessUsageError, match="argument vector"):
        process_module._arguments([*argv, "--extra", "secret"])


def test_nonisolated_in_process_invocation_fails_before_runtime(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    encoded = encode_publisher_config(_config(tmp_path))

    assert main(["--config-hex", encoded.hex(), "--control-fd", "17"]) == EXIT_USAGE_ERROR
    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == "shardlift-demo-publisher: invalid invocation\n"


def test_isolated_invalid_invocation_is_bounded_and_has_no_traceback(tmp_path: Path) -> None:
    secret = "must-not-be-echoed"
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "shardlift.demo_checkpoint_process",
            "--config-hex",
            "00",
            "--control-fd",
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
    assert completed.stderr == b"shardlift-demo-publisher: invalid invocation\n"
    assert secret.encode() not in completed.stderr
    assert b"Traceback" not in completed.stderr


def test_encode_rejects_wrong_public_type() -> None:
    with pytest.raises(DemoCheckpointProcessUsageError, match="exact type"):
        encode_publisher_config(cast(DemoPublisherConfig, object()))


def test_dataclass_replace_revalidates_all_fields(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with pytest.raises(DemoCheckpointProcessUsageError, match="subset_count"):
        replace(config, subset_count=97)
