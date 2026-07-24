from __future__ import annotations

import os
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
    EXIT_RUNTIME_FAILURE,
    EXIT_SUCCESS,
    EXIT_USAGE_ERROR,
    MAX_CONTROL_FD,
    PUBLISHER_CONFIG_MAX_BYTES,
    PUBLISHER_CONFIG_SCHEMA,
    DemoCheckpointProcessError,
    DemoCheckpointProcessUsageError,
    DemoPublisherConfig,
    decode_publisher_config,
    encode_publisher_config,
    main,
    publisher_argv,
)
from shardlift.killer_demo import MAX_DEMO_PATH_BYTES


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


@pytest.mark.parametrize(
    ("checkpoint_suffix", "cache_suffix"),
    [
        ("shared", "shared"),
        ("shared", "shared/cache"),
        ("shared/checkpoint", "shared"),
    ],
)
def test_publisher_config_rejects_lexically_overlapping_roots(
    tmp_path: Path,
    checkpoint_suffix: str,
    cache_suffix: str,
) -> None:
    with pytest.raises(DemoCheckpointProcessUsageError, match="contain one another"):
        _config(
            tmp_path,
            checkpoint_root=tmp_path / checkpoint_suffix,
            cache_directory=tmp_path / cache_suffix,
        )


def test_publisher_config_rejects_resolved_aliases_but_allows_siblings(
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
        with pytest.raises(DemoCheckpointProcessUsageError, match="contain one another"):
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


def test_publisher_config_normalizes_path_resolution_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_resolution(self: Path, *, strict: bool = False) -> Path:
        del self, strict
        raise OSError("synthetic resolution failure")

    monkeypatch.setattr(Path, "resolve", fail_resolution)
    with pytest.raises(DemoCheckpointProcessUsageError, match="resolved safely"):
        _config(tmp_path)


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
        (
            lambda document: document.__setitem__(
                "cache_directory",
                str(document["checkpoint_root"]) + "/cache",
            ),
            "contain one another",
        ),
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


def test_public_direct_exec_argv_is_exact_and_contains_no_state_payload(tmp_path: Path) -> None:
    config = _config(tmp_path)

    argv = publisher_argv(config, 17)

    assert argv == (
        sys.executable,
        "-I",
        "-B",
        "-m",
        "shardlift.demo_checkpoint_process",
        "--config-hex",
        encode_publisher_config(config).hex(),
        "--control-fd",
        "17",
    )
    assert process_module._arguments(argv[-4:]) == (config, 17)
    assert "tensor" not in " ".join(argv)
    with pytest.raises(DemoCheckpointProcessUsageError, match="control fd"):
        publisher_argv(config, True)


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


def test_path_validation_covers_nontext_encoding_and_byte_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(DemoCheckpointProcessUsageError, match="non-empty text"):
        process_module._path(b"/tmp/checkpoint", name="checkpoint")
    with pytest.raises(DemoCheckpointProcessUsageError, match="byte budget"):
        process_module._path(
            "/" + "a" * MAX_DEMO_PATH_BYTES,
            name="checkpoint",
        )

    def reject_encoding(_value: object) -> bytes:
        raise UnicodeEncodeError("utf-8", "x", 0, 1, "rejected by test")

    monkeypatch.setattr(os, "fsencode", reject_encoding)
    with pytest.raises(DemoCheckpointProcessUsageError, match="filesystem-encodable"):
        process_module._path(tmp_path / "checkpoint", name="checkpoint")


def test_encoder_normalizes_a_canonical_backend_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_encoding(*_args: object, **_kwargs: object) -> bytes:
        raise ValueError("backend detail must not escape")

    monkeypatch.setattr(process_module, "encode_canonical_json", fail_encoding)
    with pytest.raises(DemoCheckpointProcessUsageError, match="cannot be encoded"):
        encode_publisher_config(_config(tmp_path))


def test_internal_guards_reject_invalid_context_and_false_claim() -> None:
    with pytest.raises(DemoCheckpointProcessError, match="oracle context"):
        process_module._logical_root(object(), object())
    with pytest.raises(DemoCheckpointProcessError, match="claimed condition differs"):
        process_module._require(False, "claimed condition differs")
    process_module._require(True, "must not raise")


@pytest.mark.parametrize("raw", [None, "A0", "0", "0" * (2 * 8 * 1_024 + 2)])
def test_config_hex_rejects_noncanonical_or_oversized_input(raw: object) -> None:
    with pytest.raises(DemoCheckpointProcessUsageError, match="bounded lowercase"):
        process_module._config_hex(raw)


def test_main_reports_success_and_bounded_generic_runtime_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    config = _config(tmp_path)
    argv = ["--config-hex", encode_publisher_config(config).hex(), "--control-fd", "17"]
    monkeypatch.setattr(process_module, "_require_isolated_invocation", lambda: None)
    monkeypatch.setattr(process_module, "_publish", lambda _config, _descriptor: None)

    assert main(argv) == EXIT_SUCCESS
    assert capfd.readouterr() == ("", "")

    def fail_publish(_config: DemoPublisherConfig, _descriptor: int) -> None:
        raise RuntimeError("secret runtime detail")

    monkeypatch.setattr(process_module, "_publish", fail_publish)
    assert main(argv) == EXIT_RUNTIME_FAILURE
    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == "shardlift-demo-publisher: runtime failure: RuntimeError\n"
    assert "secret runtime detail" not in captured.err


def test_stderr_sink_suppresses_write_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_write(_descriptor: int, _payload: bytes) -> int:
        raise OSError("closed")

    monkeypatch.setattr(os, "write", fail_write)
    process_module._stderr("bounded")


@pytest.mark.ml
def test_publish_reconstructs_and_publishes_the_exact_real_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import shardlift.fashion_mnist as fashion_mnist_module
    from shardlift.checkpoint_authority import (
        CheckpointExpectations,
        RollbackAnchors,
        VerifiedCheckpointHead,
    )
    from shardlift.checkpoint_faults import CheckpointBarrier, CheckpointFaultEvent
    from shardlift.checkpoint_fs import PinnedCheckpointRoot
    from shardlift.checkpoint_plans import (
        CommittedCheckpointState,
        prepare_snapshot_publication,
        prepare_training_publication,
    )
    from shardlift.checkpoint_schema import (
        CheckpointCommit,
        ManifestObjectState,
        ManifestRoots,
        manifest_sha256,
    )
    from shardlift.checkpoint_store import CheckpointStore
    from shardlift.checkpoint_writer import CheckpointWriter
    from shardlift.fashion_mnist import FASHION_MNIST_COMMIT, FashionMNISTSplit
    from shardlift.killer_demo import DEMO_SCAN_LIMITS, DEMO_WORLD_SIZE
    from shardlift.ledger import DataLedger
    from shardlift.oracle import OracleStepResult, run_oracle_step
    from shardlift.workload import FashionMNISTWorkload

    sample_count = 192
    train = FashionMNISTSplit(
        name="train",
        count=sample_count,
        rows=28,
        columns=28,
        pixels=bytes(
            (sample * 17 + pixel) % 256
            for sample in range(sample_count)
            for pixel in range(28 * 28)
        ),
        labels=bytes(sample % 10 for sample in range(sample_count)),
    )
    dataset = SimpleNamespace(train=train, source_commit=FASHION_MNIST_COMMIT)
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

    def committed_state(
        oracle: OracleStepResult,
        *,
        source_root: str | None,
    ) -> CommittedCheckpointState:
        return CommittedCheckpointState(
            source_logical_state_sha256=source_root,
            world_size=DEMO_WORLD_SIZE,
            global_step=oracle.global_step,
            next_cursor=oracle.next_cursor,
            object_state=ManifestObjectState(
                model_chunks=oracle.model_chunks,
                optimizer_states=oracle.states,
            ),
            roots=ManifestRoots(
                model_state_sha256=oracle.model_root,
                optimizer_state_sha256=oracle.optimizer_root,
                training_state_sha256=oracle.training_root,
                logical_state_sha256=process_module._logical_root(expectations, oracle),
            ),
        )

    first_plan = ledger.plan(ledger.initial_cursor(), world_size=DEMO_WORLD_SIZE)
    step_one = run_oracle_step(workload, first_plan)
    checkpoint_root = tmp_path / "checkpoint"
    checkpoint_root.mkdir(mode=0o700)
    with PinnedCheckpointRoot(checkpoint_root) as pinned_root:
        pinned_root.initialize()
    snapshot = prepare_snapshot_publication(
        committed_state(step_one, source_root=None),
        expectations,
    )
    with CheckpointWriter.open(checkpoint_root) as writer:
        genesis_result = writer.publish(
            snapshot.plan,
            expectations,
            expected_parent=snapshot.expected_parent,
            limits=DEMO_SCAN_LIMITS,
        )
    parent_commit_sha256 = genesis_result.head.head.commit_sha256
    parent_manifest_sha256 = genesis_result.head.head.verified_manifest.manifest_sha256
    anchors = RollbackAnchors(
        minimum_generation=0,
        required_ancestor_commit_sha256=parent_commit_sha256,
    )
    with CheckpointStore.open(checkpoint_root) as store:
        recovered = store.recover(
            expectations,
            limits=DEMO_SCAN_LIMITS,
            anchors=anchors,
        )
    assert type(recovered) is VerifiedCheckpointHead
    parent = recovered

    second_plan = ledger.plan(step_one.next_cursor, world_size=DEMO_WORLD_SIZE)
    step_two = run_oracle_step(workload, second_plan, prior_states=step_one.states)
    candidate = prepare_training_publication(
        committed_state(
            step_two,
            source_root=parent.manifest.roots.logical_state_sha256,
        ),
        parent,
        expectations,
    )
    candidate_manifest_sha256 = manifest_sha256(candidate.plan.manifest)
    candidate_commit = CheckpointCommit(
        run_id=expectations.run_id,
        generation=candidate.plan.manifest.generation,
        parent_commit_sha256=parent_commit_sha256,
        parent_manifest_sha256=parent_manifest_sha256,
        manifest_sha256=candidate_manifest_sha256,
        state_root_sha256=candidate.plan.manifest.roots.logical_state_sha256,
    )
    config = DemoPublisherConfig(
        checkpoint_root=checkpoint_root,
        cache_directory=tmp_path / "cache",
        run_id=expectations.run_id,
        run_seed=workload.run_seed,
        model_seed=workload.model_seed,
        subset_count=sample_count,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
        workload_sha256=workload.workload_sha256,
        parent_commit_sha256=parent_commit_sha256,
        parent_manifest_sha256=parent_manifest_sha256,
        expected_candidate_commit_sha256=candidate_commit.sha256,
        expected_candidate_manifest_sha256=candidate_manifest_sha256,
        expected_candidate_logical_state_sha256=(
            candidate.plan.manifest.roots.logical_state_sha256
        ),
    )

    observed_events: list[CheckpointFaultEvent] = []

    class RecordingControl:
        def __enter__(self) -> RecordingControl:
            return self

        def __exit__(
            self,
            exception_type: object,
            exception: object,
            traceback: object,
        ) -> None:
            del exception_type, exception, traceback

        def emit(self, event: CheckpointFaultEvent) -> None:
            observed_events.append(event)

    class RecordingControlFactory:
        @classmethod
        def adopt(
            cls,
            descriptor: int,
            *,
            timeout_seconds: float,
        ) -> RecordingControl:
            del cls
            assert descriptor == 17
            assert timeout_seconds > 0.0
            return RecordingControl()

    monkeypatch.setattr(process_module, "DEMO_MAX_SAMPLE_COUNT", sample_count)
    monkeypatch.setattr(fashion_mnist_module, "load_fashion_mnist", lambda _path: dataset)
    monkeypatch.setattr(process_module, "CheckpointFaultControl", RecordingControlFactory)

    process_module._publish(config, 17)

    assert len(observed_events) == 348
    assert observed_events[0].barrier is CheckpointBarrier.STAGING_CREATED
    assert observed_events[-1].barrier is CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC
    with CheckpointStore.open(checkpoint_root) as store:
        published = store.recover(
            expectations,
            limits=DEMO_SCAN_LIMITS,
            anchors=anchors,
        )
    assert type(published) is VerifiedCheckpointHead
    assert published.manifest == candidate.plan.manifest
    assert published.head.commit == candidate_commit
