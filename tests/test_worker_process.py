from __future__ import annotations

import os
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

import shardlift.worker_process as worker_process_module
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    IMAGE_COLUMNS,
    IMAGE_ROWS,
    FashionMNISTDataset,
    FashionMNISTSplit,
)
from shardlift.worker_loop import WorkerLoopResult
from shardlift.worker_process import (
    EXIT_RUNTIME_FAILURE,
    EXIT_SUCCESS,
    EXIT_USAGE_ERROR,
    MAX_STDERR_BYTES,
    main,
)
from shardlift.worker_session import WorkerSessionConfig
from shardlift.workload import MAX_RUN_SEED, FashionMNISTWorkload


def _config() -> WorkerSessionConfig:
    return WorkerSessionConfig(
        socket_path="/tmp/shardlift-worker/session.sock",
        coordinator_pid=1234,
        coordinator_uid=1000,
        coordinator_gid=1001,
        run_id="a" * 64,
        session_id="b" * 32,
        membership_epoch=4,
        rank=0,
        world_size=1,
        model_seed=71,
        max_steps=2,
        timeout_seconds=3.0,
    )


def _argv(
    *,
    config_hex: str | None = None,
    cache_directory: str = "/tmp/shardlift-fashion-cache",
    subset_count: str = "96",
    run_seed: str = "83",
) -> list[str]:
    return [
        "--session-config-hex",
        _config().encode().hex() if config_hex is None else config_hex,
        "--cache-directory",
        cache_directory,
        "--subset-count",
        subset_count,
        "--run-seed",
        run_seed,
    ]


def _fault_argv(control_fd: str) -> list[str]:
    return [*_argv(), "--step-fault-control-fd", control_fd]


@pytest.fixture(scope="module")
def dataset() -> FashionMNISTDataset:
    train_count = 192
    train = FashionMNISTSplit(
        name="train",
        count=train_count,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=bytes(train_count * IMAGE_ROWS * IMAGE_COLUMNS),
        labels=bytes(sample_id % 10 for sample_id in range(train_count)),
    )
    test = FashionMNISTSplit(
        name="test",
        count=1,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=bytes(IMAGE_ROWS * IMAGE_COLUMNS),
        labels=b"\0",
    )
    return FashionMNISTDataset(
        source_commit=FASHION_MNIST_COMMIT,
        train=train,
        test=test,
    )


def test_main_loads_only_explicit_pinned_dataset_and_builds_production_workload(
    monkeypatch: pytest.MonkeyPatch,
    dataset: FashionMNISTDataset,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observed: dict[str, object] = {}

    def load(cache_directory: Path) -> FashionMNISTDataset:
        observed["cache_directory"] = cache_directory
        return dataset

    def run(config: WorkerSessionConfig, workload: FashionMNISTWorkload) -> WorkerLoopResult:
        observed["config"] = config
        observed["workload"] = workload
        return cast(WorkerLoopResult, object())

    monkeypatch.setattr(worker_process_module, "load_fashion_mnist", load)
    monkeypatch.setattr(worker_process_module, "run_connected_worker", run)

    assert main(_argv()) == EXIT_SUCCESS
    assert capsys.readouterr().err == ""
    assert observed["cache_directory"] == Path("/tmp/shardlift-fashion-cache")
    assert observed["config"] == _config()
    workload = cast(FashionMNISTWorkload, observed["workload"])
    assert workload.split is dataset.train
    assert workload.sample_ids == tuple(range(96))
    assert workload.run_seed == 83
    assert workload.model_seed == _config().model_seed
    assert workload.source_commit == FASHION_MNIST_COMMIT


def test_main_adopts_real_fault_control_for_the_worker_and_closes_it_afterward(
    monkeypatch: pytest.MonkeyPatch,
    dataset: FashionMNISTDataset,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observed: dict[str, object] = {}
    peer_socket, child_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    control_fd = child_socket.detach()
    os.set_inheritable(control_fd, True)

    def run(
        config: WorkerSessionConfig,
        workload: FashionMNISTWorkload,
        *,
        step_fault_control: object,
    ) -> WorkerLoopResult:
        del config, workload
        observed["control"] = step_fault_control
        observed["fileno"] = step_fault_control.fileno()  # type: ignore[attr-defined]
        observed["inheritable"] = os.get_inheritable(control_fd)
        return cast(WorkerLoopResult, object())

    monkeypatch.setattr(worker_process_module, "load_fashion_mnist", lambda path: dataset)
    monkeypatch.setattr(worker_process_module, "run_connected_worker", run)

    try:
        assert main(_fault_argv(str(control_fd))) == EXIT_SUCCESS
        assert capsys.readouterr().err == ""
        assert observed["fileno"] == control_fd
        assert observed["inheritable"] is False
        with pytest.raises(OSError):
            os.fstat(control_fd)
    finally:
        peer_socket.close()
        try:
            os.close(control_fd)
        except OSError:
            pass


def test_fault_control_is_closed_without_masking_a_baseexception(
    monkeypatch: pytest.MonkeyPatch,
    dataset: FashionMNISTDataset,
) -> None:
    class ProcessInterrupted(BaseException):
        pass

    peer_socket, child_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    control_fd = child_socket.detach()

    def interrupt(*args: object, **kwargs: object) -> WorkerLoopResult:
        del args, kwargs
        raise ProcessInterrupted

    monkeypatch.setattr(worker_process_module, "load_fashion_mnist", lambda path: dataset)
    monkeypatch.setattr(worker_process_module, "run_connected_worker", interrupt)

    try:
        with pytest.raises(ProcessInterrupted):
            main(_fault_argv(str(control_fd)))
        with pytest.raises(OSError):
            os.fstat(control_fd)
    finally:
        peer_socket.close()
        try:
            os.close(control_fd)
        except OSError:
            pass


def test_fault_control_fd_closes_when_session_timeout_exceeds_control_cap(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    peer_socket, child_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    control_fd = child_socket.detach()
    oversized_timeout = replace(_config(), timeout_seconds=301.0)

    monkeypatch.setattr(
        worker_process_module,
        "load_fashion_mnist",
        lambda path: pytest.fail(f"unexpected loader call: {path}"),
    )

    try:
        arguments = _argv(config_hex=oversized_timeout.encode().hex())
        assert (
            main([*arguments, "--step-fault-control-fd", str(control_fd)]) == EXIT_RUNTIME_FAILURE
        )
        assert capsys.readouterr().err == "shardlift-worker: worker session failed\n"
        with pytest.raises(OSError):
            os.fstat(control_fd)
    finally:
        peer_socket.close()
        try:
            os.close(control_fd)
        except OSError:
            pass


@pytest.mark.parametrize(
    "raw_fd",
    ["", "0", "03", "+3", "-1", str(1 << 31), "9" * 10_000],
)
def test_fault_control_fd_requires_canonical_bounded_descriptor_spelling(
    raw_fd: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        worker_process_module,
        "load_fashion_mnist",
        lambda path: pytest.fail(f"unexpected loader call: {path}"),
    )

    assert main(_fault_argv(raw_fd)) == EXIT_USAGE_ERROR
    assert capsys.readouterr().err == "shardlift-worker: invalid worker invocation\n"


@pytest.mark.parametrize(
    "suffix",
    [
        ["--step-fault-control-fd", "3", "--step-fault-control-fd", "4"],
        ["--step-fault-control-fd=3"],
    ],
)
def test_fault_control_fd_rejects_duplicate_and_equals_forms_before_loading(
    suffix: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        worker_process_module,
        "load_fashion_mnist",
        lambda path: pytest.fail(f"unexpected loader call: {path}"),
    )

    assert main([*_argv(), *suffix]) == EXIT_USAGE_ERROR
    assert capsys.readouterr().err == "shardlift-worker: invalid worker invocation\n"


def test_help_returns_success_without_loading_dataset(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        worker_process_module,
        "load_fashion_mnist",
        lambda path: pytest.fail(f"unexpected loader call: {path}"),
    )

    assert main(["--help"]) == EXIT_SUCCESS
    captured = capsys.readouterr()
    assert "--session-config-hex" in captured.out
    assert captured.err == ""


def test_isolated_help_keeps_expected_optional_numpy_probe_off_stderr(
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "shardlift.worker_process",
            "--help",
        ],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=30.0,
    )

    assert completed.returncode == EXIT_SUCCESS
    assert b"--session-config-hex" in completed.stdout
    assert completed.stderr == b""


def test_missing_and_unknown_arguments_are_usage_errors_without_echoing_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_like_value = "do-not-echo-this-value"

    assert main([]) == EXIT_USAGE_ERROR
    first = capsys.readouterr().err
    assert first == "shardlift-worker: invalid worker invocation\n"

    assert main(["--unknown", secret_like_value]) == EXIT_USAGE_ERROR
    second = capsys.readouterr().err
    assert second == "shardlift-worker: invalid worker invocation\n"
    assert secret_like_value not in second


@pytest.mark.parametrize(
    "config_hex",
    [
        "",
        "0",
        "AB",
        "7b7d",
        "00" * 4097,
    ],
)
def test_invalid_config_encoding_exits_with_usage_error(
    config_hex: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(_argv(config_hex=config_hex)) == EXIT_USAGE_ERROR
    assert capsys.readouterr().err == "shardlift-worker: invalid worker invocation\n"


@pytest.mark.parametrize(
    "cache_directory",
    [
        "relative/cache",
        "/tmp/cache/../other",
        "/tmp/cache/",
        "/tmp/cache\0bad",
    ],
)
def test_cache_directory_must_be_explicit_absolute_and_exact(
    cache_directory: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(_argv(cache_directory=cache_directory)) == EXIT_USAGE_ERROR
    assert capsys.readouterr().err == "shardlift-worker: invalid worker invocation\n"


@pytest.mark.parametrize(
    "subset_count",
    [
        "",
        "0",
        "095",
        "95",
        "-96",
        "\N{ARABIC-INDIC DIGIT ONE}\N{ARABIC-INDIC DIGIT NINE}2",
        "9" * 10_000,
        str(MAX_RUN_SEED + 1),
    ],
)
def test_subset_count_must_be_canonical_positive_multiple_of_96(
    subset_count: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        worker_process_module,
        "load_fashion_mnist",
        lambda path: pytest.fail(f"unexpected loader call: {path}"),
    )

    assert main(_argv(subset_count=subset_count)) == EXIT_USAGE_ERROR
    assert capsys.readouterr().err == "shardlift-worker: invalid worker invocation\n"


@pytest.mark.parametrize(
    "run_seed",
    ["", "-1", "01", "\N{ARABIC-INDIC DIGIT ONE}", str(MAX_RUN_SEED + 1)],
)
def test_run_seed_must_be_canonical_bounded_decimal(
    run_seed: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        worker_process_module,
        "load_fashion_mnist",
        lambda path: pytest.fail(f"unexpected loader call: {path}"),
    )

    assert main(_argv(run_seed=run_seed)) == EXIT_USAGE_ERROR
    assert capsys.readouterr().err == "shardlift-worker: invalid worker invocation\n"


def test_subset_larger_than_train_split_is_usage_error_after_pinned_load(
    monkeypatch: pytest.MonkeyPatch,
    dataset: FashionMNISTDataset,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(worker_process_module, "load_fashion_mnist", lambda path: dataset)
    monkeypatch.setattr(
        worker_process_module,
        "run_connected_worker",
        lambda *args: pytest.fail("worker must not start"),
    )

    assert main(_argv(subset_count="288")) == EXIT_USAGE_ERROR
    assert (
        capsys.readouterr().err
        == "shardlift-worker: subset_count exceeds the pinned Fashion-MNIST train split\n"
    )


@pytest.mark.parametrize("bad_result", [RuntimeError("cache secret"), object()])
def test_loader_failure_is_bounded_generic_and_nonzero(
    bad_result: object,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if isinstance(bad_result, Exception):

        def load(path: Path) -> FashionMNISTDataset:
            del path
            raise bad_result

    else:

        def load(path: Path) -> FashionMNISTDataset:
            del path
            return cast(FashionMNISTDataset, bad_result)

    monkeypatch.setattr(worker_process_module, "load_fashion_mnist", load)

    assert main(_argv()) == EXIT_RUNTIME_FAILURE
    stderr = capsys.readouterr().err
    assert stderr == "shardlift-worker: pinned Fashion-MNIST load failed\n"
    assert "secret" not in stderr
    assert len(stderr.encode()) <= MAX_STDERR_BYTES


def test_worker_failure_is_bounded_generic_and_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    dataset: FashionMNISTDataset,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(worker_process_module, "load_fashion_mnist", lambda path: dataset)

    def fail(config: WorkerSessionConfig, workload: FashionMNISTWorkload) -> WorkerLoopResult:
        del config, workload
        raise RuntimeError("session token must not leak")

    monkeypatch.setattr(worker_process_module, "run_connected_worker", fail)

    assert main(_argv()) == EXIT_RUNTIME_FAILURE
    stderr = capsys.readouterr().err
    assert stderr == "shardlift-worker: worker session failed\n"
    assert "token" not in stderr
    assert len(stderr.encode()) <= MAX_STDERR_BYTES


def test_stderr_helper_replaces_newlines_and_enforces_byte_budget(
    capsys: pytest.CaptureFixture[str],
) -> None:
    worker_process_module._emit_stderr("first\r\n" + "é" * 1000)

    stderr = capsys.readouterr().err
    assert stderr.count("\n") == 1
    assert len(stderr.encode("utf-8")) <= MAX_STDERR_BYTES
    assert stderr.startswith("shardlift-worker: first  ")


def test_non_integer_argparse_exit_code_becomes_usage_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeParser:
        def parse_args(self, argv: list[str] | None) -> object:
            del argv
            raise SystemExit("not-an-integer-code")

    monkeypatch.setattr(worker_process_module, "_parser", FakeParser)

    assert main([]) == EXIT_USAGE_ERROR
