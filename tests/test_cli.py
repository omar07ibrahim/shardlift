from __future__ import annotations

import subprocess
import sys

import pytest

import shardlift.cli as cli
from shardlift.cli import build_parser, main


def test_parser_has_stable_program_name() -> None:
    assert build_parser().prog == "shardlift"


def test_empty_cli_succeeds() -> None:
    assert main([]) == 0


def test_version_is_exposed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--version"])

    assert error.value.code == 0
    assert capsys.readouterr().out == "shardlift 0.1.0.dev0\n"


def test_killer_demo_parser_exposes_only_the_two_frozen_barriers() -> None:
    arguments = build_parser().parse_args(
        [
            "killer-demo",
            "--run-directory",
            "/tmp/run",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
        ]
    )

    assert arguments.command == "killer-demo"
    assert arguments.barrier == "commit-after-rename"
    assert arguments.timeout_seconds == 60.0


@pytest.mark.parametrize(
    "arguments",
    [
        (
            "killer-demo",
            "--run-directory",
            "relative",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
        ),
        (
            "killer-demo",
            "--run-directory",
            "/tmp/run",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
            "--timeout-seconds",
            "nan",
        ),
    ],
)
def test_invalid_demo_usage_exits_two(arguments: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as error:
        main(arguments)

    assert error.value.code == 2


def test_killer_demo_dispatch_preserves_the_exact_invocation_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[str, ...]] = []

    def run(_arguments: object, argv: tuple[str, ...]) -> int:
        observed.append(argv)
        return 0

    monkeypatch.setattr(cli, "_run_killer_demo", run)
    argv = (
        "killer-demo",
        "--run-directory",
        "/tmp/run",
        "--cache-directory",
        "/tmp/cache",
        "--barrier",
        "commit-after-file-fsync",
    )

    assert main(argv) == 0
    assert observed == [argv]


def test_runtime_failure_is_bounded_sanitized_and_keeps_stdout_empty(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(_arguments: object, _argv: tuple[str, ...]) -> int:
        raise ValueError("broken\nchild\t" + "x" * 2_000)

    monkeypatch.setattr(cli, "_run_killer_demo", fail)

    result = main(
        (
            "killer-demo",
            "--run-directory",
            "/tmp/run",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
        )
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("shardlift: killer-demo failed: broken child ")
    assert "\t" not in captured.err
    assert len(captured.err.encode()) < 600


def test_version_path_is_torch_free_in_an_isolated_interpreter() -> None:
    script = """
import sys
from shardlift.cli import main
try:
    main(["--version"])
except SystemExit as error:
    assert error.code == 0
print("torch" in sys.modules)
"""

    completed = subprocess.run(
        (sys.executable, "-I", "-B", "-c", script),
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout == "shardlift 0.1.0.dev0\nFalse\n"
    assert completed.stderr == ""
