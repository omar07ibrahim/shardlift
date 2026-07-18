"""Command-line entry point for ShardLift."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

_DEMO_BARRIERS: Final = (
    "commit-after-file-fsync",
    "commit-after-rename",
)
_DEFAULT_TIMEOUT_SECONDS: Final = 60.0
_MAX_ERROR_BYTES: Final = 512
_MAX_PATH_BYTES: Final = 4_096
_LOWER_HEX: Final = frozenset("0123456789abcdef")


def _absolute_path_argument(value: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise argparse.ArgumentTypeError("path must be non-empty text")
    path = Path(value)
    try:
        encoded = os.fsencode(value)
    except UnicodeEncodeError as error:
        raise argparse.ArgumentTypeError("path must be filesystem-encodable") from error
    if (
        not path.is_absolute()
        or ".." in path.parts
        or os.fspath(path) != value
        or len(encoded) > _MAX_PATH_BYTES
    ):
        raise argparse.ArgumentTypeError("path must use a normalized absolute spelling")
    return value


def _timeout_argument(value: str) -> float:
    try:
        timeout = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("timeout must be a number") from error
    if not math.isfinite(timeout) or timeout <= 0.0 or timeout > _DEFAULT_TIMEOUT_SECONDS:
        raise argparse.ArgumentTypeError("timeout must be finite and in (0, 60]")
    return timeout


def _revision_argument(value: str) -> str:
    if type(value) is not str or len(value) != 40 or not set(value) <= _LOWER_HEX:
        raise argparse.ArgumentTypeError(
            "revision must be exactly 40 lowercase hexadecimal characters"
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the public command-line parser."""
    parser = argparse.ArgumentParser(
        prog="shardlift",
        description="Crash-consistent sharded-training correctness lab",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0.dev0")
    commands = parser.add_subparsers(dest="command")
    demo = commands.add_parser(
        "killer-demo",
        help="run one real Fashion-MNIST fail-stop recovery proof",
        description=(
            "Run one W4 to W3 Fashion-MNIST crash/recovery proof in a fresh private directory"
        ),
    )
    demo.add_argument(
        "--run-directory",
        required=True,
        type=_absolute_path_argument,
        help="normalized absolute path that does not yet exist",
    )
    demo.add_argument(
        "--cache-directory",
        required=True,
        type=_absolute_path_argument,
        help="normalized absolute Fashion-MNIST cache path",
    )
    demo.add_argument("--barrier", required=True, choices=_DEMO_BARRIERS)
    demo.add_argument(
        "--timeout-seconds",
        type=_timeout_argument,
        default=_DEFAULT_TIMEOUT_SECONDS,
        help="per-process and checkpoint-lock timeout (maximum: 60)",
    )
    demo.add_argument(
        "--repository",
        type=_absolute_path_argument,
        help="physical source checkout used for Git provenance (pair with --expected-revision)",
    )
    demo.add_argument(
        "--expected-revision",
        type=_revision_argument,
        help="full lowercase Git commit expected at --repository",
    )
    return parser


def _error_text(error: BaseException) -> str:
    raw = " ".join(str(error).split()) or type(error).__name__
    encoded = raw.encode("utf-8", errors="replace")[:_MAX_ERROR_BYTES]
    return encoded.decode("utf-8", errors="ignore")


def _run_killer_demo(arguments: argparse.Namespace, argv: tuple[str, ...]) -> int:
    # This import is deliberately after argparse.  Version and help remain
    # usable from the core wheel without importing the ML runtime.
    from shardlift.demo_orchestrator import run_killer_demo
    from shardlift.killer_demo import DemoCrashBarrier, KillerDemoConfig, SourceCheckout

    run_directory = getattr(arguments, "run_directory", None)
    cache_directory = getattr(arguments, "cache_directory", None)
    barrier_text = getattr(arguments, "barrier", None)
    timeout_seconds = getattr(arguments, "timeout_seconds", None)
    repository = getattr(arguments, "repository", None)
    expected_revision = getattr(arguments, "expected_revision", None)
    if (
        type(run_directory) is not str
        or type(cache_directory) is not str
        or type(barrier_text) is not str
        or type(timeout_seconds) is not float
    ):
        raise RuntimeError("parsed killer-demo arguments are incomplete")
    if (repository is None) != (expected_revision is None):
        raise RuntimeError("--repository and --expected-revision must be provided together")
    if repository is not None and type(repository) is not str:
        raise RuntimeError("parsed killer-demo repository is invalid")
    if expected_revision is not None and type(expected_revision) is not str:
        raise RuntimeError("parsed killer-demo revision is invalid")
    source_checkout = (
        None
        if repository is None or expected_revision is None
        else SourceCheckout(
            repository=Path(repository),
            expected_revision=expected_revision,
        )
    )
    config = KillerDemoConfig(
        run_directory=Path(run_directory),
        cache_directory=Path(cache_directory),
        barrier=DemoCrashBarrier(barrier_text),
        timeout_seconds=timeout_seconds,
        source_checkout=source_checkout,
    )
    bundle = run_killer_demo(
        config,
        invocation_argv=("shardlift", *argv),
    )
    body = bundle.audit.body
    record = {
        "audit_body_sha256": bundle.audit.body_sha256,
        "audit_path": os.fspath(config.audit_path),
        "barrier": config.barrier.value,
        "final_commit_sha256": body.checkpoints.final.commit_sha256,
        "final_global_step": body.checkpoints.final.global_step,
        "run_directory": os.fspath(config.run_directory),
        "status": "ok",
    }
    sys.stdout.write(json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True))
    sys.stdout.write("\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    selected_argv = tuple(sys.argv[1:] if argv is None else argv)
    arguments = build_parser().parse_args(selected_argv)
    if arguments.command is None:
        return 0
    if arguments.command != "killer-demo":  # pragma: no cover - argparse owns this set
        raise RuntimeError("parsed an unsupported command")
    try:
        return _run_killer_demo(arguments, selected_argv)
    except KeyboardInterrupt:
        sys.stderr.write("shardlift: killer-demo interrupted; partial run directory retained\n")
        return 130
    except Exception as error:
        sys.stderr.write(f"shardlift: killer-demo failed: {_error_text(error)}\n")
        return 1
