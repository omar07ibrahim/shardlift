"""Standalone test-only child for checkpoint publication and fresh recovery."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal, NoReturn, cast

# Direct execution sets sys.path[0] to this helper directory. Add the repository
# roots explicitly so the subprocess uses this checkout, independent of install mode.
_REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[2]
for _import_root in (
    _REPOSITORY_ROOT / "src",
    _REPOSITORY_ROOT / "tests",
    _REPOSITORY_ROOT,
):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from helpers.checkpoint_fixture import (  # noqa: E402
    make_latest,
    make_writer_process_case,
    writer_process_expected_state,
)
from shardlift.checkpoint_authority import (  # noqa: E402
    CheckpointCandidate,
    CheckpointExpectations,
    MissingCheckpoint,
    PointerStatus,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_faults import CheckpointFaultControl  # noqa: E402
from shardlift.checkpoint_schema import commit_sha256, manifest_sha256  # noqa: E402
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore  # noqa: E402
from shardlift.checkpoint_writer import (  # noqa: E402
    CheckpointWritePlan,
    CheckpointWriter,
    ExpectedParent,
)

Mode = Literal["publish", "recover"]
Scenario = Literal["genesis", "advance"]
ExpectedHead = Literal["missing", "old", "new"]
ExpectedPointer = Literal["missing", "stale", "current"]

EXIT_SUCCESS: Final = 0
EXIT_RUNTIME_FAILURE: Final = 1
EXIT_USAGE_ERROR: Final = 2
MAX_STDERR_BYTES: Final = 512
MAX_CONTROL_FD: Final = (1 << 31) - 1


class _UsageError(ValueError):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        del message
        raise _UsageError("invalid helper invocation")


def _parser() -> _Parser:
    parser = _Parser(
        prog="checkpoint_writer_exec.py",
        allow_abbrev=False,
        add_help=False,
    )
    parser.add_argument("--mode", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--control-fd")
    parser.add_argument("--expected-head")
    parser.add_argument("--expected-pointer")
    return parser


def _choice(raw: object, *, choices: tuple[str, ...], name: str) -> str:
    if type(raw) is not str or raw not in choices:
        raise _UsageError(f"invalid {name}")
    return raw


def _root_path(raw: object) -> Path:
    if type(raw) is not str or not raw or "\x00" in raw:
        raise _UsageError("invalid checkpoint root")
    try:
        encoded = os.fsencode(raw)
    except UnicodeEncodeError as error:
        raise _UsageError("invalid checkpoint root") from error
    if len(encoded) > 4_096:
        raise _UsageError("checkpoint root is too long")
    path = Path(raw)
    if not path.is_absolute():
        raise _UsageError("checkpoint root must be absolute")
    return path


def _control_fd(raw: object) -> int:
    if type(raw) is not str or not raw or not raw.isascii() or not raw.isdecimal():
        raise _UsageError("invalid control fd")
    if raw != "0" and raw.startswith("0"):
        raise _UsageError("control fd is not canonical")
    value = int(raw)
    if value <= 2 or value > MAX_CONTROL_FD:
        raise _UsageError("control fd is out of range")
    return value


def _stderr(message: str) -> None:
    encoded = f"shardlift-checkpoint-child: {message}\n".encode(
        "ascii",
        errors="backslashreplace",
    )
    try:
        os.write(2, encoded[:MAX_STDERR_BYTES])
    except OSError:
        pass


def _checkpoint_case() -> tuple[
    CheckpointExpectations,
    CheckpointCandidate,
    CheckpointCandidate,
]:
    return make_writer_process_case()


def _publication_inputs(
    scenario: Scenario,
) -> tuple[CheckpointExpectations, CheckpointCandidate, ExpectedParent]:
    expectations, genesis, child = _checkpoint_case()
    if scenario == "genesis":
        return (
            expectations,
            genesis,
            ExpectedParent(commit_sha256=None, manifest_sha256=None),
        )
    return (
        expectations,
        child,
        ExpectedParent(
            commit_sha256=commit_sha256(genesis.commit),
            manifest_sha256=manifest_sha256(genesis.manifest),
        ),
    )


def _publish(root: Path, scenario: Scenario, control_fd: int) -> None:
    expectations, candidate, expected_parent = _publication_inputs(scenario)
    plan = CheckpointWritePlan(
        manifest=candidate.manifest,
        objects=candidate.objects,
    )
    with CheckpointFaultControl.adopt(control_fd, timeout_seconds=120.0) as control:
        with CheckpointWriter.open(root) as writer:
            writer.publish(
                plan,
                expectations,
                expected_parent=expected_parent,
                limits=CheckpointScanLimits(),
                lock_timeout_seconds=30.0,
                fault_callback=control.emit,
            )


def _expected_candidate(
    scenario: Scenario,
    expected_head: ExpectedHead,
    genesis: CheckpointCandidate,
    child: CheckpointCandidate,
) -> tuple[CheckpointCandidate | None, tuple[CheckpointCandidate, ...]]:
    if scenario == "genesis":
        if expected_head == "missing":
            return None, ()
        if expected_head == "new":
            return genesis, (genesis,)
        raise _UsageError("genesis scenario has no old installed head")
    if expected_head == "old":
        return genesis, (genesis,)
    if expected_head == "new":
        return child, (genesis, child)
    raise _UsageError("advance scenario cannot recover a missing head")


def _expected_latest(
    expected_pointer: ExpectedPointer,
    selected: CheckpointCandidate,
    genesis: CheckpointCandidate,
) -> object:
    if expected_pointer == "missing":
        return None
    if expected_pointer == "current":
        return make_latest(selected)
    if selected is genesis:
        raise _UsageError("a genesis head cannot have a stale fixture pointer")
    return make_latest(genesis)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _recover_and_verify(
    root: Path,
    scenario: Scenario,
    expected_head: ExpectedHead,
    expected_pointer: ExpectedPointer,
) -> None:
    expectations, genesis, child = _checkpoint_case()
    selected, chain = _expected_candidate(scenario, expected_head, genesis, child)
    with CheckpointStore.open(root) as store:
        result = store.recover(
            expectations,
            limits=CheckpointScanLimits(),
            lock_timeout_seconds=10.0,
        )

    if selected is None:
        _require(type(result) is MissingCheckpoint, "recovery did not return MissingCheckpoint")
        missing = cast(MissingCheckpoint, result)
        _require(missing.run_id == expectations.run_id, "missing result run ID differs")
        _require(
            missing.config_sha256 == expectations.config_sha256,
            "missing result configuration differs",
        )
        _require(
            missing.dataset_sha256 == expectations.dataset_sha256,
            "missing result dataset differs",
        )
        _require(expected_pointer == "missing", "missing authority cannot have a pointer")
        return

    _require(type(result) is VerifiedCheckpointHead, "recovery did not return a verified head")
    head = cast(VerifiedCheckpointHead, result)
    expected_state = writer_process_expected_state(
        expectations,
        generation=selected.commit.generation,
    )
    expected_latest = _expected_latest(expected_pointer, selected, genesis)
    expected_status = PointerStatus(expected_pointer)
    _require(head.head.commit == selected.commit, "selected commit differs")
    _require(head.head.commit_sha256 == commit_sha256(selected.commit), "commit digest differs")
    _require(head.manifest == selected.manifest, "selected manifest differs")
    _require(head.object_state == expected_state, "raw recovered p/m/v state differs")
    _require(head.pointer_status is expected_status, "pointer classification differs")
    _require(head.latest == expected_latest, "LATEST content differs")
    _require(
        tuple(node.commit_sha256 for node in head.chain)
        == tuple(commit_sha256(candidate.commit) for candidate in chain),
        "selected commit chain differs",
    )


def _arguments(
    argv: Sequence[str] | None,
) -> tuple[
    Mode,
    Scenario,
    Path,
    int | None,
    ExpectedHead | None,
    ExpectedPointer | None,
]:
    namespace = _parser().parse_args(None if argv is None else list(argv))
    mode = cast(
        Mode,
        _choice(namespace.mode, choices=("publish", "recover"), name="mode"),
    )
    scenario = cast(
        Scenario,
        _choice(namespace.scenario, choices=("genesis", "advance"), name="scenario"),
    )
    root = _root_path(namespace.root)
    raw_control = namespace.control_fd
    raw_head = namespace.expected_head
    raw_pointer = namespace.expected_pointer
    if mode == "publish":
        if raw_control is None or raw_head is not None or raw_pointer is not None:
            raise _UsageError("invalid publication invocation")
        return mode, scenario, root, _control_fd(raw_control), None, None
    if raw_control is not None or raw_head is None or raw_pointer is None:
        raise _UsageError("invalid recovery invocation")
    expected_head = cast(
        ExpectedHead,
        _choice(raw_head, choices=("missing", "old", "new"), name="expected head"),
    )
    expected_pointer = cast(
        ExpectedPointer,
        _choice(
            raw_pointer,
            choices=("missing", "stale", "current"),
            name="expected pointer",
        ),
    )
    return mode, scenario, root, None, expected_head, expected_pointer


def main(argv: Sequence[str] | None = None) -> int:
    try:
        mode, scenario, root, control_fd, expected_head, expected_pointer = _arguments(argv)
    except (_UsageError, SystemExit):
        _stderr("invalid invocation")
        return EXIT_USAGE_ERROR

    try:
        if mode == "publish":
            if control_fd is None:
                raise _UsageError("publication control fd is missing")
            _publish(root, scenario, control_fd)
        else:
            if expected_head is None or expected_pointer is None:
                raise _UsageError("recovery expectation is missing")
            _recover_and_verify(root, scenario, expected_head, expected_pointer)
    except Exception as error:
        _stderr(f"runtime failure: {type(error).__name__}: {error}")
        return EXIT_RUNTIME_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
