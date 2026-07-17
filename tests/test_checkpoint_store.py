from __future__ import annotations

import fcntl
import hashlib
import os
import pickle
import socket
import stat
import subprocess
import sys
from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.checkpoint_fixture import (
    RUN_ID,
    initialize_store_root,
    install_candidate,
    install_latest,
    make_chain,
    make_expectations,
    make_latest,
)

import shardlift.checkpoint_store as checkpoint_store
from shardlift.checkpoint_authority import (
    AuthoritySelection,
    CheckpointCandidate,
    CheckpointCorruptionError,
    CheckpointExpectations,
    MissingCheckpoint,
    PointerStatus,
    RecoveryResult,
    RollbackAnchors,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_authority import (
    select_authority as select_checkpoint_authority,
)
from shardlift.checkpoint_fs import (
    DIRECTORY_MODE,
    REGULAR_FILE_MODE,
    CheckpointFilesystemError,
    CheckpointLayoutError,
    CheckpointLifecycleError,
    CheckpointLockTimeoutError,
    PinnedCheckpointRoot,
)
from shardlift.checkpoint_schema import (
    CommitLocator,
    ManifestLocator,
    ObjectLocator,
    commit_sha256,
    encode_commit,
    encode_latest,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
    object_sha256,
)
from shardlift.checkpoint_store import (
    MAX_MATERIALIZED_GENERATIONS,
    MAX_STAGED_SCAN_ENTRIES_PER_TRANSACTION,
    MAX_TOTAL_CONTENT_READ_BYTES,
    MAX_TOTAL_STAGED_SCAN_ENTRIES,
    CheckpointScanLimitError,
    CheckpointScanLimitExceeded,
    CheckpointScanLimits,
    CheckpointStore,
)

AuthorityCase = tuple[
    CheckpointExpectations,
    tuple[CheckpointCandidate, CheckpointCandidate, CheckpointCandidate],
]
PathLike = str | bytes | os.PathLike[str] | os.PathLike[bytes]
LimitFactory = Callable[[], CheckpointScanLimits]


@pytest.fixture(scope="module")
def authority_case() -> AuthorityCase:
    expectations = make_expectations()
    return expectations, make_chain(expectations)


def _initialized_path(tmp_path: Path) -> Path:
    tmp_path.mkdir(mode=DIRECTORY_MODE, parents=True, exist_ok=True)
    tmp_path.chmod(DIRECTORY_MODE)
    root_path = tmp_path / "checkpoint"
    initialize_store_root(root_path)
    return root_path


def _write_exact(path: Path, data: bytes = b"x") -> None:
    path.write_bytes(data)
    path.chmod(REGULAR_FILE_MODE)


def _mkdir_exact(path: Path) -> None:
    path.mkdir(mode=DIRECTORY_MODE, exist_ok=True)
    path.chmod(DIRECTORY_MODE)


def _commit_path(root_path: Path, candidate: CheckpointCandidate) -> Path:
    locator = CommitLocator(
        generation=candidate.commit.generation,
        commit_sha256=commit_sha256(candidate.commit),
    )
    return root_path / "commits" / locator.filename


def _manifest_path(root_path: Path, candidate: CheckpointCandidate) -> Path:
    locator = ManifestLocator(
        generation=candidate.manifest.generation,
        manifest_sha256=manifest_sha256(candidate.manifest),
    )
    return root_path / "manifests" / locator.filename


def _object_path(root_path: Path, candidate: CheckpointCandidate, index: int = 0) -> Path:
    checkpoint_object = candidate.objects[index]
    locator = ObjectLocator(object_sha256=object_sha256(checkpoint_object))
    return root_path / "objects" / "sha256" / locator.fanout / locator.object_name


def _recover(
    root_path: Path,
    expectations: CheckpointExpectations,
    *,
    limits: CheckpointScanLimits | None = None,
    lock_timeout_seconds: float = 0.0,
) -> RecoveryResult:
    selected_limits = CheckpointScanLimits() if limits is None else limits
    with CheckpointStore.open(root_path) as store:
        return store.recover(
            expectations,
            limits=selected_limits,
            lock_timeout_seconds=lock_timeout_seconds,
        )


def _tree_fingerprint(root_path: Path) -> tuple[tuple[str, str, int, int, int, str], ...]:
    records: list[tuple[str, str, int, int, int, str]] = []
    for path in sorted(root_path.rglob("*")):
        metadata = path.lstat()
        kind = "directory" if stat.S_ISDIR(metadata.st_mode) else "regular"
        digest = ""
        if stat.S_ISREG(metadata.st_mode):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(
            (
                path.relative_to(root_path).as_posix(),
                kind,
                stat.S_IMODE(metadata.st_mode),
                metadata.st_nlink,
                metadata.st_size,
                digest,
            )
        )
    return tuple(records)


def test_empty_initialized_store_returns_explicit_missing_checkpoint(tmp_path: Path) -> None:
    root_path = _initialized_path(tmp_path)
    expectations = make_expectations()

    result = _recover(root_path, expectations)

    assert type(result) is MissingCheckpoint
    assert result.run_id == expectations.run_id
    assert result.config_sha256 == expectations.config_sha256
    assert result.dataset_sha256 == expectations.dataset_sha256


def test_three_generation_recovery_classifies_missing_stale_and_current_latest(
    tmp_path: Path,
    authority_case: AuthorityCase,
) -> None:
    expectations, chain = authority_case
    genesis, _first, head = chain
    root_path = _initialized_path(tmp_path)
    for candidate in chain:
        install_candidate(root_path, candidate)

    with CheckpointStore.open(root_path) as store:
        missing = store.recover(expectations, limits=CheckpointScanLimits())
        assert type(missing) is VerifiedCheckpointHead
        assert missing.head.generation == 2
        assert tuple(node.generation for node in missing.chain) == (0, 1, 2)
        assert missing.pointer_status is PointerStatus.MISSING
        assert missing.latest is None

        install_latest(root_path, make_latest(genesis))
        stale = store.recover(expectations, limits=CheckpointScanLimits())
        assert type(stale) is VerifiedCheckpointHead
        assert stale.head.generation == 2
        assert stale.pointer_status is PointerStatus.STALE
        assert stale.latest == make_latest(genesis)

        install_latest(root_path, make_latest(head))
        current = store.recover(expectations, limits=CheckpointScanLimits())
        assert type(current) is VerifiedCheckpointHead
        assert current.head.generation == 2
        assert current.pointer_status is PointerStatus.CURRENT
        assert current.latest == make_latest(head)


def test_empty_authority_with_latest_fails_closed(
    tmp_path: Path,
    authority_case: AuthorityCase,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    root_path = _initialized_path(tmp_path)
    install_latest(root_path, make_latest(genesis))

    with pytest.raises(CheckpointCorruptionError, match="empty checkpoint authority"):
        _recover(root_path, expectations)


def test_orphan_manifest_object_staging_and_temp_ref_payloads_are_not_content_read(
    tmp_path: Path,
    authority_case: AuthorityCase,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    root_path = _initialized_path(tmp_path)
    install_candidate(root_path, genesis)

    orphan_manifest = ManifestLocator(generation=99, manifest_sha256="f" * 64)
    _write_exact(root_path / "manifests" / orphan_manifest.filename, b"not-json")

    orphan_object = ObjectLocator(object_sha256="f" * 64)
    orphan_fanout = root_path / "objects" / "sha256" / orphan_object.fanout
    _mkdir_exact(orphan_fanout)
    _write_exact(orphan_fanout / orphan_object.object_name, b"not-an-object-frame")

    staging_name = f"{RUN_ID}-{17:020d}-{'e' * 32}"
    staging_path = root_path / "staging" / staging_name
    _mkdir_exact(staging_path)
    for staged_name in (
        f"object-{'c' * 64}.tmp",
        f"manifest-{'b' * 64}.json.tmp",
        f"commit-{'a' * 64}.json.tmp",
    ):
        _write_exact(staging_path / staged_name, b"not-installed")

    temp_ref = root_path / "refs" / f".LATEST-{'d' * 32}.tmp"
    _write_exact(temp_ref, b"not-a-latest-pointer")

    result = _recover(root_path, expectations)

    assert type(result) is VerifiedCheckpointHead
    assert result.head.generation == 0
    assert result.pointer_status is PointerStatus.MISSING


@pytest.mark.parametrize(
    "damage",
    ("bad_name", "directory", "symlink", "fifo", "socket", "wrong_mode", "hard_link"),
)
def test_staged_entries_require_strict_names_and_regular_metadata(
    tmp_path: Path,
    damage: str,
) -> None:
    root_path = _initialized_path(tmp_path)
    staging_name = f"{RUN_ID}-{0:020d}-{'a' * 32}"
    staging_path = root_path / "staging" / staging_name
    _mkdir_exact(staging_path)
    staged_name = f"object-{'b' * 64}.tmp"
    target = staging_path / staged_name
    outside = tmp_path / "outside"
    bound_socket: socket.socket | None = None

    if damage == "bad_name":
        _write_exact(staging_path / "partial-object.tmp")
    elif damage == "directory":
        _mkdir_exact(target)
    elif damage == "symlink":
        _write_exact(outside)
        target.symlink_to(outside)
    elif damage == "fifo":
        os.mkfifo(target, REGULAR_FILE_MODE)
    elif damage == "socket":
        bound_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        short_socket_path = tmp_path / "staged-socket"
        bound_socket.bind(str(short_socket_path))
        short_socket_path.rename(target)
    else:
        _write_exact(target)
        if damage == "wrong_mode":
            target.chmod(0o640)
        else:
            os.link(target, outside)

    try:
        with pytest.raises(CheckpointCorruptionError):
            _recover(root_path, make_expectations())
    finally:
        if bound_socket is not None:
            bound_socket.close()


@pytest.mark.parametrize(
    "damage",
    (
        "missing_commit",
        "corrupt_commit",
        "missing_manifest",
        "corrupt_manifest",
        "missing_object",
        "corrupt_object",
    ),
)
def test_reachable_records_and_dependencies_fail_closed(
    tmp_path: Path,
    authority_case: AuthorityCase,
    damage: str,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    root_path = _initialized_path(tmp_path)
    install_candidate(root_path, genesis)

    target = (
        _commit_path(root_path, genesis)
        if damage.endswith("commit")
        else _manifest_path(root_path, genesis)
        if damage.endswith("manifest")
        else _object_path(root_path, genesis)
    )
    if damage.startswith("missing"):
        target.unlink()
    else:
        _write_exact(target, b"x")

    if damage == "missing_commit":
        result = _recover(root_path, expectations)
        assert type(result) is MissingCheckpoint
    else:
        with pytest.raises(CheckpointCorruptionError):
            _recover(root_path, expectations)


@pytest.mark.parametrize(
    "namespace",
    ("commit", "manifest", "object_fanout", "object", "staging", "refs"),
)
def test_every_variable_namespace_rejects_noncanonical_names(
    tmp_path: Path,
    namespace: str,
) -> None:
    root_path = _initialized_path(tmp_path)
    if namespace == "commit":
        _write_exact(root_path / "commits" / "not-a-commit")
    elif namespace == "manifest":
        _write_exact(root_path / "manifests" / "not-a-manifest")
    elif namespace == "object_fanout":
        _mkdir_exact(root_path / "objects" / "sha256" / "zz")
    elif namespace == "object":
        fanout_path = root_path / "objects" / "sha256" / "aa"
        _mkdir_exact(fanout_path)
        _write_exact(fanout_path / "not-an-object")
    elif namespace == "staging":
        _mkdir_exact(root_path / "staging" / "not-a-transaction")
    else:
        _write_exact(root_path / "refs" / "NOT_LATEST")

    with pytest.raises(CheckpointCorruptionError):
        _recover(root_path, make_expectations())


@pytest.mark.parametrize(
    "namespace",
    ("commit", "manifest", "object_fanout", "object", "staging", "refs"),
)
def test_every_variable_namespace_rejects_unsafe_metadata(
    tmp_path: Path,
    namespace: str,
) -> None:
    root_path = _initialized_path(tmp_path)
    if namespace == "commit":
        commit_locator = CommitLocator(generation=0, commit_sha256="a" * 64)
        target = root_path / "commits" / commit_locator.filename
        _write_exact(target)
    elif namespace == "manifest":
        manifest_locator = ManifestLocator(generation=0, manifest_sha256="a" * 64)
        target = root_path / "manifests" / manifest_locator.filename
        _write_exact(target)
    elif namespace == "object_fanout":
        target = root_path / "objects" / "sha256" / "aa"
        _mkdir_exact(target)
    elif namespace == "object":
        object_locator = ObjectLocator(object_sha256="a" * 64)
        fanout_path = root_path / "objects" / "sha256" / object_locator.fanout
        _mkdir_exact(fanout_path)
        target = fanout_path / object_locator.object_name
        _write_exact(target)
    elif namespace == "staging":
        target = root_path / "staging" / f"{RUN_ID}-{0:020d}-{'a' * 32}"
        _mkdir_exact(target)
    else:
        target = root_path / "refs" / f".LATEST-{'a' * 32}.tmp"
        _write_exact(target)
    target.chmod(0o755 if target.is_dir() else 0o644)

    with pytest.raises(CheckpointCorruptionError, match="metadata"):
        _recover(root_path, make_expectations())


def test_installed_symlink_and_extra_hardlink_are_rejected(tmp_path: Path) -> None:
    expectations = make_expectations()

    symlink_root = _initialized_path(tmp_path / "symlink-case")
    commit_locator = CommitLocator(generation=0, commit_sha256="b" * 64)
    outside = tmp_path / "outside"
    _write_exact(outside)
    (symlink_root / "commits" / commit_locator.filename).symlink_to(outside)
    with pytest.raises(CheckpointCorruptionError):
        _recover(symlink_root, expectations)

    hardlink_root = _initialized_path(tmp_path / "hardlink-case")
    manifest_locator = ManifestLocator(generation=0, manifest_sha256="b" * 64)
    installed = hardlink_root / "manifests" / manifest_locator.filename
    _write_exact(installed)
    os.link(installed, tmp_path / "second-link")
    with pytest.raises(CheckpointCorruptionError, match="metadata"):
        _recover(hardlink_root, expectations)


@pytest.mark.parametrize(
    "factory",
    (
        lambda: CheckpointScanLimits(max_commit_entries=True),
        lambda: CheckpointScanLimits(max_commit_entries=0),
        lambda: CheckpointScanLimits(max_commit_entries=MAX_MATERIALIZED_GENERATIONS + 1),
        lambda: CheckpointScanLimits(max_staged_entries_per_transaction=0),
        lambda: CheckpointScanLimits(
            max_staged_entries_per_transaction=MAX_STAGED_SCAN_ENTRIES_PER_TRANSACTION + 1
        ),
        lambda: CheckpointScanLimits(max_total_staged_entries=0),
        lambda: CheckpointScanLimits(max_total_staged_entries=MAX_TOTAL_STAGED_SCAN_ENTRIES + 1),
        lambda: CheckpointScanLimits(max_total_content_read_bytes=0),
        lambda: CheckpointScanLimits(max_total_content_read_bytes=MAX_TOTAL_CONTENT_READ_BYTES + 1),
    ),
)
def test_scan_limits_require_plain_positive_bounded_integers(factory: LimitFactory) -> None:
    with pytest.raises(CheckpointScanLimitError):
        factory()


def _populate_limit_case(root_path: Path, namespace: str) -> CheckpointScanLimits:
    limits = CheckpointScanLimits()
    if namespace == "commits":
        for index in range(2):
            commit_locator = CommitLocator(
                generation=index,
                commit_sha256=f"{index + 1:064x}",
            )
            _write_exact(root_path / "commits" / commit_locator.filename)
        return replace(limits, max_commit_entries=1)
    if namespace == "manifests":
        for index in range(2):
            manifest_locator = ManifestLocator(
                generation=index,
                manifest_sha256=f"{index + 1:064x}",
            )
            _write_exact(root_path / "manifests" / manifest_locator.filename)
        return replace(limits, max_manifest_entries=1)
    if namespace == "object_fanouts":
        _mkdir_exact(root_path / "objects" / "sha256" / "00")
        _mkdir_exact(root_path / "objects" / "sha256" / "01")
        return replace(limits, max_object_fanout_entries=1)
    if namespace in ("object_entries", "total_objects"):
        fanout_path = root_path / "objects" / "sha256" / "aa"
        _mkdir_exact(fanout_path)
        for index in range(2):
            object_locator = ObjectLocator(object_sha256="aa" + f"{index:062x}")
            _write_exact(fanout_path / object_locator.object_name)
        if namespace == "object_entries":
            return replace(
                limits,
                max_object_entries_per_fanout=1,
                max_total_object_entries=2,
            )
        return replace(
            limits,
            max_object_entries_per_fanout=2,
            max_total_object_entries=1,
        )
    if namespace == "staging":
        for index in range(2):
            _mkdir_exact(root_path / "staging" / f"{RUN_ID}-{index:020d}-{'a' * 32}")
        return replace(limits, max_staging_entries=1)
    if namespace in ("staged_entries", "total_staged"):
        transaction_count = 1 if namespace == "staged_entries" else 2
        for transaction_index in range(transaction_count):
            staging_path = (
                root_path
                / "staging"
                / f"{RUN_ID}-{transaction_index:020d}-{transaction_index:032x}"
            )
            _mkdir_exact(staging_path)
            file_count = 2 if namespace == "staged_entries" else 1
            for file_index in range(file_count):
                digest = f"{transaction_index * 2 + file_index + 1:064x}"
                _write_exact(staging_path / f"object-{digest}.tmp")
        if namespace == "staged_entries":
            return replace(
                limits,
                max_staged_entries_per_transaction=1,
                max_total_staged_entries=2,
            )
        return replace(
            limits,
            max_staged_entries_per_transaction=1,
            max_total_staged_entries=1,
        )
    for index in range(2):
        _write_exact(root_path / "refs" / f".LATEST-{index:032x}.tmp")
    return replace(limits, max_ref_entries=1)


@pytest.mark.parametrize(
    "namespace",
    (
        "commits",
        "manifests",
        "object_fanouts",
        "object_entries",
        "total_objects",
        "staging",
        "staged_entries",
        "total_staged",
        "refs",
    ),
)
def test_each_variable_namespace_has_a_hard_entry_limit(
    tmp_path: Path,
    namespace: str,
) -> None:
    root_path = _initialized_path(tmp_path)
    limits = _populate_limit_case(root_path, namespace)

    with pytest.raises(CheckpointScanLimitExceeded):
        _recover(root_path, make_expectations(), limits=limits)


def test_cumulative_reachable_wire_budget_is_enforced_across_record_types(
    tmp_path: Path,
    authority_case: AuthorityCase,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    root_path = _initialized_path(tmp_path)
    install_candidate(root_path, genesis)
    exact_wire_bytes = (
        len(encode_commit(genesis.commit))
        + len(encode_manifest(genesis.manifest))
        + sum(len(encode_object_frame(item)) for item in genesis.objects)
    )

    with pytest.raises(CheckpointScanLimitExceeded, match="content_read_bytes"):
        _recover(
            root_path,
            expectations,
            limits=replace(
                CheckpointScanLimits(),
                max_total_content_read_bytes=exact_wire_bytes - 1,
            ),
        )

    result = _recover(
        root_path,
        expectations,
        limits=replace(
            CheckpointScanLimits(),
            max_total_content_read_bytes=exact_wire_bytes,
        ),
    )
    assert type(result) is VerifiedCheckpointHead


def test_content_read_budget_includes_the_optional_latest_pointer(
    tmp_path: Path,
    authority_case: AuthorityCase,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    root_path = _initialized_path(tmp_path)
    install_candidate(root_path, genesis)
    latest = make_latest(genesis)
    install_latest(root_path, latest)
    exact_content_bytes = (
        len(encode_commit(genesis.commit))
        + len(encode_manifest(genesis.manifest))
        + sum(len(encode_object_frame(item)) for item in genesis.objects)
        + len(encode_latest(latest))
    )

    with pytest.raises(CheckpointScanLimitExceeded, match="refs/LATEST"):
        _recover(
            root_path,
            expectations,
            limits=replace(
                CheckpointScanLimits(),
                max_total_content_read_bytes=exact_content_bytes - 1,
            ),
        )

    result = _recover(
        root_path,
        expectations,
        limits=replace(
            CheckpointScanLimits(),
            max_total_content_read_bytes=exact_content_bytes,
        ),
    )
    assert type(result) is VerifiedCheckpointHead
    assert result.pointer_status is PointerStatus.CURRENT


def test_latest_is_not_inspected_until_installed_authority_is_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    expectations = make_expectations()
    events: list[str] = []
    real_scan = checkpoint_store._scan_installed
    real_select = select_checkpoint_authority
    real_latest = checkpoint_store._read_latest_after_authority

    def ordered_scan(
        layout: checkpoint_store._LockedLayout,
        supplied_expectations: CheckpointExpectations,
        limits: CheckpointScanLimits,
        budget: checkpoint_store._WireBudget,
    ) -> tuple[CheckpointCandidate, ...]:
        events.append("scan")
        return real_scan(layout, supplied_expectations, limits, budget)

    def ordered_select(
        candidates: Sequence[CheckpointCandidate],
        supplied_expectations: CheckpointExpectations,
        anchors: RollbackAnchors | None = None,
    ) -> AuthoritySelection:
        assert events == ["scan"]
        events.append("authority")
        return real_select(candidates, supplied_expectations, anchors)

    def ordered_latest(
        layout: checkpoint_store._LockedLayout,
        limits: CheckpointScanLimits,
        budget: checkpoint_store._WireBudget,
    ) -> bytes | None:
        assert events == ["scan", "authority"]
        events.append("latest")
        return real_latest(layout, limits, budget)

    monkeypatch.setattr(checkpoint_store, "_scan_installed", ordered_scan)
    monkeypatch.setattr(checkpoint_store, "select_authority", ordered_select)
    monkeypatch.setattr(checkpoint_store, "_read_latest_after_authority", ordered_latest)

    result = _recover(root_path, expectations)

    assert type(result) is MissingCheckpoint
    assert events == ["scan", "authority", "latest"]


def test_recovery_uses_an_independent_expectations_snapshot_across_the_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    expectations = make_expectations()
    genesis = make_chain(expectations)[0]
    install_candidate(root_path, genesis)
    real_scan = checkpoint_store._scan_installed

    def mutate_caller_after_lock(
        layout: checkpoint_store._LockedLayout,
        supplied_expectations: CheckpointExpectations,
        limits: CheckpointScanLimits,
        budget: checkpoint_store._WireBudget,
    ) -> tuple[CheckpointCandidate, ...]:
        assert supplied_expectations is not expectations
        object.__setattr__(expectations, "run_id", "f" * 64)
        object.__setattr__(expectations.runtime_policy, "intra_op_threads", 99)
        return real_scan(layout, supplied_expectations, limits, budget)

    monkeypatch.setattr(checkpoint_store, "_scan_installed", mutate_caller_after_lock)
    result = _recover(root_path, expectations)

    assert type(result) is VerifiedCheckpointHead
    assert result.head.generation == 0
    assert result.head.verified_manifest._expectations.run_id == RUN_ID
    assert result.head.verified_manifest._expectations.runtime_policy.intra_op_threads == 1


def test_reachable_manifest_expectations_are_checked_before_object_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    alternate_expectations = make_expectations(run_seed=2)
    candidate = make_chain(alternate_expectations)[0]
    install_candidate(root_path, candidate)
    _object_path(root_path, candidate).unlink()

    def forbidden_object_read(*args: object, **kwargs: object) -> object:
        raise AssertionError("manifest preflight reached object reads")

    monkeypatch.setattr(checkpoint_store, "_read_object", forbidden_object_read)
    with pytest.raises(CheckpointCorruptionError, match="expected ledger"):
        _recover(root_path, make_expectations())


def test_recovery_holds_one_shared_lock_through_authority_and_latest(
    tmp_path: Path,
    authority_case: AuthorityCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    root_path = _initialized_path(tmp_path)
    install_candidate(root_path, genesis)
    install_latest(root_path, make_latest(genesis))
    real_select = select_checkpoint_authority

    with PinnedCheckpointRoot(root_path) as contender:

        def select_while_locked(
            candidates: Sequence[CheckpointCandidate],
            supplied_expectations: CheckpointExpectations,
            anchors: RollbackAnchors | None = None,
        ) -> AuthoritySelection:
            with pytest.raises(CheckpointLockTimeoutError):
                contender.acquire_lock("exclusive", timeout_seconds=0.0)
            return real_select(candidates, supplied_expectations, anchors)

        monkeypatch.setattr(checkpoint_store, "select_authority", select_while_locked)
        result = _recover(root_path, expectations)
        assert type(result) is VerifiedCheckpointHead
        assert result.pointer_status is PointerStatus.CURRENT

        with contender.acquire_lock("exclusive", timeout_seconds=0.0) as acquired:
            assert acquired.mode == "exclusive"


def test_fixed_layout_is_revalidated_while_the_shared_lock_is_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    real_validate = PinnedCheckpointRoot.validate_initialized
    validation_count = 0

    def validate_and_probe_lock(root: PinnedCheckpointRoot) -> None:
        nonlocal validation_count
        validation_count += 1
        if validation_count == 3:
            contender_fd = os.open(
                root_path / "locks" / "writer.lock",
                os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW,
            )
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(contender_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(contender_fd)
        real_validate(root)

    monkeypatch.setattr(PinnedCheckpointRoot, "validate_initialized", validate_and_probe_lock)
    result = _recover(root_path, make_expectations())

    assert type(result) is MissingCheckpoint
    assert validation_count == 3


def test_recovery_propagates_shared_lock_timeout(tmp_path: Path) -> None:
    root_path = _initialized_path(tmp_path)
    expectations = make_expectations()
    with PinnedCheckpointRoot(root_path) as blocker:
        with blocker.acquire_lock("exclusive", timeout_seconds=0.0):
            with CheckpointStore.open(root_path) as store:
                with pytest.raises(CheckpointLockTimeoutError):
                    store.recover(
                        expectations,
                        limits=CheckpointScanLimits(),
                        lock_timeout_seconds=0.0,
                    )


def test_record_and_variable_directory_opens_are_fd_relative_and_nofollow(
    tmp_path: Path,
    authority_case: AuthorityCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    root_path = _initialized_path(tmp_path)
    install_candidate(root_path, genesis)
    install_latest(root_path, make_latest(genesis))
    store = CheckpointStore.open(root_path)
    real_open = os.open
    calls: list[tuple[PathLike, int, int | None]] = []

    def recording_open(
        path: PathLike,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        calls.append((path, flags, dir_fd))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", recording_open)
    try:
        result = store.recover(expectations, limits=CheckpointScanLimits())
    finally:
        store.close()
    assert type(result) is VerifiedCheckpointHead

    commit_name = _commit_path(root_path, genesis).name
    manifest_name = _manifest_path(root_path, genesis).name
    object_path = _object_path(root_path, genesis)
    common = os.O_CLOEXEC | os.O_NOFOLLOW
    for name in (commit_name, manifest_name, object_path.name, "LATEST"):
        matches = [(flags, dir_fd) for path, flags, dir_fd in calls if path == name]
        assert matches
        assert all(dir_fd is not None and flags & common == common for flags, dir_fd in matches)
        assert any(flags & os.O_PATH == os.O_PATH for flags, _dir_fd in matches)
        readable = [flags for flags, _dir_fd in matches if flags & os.O_PATH != os.O_PATH]
        assert readable
        assert all(flags & os.O_NONBLOCK == os.O_NONBLOCK for flags in readable)
        assert all(flags & os.O_DIRECTORY == 0 for flags, _dir_fd in matches)

    fanout_matches = [
        (flags, dir_fd) for path, flags, dir_fd in calls if path == object_path.parent.name
    ]
    assert fanout_matches
    assert all(
        dir_fd is not None
        and flags & (common | os.O_NONBLOCK) == common | os.O_NONBLOCK
        and flags & os.O_DIRECTORY == os.O_DIRECTORY
        for flags, dir_fd in fanout_matches
    )


def test_regular_metadata_preflight_rejects_a_same_size_inode_swap(
    tmp_path: Path,
    authority_case: AuthorityCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    root_path = _initialized_path(tmp_path)
    install_candidate(root_path, genesis)
    commit_path = _commit_path(root_path, genesis)
    commit_name = commit_path.name
    original_bytes = commit_path.read_bytes()
    backup_path = commit_path.with_name(f"{commit_name}.backup")
    real_open = os.open
    swapped = False

    def swap_after_path_open(
        path: PathLike,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal swapped
        file_fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if path == commit_name and flags & os.O_PATH == os.O_PATH and not swapped:
            swapped = True
            commit_path.rename(backup_path)
            _write_exact(commit_path, b"x" * len(original_bytes))
        return file_fd

    monkeypatch.setattr(os, "open", swap_after_path_open)
    try:
        with pytest.raises(CheckpointCorruptionError, match="metadata preflight"):
            _recover(root_path, expectations)
    finally:
        if swapped:
            commit_path.unlink(missing_ok=True)
            backup_path.rename(commit_path)


def test_open_and_recovery_do_not_initialize_or_mutate_managed_state(
    tmp_path: Path,
    authority_case: AuthorityCase,
) -> None:
    expectations, (genesis, _first, _head) = authority_case
    absent = tmp_path / "absent"
    with pytest.raises(CheckpointFilesystemError):
        CheckpointStore.open(absent)
    assert not absent.exists()

    uninitialized = tmp_path / "uninitialized"
    uninitialized.mkdir(mode=DIRECTORY_MODE)
    uninitialized.chmod(DIRECTORY_MODE)
    before_uninitialized = _tree_fingerprint(uninitialized)
    with pytest.raises(CheckpointLayoutError):
        CheckpointStore.open(uninitialized)
    assert _tree_fingerprint(uninitialized) == before_uninitialized

    root_path = _initialized_path(tmp_path)
    install_candidate(root_path, genesis)
    install_latest(root_path, make_latest(genesis))
    before_recovery = _tree_fingerprint(root_path)
    result = _recover(root_path, expectations)
    assert type(result) is VerifiedCheckpointHead
    assert _tree_fingerprint(root_path) == before_recovery


def test_store_is_factory_owned_noncopyable_nonserializable_and_close_is_terminal(
    tmp_path: Path,
) -> None:
    root_path = _initialized_path(tmp_path)
    expectations = make_expectations()

    with PinnedCheckpointRoot(root_path) as root:
        with pytest.raises(CheckpointLifecycleError, match=r"created by CheckpointStore\.open"):
            CheckpointStore(root)

    store = CheckpointStore.open(root_path)
    with pytest.raises(TypeError, match="cannot be copied"):
        copy(store)
    with pytest.raises(TypeError, match="deep-copied"):
        deepcopy(store)
    with pytest.raises(TypeError, match="serialized"):
        pickle.dumps(store)

    store.close()
    store.close()
    assert store.closed is True
    with pytest.raises(CheckpointLifecycleError, match="closed"):
        store.recover(expectations, limits=CheckpointScanLimits())
    with pytest.raises(CheckpointLifecycleError, match="closed"):
        store.__enter__()


def test_locked_layout_is_noncopyable_nonserializable_and_close_is_terminal(
    tmp_path: Path,
) -> None:
    root_path = _initialized_path(tmp_path)
    with PinnedCheckpointRoot(root_path) as root:
        with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
            layout = checkpoint_store._LockedLayout(lock)
            with pytest.raises(TypeError, match="cannot be copied"):
                copy(layout)
            with pytest.raises(TypeError, match="deep-copied"):
                deepcopy(layout)
            with pytest.raises(TypeError, match="serialized"):
                pickle.dumps(layout)
            layout.close()
            layout.close()
            with pytest.raises(CheckpointLifecycleError, match="closed"):
                layout.__enter__()


def test_checkpoint_store_import_is_torch_free_under_python_no_site() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repository_root / "src")
    completed = subprocess.run(
        (
            sys.executable,
            "-S",
            "-c",
            "import sys; import shardlift.checkpoint_store; "
            "assert 'torch' not in sys.modules; print('torch-free')",
        ),
        cwd=repository_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=30.0,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "torch-free\n"
