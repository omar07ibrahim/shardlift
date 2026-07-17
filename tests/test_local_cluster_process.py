from __future__ import annotations

import os
import signal
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from helpers.checkpoint_fixture import initialize_store_root
from helpers.fashion_mnist_fixture import (
    deterministic_fashion_mnist_workload,
    deterministic_fixture_ledger,
)

from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    RollbackAnchors,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_plans import (
    prepare_offline_reshard_publication,
    prepare_snapshot_publication,
)
from shardlift.checkpoint_schema import validate_manifest_objects
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore
from shardlift.checkpoint_writer import CheckpointWriter
from shardlift.ledger import LOGICAL_SLOT_COUNT, LedgerCursor
from shardlift.local_cluster import (
    LocalClusterPrecommitError,
    LocalProcessCluster,
)
from shardlift.messages import step_cursor_sha256
from shardlift.oracle import run_oracle_step
from shardlift.protocol import SessionFence
from shardlift.tensor_runtime import (
    FashionMLP,
    TensorRegistry,
    logical_run_state_root,
)
from shardlift.worker_session import WorkerSessionConfig

pytestmark = [pytest.mark.ml, pytest.mark.process, pytest.mark.slow]

WORLD_SIZE = 4
FIXTURE_SEED = 101
RUN_SEED = 211
MODEL_SEED = 307
RUN_ID = "a" * 64
SESSION_ID = "b" * 32
MEMBERSHIP_EPOCH = 3
RECOVERY_WORLD_SIZE = 3
RECOVERY_SESSION_ID = "c" * 32
RECOVERY_MEMBERSHIP_EPOCH = 4
PROCESS_TIMEOUT_SECONDS = 60.0
HELPER_PATH = (Path(__file__).parent / "helpers" / "worker_fixture_exec.py").resolve()


@dataclass(slots=True)
class _FixtureCommandFactory:
    fixture_seed: int
    run_seed: int
    mismatched_rank: int | None = None
    calls: list[tuple[WorkerSessionConfig, tuple[str, ...]]] = field(default_factory=list)

    def __call__(self, config: WorkerSessionConfig) -> tuple[str, ...]:
        child_run_seed = (
            str(self.run_seed + 1) if config.rank == self.mismatched_rank else str(self.run_seed)
        )
        argv = (
            sys.executable,
            str(HELPER_PATH),
            "--session-config-hex",
            config.encode().hex(),
            "--fixture-seed",
            str(self.fixture_seed),
            "--run-seed",
            child_run_seed,
        )
        self.calls.append((config, argv))
        return argv


def _assert_reaped(pid: int) -> None:
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def _assert_factory_contract(factory: _FixtureCommandFactory) -> None:
    assert HELPER_PATH.is_absolute()
    assert HELPER_PATH.is_file()
    assert all(argv[:2] == (sys.executable, str(HELPER_PATH)) for _, argv in factory.calls)
    assert all(argv[2] == "--session-config-hex" for _, argv in factory.calls)
    assert all(argv[3] == config.encode().hex() for config, argv in factory.calls)
    assert all(argv[4:6] == ("--fixture-seed", str(FIXTURE_SEED)) for _, argv in factory.calls)


def test_four_real_worker_processes_match_monolithic_oracle_byte_for_byte() -> None:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=FIXTURE_SEED,
        run_seed=RUN_SEED,
        model_seed=MODEL_SEED,
    )
    ledger = deterministic_fixture_ledger(workload)
    initial_cursor = ledger.initial_cursor()
    plan = ledger.plan(initial_cursor, world_size=WORLD_SIZE)
    factory = _FixtureCommandFactory(FIXTURE_SEED, RUN_SEED)

    with tempfile.TemporaryDirectory(prefix="sl-gate-", dir="/tmp") as raw_runtime:
        runtime_directory = Path(raw_runtime)
        socket_path = runtime_directory / f"{SESSION_ID}.sock"
        cluster = LocalProcessCluster(
            workload,
            world_size=WORLD_SIZE,
            runtime_directory=runtime_directory,
            command_factory=factory,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=MEMBERSHIP_EPOCH,
            timeout_seconds=30.0,
        )
        prior_state = cluster.committed_state

        result = cluster.run_one_step()

        assert not socket_path.exists()
        assert not tuple(runtime_directory.glob("*.sock"))

    assert result.authenticated_fence == SessionFence(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=MEMBERSHIP_EPOCH,
        world_size=WORLD_SIZE,
    )

    oracle = run_oracle_step(workload, plan)
    distributed = result.distributed_step
    expected_cursor = LedgerCursor(epoch=1, batch=0)
    checkpoint_expectations = CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
    )
    checkpoint_state = result.checkpoint_state(checkpoint_expectations)
    snapshot = prepare_snapshot_publication(checkpoint_state, checkpoint_expectations)

    assert checkpoint_state.source_logical_state_sha256 == prior_state.logical_root
    assert checkpoint_state.global_step == distributed.global_step
    assert checkpoint_state.next_cursor == distributed.next_cursor
    assert checkpoint_state.object_state.model_chunks == distributed.model_chunks
    assert checkpoint_state.object_state.optimizer_states == distributed.states
    assert validate_manifest_objects(snapshot.plan.manifest, snapshot.plan.objects) == (
        checkpoint_state.object_state
    )
    assert snapshot.plan.manifest.topology.world_size == WORLD_SIZE

    assert len(factory.calls) == WORLD_SIZE
    assert tuple(config.rank for config, _ in factory.calls) == tuple(range(WORLD_SIZE))
    _assert_factory_contract(factory)
    assert all(argv[6] == "--run-seed" and argv[7] == str(RUN_SEED) for _, argv in factory.calls)

    workers = result.workers
    pids = tuple(worker.pid for worker in workers)
    assert tuple(worker.rank for worker in workers) == tuple(range(WORLD_SIZE))
    assert len(set(pids)) == WORLD_SIZE
    assert all(pid != os.getpid() for pid in pids)
    assert all(not worker.running and worker.returncode == 0 for worker in workers)
    assert all(worker.peer_pid == worker.pid for worker in workers)
    assert all(worker.peer_uid == os.geteuid() for worker in workers)
    assert all(worker.peer_gid == os.getegid() for worker in workers)
    assert all(worker.stderr == b"" for worker in workers)
    assert all(worker.stderr_bytes_seen == 0 for worker in workers)
    assert all(not worker.stderr_truncated for worker in workers)
    assert all(worker.stderr_complete for worker in workers)
    assert all(worker.stderr_drain_error is None for worker in workers)
    assert all(worker.channel_closed for worker in workers)
    assert all(
        worker.sent_frame_bytes is not None
        and worker.sent_frame_bytes > 0
        and worker.received_frame_bytes is not None
        and worker.received_frame_bytes > 0
        for worker in workers
    )
    for pid in pids:
        _assert_reaped(pid)

    events = distributed.events
    chunk_count = len(distributed.states)
    assert chunk_count == 28
    assert events.step_plans == WORLD_SIZE
    assert events.gradient_ready == WORLD_SIZE
    assert events.gradient_pulls == chunk_count * LOGICAL_SLOT_COUNT == 28 * 12
    assert events.gradient_chunks_received == 28 * 12
    assert events.gradient_relays == 28 * 12
    assert events.owner_update_tensors == chunk_count * 3 == 84
    assert events.install_chunks == chunk_count * WORLD_SIZE == 112
    assert events.install_acks == 112
    assert events.step_ready == WORLD_SIZE
    assert events.step_commits == WORLD_SIZE
    assert events.step_commit_acks == WORLD_SIZE
    assert tuple(delta.rank for delta in distributed.channel_bytes) == tuple(range(WORLD_SIZE))
    assert all(
        delta.sent_frame_bytes is not None
        and delta.sent_frame_bytes > 0
        and delta.received_frame_bytes is not None
        and delta.received_frame_bytes > 0
        for delta in distributed.channel_bytes
    )

    assert distributed.global_step == oracle.global_step == 1
    assert distributed.next_cursor == oracle.next_cursor == expected_cursor
    assert plan.next_cursor == expected_cursor
    assert distributed.model_root == oracle.model_root
    assert distributed.optimizer_root == oracle.optimizer_root
    assert distributed.training_root == oracle.training_root
    assert distributed.states == oracle.states
    assert distributed.model_chunks == oracle.model_chunks
    assert any(
        actual.parameter != initial.parameter
        for actual, initial in zip(distributed.states, prior_state.states, strict=True)
    )
    assert any(any(state.first_moment) for state in distributed.states)
    assert any(any(state.second_moment) for state in distributed.states)
    for actual, expected in zip(distributed.states, oracle.states, strict=True):
        assert actual.chunk_id == expected.chunk_id
        assert actual.step == expected.step == 1
        assert actual.parameter == expected.parameter
        assert actual.first_moment == expected.first_moment
        assert actual.second_moment == expected.second_moment
    for actual_chunk, expected_chunk in zip(
        distributed.model_chunks,
        oracle.model_chunks,
        strict=True,
    ):
        assert actual_chunk.chunk_id == expected_chunk.chunk_id
        assert actual_chunk.payload == expected_chunk.payload

    registry = TensorRegistry.from_model(
        FashionMLP(seed=MODEL_SEED), model_spec=workload.model_spec
    )
    expected_logical_root = logical_run_state_root(
        run_id=RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=1,
        next_cursor_sha256=step_cursor_sha256(
            epoch=expected_cursor.epoch,
            batch=expected_cursor.batch,
        ),
        model_root=oracle.model_root,
        optimizer_root=oracle.optimizer_root,
    )
    assert distributed.logical_root == expected_logical_root
    assert result.initial_logical_root != distributed.logical_root
    assert cluster.committed_state.global_step == 1
    assert cluster.committed_state.cursor == expected_cursor
    assert cluster.committed_state.states == oracle.states
    assert cluster.committed_state.model_chunks == oracle.model_chunks
    assert cluster.committed_state.logical_root == expected_logical_root


def test_real_four_to_three_checkpoint_recovery_matches_continuation_oracle() -> None:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=FIXTURE_SEED,
        run_seed=RUN_SEED,
        model_seed=MODEL_SEED,
    )
    ledger = deterministic_fixture_ledger(workload)
    expectations = CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    factory = _FixtureCommandFactory(FIXTURE_SEED, RUN_SEED)
    limits = CheckpointScanLimits()

    with tempfile.TemporaryDirectory(
        prefix=".sl-real-4-to-3-",
        dir=Path.cwd(),
    ) as raw_gate:
        gate_root = Path(raw_gate)
        runtime_four = gate_root / "runtime-four"
        runtime_three = gate_root / "runtime-three"
        checkpoint_root = gate_root / "checkpoints"
        runtime_four.mkdir(mode=0o700)
        runtime_three.mkdir(mode=0o700)
        initialize_store_root(checkpoint_root)

        four_socket = runtime_four / f"{SESSION_ID}.sock"
        four_cluster = LocalProcessCluster(
            workload,
            world_size=WORLD_SIZE,
            runtime_directory=runtime_four,
            command_factory=factory,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=MEMBERSHIP_EPOCH,
            timeout_seconds=PROCESS_TIMEOUT_SECONDS,
        )
        step_one_result = four_cluster.run_one_step()
        step_one = step_one_result.distributed_step
        assert not four_socket.exists()
        assert not tuple(runtime_four.glob("*.sock"))

        checkpoint_state = step_one_result.checkpoint_state(expectations)
        snapshot = prepare_snapshot_publication(checkpoint_state, expectations)
        with CheckpointWriter.open(checkpoint_root) as writer:
            published_snapshot = writer.publish(
                snapshot.plan,
                expectations,
                expected_parent=snapshot.expected_parent,
                limits=limits,
            )
            genesis_commit_sha256 = published_snapshot.head.head.commit_sha256
            reshard = prepare_offline_reshard_publication(
                published_snapshot.head,
                expectations,
                target_world_size=RECOVERY_WORLD_SIZE,
            )
            published_reshard = writer.publish(
                reshard.plan,
                expectations,
                expected_parent=reshard.expected_parent,
                limits=limits,
            )

        assert published_snapshot.head.manifest.generation == 0
        assert published_reshard.head.manifest.generation == 1
        assert published_snapshot.head.manifest.topology.world_size == WORLD_SIZE
        assert published_reshard.head.manifest.topology.world_size == RECOVERY_WORLD_SIZE
        assert published_reshard.head.object_state == published_snapshot.head.object_state
        assert published_reshard.head.object_state.model_chunks == step_one.model_chunks
        assert published_reshard.head.object_state.optimizer_states == step_one.states

        anchors = RollbackAnchors(
            minimum_generation=1,
            required_ancestor_commit_sha256=genesis_commit_sha256,
        )
        with CheckpointStore.open(checkpoint_root) as store:
            recovered = store.recover(
                expectations,
                limits=limits,
                anchors=anchors,
            )
        assert type(recovered) is VerifiedCheckpointHead
        assert recovered.manifest.generation == 1
        assert recovered.manifest.topology.world_size == RECOVERY_WORLD_SIZE
        assert recovered.object_state == published_reshard.head.object_state
        assert recovered.object_state == published_snapshot.head.object_state
        assert tuple(node.generation for node in recovered.chain) == (0, 1)
        assert recovered.chain[0].commit_sha256 == genesis_commit_sha256

        recovered_cursor = recovered.manifest.data_cursor.cursor
        continuation_plan = ledger.plan(
            recovered_cursor,
            world_size=RECOVERY_WORLD_SIZE,
        )
        continuation_oracle = run_oracle_step(
            workload,
            continuation_plan,
            prior_states=step_one.states,
        )
        three_socket = runtime_three / f"{RECOVERY_SESSION_ID}.sock"
        three_cluster = LocalProcessCluster(
            workload,
            world_size=RECOVERY_WORLD_SIZE,
            runtime_directory=runtime_three,
            command_factory=factory,
            run_id=RUN_ID,
            session_id=RECOVERY_SESSION_ID,
            membership_epoch=RECOVERY_MEMBERSHIP_EPOCH,
            timeout_seconds=PROCESS_TIMEOUT_SECONDS,
            recovery_head=recovered,
        )
        recovered_parent = three_cluster.committed_state
        assert recovered_parent.global_step == step_one.global_step
        assert recovered_parent.cursor == step_one.next_cursor == recovered_cursor
        assert recovered_parent.states == step_one.states
        assert recovered_parent.model_chunks == step_one.model_chunks
        assert recovered_parent.logical_root == step_one.logical_root

        step_two_result = three_cluster.run_one_step()
        step_two = step_two_result.distributed_step
        assert not three_socket.exists()
        assert not tuple(runtime_three.glob("*.sock"))

    assert step_one_result.authenticated_fence == SessionFence(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=MEMBERSHIP_EPOCH,
        world_size=WORLD_SIZE,
    )
    assert step_two_result.authenticated_fence == SessionFence(
        run_id=RUN_ID,
        session_id=RECOVERY_SESSION_ID,
        membership_epoch=RECOVERY_MEMBERSHIP_EPOCH,
        world_size=RECOVERY_WORLD_SIZE,
    )

    expected_logical_root = logical_run_state_root(
        run_id=RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        model_schema_sha256=workload.model_spec.sha256,
        global_step=continuation_oracle.global_step,
        next_cursor_sha256=step_cursor_sha256(
            epoch=continuation_oracle.next_cursor.epoch,
            batch=continuation_oracle.next_cursor.batch,
        ),
        model_root=continuation_oracle.model_root,
        optimizer_root=continuation_oracle.optimizer_root,
    )
    assert step_two_result.initial_logical_root == step_one.logical_root
    assert step_two.global_step == continuation_oracle.global_step == 2
    assert step_two.next_cursor == continuation_oracle.next_cursor
    assert step_two.states == continuation_oracle.states
    assert step_two.model_chunks == continuation_oracle.model_chunks
    assert step_two.model_root == continuation_oracle.model_root
    assert step_two.optimizer_root == continuation_oracle.optimizer_root
    assert step_two.training_root == continuation_oracle.training_root
    assert step_two.logical_root == expected_logical_root
    assert three_cluster.committed_state.global_step == step_two.global_step
    assert three_cluster.committed_state.cursor == step_two.next_cursor
    assert three_cluster.committed_state.states == step_two.states
    assert three_cluster.committed_state.model_chunks == step_two.model_chunks
    assert three_cluster.committed_state.logical_root == step_two.logical_root

    assert len(factory.calls) == WORLD_SIZE + RECOVERY_WORLD_SIZE
    cold_calls = factory.calls[:WORLD_SIZE]
    restore_calls = factory.calls[WORLD_SIZE:]
    assert tuple(config.rank for config, _ in cold_calls) == tuple(range(WORLD_SIZE))
    assert tuple(config.rank for config, _ in restore_calls) == tuple(range(RECOVERY_WORLD_SIZE))
    assert all(not config.restore_required for config, _ in cold_calls)
    assert all(config.restore_required for config, _ in restore_calls)
    assert all(config.session_id == SESSION_ID for config, _ in cold_calls)
    assert all(config.membership_epoch == MEMBERSHIP_EPOCH for config, _ in cold_calls)
    assert all(config.session_id == RECOVERY_SESSION_ID for config, _ in restore_calls)
    assert all(config.membership_epoch == RECOVERY_MEMBERSHIP_EPOCH for config, _ in restore_calls)
    _assert_factory_contract(factory)

    all_workers = (*step_one_result.workers, *step_two_result.workers)
    all_pids = tuple(worker.pid for worker in all_workers)
    assert len(all_workers) == WORLD_SIZE + RECOVERY_WORLD_SIZE
    assert len(set(all_pids)) == len(all_pids)
    assert all(pid != os.getpid() for pid in all_pids)
    assert all(not worker.running and worker.returncode == 0 for worker in all_workers)
    assert all(worker.peer_pid == worker.pid for worker in all_workers)
    assert all(worker.peer_uid == os.geteuid() for worker in all_workers)
    assert all(worker.peer_gid == os.getegid() for worker in all_workers)
    assert all(worker.stderr == b"" for worker in all_workers)
    assert all(worker.stderr_bytes_seen == 0 for worker in all_workers)
    assert all(not worker.stderr_truncated for worker in all_workers)
    assert all(worker.stderr_complete for worker in all_workers)
    assert all(worker.stderr_drain_error is None for worker in all_workers)
    assert all(worker.channel_closed for worker in all_workers)
    assert all(
        worker.sent_frame_bytes is not None
        and worker.sent_frame_bytes > 0
        and worker.received_frame_bytes is not None
        and worker.received_frame_bytes > 0
        for worker in all_workers
    )
    for pid in all_pids:
        _assert_reaped(pid)


def test_real_child_failure_before_commit_reaps_every_launched_process() -> None:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=FIXTURE_SEED,
        run_seed=RUN_SEED,
        model_seed=MODEL_SEED,
    )
    factory = _FixtureCommandFactory(FIXTURE_SEED, RUN_SEED, mismatched_rank=1)

    with tempfile.TemporaryDirectory(prefix="sl-fail-", dir="/tmp") as raw_runtime:
        runtime_directory = Path(raw_runtime)
        socket_path = runtime_directory / f"{SESSION_ID}.sock"
        cluster = LocalProcessCluster(
            workload,
            world_size=WORLD_SIZE,
            runtime_directory=runtime_directory,
            command_factory=factory,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=MEMBERSHIP_EPOCH,
            timeout_seconds=30.0,
        )
        prior_state = cluster.committed_state

        with pytest.raises(LocalClusterPrecommitError) as raised:
            cluster.run_one_step()

        assert not socket_path.exists()
        assert not tuple(runtime_directory.glob("*.sock"))

    error = raised.value
    cleanup = error.cleanup
    assert error.prior_state == prior_state
    assert cluster.committed_state == prior_state
    assert cleanup.complete
    assert cleanup.listener_closed
    assert cleanup.process_set_closed
    assert cleanup.cleanup_errors == ()
    assert tuple(worker.rank for worker in cleanup.workers) == tuple(range(WORLD_SIZE))
    assert all(not worker.running and worker.returncode is not None for worker in cleanup.workers)
    assert cleanup.workers[1].returncode in {1, -signal.SIGTERM}
    assert cleanup.workers[1].stderr == b"shardlift-fixture-worker: worker failed\n"
    assert all(worker.stderr_complete for worker in cleanup.workers)
    assert all(worker.stderr_drain_error is None for worker in cleanup.workers)
    assert all(worker.peer_pid == worker.pid for worker in cleanup.workers)
    assert all(worker.peer_uid == os.geteuid() for worker in cleanup.workers)
    assert all(worker.peer_gid == os.getegid() for worker in cleanup.workers)
    assert all(worker.channel_closed for worker in cleanup.workers)
    assert len(factory.calls) == WORLD_SIZE
    _assert_factory_contract(factory)
    assert factory.calls[1][1][7] == str(RUN_SEED + 1)
    for worker in cleanup.workers:
        _assert_reaped(worker.pid)
