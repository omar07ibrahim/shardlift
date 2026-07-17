"""Deterministic torch-free checkpoint records and on-disk test fixtures."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Final

from shardlift.adamw import AdamWHyperparameters
from shardlift.checkpoint_authority import CheckpointCandidate, CheckpointExpectations
from shardlift.checkpoint_fs import DIRECTORY_MODE, REGULAR_FILE_MODE, PinnedCheckpointRoot
from shardlift.checkpoint_schema import (
    CheckpointCommit,
    CheckpointManifest,
    CheckpointOperation,
    CommitLocator,
    DataCursorRecord,
    LatestPointer,
    ManifestChunk,
    ManifestLineage,
    ManifestLocator,
    ManifestObjectState,
    ManifestRoots,
    ManifestTopology,
    ObjectKind,
    ObjectLocator,
    TensorObject,
    TensorObjectHeader,
    commit_sha256,
    encode_commit,
    encode_latest,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
    object_sha256,
)
from shardlift.ledger import DataLedger, LedgerCursor, step_cursor_sha256
from shardlift.runtime_policy import FROZEN_RUNTIME_POLICY
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    training_state_root_from_payloads,
)

RUN_ID: Final = "0" * 64
CONFIG_SHA256: Final = "1" * 64
DATASET_SHA256: Final = "2" * 64

_WRITER_PROCESS_CHUNK_STRIDE: Final = 0.25
_WRITER_PROCESS_SENTINEL_BASES: Final = (
    (10.0, 100.0, 200.0),
    (1_000.0, 1_100.0, 1_200.0),
)


def make_ledger(*, run_seed: int = 1) -> DataLedger:
    """Build the exact deterministic ledger used by checkpoint store tests."""
    return DataLedger(
        tuple(range(192)),
        run_seed=run_seed,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
    )


def make_expectations(*, run_seed: int = 1) -> CheckpointExpectations:
    """Build trusted identities independently of the fixture store contents."""
    return CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        ledger=make_ledger(run_seed=run_seed),
    )


def _payload(value: float, count: int) -> bytes:
    return struct.pack("<f", value) * count


def make_candidate(
    expectations: CheckpointExpectations,
    *,
    generation: int,
    cursor: LedgerCursor,
    target_world_size: int = 4,
    parameter_value: float = 0.25,
    first_moment_value: float = 0.0,
    second_moment_value: float = 0.0,
    chunk_value_stride: float = 0.0,
    parent: CheckpointCandidate | None = None,
    parent_commit_sha256: str | None = None,
    parent_manifest_sha256: str | None = None,
    source_world_size: int | None = None,
    optimizer: AdamWHyperparameters | None = None,
    roots_override: ManifestRoots | None = None,
) -> CheckpointCandidate:
    """Build one internally consistent candidate with canonical tensor objects."""
    selected_optimizer = AdamWHyperparameters() if optimizer is None else optimizer
    registry = StateRootRegistry(model_spec=expectations.model_spec, chunk_elements=4096)
    model_chunks: list[ChunkPayload] = []
    states: list[TensorAdamWChunkState] = []
    global_step = cursor.epoch * expectations.ledger.batches_per_epoch + cursor.batch
    for chunk_index, chunk in enumerate(registry.chunks):
        count = chunk.element_end - chunk.element_start
        chunk_offset = chunk_index * chunk_value_stride
        parameter = _payload(parameter_value + chunk_offset, count)
        first_moment = _payload(first_moment_value + chunk_offset, count)
        second_moment = _payload(second_moment_value + chunk_offset, count)
        model_chunks.append(ChunkPayload(chunk.chunk_id, parameter))
        states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                parameter,
                first_moment,
                second_moment,
                global_step,
            )
        )

    frozen_chunks = tuple(model_chunks)
    frozen_states = tuple(states)
    model_root = model_state_root_from_chunks(frozen_chunks, registry)
    optimizer_root = optimizer_state_root(frozen_states, registry, selected_optimizer)
    training_root = training_state_root_from_payloads(
        frozen_chunks,
        frozen_states,
        registry,
        selected_optimizer,
    )
    logical_root = logical_run_state_root(
        run_id=expectations.run_id,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=global_step,
        next_cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    roots = (
        ManifestRoots(
            model_state_sha256=model_root,
            optimizer_state_sha256=optimizer_root,
            training_state_sha256=training_root,
            logical_state_sha256=logical_root,
        )
        if roots_override is None
        else roots_override
    )

    objects: list[TensorObject] = []
    manifest_chunks: list[ManifestChunk] = []
    for chunk, state in zip(registry.chunks, frozen_states, strict=True):
        triple: list[TensorObject] = []
        raw_objects: tuple[tuple[ObjectKind, bytes], ...] = (
            ("parameter", state.parameter),
            ("first_moment", state.first_moment),
            ("second_moment", state.second_moment),
        )
        for kind, raw in raw_objects:
            triple.append(
                TensorObject(
                    header=TensorObjectHeader.for_chunk(
                        object_kind=kind,
                        run_id=expectations.run_id,
                        generation=generation,
                        global_step=global_step,
                        config_sha256=expectations.config_sha256,
                        dataset_sha256=expectations.dataset_sha256,
                        model_schema_sha256=registry.model_schema_sha256,
                        chunk=chunk,
                    ),
                    payload=raw,
                )
            )
        objects.extend(triple)
        manifest_chunks.append(
            ManifestChunk.from_chunk_spec(
                chunk,
                parameter_object_sha256=object_sha256(triple[0]),
                first_moment_object_sha256=object_sha256(triple[1]),
                second_moment_object_sha256=object_sha256(triple[2]),
            )
        )

    selected_parent_commit: str | None
    selected_parent_manifest: str | None
    selected_source_world: int | None
    if parent is not None:
        selected_parent_commit = commit_sha256(parent.commit)
        selected_parent_manifest = manifest_sha256(parent.manifest)
        selected_source_world = parent.manifest.topology.world_size
    else:
        selected_parent_commit = parent_commit_sha256
        selected_parent_manifest = parent_manifest_sha256
        selected_source_world = source_world_size

    operation_name: CheckpointOperation = (
        "snapshot"
        if generation == 0
        else "offline_reshard"
        if cursor == (parent.manifest.data_cursor.cursor if parent is not None else None)
        and target_world_size
        != (parent.manifest.topology.world_size if parent is not None else selected_source_world)
        else "training_checkpoint"
    )
    manifest = CheckpointManifest(
        run_id=expectations.run_id,
        generation=generation,
        parent_manifest_sha256=selected_parent_manifest,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        chunk_schema_version=1,
        chunk_elements=4096,
        global_step=global_step,
        data_cursor=DataCursorRecord.from_ledger(expectations.ledger, cursor),
        optimizer=selected_optimizer,
        roots=roots,
        runtime_state=FROZEN_RUNTIME_POLICY,
        topology=ManifestTopology(world_size=target_world_size),
        lineage=ManifestLineage(
            operation=operation_name,
            source_world_size=selected_source_world,
            target_world_size=target_world_size,
        ),
        chunks=tuple(manifest_chunks),
    )
    commit = CheckpointCommit(
        run_id=expectations.run_id,
        generation=generation,
        parent_commit_sha256=selected_parent_commit,
        parent_manifest_sha256=selected_parent_manifest,
        manifest_sha256=manifest_sha256(manifest),
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    return CheckpointCandidate(commit=commit, manifest=manifest, objects=tuple(objects))


def _writer_process_sentinel_bases(generation: int) -> tuple[float, float, float]:
    if type(generation) is not int or generation not in (0, 1):
        raise ValueError("writer process sentinel generation must be zero or one")
    return _WRITER_PROCESS_SENTINEL_BASES[generation]


def make_writer_process_case() -> tuple[
    CheckpointExpectations,
    CheckpointCandidate,
    CheckpointCandidate,
]:
    """Build old/new process fixtures with unique p/m/v bytes for every chunk."""

    expectations = make_expectations()
    genesis_parameter, genesis_first, genesis_second = _writer_process_sentinel_bases(0)
    genesis = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=genesis_parameter,
        first_moment_value=genesis_first,
        second_moment_value=genesis_second,
        chunk_value_stride=_WRITER_PROCESS_CHUNK_STRIDE,
    )
    child_parameter, child_first, child_second = _writer_process_sentinel_bases(1)
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        target_world_size=4,
        parameter_value=child_parameter,
        first_moment_value=child_first,
        second_moment_value=child_second,
        chunk_value_stride=_WRITER_PROCESS_CHUNK_STRIDE,
        parent=genesis,
    )
    return expectations, genesis, child


def writer_process_expected_state(
    expectations: CheckpointExpectations,
    *,
    generation: int,
) -> ManifestObjectState:
    """Construct process-test p/m/v state without checkpoint serializers or verification."""

    parameter_base, first_moment_base, second_moment_base = _writer_process_sentinel_bases(
        generation
    )
    registry = StateRootRegistry(model_spec=expectations.model_spec, chunk_elements=4096)
    model_chunks: list[ChunkPayload] = []
    optimizer_states: list[TensorAdamWChunkState] = []
    for chunk_index, chunk in enumerate(registry.chunks):
        count = chunk.element_end - chunk.element_start
        chunk_offset = chunk_index * _WRITER_PROCESS_CHUNK_STRIDE
        parameter = struct.pack("<f", parameter_base + chunk_offset) * count
        first_moment = struct.pack("<f", first_moment_base + chunk_offset) * count
        second_moment = struct.pack("<f", second_moment_base + chunk_offset) * count
        model_chunks.append(ChunkPayload(chunk.chunk_id, parameter))
        optimizer_states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                parameter,
                first_moment,
                second_moment,
                generation,
            )
        )
    return ManifestObjectState(
        model_chunks=tuple(model_chunks),
        optimizer_states=tuple(optimizer_states),
    )


def make_chain(
    expectations: CheckpointExpectations,
) -> tuple[CheckpointCandidate, CheckpointCandidate, CheckpointCandidate]:
    """Build a deterministic three-generation authority chain."""
    genesis = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    first = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        target_world_size=4,
        parameter_value=0.2,
        parent=genesis,
    )
    second = make_candidate(
        expectations,
        generation=2,
        cursor=LedgerCursor(1, 0),
        target_world_size=4,
        parameter_value=0.3,
        parent=first,
    )
    return genesis, first, second


def make_latest(candidate: CheckpointCandidate) -> LatestPointer:
    """Build the rebuildable pointer for a candidate."""
    return LatestPointer(
        run_id=candidate.commit.run_id,
        generation=candidate.commit.generation,
        commit_sha256=commit_sha256(candidate.commit),
        manifest_sha256=manifest_sha256(candidate.manifest),
    )


def _ensure_directory(path: Path) -> None:
    path.mkdir(mode=DIRECTORY_MODE, exist_ok=True)
    path.chmod(DIRECTORY_MODE)


def _write_file(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC
    descriptor = os.open(path, flags, REGULAR_FILE_MODE)
    try:
        os.fchmod(descriptor, REGULAR_FILE_MODE)
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("fixture write made no progress")
            view = view[written:]
    finally:
        os.close(descriptor)


def initialize_store_root(path: Path) -> None:
    """Create and initialize one exact managed root for filesystem fixture tests."""
    path.mkdir(mode=DIRECTORY_MODE, exist_ok=True)
    path.chmod(DIRECTORY_MODE)
    with PinnedCheckpointRoot(path) as root:
        root.initialize()


def install_candidate(root_path: Path, candidate: CheckpointCandidate) -> None:
    """Install one candidate by its canonical v0.1 content-derived locators."""
    objects_root = root_path / "objects" / "sha256"
    for checkpoint_object in candidate.objects:
        encoded_object = encode_object_frame(checkpoint_object)
        locator = ObjectLocator(object_sha256=object_sha256(encoded_object))
        fanout_path = objects_root / locator.fanout
        _ensure_directory(fanout_path)
        _write_file(fanout_path / locator.object_name, encoded_object)

    encoded_manifest = encode_manifest(candidate.manifest)
    manifest_locator = ManifestLocator(
        generation=candidate.manifest.generation,
        manifest_sha256=manifest_sha256(encoded_manifest),
    )
    _write_file(root_path / "manifests" / manifest_locator.filename, encoded_manifest)

    encoded_commit = encode_commit(candidate.commit)
    commit_locator = CommitLocator(
        generation=candidate.commit.generation,
        commit_sha256=commit_sha256(encoded_commit),
    )
    _write_file(root_path / "commits" / commit_locator.filename, encoded_commit)


def install_latest(root_path: Path, pointer: LatestPointer) -> None:
    """Install or replace the non-authoritative canonical LATEST fixture hint."""
    _write_file(root_path / "refs" / "LATEST", encode_latest(pointer))


__all__ = [
    "CONFIG_SHA256",
    "DATASET_SHA256",
    "RUN_ID",
    "initialize_store_root",
    "install_candidate",
    "install_latest",
    "make_candidate",
    "make_chain",
    "make_expectations",
    "make_latest",
    "make_ledger",
    "make_writer_process_case",
    "writer_process_expected_state",
]
