#!/usr/bin/env python3
"""Fail-closed verifier and manifest writer for canonical killer-demo evidence."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

_EXPECTED_RUNTIME_DISTRIBUTIONS: Final = {
    "filelock": "3.30.3",
    "fsspec": "2026.6.0",
    "jinja2": "3.1.6",
    "markupsafe": "3.0.3",
    "mpmath": "1.3.0",
    "networkx": "3.6.1",
    "pip": "26.1.2",
    "setuptools": "83.0.0",
    "sympy": "1.14.0",
    "torch": "2.13.0+cpu",
    "typing-extensions": "4.16.0",
}
_EXPECTED_RUNTIME_WHEELS: Final = {
    "filelock-3.30.3-py3-none-any.whl": (
        "06e1c6d5e12277022172b7f8d090affe0e8f940f1a37ca45f548855ee51a6b86"
    ),
    "fsspec-2026.6.0-py3-none-any.whl": (
        "02e0b71817df9b2169dc30a16832045764def1191b43dcff5bb85bdee212d2a1"
    ),
    "jinja2-3.1.6-py3-none-any.whl": (
        "85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67"
    ),
    "markupsafe-3.0.3-cp314-cp314-manylinux2014_x86_64.manylinux_2_17_x86_64."
    "manylinux_2_28_x86_64.whl": (
        "457a69a9577064c05a97c41f4e65148652db078a3a509039e64d3467b9e7ef97"
    ),
    "mpmath-1.3.0-py3-none-any.whl": (
        "a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c"
    ),
    "networkx-3.6.1-py3-none-any.whl": (
        "d47fbf302e7d9cbbb9e2555a0d267983d2aa476bac30e90dfbe5669bd57f3762"
    ),
    "pip-26.1.2-py3-none-any.whl": (
        "382ff9f685ee3bc25864f820aa50505825f10f5458ffff07e30a6d96e5715cab"
    ),
    "setuptools-83.0.0-py3-none-any.whl": (
        "29b23c360f22f414dc7336bb39178cc7bcbf6021ed2733cde173f09dba19abb3"
    ),
    "sympy-1.14.0-py3-none-any.whl": (
        "e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5"
    ),
    "torch-2.13.0+cpu-cp314-cp314-manylinux_2_28_x86_64.whl": (
        "d20fa53ee744502fa4c69818a720b05ca0d37abd055d4f6e66cae155114bc691"
    ),
    "typing_extensions-4.16.0-py3-none-any.whl": (
        "481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8"
    ),
}
_EXPECTED_TORCH_VERSION: Final = _EXPECTED_RUNTIME_DISTRIBUTIONS["torch"]
_EXPECTED_PYTHON_VERSION: Final = (3, 14, 4)
_DEMO_RUN_ID_SCHEMA: Final = "shardlift.killer-demo.run-id.v1"
_MAX_BUNDLE_FILES: Final = 5_000
_MAX_BUNDLE_BYTES: Final = 256 * 1024 * 1024
_MAX_CLI_OUTPUT_BYTES: Final = 4_096
_READ_BYTES: Final = 1024 * 1024


class CanonicalEvidenceError(RuntimeError):
    """The requested canonical evidence contract was not established."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CanonicalEvidenceError(message)


def _absolute_existing_path(raw: str, *, directory: bool) -> Path:
    path = Path(raw)
    _require(
        path.is_absolute() and ".." not in path.parts, "paths must be normalized absolute paths"
    )
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise CanonicalEvidenceError(f"cannot resolve required path: {path}") from error
    _require(resolved == path, f"required path must not traverse a symlink: {path}")
    if directory:
        _require(path.is_dir(), f"required directory is missing: {path}")
    else:
        _require(path.is_file(), f"required regular file is missing: {path}")
    return path


def _command(command: list[str], *, cwd: Path | None = None) -> bytes:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CanonicalEvidenceError(f"cannot execute provenance command: {command[0]}") from error
    _require(completed.returncode == 0, f"provenance command failed: {command[0]}")
    _require(not completed.stderr, f"provenance command wrote stderr: {command[0]}")
    return completed.stdout


def _filesystem_type(path: Path) -> str:
    encoded = _command(
        [
            "findmnt",
            "--first-only",
            "--noheadings",
            "--output",
            "FSTYPE",
            "--target",
            os.fspath(path),
        ]
    )
    try:
        filesystem = encoded.decode("ascii", errors="strict").strip()
    except UnicodeDecodeError as error:
        raise CanonicalEvidenceError("filesystem identity is not ASCII") from error
    _require(filesystem == "ext4", f"canonical evidence requires ext4, observed {filesystem!r}")
    return filesystem


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb", buffering=0) as stream:
            while chunk := stream.read(_READ_BYTES):
                digest.update(chunk)
    except OSError as error:
        raise CanonicalEvidenceError(f"cannot hash evidence file: {path}") from error
    return digest.hexdigest()


def _verify_runtime_wheelhouse(directory: Path) -> list[dict[str, Any]]:
    try:
        metadata = directory.stat(follow_symlinks=False)
        entries = tuple(directory.iterdir())
    except OSError as error:
        raise CanonicalEvidenceError("cannot inspect retained runtime wheelhouse") from error
    _require(stat.S_ISDIR(metadata.st_mode), "runtime wheelhouse is not a directory")
    _require(metadata.st_uid == os.geteuid(), "runtime wheelhouse has the wrong owner")
    _require(stat.S_IMODE(metadata.st_mode) == 0o700, "runtime wheelhouse is not mode 0700")
    wheels = {entry.name: entry for entry in entries if entry.suffix == ".whl"}
    _require(
        set(wheels) == set(_EXPECTED_RUNTIME_WHEELS),
        "runtime wheelhouse does not contain the exact locked artifact set",
    )
    _require(
        {entry.name for entry in entries} == {*_EXPECTED_RUNTIME_WHEELS, "SHA256SUMS"},
        "runtime wheelhouse contains an unexpected artifact",
    )
    records: list[dict[str, Any]] = []
    for filename in sorted(_EXPECTED_RUNTIME_WHEELS):
        path = wheels[filename]
        file_metadata = path.stat(follow_symlinks=False)
        _require(
            stat.S_ISREG(file_metadata.st_mode), f"runtime artifact is not regular: {filename}"
        )
        _require(
            file_metadata.st_uid == os.geteuid(), f"runtime artifact owner differs: {filename}"
        )
        _require(file_metadata.st_nlink == 1, f"runtime artifact is multiply linked: {filename}")
        _require(
            stat.S_IMODE(file_metadata.st_mode) == 0o600,
            f"runtime artifact is not mode 0600: {filename}",
        )
        digest = _sha256(path)
        _require(digest == _EXPECTED_RUNTIME_WHEELS[filename], f"runtime hash differs: {filename}")
        records.append({"bytes": file_metadata.st_size, "filename": filename, "sha256": digest})
    checksum_path = directory / "SHA256SUMS"
    try:
        checksum_metadata = checksum_path.stat(follow_symlinks=False)
        checksum_bytes = checksum_path.read_bytes()
    except OSError as error:
        raise CanonicalEvidenceError("cannot read retained runtime checksums") from error
    _require(stat.S_ISREG(checksum_metadata.st_mode), "runtime checksum is not regular")
    _require(checksum_metadata.st_uid == os.geteuid(), "runtime checksum owner differs")
    _require(checksum_metadata.st_nlink == 1, "runtime checksum is multiply linked")
    _require(stat.S_IMODE(checksum_metadata.st_mode) == 0o600, "runtime checksum mode differs")
    expected_checksums = "".join(
        f"{_EXPECTED_RUNTIME_WHEELS[filename]}  {filename}\n"
        for filename in sorted(_EXPECTED_RUNTIME_WHEELS)
    ).encode("ascii")
    _require(checksum_bytes == expected_checksums, "runtime checksum manifest is not canonical")
    return records


def _normalized_distribution_name(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def _verify_runtime_distributions() -> dict[str, str]:
    installed: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        raw_name = distribution.metadata["Name"]
        _require(type(raw_name) is str and bool(raw_name), "installed distribution has no name")
        name = _normalized_distribution_name(raw_name)
        _require(name not in installed, f"installed distribution identity is duplicated: {name}")
        installed[name] = distribution.version
    _require(
        installed == _EXPECTED_RUNTIME_DISTRIBUTIONS,
        "installed runtime distributions differ from the exact lock",
    )
    return dict(sorted(installed.items()))


def _verify_freeze_provenance(path: Path) -> dict[str, Any]:
    try:
        metadata = path.stat(follow_symlinks=False)
        retained = path.read_bytes()
    except OSError as error:
        raise CanonicalEvidenceError("cannot read retained package provenance") from error
    _require(stat.S_ISREG(metadata.st_mode), "package provenance is not a regular file")
    _require(metadata.st_uid == os.geteuid(), "package provenance has the wrong owner")
    _require(metadata.st_nlink == 1, "package provenance is multiply linked")
    _require(stat.S_IMODE(metadata.st_mode) == 0o600, "package provenance is not mode 0600")
    _require(0 < len(retained) <= 16_384, "package provenance exceeds its byte budget")
    current = _command([sys.executable, "-m", "pip", "freeze", "--all"])
    _require(retained == current, "retained package provenance differs from the runtime")
    return {"bytes": len(retained), "sha256": hashlib.sha256(retained).hexdigest()}


def _verify_retained_lock(retained_path: Path, tracked_path: Path) -> dict[str, Any]:
    try:
        metadata = retained_path.stat(follow_symlinks=False)
        retained = retained_path.read_bytes()
        tracked = tracked_path.read_bytes()
    except OSError as error:
        raise CanonicalEvidenceError("cannot read canonical runtime lock provenance") from error
    _require(stat.S_ISREG(metadata.st_mode), "retained runtime lock is not a regular file")
    _require(metadata.st_uid == os.geteuid(), "retained runtime lock has the wrong owner")
    _require(metadata.st_nlink == 1, "retained runtime lock is multiply linked")
    _require(stat.S_IMODE(metadata.st_mode) == 0o600, "retained runtime lock is not mode 0600")
    _require(0 < len(retained) <= 16_384, "retained runtime lock exceeds its byte budget")
    _require(retained == tracked, "retained runtime lock differs from the clean checkout")
    return {"bytes": len(retained), "sha256": hashlib.sha256(retained).hexdigest()}


def _tree_manifest(root: Path, evidence_root: Path) -> dict[str, Any]:
    try:
        root_metadata = root.stat(follow_symlinks=False)
    except OSError as error:
        raise CanonicalEvidenceError(f"cannot inspect evidence directory: {root}") from error
    _require(stat.S_ISDIR(root_metadata.st_mode), f"evidence root is not a directory: {root}")
    _require(
        stat.S_IMODE(root_metadata.st_mode) == 0o700, f"evidence root is not mode 0700: {root}"
    )
    _require(root_metadata.st_uid == os.geteuid(), f"evidence root has the wrong owner: {root}")

    directories: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    total_bytes = 0
    for directory, raw_directories, raw_files in os.walk(root, topdown=True, followlinks=False):
        raw_directories.sort()
        raw_files.sort()
        directory_path = Path(directory)
        for name in raw_directories:
            child = directory_path / name
            metadata = child.stat(follow_symlinks=False)
            _require(stat.S_ISDIR(metadata.st_mode), f"non-directory in evidence tree: {child}")
            _require(
                metadata.st_dev == root_metadata.st_dev, f"cross-device evidence tree: {child}"
            )
            _require(metadata.st_uid == os.geteuid(), f"wrong owner in evidence tree: {child}")
            _require(stat.S_IMODE(metadata.st_mode) == 0o700, f"unsafe directory mode: {child}")
            directories.append(
                {
                    "mode": "0700",
                    "path": child.relative_to(evidence_root).as_posix(),
                }
            )
        for name in raw_files:
            child = directory_path / name
            metadata = child.stat(follow_symlinks=False)
            _require(stat.S_ISREG(metadata.st_mode), f"non-regular evidence file: {child}")
            _require(
                metadata.st_dev == root_metadata.st_dev, f"cross-device evidence file: {child}"
            )
            _require(metadata.st_uid == os.geteuid(), f"wrong owner for evidence file: {child}")
            _require(metadata.st_nlink == 1, f"multiply linked evidence file: {child}")
            _require(stat.S_IMODE(metadata.st_mode) == 0o600, f"unsafe evidence file mode: {child}")
            total_bytes += metadata.st_size
            _require(
                len(files) < _MAX_BUNDLE_FILES, "evidence bundle exceeds its file-count budget"
            )
            _require(total_bytes <= _MAX_BUNDLE_BYTES, "evidence bundle exceeds its byte budget")
            files.append(
                {
                    "bytes": metadata.st_size,
                    "mode": "0600",
                    "path": child.relative_to(evidence_root).as_posix(),
                    "sha256": _sha256(child),
                }
            )
    return {
        "directories": directories,
        "file_count": len(files),
        "files": files,
        "total_bytes": total_bytes,
    }


def _verify_trusted_cache(directory: Path) -> None:
    from shardlift.fashion_mnist import FASHION_MNIST_RESOURCES

    try:
        root_metadata = directory.stat(follow_symlinks=False)
        entries = tuple(directory.iterdir())
    except OSError as error:
        raise CanonicalEvidenceError("cannot inspect retained Fashion-MNIST cache") from error
    _require(stat.S_ISDIR(root_metadata.st_mode), "Fashion-MNIST cache is not a directory")
    _require(root_metadata.st_uid == os.geteuid(), "Fashion-MNIST cache has the wrong owner")
    _require(stat.S_IMODE(root_metadata.st_mode) == 0o700, "Fashion-MNIST cache is not mode 0700")
    expected_names = {resource.filename for resource in FASHION_MNIST_RESOURCES}
    _require(
        {entry.name for entry in entries} == expected_names,
        "Fashion-MNIST cache does not contain the exact pinned resource set",
    )
    resources = {resource.filename: resource for resource in FASHION_MNIST_RESOURCES}
    for entry in entries:
        resource = resources[entry.name]
        try:
            metadata = entry.stat(follow_symlinks=False)
        except OSError as error:
            raise CanonicalEvidenceError(
                "cannot inspect retained Fashion-MNIST resource"
            ) from error
        _require(stat.S_ISREG(metadata.st_mode), "Fashion-MNIST resource is not regular")
        _require(metadata.st_dev == root_metadata.st_dev, "Fashion-MNIST cache crosses devices")
        _require(metadata.st_uid == os.geteuid(), "Fashion-MNIST resource has the wrong owner")
        _require(metadata.st_nlink == 1, "Fashion-MNIST resource is multiply linked")
        _require(stat.S_IMODE(metadata.st_mode) == 0o600, "Fashion-MNIST resource is not mode 0600")
        _require(
            0 < metadata.st_size <= resource.max_compressed_bytes,
            "Fashion-MNIST resource violates its byte budget",
        )


def _load_trusted_workload(cache_directory: Path) -> tuple[Any, Any, str]:
    from shardlift.audit import AUDIT_CONTRACT_SHA256
    from shardlift.checkpoint_authority import CheckpointExpectations
    from shardlift.fashion_mnist import FashionMNISTDownloadError, load_fashion_mnist
    from shardlift.killer_demo import DEMO_MODEL_SEED, DEMO_RUN_SEED, DEMO_SUBSET_COUNT
    from shardlift.ledger import DataLedger
    from shardlift.workload import FashionMNISTWorkload

    _verify_trusted_cache(cache_directory)

    def reject_download(url: str, *, max_bytes: int) -> bytes:
        del url, max_bytes
        raise FashionMNISTDownloadError("canonical verification is offline-only")

    dataset = load_fashion_mnist(cache_directory, downloader=reject_download)
    _require(
        dataset.train.count == 60_000 and dataset.test.count == 10_000,
        "Fashion-MNIST split counts differ from the frozen contract",
    )
    workload = FashionMNISTWorkload(
        dataset.train,
        tuple(range(DEMO_SUBSET_COUNT)),
        run_seed=DEMO_RUN_SEED,
        model_seed=DEMO_MODEL_SEED,
        source_commit=dataset.source_commit,
    )
    run_document = {
        "configuration_sha256": workload.config_sha256,
        "contract_sha256": AUDIT_CONTRACT_SHA256,
        "dataset_sha256": workload.dataset_sha256,
        "model_schema_sha256": workload.model_spec.sha256,
        "schema": _DEMO_RUN_ID_SCHEMA,
        "workload_sha256": workload.workload_sha256,
    }
    encoded_run = json.dumps(
        run_document,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    run_id = hashlib.sha256(encoded_run).hexdigest()
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=DEMO_RUN_SEED,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    expectations = CheckpointExpectations(
        run_id=run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    return workload, expectations, run_id


def _recover_expected_head(
    checkpoint_directory: Path,
    *,
    expected_chain: tuple[tuple[Any, Any | None], ...],
    expectations: Any,
    name: str,
) -> tuple[Any, dict[str, Any]]:
    from shardlift.checkpoint_authority import (
        PointerStatus,
        RollbackAnchors,
        VerifiedCheckpointHead,
    )
    from shardlift.checkpoint_store import CheckpointStore
    from shardlift.killer_demo import DEMO_SCAN_LIMITS

    _require(bool(expected_chain), f"{name} expected authority chain is empty")
    expected_head = expected_chain[-1][0]
    anchors = RollbackAnchors(
        minimum_generation=expected_head.generation,
        required_ancestor_commit_sha256=expected_head.commit_sha256,
    )
    with CheckpointStore.open(checkpoint_directory) as store:
        head = store.recover(
            expectations,
            limits=DEMO_SCAN_LIMITS,
            anchors=anchors,
        )
    if type(head) is not VerifiedCheckpointHead:
        raise CanonicalEvidenceError(f"{name} recovery did not select a head")
    _require(head.pointer_status is PointerStatus.CURRENT, f"{name} LATEST is not current")
    _require(
        len(head.chain) == len(expected_chain),
        f"{name} authority chain has the wrong exact length",
    )
    chain_records: list[dict[str, Any]] = []
    for offset, (node, (expected, state)) in enumerate(
        zip(head.chain, expected_chain, strict=True)
    ):
        manifest = node.verified_manifest.manifest
        roots = manifest.roots
        node_name = f"{name} chain node {offset}"
        _require(
            manifest.run_id == expectations.run_id
            and manifest.config_sha256 == expectations.config_sha256
            and manifest.dataset_sha256 == expectations.dataset_sha256
            and manifest.model_schema_sha256 == expectations.model_spec.sha256,
            f"{node_name} differs from trusted workload identities",
        )
        _require(
            manifest.generation == expected.generation
            and node.commit_sha256 == expected.commit_sha256
            and node.verified_manifest.manifest_sha256 == expected.manifest_sha256
            and manifest.global_step == expected.global_step
            and manifest.topology.world_size == expected.world_size
            and roots.logical_state_sha256 == expected.logical_state_sha256,
            f"{node_name} differs from its exact audited checkpoint identity",
        )
        if state is not None:
            _require(
                state.world_size == manifest.topology.world_size
                and state.model_state_sha256 == roots.model_state_sha256
                and state.optimizer_state_sha256 == roots.optimizer_state_sha256
                and state.training_state_sha256 == roots.training_state_sha256
                and state.logical_state_sha256 == roots.logical_state_sha256,
                f"{node_name} differs from its exact audited semantic roots",
            )
        chain_records.append(
            {
                "commit_sha256": node.commit_sha256,
                "generation": manifest.generation,
                "global_step": manifest.global_step,
                "logical_state_sha256": roots.logical_state_sha256,
                "manifest_sha256": node.verified_manifest.manifest_sha256,
                "world_size": manifest.topology.world_size,
            }
        )
    _require(head.head is head.chain[-1], f"{name} selected head is not the chain tail")
    head_record = chain_records[-1]
    return head, {
        **head_record,
        "chain_commit_sha256s": [record["commit_sha256"] for record in chain_records],
    }


def _verify_bundle_impl(
    run_directory: Path,
    *,
    barrier: str,
    candidate_installed: bool,
    final_step: int,
    revision: str,
    actual_python: str,
    actual_torch: str,
    cache_directory: Path,
) -> dict[str, Any]:
    from shardlift.audit import (
        AUDIT_CONTRACT_SHA256,
        AuditWorkerGroup,
        killer_demo_session_id,
        verify_audit_evaluation_binding,
    )
    from shardlift.demo_artifacts import DemoArtifactBundle, verify_bundle
    from shardlift.evaluation import encode_evaluation_evidence, verify_evaluation_evidence
    from shardlift.killer_demo import DEMO_MODEL_SEED

    bundle = verify_bundle(run_directory)
    _require(type(bundle) is DemoArtifactBundle, "bundle verifier returned an unexpected DTO")
    body = bundle.audit.body
    workload, expectations, trusted_run_id = _load_trusted_workload(cache_directory)
    _require(
        body.contract.contract_sha256 == AUDIT_CONTRACT_SHA256,
        "audit contract differs from the frozen trusted contract",
    )
    _require(
        body.inputs.run_id == trusted_run_id, "audit run identity is not independently derived"
    )
    _require(
        body.inputs.dataset_sha256 == workload.dataset_sha256
        and body.inputs.configuration_sha256 == workload.config_sha256
        and body.inputs.workload_sha256 == workload.workload_sha256
        and body.inputs.model_schema_sha256 == workload.model_spec.sha256,
        "audit input hashes differ from the trusted frozen workload",
    )
    _require(
        body.invocation.model_seed == DEMO_MODEL_SEED == workload.model_seed,
        "audit model seed differs from the trusted frozen model seed",
    )
    _require(body.fault.event.barrier.value == barrier, "audit records the wrong crash barrier")
    _require(
        body.checkpoints.candidate_installed is candidate_installed,
        "audit records the wrong crash visibility",
    )
    _require(body.checkpoints.final.world_size == 3, "final checkpoint is not W3")
    _require(body.checkpoints.final.global_step == final_step, "final checkpoint step is wrong")
    _require(body.checkpoints.reference.world_size == 4, "reference checkpoint is not W4")
    _require(
        body.checkpoints.reference.global_step == body.checkpoints.final.global_step,
        "reference and final checkpoints do not identify the same step",
    )
    _require(
        body.checkpoints.reference.logical_state_sha256
        == body.checkpoints.final.logical_state_sha256,
        "reference and final logical states differ",
    )
    _require(body.states.recovered_w4.world_size == 4, "recovery continuation is not W4")
    _require(
        body.states.recovered_w4.logical_state_sha256 == body.states.final_w3.logical_state_sha256,
        "independent W4 recovery and W3 continuation differ",
    )
    _require(len(body.processes.workers) == 19, "audit does not contain all 19 worker exits")
    expected_epochs = {
        AuditWorkerGroup.W4_COLD: 0,
        AuditWorkerGroup.W4_STEP2: 1,
        AuditWorkerGroup.W4_STEP3: 2,
        AuditWorkerGroup.W4_RECOVERED: 3,
        AuditWorkerGroup.W3_CONTINUATION: 4,
    }
    sessions: dict[AuditWorkerGroup, str] = {}
    for worker in body.processes.workers:
        _require(worker.run_id == body.inputs.run_id, "worker run is not input-bound")
        _require(
            worker.membership_epoch == expected_epochs[worker.group],
            "worker group has the wrong canonical membership epoch",
        )
        expected_session = killer_demo_session_id(body.invocation.invocation_id, worker.group)
        _require(worker.session_id == expected_session, "worker session is not invocation-bound")
        prior = sessions.setdefault(worker.group, worker.session_id)
        _require(prior == worker.session_id, "worker group uses more than one session")
    _require(set(sessions) == set(AuditWorkerGroup), "audit omits a canonical worker session")
    _require(len(set(sessions.values())) == 5, "canonical worker sessions are not distinct")
    _require(body.processes.recovery.returncode == 0, "fresh recovery process did not succeed")
    _require(body.processes.recovery.reaped is True, "fresh recovery process was not reaped")
    _require(body.processes.recovery.output_closed is True, "fresh recovery output stayed open")
    _require(body.processes.recovery.evidence_bytes_seen > 0, "fresh recovery emitted no evidence")
    _require(body.evaluation.exact_logits_match is True, "fixed-probe logits are not exact")
    _require(body.environment.git_revision == revision, "audit Git revision differs from checkout")
    _require(body.environment.git_dirty is False, "audit was produced from a dirty checkout")
    _require(body.environment.python_version == actual_python, "audit Python version differs")
    _require(body.environment.torch_version == actual_torch, "audit PyTorch version differs")
    _require(body.environment.platform == platform.platform(), "audit platform differs from host")
    _require(body.environment.kernel == platform.release(), "audit kernel differs from host")

    main_chain: tuple[tuple[Any, Any | None], ...]
    reference_chain: tuple[tuple[Any, Any | None], ...]
    if candidate_installed:
        main_chain = (
            (body.checkpoints.genesis, None),
            (body.checkpoints.candidate, body.states.selected_w4),
            (body.checkpoints.reshard, body.states.resharded_w3),
            (body.checkpoints.final, body.states.final_w3),
        )
        reference_chain = (
            (body.checkpoints.genesis, None),
            (body.checkpoints.candidate, body.states.selected_w4),
            (body.checkpoints.reference, body.states.recovered_w4),
        )
    else:
        main_chain = (
            (body.checkpoints.genesis, body.states.selected_w4),
            (body.checkpoints.reshard, body.states.resharded_w3),
            (body.checkpoints.final, body.states.final_w3),
        )
        reference_chain = (
            (body.checkpoints.genesis, body.states.selected_w4),
            (body.checkpoints.reference, body.states.recovered_w4),
        )
    reference_head, reference_provenance = _recover_expected_head(
        run_directory / "reference-checkpoint",
        expected_chain=reference_chain,
        expectations=expectations,
        name="reference checkpoint",
    )
    final_head, final_provenance = _recover_expected_head(
        run_directory / "checkpoint",
        expected_chain=main_chain,
        expectations=expectations,
        name="final checkpoint",
    )
    trusted_reference = verify_evaluation_evidence(
        bundle.reference_evaluation,
        reference_head,
        expectations,
        workload,
        cache_directory,
    )
    trusted_recovered = verify_evaluation_evidence(
        bundle.recovered_evaluation,
        final_head,
        expectations,
        workload,
        cache_directory,
    )
    verify_audit_evaluation_binding(bundle.audit, trusted_reference, trusted_recovered)
    trusted_reference_sha256 = hashlib.sha256(
        encode_evaluation_evidence(trusted_reference)
    ).hexdigest()
    trusted_recovered_sha256 = hashlib.sha256(
        encode_evaluation_evidence(trusted_recovered)
    ).hexdigest()
    return {
        "audit_body_sha256": bundle.audit.body_sha256,
        "barrier": barrier,
        "candidate_installed": candidate_installed,
        "final_commit_sha256": body.checkpoints.final.commit_sha256,
        "final_global_step": body.checkpoints.final.global_step,
        "final_logical_state_sha256": body.checkpoints.final.logical_state_sha256,
        "replayed_steps": body.checkpoints.replayed_steps,
        "trusted_provenance": {
            "configuration_sha256": workload.config_sha256,
            "dataset_sha256": workload.dataset_sha256,
            "final_head": final_provenance,
            "model_schema_sha256": workload.model_spec.sha256,
            "recovered_evaluation_sha256": trusted_recovered_sha256,
            "reference_evaluation_sha256": trusted_reference_sha256,
            "reference_head": reference_provenance,
            "run_id": trusted_run_id,
            "workload_sha256": workload.workload_sha256,
        },
        "worker_sessions": {
            group.value: {
                "membership_epoch": expected_epochs[group],
                "session_id": sessions[group],
            }
            for group in AuditWorkerGroup
        },
    }


def _verify_bundle(
    run_directory: Path,
    *,
    barrier: str,
    candidate_installed: bool,
    final_step: int,
    revision: str,
    actual_python: str,
    actual_torch: str,
    cache_directory: Path,
) -> dict[str, Any]:
    try:
        return _verify_bundle_impl(
            run_directory,
            barrier=barrier,
            candidate_installed=candidate_installed,
            final_step=final_step,
            revision=revision,
            actual_python=actual_python,
            actual_torch=actual_torch,
            cache_directory=cache_directory,
        )
    except CanonicalEvidenceError:
        raise
    except Exception as error:
        raise CanonicalEvidenceError("trusted demo bundle verification failed") from error


def _verify_cli_output(
    path: Path,
    *,
    run_directory: Path,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    try:
        metadata = path.stat(follow_symlinks=False)
        encoded = path.read_bytes()
    except OSError as error:
        raise CanonicalEvidenceError(f"cannot read retained CLI output: {path}") from error
    _require(stat.S_ISREG(metadata.st_mode), "retained CLI output is not a regular file")
    _require(metadata.st_uid == os.geteuid(), "retained CLI output has the wrong owner")
    _require(metadata.st_nlink == 1, "retained CLI output is multiply linked")
    _require(stat.S_IMODE(metadata.st_mode) == 0o600, "retained CLI output is not mode 0600")
    _require(0 < len(encoded) <= _MAX_CLI_OUTPUT_BYTES, "retained CLI output exceeds its budget")
    try:
        record = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CanonicalEvidenceError("retained CLI output is not UTF-8 JSON") from error
    _require(type(record) is dict, "retained CLI output is not a JSON object")
    canonical = json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    _require(encoded == canonical.encode("ascii") + b"\n", "retained CLI output is not canonical")
    expected = {
        "audit_body_sha256": bundle["audit_body_sha256"],
        "audit_path": os.fspath(run_directory / "audit.json"),
        "barrier": bundle["barrier"],
        "final_commit_sha256": bundle["final_commit_sha256"],
        "final_global_step": bundle["final_global_step"],
        "run_directory": os.fspath(run_directory),
        "status": "ok",
    }
    _require(record == expected, "retained CLI output differs from the verified bundle")
    return {
        "bytes": len(encoded),
        "path": path.name,
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _git_revision(repository: Path) -> str:
    raw = _command(["git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=repository)
    try:
        revision = raw.decode("ascii", errors="strict").strip()
    except UnicodeDecodeError as error:
        raise CanonicalEvidenceError("Git revision is not ASCII") from error
    _require(len(revision) == 40 and revision.isascii(), "Git revision is not a full object ID")
    _require(
        all(character in "0123456789abcdef" for character in revision), "Git revision is invalid"
    )
    status = _command(
        [
            "git",
            "status",
            "--porcelain=v1",
            "--untracked-files=normal",
            "--ignore-submodules=none",
        ],
        cwd=repository,
    )
    _require(not status, "canonical evidence checkout is dirty")
    return revision


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--evidence-root", required=True)
    parser.add_argument("--file-fsync-run", required=True)
    parser.add_argument("--rename-run", required=True)
    parser.add_argument("--runtime-wheel-directory", required=True)
    parser.add_argument("--expected-revision", required=True)
    return parser.parse_args()


def main() -> int:
    arguments = _arguments()
    repository = _absolute_existing_path(arguments.repository, directory=True)
    evidence_root = _absolute_existing_path(arguments.evidence_root, directory=True)
    file_fsync_run = _absolute_existing_path(arguments.file_fsync_run, directory=True)
    rename_run = _absolute_existing_path(arguments.rename_run, directory=True)
    runtime_wheel_directory = _absolute_existing_path(
        arguments.runtime_wheel_directory,
        directory=True,
    )
    cache_directory = _absolute_existing_path(
        os.fspath(evidence_root / "cache"),
        directory=True,
    )
    _require(file_fsync_run != rename_run, "the two barriers must use distinct run directories")
    for path in (file_fsync_run, rename_run, runtime_wheel_directory, cache_directory):
        _require(path.is_relative_to(evidence_root), "canonical evidence escaped its retained root")

    _require(sys.implementation.name == "cpython", "canonical evidence requires CPython")
    _require(
        sys.version_info[:3] == _EXPECTED_PYTHON_VERSION,
        "canonical evidence requires CPython 3.14.4",
    )
    _require(platform.system() == "Linux", "canonical evidence requires Linux")
    _require(platform.machine() == "x86_64", "canonical evidence requires x86_64")
    for path in (
        evidence_root,
        file_fsync_run,
        rename_run,
        runtime_wheel_directory,
        cache_directory,
    ):
        _filesystem_type(path)
    runtime_wheels = _verify_runtime_wheelhouse(runtime_wheel_directory)
    installed_distributions = _verify_runtime_distributions()
    package_provenance = _verify_freeze_provenance(
        evidence_root / "provenance" / "python-packages.txt"
    )

    import torch

    actual_python = platform.python_version()
    actual_torch = str(torch.__version__)
    _require(actual_torch == _EXPECTED_TORCH_VERSION, "imported PyTorch version differs")
    _require(
        importlib.metadata.version("torch") == _EXPECTED_TORCH_VERSION,
        "installed PyTorch metadata version differs",
    )
    _require(torch.cuda.is_available() is False, "canonical evidence must use the CPU runtime")

    revision = _git_revision(repository)
    expected_revision = arguments.expected_revision
    _require(
        revision == expected_revision, "checked-out revision differs from the workflow revision"
    )
    retained_locks = {
        "complete": _verify_retained_lock(
            evidence_root / "provenance" / "canonical-cp314-x86_64.lock",
            repository / "requirements" / "canonical-cp314-x86_64.lock",
        ),
        "dependencies": _verify_retained_lock(
            evidence_root / "provenance" / "canonical-cp314-x86_64-dependencies.lock",
            repository / "requirements" / "canonical-cp314-x86_64-dependencies.lock",
        ),
    }
    bundles = (
        _verify_bundle(
            file_fsync_run,
            barrier="commit-after-file-fsync",
            candidate_installed=False,
            final_step=2,
            revision=revision,
            actual_python=actual_python,
            actual_torch=actual_torch,
            cache_directory=cache_directory,
        ),
        _verify_bundle(
            rename_run,
            barrier="commit-after-rename",
            candidate_installed=True,
            final_step=3,
            revision=revision,
            actual_python=actual_python,
            actual_torch=actual_torch,
            cache_directory=cache_directory,
        ),
    )
    _require(
        bundles[0]["final_logical_state_sha256"] != bundles[1]["final_logical_state_sha256"],
        "the two barriers unexpectedly produced the same final-step identity",
    )
    provenance_directory = evidence_root / "provenance"
    cli_outputs = (
        _verify_cli_output(
            provenance_directory / "commit-after-file-fsync-cli.json",
            run_directory=file_fsync_run,
            bundle=bundles[0],
        ),
        _verify_cli_output(
            provenance_directory / "commit-after-rename-cli.json",
            run_directory=rename_run,
            bundle=bundles[1],
        ),
    )

    record = {
        "bundles": [
            {
                **bundles[0],
                "tree": _tree_manifest(file_fsync_run, evidence_root),
            },
            {
                **bundles[1],
                "tree": _tree_manifest(rename_run, evidence_root),
            },
        ],
        "cli_outputs": list(cli_outputs),
        "environment": {
            "architecture": platform.machine(),
            "filesystem": "ext4",
            "git_revision": revision,
            "platform": platform.platform(),
            "python_implementation": platform.python_implementation(),
            "python_version": actual_python,
            "torch_version": actual_torch,
        },
        "schema": "shardlift.canonical-killer-demo-evidence.v1",
        "runtime": {
            "distributions": installed_distributions,
            "locks": retained_locks,
            "package_provenance": package_provenance,
            "wheels": runtime_wheels,
        },
    }
    sys.stdout.write(json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True))
    sys.stdout.write("\n")
    return 0


def _normalized_main() -> int:
    try:
        return main()
    except CanonicalEvidenceError:
        raise
    except Exception as error:
        raise CanonicalEvidenceError(
            "canonical evidence verification could not complete"
        ) from error


if __name__ == "__main__":
    try:
        raise SystemExit(_normalized_main())
    except CanonicalEvidenceError as error:
        sys.stderr.write(f"canonical evidence verification failed: {error}\n")
        raise SystemExit(1) from None
