"""Durable adjacent evidence bundle for one completed killer-demo run.

The two canonical evaluation records and isolated recovery record are installed
first.  The canonical audit is installed last and is therefore the bundle's
commit marker.  Publication is immutable and no-replace: orphan evidence left
by an interrupted attempt may be reused only when its exact bytes and
private-file metadata match.  An exceptional random staging file is deliberately
left for a trusted janitor; publication never performs race-prone pathname
cleanup after failure.

Bundle verification is deliberately structural.  It proves canonical codecs,
safe local file identities, stored evidence hashes, and the audit/evidence
bindings.  A caller that trusts persisted ML results must additionally invoke
``verify_evaluation_evidence`` with trusted checkpoint, workload, and dataset
inputs; this module does not perform that recomputation.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import os
import secrets
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from shardlift.audit import (
    AUDIT_MAX_BYTES,
    AuditSchemaError,
    KillerDemoAudit,
    decode_audit,
    encode_audit,
    verify_audit_evaluation_binding,
)
from shardlift.checkpoint_fs import (
    DIRECTORY_MODE,
    REGULAR_FILE_MODE,
    CheckpointFilesystemError,
    PinnedCheckpointRoot,
)
from shardlift.checkpoint_write_io import (
    CheckpointImmutableCollisionError,
    close_descriptor,
    create_regular_file,
    exact_regular_exists,
    fsync_descriptor,
    install_immutable,
    write_all,
)

if TYPE_CHECKING:
    from shardlift.demo_recovery_process import DemoRecoveryEvidence
    from shardlift.evaluation import EvaluationEvidence

REFERENCE_EVALUATION_FILENAME: Final = "reference-evaluation.json"
RECOVERED_EVALUATION_FILENAME: Final = "recovered-evaluation.json"
RECOVERY_EVIDENCE_FILENAME: Final = "recovery-evidence.json"
AUDIT_FILENAME: Final = "audit.json"

_READ_FLAGS: Final = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW
_READ_CHUNK_BYTES: Final = 64 * 1_024
_UNSAFE_PATH_ERRNOS: Final = frozenset((errno.ELOOP, errno.ENOTDIR, errno.ENXIO, errno.ENODEV))


class DemoArtifactError(RuntimeError):
    """Base class for adjacent demo-artifact failures."""


class DemoArtifactValidationError(DemoArtifactError, ValueError):
    """The supplied or persisted artifact bundle is structurally invalid."""


class DemoArtifactFilesystemError(DemoArtifactError):
    """The private bundle directory or one artifact violated the filesystem contract."""


class DemoArtifactCollisionError(DemoArtifactFilesystemError):
    """An immutable destination or exclusive temporary name contains foreign data."""


class DemoArtifactPublicationUncertainError(DemoArtifactFilesystemError):
    """The audit marker may exist but final bytes or durability were not confirmed."""


def _verify_audit_recovery_binding(
    audit: KillerDemoAudit,
    recovery_evidence: DemoRecoveryEvidence,
    recovery_bytes: bytes,
) -> None:
    """Bind one canonical child record to every reconstructible audit fact."""

    from shardlift.demo_recovery_process import DemoRecoveryEvidence
    from shardlift.killer_demo import DemoCrashBarrier

    if (
        type(audit) is not KillerDemoAudit
        or type(recovery_evidence) is not DemoRecoveryEvidence
        or type(recovery_bytes) is not bytes
        or not recovery_bytes
    ):
        raise DemoArtifactValidationError(
            "recovery binding requires exact audit, evidence, and canonical bytes"
        )

    body = audit.body
    process = body.processes.recovery
    inputs = body.inputs
    checkpoints = body.checkpoints
    selected = checkpoints.selected
    genesis = checkpoints.genesis
    ledger = body.ledger
    evidence_sha256 = hashlib.sha256(recovery_bytes).hexdigest()
    if not hmac.compare_digest(evidence_sha256, process.evidence_sha256):
        raise DemoArtifactValidationError("recovery evidence digest differs from audit")
    if len(recovery_bytes) != process.evidence_bytes_seen:
        raise DemoArtifactValidationError("recovery evidence byte count differs from audit")
    if recovery_evidence.process_pid != process.pid:
        raise DemoArtifactValidationError("recovery evidence PID differs from audit")
    if recovery_evidence.barrier.checkpoint_barrier is not body.fault.event.barrier:
        raise DemoArtifactValidationError("recovery evidence barrier differs from audit")

    exact_bindings = (
        ("run ID", recovery_evidence.run_id, inputs.run_id),
        ("dataset", recovery_evidence.dataset_sha256, inputs.dataset_sha256),
        ("configuration", recovery_evidence.config_sha256, inputs.configuration_sha256),
        ("workload", recovery_evidence.workload_sha256, inputs.workload_sha256),
        ("minimum generation", recovery_evidence.minimum_generation, selected.generation),
        (
            "required ancestor",
            recovery_evidence.required_ancestor_commit_sha256,
            selected.commit_sha256,
        ),
        ("selected generation", recovery_evidence.generation, selected.generation),
        ("selected global step", recovery_evidence.global_step, selected.global_step),
        ("selected world size", recovery_evidence.world_size, selected.world_size),
        ("selected commit", recovery_evidence.commit_sha256, selected.commit_sha256),
        ("selected manifest", recovery_evidence.manifest_sha256, selected.manifest_sha256),
        (
            "selected logical state",
            recovery_evidence.logical_state_sha256,
            selected.logical_state_sha256,
        ),
        ("recovery source", recovery_evidence.pointer_status, checkpoints.recovery_source),
        ("genesis commit", recovery_evidence.genesis_commit_sha256, genesis.commit_sha256),
        (
            "genesis manifest",
            recovery_evidence.genesis_manifest_sha256,
            genesis.manifest_sha256,
        ),
        ("chain length", recovery_evidence.chain_length, selected.generation + 1),
        ("LATEST generation", recovery_evidence.latest_generation, genesis.generation),
        (
            "LATEST commit",
            recovery_evidence.latest_commit_sha256,
            checkpoints.latest_at_recovery_commit_sha256,
        ),
        (
            "LATEST manifest",
            recovery_evidence.latest_manifest_sha256,
            genesis.manifest_sha256,
        ),
        ("checkpoint replay count", recovery_evidence.replayed_batches, checkpoints.replayed_steps),
        ("ledger replay count", recovery_evidence.replayed_batches, ledger.replayed_batches),
    )
    for label, actual, expected in exact_bindings:
        if actual != expected:
            raise DemoArtifactValidationError(f"recovery evidence {label} differs from audit")

    candidate_installed = recovery_evidence.barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME
    if checkpoints.candidate_installed is not candidate_installed:
        raise DemoArtifactValidationError("recovery evidence outcome differs from audit")
    if not hmac.compare_digest(
        recovery_evidence.latest_commit_sha256,
        checkpoints.latest_before_crash_commit_sha256,
    ):
        raise DemoArtifactValidationError("recovery evidence pre-crash LATEST differs from audit")


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoArtifactBundle:
    """Exact canonical DTO for one structurally verified adjacent bundle."""

    reference_evaluation: EvaluationEvidence
    recovered_evaluation: EvaluationEvidence
    recovery_evidence: DemoRecoveryEvidence
    audit: KillerDemoAudit

    def __post_init__(self) -> None:
        if type(self) is not DemoArtifactBundle:
            raise DemoArtifactValidationError("bundle must use the exact DemoArtifactBundle type")
        from shardlift.demo_recovery_process import (
            DemoRecoveryEvidence,
            encode_recovery_evidence,
        )
        from shardlift.evaluation import (
            EvaluationError,
            EvaluationEvidence,
            encode_evaluation_evidence,
        )

        if (
            type(self.reference_evaluation) is not EvaluationEvidence
            or type(self.recovered_evaluation) is not EvaluationEvidence
            or type(self.recovery_evidence) is not DemoRecoveryEvidence
            or type(self.audit) is not KillerDemoAudit
        ):
            raise DemoArtifactValidationError("bundle members must use their exact DTO types")
        try:
            encode_evaluation_evidence(self.reference_evaluation)
            encode_evaluation_evidence(self.recovered_evaluation)
            recovery_bytes = encode_recovery_evidence(self.recovery_evidence)
            encode_audit(self.audit)
            verify_audit_evaluation_binding(
                self.audit,
                self.reference_evaluation,
                self.recovered_evaluation,
            )
            _verify_audit_recovery_binding(
                self.audit,
                self.recovery_evidence,
                recovery_bytes,
            )
        except (AuditSchemaError, EvaluationError, TypeError, ValueError) as error:
            raise DemoArtifactValidationError(
                "bundle evidence records do not match the canonical audit"
            ) from error


def _metadata_identity(value: os.stat_result) -> tuple[int, int, int, int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_uid,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _path_metadata(directory_fd: int, name: str, *, label: str) -> os.stat_result:
    try:
        return os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as error:
        raise DemoArtifactFilesystemError(f"cannot inspect {label} pathname") from error


def _publish_immutable_file(
    directory_fd: int,
    root_device: int,
    destination: str,
    encoded: bytes,
    *,
    maximum_bytes: int,
    commit_marker: bool,
) -> None:
    if type(encoded) is not bytes or not encoded or len(encoded) > maximum_bytes:
        raise DemoArtifactValidationError("artifact bytes exceed their exact publication budget")
    expected_uid = os.geteuid()
    temporary = f".demo-artifact-{os.getpid()}-{secrets.token_hex(16)}.tmp"
    descriptor = -1
    try:
        try:
            descriptor = create_regular_file(
                directory_fd,
                temporary,
                expected_uid=expected_uid,
                root_device=root_device,
                label="staged demo artifact",
            )
        except FileExistsError as error:
            # O_EXCL means this process did not create the colliding name.  It
            # must never be unlinked by our cleanup path.
            raise DemoArtifactCollisionError(
                "exclusive temporary artifact name already exists"
            ) from error
        os.fstat(descriptor)
        write_all(descriptor, encoded, label="staged demo artifact")
        fsync_descriptor(descriptor, label="staged demo artifact")
        sealed = os.fstat(descriptor)
        if (
            not stat.S_ISREG(sealed.st_mode)
            or stat.S_IMODE(sealed.st_mode) != REGULAR_FILE_MODE
            or sealed.st_uid != expected_uid
            or sealed.st_nlink != 1
            or sealed.st_dev != root_device
            or sealed.st_size != len(encoded)
        ):
            raise DemoArtifactFilesystemError("staged demo artifact metadata changed while writing")
        close_descriptor(descriptor, operation="writing staged demo artifact")
        descriptor = -1
        current = _path_metadata(directory_fd, temporary, label="staged demo artifact")
        if _metadata_identity(current) != _metadata_identity(sealed):
            raise DemoArtifactFilesystemError(
                "staged demo artifact pathname changed before immutable installation"
            )
        try:
            install_immutable(
                directory_fd,
                temporary,
                directory_fd,
                destination,
                encoded,
                expected_uid=expected_uid,
                root_device=root_device,
                label=destination,
            )
        except CheckpointImmutableCollisionError as error:
            raise DemoArtifactCollisionError(
                f"immutable artifact {destination} differs from the requested bundle"
            ) from error
        except BaseException as error:
            if commit_marker:
                raise DemoArtifactPublicationUncertainError(
                    "audit marker installation outcome is uncertain"
                ) from error
            raise
        try:
            fsync_descriptor(directory_fd, label="demo artifact directory")
            exact_regular_exists(
                directory_fd,
                destination,
                encoded,
                expected_uid=expected_uid,
                root_device=root_device,
                label=destination,
            )
        except BaseException as error:
            if commit_marker:
                raise DemoArtifactPublicationUncertainError(
                    "audit marker was installed but its durable bytes could not be confirmed"
                ) from error
            raise DemoArtifactFilesystemError(
                "evidence artifact installation could not be durably confirmed"
            ) from error
    except BaseException:
        if descriptor >= 0:
            try:
                close_descriptor(
                    descriptor,
                    operation="aborting staged demo artifact",
                    suppress_errors=True,
                )
            except BaseException:
                pass
        # Never unlink an exceptional temporary pathname: pathname-based
        # cleanup cannot atomically prove that a same-UID peer did not swap its
        # inode between inspection and unlink.  The private random orphan is
        # harmless and may be removed only by an explicit trusted janitor.
        raise


def _require_absent_audit_marker(directory_fd: int) -> None:
    try:
        os.stat(AUDIT_FILENAME, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError as error:
        raise DemoArtifactFilesystemError("cannot preflight the audit marker") from error
    raise DemoArtifactCollisionError("the bundle directory already contains an audit marker")


def publish_bundle(
    directory: str | os.PathLike[str],
    bundle: DemoArtifactBundle,
) -> None:
    """Durably publish three evidence records, then the immutable audit marker.

    The directory must already exist, be owned by the effective user, and have
    mode 0700.  A failure before audit installation can leave byte-identical
    orphan evidence or a private random staging file, but cannot create
    ``audit.json``.
    """

    if type(bundle) is not DemoArtifactBundle:
        raise DemoArtifactValidationError("publish_bundle requires an exact bundle DTO")
    bundle.__post_init__()
    from shardlift.demo_recovery_process import (
        RECOVERY_EVIDENCE_MAX_BYTES,
        encode_recovery_evidence,
    )
    from shardlift.evaluation import MAX_EVALUATION_EVIDENCE_BYTES, encode_evaluation_evidence

    reference_bytes = encode_evaluation_evidence(bundle.reference_evaluation)
    recovered_bytes = encode_evaluation_evidence(bundle.recovered_evaluation)
    recovery_bytes = encode_recovery_evidence(bundle.recovery_evidence)
    audit_bytes = encode_audit(bundle.audit)
    marker_installed = False
    try:
        with PinnedCheckpointRoot(directory) as root:
            directory_fd = root.fileno()
            _require_absent_audit_marker(directory_fd)
            _publish_immutable_file(
                directory_fd,
                root.device,
                REFERENCE_EVALUATION_FILENAME,
                reference_bytes,
                maximum_bytes=MAX_EVALUATION_EVIDENCE_BYTES,
                commit_marker=False,
            )
            _publish_immutable_file(
                directory_fd,
                root.device,
                RECOVERED_EVALUATION_FILENAME,
                recovered_bytes,
                maximum_bytes=MAX_EVALUATION_EVIDENCE_BYTES,
                commit_marker=False,
            )
            _publish_immutable_file(
                directory_fd,
                root.device,
                RECOVERY_EVIDENCE_FILENAME,
                recovery_bytes,
                maximum_bytes=RECOVERY_EVIDENCE_MAX_BYTES,
                commit_marker=False,
            )
            # Revalidate all three durable evidence records immediately before
            # the audit commit marker.  A same-UID peer may have changed any
            # pathname after its individual publication returned.
            exact_regular_exists(
                directory_fd,
                REFERENCE_EVALUATION_FILENAME,
                reference_bytes,
                expected_uid=os.geteuid(),
                root_device=root.device,
                label=REFERENCE_EVALUATION_FILENAME,
            )
            exact_regular_exists(
                directory_fd,
                RECOVERED_EVALUATION_FILENAME,
                recovered_bytes,
                expected_uid=os.geteuid(),
                root_device=root.device,
                label=RECOVERED_EVALUATION_FILENAME,
            )
            exact_regular_exists(
                directory_fd,
                RECOVERY_EVIDENCE_FILENAME,
                recovery_bytes,
                expected_uid=os.geteuid(),
                root_device=root.device,
                label=RECOVERY_EVIDENCE_FILENAME,
            )
            _publish_immutable_file(
                directory_fd,
                root.device,
                AUDIT_FILENAME,
                audit_bytes,
                maximum_bytes=AUDIT_MAX_BYTES,
                commit_marker=True,
            )
            marker_installed = True
    except DemoArtifactPublicationUncertainError:
        raise
    except DemoArtifactError as error:
        if marker_installed:
            raise DemoArtifactPublicationUncertainError(
                "audit marker exists but bundle publication did not finish cleanly"
            ) from error
        raise
    except (CheckpointFilesystemError, OSError, TypeError, ValueError) as error:
        if marker_installed:
            raise DemoArtifactPublicationUncertainError(
                "audit marker exists but bundle publication did not finish cleanly"
            ) from error
        raise DemoArtifactFilesystemError(
            "cannot publish the private demo artifact bundle"
        ) from error


@dataclass(frozen=True, slots=True)
class _PinnedArtifact:
    name: str
    descriptor: int
    metadata: os.stat_result


def _validate_artifact_metadata(
    metadata: os.stat_result,
    *,
    name: str,
    root_device: int,
    maximum_bytes: int,
) -> None:
    if (
        not stat.S_ISREG(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != REGULAR_FILE_MODE
        or metadata.st_uid != os.geteuid()
        or metadata.st_nlink != 1
        or metadata.st_dev != root_device
    ):
        raise DemoArtifactFilesystemError(
            f"artifact {name} must be one owned mode-0600 regular file"
        )
    if metadata.st_size < 1 or metadata.st_size > maximum_bytes:
        raise DemoArtifactFilesystemError(f"artifact {name} exceeds its byte budget")


def _open_pinned_artifact(
    directory_fd: int,
    root_device: int,
    name: str,
    *,
    maximum_bytes: int,
) -> _PinnedArtifact:
    try:
        descriptor = os.open(name, _READ_FLAGS, dir_fd=directory_fd)
    except OSError as error:
        if error.errno in _UNSAFE_PATH_ERRNOS:
            raise DemoArtifactFilesystemError(f"artifact pathname {name} is unsafe") from error
        raise DemoArtifactFilesystemError(f"cannot open required artifact {name}") from error
    try:
        try:
            metadata = os.fstat(descriptor)
            pathname = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as error:
            raise DemoArtifactFilesystemError(f"cannot inspect artifact {name}") from error
        _validate_artifact_metadata(
            metadata,
            name=name,
            root_device=root_device,
            maximum_bytes=maximum_bytes,
        )
        if _metadata_identity(metadata) != _metadata_identity(pathname):
            raise DemoArtifactFilesystemError(f"artifact {name} changed while being opened")
        return _PinnedArtifact(name=name, descriptor=descriptor, metadata=metadata)
    except BaseException:
        try:
            close_descriptor(
                descriptor,
                operation=f"rejecting demo artifact {name}",
                suppress_errors=True,
            )
        except BaseException:
            pass
        raise


def _read_retry(descriptor: int, size: int, *, name: str) -> bytes:
    while True:
        try:
            chunk = os.read(descriptor, size)
        except InterruptedError:
            continue
        except OSError as error:
            if error.errno == errno.EINTR:
                continue
            raise DemoArtifactFilesystemError(f"cannot read artifact {name}") from error
        if type(chunk) is not bytes or len(chunk) > size:
            raise DemoArtifactFilesystemError(f"artifact {name} returned invalid read bytes")
        return chunk


def _revalidate_pinned_artifact(directory_fd: int, artifact: _PinnedArtifact) -> None:
    try:
        descriptor_metadata = os.fstat(artifact.descriptor)
        pathname_metadata = os.stat(
            artifact.name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
    except OSError as error:
        raise DemoArtifactFilesystemError(
            f"cannot finish artifact identity check for {artifact.name}"
        ) from error
    expected = _metadata_identity(artifact.metadata)
    if (
        _metadata_identity(descriptor_metadata) != expected
        or _metadata_identity(pathname_metadata) != expected
    ):
        raise DemoArtifactFilesystemError(f"artifact {artifact.name} changed during verification")


def _read_pinned_artifact(directory_fd: int, artifact: _PinnedArtifact) -> bytes:
    remaining = artifact.metadata.st_size
    chunks: list[bytes] = []
    while remaining:
        chunk = _read_retry(
            artifact.descriptor,
            min(remaining, _READ_CHUNK_BYTES),
            name=artifact.name,
        )
        if not chunk:
            raise DemoArtifactFilesystemError(
                f"artifact {artifact.name} changed or ended while reading"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    if _read_retry(artifact.descriptor, 1, name=artifact.name):
        raise DemoArtifactFilesystemError(f"artifact {artifact.name} has trailing bytes")
    _revalidate_pinned_artifact(directory_fd, artifact)
    return b"".join(chunks)


def _root_snapshot(root: PinnedCheckpointRoot) -> os.stat_result:
    try:
        descriptor_metadata = os.fstat(root.fileno())
        pathname_metadata = os.stat(root.path, follow_symlinks=False)
    except OSError as error:
        raise DemoArtifactFilesystemError("cannot inspect bundle directory identity") from error
    if (
        not stat.S_ISDIR(descriptor_metadata.st_mode)
        or stat.S_IMODE(descriptor_metadata.st_mode) != DIRECTORY_MODE
        or descriptor_metadata.st_uid != os.geteuid()
        or descriptor_metadata.st_nlink < 2
        or descriptor_metadata.st_dev != root.device
        or _metadata_identity(descriptor_metadata) != _metadata_identity(pathname_metadata)
    ):
        raise DemoArtifactFilesystemError("bundle directory identity is unsafe")
    return descriptor_metadata


def _revalidate_root(root: PinnedCheckpointRoot, expected: os.stat_result) -> None:
    current = _root_snapshot(root)
    if _metadata_identity(current) != _metadata_identity(expected):
        raise DemoArtifactFilesystemError("bundle directory changed during verification")


def _close_pinned_artifacts(
    artifacts: list[_PinnedArtifact],
    *,
    preserve_primary_error: bool,
) -> None:
    first_error: BaseException | None = None
    for artifact in reversed(artifacts):
        try:
            close_descriptor(
                artifact.descriptor,
                operation=f"closing demo artifact {artifact.name}",
                suppress_errors=preserve_primary_error,
            )
        except BaseException as error:
            if not preserve_primary_error and first_error is None:
                first_error = error
    if first_error is not None:
        raise DemoArtifactFilesystemError("cannot close a verified demo artifact") from first_error


def verify_bundle(directory: str | os.PathLike[str]) -> DemoArtifactBundle:
    """Safely read and structurally verify one committed adjacent bundle.

    This checks canonical bytes and their audit binding, not ML provenance.
    Callers trusting persisted results must separately use
    :func:`shardlift.evaluation.verify_evaluation_evidence` with trusted inputs.
    """

    from shardlift.demo_recovery_process import (
        RECOVERY_EVIDENCE_MAX_BYTES,
        DemoRecoveryProcessError,
        DemoRecoveryProcessUsageError,
        decode_recovery_evidence,
    )
    from shardlift.evaluation import (
        MAX_EVALUATION_EVIDENCE_BYTES,
        EvaluationError,
        decode_evaluation_evidence,
    )

    result: DemoArtifactBundle | None = None
    try:
        with PinnedCheckpointRoot(directory) as root:
            directory_fd = root.fileno()
            root_metadata = _root_snapshot(root)
            opened: list[_PinnedArtifact] = []
            primary_error: BaseException | None = None
            try:
                # Open and pin all names before reading any bytes.  Their FDs
                # stay live through decoding, hash checks, and binding.
                for name, maximum_bytes in (
                    (AUDIT_FILENAME, AUDIT_MAX_BYTES),
                    (REFERENCE_EVALUATION_FILENAME, MAX_EVALUATION_EVIDENCE_BYTES),
                    (RECOVERED_EVALUATION_FILENAME, MAX_EVALUATION_EVIDENCE_BYTES),
                    (RECOVERY_EVIDENCE_FILENAME, RECOVERY_EVIDENCE_MAX_BYTES),
                ):
                    opened.append(
                        _open_pinned_artifact(
                            directory_fd,
                            root.device,
                            name,
                            maximum_bytes=maximum_bytes,
                        )
                    )
                audit_bytes, reference_bytes, recovered_bytes, recovery_bytes = (
                    _read_pinned_artifact(directory_fd, artifact) for artifact in opened
                )
                try:
                    audit = decode_audit(audit_bytes)
                    expected = audit.body.evaluation
                    reference_sha256 = hashlib.sha256(reference_bytes).hexdigest()
                    recovered_sha256 = hashlib.sha256(recovered_bytes).hexdigest()
                    recovery_sha256 = hashlib.sha256(recovery_bytes).hexdigest()
                    if not hmac.compare_digest(
                        reference_sha256,
                        expected.reference_evidence_sha256,
                    ):
                        raise DemoArtifactValidationError(
                            "reference evaluation digest differs from audit"
                        )
                    if not hmac.compare_digest(
                        recovered_sha256,
                        expected.recovered_evidence_sha256,
                    ):
                        raise DemoArtifactValidationError(
                            "recovered evaluation digest differs from audit"
                        )
                    recovery_process = audit.body.processes.recovery
                    if not hmac.compare_digest(
                        recovery_sha256,
                        recovery_process.evidence_sha256,
                    ):
                        raise DemoArtifactValidationError(
                            "recovery evidence digest differs from audit"
                        )
                    if len(recovery_bytes) != recovery_process.evidence_bytes_seen:
                        raise DemoArtifactValidationError(
                            "recovery evidence byte count differs from audit"
                        )
                    reference = decode_evaluation_evidence(reference_bytes)
                    recovered = decode_evaluation_evidence(recovered_bytes)
                    recovery_evidence = decode_recovery_evidence(recovery_bytes)
                    verify_audit_evaluation_binding(audit, reference, recovered)
                    _verify_audit_recovery_binding(audit, recovery_evidence, recovery_bytes)
                    result = DemoArtifactBundle(
                        reference_evaluation=reference,
                        recovered_evaluation=recovered,
                        recovery_evidence=recovery_evidence,
                        audit=audit,
                    )
                except DemoArtifactValidationError:
                    raise
                except (
                    AuditSchemaError,
                    DemoRecoveryProcessError,
                    DemoRecoveryProcessUsageError,
                    EvaluationError,
                    TypeError,
                    ValueError,
                ) as error:
                    raise DemoArtifactValidationError(
                        "persisted demo artifact bundle is invalid"
                    ) from error

                # Reject removal/replacement after the bytes were read and
                # semantically checked.  The root path itself must also still
                # identify the original pinned directory.
                for artifact in opened:
                    _revalidate_pinned_artifact(directory_fd, artifact)
                _revalidate_root(root, root_metadata)
            except BaseException as error:
                primary_error = error
                raise
            finally:
                _close_pinned_artifacts(
                    opened,
                    preserve_primary_error=primary_error is not None,
                )
    except DemoArtifactError:
        raise
    except (CheckpointFilesystemError, OSError, TypeError, ValueError) as error:
        raise DemoArtifactFilesystemError("cannot read the private demo artifact bundle") from error
    if result is None:  # pragma: no cover - every successful path assigns it
        raise DemoArtifactValidationError("verified bundle produced no result")
    return result


__all__ = [
    "AUDIT_FILENAME",
    "RECOVERED_EVALUATION_FILENAME",
    "RECOVERY_EVIDENCE_FILENAME",
    "REFERENCE_EVALUATION_FILENAME",
    "DemoArtifactBundle",
    "DemoArtifactCollisionError",
    "DemoArtifactError",
    "DemoArtifactFilesystemError",
    "DemoArtifactPublicationUncertainError",
    "DemoArtifactValidationError",
    "publish_bundle",
    "verify_bundle",
]
