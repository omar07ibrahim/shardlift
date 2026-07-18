from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import io
import json
import os
import runpy
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from shardlift.checkpoint_faults import CheckpointBarrier
from shardlift.demo_audit_builder import invocation_argv_sha256

_REPOSITORY = Path(__file__).resolve().parents[1]
_VERIFIER = runpy.run_path(
    os.fspath(_REPOSITORY / "scripts/verify_canonical_evidence.py"),
    run_name="shardlift_canonical_verifier_test",
)


def _callable(name: str) -> Any:
    return _VERIFIER[name]


def _distribution_tree(root: Path) -> Path:
    directory = root / "distributions"
    directory.mkdir(mode=0o700)
    artifacts = (
        ("shardlift-0.1.0.dev0-py3-none-any.whl", b"wheel-bytes"),
        ("shardlift-0.1.0.dev0.tar.gz", b"sdist-bytes"),
    )
    checksums: list[str] = []
    for filename, payload in artifacts:
        path = directory / filename
        path.write_bytes(payload)
        path.chmod(0o600)
        checksums.append(f"{hashlib.sha256(payload).hexdigest()}  {filename}\n")
    checksum_path = directory / "SHA256SUMS"
    checksum_path.write_text("".join(checksums), encoding="ascii")
    checksum_path.chmod(0o600)
    return directory


def _installed_package(root: Path) -> Path:
    package = root / "site-packages/shardlift/__init__.py"
    package.parent.mkdir(parents=True)
    package.write_text('__version__ = "0.1.0.dev0"\n', encoding="utf-8")
    return package


def _write_wheel(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def _closed_wheel_members(package: dict[str, bytes], license_bytes: bytes) -> dict[str, bytes]:
    dist_info = "shardlift-0.1.0.dev0.dist-info"
    record_name = f"{dist_info}/RECORD"
    members = {
        **package,
        f"{dist_info}/METADATA": b"Name: shardlift\nVersion: 0.1.0.dev0\n",
        f"{dist_info}/WHEEL": (b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"),
        f"{dist_info}/entry_points.txt": (b"[console_scripts]\nshardlift = shardlift.cli:main\n"),
        f"{dist_info}/licenses/LICENSE": license_bytes,
    }
    rows = []
    for name, payload in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=")
        rows.append(f"{name},sha256={digest.decode('ascii')},{len(payload)}\n")
    rows.append(f"{record_name},,\n")
    members[record_name] = "".join(rows).encode("utf-8")
    return members


def _commit_files(repository: Path, files: dict[str, bytes]) -> str:
    for name, payload in files.items():
        path = repository / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    subprocess.run(
        ("git", "init", "--quiet"),
        cwd=repository,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ("git", "add", "--all"),
        cwd=repository,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        (
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ),
        cwd=repository,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_sdist(path: Path, files: dict[str, bytes], metadata: bytes) -> None:
    payloads = {
        **{f"shardlift-0.1.0.dev0/{name}": payload for name, payload in files.items()},
        "shardlift-0.1.0.dev0/PKG-INFO": metadata,
    }
    with tarfile.open(path, mode="w:gz") as archive:
        for name, payload in payloads.items():
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(payload))


def _stub_distribution_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    verifier_globals = cast(
        dict[str, Any],
        _callable("_verify_shardlift_distributions").__globals__,
    )
    monkeypatch.setitem(
        verifier_globals,
        "_verify_wheel_checkout",
        lambda _wheel, _repository, _revision: {
            "bytes": 11,
            "files": 1,
            "revision": "a" * 40,
        },
    )
    monkeypatch.setitem(
        verifier_globals,
        "_verify_installed_wheel",
        lambda _wheel, _digest: {"direct_url_sha256": "d" * 64, "files": 4},
    )
    monkeypatch.setitem(
        verifier_globals,
        "_verify_sdist_checkout",
        lambda _sdist, _wheel, _repository, _revision: {
            "bytes": 17,
            "files": 2,
            "revision": "a" * 40,
        },
    )
    monkeypatch.setitem(
        verifier_globals,
        "_verify_console_script",
        lambda: {"bytes": 251, "path": "/runtime/bin/shardlift", "sha256": "e" * 64},
    )


def test_expected_invocation_digest_reconstructs_the_exact_wheel_cli_vector(
    tmp_path: Path,
) -> None:
    run_directory = tmp_path / "run"
    cache_directory = tmp_path / "cache"
    repository = tmp_path / "repository"
    revision = "a" * 40

    observed = _callable("_expected_invocation_sha256")(
        run_directory=run_directory,
        cache_directory=cache_directory,
        barrier="commit-after-rename",
        repository=repository,
        revision=revision,
    )

    assert observed == invocation_argv_sha256(
        (
            "shardlift",
            "killer-demo",
            "--run-directory",
            os.fspath(run_directory),
            "--cache-directory",
            os.fspath(cache_directory),
            "--barrier",
            "commit-after-rename",
            "--repository",
            os.fspath(repository),
            "--expected-revision",
            revision,
        )
    )


@pytest.mark.parametrize(
    ("cli_value", "expected"),
    (
        ("commit-after-file-fsync", CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC),
        ("commit-after-rename", CheckpointBarrier.COMMIT_AFTER_RENAME),
    ),
)
def test_cli_crash_barrier_maps_to_the_audit_checkpoint_event(
    cli_value: str, expected: CheckpointBarrier
) -> None:
    assert cli_value != expected.value
    assert _callable("_checkpoint_barrier_for_cli")(cli_value) is expected


def test_unknown_cli_crash_barrier_is_rejected() -> None:
    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="unsupported demo crash barrier",
    ):
        _callable("_checkpoint_barrier_for_cli")("COMMIT_AFTER_RENAME")


def test_distribution_verifier_binds_hashes_version_and_site_packages_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _distribution_tree(tmp_path)
    repository = tmp_path / "repository"
    repository.mkdir()
    package_path = _installed_package(tmp_path)
    package = ModuleType("shardlift")
    package.__file__ = os.fspath(package_path)
    monkeypatch.setitem(sys.modules, "shardlift", package)
    monkeypatch.setattr(
        cast(Any, _VERIFIER["sysconfig"]),
        "get_path",
        lambda _name: os.fspath(package_path.parents[1]),
    )
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "0.1.0.dev0" if name == "shardlift" else "unexpected",
    )

    class Distribution:
        def locate_file(self, name: str) -> Path:
            assert name == "shardlift/__init__.py"
            return package_path

    monkeypatch.setattr(importlib.metadata, "distribution", lambda _name: Distribution())
    _stub_distribution_bindings(monkeypatch)

    result = _callable("_verify_shardlift_distributions")(directory, repository, "a" * 40)

    assert result["version"] == "0.1.0.dev0"
    assert result["import_path"] == os.fspath(package_path)
    assert result["checkout_binding"] == {
        "bytes": 11,
        "files": 1,
        "revision": "a" * 40,
    }
    assert result["installation_binding"] == {
        "direct_url_sha256": "d" * 64,
        "files": 4,
    }
    assert result["sdist_binding"] == {
        "bytes": 17,
        "files": 2,
        "revision": "a" * 40,
    }
    assert result["console_binding"]["sha256"] == "e" * 64
    assert [item["filename"] for item in result["artifacts"]] == [
        "shardlift-0.1.0.dev0-py3-none-any.whl",
        "shardlift-0.1.0.dev0.tar.gz",
    ]


def test_distribution_verifier_rejects_checksum_tampering(tmp_path: Path) -> None:
    directory = _distribution_tree(tmp_path)
    repository = tmp_path / "repository"
    repository.mkdir()
    checksum = directory / "SHA256SUMS"
    checksum.write_bytes(checksum.read_bytes().replace(b"a", b"b", 1))

    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]), match="checksum"
    ):
        _callable("_verify_shardlift_distributions")(directory, repository, "a" * 40)


def test_distribution_verifier_rejects_source_checkout_import_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _distribution_tree(tmp_path)
    repository = tmp_path / "repository"
    repository.mkdir()
    package_path = _installed_package(repository)
    package = ModuleType("shardlift")
    package.__file__ = os.fspath(package_path)
    monkeypatch.setitem(sys.modules, "shardlift", package)
    monkeypatch.setattr(
        cast(Any, _VERIFIER["sysconfig"]),
        "get_path",
        lambda _name: os.fspath(package_path.parents[1]),
    )

    class Distribution:
        def locate_file(self, name: str) -> Path:
            assert name == "shardlift/__init__.py"
            return package_path

    monkeypatch.setattr(importlib.metadata, "distribution", lambda _name: Distribution())
    _stub_distribution_bindings(monkeypatch)

    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="source checkout",
    ):
        _callable("_verify_shardlift_distributions")(directory, repository, "a" * 40)


def test_wheel_checkout_binding_compares_every_tracked_package_byte(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    source = repository / "src/shardlift"
    source.mkdir(parents=True)
    expected = {
        "shardlift/__init__.py": b'__version__ = "0.1.0.dev0"\n',
        "shardlift/py.typed": b"",
    }
    license_bytes = b"synthetic license\n"
    for name, payload in expected.items():
        (repository / "src" / name).write_bytes(payload)
    (repository / "LICENSE").write_bytes(license_bytes)
    subprocess.run(
        ("git", "init", "--quiet"),
        cwd=repository,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ("git", "add", "--", "src/shardlift", "LICENSE"),
        cwd=repository,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        (
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ),
        cwd=repository,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    revision = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    wheel = tmp_path / "shardlift-0.1.0.dev0-py3-none-any.whl"
    _write_wheel(wheel, _closed_wheel_members(expected, license_bytes))

    assert _callable("_verify_wheel_checkout")(wheel, repository, revision) == {
        "bytes": sum(len(payload) for payload in expected.values()),
        "files": len(expected),
        "revision": revision,
    }

    _write_wheel(
        wheel,
        _closed_wheel_members(
            {
                **expected,
                "shardlift/__init__.py": b"tampered\n",
            },
            license_bytes,
        ),
    )
    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="differs from checkout",
    ):
        _callable("_verify_wheel_checkout")(wheel, repository, revision)


def test_installed_wheel_binding_checks_direct_url_and_installed_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = tmp_path / "shardlift-0.1.0.dev0-py3-none-any.whl"
    members = {
        "shardlift/__init__.py": b'__version__ = "0.1.0.dev0"\n',
        "shardlift-0.1.0.dev0.dist-info/METADATA": b"Name: shardlift\n",
        "shardlift-0.1.0.dev0.dist-info/RECORD": b"",
    }
    _write_wheel(wheel, members)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    installed = tmp_path / "site-packages"
    for name, payload in members.items():
        path = installed / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    direct_url = json.dumps(
        {
            "archive_info": {
                "hash": f"sha256={digest}",
                "hashes": {"sha256": digest},
            },
            "url": wheel.as_uri(),
        }
    )

    class Distribution:
        def read_text(self, name: str) -> str | None:
            return direct_url if name == "direct_url.json" else None

        def locate_file(self, name: str) -> Path:
            return installed / name

    monkeypatch.setattr(importlib.metadata, "distribution", lambda _name: Distribution())

    result = _callable("_verify_installed_wheel")(wheel, digest)

    assert result["files"] == 2
    assert result["direct_url_sha256"] == hashlib.sha256(direct_url.encode()).hexdigest()

    (installed / "shardlift/__init__.py").write_bytes(b"tampered\n")
    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="differs from retained wheel",
    ):
        _callable("_verify_installed_wheel")(wheel, digest)

    (installed / "shardlift/__init__.py").write_bytes(members["shardlift/__init__.py"])
    bytecode = installed / "shardlift/__pycache__/__init__.cpython-314.pyc"
    bytecode.parent.mkdir()
    bytecode.write_bytes(b"untrusted-bytecode")
    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="bytecode is present",
    ):
        _callable("_verify_installed_wheel")(wheel, digest)


def test_sdist_binding_compares_the_closed_archive_to_commit_and_wheel_metadata(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    files = {
        "LICENSE": b"synthetic license\n",
        "README.md": b"# Synthetic\n",
        "pyproject.toml": b"[build-system]\nrequires = []\n",
        "src/shardlift/__init__.py": b'__version__ = "0.1.0.dev0"\n',
        "src/shardlift/py.typed": b"",
    }
    revision = _commit_files(repository, files)
    metadata = b"Name: shardlift\nVersion: 0.1.0.dev0\n"
    wheel = tmp_path / "shardlift-0.1.0.dev0-py3-none-any.whl"
    _write_wheel(
        wheel,
        {"shardlift-0.1.0.dev0.dist-info/METADATA": metadata},
    )
    sdist = tmp_path / "shardlift-0.1.0.dev0.tar.gz"
    _write_sdist(sdist, files, metadata)

    assert _callable("_verify_sdist_checkout")(sdist, wheel, repository, revision) == {
        "bytes": sum(len(payload) for payload in files.values()),
        "files": len(files),
        "revision": revision,
    }

    _write_sdist(sdist, {**files, "README.md": b"tampered\n"}, metadata)
    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="differs from commit",
    ):
        _callable("_verify_sdist_checkout")(sdist, wheel, repository, revision)


def test_console_script_binding_requires_the_exact_pip_wrapper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = tmp_path / "runtime/bin"
    runtime.mkdir(parents=True)
    executable = runtime / "python"
    script = runtime / "shardlift"
    expected = (
        f"#!{executable}\n"
        "import sys\n"
        "from shardlift.cli import main\n"
        "if __name__ == '__main__':\n"
        "    sys.argv[0] = sys.argv[0].removesuffix('.exe')\n"
        "    sys.exit(main())\n"
    ).encode()
    script.write_bytes(expected)
    script.chmod(0o700)
    monkeypatch.setattr(sys, "executable", os.fspath(executable))
    monkeypatch.setenv("PATH", os.fspath(runtime))

    result = _callable("_verify_console_script")()

    assert result == {
        "bytes": len(expected),
        "path": os.fspath(script),
        "sha256": hashlib.sha256(expected).hexdigest(),
    }

    script.write_bytes(expected + b"# drift\n")
    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="bytes differ",
    ):
        _callable("_verify_console_script")()


def test_git_revision_ignores_inherited_git_routing_and_requires_exact_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    revision = _commit_files(repository, {"README.md": b"fixture\n"})
    nested = repository / "nested"
    nested.mkdir()
    monkeypatch.setenv("GIT_DIR", os.fspath(tmp_path / "attacker.git"))
    monkeypatch.setenv("GIT_WORK_TREE", os.fspath(tmp_path / "attacker-worktree"))

    assert _callable("_git_revision")(repository) == revision

    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="not the Git checkout root",
    ):
        _callable("_git_revision")(nested)

    (repository / ".shardlift-git-environment").write_text("occupied\n", encoding="utf-8")
    with pytest.raises(
        cast(type[Exception], _VERIFIER["CanonicalEvidenceError"]),
        match="already exists",
    ):
        _callable("_git_revision")(repository)
