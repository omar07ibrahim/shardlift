# ShardLift

ShardLift is a Linux-only crash-consistency lab for sharded training state. Its public
`killer-demo` exercises one narrow claim: a deterministic Fashion-MNIST checkpoint
transaction can be interrupted with a real `SIGKILL`, recovered from immutable local
checkpoint records, offline-resharded from four workers to three (`W4 -> W3`), continued,
and compared with an uninterrupted reference through logical-state and exact fixed-probe
logit evidence.

ShardLift is currently `0.1.0.dev0` and pre-alpha. It is a correctness experiment, not a
production training framework, a benchmark, or evidence of model quality.

## What the killer demo proves

One invocation builds an uninterrupted reference and a crash/recovery trajectory from the
same pinned inputs. It:

1. verifies a clean physical Git checkout and a full 40-character expected revision;
2. acquires and SHA-256-verifies the four pinned Fashion-MNIST resources;
3. runs five sequential coordinator-supervised training sessions;
4. publishes a committed genesis checkpoint to independent reference and crash stores;
5. starts the next publication in an isolated process and kills that process at one named
   checkpoint barrier;
6. recovers in a fresh process by scanning immutable commit records rather than trusting
   `refs/LATEST`;
7. proves a recovered `W4` continuation against the matching reference state;
8. offline-reshards the recovered checkpoint to `W3`, continues once more, and publishes a
   final checkpoint; and
9. writes a canonical, immutable evidence bundle with `audit.json` installed last as its
   commit marker.

The five training sessions account for 19 direct worker-process exits. They are sequential,
not 19 concurrent workers:

| Session | Purpose | Workers |
| --- | --- | ---: |
| `w4-cold` | cold deterministic step and genesis state | 4 |
| `w4-step2` | uninterrupted reference continuation | 4 |
| `w4-step3` | next uninterrupted reference state | 4 |
| `w4-recovered` | independent continuation after crash recovery | 4 |
| `w3-continuation` | post-reshard continuation | 3 |
| **Total** | **five distinct sessions** | **19** |

The public CLI exposes exactly two publisher-crash barriers:

| CLI value | Kill point | Expected recovery meaning |
| --- | --- | --- |
| `commit-after-file-fsync` | the staged commit record has been written and file-fsynced, but has not been installed in `commits/` | the candidate is not selectable; recovery keeps the prior committed generation |
| `commit-after-rename` | the commit record is visible in `commits/`, before the commits-directory fsync and before `LATEST` advances | under the live-process fail-stop model, recovery finds the installed candidate even though `LATEST` is stale |

These are process-crash observations. They do not simulate a power cut or establish storage
durability after sudden power loss.

## Evidence, not a score

ShardLift evaluates the reference `W4` head and the final `W3` head against the complete
pinned 10,000-sample Fashion-MNIST test split. The durable evaluation records include normal
metrics for audit context, but no accuracy or loss value is presented as a project result.

The equality proof uses a frozen 128-sample prefix. For each checkpoint, ShardLift retains:

- exact row-major IEEE-754 FP32 little-endian logit bytes;
- their SHA-256 digest;
- a canonical `float.hex` rendering of each cell; and
- the fixed sample IDs, targets, and first-index argmax predictions.

The audit requires exact fixed-probe logit equality and matching logical state roots between
the reference and recovered trajectories. This is environment-scoped evidence, not a claim
of cross-platform bitwise reproducibility.

## Architecture flow

```text
Pinned Git revision + hashed Fashion-MNIST + canonical data ledger
                              |
                              v
             W4 reference sessions and reference store
                              |
                 same logical candidate state
                              |
                              v
     W4 crash store -> isolated checkpoint publisher -> real SIGKILL
                              |
                              v
       fresh recovery process scans verified immutable commit records
                              |
                 +------------+------------+
                 |                         |
                 v                         v
      recovered W4 continuation      offline W4 -> W3 reshard
                                               |
                                               v
                                      W3 continuation + commit
                 |                         |
                 +------------+------------+
                              v
       logical-state comparison + exact fixed-probe logit comparison
                              |
                              v
     reference-evaluation.json, recovered-evaluation.json,
              recovery-evidence.json, audit.json
```

PyTorch supplies CPU tensor math and autograd. ShardLift owns the local process protocol,
coordinator-mediated collective, stable logical chunk identities, sharded AdamW state,
canonical data cursor, checkpoint format, commit protocol, recovery selection, and offline
resharding logic. It does not use `torch.distributed` as the correctness boundary.

See [the architecture and authority guide](docs/architecture.md) for the complete process
topology, publication sequence, recovery authority, and threat boundary.

## Prerequisites

The core package supports Python 3.11 or newer. Running `killer-demo` additionally requires:

- Linux facilities used by the supervisor: `/proc`, pidfds, Unix-domain sockets, and POSIX
  descriptor and signal behavior;
- a CPU build of PyTorch 2.13.0;
- Git and a clean, physical checkout with a known full commit SHA;
- an existing, owned cache directory and a short absolute path for a fresh run directory;
- network access for the first dataset acquisition, unless the four exact compressed
  Fashion-MNIST resources are already in the verified cache; and
- enough time and memory to run the five sequential sessions and full test-set evaluations.

The canonical CI evidence lane is narrower: CPython 3.14.4, Linux x86-64, PyTorch
2.13.0+cpu, a hash-locked wheelhouse, and local ext4. Other Linux configurations can be
useful during development, but they are not canonical evidence environments.

Keep run directories and the dataset cache outside the source checkout. A run directory
must not already exist; failed runs are retained for inspection and cannot be resumed in
place. Long paths can also exceed the Unix-socket pathname limit.

## Installation

ShardLift is not documented as a published package yet. Install from a checked-out source
tree or from a wheel built by this repository.

### From source

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.13.0+cpu"
shardlift --version
```

The editable development install includes pytest, coverage, mypy, Ruff, and the build
frontend. The PyTorch install is separate so the core wheel can retain a torch-free import
surface.

### From a locally built wheel

```bash
python3 -m venv .build-venv
. .build-venv/bin/activate
python -m pip install "build>=1.2"
python -m build --sdist --wheel --outdir dist

python3 -m venv .run-venv
. .run-venv/bin/activate
python -m pip install --no-deps dist/shardlift-0.1.0.dev0-py3-none-any.whl
python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.13.0+cpu"
shardlift --version
```

For provenance-sensitive runs, retain the wheel and its checksum. The canonical CI lane
additionally proves that the installed wheel bytes match the expected source revision and
the closed distribution inventory.

## Quickstart

Start from a clean checkout. The repository and expected revision options are intentionally
explicit below: together they bind the audit to the source tree. Although the CLI parser
allows the pair to be omitted for development, an unbound run is not the public evidence
procedure.

```bash
REPOSITORY="$(git rev-parse --show-toplevel)"
REPOSITORY="$(cd "$REPOSITORY" && pwd -P)"
EXPECTED_REVISION="$(git -C "$REPOSITORY" rev-parse --verify 'HEAD^{commit}')"
test -z "$(git -C "$REPOSITORY" status --porcelain=v1 \
  --untracked-files=normal --ignore-submodules=none)"

CACHE_PARENT="${XDG_CACHE_HOME:-$HOME/.cache}/shardlift"
install -d -m 700 "$CACHE_PARENT"
CACHE_PARENT="$(cd "$CACHE_PARENT" && pwd -P)"
CACHE_DIRECTORY="$CACHE_PARENT/fashion-mnist"
install -d -m 700 "$CACHE_DIRECTORY"

RUN_DIRECTORY="/tmp/shardlift-fsync-${EXPECTED_REVISION:0:12}"
test ! -e "$RUN_DIRECTORY"

shardlift killer-demo \
  --run-directory "$RUN_DIRECTORY" \
  --cache-directory "$CACHE_DIRECTORY" \
  --barrier commit-after-file-fsync \
  --repository "$REPOSITORY" \
  --expected-revision "$EXPECTED_REVISION"
```

The command prints one canonical JSON summary only after the evidence bundle has been
published. To exercise the other recovery outcome, choose another fresh short run path and
use `--barrier commit-after-rename`.

Do not delete a failed run before inspecting its stderr and partial directory. Retry with a
new run path.

## Verify a completed bundle

`killer-demo` revalidates both evaluations against trusted checkpoints and dataset inputs
before it publishes `audit.json`. You can later rerun the adjacent bundle's structural,
canonical-byte, digest, and audit-binding checks without mutating it:

```bash
export RUN_DIRECTORY=/tmp/shardlift-fsync-REPLACE_ME
python - <<'PY'
import os

from shardlift.demo_artifacts import verify_bundle

bundle = verify_bundle(os.environ["RUN_DIRECTORY"])
body = bundle.audit.body
assert len(body.processes.workers) == 19
assert body.evaluation.exact_logits_match is True
assert body.checkpoints.final.world_size == 3
print(body.checkpoints.final.logical_state_sha256)
PY
```

`verify_bundle` verifies the four adjacent artifact files and their internal bindings; by
itself it does not reconstruct trusted ML provenance. The canonical CI lane performs the
broader repository, revision, wheel, runtime, dataset, filesystem, two-barrier, and evidence
inventory checks through
[`scripts/verify_canonical_evidence.py`](scripts/verify_canonical_evidence.py).

## Test lanes

The repository keeps different costs and assumptions visible:

| Lane | Command or CI job | Purpose |
| --- | --- | --- |
| Local non-slow | `python -m pytest -q -m "not slow"` | deterministic unit, ML, and bounded process tests except long release gates |
| Format and lint | `python -m ruff format --check .` and `python -m ruff check .` | mechanical style and static lint checks |
| Strict typing | `python -m mypy src tests` | strict project typing; the verifier has a separate strict check |
| Branch coverage | `python -m pytest -q --cov=shardlift --cov-report=term-missing` | full suite under the configured 95% branch-aware threshold |
| Compatibility | CI on Python 3.11, 3.12, and 3.13 with `-m "not slow"` | supported interpreter surface |
| Wheel | clean build, checksum, offline install, and torch-free import smoke test | distribution boundary |
| Canonical evidence | both crash barriers on the exact CPython 3.14.4/x86-64/ext4 runtime | release-grade retained evidence inventory |

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and test selection, and
[the CI workflow](.github/workflows/ci.yml) for the exact hosted commands.

## Limitations and nonclaims

ShardLift v0.1 is deliberately narrow:

- `W4 -> W3` is offline checkpoint resharding, not live elasticity.
- A real `SIGKILL` demonstrates fail-stop process recovery, not power-loss durability.
- The evidence boundary is one trusted local Linux host and local-filesystem semantics; it
  does not cover multi-host training, NFS, object stores, Windows, or macOS.
- CPU eager execution is covered. GPU, CUDA, NCCL, FSDP, and distributed checkpoint
  interoperability are not.
- SHA-256 binds bytes and detects accidental corruption. It is not a signature and does not
  prevent malicious replacement or rollback without an external trust anchor.
- Workers, the coordinator, the kernel, the source checkout, and the invoking user are
  trusted. Byzantine workers and hostile same-UID or root actors are outside the model.
- Reproducibility is scoped to the recorded software and platform fingerprint; no
  cross-release or cross-platform bitwise promise is made.
- The Fashion-MNIST workload is a controlled correctness fixture. ShardLift makes no claim
  about model quality, convergence, generalization, throughput, latency, scalability, or
  memory savings.
- Recorded phase timings are audit metadata, not benchmark results.
- Replay after the last committed cursor is deterministic training replay, not exactly-once
  handling of external side effects.

The complete technical contract is in
[`docs/rfcs/0001-v0.1-contract.md`](docs/rfcs/0001-v0.1-contract.md). Security assumptions and
private reporting guidance are in [SECURITY.md](SECURITY.md).

## Status and roadmap

Current status: pre-alpha development at `0.1.0.dev0`. The implementation, test lanes, wheel
checks, and canonical-evidence workflow are present in the repository, but this README does
not claim that a stable release or externally validated result has been published.

The revision-specific acceptance procedure remains explicitly pending in the
[P0 release-evidence plan](docs/release/p0-evidence.md).

Near-term work is intentionally evidence-first:

1. keep the v0.1 contract, CLI, audit schema, and canonical verifier synchronized;
2. complete and retain clean two-barrier evidence from the pinned canonical environment;
3. improve reproducible local setup and artifact inspection without weakening provenance;
4. extend deterministic fault and corruption tests inside the existing local fail-stop
   boundary; and
5. consider broader platforms or backends only as separately specified evidence contracts.

## License

[Apache License 2.0](LICENSE).
