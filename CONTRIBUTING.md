# Contributing to ShardLift

ShardLift welcomes focused contributions to its crash-consistency contracts, deterministic
runtime, checkpoint formats, evidence codecs, tests, and documentation. The project is
pre-alpha: correctness and reviewability take priority over API stability or feature breadth.

Please read the [v0.1 contract](docs/rfcs/0001-v0.1-contract.md) before changing a persisted
format, logical identity, process boundary, recovery rule, or public evidence claim. Open an
issue before a large redesign so its scope and evidence burden are clear.

## Development setup

Use Linux for process, pidfd, Unix-socket, and checkpoint-filesystem work. Python 3.11 and
newer are supported for the core development surface; canonical evidence uses the narrower
environment documented in [README.md](README.md).

```bash
git clone https://github.com/omar07ibrahim/shardlift.git
cd shardlift

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.13.0+cpu"

python -m pytest -q -m "not slow"
```

The first test or demo that needs Fashion-MNIST may populate the ignored `data/` cache from
the four pinned, hash-verified resources. A network failure or digest mismatch fails closed;
there is no synthetic fallback for the public demo.

## Determinism and evidence rules

Changes should preserve the reason ShardLift exists: an observed result must be derivable
from explicit logical inputs rather than process scheduling or ambient machine state.

- Keep rank, PID, hostname, timestamp, temporary pathname, and session nonce out of logical
  model, optimizer, cursor, and checkpoint identities.
- Preserve canonical encoding and decode/re-encode equality at persisted and IPC boundaries.
- Bind changes to schema versions and digests; do not silently reinterpret old bytes.
- Keep data order topology-independent. A world-size change may change placement, not the
  logical batch or slot order.
- Bound bytes, item counts, recursion depth, retries, waits, subprocess output, and cleanup
  evidence before allocating or blocking.
- Prefer monotonic deadlines and deterministic fake adapters in unit tests. Use real
  processes only when the process boundary itself is the behavior under test.
- Preserve exact error precedence around cancellation and cleanup; never discard owned
  descriptors, pidfds, child processes, or filesystem authorities to simplify a failure path.
- Do not add a tolerance where the contract requires exact canonical bytes, exact roots, or
  exact fixed-probe logits. Where numerical tolerance is intentional, document and test the
  formula explicitly.

If a change alters an audit field, checkpoint schema, barrier, worker-session transcript, or
canonical verifier expectation, update all producers, decoders, validators, tests, and the
RFC in the same change.

## Test lanes

Start focused, then run the broadest lane justified by your change.

### Fast deterministic lane

```bash
python -m pytest -q -m "not process and not ml and not slow"
```

Use this while iterating on codecs, schemas, validation, placement, and pure checkpoint
logic.

### Non-slow development lane

```bash
python -m pytest -q -m "not slow"
```

This is the normal local handoff lane. With the pinned CPU runtime installed, it includes
bounded ML and process tests but excludes the long release gates.

Markers can narrow diagnosis further; overlap is expected:

```bash
python -m pytest -q -m "process and not slow"
python -m pytest -q -m "ml and not slow"
```

### Static checks

```bash
python -m ruff format --check .
python -m ruff check \
  --per-file-ignores src/shardlift/canonical.py:RUF036 \
  --per-file-ignores tests/test_demo_recovery_supervisor.py:RUF036 \
  --per-file-ignores tools/render_readme_visuals.py:RUF036 \
  .
python -m mypy src tests
python -m mypy --strict scripts/verify_canonical_evidence.py
git diff --check
```

### Full branch-coverage lane

```bash
python -m pytest -q --cov=shardlift --cov-report=term-missing
```

Coverage is branch-aware and configured with a 95% repository threshold. The full command
includes slow, ML, and real-process tests; it needs Linux, the pinned CPU runtime, the
verified Fashion-MNIST cache, and enough time for bounded crash scenarios.

### Wheel lane

```bash
python -m pip install "build>=1.2"
python -m build --sdist --wheel --outdir dist
```

CI additionally checks the distribution count and checksums, installs the exact wheel
offline with no dependencies, and exercises the torch-free public surface. Do not treat an
editable install as a substitute for this boundary when packaging code changes.

### Canonical evidence lane

The canonical lane runs both public crash barriers in a clean checkout using the exact
CPython 3.14.4, x86-64, ext4, locked-wheel environment. It is expensive and produces a
retained evidence tree. Follow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) rather
than approximating its commands or dependencies. A local `killer-demo` is useful evidence
for development, but it is not automatically canonical evidence.

## Writing tests

- Reproduce the bug or missing contract first, then assert the narrow public behavior.
- Prefer fixed inputs and explicit fake clocks, descriptors, sockets, and process statuses.
- Avoid timing-only assertions. If a real timeout is essential, keep it bounded and explain
  why a fake cannot prove the boundary.
- Mark tests accurately with `process`, `ml`, and `slow`; register new markers in
  `pyproject.toml` before using them.
- Never depend on test order, a pre-existing run directory, a developer's home directory,
  an unpinned network response, or mutable global process state.
- Validate both success evidence and failure containment. A raised exception alone is not
  proof that children, descriptors, staging paths, or locks were cleaned up.

## Data, artifacts, and secrets

Do not commit datasets, downloaded wheels, model weights, caches, run directories,
checkpoint trees, coverage databases, or raw evidence bundles. These paths are ignored for
local use, but an ignore rule is not a security boundary.

Use only redistributable, provenance-documented fixtures. Do not use proprietary, personal,
credential-bearing, or otherwise secret datasets in tests or examples. Never put tokens,
cookies, private keys, cloud credentials, internal hostnames, or private filesystem paths in
fixtures, snapshots, issues, commits, or audit samples.

Before sharing a failed run, inspect it. Audit and provenance records intentionally retain
command arguments, source revision, platform details, package versions, paths, process
identities, and timing metadata; those may be sensitive in a private environment.

## Commit and pull-request hygiene

- Keep each commit centered on one reviewable contract or refactor.
- Use a concise imperative subject and explain the failure mode and evidence in the body.
- Do not mix generated artifacts, unrelated formatting, or opportunistic cleanup into a
  correctness change.
- Preserve existing work in a dirty tree; do not rewrite or discard changes you do not own.
- Review `git diff`, `git diff --check`, and `git status --short` before handoff.
- Report the exact commands run, selected markers, pass counts, and any intentionally skipped
  release lane.
- Update user-facing documentation when behavior, prerequisites, commands, limitations, or
  evidence semantics change.

Security-sensitive findings should follow [SECURITY.md](SECURITY.md), not a public issue or
pull request containing exploit details.
