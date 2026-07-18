# P0 release evidence

## Status

ShardLift is **pre-release** and the RFC 0001 P0 gate is **pending**. This
document describes the evidence that a release-candidate CI run is expected to
produce and the checks a release reviewer must perform. It is not a release
record, a benchmark result, or a claim that the required independent external
review has occurred.

The normative gate is [RFC 0001, section 12](../rfcs/0001-v0.1-contract.md#12-p0-release-gate).
The shorter public status and evidence boundary are in the
[README](../../README.md#status-and-roadmap). The executable CI definition is
[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml), and the retained
evidence is checked in CI by
[`scripts/verify_canonical_evidence.py`](../../scripts/verify_canonical_evidence.py).

## What a canonical CI run will establish

Evidence is revision-specific. Only a successful `ci.yml` run whose trusted
GitHub metadata identifies the exact 40-character release-candidate commit may
be attached to that candidate.

Before the canonical job starts, CI will require the quality and wheel jobs to
succeed. Together the workflow will perform:

- formatting, linting, strict typing, and the coverage-enforced full test suite
  on CPython 3.14;
- the non-slow compatibility suite on CPython 3.11, 3.12, and 3.13;
- sdist and wheel construction, checksum validation, and a torch-free smoke
  test from the built wheel; and
- both canonical crash trajectories from that exact wheel in a fresh private
  root on Linux x86_64, local ext4, CPython 3.14.4, and the hash-locked CPU
  runtime (including PyTorch `2.13.0+cpu`).

The two trajectories have different authority outcomes:

| Trajectory | Crash point | Required fresh-recovery result |
| --- | --- | --- |
| `commit-after-file-fsync` | The candidate commit file has been written and fsynced in private staging, but has not been installed in `commits/`. | The previous committed head remains authoritative. The next batch is replayed once, and the final W3 checkpoint is global step 2. |
| `commit-after-rename` | The immutable candidate commit has been installed in `commits/`, before the directory-fsync acknowledgement. | The installed candidate is authoritative. API completion is uncertain until fresh recovery; the next batch is not replayed, and the final W3 checkpoint is global step 3. |

For each trajectory, the workflow will launch the real process graph, send a
real `SIGKILL` to the checkpoint publisher at the named barrier, reap it, and
make an isolated fresh recovery child the first checkpoint reader. The demo
will then prove a W4 continuation from the selected head, independently reshard
that head offline to W3, continue W3 from the same next-batch cursor, compare
logical state and evaluation evidence with the matching W4 reference path, and
publish `audit.json` only after all other bundle checks complete. See the
[architecture and authority flow](../architecture.md) for the process and
checkpoint invariants.

The repository-owned verifier will check the exact source revision, runtime
locks and wheels, installed distribution origins, Fashion-MNIST cache,
canonical bundle schemas, checkpoint authority chains, logical-state and
evaluation bindings, all 19 worker exit records, command outputs, and a file
tree inventory. Its successful output is retained as `verification.json`.
This is automated first-party verification, not independent external review.

## Artifacts and retention

All four workflow artifacts have a configured retention of **14 days**. The
`<SHA>` suffix is the full `${{ github.sha }}` for the workflow run.

| Artifact name | Produced by | Expected retained content |
| --- | --- | --- |
| `shardlift-distributions` | `wheel` job | `shardlift-0.1.0.dev0-py3-none-any.whl`, `shardlift-0.1.0.dev0.tar.gz`, and `SHA256SUMS`. |
| `shardlift-file-fsync-evidence-<SHA>` | `canonical-evidence` job | A mode-preserving `shardlift-evidence.tar` containing the `commit-after-file-fsync/` run tree, plus `SHA256SUMS` for the tar file. |
| `shardlift-rename-evidence-<SHA>` | `canonical-evidence` job | A mode-preserving `shardlift-evidence.tar` containing the `commit-after-rename/` run tree, plus `SHA256SUMS` for the tar file. |
| `shardlift-canonical-provenance-<SHA>` | `canonical-evidence` job | The two retained lock files; the exact runtime wheelhouse and its `SHA256SUMS`; the verified ShardLift distributions and their `SHA256SUMS`; `python-packages.txt`; both canonical CLI JSON records; and `verification.json`. |

The run archives preserve the evidence-tree modes inside an inner tar file and
are compared with their source trees before upload. The checksum and archive
travel in the same GitHub artifact, so this detects accidental transport
corruption but is not a signature. Trust in the revision binding comes from
trusted GitHub run metadata and the selected source commit; rollback resistance
requires an external trust anchor.

The Fashion-MNIST cache is deliberately **not uploaded**. Consequently, the
three SHA-suffixed canonical artifacts are sufficient to validate transport
checksums, inspect the exact retained provenance and verifier result, and
inspect the archived run trees. They are not, by themselves, sufficient to
rerun `verify_canonical_evidence.py`: that verifier also requires the original
cache, exact installed runtime, ext4 paths, and private file modes. Do not
describe a download-only inspection as a full verifier rerun.

## Exact verification commands

### 1. Bind the download to a trusted successful run

Set `REPO`, `RUN_ID`, and the full expected `SHA`. Inspect the run URL before
continuing; it must be the `CI` workflow for the intended release candidate.

```bash
set -euo pipefail
REPO=OWNER/REPOSITORY
RUN_ID=1234567890
SHA=0123456789abcdef0123456789abcdef01234567

gh run view "$RUN_ID" --repo "$REPO" \
  --json conclusion,event,headBranch,headSha,url,workflowName
test "$(gh run view "$RUN_ID" --repo "$REPO" --json headSha --jq .headSha)" = "$SHA"
test "$(gh run view "$RUN_ID" --repo "$REPO" --json conclusion --jq .conclusion)" = success
```

For a pull-request candidate, also review the event and head-commit relationship
shown by GitHub; do not silently substitute a branch tip or a different merge
commit for `SHA`.

### 2. Download all evidence from that same run

```bash
ROOT="$PWD/shardlift-evidence-$SHA"
umask 077
mkdir -p \
  "$ROOT/distributions" \
  "$ROOT/provenance" \
  "$ROOT/runs" \
  "$ROOT/uploads/commit-after-file-fsync" \
  "$ROOT/uploads/commit-after-rename"

gh run download "$RUN_ID" --repo "$REPO" \
  --name shardlift-distributions \
  --dir "$ROOT/distributions"
gh run download "$RUN_ID" --repo "$REPO" \
  --name "shardlift-file-fsync-evidence-$SHA" \
  --dir "$ROOT/uploads/commit-after-file-fsync"
gh run download "$RUN_ID" --repo "$REPO" \
  --name "shardlift-rename-evidence-$SHA" \
  --dir "$ROOT/uploads/commit-after-rename"
gh run download "$RUN_ID" --repo "$REPO" \
  --name "shardlift-canonical-provenance-$SHA" \
  --dir "$ROOT/provenance"
```

### 3. Check retained bytes and unpack the mode-preserving run trees

```bash
(cd "$ROOT/distributions" && sha256sum --strict --check SHA256SUMS)
(cd "$ROOT/provenance/runtime-wheels" && sha256sum --strict --check SHA256SUMS)
(cd "$ROOT/provenance/shardlift-distributions" && \
  sha256sum --strict --check SHA256SUMS)
(cd "$ROOT/uploads/commit-after-file-fsync" && \
  sha256sum --strict --check SHA256SUMS)
(cd "$ROOT/uploads/commit-after-rename" && \
  sha256sum --strict --check SHA256SUMS)

cmp \
  "$ROOT/distributions/shardlift-0.1.0.dev0-py3-none-any.whl" \
  "$ROOT/provenance/shardlift-distributions/shardlift-0.1.0.dev0-py3-none-any.whl"
cmp \
  "$ROOT/distributions/shardlift-0.1.0.dev0.tar.gz" \
  "$ROOT/provenance/shardlift-distributions/shardlift-0.1.0.dev0.tar.gz"
cmp \
  "$ROOT/distributions/SHA256SUMS" \
  "$ROOT/provenance/shardlift-distributions/SHA256SUMS"

tar --extract \
  --file "$ROOT/uploads/commit-after-file-fsync/shardlift-evidence.tar" \
  --directory "$ROOT/runs"
tar --extract \
  --file "$ROOT/uploads/commit-after-rename/shardlift-evidence.tar" \
  --directory "$ROOT/runs"
tar --list \
  --file "$ROOT/uploads/commit-after-file-fsync/shardlift-evidence.tar" \
  >/dev/null
tar --list \
  --file "$ROOT/uploads/commit-after-rename/shardlift-evidence.tar" \
  >/dev/null

test -d "$ROOT/runs/commit-after-file-fsync"
test -d "$ROOT/runs/commit-after-rename"
python -m json.tool "$ROOT/provenance/commit-after-file-fsync-cli.json" >/dev/null
python -m json.tool "$ROOT/provenance/commit-after-rename-cli.json" >/dev/null
python -m json.tool "$ROOT/provenance/verification.json" >/dev/null
```

Review `verification.json`; its schema must be
`shardlift.canonical-killer-demo-evidence.v1`, its `environment.git_revision`
must equal `SHA`, and it must contain exactly the two expected barrier records.
For example:

```bash
python - "$ROOT/provenance/verification.json" "$SHA" <<'PY'
import json
import pathlib
import sys

record = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
assert record["schema"] == "shardlift.canonical-killer-demo-evidence.v1"
assert record["environment"]["git_revision"] == sys.argv[2]
assert record["environment"]["architecture"] == "x86_64"
assert record["environment"]["filesystem"] == "ext4"
assert record["environment"]["python_implementation"] == "CPython"
assert record["environment"]["python_version"] == "3.14.4"
assert record["environment"]["torch_version"] == "2.13.0+cpu"
assert len(record["bundles"]) == 2
bundles = {item["barrier"]: item for item in record["bundles"]}
assert set(bundles) == {"commit-after-file-fsync", "commit-after-rename"}
assert bundles["commit-after-file-fsync"]["candidate_installed"] is False
assert bundles["commit-after-file-fsync"]["final_global_step"] == 2
assert bundles["commit-after-rename"]["candidate_installed"] is True
assert bundles["commit-after-rename"]["final_global_step"] == 3
PY
```

### 4. Canonical in-job verifier invocation

For auditability, this is the full command executed against the live CI evidence
root before the artifacts are packed. It is not a download-only command.

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONSAFEPATH=1
/usr/bin/env -u PYTHONHOME -u PYTHONPATH \
  "$evidence_root/runtime/bin/python" scripts/verify_canonical_evidence.py \
  --repository "$GITHUB_WORKSPACE" \
  --evidence-root "$evidence_root" \
  --file-fsync-run "$evidence_root/runs/commit-after-file-fsync" \
  --rename-run "$evidence_root/runs/commit-after-rename" \
  --runtime-wheel-directory "$evidence_root/provenance/runtime-wheels" \
  --shardlift-distribution-directory "$evidence_root/provenance/shardlift-distributions" \
  --expected-revision "$GITHUB_SHA" \
  > "$evidence_root/provenance/verification.json"
test -s "$evidence_root/provenance/verification.json"
```

## Release-candidate acceptance checklist

Every item below is release-candidate-specific. Implementation or a local pass
does not close an item without a link to the exact-SHA evidence. Until every
item is checked and the review record exists, the status remains P0 pending.

- [ ] Scalar AdamW differential tests cover the RFC arithmetic and edge cases.
- [ ] Ownership and partition proofs cover uneven tensors, disjointness,
  completeness, and stable chunk identity.
- [ ] Framing tests cover partial I/O, truncation, malformed frames, closed
  schemas, size limits, and peer/identity mismatches.
- [ ] Serialized real-`SIGKILL` tests enforce deadlines, reap every child, and
  detect orphaned workers or coordinator processes.
- [ ] The complete RFC persistence fault matrix passes with the required
  visibility, authority, and cleanup outcomes.
- [ ] Corruption fixtures generated independently of the production serializer
  are rejected as specified.
- [ ] The uneven sentinel-vector W4-to-W3 offline reshard test proves exact
  `p`, `m`, and `v` preservation before the next optimizer update.
- [ ] Baseline, recovered-W4, and continued-W3 paths have identical canonical
  data-ledger sequences for the logical step being compared.
- [ ] Both canonical Fashion-MNIST killer-demo trajectories pass from the exact
  wheel and emit verified digests, logits, metrics, evaluations, and audit
  records.
- [ ] Formatting, linting, strict typing, branch-coverage enforcement, wheel
  smoke tests, compatibility jobs, and artifact checks are clean at the exact
  release-candidate SHA.
- [ ] A genuinely independent red-team review has been recorded, all blocking
  findings are resolved, and the record is linked from the release decision.
- [ ] A release owner has reviewed the evidence boundary and has not converted
  these results into GPU, multi-host, power-loss, security, live-elasticity, or
  universal-performance claims.

At the time of writing, this checklist is intentionally uncompleted. In
particular, this repository does not claim that independent external review has
already been performed.
