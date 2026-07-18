# Architecture, authority, and evidence boundaries

## Scope and status

ShardLift is a pre-release, single-machine reference implementation of the
crash-consistent sharded AdamW protocol frozen in
[RFC 0001](rfcs/0001-v0.1-contract.md). Its P0 gate remains pending; see the
[release-evidence plan](release/p0-evidence.md) and the
[README status](../README.md#status-and-roadmap). This document explains what the current
process graph and checkpoint protocol are intended to establish. It does not
expand the RFC's evidence boundary.

The main implementation entry points are:

- [`demo_orchestrator.py`](../src/shardlift/demo_orchestrator.py), which owns the
  end-to-end reference, crash, recovery, reshard, continuation, evaluation, and
  artifact sequence;
- [`coordinator_supervisor.py`](../src/shardlift/coordinator_supervisor.py),
  [`coordinator_process.py`](../src/shardlift/coordinator_process.py), and
  [`coordinator_wire.py`](../src/shardlift/coordinator_wire.py), which implement
  the parent/coordinator/worker authority boundary;
- [`checkpoint_writer.py`](../src/shardlift/checkpoint_writer.py),
  [`checkpoint_store.py`](../src/shardlift/checkpoint_store.py), and
  [`checkpoint_authority.py`](../src/shardlift/checkpoint_authority.py), which
  publish and select immutable checkpoint authority; and
- [`demo_supervisor.py`](../src/shardlift/demo_supervisor.py),
  [`demo_recovery_supervisor.py`](../src/shardlift/demo_recovery_supervisor.py),
  and [`demo_artifacts.py`](../src/shardlift/demo_artifacts.py), which supervise
  the real crash, force a fresh-reader recovery, and durably publish the final
  evidence bundle.

## Process and authority topology

The long-lived demo process is the authority-owning parent. The supervisor code
runs in that parent; it spawns one isolated coordinator child per cluster
session. Each coordinator then owns the Unix-domain worker channels for that
session and directly supervises the fixed worker set.

```text
shardlift killer-demo
└── demo orchestrator (long-lived authority-owning parent)
    ├── coordinator child: w4-cold
    │   └── 4 direct worker processes
    ├── coordinator child: w4-step2
    │   └── 4 direct worker processes
    ├── coordinator child: w4-step3
    │   └── 4 direct worker processes
    ├── checkpoint publisher child (the process deliberately SIGKILLed)
    ├── fresh recovery child (the first checkpoint reader after the reap)
    ├── coordinator child: w4-recovered
    │   └── 4 direct worker processes
    └── coordinator child: w3-continuation
        └── 3 direct worker processes
```

The five cluster sessions therefore create **19 worker processes** in total:
`4 + 4 + 4 + 4 + 3`. The audit must contain one validated exit record for every
worker. Coordinator, publisher, recovery, and parent processes are separate and
are not included in that count.

| Session | Membership epoch | World size | Purpose |
| --- | ---: | ---: | --- |
| `w4-cold` | 0 | 4 | Produce the first committed step and the identical genesis publication for the crash and reference stores. |
| `w4-step2` | 1 | 4 | Advance the independent reference store to step 2 and produce the byte-identical crash candidate. |
| `w4-step3` | 2 | 4 | Produce the step-3 reference state; it is published as the reference head only for the rename trajectory. |
| `w4-recovered` | 3 | 4 | Execute the next batch from the freshly selected crash-store head and match the appropriate W4 reference state. |
| `w3-continuation` | 4 | 3 | Execute that same next batch after an offline W4-to-W3 reshard and match both the reference state and recovered-W4 result. |

Session IDs are derived from the invocation ID and group name. They are unique
within the invocation and, together with run ID, membership epoch, and world
size, fence messages and results from other sessions.

## Coordinator step authority

The parent retains lifecycle and evidence authority; the coordinator owns only
the isolated step execution. The protocol is deliberately closed rather than a
general distributed RPC surface.

1. The parent fixes the run, session, membership epoch, world size, executable,
   worker roster, timeouts, and IPC endpoints before accepting step evidence.
2. It accepts the coordinator's `READY` and `ROSTER` only after checking the
   expected process and Unix peer credentials (PID, UID, and GID), exact message
   schemas, and roster identities.
3. The coordinator accepts exactly the expected direct workers. The resulting
   immutable worker-identity digest is recorded as `WORKERS_ACCEPTED`.
4. Workers exchange bounded, canonical frames and return their local prepared
   results. Rank ownership, tensor identity, shapes, dtypes, run/session fences,
   and data-ledger position must all match the frozen plan.
5. [`coordinator_candidate.py`](../src/shardlift/coordinator_candidate.py)
   constructs one canonical prepared-candidate wire image, while
   [`coordinator_evidence.py`](../src/shardlift/coordinator_evidence.py) binds
   that candidate to the accepted worker digest and channel-continuity evidence.
6. A candidate becomes parent-accepted post-commit evidence only after the
   complete authority-bound `COMMITTED` exchange, canonical-wire
   cross-validation, successful coordinator exit, successful and closed worker
   exits, and cleanup of the session runtime.

The coordinator cannot make a checkpoint authoritative by reporting success.
It returns a validated logical step candidate; checkpoint authority is created
only by the separate immutable publication transaction described below.

## Checkpoint publication authority

[`checkpoint_plans.py`](../src/shardlift/checkpoint_plans.py) prepares canonical
snapshot, training, and offline-reshard publications. The writer operates under
an exclusive cooperating-writer lock and an exact parent fence. Content objects
and manifests can exist without authority; only an installed, valid immutable
commit record makes a generation selectable.

The publication order is:

1. Create a private staging directory and fsync its parent.
2. Write and fsync content-addressed tensor objects; install each without
   replacement; fsync the relevant object fan-out directory.
3. Write and fsync the canonical manifest; install it without replacement; fsync
   `manifests/`.
4. Write and fsync the candidate commit record in private staging.
5. Install that immutable record without replacement in `commits/`.
6. Fsync `commits/`. This is the transaction-completion durability barrier.
7. Best-effort write, fsync, replace, and directory-fsync `refs/LATEST`, then
   reread authority and the pointer under the lock before exact staging cleanup.

`refs/LATEST` is only a rebuildable hint. Recovery scans and validates immutable
commit records, their unique parent chain, manifests, object dependencies, and
external rollback anchors, then selects the highest complete admissible
generation. A stale, missing, or malformed `LATEST` cannot promote or demote a
commit. SHA-256 provides content identity and corruption detection; it is not a
signature or an external anti-rollback anchor.

The two canonical barriers intentionally straddle commit installation:

| Barrier | State at the stop | Recovery authority |
| --- | --- | --- |
| `COMMIT_AFTER_FILE_FSYNC` | The staged commit file is complete and fsynced, but no candidate entry exists in `commits/`. | The prior committed head. The staged candidate is an orphan and is not selectable. |
| `COMMIT_AFTER_RENAME` | The candidate commit entry is installed in `commits/`, but `commits/` has not yet been fsynced for the completion acknowledgement. | The installed candidate is visible and selected by fresh fail-stop recovery. The publishing API's completion is uncertain. |

The rename-barrier result is a live-filesystem fail-stop observation, not a
power-cut durability claim. The RFC declares the subsequent `commits/` fsync as
transaction completion precisely because rename visibility and persistence
across power loss are different properties.

## Crash, recovery, reshard, and continuation flow

Each canonical trajectory builds an independent reference store and crash store
from the same W4 genesis state. The W4 step-2 publication is both the reference
commit and the exact candidate supplied to the crash publisher. The parent
waits for the named barrier, sends a real `SIGKILL`, observes and reaps the exact
publisher process, and performs no parent-side checkpoint read before launching
the isolated fresh recovery child.

Fresh recovery chooses one of two states:

- file-fsync trajectory: genesis at global step 1; or
- rename trajectory: the installed candidate at global step 2.

The selected head then fans out into two equivalence paths:

```text
freshly selected W4 checkpoint
├── W4 recovered continuation: execute the next canonical batch
│   └── compare with the matching independent W4 reference state
└── offline W4 → W3 reshard: preserve the selected logical state, no update
    └── W3 continuation: execute the same next canonical batch
        └── compare with both the W4 recovery and reference states
```

The reshard publication is made from the freshly recovered checkpoint, not from
the output of `w4-recovered`. This gives two independent executions of the same
next optimizer update: one at W4 and one after offline W3 repartitioning. Stable
chunk identities make ownership rank-independent, and the reshard must preserve
each logical parameter `p` and AdamW states `m` and `v`, the optimizer step, and
the next-unconsumed-batch cursor before W3 executes anything.

For the file-fsync trajectory, both continuation branches reproduce W4 step 2;
for the rename trajectory, both reproduce W4 step 3. The canonical ledger paths
must be identical for the compared logical history. A data cursor always names
the next unconsumed batch, so an uninstalled candidate is replayed exactly once
and an installed candidate is never replayed.

## Evidence construction and acceptance boundaries

[`demo_audit_builder.py`](../src/shardlift/demo_audit_builder.py) collects the
five cluster results in a fixed order, all 19 worker exits, process-crash and
fresh-recovery observations, checkpoint heads and publication plans, ledger
paths, environment snapshots, workload identities, evaluations, and timing
observations. Before durable publication, the orchestrator verifies:

- the source checkout stayed at the expected clean revision;
- every canonical schema uses exact types, bounded fields, and canonical bytes;
- run, invocation, session, membership, world-size, worker, dataset, model, and
  configuration identities remain bound across process boundaries;
- the candidate digest is bound to the accepted-worker digest and continuous,
  peer-credential-bound local channel evidence under the stated same-user trust
  model;
- every coordinator and worker exits in the expected state, all supervised
  processes are reaped, channels close, and the private runtime is empty;
- checkpoint generations form one complete, non-forking, acyclic authority
  chain with exact parents, manifests, objects, and rollback-anchor constraints;
- W4 reference, recovered-W4, and continued-W3 logical states, roots, ledger
  sequences, logits, metrics, and evaluation evidence satisfy the RFC bindings;
  and
- the environment snapshot and repository state do not change during final
  artifact verification.

The durable run bundle contains `reference-evaluation.json`,
`recovered-evaluation.json`, `recovery-evidence.json`, and `audit.json`, alongside
the checkpoint and forensic run trees. In
[`demo_artifacts.py`](../src/shardlift/demo_artifacts.py), `audit.json` is the
commit marker and is installed last. Its presence means every check within the
demo's stated trust model completed before publication; absence means the
adjacent files are not a committed evidence bundle.

The canonical CI additionally runs the repository-owned
[`verify_canonical_evidence.py`](../scripts/verify_canonical_evidence.py) against
the exact wheel, locks, cache, two bundles, checkpoint chains, evaluations,
commands, and tree manifests. That layered verification is strong first-party
evidence. It is not an independent external security or red-team review, and
the current project status does not claim such a review has happened.

## Threat model

The positive evidence boundary is intentionally narrow:

- one trusted Linux x86_64 machine, CPU eager execution, local ext4, Unix-domain
  IPC, and private same-UID run directories;
- fail-stop process crashes produced by `SIGKILL`, with the parent retaining
  trusted pidfd/process-handle, peer-credential, deadline, cleanup, and reaping
  authority;
- trusted source revision and CI run metadata, bounded canonical input schemas,
  cooperating writers, and a trusted kernel and local filesystem implementation;
  and
- accidental corruption and incomplete-publication detection through canonical
  encoding, content hashes, immutable installation, dependency validation, and
  commit-chain recovery.

The design does not defend against a hostile same-UID process that can replace
trusted inputs or control the machine, Byzantine workers, a malicious
coordinator or kernel, forged GitHub authority, hostile checkpoints outside the
validated input contract, or rollback when the caller supplies no trustworthy
external anchor.

## Explicit non-claims

The present architecture and evidence do **not** establish:

- live elasticity; W4-to-W3 is an offline checkpoint reshard;
- power-loss durability; the injected fault is a fail-stop process crash;
- cryptographic authenticity, signatures, or self-contained rollback
  prevention; SHA-256 alone supplies none of those;
- GPU, CUDA, NCCL, FSDP, ZeRO, DCP, multi-host, network-filesystem,
  object-store, Windows, or macOS behavior;
- Byzantine-worker, malicious-tamper, or hostile-machine resistance;
- large-model scaling, distributed throughput leadership, or universal
  speedups; or
- cross-platform or cross-PyTorch bitwise reproducibility.

Any release or portfolio claim must stay within this boundary and must remain
conditional on the still-pending P0 gate.
