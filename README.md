# ShardLift

ShardLift is a local distributed-training correctness lab for the state that is
hardest to recover: partitioned optimizer moments, the data cursor, and the
checkpoint commit itself.

The target v0.1 demonstration starts four real Linux worker processes, trains a
small Fashion-MNIST model with sharded AdamW state, kills a process during the
next checkpoint transaction, recovers the last committed generation into three
workers, and compares the completed run with an uninterrupted oracle.

This repository is not published as a completed result yet. The implementation
must pass the release gates in
[`docs/rfcs/0001-v0.1-contract.md`](docs/rfcs/0001-v0.1-contract.md) before the
first GitHub release or performance claim.

## What ShardLift owns

- Linux worker lifecycle and bounded, checksummed Unix-socket frames;
- a deterministic coordinator-mediated gradient collective;
- stable logical parameter chunks whose identity does not contain a rank;
- ZeRO-1-like ownership of AdamW `m`, `v`, and step state;
- content-addressed checkpoint objects and an fsync/rename commit protocol;
- offline checkpoint resharding across worker counts;
- actual `SIGKILL` fault injection and independent checkpoint verification;
- a canonical data ledger that identifies the next global batch after restart.

PyTorch is deliberately below that boundary. It supplies CPU tensor math,
autograd, and the Fashion-MNIST model; ShardLift does not delegate its process
protocol, optimizer-state partitioning, checkpoint format, or recovery decision
to `torch.distributed` or Distributed Checkpoint.

## Evidence boundary

The first release will be evidence for one machine, CPU eager execution, Unix
IPC, fail-stop process crashes, and a local ext4 checkpoint root. It will not
claim GPU/NCCL behavior, multi-host training, live elasticity, network-filesystem
semantics, power-loss durability, malicious-tamper resistance, universal
speedups, or bitwise reproducibility across platforms and PyTorch releases.

The motivating production contracts are documented by
[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html),
[TorchElastic](https://docs.pytorch.org/docs/stable/elastic/run), and the
[ZeRO paper](https://doi.org/10.1109/sc41405.2020.00024). ShardLift is a small,
independently inspectable conformance lab, not a replacement for those systems.

## Status

Design contract frozen; implementation in progress. No benchmark number or
trained artifact is official until the P0 matrix, clean CI, and an independent
review all pass.

## License

Apache License 2.0.
