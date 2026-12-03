# Contributing to Goainglys

Goainglys contains multiple Go modules. A passing test command in the repository root does not automatically test modules with their own `go.mod`.

## Prerequisites

- Go 1.23 or a compatible version declared by the affected modules
- Git and a checked-out branch based on current `main`
- An environment capable of executing tests; queued CI jobs are **not** passing jobs

## Repository module test matrix

Run test and static analysis commands in each affected module:

| Module | Working directory |
| --- | --- |
| Root ML, ASR, RAG and vector database | `.` |
| Neural network utilities | `nn` |
| Transformer examples | `transformers` |
| Fine-tuning | `finetune` |
| Benchmarks | `benchmarks` |
| Dashboard | `dashboard` |
| Portal | `portal` |
| Model registry | `model_registry` |
| Marketplace | `marketplace` |
| Self-improving agents | `self_improving_agents` |

For each affected directory:

```bash
cd <module-directory>
go test -count=1 ./...
go vet ./...
```

Run `go test -race -count=1 ./...` when changing concurrent maps, caches, mutable model state, persistence or callbacks. Format changed Go files using `gofmt -w <files>` and verify the exact diff before submission.

## Pull-request policy

1. Scope each PR to one independently reviewable behavior.
2. Write a regression test that fails on the old behavior, if feasible.
3. Include commands, results, toolchain version and the commit SHA actually tested.
4. Mark unavailable checks as **NOT RUN**. Approval bots, mergeability and queued Actions are not substitutes for executed tests.
5. Treat recorded performance numbers, durability guarantees and production-readiness claims as hypotheses until reproducibly measured.
6. Document storage migrations and backwards compatibility before changing snapshot, WAL or artifact formats.
7. Keep security-sensitive changes in draft until their threat model and failure paths have been reviewed.

For persistence work, see Issues #7 (crash safety), #8 (CI), #11 (data ownership) and #13 (durable clear).

## Release gates

Do not merge to protected release branches or claim production readiness until tests, vet, review and any required migration checks pass. Record provenance and test output with the reviewed commit, not merely with a PR number.
