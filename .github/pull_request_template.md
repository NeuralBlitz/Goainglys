## Purpose and scope

Describe the concrete defect or capability and why the change is needed.

## Changes

- What behavior changes?
- Which modules or public APIs are affected?
- Are there performance or storage-format consequences?

## Verification evidence

- [ ] `gofmt` executed for every modified Go file
- [ ] `go test -count=1 ./...` run in each affected Go module
- [ ] `go test -race -count=1 ./...` run when synchronization or shared state changes
- [ ] `go vet ./...` run in affected modules
- [ ] Results include exact command, environment, exit code and commit SHA
- [ ] New/changed behavior has regression tests

**If checks are queued or not executed, state `NOT VERIFIED` explicitly. Do not equate a mergeable status or review bot approval with a passed test.**

## Data and security

- Could this change alter stored snapshots, WAL, model artifacts or metadata?
- Could any request, archive or dataset trigger excessive allocations?
- Are inputs validated and errors propagated before state changes?
- Were concurrency, resource ownership, and trust boundaries reviewed?

## Rollback and compatibility

Document compatibility with existing data, required migrations, and rollback steps.

## Review and merge

Keep the PR in draft until source-exact tests have run. Never describe deployments, benchmarks or security protections as complete without evidence.
