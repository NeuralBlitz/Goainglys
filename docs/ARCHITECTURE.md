# Goainglys — module and subsystem map

This document describes the repository structure inspected in December 2026. It is **not** a claim of production readiness or benchmark performance.

## Go module boundaries

The root `go.mod` declares `github.com/user/transformer`. Its code includes `tensor/`, `asr/`, `rag_eval/`, `vector_db/`, `transformer/` and related root packages.

Independent module files exist in `nn/`, `transformers/`, `finetune/`, `benchmarks/`, `dashboard/`, `portal/`, `model_registry/`, `marketplace/` and `self_improving_agents/`. Commands such as `go test ./...` should be run separately inside the appropriate module; running them only at the root is insufficient.

## Core subsystems

| Area | Primary location | Validation emphasis |
| --- | --- | --- |
| Tensor math and backward operations | `tensor/` | Rank, shapes, finite gradients, numerical differentiation |
| Models and training | `transformer/`, `transformers/`, `nn/`, `finetune/` | Gradient correctness, deterministic fixtures, hyperparameter validation |
| Speech processing | `asr/` | WAV parser bounds, chunk alignment, decoder edge cases |
| Retrieval and vector storage | `vector_db/` | HNSW recall and graph reachability, concurrency, ownership, crash durability |
| Retrieval evaluation | `rag_eval/` | Well-defined denominators and metric conventions |
| Model publishing and artifacts | `model_registry/` | HTTP routing, request limits, artifact access, unpredictable IDs |
| Agent systems | `agents/`, `self_improving_agents/` | Explicit action authority, isolation, recorded outcomes |
| User interfaces and services | `dashboard/`, `portal/`, `marketplace/` | API contracts, access controls, unsafe file exposure |
| Performance experiments | `benchmarks/` | Reproducibility, baseline comparison, profiling methodology |

## Current release blockers

CI runs for multiple changes were observed in a queued state without a completed conclusion. The main branch has also accepted merges without observed passing Go jobs; this must not be interpreted as tested correctness. See Issue #8.

Vector persistence still needs comprehensive checksummed WAL framing, crash fault injection and recovery tests (Issue #7). Data ownership and DB-wide mutex semantics remain unresolved (Issue #11). Persistent `Clear` semantics require a durable transaction or an explicit refusal (Issue #13). HNSW multi-layer and empirical recall validation remains under Issue #5.

## Engineering principles

- Distinguish implemented, tested, reviewed and deployed.
- Prefer evidence from tests executed against an exact commit.
- Make invariant violations explicit instead of silently returning misleading data.
- Keep on-disk compatibility and migration plans visible in PR reviews.
- Use source-backed documentation rather than estimated performance figures.
