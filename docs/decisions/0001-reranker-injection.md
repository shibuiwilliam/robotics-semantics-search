# ADR-0001: Reranker injection (L4 defines the Protocol, L5 implements, L6 wires)

- **Status:** accepted
- **Date:** 2026-11-27
- **Owner task:** P0-04

## Context

CLAUDE.md section 3.1 makes the layers a strict top-down DAG: L6 `api/` > L5 `ltr/` > L4 `search/` > L3 `pipeline/` > L2 infrastructure > L1 `schemas/`. Invariant 8 forbids upward imports and the `import-linter` contract (P0-10) enforces it.

The original read path (section 3.2 step 4) had the L4 orchestrator (`search/orchestrator.py`) call `ltr/features.py` and the LightGBM scorer, which live in L5. That is an upward import (PLAN decision D-001). At the same time invariant 6 (zero training-serving skew) requires that exactly one module, `ltr/features.py`, computes LTR features, and that serving logs them. So the orchestrator must obtain scores from L5 code without importing it, and the L5 code needs inputs (query vectors, DTW results, per-channel ranks) that only L4 produces.

Local-first (section 2) is unaffected: this is a pure code-structure decision.

## Options considered

1. **Move the orchestrator to L5.** Removes the upward import, but L5 would then own recall orchestration, RRF, hydration, NMS and MMR. That blurs L5 (feature/training code, also used offline) with online query orchestration and drags `search/` internals upward.
2. **Put the feature code in L2.** Features would sit beside `providers/` and `index/`, but they depend on `ParsedSearchPlan`, `CandidatePayload` and the retrieval semantics of section 4.6, and L2 siblings would need to see L4 data. It also splits LTR (features, labels, training, logging) across two layers.
3. **Inject through a Protocol (chosen).** L4 declares `Reranker` in `search/ranker.py`; L5 implements it in `ltr/ranker.py`; L6 constructs the implementation and passes it to the orchestrator. Dependencies point downward only (L5 imports L4 for the Protocol and payload types; L6 imports both).
4. **Callback / registry.** A global registry that L5 populates at import time. Works, but it is implicit global state, untyped at the call site, and depends on import order; it is hard to test and easy to leave unwired.

## Decision

Define the `Reranker` Protocol (`rerank(ctx: QueryContext, candidates) -> list[RerankedCandidate]`) in L4 `search/ranker.py`, together with `QueryContext`, `RerankedCandidate` and a default `IdentityReranker` (RRF order). The L5 `ltr/ranker.py` implements it, and L6 `api/` wires the chosen implementation into the L4 orchestrator by constructor injection. The candidate type `CandidatePayload` lives in L1 `robosearch.schemas` (it was first placed in L2 `index/base.py`; ADR-0010 moved it so the feature log can persist what the reranker saw), so L4, L5 and the L1 log records all import it downward. `robosearch.index.base` re-exports it.

## Consequences

- **L4 never imports L5.** `search/ranker.py` imports only `robosearch.schemas` and `robosearch.index.base`. The import-linter contract is added in P0-10; until then AST tests in `tests/unit/protocols/` enforce it for the three new modules.
- **DTW is attached before reranking.** The L4 orchestrator runs `search/dtw_reranker.py` and stores the result in `CandidatePayload.ts_match` before calling `rerank`. L5 reads it from the payload; `has_dtw` is derived from `ts_match is not None`. L5 never calls DTW or Zarr.
- **Presence flags are derived, not stored.** `has_video_emb`, `has_robot_emb`, `has_dtw` and `channel_hit_count` are properties computed from the payload data (PLAN D-004), so they cannot disagree with it.
- **Query vectors travel in `QueryContext`.** The exact float32 query vectors used for recall are handed to the reranker, so L5 can log them with the features (`query_vectors_ref`) and dense features are never recomputed from a re-encoded query (section 4.6).
- **Feature computation and logging belong to the implementation.** The Protocol returns scores (and optionally the feature dict); `ltr/ranker.py` owns calling `ltr/features.py` and `ltr/feature_logger.py`. NMS and MMR run afterwards in L4 `search/postprocess.py`, so they act on reranked scores for every implementation.
- **Phase 2 ships with `IdentityReranker`** (RRF baseline). The LTR reranker (P3-09) is a drop-in.
- **Vespa-native ranking (Phase 5) is just another implementation.** A reranker or backend that delegates scoring to Vespa second-phase/global-phase satisfies the same Protocol; the Python implementation stays the reference with the `atol=1e-6` parity test (section 4.5).
- **Cost:** the orchestrator has one extra constructor parameter, and wiring lives in L6; a forgotten wiring would silently fall back to the identity default, so L6 tests must assert the injected type.

## Measurements / evidence

Commands and raw numbers only, copied from the command output.

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| Protocol injection | protocol tests passing (fakes of every Protocol satisfy `isinstance`; `IdentityReranker` order and tie-break; derived presence flags; validation rejections; manifest mismatch) | 28 passed (first revision; 68 after R2, see ADR-0010) | `uv run --no-sync pytest tests/unit/protocols -q` | 2026-11-27 |
| Protocol injection | AST layering: `search/ranker.py` imports nothing from `ltr`, `api`, `pipeline`; `index/base.py` and `providers/base.py` import nothing from `pipeline`, `search`, `ltr`, `api`; `providers/base.py` does not import `index` | included in the run above | `uv run --no-sync pytest tests/unit/protocols/test_layering.py -q` | 2026-11-27 |
| Protocol injection | pyright strict on the new modules and tests | 0 errors | `uv run --no-sync pyright src/robosearch/providers/base.py src/robosearch/index/base.py src/robosearch/search/ranker.py tests/unit/protocols` | 2026-11-27 |

## Follow-ups

- [ ] Add the import-linter contract that makes `search` independent of `ltr` and `api` (P0-10).
- [ ] Orchestrator takes a `Reranker` by constructor injection, default `IdentityReranker` (P2-15).
- [ ] `ltr/ranker.py` implements `Reranker` and logs `query_vectors` (P3-09).
- [ ] L6 wiring test asserts the injected reranker type (P2-/P3- API tasks).

## Related

- Tasks: P0-04, P0-10, P2-15, P3-09
- Spec sections: CLAUDE.md 3.1, 3.2 (step 4), 4.5, 4.6; invariants 6 and 8; PLAN decision D-001, D-004
- Other ADRs: none

## Addendum 2026-11-27 (P0-17)

The contract revision after the CP-0 review (ADR-0010) refines this decision without changing it:

- **`finalize` hook.** `Reranker` gains `finalize(ctx, displayed_ids)`, called once per query by the orchestrator AFTER NMS/MMR with the final displayed order, so the L5 implementation can write `rank_displayed` (IPW uses the displayed rank). The logged `rank_pre_postprocess` is the position in the output of `rerank`. `IdentityReranker.finalize` is a no-op.
- **DTW attached by L4.** Unchanged and now explicit in the data: L4 sets `CandidatePayload.ts_match`, whose raw `channel_distances` and `xcorr_peak` carry what the DTW features need. L5 never calls DTW or Zarr.
- **Features have a sole mapper.** `ltr/features.py` is the only place raw measurements (`ScoredId.components`, `TsMatch.channel_distances`, `TsMatch.xcorr_peak`) become feature values (invariant 6). L4 and L2 produce measurements only.
- `QueryContext` is keyed by `QueryVectorKey`, carries `param_targets` and `example_segment_id`, and builds the `QueryLogRecord` (`to_log_record`). `RerankedCandidate` gains `model_version`. The payload and log value types moved to L1 (`robosearch.schemas`) and `robosearch.index.base` re-exports them.

## Addendum 2026-11-27 (P0-23, R2)

- `Reranker.rerank` rejects duplicate candidate ids in its input (`ValueError`; enforced by `IdentityReranker`). `RerankedCandidate.score` must be finite.
- `finalize` may never be called (crash, cancelled request): implementations must keep pending per-query state bounded (size cap and TTL). Candidates removed by NMS/MMR get `rank_displayed = None`.
- `QueryContext` is immutable after construction (read-only float32 copies, plain dict copies, identity equality), and its `ts_query_waveform` is a read-only property derived from `plan.ts_query_waveform`, the single source. Details in ADR-0010.
