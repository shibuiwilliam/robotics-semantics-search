# ADR-0010: RecallRequest, QueryVectorKey and the candidate/log contract

- **Status:** accepted
- **Date:** 2026-11-27
- **Owner task:** P0-17

## Context

The CP-0 review of the first contract set (P0-02..P0-05) found, in `reviewer B`, five blocking gaps (PLAN D-010..D-014). They all sit between recall, reranking and logging, where CLAUDE.md sections 3.2 (steps 2-4), 4.5, 4.6 and invariants 6, 11 and 12 meet:

- **D-010.** `IndexBackend.recall(channel, plan, k)` cannot carry a resolved query vector or SAX tokens, and a backend must not embed text (it would pull providers into L2 and bind the index to a model). Query vectors also collided: `ann_text` can be queried by the text embedding of the query and by an example segment's `text_emb`; `ann_video_*` by a text-to-video vector and by an example video vector.
- **D-011.** Five LTR features (`bm25_caption`, `bm25_entities`, `bm25_sax_force`, `subseq_dtw_force`, `xcorr_peak_force`) could not be computed from `CandidatePayload`, which only held a scalar score per channel and one DTW distance. The payload and log types also lived in L2, so the feature log (L1) could not persist what the reranker saw.
- **D-012.** Providers had no lifecycle (`close`), no usage accounting, so the API guard could not enforce the budget mid-retry, no timeouts, and no query/document role for E5/GTE-style embedders.
- **D-014.** `settings.py` needs the L1 error types, so L1 became `schemas` with `settings` directly above it.

Local-first (CLAUDE.md section 2) is unaffected; the API tier stays an opt-in behind the guard.

## Options considered

**Recall input (D-010)**

1. Keep `recall(channel, plan, k)` and let the backend resolve vectors from the plan: the backend would have to embed `embed_text`, violating the L2 provider/index independence and the "index embeddings never from an API" rule in spirit.
2. Add optional keyword arguments (`vector=`, `sax_tokens=`) to `recall`: invalid combinations are only caught at run time inside each backend, and each backend validates differently.
3. **One validated `RecallRequest` per leg (chosen).** Channel invariants are checked once, in L1, by the model validator.

**Query-vector identity (D-010)**

1. Key by channel name only: cannot represent two vectors for one channel.
2. Free-form strings: typos silently produce a missing feature.
3. **A closed `QueryVectorKey` enum with `VECTOR_KEY_TARGET_FIELD` and `CHANNEL_VECTOR_KEYS` (chosen).** One recall leg per key; `leg_id` is `channel` or `channel:vector_key`.

**Candidate and log types (D-011)**

1. Keep them in L2 and have the feature log import L2: the feature log is an L1 contract and would depend upward.
2. Store computed feature values in the payload: L4 would compute features, breaking invariant 6.
3. **Move `ScoredId`, `TsMatch`, `CandidatePayload`, `CandidateInputs`, `FeedReport` and the log records to L1, carrying only raw measurements (chosen):** `ScoredId.components`, `TsMatch.channel_distances`, `TsMatch.xcorr_peak`. `ltr/features.py` is the only mapper from measurements to feature values.

**Provider accounting (D-012)**

1. Providers return nothing about cost; the guard estimates from prompts: cannot abort mid-retry and is wrong after cache hits.
2. A guard that wraps every provider and counts calls: it cannot see tokens or retries inside `generate_json`.
3. **`Usage` values plus a `UsageSink` the provider calls after every paid call (chosen).** Results also carry the aggregated `Usage`.

## Decision

- **D-010.** `IndexBackend.recall(request: RecallRequest) -> list[ScoredId]`. `RecallRequest` (L1) has one resolved leg: `channel`, `k`, `plan`, and for ANN channels a non-empty `vector` with a `vector_key` from `CHANNEL_VECTOR_KEYS[channel]`, for `sax_ngram` non-empty `sax_tokens`. Backends consume only what the request carries. `QueryVectorKey` is the closed vocabulary of query-vector identities; `QueryContext.query_vectors` is keyed by it. Soft boosts are applied only by the `param_only` channel (score = sum of matched boost weights); every other channel ignores them; fusion is L4's job.
- **D-011.** The payload and log types live in L1. The raw measurements travel by this mechanism: a backend fills `ScoredId.components` (bm25f: the four `BM25F_COMPONENTS` keys `task`, `events`, `caption`, `entities`; sax_ngram: `SAX_COMPONENT_KEY[field]` for each SAX field present; closed vocabulary `COMPONENT_KEYS`); the L4 orchestrator copies it into `CandidatePayload.channel_components[leg_id]`; `ltr/features.py` is the only code that maps it, `TsMatch.channel_distances` and `TsMatch.xcorr_peak` to feature values. `QueryContext.to_log_record` builds the per-query `QueryLogRecord`; `FeatureLog` is written per candidate by L5, and `Reranker.finalize` supplies `rank_displayed`.
- **D-012.** Every `Provider` has `close()` (idempotent; mocks no-op), with `ClosableProviderMixin` for context-manager use. `Usage` (frozen; `zero()`, `+`), `UsageSink.record(usage, *, task)` (may raise `BudgetExceededError`; `api` providers call it after every paid call including retries; `local` and `mock` never), `CaptionResult.usage`, `JudgeVerdict.usage`, and `generate_json` returning `StructuredResult[T]` with usage aggregated over all attempts. `caption`, `judge` and `generate_json` take `timeout_sec`. Embedders take `role="query"|"document"`, return L2-normalised float32 rows (dot equals cosine) and a zero row, never NaN, for empty or degenerate input. `TSEmbedder.spec` (`TSEmbedderSpec`: `window_len`, `sample_rate_hz`, `channels`) tells callers what to resample and window to. `ProviderInfo` gains `task`. Validation that a provider is allowed on a tier lives in `settings.py`, not in these Protocols.
- **D-014.** `settings` is placed directly above `schemas` (it may import only `schemas`); `providers/base.py` may therefore import `Tier` from `robosearch.settings`. The import-linter contracts that express the layer set go in P0-10.

## Consequences

- **Backends are simpler and testable:** no embedding in L2; an invalid request cannot be constructed; the contract-test author can rely on the `recall` docstring (thread safety, exact hard filters, unknown filter field raises `ValueError`, descending score with ties by `segment_id`, at most `k`).
- **`feed` is stricter:** a document whose vector fields or dimensions disagree with the manifest is not indexed and is counted in `n_failed`; `delete` and `delete_episode` are added and idempotent. `IndexBackendFactory` raises `ManifestMismatchError` on open so the manifest check (invariant 12) cannot be forgotten; `check_manifest_compatible` stays for explicit use.
- **Invariant 6 is structural:** L4 and L2 produce only raw measurements; the single mapper to feature values is `ltr/features.py`. The real mechanism is `ScoredId.components` -> `CandidatePayload.channel_components[leg_id]` -> `ltr/features.py`; for example a lexical SAX feature reads the `sax_force` component of the `sax_ngram` leg, and DTW features read `TsMatch.channel_distances` / `xcorr_peak`. (An earlier draft of this ADR claimed that `components` reached features directly from the payload without the per-leg `channel_components` field; that was wrong, because `CandidatePayload` had no such field until R2.)
- **Replayable logs:** `QueryContext.to_log_record` plus `FeatureLog.candidate` (`CandidateInputs`) hold what the reranker saw, so offline training recomputes features from the logs (section 4.6).
- **Cost of the API guard (P0-07) is explicit:** it implements `UsageSink`; a provider that forgets `record` is caught by the guard's own tests, not by these Protocols.
- **Breaking changes for already written code:** `generate_json` now returns `StructuredResult[T]`; `embed_texts` takes a keyword `role`; `recall` takes a `RecallRequest`. No implementation exists yet outside fakes.
- A schema version bump is not required: no stored document changes.

## R2 revision (P0-23, round-2 review B)

- **LegId grammar.** Leg ids are `channel` or `channel:QueryVectorKey`, validated by `parse_leg_id` / `LegId` (ANN channels must carry a key from `CHANNEL_VECTOR_KEYS`). `CandidatePayload.channel_scores`, `channel_ranks` and `channel_components` are keyed by `LegId`. `channel_hit_count` counts DISTINCT channels, not legs (text and example-text ANN legs count once).
- **FeatureLog cross-checks.** `FeatureLog` verifies `has_dtw` against `candidate.ts_match`, `channel_hit_count` against the distinct channels and `rrf_rank_score` against `candidate.rrf_score`. `QueryLogRecord` requires `query_vectors_ref` when `vector_keys` is non-empty, `ranking_profile == plan.ranking_profile`, unique vector keys, a `query_hash` consistent with `query_text`, and typed `param_targets`.
- **Features and flags.** `FEATURE_SPEC` has 36 features including 6 presence flags: the three document-side flags (`has_video_emb`, `has_robot_emb`, `has_dtw`) and three query-side flags (`has_query_text`, `has_param_targets`, `has_example_video`). `FeatureMap` stores features as `FrozenFeatures`, an immutable mapping that pickles correctly.
- **`param_targets`.** Keys come from `PARAM_TARGET_FEATURES` (`object_mass_kg`, `surface_friction`, `robot_model`, `ctrl_mode`, `task_type`; not the dotted field paths), with values typed by the mapped field's kind. `QueryContext` validates them and coerces numbers to float.
- **`QueryContext`.** Immutable after construction: arrays are copied into C-contiguous read-only float32 arrays, the vector mapping into a plain `dict`, and equality is by identity (`eq=False`). There is no separate waveform field: `ts_query_waveform` is a read-only property derived from `plan.ts_query_waveform` (50 Hz rows, `C_CANON` channels), the single source. `to_log_record` accepts `query_text`, derives `query_hash`, and refuses to build a record without `query_vectors_ref` when query vectors exist.
- **Motion query vectors by design.** Motion query vectors (`motion_to_canonical`, `motion_to_robot`) come only from an example segment or an example waveform, and `SearchRequest` forbids giving both at once. That is intentional, so there are no `example_motion_*` keys in `QueryVectorKey`.
- **UsageSink reservation.** `UsageSink` gains `check(task, estimated_cost_usd)`, called BEFORE every paid call and raising `BudgetExceededError` when the reservation would exceed the cap (so in-flight calls cannot overshoot). Providers persist or cache the response BEFORE calling `record`, so a raising `record` never loses a paid answer. The ledger is fed only by the sink; `result.usage` is informational. `Usage` requires `cached => cost_usd == 0`; `Usage.zero()` is `cached=True` so that it is the identity of `+`.
- **Request types.** `CaptionRequest` and `JudgeRequest` use `eq=False` (no ambiguous array `==`), copy frames into read-only uint8 arrays, reject non-uint8 frames and non-finite or negative timestamps; `CaptionResult.text` must be non-empty after strip.
- **Backend contract additions.** ANN `score` is cosine similarity (stored vectors normalised by the backend); a request vector of the wrong length raises `ValueError`; every bm25f and sax_ngram `ScoredId` fills `components`; `feed` concurrent with `recall` is atomic per document; `manifest().segment_count` is advisory and `count()` is exact.
- **Provider contract additions.** Implementations are thread-safe or serialise internally; query-side callers must pass `role="query"` (the default stays `"document"`); `ApiNotAllowedError` is not retryable and is caught before `ProviderUnavailableError`.
- **Reranker contract additions.** Duplicate input ids are an error; `finalize` may never run, so pending state is bounded (cap and TTL); `rank_displayed` is None for candidates removed by NMS/MMR.

## Measurements / evidence

Commands and raw numbers only, copied from the command output.

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| RecallRequest and Protocol revision | protocol tests passing (fakes of every Protocol incl. `close`, `spec`, `role`, `timeout_sec`, `finalize`, `delete*`; RecallRequest-based fake backend; factory manifest check) | 68 passed (R2; 42 at R1) | `uv run --no-sync pytest tests/unit/protocols -q` | 2026-11-27 |
| Usage accounting | `Usage` arithmetic, `cached => cost_usd == 0`, identity of `zero()`; check before and record after every attempt; abort on the 2nd `check` (events `check, record, check`); cache written before a raising `record` | included in the 68 passed | `uv run --no-sync pytest tests/unit/protocols/test_protocols.py -q` | 2026-11-27 |
| QueryContext | read-only copies, key and `param_targets` validation, NaN vector, waveform property and width, `to_log_record` rules; request-type eq, hash and read-only frames; duplicate reranker ids | included in the 68 passed | `uv run --no-sync pytest tests/unit/protocols/test_types.py -q` | 2026-11-27 |
| Layering | `index/base.py` imports only `schemas`; `providers/base.py` only `schemas` and `settings`; `search/ranker.py` only `schemas` and `index` | included in the 68 passed | `uv run --no-sync pytest tests/unit/protocols/test_layering.py -q` | 2026-11-27 |
| Type safety | pyright strict on the protocol modules and tests | 0 errors | `uv run --no-sync pyright src/robosearch/providers/base.py src/robosearch/index/base.py src/robosearch/search/ranker.py tests/unit/protocols` | 2026-11-27 |

## Follow-ups

- [ ] API guard implements `UsageSink.check` / `record` and the cache (P0-07).
- [ ] Settings validation of provider against tier (P0-16).
- [ ] Import-linter contracts for the layer set including `settings` above `schemas` (P0-10).
- [ ] Backend contract tests rely on the `IndexBackend.recall` docstring (P2-).
- [ ] `ltr/features.py` is the only mapper from `components`, `channel_distances` and `xcorr_peak` to feature values (P3-).

## Related

- Tasks: P0-15, P0-16, P0-17, P0-07, P0-10
- Spec sections: CLAUDE.md 2.2, 3.2, 4.5, 4.6; invariants 6, 11, 12; PLAN D-010, D-011, D-012, D-014
- Other ADRs: ADR-0001 (Reranker injection)

## R3 addendum (2026-11-27): normative feature-input definitions

Round-3 review found six features whose inputs were reachable but not uniquely defined. Decided (also in CLAUDE.md section 4.6):

- `has_query_text` is true iff `QueryVectorKey.text_to_text_emb` is present in `QueryContext.query_vectors`. `cos_text_caption` uses only that key; the example text embedding is intentionally not a feature.
- `has_example_video` is true iff any `example_video_to_video_*` key is present; `cos_video_video_wrist` uses the wrist key and is 0.0 when absent. An unrendered example segment therefore has the flag at 0.
- `subseq_dtw_force` and `xcorr_peak_force` read `total_normal_force_n` only.
- With no `event_query` in the plan: `event_jaccard` = 0.0, `event_order_match` = 0.0, `event_levenshtein_norm` = 1.0 (normalized distance, maximally dissimilar). These are not presence-flag features, so non-zero defaults are allowed.

`ltr/features.py` stays the only mapper from raw measurements to feature values (invariant 6); the features test in P3-02 must cover each rule above.


## Addendum (2026-11-28, P2-11 / P2-S1): backend contract ambiguities settled

The independent author of the backend contract suite (`tests/integration/test_backend_contract.py`, tags `AMBIGUITY A1`..`A14`) found places where this ADR and the `IndexBackend` docstrings were silent, and the index spike (ADR-0002) had to fix the same semantics to build a backend. The rules below are NORMATIVE for every backend (local, Vespa). None changes a field or a type; they refine the R2 text where noted. A14 (Japanese tokenization) stays implementation-specific and is not covered by the suite.

**Event phrase**

- **A1. `EventQuery.max_gap` is per gap.** It is the maximum number of intervening tokens between each ADJACENT pair of matched tokens (not a Lucene-style total budget). The `event_phrase` score is `1 / (1 + minimum total gap)` over all valid matches of the document (the best match), so an adjacent phrase scores 1.0. Rationale: ADR-0002 measured that tantivy's slop is a total budget in which a transposition costs 2, which is not order-preserving.
- **A2. `ordered=False`.** The tokens may match in any order; the positions are distinct and, sorted by position, every adjacent pair obeys the per-gap bound; the permutation with the minimum total gap scores. `ordered=True` requires the positions to increase in query order. Rationale: one definition for both modes, the same DP.

**Which documents a channel returns**

- **A3 and A4. Result membership.** Lexical channels (`bm25f`, `event_phrase`, `sax_ngram`) return ONLY documents with a positive match (at least one query term or token sequence present in a mapped field). ANN channels return the top `k` of ALL filter-passing documents that have the vector (documents with a null vector are never returned). `param_only` returns the filter-passing documents ranked by `(soft-boost score descending, segment_id ascending)` including zero-score documents (score 0.0, so ordered by id when there are no boosts). Rationale: a lexical score of zero carries no evidence; `param_only` is the only channel that can serve a pure-filter query.

**Lexical scoring**

- **A5. `bm25f` mapping and scores.** Fields: `task` = `params.task_type`; `events` = `event_sequence_tokens`; `caption` = `auto_caption_en` plus `auto_caption_ja`; `entities` = `mjcf_entities`. A multi-term query is an OR (BM25 sums over terms); each backend documents its analyzer (tokenization, case folding, stemming). `components` are RAW, unboosted per-field scores keyed by the frozen vocabulary `BM25F_COMPONENTS` (all four keys present, 0.0 for a field that did not match); `score` is the boosted sum `sum(boost_f * components[f])`. Rationale: invariant 6 needs raw measurements in the log; boosts are configuration.
- **A6. `FLAT_0` is an ordinary SAX term.** A `FLAT_0` query matches the documents whose field holds `FLAT_0`; many documents tie and ties break by `segment_id`. The router should avoid emitting `FLAT_0` unless the user asked for flat signals.
- **A7. `sax_ngram` score.** The sum over the four SAX fields present in the request of that field's BM25 over the query 3-grams (field boost 1). `components` are the raw per-field scores under `SAX_COMPONENT_KEY[field]` (0.0 where that field did not match); fields absent from the request have no key.
- **A10. Filters do not change BM25 statistics.** Document frequencies and average field lengths are collection statistics of the whole index, independent of the request's hard filters: the same document has the same score with and without a filter. Rationale: scores must not depend on who else is filtered out (measured on the spike prototype: 3,780 of 3,780 scores identical).

**Vectors**

- **A8. `fetch` returns vectors as stored.** Float16 as fed, never re-normalised. Embedders L2-normalise before feeding (provider contract). Backends compute cosine as if the stored vectors were normalised and guard zero norms (score 0.0, never NaN). This REFINES the R2 sentence "stored vectors normalised by the backend": the score semantics are unchanged, only the stored representation is pinned.
- **A13. Unresolved ANN vector.** A request whose ANN `vector` is missing (the validator bypassed with `model_construct`) raises `ValueError`; a backend never embeds `embed_text` itself. A vector whose length differs from the manifest dims also raises `ValueError` (R2).

**Feed, upsert, open**

- **A9. A rejected upsert changes nothing.** A document rejected by `feed` (wrong dims, undeclared vector field) leaves the previously indexed document with the same id untouched and is counted in `FeedReport.n_failed`.
- **A11. Duplicate ids inside one `feed` batch: the last one wins** (one document remains).
- **A12. `create=True` on an existing index opens it** and never wipes it; an incompatible manifest raises `ManifestMismatchError` with either `create` value.

**Also recorded**

- `RangeFilter` bounds `gte` and `lte` are inclusive only. An exclusive bound is expressed by the router with `math.nextafter`.
- An unknown filter field raises `ValueError` at the backend, on every channel, even though `RangeFilter` rejects it at construction (a caller can bypass the validator).
- A document with a vector field the manifest does not declare is rejected (counted in `n_failed`); a manifest `dtype` difference is a manifest mismatch.
- `feed` is atomic per document: a concurrent `recall` sees either the old or the new version of a replaced document, never neither (ADR-0002 decision 6).

Note on the suite: the conservative readings asserted by the suite are all consistent with these rules (it asserts less than they require in A3 for zero-score `param_only` rows with boosts, A5 raw-vs-boosted, A7 score equality, A10 scores, A11 which duplicate wins, A13 `TypeError` alternative); no suite assertion has to change.


## Addendum 2026-11-29 (Phase 3: query-by-example, default filters, candidate filter)

Phase 3 added four things to the L4 contract that this ADR describes (`QueryContext`, the orchestrator entry points, hard filters, the DTW hook). None changes a field of `RecallRequest`, `ScoredId`, `CandidatePayload`, `FeatureLog` or `FEATURE_SPEC`, so no schema-version bump and no re-index follow. The rules below are normative for the orchestrator and for its callers (L5 harness, L6 API). Decisions: D-026 (DTW latency), D-027 (example-query acceptance), D-030 and D-032 (default filters), `docs/plans/decisions.md`; backlog B-25 and B-27.

**`QueryContext.query_text`** (`search/ranker.py`). `QueryContext` gains an optional `query_text: str | None = None`: the natural-language text the query was built from (`None` for example and parameter-only queries). The orchestrator fills it, `QueryContext.to_log_record` uses it when no explicit `query_text` argument is given, and `LTRReranker` logs it, so that a `QueryLogRecord` carries the `query_hash` that Tier 2 judge labels join on (ADR-0011: judgments are keyed by `(query_hash, segment_id)`). Nothing else about the context changes (still immutable, identity equality, the waveform still derived from `plan.ts_query_waveform`).

**`SearchOrchestrator.search_by_example(ExampleQuery)`** (`search/orchestrator.py`, `search/query_by_example.py`; P3-11).

- `ExampleQuery` names the example by a stored **segment** (`segment_id`), a raw **waveform** `(T, 16)` of canonical channels at 50 Hz, and/or a video **clip** `(N, H, W, 3)` uint8 (`camera` = `wrist | third | both`); at least one is required (`ValueError` otherwise, also for non-finite or out-of-limit input; limits come from the `query` block of `dtw.yaml` and `query_by_example` in `profiles.yaml`). A waveform given with a segment overrides the segment's own slice for DTW and its embedding overrides the stored `motion_to_canonical`; a clip overrides the stored video vector of its camera. A modality the example lacks (an unrendered segment, no robot embedding) skips its legs and says why in the response's `legs`; it never raises.
- The example's STORED vectors become example-keyed query vectors (the `example_*` keys of `QueryVectorKey`, plus `motion_to_*` which only an example or waveform can supply, R2), its parameters become the `param_only` soft boosts and the `param_targets`, and its own `canonical_50hz` slice becomes the DTW query waveform (`use_segment_waveform=False` keeps it vector-only; that is what `similar_to_segment` does).
- Profile: `query_by_example.default_profile` is `sensor_anomaly_debug` for a segment or waveform example, `visual_profile` is `scene_discovery` for a clip alone.
- `include_example` (default `true`, `query_by_example.include_example`): the example's own segment is an ordinary candidate, so "find this again" is a meaningful self-match; NMS still applies (invariant 7) and drops the example only when a higher-ranked kept segment of its episode overlaps it above the IoU threshold. `similar_to_segment` always excludes the example.
- **Tie order.** `order_score_ties(ordered, scores)` reorders only runs of EXACTLY equal reranker scores: the segment whose own interval has the highest IoU with its DTW match interval first, then `segment_id`; a candidate without `ts_match` counts as IoU 0. Distinct scores are never touched, and the logged `rank_pre_postprocess` stays the reranker's own order (the tie order only feeds NMS, MMR and top-K). Rationale: a DTW query cut from the example gives every same-episode neighbour whose padded window contains it the same distance (0) and the same matched interval.
- **`query_by_example.rrf_weights.param_only: 0.25`** in `configs/search/profiles.yaml` (applies to example queries only; `similar_to_segment` keeps its own weights; `{}` per call means the profile's weights alone). Why: the example's parameters give hundreds of segments the same top `param_only` score and the leg's `k` cut is in `segment_id` order, so at weight 1.0 that leg outvoted the exact self-match of the text and motion legs. Measured on the real `bench-medium` index with 200 seeded examples: 3 of 200 self-matches missed rank 1 at weight 1.0, 0 of 200 at 0.25 (D-027, `tests/integration/test_example_real_lake.py`). The real fix, a tie-aware cut in the leg or the backend, is backlog B-27 (the A3/A4 membership rule above still holds: `param_only` ranks by `(score descending, segment_id ascending)`).
- Acceptance as interpreted in D-027: self-match rank 1 in 200 of 200 examples and DTW distance 0 for the 191 examples with a usable slice (the other 9 have no usable slice; B-27 notes that 4.9% of segments are shorter than 0.2 s, `min_len_samples: 10`); family = `(robot_model, task_type)` with at least 8 of the top-10 in the family for 87 % of examples (mean fraction 0.926). The strict failure-mode family reading (mean 0.64) is an `xfail`, left to the profile LTR.

**Per-call `candidate_filter` and `SearchResponse.n_fused_before_filter`** (P3-12b). `search`, `similar_to_segment` and `ExampleQuery` accept `candidate_filter: Callable[[str], bool] | None` (`segment_id -> keep`).

- It is applied to the fused RRF top-N **right after fusion and before hydration, DTW and reranking**, with **no back-fill**: RRF scores and ranks are not recomputed, the order of the kept hits is unchanged, and a filter that raises propagates (a caller error). It must be thread-safe.
- `SearchResponse.n_fused` counts the fused hits that entered hydration (after the filter); `n_fused_before_filter` counts the fused top-N before it (equal to `n_fused` when no filter is given, the default `-1` is normalised in `__post_init__`); a note records how many hits the filter dropped.
- Purpose: the evaluation harness (ADR-0009 D1) restricts pools to held-out episodes before DTW, reranking and post-processing, because MMR depends on the list and dropping after it would leave holes. It is a harness and test hook, not a user-facing filter (user filters are hard filters in the plan, exact in the backend).

**Per-profile `default_filters`** (`configs/search/profiles.yaml`, `search/_orchestrator/defaults.py`; P3-17, D-030).

- Each profile (and `defaults`) may list hard filters, each `{field, gte|lte|eq|in}` exactly like a plan filter and validated against the filterable fields (at most one per field). The orchestrator merges them into the plan's `hard_filters` once per query in the shared internal path, so **every entry path** (`search`, `similar_to_segment`, `search_by_example`) gets them and the recall legs, the event gate, the reranker context (`ctx.plan`) and the response plan all see them like user filters. The note `default_filters applied: [...]` (and `default_filters overridden by the query: [...]`) goes into the response.
- **Same-field user filter wins:** a default is skipped when the plan already filters on that field. An API client can therefore override a default by filtering the same field (P3-17 verification note).
- **`filter_only` semantics.** Whether a signal-less query may be served by `param_only` alone (`build_legs(filter_only=...)`) is decided on the filters of the QUERY before the defaults are merged. A profile's `default_filters` never turn a query with no signal into an id-ordered filter listing.
- Current content: only `training_data_mining` has defaults: `params.task_success == true` and `params.physics_stability_score >= 0.8`, the complement of the corrupted-rollout definition of ADR-0009 D3 (`failure_mode == divergence` or stability below 0.8; a diverged rollout is never a success). Other profiles: empty.
- **Consequence for the target `corrupted 0%`.** It is met by the serving filter, by construction (hard filters are exact on every backend), not by the ranking model. ADR-0009 D3 already noted that the target is met by construction for any model that learns `task_success`; with the filter it no longer measures the model at all, and the Phase 3 report must say so (D-032). The `task_success_flag` and `physics_stability_score` features are constant on the filtered pool, which is why the mining ablation mask was extended with item-static proxies (D-032).

**DTW hook contract as implemented** (`search/dtw_reranker.py`, `search/_dtw/`, `configs/search/dtw.yaml`; P3-01).

- `DtwAttach = Callable[[QueryContext, Sequence[CandidatePayload]], Mapping[str, TsMatch | None]]`, built by `make_dtw_attach(config=None, workers=None)` (a `DtwReranker`). The orchestrator calls it once per query, only when the plan carries a waveform, on the best `dtw_top_n` (300) fused candidates; a candidate that is absent from the result or mapped to `None` keeps `ts_match = None` (unreadable episode, empty window, no match: counted in `DtwReranker.last_report`, never fails the batch). The hook returns only raw measurements: `TsMatch.match_start_sec/match_end_sec` (seconds taken from the STORED `time` labels of the 50 Hz samples, invariant 2; the end is the last matched sample's label plus one 50 Hz period), `channel_distances` (per active channel, mean clipped cost along the optimal path, in scale units) and `xcorr_peak` (`{total_normal_force_n: peak}`, key absent when undefined). `ltr/features.py` stays the only mapper (invariant 6).
- **Window.** For a candidate the slice read is `canonical_50hz` over the segment interval +- `window.pad_sec` (0.5 s), extended symmetrically to at least `min_query_ratio` (1.15) times the query duration, capped at `max_window_sec` (5.0 s) and clipped to the episode. Query limits: `min_len_samples` 10 (shorter: no match), `max_len_sec` 4.0 (longer: no match).
- **Normalization and band** (documented in `search/_dtw/__init__.py`). No z-normalization: `feature = canonical_50hz / scale_c` with fixed per-channel scales from `dtw.yaml` (force 20 N, tangential force 8 N, slip 0.05 m/s, torque ratio 0.3, `ee_lin_vel_norm` 0.15 m/s); the per-sample per-channel difference is truncated at `cost_clip` (4.0 scales); weights per channel sum the cost; a channel the query leaves at about 0 everywhere is dropped. Free start and end (`D[0,:] = 0`, minimum over the last row). Sakoe-Chiba radius `r = floor(band_ratio * M)` with `band_ratio` 0.15 and `M` the query length in samples, applied around the path's OWN start diagonal (`|(j - s) - i| <= r` for a path that starts at series column `s`). The distance is the best path cost divided by `M` (mean cost per query sample in scale units, lower is better). A flat query (no active channel varies) gives no match.
- **Cache and prewarm (D-026).** The hook keeps an in-memory LRU of whole-episode `canonical_50hz` arrays keyed by episode URI (`cache.max_mb` 256, episodes longer than 20,000 samples are read per window and never cached; a rewritten episode under the same URI is only seen after `clear_cache()`, B-25). `DtwReranker.prewarm(uris)` loads the episodes of the opened index; the L6 server calls it at startup (about 38 KB per episode, 77 MB for the 2,000 episodes of `bench-medium`), so **the DTW latency gate is measured on the serving path, warm**, and the cold-read number is reported next to it. Evidence in D-026: 200 candidates from 100 episodes take 41 ms median warm with 8 workers (122 ms single-thread compute) and 577 to 956 ms cold (about 5 Zarr I/O-loop hops per episode), so the 250 ms budget of ADR-0009 holds warm and not cold. The final harness run (`p3-eval-a56a100d9d42`, not a valid latency run because the host load average was 6 to 8) recorded DTW p95 101 ms warm and 309 ms cold. A consolidated 50 Hz sidecar for cold starts is backlog B-25; the deviation is reported to the user at G3.

Files forced on other owners by this addendum (all already implemented in Phase 3; listed for the coupling record): `search/ranker.py`, `search/orchestrator.py`, `search/query_by_example.py`, `search/_orchestrator/{config,defaults,legs}.py`, `search/dtw_reranker.py`, `search/_dtw/*`, `configs/search/{profiles,dtw}.yaml` (dev-search); `ltr/ranker.py` (logs `query_text`), `ltr/_eval` (uses `candidate_filter`, reads `default_filters`, prewarmed DTW for latency) (dev-ltr); `api/config.py`, `api/state.py` (wires the DTW hook and prewarm), `api/routes_search.py` (example route) (dev-api).
