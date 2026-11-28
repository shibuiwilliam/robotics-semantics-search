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

