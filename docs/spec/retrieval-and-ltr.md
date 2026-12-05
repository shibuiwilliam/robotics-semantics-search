# Providers, index backends, retrieval and LTR (§4.5, §4.6)

Part of the RoboSearch specification: [CLAUDE.md](../../CLAUDE.md) is the entry point and [README.md](README.md) maps every section. Section numbers are those of CLAUDE.md, so a reference such as "CLAUDE.md §4.6" resolves to the same number here; numbers that are not in this file (for example §8) refer to CLAUDE.md or to another spec file.

### 4.5 Providers & index backends

**Providers (`providers/`, L2).** Protocols: `TextEmbedder`, `ImageTextEmbedder`, `TSEmbedder`, `Captioner`, `StructuredLLM`, `Judge`. Implementations: `mock` (hash-seeded deterministic), `hf_local` (transformers / sentence-transformers on MPS/CPU), `mlx_local` (`mlx-lm`/`mlx-vlm`, darwin only), `ollama` (local HTTP; user runs `ollama serve`), `openai_api`, `gemini_api` (behind the API guard of §2.2). Selection is by task in `configs/providers.yaml`:

```yaml
text_embed:  {tier: local, provider: hf_local, model: <hf id>, revision: <sha>, dims: 1024}
video_embed: {tier: local, provider: hf_local, model: <siglip2 id>, revision: <sha>}
ts_embed:    {tier: local, provider: hf_local, model: robosearch-ts-cnn, revision: <ckpt hash>}
captioner:   {tier: local, provider: mlx_local, model: <vlm id>, revision: <sha>}
router_llm:  {tier: local, provider: ollama,   model: <llm id>}
judge:       {tier: api,   provider: gemini_api, model: <id>, budget_usd: 5}   # opt-in
```
`settings.load_providers_config` validates each entry: the provider must belong to its tier (`mock`: mock; `local`: hf_local/mlx_local/ollama; `api`: openai_api/gemini_api — so a config can never route paid calls around the API guard), the index-embedding tasks can never be `api` and need a pinned sha-like `revision` when local, and an optional `router_llm_fallback` entry may be `api` (the primary `router_llm` may not). Provider contract (`providers/base.py`): every provider has `close()`; API providers report `Usage` through an injected `UsageSink` after **every** paid call (including retries) so the guard can abort mid-retry; `generate_json`/`caption`/`judge` take `timeout_sec`; `embed_texts(..., role="query"|"document")` returns L2-normalised float32 rows (zero rows, never NaN, for degenerate input).

Model ids/revisions are **config, not code**. Candidate families: 7B-class 4-bit VLMs (Qwen-VL class) for captions; Qwen/Gemma-class instruct models for routing. The exact choices are settled by a small **bake-off at Phase 2** on a labeled sample and recorded in `docs/decisions/`. Downloads over ~2 GB require user approval (§11). Tests run with `HF_HUB_OFFLINE=1`.

**Index manifest.** `pipeline/indexer.py` writes `data/index/<name>/index_manifest.json`: schema version, `FEATURE_SPEC` hash, and for each vector field the provider `model@revision`, `dims`, dtype. `IndexBackend` and the query path **refuse to run on a mismatch** (never mix embedding spaces). Changing an embedder ⇒ full re-embed + re-index from the lake.

**`IndexBackend` protocol (`index/base.py`; contract details in ADR-0010)**: `feed(docs)` (upsert; durable and visible on return; docs whose vector dims disagree with the manifest are rejected and counted), `recall(request: RecallRequest) -> list[ScoredId]` (**one resolved leg per call**: the orchestrator resolves query vectors keyed by `QueryVectorKey` and SAX tokens beforehand; backends never embed text; thread-safe; hard filters exact, unknown filter field raises; sorted by score then `segment_id`; `ScoredId.components` carries raw per-field scores; soft boosts only in `param_only`), `fetch(ids) -> list[SegmentDocument]` (L4 builds the `CandidatePayload`: recall scores/ranks, RRF score, DTW match with raw per-channel measurements), `delete(ids)`, `delete_episode(id)`, `manifest()`, `count()`, `close()`; opened through an `IndexBackendFactory` that verifies the manifest. Both backends must pass the same **backend contract tests** (`tests/integration/test_backend_contract.py`): exact hard filters, phrase/slop event ordering, SAX n-gram match, ANN recall vs. exact brute force, NMS-compatible ids.

- **`LocalIndexBackend` (default).** Metadata and token columns in DuckDB over Parquet; BM25F + phrase-with-slop via `tantivy` (field boosts task > events > caption); vectors held in memory with **exact** matmul (NumPy / torch-MPS) — at ≤ ~1 M segments this is fast enough and doubles as ANN ground truth; optional `hnswlib` for larger corpora. Hard filters produce an exact id set first. At the start of Phase 2 run a 1-day **capability spike** (phrase+slop, filtered recall, JA tokenization, memory footprint); if `tantivy` or this combination falls short, swap the component (e.g., LanceDB, DuckDB FTS/VSS) without changing the protocol.
- **`VespaIndexBackend` (optional, Phase 5).** Same protocol via `pyvespa`; schemas in `vespa_app/`. May additionally execute LightGBM natively in `second-phase`/`global-phase`; the Python path stays the reference and a parity test pins them to `atol=1e-6`.

### 4.6 Retrieval & LTR

**Three-layer time-series search**
- **A. Symbolic recall:** order-preserving phrase/slop queries over `event_sequence_tokens` (e.g., `"力覚スパイク直後に滑った"` → `near("FORCE_SPIKE_Z","TANGENTIAL_SLIP",2)`) and SAX 3-gram BM25 over `sax_tokens_*`.
- **B. Waveform vector recall:** ANN over `motion_sensor_emb_canonical` (and `_robot` within the same embodiment).
- **C. Exact Subsequence DTW** (`dtw_reranker.py`) on the top 200–300 candidates: read `canonical_50hz` slices concurrently; `@numba.njit(cache=True)`; free start/end (`D[0,:]=0`, `min(D[M,:])`); Sakoe-Chiba band `band_ratio=0.15`; output normalized distance + `[match_start_sec, match_end_sec]`; empty/zero-variance slices are guarded.

**Post-processing:** per-episode Temporal IoU NMS (`iou_threshold=0.3`) is mandatory; MMR `λ·score − (1−λ)·max sim(d,d')` when `mmr_lambda < 1.0` (e.g., 0.6 for `training_data_mining`), with `sim` mixing parameter proximity and visual/motion cosine.

**Features** (`ltr/features.py`, single source of truth; every feature in `FEATURE_SPEC`; pure `(QueryContext, CandidatePayload) -> dict[str,float]`, where `QueryContext` carries the plan, keyed query vectors, param targets and example id):
- Lexical/symbolic: `bm25_caption, bm25_entities, bm25_sax_force, event_jaccard, event_levenshtein_norm, event_order_match`.
- Dense: `cos_text_caption, cos_text_video_wrist, cos_text_video_third, cos_video_video_wrist, cos_motion_canonical, cos_motion_robot`.
- Exact TS: `subseq_dtw_canonical, subseq_dtw_force, xcorr_peak_force, duration_ratio`.
- Parameter proximity: `delta_mass_abs, delta_friction_abs, robot_model_exact, ctrl_mode_exact, task_type_exact`.
- Item quality: `task_success_flag, physics_stability_score, sensor_snr_db, anomaly_score, torque_sat_ratio, segment_entropy`.
- Cross-modality: `abs(cos_text_video_third - cos_motion_canonical)`, `rrf_rank_score`, `channel_hit_count`.
- **Normative feature-input definitions** (`ltr/features.py` is the only mapper; ADR-0010 R3): `has_query_text` = `QueryVectorKey.text_to_text_emb in ctx.query_vectors` (the request carries natural-language text); `cos_text_caption` uses **only** `text_to_text_emb` (an example segment's text embedding drives recall legs but is deliberately not a feature — example similarity is covered by `cos_video_video_wrist` and `cos_motion_*`); `has_example_video` = any `example_video_to_video_*` key present (an unrendered example segment has an id but no video embedding, so the flag is 0); `cos_video_video_wrist` uses the wrist key; `subseq_dtw_force` and `xcorr_peak_force` read `total_normal_force_n` only (canonical channel 9); `duration_ratio` = matched duration over `len(plan.ts_query_waveform)/50` s; the three `event_*` features compare `plan.event_query` with `segment.event_sequence_tokens` and, when the plan has no event query, `event_jaccard` and `event_order_match` are 0.0 and `event_levenshtein_norm` (a normalized distance in [0,1]) is 1.0; `channel_hit_count` counts distinct channels; `rrf_rank_score` = `CandidatePayload.rrf_score`.
- **Missing modalities** (e.g., unrendered segments have no video vectors): features stay finite (default `0.0`) and presence flags `has_video_emb`, `has_robot_emb`, `has_dtw` are part of `FEATURE_SPEC`; NaN never reaches the model.
- Query-side vectors travel in `QueryContext.query_vectors` keyed by the frozen `QueryVectorKey` vocabulary (`text_to_text_emb`, `example_text_to_text_emb`, `text_to_video_wrist`, `text_to_video_third`, `example_video_to_video_wrist`, `example_video_to_video_third`, `motion_to_canonical`, `motion_to_robot`), so a text-derived and an example-derived vector for the same field never collide; `param_targets` and `example_segment_id` supply the targets of the parameter-proximity features. Retrieval layers expose only **raw measurements** (`ScoredId.components`, `TsMatch.channel_distances/xcorr_peak`); `ltr/features.py` is the only place that maps them to feature values. Logging is replayable: a `QueryLogRecord` per query plus a `FeatureLog` per candidate (`rank_pre_postprocess` from `Reranker.rerank`, `rank_displayed` written via `Reranker.finalize` after NMS/MMR — IPW uses the displayed rank).
- Dense features are computed from **stored** document vectors and the **logged** query vector (the query vector is persisted with the feature log), never re-encoded offline. Device numerics (MPS vs CPU) therefore cannot cause skew.

**Training & export:** one LightGBM per profile (`lambdarank` or `rank_xendcg`, `ndcg_eval_at=[5,10]`); split with GroupKFold by `episode_id` and `query_id` (no episode leaks across splits); model artifacts in MLflow (local store) and, if the Vespa backend is active, exported JSON to `vespa_app/models/<profile>.json`.

**Labels (`labeler.py`)**
1. **Tier 1 Silver (physics):** synthesized from ground truth — *query = an episode/segment or a mutated variant of it; relevant = same scenario family / near parameters / shared event sequence / matching failure mode*. Cold-start and fully local.
2. **Tier 2 Silver+ (judge):** multimodal judge scores 0–4 on sampled strata (top, mid, hard negatives); cached by `(query_hash, segment_id)`; API-tier allowlisted (§2.2) with a budget, or a local large model.
3. **Tier 3 Gold (feedback):** `play_ge_2s=1, bookmark=2, export_to_dataset=4` joined to impressions, IPW `w_r = 1/P(examined|rank=r)` as `sample_weight`.
- **Label-leakage guard:** Silver labels must not be derived from a signal that is also a model feature in a way that lets the ranker merely relearn the rule. Generate Tier 1 labels from scenario identity/ground-truth metadata (not from features such as DTW score), and **report NDCG/MRR on the Tier 2 (judge) held-out set separately** from Tier 1. A profile only "beats the RRF baseline" if it wins on the Tier 2 set too.
