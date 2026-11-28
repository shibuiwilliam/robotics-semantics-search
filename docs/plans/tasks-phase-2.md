# Tasks — Phase 2

Back to the hub: [PLAN.md](../../PLAN.md)

## Phase 2 — Annotation & local hybrid search MVP (Gate G2)
Depends on G1 except where noted. Wave 2A: spikes (parallel; model spikes hold the heavy lock). Wave 2B: pure-logic modules (parallel). Wave 2C: integration (serial).

| ID | Task | Agent | Deps | Size | Acceptance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P2-S1 | Spike: local index capabilities on 200k synthetic segments — tantivy phrase with slop for event order, exact filters then lexical/ANN, JA tokenization via sudachipy, memory; decide stack; ADR-0002. May start during Phase 1 | evaluator (S) | CP-0 | M | ADR-0002 contains measured p95 latencies, memory, correctness of event ordering and filters, and the chosen components plus fallback | TODO |
| P2-S2 | Spike: embedder bake-off — at least 3 multilingual text models and 2 SigLIP2-class image-text models on bench-small keyframes and captions: JA/EN cross-lingual Recall@10, fps and memory on MPS; ADR-0003 | evaluator (S) | G1 | M | ADR-0003 names model id and revision per task, with measured numbers | TODO |
| P2-S3 | Spike: local VLM captioner bake-off — at least 2 local VLMs (MLX and HF): contradiction rate against physics facts on 100 segments, tokens per second, memory; optional API baseline of at most 20 samples (needs user approval); ADR-0004 | evaluator (S) | G1, P2-04 | M | ADR-0004 gives a recommended model, measured faithfulness, and per-segment cost | TODO |
| P2-S4 | Spike: router LLM bake-off (Ollama and MLX): JSON-schema validity and filter extraction F1 on the JA/EN query set; ADR-0005 | evaluator (S) | P2-12 | M | ADR-0005: schema validity at least 98% and p95 latency under 1.5 s for the chosen model, or a documented rules-only decision | TODO |
| P2-S5 | Spike: time-series encoder — contrastive 1D-CNN trained locally vs Chronos-class zero-shot; same-scenario window Recall@10 in canonical space; ADR-0006 | evaluator (S) | P2-01, P2-03, G1 | M | ADR-0006 with measured recall, training time on MPS, and the chosen encoder | TODO |
| P2-01 | `pipeline/segmenter.py`: sliding 2.0/0.5 s and 6.0/2.0 s plus event-phase segments | dev-pipeline (S) | G1 | M | exact window bounds; final partial window rule documented; property tests: full coverage, no gaps | TODO |
| P2-02 | `pipeline/physics_events.py`: hysteresis detector, all 12 tokens, timed events and ordered string | dev-pipeline (S) | G1 | L | no chatter on noisy threshold crossings; each token detectable on crafted signals; on bench-small TANGENTIAL_SLIP found in at least 90% of slip-failure episodes and in under 10% of successes | TODO |
| P2-03 | `pipeline/sax_encoder.py`: flat guard, z-norm, PAA W=16, A=8, overlapping 3-grams, numba | dev-pipeline (S) | G1 | M | `FLAT_0` for sigma under 1e-6; breakpoints exact; tokens invariant to scale and offset | TODO |
| P2-04 | `pipeline/captioner_template.py`: deterministic English and Japanese captions from physics facts | dev-pipeline (S) | P2-02 | S | deterministic; both languages; test proves no entity or event appears that is absent from the facts | TODO |
| P2-05 | `providers/hf_local.py`, `mlx_local.py`, `ollama.py`: generic, config-driven implementations of the provider Protocols | dev-ml (S) | G1 | L | marked-models tests pass with a tiny model; load and unload frees memory; offline mode honoured; MPS fallback env set | TODO |
| P2-06 | `pipeline/vlm_captioner.py`: eligibility rule, event-prioritized keyframes, fact-injected prompt, contradiction post-check with template fallback | dev-pipeline (S) | P2-04, P2-05, P2-S3 | M | only eligible rendered segments reach the VLM; a contradicting caption is rejected and replaced by the template caption (tested with a fake VLM) | TODO |
| P2-07 | `pipeline/embedders.py`: text, pooled video, time-series; float16 output; dims and revision from config | dev-pipeline (S) | P2-05, P2-S2 | M | batch API; mock path deterministic; output dims equal the config and manifest | TODO |
| P2-08 | `pipeline/ts_encoder.py` and `robosearch train-ts` per ADR-0006 | dev-pipeline (S) | P2-S5, P2-07 | M | reproducible training with fixed seeds; checkpoint hash recorded in providers config | TODO |
| P2-09 | `pipeline/indexer.py`: Episode and Segment to documents, manifest, resumable, rebuild-from-lake | dev-pipeline (S) | P2-01, P2-02, P2-03, P2-04, P2-06, P2-07, P1-03 | M | deleting the index and rebuilding yields an identical document set; manifest written | TODO |
| P2-10 | ★ `index/local_backend.py` (DuckDB, tantivy, exact vectors) per ADR-0002 | dev-ml (S) | P2-S1, CP-0 | L | passes the whole backend contract suite (P2-11) | TODO |
| P2-11 | Backend contract suite `tests/integration/test_backend_contract.py` (exact hard filters, phrase/slop order, SAX n-grams, ANN recall vs brute force) — independent author | dev-search (S) | CP-0 | M | suite validated against a tiny brute-force reference backend inside the tests | TODO |
| P2-12 | `search/query_router.py`, `glossary_ja_en.yaml`, and a gold JA/EN query set of at least 100 queries | dev-search (S) | G1 | L | numeric bounds, ranges and units parsed correctly on at least 95% of the numeric subset; event phrases map to near/onear plans; fuzzed invalid input yields a safe default plan | TODO |
| P2-13 | Router LLM fallback via StructuredLLM with schema validation | dev-search (S) | P2-12, P2-05, P2-S4 | M | schema validity at least 98% on the query set with the chosen model (marked models) | TODO |
| P2-14 | `search/postprocess.py`: per-episode temporal IoU NMS and MMR | dev-search (S) | G1 | M | property tests: no same-episode pair with IoU above 0.3 survives; MMR with lambda 1 preserves order; deterministic | TODO |
| P2-15 | ★ `search/orchestrator.py`: parallel multi-channel recall, RRF, hydration, injected Reranker (identity default), NMS/MMR, similar-to-segment search | dev-search (S) | P2-10, P2-11, P2-12, P2-14, P0-04 | L | RRF verified against hand-computed cases; bench-small end-to-end query returns ranked segments; L4 imports no L5 | TODO |
| P2-16 | `api/app.py`, `routes_search.py`, `routes_media.py` (byte-range MP4 and Zarr slice) | dev-api (S) | P2-15, P1-01, P1-02 | M | TestClient tests: 206 with correct bytes for a Range request; telemetry slice JSON matches Zarr | TODO |
| P2-17 | CLI stages annotate, index, search | dev-api (S) | P2-09, P2-15 | S | stages run on bench-small and are resumable | TODO |
| P2-18 | Integration scenario fixtures: planted episodes with known events and parameters for gate assertions | evaluator (S) | G1 | S | each scenario documents its expected hits | TODO |
| RV-2 | Review Phase 2 (invariants 1, 7, 8, 11, 12, 13; JA/EN behaviour; contract-test quality) | reviewer (S) | P2-08, P2-13, P2-16, P2-17, P2-18 | M | findings fixed or recorded | TODO |
| G2 | **Gate G2** | test-runner (H) | RV-2 | S | G2 checklist ticked from raw output | TODO |

**G2 checklist**
- [ ] `uv run pytest tests/integration` passes the backend contract suite on bench-small
- [ ] Parameter filters return 0 out-of-range documents
- [ ] Event-proximity queries respect event order
- [ ] No same-episode pair with IoU above 0.3 appears in any final top-K
- [ ] Index manifest mismatch is refused
- [ ] A known scenario is retrieved by both a Japanese and an English query
- [ ] ADR-0002 to ADR-0006 recorded; `configs/providers.yaml` pins model id and revision

