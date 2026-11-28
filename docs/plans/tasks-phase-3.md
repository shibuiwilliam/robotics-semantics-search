# Tasks — Phase 3

Back to the hub: [PLAN.md](../../PLAN.md)

## Phase 3 — Exact time-series reranking & profile LTR (Gate G3)
Depends on G2. All latency numbers are measured on the reference machine with bench-medium.

| ID | Task | Agent | Deps | Size | Acceptance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P3-01 | ★ `search/dtw_reranker.py`: numba subsequence DTW, Sakoe-Chiba band 0.15, concurrent `canonical_50hz` slice reads | dev-search (S) | G2 | L | matches a naive O(M·N) reference on 100 random cases within 1e-9; a planted time-warped subsequence is found with matched-interval IoU at least 0.7; empty and zero-variance slices guarded; 200 candidates under 250 ms including reads | TODO |
| P3-02 | `ltr/features.py`: every feature in `FEATURE_SPEC`, presence flags, finite-value policy | dev-ltr (S) | G2 | L | per-feature unit tests including zero vectors and missing modalities; no NaN output; `FEATURE_SPEC` order stable | TODO |
| P3-03 | `ltr/feature_logger.py`: async Parquet partitions with query-vector reference | dev-ltr (S) | P3-02 | M | logging overhead p95 under 5 ms; crash-safe atomic rotation; log replay reproduces features | TODO |
| P3-04 | `ltr/labeler.py` Tier 1: scenario-family Silver labels for 4 profiles with a leakage report | dev-ltr (S) | G2, P2-18 | L | label rules documented; leakage report lists every signal shared between label rules and features and how it is handled; at least 50k pairs | TODO |
| P3-05 | `ltr/labeler.py` Tier 2: judge hook with `(query_hash, segment_id)` cache and budget guard | dev-ltr (S) | P0-07, P2-05 | M | fake-provider tests for cache, budget abort and schema of judgments; local judge runs on a tiny sample | TODO |
| P3-06 | Produce Tier 2 labels: at least 150 NL queries × strata (top, mid, hard negatives). Local judge by default; **API run only after user approval of the cost estimate** | evaluator (S) | P3-05, P3-04 | M | qrels versioned under `data/labels/`; cost and call count logged | TODO |
| P3-07 | `ltr/trainer.py`: per-profile LightGBM, GroupKFold by episode_id and query_id, local MLflow | dev-ltr (S) | P3-02, P3-04 | M | no episode appears in both train and test (asserted); fixed seeds give identical NDCG across runs | TODO |
| P3-08 | `ltr/exporter.py`: model artifact, loader, and optional Vespa JSON export | dev-ltr (S) | P3-07 | S | reloaded model reproduces scores within 1e-9 | TODO |
| P3-09 | ★ `ltr/ranker.py`: Reranker implementation (features → score → log) | dev-ltr (S) | P3-02, P3-03, P3-07, P0-04 | M | online features equal offline frames within 1e-6 (device cpu); logs written for every impression | TODO |
| P3-10 | L6 wiring: inject Reranker, profile selection, A/B hook placeholder | dev-api (S) | P3-09, P2-15 | S | `/v1/search` honours `ranking_profile`; L4 still imports no L5 | TODO |
| P3-11 | Query-by-example: waveform from segment or array, video clip or segment; API support | dev-search (S) | P3-01, P2-15 | M | querying with a segment as its own example returns it at rank 1 with DTW near 0; same-scenario family in top-10 for at least 80% of examples | TODO |
| P3-12 | ★ Ranking-eval harness: NDCG@10, MRR, Recall@50, diversity score, corrupted-rollout rate, p95 latency per profile; Tier 1 and Tier 2 reported separately; ADR-0009 (metric definitions) | evaluator (S) | P3-04, P3-06 | L | harness reproduces RRF baseline numbers deterministically; ADR-0009 defines diversity score and corrupted rate | TODO |
| P3-13 | `tests/ranking_eval/test_feature_skew.py` (independent author) | dev-search (S) | P3-09 | S | fails when an online feature deviates from the logged one by more than 1e-6 | TODO |
| P3-14 | ★ Train and tune v1 models for the 4 profiles within a fixed budget; register in MLflow | dev-ltr (S) | P3-07, P3-12 | M | every profile beats unweighted RRF on NDCG@10 and MRR on held-out episodes on both Tier 1 and Tier 2 sets | TODO |
| RV-3 | Review Phase 3 (skew, leakage, DTW numerics, layering, evaluation validity) | reviewer (S) | P3-08, P3-10, P3-11, P3-13, P3-14 | M | findings fixed or recorded | TODO |
| G3 | **Gate G3** | test-runner (H) | RV-3 | S | G3 checklist ticked from raw output | TODO |

**G3 checklist**
- [ ] `uv run pytest tests/ranking_eval` passes on bench-medium
- [ ] Zero training-serving skew (atol 1e-6, device cpu)
- [ ] Each profile beats RRF on NDCG@10 and MRR on held-out episodes, Tier 1 and Tier 2
- [ ] DTW over 200 candidates under 250 ms; per-profile p95 targets of CLAUDE.md §1.3 met (or documented deviations accepted by the user)
- [ ] Targets: `scene_discovery` NDCG@10 ≥ 0.80; `sensor_anomaly_debug` Recall@50 ≥ 0.90 and MRR ≥ 0.75; `training_data_mining` diversity gain ≥ +20% and 0% corrupted; `sim_config_match` parameter error within tolerance
- [ ] Label-leakage report reviewed; ADR-0009 recorded

