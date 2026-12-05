# Build blueprint: phases and gates (§7)

Part of the RoboSearch specification: [CLAUDE.md](../../CLAUDE.md) is the entry point and [README.md](README.md) maps every section. Section numbers are those of CLAUDE.md, so a reference such as "CLAUDE.md §4.6" resolves to the same number here; numbers that are not in this file (for example §8) refer to CLAUDE.md or to another spec file.

## 7. Build Blueprint (strict order; do not advance until the Acceptance Gate passes)

### Phase 0 — Skeleton, contracts, local tooling
1. `pyproject.toml` (+ extras, §6), `.python-version`, ruff/pyright/import-linter config; ensure `.gitignore` covers `data/`, `.env`, `.venv`, `mlruns/`.
2. L1 contracts: `schemas/*`, `settings.py`, `FEATURE_SPEC`, provider and `IndexBackend` Protocols, `mock` providers, `api_guard`.
3. `sim.configure_mujoco_gl()`, `StorageURI`, layer-contract tests.
4. Agent harness (§10): `.claude/agents/*.md` (roster, models per §10.2), `scripts/heavy_lock.py`, `ROBOSEARCH_DATA_DIR` / `ROBOSEARCH_SHARED_DATA_DIR` / `ROBOSEARCH_WORKERS` in `settings.py`, contract fixtures under `tests/fixtures/`.
- **Gate:** on a clean macOS arm64 checkout, `uv sync` succeeds with **no Docker and no network beyond package install**; every roster agent file exists with the model assigned in §10.2 (`sonnet` for design/dev/review/eval, `haiku` for test-runner/log-collector/doc-writer); `uv run pyright src tests`, `ruff`, `pytest tests/unit` all pass; layer-contract test fails if an upward import is added.

### Phase 1 — Generation & data lake (CPU, local)
1. `storage/` (Zarr incl. `canonical_50hz`, video, catalog), `sim/sampler`, `mjcf_builder` (asset-manifest hash), `canonical`, scripted `controllers`.
2. `pass1_physics` (process workers, `.copy()`, divergence checks); `pass2_render` (stratified selection, `mj_forward`, GLFW process workers, exact `frame_timestamps_sec`).
- **Gate:** `uv run pytest tests/sim_smoke` passes (GL backend auto-selected): ≥10 varied episodes end-to-end; `time` strictly monotonic; buffered steps not identical (catches missing `.copy()`); frame timestamps ∈ `time` and within `timestep/2` of `k/fps`; same `(mjcf+assets hash, seed)` reproduces `qpos` ≤ `1e-6` on this platform; 2 s Zarr window read < 10 ms. Record measured throughput and bytes/episode in `docs/benchmarks.md` (replaces §2.4 estimates).

### Phase 2 — Annotation & local hybrid search MVP (RRF baseline)
1. Spikes first: **index capability spike** (§4.5) and **model bake-off** (embedders, captioner, router LLM) → ADRs in `docs/decisions/`.
2. `physics_events`, `sax_encoder` (flat guard), `segmenter`, `captioner_template`, `vlm_captioner`, `embedders`, `indexer` (+ manifest), `LocalIndexBackend`.
3. `query_router` (rules + glossary + local LLM with schema validation), `orchestrator` (RRF), `postprocess` (NMS + MMR), API routes.
- **Gate:** `uv run pytest tests/integration` passes the backend contract tests on `bench-small`: parameter filters return 0 out-of-range docs; event-proximity queries respect order; same-episode segments with IoU > 0.3 never co-occur in top-K; index manifest mismatch is refused; JA and EN queries both retrieve a known scenario.

### Phase 3 — Exact TS reranking & profile LTR
1. `dtw_reranker` (Numba, band, concurrent slice reads), `ltr/features`, `feature_logger`, `labeler` (Tier 1 + judge hook + IPW), `trainer`, `exporter`; `ltr/ranker.py` implements the `Reranker` Protocol and is injected into `orchestrator` at L6.
- **Gate:** `uv run pytest tests/ranking_eval` on `bench-medium`: zero skew (`atol=1e-6`, `device=cpu`); each profile beats the unweighted RRF baseline on `NDCG@10` and `MRR` on held-out episodes **on both Tier 1 and Tier 2 held-out sets**; DTW over 200 candidates < 250 ms; per-profile p95 targets of §1.3 met.

### Phase 4 — Feedback loop (still local)
1. Minimal local web UI (served by FastAPI) to produce impressions/play/bookmark/export events; `/v1/feedback` → IPW-weighted retraining → MLflow (local store) promotion gate; A/B split by profile version in `orchestrator`.
- **Gate:** a scripted simulated-user session produces logs that retrain a model which passes the Phase 3 gate; promotion is blocked on regression.

### Phase 5 — Optional scale-out (each independent; none required for the product)
- `VespaIndexBackend` (Docker) passing the same contract tests + native LTR parity (`atol=1e-6`).
- MJX / MuJoCo Warp Pass 1 on a Linux+CUDA host (`@pytest.mark.gpu`) emitting the identical Zarr/catalog contract (CUDA acceptance dropped by the user on 2026-12-01, D-047; a CPU MJX backend exists); MinIO/S3 via `StorageURI`; ClickHouse logs; Dagster/Airflow.

### Phase 6 — Scenario diversity and use-case search (COMPLETE, G6 passed 2026-12-05, lean scope D-063; design §4.7, tasks `docs/plans/tasks-phase-6.md`)
1. Decisions and contracts: ADR-0021 (lean scenario model and minimal search changes, with the deterministic G6 checklist); `P6-03` makes `mjcf_entities` filterable and adds the request fields and `UseCasePreset` (no document schema change).
2. Data: scenario DR specs, controller styles as DR sub-ranges, variation families; object and environment library; task controllers (`push_slide` new, the rest reuse pick-and-place) and outcome monitors; event-detector check; EN/JA caption templates; `bench-diverse-tiny`, then `bench-diverse` (approved budget).
3. Search: the `mjcf_entities` filter on both backends; router glossary; result shaping; presets; `keep`/`vary` on `/v1/similar`; API, CLI and a UI preset selector.
4. Verification: one review with at most one fix cycle; the acceptance script on `bench-diverse` and the legacy regression on `bench-medium`.
- **Gate (G6):** the deterministic checklist of §4.7 passes; legacy fingerprints and legacy indexes unchanged; ruff, format, pyright, lint-imports and the test suites pass.
