# Repository structure and dependencies (§5, §6)

Part of the RoboSearch specification: [CLAUDE.md](../../CLAUDE.md) is the entry point and [README.md](README.md) maps every section. Section numbers are those of CLAUDE.md, so a reference such as "CLAUDE.md §4.6" resolves to the same number here; numbers that are not in this file (for example §8) refer to CLAUDE.md or to another spec file.

## 5. Repository Structure

```text
.
├── CLAUDE.md  IDEATION.md  README.md  LICENSE
├── pyproject.toml                       # uv; extras: ml-local, api, vespa, s3, clickhouse, orchestration, mjx, ray, gpu(linux)
├── .python-version
├── .claude/agents/                      # subagent definitions, model-routed (§10.3)
├── scripts/                             # heavy_lock.py (§10.6), view_episode.py, ...
├── docker-compose.yml                   # OPTIONAL: vespa, s3 (SeaweedFS), clickhouse (profiles); loopback only; never required
├── docker/                              # OPTIONAL service configuration mounted by compose
├── third_party/mujoco_menagerie/        # git submodule, pinned commit
├── configs/
│   ├── sim/                             # robot/task YAML, DR bounds, bench-* corpora; scenarios/ (Phase 6, §4.7)
│   ├── pipeline/                        # windowing, SAX, caption eligibility, embedders
│   ├── search/                          # profile weights, NMS/MMR/DTW params, glossary_ja_en.yaml; usecases/ (Phase 6, §4.7)
│   ├── casp/                            # L6 sibling, Phase 8 lite (ADR-0024 accepted): base (architect) lang (PolicyPy validator + interpreter) sdk host structure workspace runtime generate registry bench; cli_casp.py; tests/unit/casp; configs/casp (P8-E1); skills and router are deferred (B-98)
│   ├── orchestration/                   # OPTIONAL: Dagster smoke job config
│   └── providers.yaml                   # task -> tier/provider/model@revision, budgets
├── docs/                                # benchmarks.md, decisions/ (ADRs, bake-off results)
├── data/                                # GITIGNORED: lake/, catalog/, index/, logs/, .cache/ (api, ledger)
├── vespa_app/                           # OPTIONAL (Phase 5): templates/ rendered per vector layout (ADR-0014)
├── src/robosearch/
│   ├── settings.py                      # L1 typed settings (paths, tiers, budgets, device)
│   ├── schemas/                         # L1: episode.py segment.py events.py search.py ltr.py index.py
│   │                                    #     er.py (Phase 7: ER answers, partitions, lake records)
│   ├── sim/                             # L2: __init__ (GL config) mjcf_builder sampler controllers
│   │                                    #     pass1_physics pass2_render canonical pass1_mjx(opt)
│   │                                    #     camera.py + _pass2 keyframe renderer (Phase 7); er_planned controller (cond.)
│   ├── storage/                         # L2: zarr_store video_io catalog uri(StorageURI/fsspec) er_store (Phase 7)
│   ├── providers/                       # L2: base mock hf_local mlx_local ollama openai_api gemini_api
│   │                                    #     api_guard(budget/ledger/cache) device
│   │                                    #     gemini_robotics gemini_batch mock_er (Phase 7)
│   ├── index/                           # L2: base(IndexBackend) local_backend vespa_backend(opt) manifest
│   ├── pipeline/                        # L3: segmenter physics_events sax_encoder captioner_template
│   │                                    #     vlm_captioner embedders indexer
│   │                                    #     _er/ (geometry ground_truth requests scoring) er_bench er_audit er_plan(cond.)
│   ├── search/                          # L4: query_router orchestrator dtw_reranker postprocess ranker(Reranker Protocol)
│   │                                    #     media_query (Phase 7)
│   ├── ltr/                             # L5: features ranker feature_logger labeler trainer exporter; _labels/er_judge (Phase 7)
│   ├── api/                             # L6: app routes_search (+ /v1/search/media, Phase 7) routes_media routes_feedback
│   ├── agentic/                         # L6 sibling, Phase 7 conditional (P7-GO2): ER agent loops with RoboSearch tools
│   ├── orchestration/                   # OPTIONAL, above cli: Dagster job running CLI stages as subprocesses (ADR-0017)
│   └── cli.py                           # `robosearch <stage>` idempotent/resumable stage runner
└── tests/
    ├── unit/                            # schemas, SAX, DTW, NMS, events, layer contracts, parity
    ├── sim_smoke/                       # headless MuJoCo rollout + sync (auto GL backend)
    ├── integration/                     # backend contract tests (local always; vespa if up)
    └── ranking_eval/                    # NDCG/MRR, skew, latency on bench-medium
```
Pytest markers: `unit` (default), `sim`, `integration`, `models` (needs cached HF/MLX weights; skipped otherwise), `gpu` (Linux/CUDA only), `vespa`, `s3`, `clickhouse` (running Docker service), `mjx` (CPU JAX, slow), `api` (never run by default; Phase 7 ER smoke tests run only by the orchestrator after the user's approval). `vespa`, `s3`, `clickhouse` and `mjx` are excluded by default. Phase 7 configs live in `configs/pipeline/er/` (`bench.yaml`, `prompts.yaml`, `tokens.yaml`, `trust_policy.yaml`, `gt.yaml`) and `configs/search/media_query.yaml`; Phase 7 reports in `data/reports/p7/`.

---

## 6. Dependencies (extras keep macOS clean)

- **core:** `mujoco, numpy, scipy, numba, zarr, numcodecs, pyarrow, duckdb, pydantic>=2, pydantic-settings, fastapi, uvicorn, lightgbm, tantivy, httpx, fsspec, imageio[ffmpeg], typer, mlflow, sudachipy, sudachidict-core, pyyaml, filelock`; dev group: `ruff, pyright, pytest, pytest-cov, pytest-timeout, hypothesis, import-linter, types-PyYAML`
- **`ml-local`:** `torch, transformers, sentence-transformers, safetensors`; `mlx, mlx-lm, mlx-vlm` with marker `sys_platform == 'darwin'`
- **`api`:** `openai, google-genai` (Phase 7 pins `google-genai>=2.9.0` for the Interactions API; imported lazily, so the default install and default tests never need it)
- **`vespa`:** `pyvespa` · **`s3`:** `s3fs` · **`clickhouse`:** `clickhouse-connect` · **`orchestration`:** `dagster, dagster-webserver` · **`mjx`:** `jax, mujoco-mjx` (CPU) · **`ray`:** `ray` · **`gpu`:** `jax[cuda], mujoco-mjx, mujoco-warp` with marker `sys_platform == 'linux'`. Optional extras are installed together (`uv sync --extra ml-local --extra vespa ...`); a plain `uv sync --extra ml-local` removes them
- **dev:** `ruff, pyright, pytest, import-linter`
- Use **`uv sync --extra ml-local`** locally. **Never `--all-extras` on macOS** (it pulls Linux/CUDA-only packages). Wrap untyped third-party APIs (`mujoco`, `numba`, `zarr`) in thin typed modules so `pyright --strict` stays meaningful.
