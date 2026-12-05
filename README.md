# RoboSearch

RoboSearch generates synthetic robot-manipulation episodes with MuJoCo (500 Hz telemetry plus 30 fps multi-view video), annotates them with deterministic physics facts, and searches them with hybrid retrieval (parameter filters, BM25F, vector search and exact time-series DTW), reranked by one requirement-specific LightGBM Learning-to-Rank model per use-case profile. It is developed and run primarily on a MacBook (Apple Silicon, macOS).

## Status

Phases 0 to 2 are **complete** (gates G0, G1 and G2 passed on 2026-11-28): contracts and tooling, two-pass data generation with the data lake, and annotation with local hybrid search. Phases 3 and 4 (exact time-series reranking, Learning to Rank and the feedback loop) are implemented. **Gate G3 is closed** (2026-12-04, with a valid latency measurement). **Gate G4 is passed** (2026-12-04, second iteration); `sensor_anomaly_debug` serves a model and the other profiles serve the RRF order. Phase 5 (optional scale-out) is described below. Phase 6 (scenario diversity and use-case search) is **complete**: gate G6 passed on 2026-12-05 (a deterministic checklist, ADR-0021), and no served model changed; the guide is [docs/phase6-scenarios.md](docs/phase6-scenarios.md). The live task board, gates and progress log are in [PLAN.md](PLAN.md); measured numbers are in [docs/benchmarks.md](docs/benchmarks.md).

## Quickstart (works today)

Prerequisites: [Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version` (3.12); `uv` provisions it.

```bash
brew install libomp ffmpeg       # LightGBM needs OpenMP on macOS; ffmpeg for video
uv sync --extra ml-local         # core + local ML extras; no Docker, no API key
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pyright
uv run lint-imports              # layer contracts (CLAUDE.md section 3.1)
uv run pytest tests
```

The default test run is hermetic: no network, no API calls and no Docker. Tests marked `api`, `gpu`, `vespa`, `s3`, `clickhouse`, `mjx` or `models` are excluded by default (see `pyproject.toml`).

Do not use `uv sync --all-extras` on macOS; the `gpu` extra is Linux/CUDA only (CLAUDE.md section 6).

Developer tools:

```bash
uv run robosearch --help                           # list commands and global options
uv run robosearch doctor                           # read-only environment report
uv run robosearch status                           # run summary under the data dir
uv run robosearch version
uv run python scripts/heavy_lock.py -- <command>   # run any heavy job under the machine-wide lock
python3 scripts/plan_status.py                     # task board dashboard and ready queue
```

The heavy-job lock file is `~/.cache/robosearch/heavy.lock` by default (`$XDG_CACHE_HOME` is honored); override it with `ROBOSEARCH_HEAVY_LOCK`.

## Pipeline stages

Run `uv run robosearch <command> --help` for the options of each command.

- `pass1`, `pass2`: physics rollouts to Zarr telemetry, then selective RGB, depth and segmentation rendering
- `annotate`, `index`: physics events, SAX tokens and captions, then embeddings and the search index
- `search`, `serve`: hybrid search from the terminal, and the API with the web UI on 127.0.0.1
- `train`, `eval`: per-profile LightGBM LambdaMART training and ranking evaluation
- `simulate`, `retrain`, `promote`: feedback sessions, candidate training and the promotion gate

## Phase 6: scenarios and use-case search

Phase 6 adds seven task scenarios, five object shapes, environment parts, variation families, six use-case presets and keep/vary search. Without `--usecase`, search behaves as before. The guide is [docs/phase6-scenarios.md](docs/phase6-scenarios.md).

```bash
uv run python scripts/heavy_lock.py -- uv run robosearch corpus build bench-diverse-tiny
uv run python scripts/heavy_lock.py -- uv run robosearch annotate --run-id bench-diverse-tiny
uv run python scripts/heavy_lock.py -- uv run robosearch index --run-id bench-diverse-tiny --index-name bench-diverse-tiny
uv run robosearch search "failed shelf placements" --index-name bench-diverse-tiny --usecase qa_failure_triage
uv run robosearch search "pick up a capsule" --index-name bench-diverse-tiny  # a shape word becomes an exact mjcf_entities filter
uv run robosearch similar "<segment_id>" --index-name bench-diverse-tiny --keep robot_model,task_type --vary object
```

Presets: `qa_failure_triage`, `controller_debug`, `dataset_curation`, `sim_to_real_match`, `scene_browse` and `device_recall` (`GET /v1/usecases` lists them). `--max-per-episode` and `--exclude-same-episode` shape the displayed results.

## Local-first by default

The default is local-first: no Docker, no network and no API key are needed for development or the planned local runs (CLAUDE.md sections 2.1 and 2.2). Calls to cloud LLM APIs are opt-in, allowlisted and budgeted (CLAUDE.md section 2.2). An API call needs all of the following:

- opt-in: `--allow-api` or `ROBOSEARCH_ALLOW_API=1`;
- an API-tier task in `configs/providers.yaml` (the shipped file uses only the `local` and `mock` tiers);
- current prices for the model filled in `configs/api_prices.yaml`. The file ships empty on purpose: nothing in the repository invents a vendor price, and a call without a price is refused;
- an API key from the environment or the gitignored `.env`, and a budget: the task's `budget_usd` is capped by `ROBOSEARCH_API_BUDGET_USD` (default $5).

Index embeddings (`text_embed`, `video_embed`, `ts_embed`) can never use the API tier.

## Optional scale-out

Phase 5 adds optional backends and services: a Vespa index backend, an S3-compatible data lake, a ClickHouse mirror of the serving logs, Dagster scheduling of the pipeline stages and an MJX Pass 1 backend (CPU JAX, Franka box scenes only). None of them is needed by the default setup, and no Docker is needed unless you start a compose profile. Vespa serving is not wired (`search` and `serve` use the local index), gate G3 is closed (2026-12-04), gate G4 is passed (2026-12-04), and `sensor_anomaly_debug` serves a model while the other profiles serve RRF. GPU acceptance of MJX was dropped (no CUDA host), so it has never run on a GPU. The setup, commands, limitations and status are in [docs/phase5-scaleout.md](docs/phase5-scaleout.md).

## Documentation map

| Document | What it contains |
| :--- | :--- |
| [CLAUDE.md](CLAUDE.md) | Engineering spec entry point: targets, local-first rules, layers, invariants, harness, commands |
| [docs/spec/](docs/spec/README.md) | Detailed spec split from CLAUDE.md (same section numbers): data model and generation, retrieval and LTR, Phase 6 scenarios, repository and dependencies, build blueprint and gates, harness details, measured capacity, deviations |
| [PLAN.md](PLAN.md) | Plan hub: dashboard, roadmap, ADR registry |
| [docs/plans/](docs/plans/README.md) | Task boards per phase, decisions, risks, progress logs |
| [IDEATION.md](IDEATION.md) | Background and rationale (CLAUDE.md is authoritative where they differ, section 12) |
| [docs/decisions/README.md](docs/decisions/README.md) | Architecture decision records (ADRs) and how to write them |
| [docs/decisions/0001-reranker-injection.md](docs/decisions/0001-reranker-injection.md) | ADR-0001: Reranker injection (L4 defines the Protocol, L5 implements, L6 wires) |
| [docs/decisions/0010-recall-request-and-candidate-contract.md](docs/decisions/0010-recall-request-and-candidate-contract.md) | ADR-0010: RecallRequest, QueryVectorKey and the candidate/log contract |
| [tests/fixtures/README.md](tests/fixtures/README.md) | Contract fixtures: what is real, what dangles, how they are generated and checked |
| [.claude/agents/](.claude/agents/) | Roster of 13 subagent definitions for the development workflow |
| [docs/benchmarks.md](docs/benchmarks.md) | Measured capacity, throughput, latency and ranking numbers |
| [docs/phase3-ltr.md](docs/phase3-ltr.md) | Phase 3: reranking and Learning to Rank results |
| [docs/phase4-feedback.md](docs/phase4-feedback.md) | Phase 4: feedback loop and promotion gate results |
| [docs/phase4-iteration-2.md](docs/phase4-iteration-2.md) | Why gate G4 failed and the options for a second iteration |
| [docs/phase5-scaleout.md](docs/phase5-scaleout.md) | Phase 5: optional scale-out guide and limitations |
| [docs/phase6-scenarios.md](docs/phase6-scenarios.md) | Phase 6: scenarios, shapes, variation families, use-case presets, keep and vary search, G6 results and limitations |

License: see [LICENSE](LICENSE).
