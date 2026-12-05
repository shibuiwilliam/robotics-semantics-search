# Developing RoboSearch

This guide is for people who change the code. For what RoboSearch does and how to try it, see [README.md](README.md). The normative engineering specification is [CLAUDE.md](CLAUDE.md) together with [docs/spec/](docs/spec/README.md); where this guide and the specification differ, the specification wins.

## Setup

Requirements: macOS on Apple Silicon (the primary platform), [Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version` (3.12), and `uv` provisions it.

```bash
git clone --recursive https://github.com/shibuiwilliam/robotics-semantics-search.git
cd robotics-semantics-search
brew install libomp ffmpeg       # LightGBM needs OpenMP on macOS; ffmpeg for video
uv sync --extra ml-local         # core + local ML extras; no Docker, no API key
git submodule update --init third_party/mujoco_menagerie   # if you cloned without --recursive
```

Do not use `uv sync --all-extras` on macOS: the `gpu` extra is Linux/CUDA only. The other extras (`vespa`, `s3`, `clickhouse`, `mjx`, ...) are listed in [docs/spec/repository.md](docs/spec/repository.md).

`uv run robosearch doctor` prints a read-only environment report (one PASS, WARN or FAIL line per check).

## Quality gates

Every change must pass:

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pyright                   # strict; covers src, tests and scripts
uv run lint-imports              # layer contracts
```

## Tests

```bash
uv run pytest tests              # everything in the default selection
uv run pytest tests/unit         # fast, hermetic unit tests
uv run pytest tests/sim_smoke    # headless MuJoCo (GL backend chosen automatically: glfw on macOS)
uv run pytest tests/integration  # local index backend contract tests
uv run pytest tests/ranking_eval # needs bench-medium; add -m models for real-model checks
```

The default run is hermetic: no network, no API calls and no Docker, with `HF_HUB_OFFLINE=1`. Tests marked `api`, `gpu`, `vespa`, `s3`, `clickhouse`, `mjx` or `models` are excluded by default (see `pyproject.toml`). `ui` tests (Playwright) skip when the browser binaries are not installed.

Small contract fixtures live in [tests/fixtures/](tests/fixtures/README.md); `scripts/make_fixtures.py` regenerates them.

## Architecture

The code in `src/robosearch/` is split into six layers. Dependencies point downward only, and `import-linter` enforces this.

| Layer | Package | Responsibility |
| :--- | :--- | :--- |
| L6 | `api/`, `cli.py` | FastAPI search API, media streaming, export, feedback, the web UI under `/ui/`; the `robosearch` CLI |
| L5 | `ltr/` | Learning-to-Rank features, feature logging, labels, LightGBM LambdaMART training and evaluation |
| L4 | `search/` | query routing, multi-channel recall, RRF fusion, Subsequence DTW, temporal NMS, MMR, use-case presets |
| L3 | `pipeline/` | segmentation, physics events, SAX, statistics, captions, embeddings, index feeding |
| L2 | `sim/`, `storage/`, `providers/`, `index/` | MuJoCo generation (Pass 1 physics, Pass 2 rendering); Zarr, video and catalog storage; model providers; index backends |
| L1 | `schemas/`, `settings.py` | Pydantic contracts, enums, `FEATURE_SPEC`, typed settings |

`orchestration/` (Dagster, optional) schedules the CLI as subprocesses, and nothing imports it.

Key rules (the full list is CLAUDE.md §8):

- **The data lake is the source of truth.** Zarr, MP4, MJCF snapshots and Parquet catalogs are canonical, and every index can be rebuilt from them.
- **Synchronize by `time`.** Telemetry (500 Hz) and video (30 fps) are aligned by the stored simulation time and `frame_timestamps_sec`, never by index arithmetic.
- **No training-serving skew.** Every LTR feature is computed only in `ltr/features.py` and listed in `FEATURE_SPEC`.
- **Deterministic randomness.** Pass an explicit `np.random.Generator`; never use the global `np.random` or `random`.
- **The GL backend is configured, not hardcoded.** `sim.configure_mujoco_gl()` sets `MUJOCO_GL` before `import mujoco`. macOS has no EGL.
- **Storage goes through URIs.** Persisted records hold `StorageURI`s, never local absolute paths.

Some changes couple several files; for example a schema change also touches the index backend, the indexer and the parity test. These coupling rules are in CLAUDE.md §9.2.

## Data, configuration and commands

- Generated data, indexes, models and reports go under `./data` (gitignored). Override with `--data-dir` or `ROBOSEARCH_DATA_DIR`. Settings use the `ROBOSEARCH_` environment prefix and can also come from a gitignored `.env`.
- Configuration lives in `configs/`: `sim/` (scenes and corpora), `pipeline/`, `search/` (including the Japanese-English glossary), `ltr/`, `api/` and `providers.yaml` (models, revisions and tiers).
- `uv run robosearch --help` lists the commands. The pipeline runs in this order:
  - `pass1`, `pass2`: physics rollouts to Zarr telemetry, then selective RGB, depth and segmentation rendering.
  - `annotate`, `index`: physics events, SAX tokens and captions, then embeddings and the search index.
  - `search`, `similar`, `serve`: search from the terminal, and the API with the web UI on 127.0.0.1.
  - `train`, `eval`: per-profile LightGBM training and ranking evaluation.
  - `simulate`, `retrain`, `promote`: feedback sessions, candidate training and the promotion gate.
  - `corpus build <name>`: builds a benchmark corpus (`bench-tiny`, `bench-small`, `bench-medium`, `bench-diverse-tiny`, `bench-diverse`, ...) end to end.
- Every long stage is idempotent and resumable per episode. Run long jobs under `caffeinate -dimsu`.

### Heavy jobs

Anything that loads ML weights, renders, runs Pass 1 above `bench-tiny`, builds a benchmark corpus or starts Docker runs under the machine-wide lock, so that only one heavy job runs at a time:

```bash
uv run python scripts/heavy_lock.py -- <command>
```

The lock file is `~/.cache/robosearch/heavy.lock` by default (`$XDG_CACHE_HOME` is honored). Override it with `ROBOSEARCH_HEAVY_LOCK`. Unit tests, ruff and pyright do not need the lock.

## Local-first and the API tier

Model access always goes through a provider with one of three tiers: `mock` (tests), `local` (the default: Hugging Face models on MPS or CPU) or `api` (opt-in). An API call needs all of the following:

- opt-in with `--allow-api` or `ROBOSEARCH_ALLOW_API=1`;
- an API-tier task in `configs/providers.yaml` (the shipped file uses only the `local` and `mock` tiers);
- current prices for the model in `configs/api_prices.yaml`. The file ships empty on purpose: nothing in the repository invents a vendor price, and a call without a price is refused;
- an API key from the environment or the gitignored `.env`, and a budget: the task's `budget_usd` is capped by `ROBOSEARCH_API_BUDGET_USD` (default $5).

Index embeddings (`text_embed`, `video_embed`, `ts_embed`) can never use the API tier. Details: CLAUDE.md §2.2.

## Optional scale-out

Phase 5 adds optional backends and services:

- a Vespa index backend;
- an S3-compatible data lake;
- a ClickHouse mirror of the serving logs;
- Dagster scheduling of the pipeline stages;
- an MJX Pass 1 backend (CPU JAX, Franka box scenes only).

None of them is needed by the default setup. Docker is needed only if you start a compose profile, for example `docker compose --profile vespa up -d --wait`. Vespa serving is not wired: `search` and `serve` use the local index. MJX has never run on a GPU. The setup, commands and limitations are in [docs/phase5-scaleout.md](docs/phase5-scaleout.md).

## How development is organized

- **Phases and gates.** Work follows the build blueprint ([docs/spec/build-blueprint.md](docs/spec/build-blueprint.md)): each phase ends with an acceptance gate. All phases (0 to 6) are complete.
- **Plan.** [PLAN.md](PLAN.md) is the live task board, roadmap and ADR registry. Per-phase boards, decisions, risks, the backlog and the progress logs are in [docs/plans/](docs/plans/README.md). To resume work, read [docs/plans/handoff.md](docs/plans/handoff.md) first. `python3 scripts/plan_status.py` prints the dashboard and the ready queue.
- **Decisions.** Architecture decisions are ADRs in [docs/decisions/](docs/decisions/README.md).
- **Measurements.** Capacity, throughput, latency and ranking numbers are recorded in [docs/benchmarks.md](docs/benchmarks.md), and the specification is updated when a gate produces a new measurement.
- **Subagents.** Development with Claude Code is parallelized across model-routed subagents. The roster is in [.claude/agents/](.claude/agents/) and the harness rules are in CLAUDE.md §10 and [docs/spec/harness.md](docs/spec/harness.md).
- **Conventions.** Code, identifiers, comments, docstrings and commit messages are in English; pyright runs in strict mode, and quantities carry SI unit suffixes (`_sec`, `_m`, `_n`, ...). See CLAUDE.md §9.

## Documentation map

| Document | What it contains |
| :--- | :--- |
| [CLAUDE.md](CLAUDE.md) | Engineering spec entry point: targets, local-first rules, layers, invariants, harness, commands |
| [docs/spec/](docs/spec/README.md) | Detailed spec split from CLAUDE.md (same section numbers): data model and generation, retrieval and LTR, Phase 6 scenarios, repository and dependencies, build blueprint and gates, harness details, measured capacity, deviations |
| [PLAN.md](PLAN.md) | Plan hub: dashboard, roadmap, ADR registry |
| [docs/plans/](docs/plans/README.md) | Task boards per phase, decisions, risks, backlog, progress logs, handoff |
| [IDEATION.md](IDEATION.md) | Background and rationale (CLAUDE.md is authoritative where they differ) |
| [docs/decisions/](docs/decisions/README.md) | Architecture decision records (ADRs) and how to write them |
| [tests/fixtures/README.md](tests/fixtures/README.md) | Contract fixtures: what is real, what dangles, how they are generated and checked |
| [docs/benchmarks.md](docs/benchmarks.md) | Measured capacity, throughput, latency and ranking numbers |
| [docs/phase3-ltr.md](docs/phase3-ltr.md) | Phase 3: reranking, Learning to Rank and the API |
| [docs/phase4-feedback.md](docs/phase4-feedback.md) | Phase 4: feedback loop, web UI and promotion gate |
| [docs/phase4-iteration-2.md](docs/phase4-iteration-2.md) | Why gate G4 failed the first time and the second iteration |
| [docs/phase5-scaleout.md](docs/phase5-scaleout.md) | Phase 5: optional scale-out guide and limitations |
| [docs/phase6-scenarios.md](docs/phase6-scenarios.md) | Phase 6: scenarios, shapes, variation families, use-case presets, keep and vary search, G6 results |
| [docs/reference-lerobot-v3.md](docs/reference-lerobot-v3.md) | Reference notes on the LeRobot v3 dataset format used by the export |
