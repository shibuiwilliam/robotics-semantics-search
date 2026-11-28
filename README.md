# RoboSearch

RoboSearch generates synthetic robot-manipulation episodes with MuJoCo (500 Hz telemetry plus 30 fps multi-view video), annotates them with deterministic physics facts, and searches them with hybrid retrieval (parameter filters, BM25F, vector search and exact time-series DTW), reranked by one requirement-specific LightGBM Learning-to-Rank model per use-case profile. It is developed and run primarily on a MacBook (Apple Silicon, macOS).

## Status

Phase 0 (skeleton, contracts, local tooling) is **complete**. Gate G0 passed on 2026-11-28. The contracts (schemas, the provider, index and reranker Protocols, and settings) are frozen. The next step is Phase 1: synthetic data generation and the data lake. The live task board, gates and progress log are in [PLAN.md](PLAN.md).

What exists today:

- Frozen contracts and contract fixtures (see [tests/fixtures/README.md](tests/fixtures/README.md)).
- Mock providers: deterministic, no model, no network.
- An API guard that is budgeted and fail-closed. The price table `configs/api_prices.yaml` ships empty on purpose (see [Local-first by default](#local-first-by-default)).
- Storage URI and lake path helpers, a resumable run manifest and a machine-wide heavy-job lock.
- The `robosearch` CLI skeleton.
- A roster of 13 subagent definitions in `.claude/agents/`.
- Import-linter layer contracts.

No simulator, pipeline, search or ranking stage is implemented yet.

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

The default test run is hermetic: no network, no API calls and no Docker. Tests marked `api`, `gpu`, `vespa` or `models` are excluded by default (see `pyproject.toml`).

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

## Planned pipeline stages (not implemented yet)

The CLI stubs `pass1`, `pass2`, `annotate`, `index` and `train` exist. Each prints `... is not implemented yet (planned in PLAN.md ...)` to stderr and exits 0. `serve` is not yet a CLI command.

- `pass1`: scripted physics rollouts written to Zarr telemetry (planned P1-08)
- `pass2`: selective RGB/Depth/Segmentation rendering to short-GOP MP4 (planned P1-10)
- `annotate`: physics events, SAX tokens, template and VLM captions, embeddings (planned P2-09)
- `index`: build the local hybrid index with a manifest (planned P2-09, P2-10)
- `train`: per-profile LightGBM LambdaMART training (planned P3-07)
- `serve`: FastAPI search API bound to 127.0.0.1 (planned P2-16)

## Local-first by default

The default is local-first: no Docker, no network and no API key are needed for development or the planned local runs (CLAUDE.md sections 2.1 and 2.2). Calls to cloud LLM APIs are opt-in, allowlisted and budgeted (CLAUDE.md section 2.2). An API call needs all of the following:

- opt-in: `--allow-api` or `ROBOSEARCH_ALLOW_API=1`;
- an API-tier task in `configs/providers.yaml` (the shipped file maps every task to `mock`);
- current prices for the model filled in `configs/api_prices.yaml`. The file ships empty on purpose: nothing in the repository invents a vendor price, and a call without a price is refused;
- an API key from the environment or the gitignored `.env`, and a budget: the task's `budget_usd` is capped by `ROBOSEARCH_API_BUDGET_USD` (default $5).

Index embeddings (`text_embed`, `video_embed`, `ts_embed`) can never use the API tier.

## Documentation map

| Document | What it contains |
| :--- | :--- |
| [CLAUDE.md](CLAUDE.md) | Engineering spec: targets, architecture, invariants, gates, commands |
| [PLAN.md](PLAN.md) | Plan hub: dashboard, roadmap, ADR registry |
| [docs/plans/](docs/plans/README.md) | Task boards per phase, decisions, risks, progress logs |
| [IDEATION.md](IDEATION.md) | Background and rationale (CLAUDE.md is authoritative where they differ, section 12) |
| [docs/decisions/README.md](docs/decisions/README.md) | Architecture decision records (ADRs) and how to write them |
| [docs/decisions/0001-reranker-injection.md](docs/decisions/0001-reranker-injection.md) | ADR-0001: Reranker injection (L4 defines the Protocol, L5 implements, L6 wires) |
| [docs/decisions/0010-recall-request-and-candidate-contract.md](docs/decisions/0010-recall-request-and-candidate-contract.md) | ADR-0010: RecallRequest, QueryVectorKey and the candidate/log contract |
| [tests/fixtures/README.md](tests/fixtures/README.md) | Contract fixtures: what is real, what dangles, how they are generated and checked |
| [.claude/agents/](.claude/agents/) | Roster of 13 subagent definitions for the development workflow |
| [docs/benchmarks.md](docs/benchmarks.md) | Measured capacity, throughput, latency and ranking numbers |

License: see [LICENSE](LICENSE).
