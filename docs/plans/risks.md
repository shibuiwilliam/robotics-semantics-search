# 6. Risks, blockers & decisions needed from the user

## Risk register
| # | Risk | Likelihood / impact | Mitigation | Owner task |
| :--- | :--- | :--- | :--- | :--- |
| R-1 | GLFW offscreen rendering misbehaves in multiple spawned workers on macOS | M / H | Spike first; fallback: single render process with sequential shards, or a Linux container for rendering | P1-S1 |
| R-2 | Scripted controllers yield poor success/failure balance | M / H | Tune DR ranges; acceptance bounds; split Franka and UR5e | P1-07a |
| R-3 | tantivy lacks needed phrase/filter behaviour | M / M | Capability spike with documented fallbacks (LanceDB, DuckDB FTS/VSS) | P2-S1 |
| R-4 | Local VLM captions contradict physics facts or are too slow | M / M | Post-check with template fallback; caption only eligible segments | P2-S3, P2-06 |
| R-5 | DTW over 200 candidates misses 250 ms | M / M | `canonical_50hz` array, numba, band constraint, concurrent reads | P3-01 |
| R-6 | Silver-label circularity inflates metrics | H / H | Leakage report; independent Tier 2 set; report both | P3-04, P3-12 |
| R-7 | pyright strict friction with mujoco, numba, zarr | H / L | Thin typed wrappers; per-module overrides recorded | P0-01 |
| R-8 | Zarr v2/v3 API drift | M / M | Pin major version in `pyproject.toml`; wrapper in `zarr_store.py` | P1-01 |
| R-9 | Parallel agents oversubscribe CPU/memory or burn tokens | M / M | Caps and heavy lock (CLAUDE.md §10.6); Haiku for mechanical tasks | all |
| R-10 | MPS vs CPU numerical differences break parity tests | L / M | Parity tests pin device cpu; features use stored vectors | P3-09 |
| R-11 | Disk growth beyond budget | L / M | Capacity numbers measured at G1; corpus caps in configs | P1-15 |
| R-12 | PLAN.md drifts from reality | M / M | Single writer; `plan_status.py --check` after each edit; evidence-based DONE | orchestrator |

## Blockers (BLOCKED tasks)
_None._

## Decisions requested from the user (none block Phase 1 wave 1A)
| # | Decision | Needed by | Default if no answer |
| :--- | :--- | :--- | :--- |
| Q-1 | Approve the Tier 2 judge API run and its budget (cost estimate will be shown) | before P3-06 | local judge only |
| Q-2 | Approve optional API baseline sample for captioner bake-off (≤ 20 samples) | before P2-S3 | skip baseline |
| Q-3 | Go/no-go for each Phase 5 item (needs Docker, a CUDA host, or extra services) | after G4 | not started |
| Q-4 | Commit/branch workflow (A-7): Phases 0 and 1 are complete and still uncommitted (only the initial commit exists). Suggest one branch per phase and a commit of the Phase 0 + Phase 1 tree now | **due now** (Phase 1 complete) | commit only on request |

