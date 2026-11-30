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
As of 2026-12-01 (details and resume commands in [handoff.md](handoff.md)):

| Tasks | Blocker |
| :--- | :--- |
| P3-14 | not every profile beats RRF on both tiers; scene and sim serve RRF (ADR-0012); follows from Q-8 |
| G3, P4-00 | no valid latency measurement (host never quiet) |
| G4 | G4 FAIL (D-041); Q-8 |
| P5-B2, G5 | no Linux + NVIDIA CUDA host; Q-9 |

## Decisions requested from the user
| # | Decision | Needed by | Default if no answer |
| :--- | :--- | :--- | :--- |
| Q-1 | Approve the Tier 2 judge API run and its budget (cost estimate will be shown) | before P3-06 | local judge only |
| Q-2 | Approve optional API baseline sample for captioner bake-off (≤ 20 samples) | before P2-S3 | skip baseline |
| Q-3 | Go/no-go for each Phase 5 item (needs Docker, a CUDA host, or extra services) | **answered 2026-11-30 (D-042, D-043): start now; Docker approved; SeaweedFS replaces MinIO; MJX on CPU, CUDA acceptance BLOCKED** | - |
| Q-5 | Phase 2 model downloads (about 9 GB total, each under 2 GB: multilingual-e5-small/base, paraphrase-multilingual-MiniLM, siglip-base, siglip2-base, Qwen2-VL-2B 4bit, Qwen2.5-1.5B/3B 4bit, chronos-t5-tiny) and pinning the bake-off winners in `configs/providers.yaml` | **answered 2026-11-28: approved (full set; providers.yaml pinning approved)** | n/a |
| Q-6 | Tier 2 judge for P3-06 (independent labels) | **answered 2026-11-28: local 7B class (Qwen2.5-7B-Instruct-4bit, MLX, ~4.3 GB download and the `judge` pin in `configs/providers.yaml` approved; no API)** | - |
| Q-7 | **Gate G3 is not passed** (final evaluation p3-eval-27ad7be18ac4: scene/anomaly/sim FAIL, mining CONDITIONAL; two review/fix cycles used). Decide: (a) stop Phase 3 here and record G3 as failed with the findings, (b) authorise a further iteration (candidates: a stronger Tier 2 judge via API or a larger local model, visual-intent and waveform Tier 2 queries, DTW window fix B-31, rank-based MMR, training on a richer label mix), (c) change the G3 acceptance rule itself (for example accept Tier 1 evidence with weak Tier 2 evidence, or relax the absolute targets that the ADR shows are unattainable_on_corpus): only the user may change a gate; also accept or reject the CONDITIONAL mining verdict and the documented deviations | before Phase 4 | RESOLVED 2026-11-29 by the user: option (c), see D-035 / ADR-0012 |
| Q-8 | **Gate G4 FAILED and G3 latency is unmeasured** (D-041): both shipped profiles serve RRF after automatic demotion. Decide how to proceed: stop and record; or a new iteration (a new fresh set is required, both closed; root cause of `rule_relearning` for mining and of the anomaly Tier 2 harm first); and when and how to measure latency on a quiet host | before any further Phase 4 / 5 work | open |
| Q-9 | Phase 5 cannot close without `P5-B2`: provide a Linux + NVIDIA CUDA host, or decide to drop the item | before G5 | open; G5 stays BLOCKED |
| Q-4 | Commit/branch workflow (A-7): commit/branch workflow: Phases 0 and 1 committed and merged to main on 2026-11-28; one branch per phase (`phase-2-annotation-search` now); commits and pushes only on the user's request | resolved | commit only on request |

