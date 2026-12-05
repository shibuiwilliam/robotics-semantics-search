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
| R-13 | Phase 6 changes break legacy corpora, indexes or the G3/G4 evidence | L / H | D-063: no document schema or manifest change (only `mjcf_entities` becomes filterable); new index names only; legacy fingerprint and top-10 regression checks in G6 | P6-01, P6-03 |
| R-14 | New tasks give a poor success/failure balance or unstable contacts (insertion, stacking) | M / M | 40-episode probe per task in the acceptance; quotas and coverage report; tune ranges before `bench-diverse` | P6-A3, P6-D2 |
| R-15 | More axes and vocabulary raise router misparses (shapes, materials, negations) | M / M | Hard query set (60 EN, 60 JA) written before the code; negations kept as notes | P6-C2 |
| R-16 | Variation-family ground truth leaks into ranking features and inflates metrics | L / M | D-063: no LTR work in Phase 6; family ids live only in `controller_params` and never become features (B-69 must keep this) | P6-01 |
| R-17 | `bench-diverse` exceeds the time or disk budget (estimate about 1 h and 19 GB) | M / M | Size and budget approved at `P6-00`; CI-scale `bench-diverse-tiny` first; measure and record before scaling | P6-F1, P6-F2 |

## Blockers (BLOCKED tasks)
As of 2026-12-01 (details and resume commands in [handoff.md](handoff.md)):

| Tasks | Blocker |
| :--- | :--- |
| G3, P4-00 | no valid latency measurement (host never quiet) |
| P4-13 | ADR-0019 not yet accepted; Q-13 |

G4 is no longer blocked: the second iteration is open (D-048), and it still depends on G3.

## Decisions requested from the user
| # | Decision | Needed by | Default if no answer |
| :--- | :--- | :--- | :--- |
| Q-1 | Approve the Tier 2 judge API run and its budget (cost estimate will be shown) | before P3-06 | local judge only |
| Q-2 | Approve optional API baseline sample for captioner bake-off (≤ 20 samples) | before P2-S3 | skip baseline |
| Q-3 | Go/no-go for each Phase 5 item (needs Docker, a CUDA host, or extra services) | **answered 2026-11-30 (D-042, D-043): start now; Docker approved; SeaweedFS replaces MinIO; MJX on CPU, CUDA acceptance BLOCKED** | - |
| Q-5 | Phase 2 model downloads (about 9 GB total, each under 2 GB: multilingual-e5-small/base, paraphrase-multilingual-MiniLM, siglip-base, siglip2-base, Qwen2-VL-2B 4bit, Qwen2.5-1.5B/3B 4bit, chronos-t5-tiny) and pinning the bake-off winners in `configs/providers.yaml` | **answered 2026-11-28: approved (full set; providers.yaml pinning approved)** | n/a |
| Q-6 | Tier 2 judge for P3-06 (independent labels) | **answered 2026-11-28: local 7B class (Qwen2.5-7B-Instruct-4bit, MLX, ~4.3 GB download and the `judge` pin in `configs/providers.yaml` approved; no API)** | - |
| Q-7 | **Gate G3 is not passed** (final evaluation p3-eval-27ad7be18ac4: scene/anomaly/sim FAIL, mining CONDITIONAL; two review/fix cycles used). Decide: (a) stop Phase 3 here and record G3 as failed with the findings, (b) authorise a further iteration (candidates: a stronger Tier 2 judge via API or a larger local model, visual-intent and waveform Tier 2 queries, DTW window fix B-31, rank-based MMR, training on a richer label mix), (c) change the G3 acceptance rule itself (for example accept Tier 1 evidence with weak Tier 2 evidence, or relax the absolute targets that the ADR shows are unattainable_on_corpus): only the user may change a gate; also accept or reject the CONDITIONAL mining verdict and the documented deviations | before Phase 4 | RESOLVED 2026-11-29 by the user: option (c), see D-035 / ADR-0012 |
| Q-8 | **Gate G4 FAILED and G3 latency is unmeasured** (D-041): both shipped profiles serve RRF after automatic demotion. Decide how to proceed: stop and record; or a new iteration (a new fresh set is required, both closed; root cause of `rule_relearning` for mining and of the anomaly Tier 2 harm first); and when and how to measure latency on a quiet host | before any further Phase 4 / 5 work | **answered 2026-12-01 (D-048): improve (new iteration); latency waits for the user** |
| Q-9 | Phase 5 cannot close without `P5-B2`: provide a Linux + NVIDIA CUDA host, or decide to drop the item | before G5 | **answered 2026-12-01 (D-047): no host; `P5-B2` dropped** |
| Q-10 | Mining cannot pass G4 honestly with the current labels (D-049): (a) keep it on filter plus RRF and take it out of G4, (b) define new labels, or (c) stop the iteration and keep G4 failed | before P4-13 | **answered 2026-12-01 (D-050): a** |
| Q-11 | Accept the improvement set to be fixed in one ADR before a new fresh set: Japanese RRF baseline, anomaly text-only training queries and feature constraints, a stricter null-model condition, report-only diagnostics | before P4-13 | **answered 2026-12-01 (D-051): yes, with the stricter condition** |
| Q-12 | Long judging run for the new fresh set (estimate about 30 to 55 min per 100 anomaly queries) | before P4-16 | **answered 2026-12-01 (D-051): local jobs up to 2 h and 20 GB approved** |
| Q-13 | ADR-0019 "Open and needs the user". To confirm before implementation: item 5 (appending the new corpus to the shared catalog, bench-medium rows unchanged, is not a modification; otherwise `P4-16` waits for G3) and item 6 (code refuses restoring a demoted mining model, also by the user). Items 1 to 4 and 7 keep their stated defaults unless changed | before P4-14 | **answered 2026-12-02 (D-055): item 6 confirmed, item 5 settled by order** |
| Q-4 | Commit/branch workflow (A-7): commit/branch workflow: Phases 0 and 1 committed and merged to main on 2026-11-28; one branch per phase (`phase-2-annotation-search` now); commits and pushes only on the user's request | resolved | commit only on request |

| Q-14 | Phase 6 go (D-062): scope, the 8-scenario catalog, the 6 use-case presets, the `bench-diverse` size and job budget (about 1 h and 19 GB estimated), and whether Docker Vespa may be started for the `P6-C1` contract run | before `P6-00` | **answered 2026-12-05: approved with the lean directive (D-063)** |
