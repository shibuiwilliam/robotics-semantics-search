# Benchmarks

Measured numbers for RoboSearch. Targets come from CLAUDE.md section 1.3 and the gates in section 7; the capacity estimates in CLAUDE.md section 2.4 are replaced here by measured values at gate G1 (PLAN task P1-16).

**Status: Phase 1 measurements recorded (G1). Phase 2/3 tables are still empty.**

Rules for filling this file:

- Every measured cell gets the date (YYYY-MM-DD), the exact command, and the PLAN task id that produced it.
- Numbers are copied from raw command output, not estimated. Cells stay `—` until measured.
- Measurements are taken on the reference machine below, under the heavy-job lock (CLAUDE.md section 10.6), for benchmark corpora of the sizes in CLAUDE.md section 1.4.

## Reference machine

| Item | Value |
| :--- | :--- |
| Chip | Apple M5 Max (arm64) |
| CPU cores | 18 physical, 18 logical |
| Unified memory | 128 GB (137,438,953,472 B) |
| OS | macOS 27.0.1 |
| MuJoCo | 4.0.1 |
| zarr | 3.4.2 |
| Python | 3.12.9 |
| ffmpeg | 8.1.1 |
| Free disk | ~950 GB (measured 2026-11-27) |

Source: CLAUDE.md section 2.1 (chip, cores, memory, free disk). The OS build and the software versions are from raw command output recorded 2026-11-28. Update this block if the machine changes.

## Which task and gate fill each table

| Table | Filled by | Gate |
| :--- | :--- | :--- |
| Benchmark corpus builds | P1-12 and P1-15, then P1-16 (doc-writer) | G1 |
| Capacity | P1-15 (log-collector), then P1-16 (doc-writer) | G1 |
| Throughput | P1-15, then P1-16 | G1 |
| Index spike latency and memory | P2-S1 (recorded in ADR-0002) | G2 |
| Search latency per profile | P3-12 (evaluator); DTW budget in P3-01 | G3 |
| Ranking metrics per profile | P3-12, then P3-14 | G3 |

## Benchmark corpus builds

Corpus sizes and time budgets are from CLAUDE.md section 1.4.

| Name | Episodes | Rendered | Wall s, total (Pass 1 / Pass 2) | Success rate | Failure modes | balance_ok | Fingerprint (first 16 hex) | Date | Command | Task |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bench-tiny` | 20 | 2 | 15.47 s (Pass 1 4.611 s / Pass 2 8.807 s); budget < 1 min | 10/20 = 0.50 | collision=2, drop=2, none=10, slip=5, timeout=1 | True | 4627f797870d8fa3 | 2026-11-28 | `uv run --no-sync robosearch --data-dir <fresh dir> corpus build bench-tiny` | P1-12, P1-15 |
| `bench-small` | 200 | 20 | 64.60 s (Pass 1 16.51 s / Pass 2 41.52 s); budget < 10 min | 106/200 = 0.53 | collision=14, drop=26, none=106, slip=49, timeout=5 (no divergence) | True | 0879f26f4fc558c5 | 2026-11-28 | `uv run --no-sync robosearch --data-dir <fresh dir> corpus build bench-small` | P1-12, P1-15 |
| `bench-medium` | 2,000 (configured, seed 1003) | — | — (not built in Phase 1; budget < 1 h) | — | — | — | — | — | — | — |

Notes:

- The bench-tiny wall time was measured with `/usr/bin/time -p`. The orchestrator rebuilt bench-tiny into a second fresh data dir and got the same fingerprint, 4168d7cd83662215 (pre-RV-1 value; see the change log) (13.3 s wall for each build in the orchestrator's own check; the table keeps the 15.47 s run).
- `bench-medium` is configured but was not built in Phase 1.

## Capacity

Target column = estimate from CLAUDE.md section 2.4 (assumptions: 10 s episodes, ~100 telemetry dims, 2 cameras at 320×240 @ 30 fps, 10% of episodes rendered). Measured values come from the bench-small CorpusReport (200 episodes of 8–12 s, 2 cameras at 320×240 at 30 fps, 20 of them rendered).

| Metric | Target / estimate | Measured | Date | Command | Task |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Telemetry bytes per episode (compressed) | ~0.5–1 MB (estimate) | 2,600,839 B per episode, ≈ 2.6 MB (telemetry total 520,167,814 B over 200 episodes; bench-tiny 2,600,539 B per episode) | 2026-11-28 | `uv run --no-sync robosearch --data-dir <fresh dir> corpus build bench-small` | P1-15 |
| Video bytes per camera per rendered episode | ~1–4 MB (estimate) | — per camera; both cameras together, per rendered episode: mp4 481,710 B, depth 3,681,814 B, seg 803,024 B | 2026-11-28 | `uv run --no-sync robosearch --data-dir <fresh dir> corpus build bench-small` | P1-15 |
| Segments per episode | ~25 (estimate) | — | — | — | P1-15 |
| Vector bytes per segment (float16) | ≤ ~7 KB (estimate) | — | — | — | P1-15 |
| Total bytes per 1,000 episodes | ~1.5–2.5 GB (estimate) | ≈ 3.13 GB (3,130,467 B per episode, averaged over all 200 bench-small episodes; corpus total 626,093,413 B) | 2026-11-28 | `uv run --no-sync robosearch --data-dir <fresh dir> corpus build bench-small` | P1-15 |
| Total bytes for a 20,000-episode corpus | ~40–50 GB (estimate) | ≈ 62.6 GB (extrapolated: 3,130,467 B × 20,000; excludes any search index) | 2026-11-28 | extrapolation, no command; base measurement is the bench-small build above | P1-15 |

Notes:

- The measured telemetry is larger than the estimate because Pass 1 stores qpos, qvel, qacc, ctrl, act, actuator_force, sensordata, canonical and contact_summary for 4,000–6,000 steps per episode (description of the stored arrays from CLAUDE.md section 4.1, not a new measurement).
- The measured total (≈ 3.13 GB per 1,000 episodes) is above the estimate range of 1.5–2.5 GB per 1,000 episodes. The 20,000-episode extrapolation is ≈ 62.6 GB, above the 40–50 GB estimate.
- Segments per episode and vector bytes per segment are not measurable in Phase 1. They stay `—` and are filled in Phase 2.
- `telemetry_bytes` in the CorpusReport is the on-disk size of the `telemetry.zarr` trees (Blosc zstd compressed), so the 2.6 MB per episode is the compressed size. The corpus total (626,093,413 B) is larger than the sum of the four itemised components (telemetry + mp4 + depth + seg = 619,498,753 B); the remaining 6,594,660 B are lake files the report does not itemise (for example `model.xml` and `ground_truth.json` per episode).

## Throughput

| Metric | Target | Measured | Date | Command | Task |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Pass 1 episodes per hour (simple scenes) | ≥ 10,000 episodes/h (CLAUDE.md section 2.4) | ≈ 43,600 episodes/h at the default worker count (16): bench-small, 200 episodes in 16.51 s (0.0826 s/episode). With 2 workers: 9,283 episodes/h (0.39 s/episode) and 9,674 episodes/h (0.37 s/episode), measure20 config, 20 episodes per run | 2026-11-28 | `uv run --no-sync robosearch --data-dir <fresh dir> corpus build bench-small`; `robosearch --data-dir <dir> --workers 2 pass1 --config configs/sim/pass1/measure20.yaml --run-id m20` | P1-15 |
| Render fps, 1 worker | none set; recorded by the spike | 114 and 113 frames/s (single process, glfw, two runs; real Franka scene built by the MJCF builder, 320×240, RGB+depth+seg per frame). A second pair of single-process runs labelled `cgl` gave 113 and 108 frames/s | 2026-11-28 | scratch benchmark script of the P1-10 agent under the heavy lock (not preserved); reproducible numbers are the Pass 2 CLI rows below | P1-10 |
| Render fps, 2 workers | none set; recorded by the spike | 137.7 frames/s (Pass 2 CLI, 4 episodes, 2,426 frames, 17.6 s wall; includes worker startup) | 2026-11-28 | `robosearch --data-dir <dir> --workers 2 pass2 --run-id m20 --max-render 4` | P1-15 |
| Render fps, 8 workers | none set; recorded by the spike | 208.7 frames/s (default worker count of 8; Pass 2 CLI, 4 episodes, 2,426 frames, 11.6 s wall; includes worker startup) | 2026-11-28 | `robosearch --data-dir <dir> pass2 --run-id m20 --max-render 4` | P1-15 |
| Zarr 2.0 s slice read, bench-small (ms) | < 10 ms (G1; CLAUDE.md section 7) | Warm reader handle, all nine 500 Hz arrays, 200 reads: median 3.27 ms, p95 8.08 ms, max 13.26 ms | 2026-11-28 | script inline in the P1-15 log (docs/plans/log-phase-1.md) | P1-01, P1-15 |
| Video seek to an arbitrary time (ms) | < 100 ms (P1-02 acceptance) | Seek and decode of a 1 s window at 320×240, bench-small rendered episodes, 48 reads: median 28.69 ms, p95 32.23 ms, max 51.14 ms | 2026-11-28 | script inline in the P1-15 log (docs/plans/log-phase-1.md) | P1-02, P1-15 |

Notes:

- **Not an idle machine.** Latency and throughput numbers were collected while other agent processes were running (load averages 5.1 / 7.0 / 7.9 during collection). Treat them as loaded-machine figures.
- All timed commands ran under `uv run --no-sync python scripts/heavy_lock.py -- <command>`. The commands in the table are shown without this wrapper.
- The measure20 config pins `workers: 2`. Its episodes-per-hour figures are as printed by the CLI and were not recomputed from the wall-clock totals (7.8 s and 7.4 s for 20 episodes). The 2-worker figures (9,283 and 9,674 episodes/h) are just under the 10,000 target; the default worker count meets it.
- The 1-worker row measures the render loop in one process without worker startup. The 2- and 8-worker rows come from the Pass 2 CLI and include worker startup, so the rows are not like-for-like. Frame counts include both cameras. Pass 2 output bytes for the same 4 episodes: mp4 1,946,208; depth 14,702,021; seg 3,309,600.
- Real scenes are about 4× slower per frame than the toy scene in ADR-0007 (488 fps single process, 1,197 fps at 4 workers) (P1-10 finding). See [ADR-0007](decisions/0007-macos-render-process-model.md). End-to-end through `render_episode`, including ffmpeg and Zarr, the real scene gave 70–76 camera-frames/s (P1-10).
- The former "Render fps, 4 workers" row was replaced by the 2- and 8-worker rows. The 4-worker real-scene figure was not measured.
- **G1 Zarr target (< 10 ms).** Met by the warm-handle median (3.27 ms) and p95 (8.08 ms). Not met by the warm maximum (13.26 ms, loaded machine) and the cold one-shot open+read (40 reads: median 14.23 ms, p95 19.86 ms, max 51.80 ms), which are above 10 ms.
- `canonical_50hz` 2.0 s window, warm handle, 200 reads (bench-small): median 0.98 ms, p95 1.90 ms, max 2.33 ms. Script inline in the P1-15 log (docs/plans/log-phase-1.md).
- Earlier checks, for context: the orchestrator's own probe gave a warm median of 2.87 ms (max 9.59 ms) on a 10 s episode of 5,000 steps. The P1-11 independent suite gave a median of 3.0 ms. command: `ROBOSEARCH_WORKERS=2 uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/sim_smoke -q -p no:cacheprovider` (78 passed, 2026-11-28, orchestrator re-run).
- Segments and vector sizes are not in this table because they are not measurable in Phase 1.

## Search latency per profile

Latency is measured on bench-medium (CLAUDE.md section 1.4) on the reference machine. Targets from CLAUDE.md section 1.3. `training_data_mining` has no latency target in section 1.3.

| Profile | Percentile | Target | Measured | Date | Command | Task |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `scene_discovery` | p50 | none set | — | — | — | P3-12 |
| `scene_discovery` | p95 | < 300 ms | — | — | — | P3-12 |
| `sensor_anomaly_debug` (with DTW) | p50 | none set | — | — | — | P3-12 |
| `sensor_anomaly_debug` (with DTW) | p95 | < 800 ms | — | — | — | P3-12 |
| `training_data_mining` | p50 | none set | — | — | — | P3-12 |
| `training_data_mining` | p95 | none set | — | — | — | P3-12 |
| `sim_config_match` | p50 | none set | — | — | — | P3-12 |
| `sim_config_match` | p95 | < 150 ms | — | — | — | P3-12 |
| DTW reranking, 200 candidates (incl. slice reads) | total | < 250 ms | — | — | — | P3-01 |

## Ranking metrics per profile

Labels: Tier 1 = physics Silver labels; Tier 2 = LLM-judge labels (CLAUDE.md section 4.6). CLAUDE.md section 4.6 requires NDCG and MRR to be reported for each tier separately, on held-out episodes; the section 1.3 targets are not tiered, so they are recorded per tier here. Each profile must beat the unweighted RRF baseline on NDCG@10 and MRR on both tiers (CLAUDE.md section 7, Phase 3). Metric definitions for diversity and corrupted rollouts are in ADR-0009 (P3-12). Where the spec does not name a tier, the Tier cell says "not specified".

| Profile | Metric | Tier | Target | Measured | Date | Command | Task |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `scene_discovery` | NDCG@10 | 1 | ≥ 0.80 | — | — | — | P3-14 |
| `scene_discovery` | NDCG@10 | 2 | ≥ 0.80 | — | — | — | P3-14 |
| `sensor_anomaly_debug` | Recall@50 | not specified | ≥ 0.90 | — | — | — | P3-12 |
| `sensor_anomaly_debug` | MRR | 1 | ≥ 0.75 | — | — | — | P3-14 |
| `sensor_anomaly_debug` | MRR | 2 | ≥ 0.75 | — | — | — | P3-14 |
| `training_data_mining` | Diversity gain vs unranked | not specified | ≥ +20% | — | — | — | P3-12 |
| `training_data_mining` | Corrupted rollouts in top-K | not specified | 0% | — | — | — | P3-12 |
| `sim_config_match` | Parameter MAE | not specified | within tolerance (tolerance value not yet defined in CLAUDE.md) | — | — | — | P3-12 |
| All profiles | NDCG@10 and MRR vs unweighted RRF | 1 and 2 | must win on both tiers | — | — | — | P3-14 |

## Change log

| Date | Change | Task |
| :--- | :--- | :--- |
| 2026-11-27 | Template created; no measurements | P0-14 |
| 2026-11-28 | Phase 1 measurements recorded (capacity, throughput, corpus builds); render fps rows changed from 4 workers to 2 and 8 workers (the 4-worker real-scene figure was not measured) | P1-16 |
| 2026-11-28 | Zarr 2.0 s slice read row relabelled from bench-tiny to bench-small (the corpus that was measured) | P1-16 |
| 2026-11-28 | Post-RV-1 re-measurement: corpus fingerprints changed (contact_summary col 7 and physics_stability_score follow the shared collision classifier; Pass 1 identity and layout version 3 cover controller/descriptor/scene inputs) to bench-tiny 4627f797870d8fa3 and bench-small 0879f26f4fc558c5, each identical across fresh data dirs (bench-tiny x2, bench-small x2); outcome counts unchanged (bench-tiny 10/20, bench-small 106/200, same failure modes); bytes per episode 3,137,377 B (was 3,130,467 B). Wall times of that re-run (bench-small Pass 1 29.2 s and 31.8 s, Pass 2 51.9 s and 66.6 s) are NOT comparable: another project's agents were using about 800% CPU (load average 14-29), so the quiet-machine timings above remain the reference | RV-1 / G1 |
