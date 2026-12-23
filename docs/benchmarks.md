# Benchmarks

Measured numbers for RoboSearch. Targets come from CLAUDE.md section 1.3 and the gates in section 7; the capacity estimates in CLAUDE.md section 2.4 are replaced here by measured values at gate G1 (PLAN task P1-16).

**Status: Phase 1 (G1) and Phase 2 (G2) measurements recorded. Phase 3: current final evaluation `p3-eval-cf330fdf543c` (the fifth test-split look), judged under the revised rule ADR-0012 rev1. Quality side: `sensor_anomaly_debug` and `training_data_mining` PASS(rev1) and shipped; `scene_discovery` and `sim_config_match` serve the RRF order (`rrf_fallback`). The rev1 G3 quality line is `pass`. **G3 is closed on 2026-12-04**: the latency and DTW items are met by one valid measurement under rule `adr-0020-v1` (section "Latency, valid measurement (2026-12-04)"). The 2026-11-29 latency blocks were invalid (host load above 2.0) and are superseded. The previous final run `p3-eval-27ad7be18ac4` (G3 FAIL under ADR-0009) and the earlier runs are kept as history. See the section "Phase 3 exact TS reranking, features, labels and evaluation (bench-medium)".**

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
| Segments per episode | ~25 (estimate) | 22.2 (4,438 segments over 200 bench-small episodes: 3,499 `sliding_2s` + 939 `event_phase`) | 2026-11-28 | `uv run --no-sync robosearch index --run-id bench-small --index-name bench-small-v2 --json` | P2-09f1 |
| Vector bytes per segment (float16) | ≤ ~7 KB (estimate) | ≈ 2.0 KB on average (text 768 d + motion 80 d for every segment = 1.7 KB; wrist and third-person video 768 d only for the 455 segments of the 20 rendered episodes; 8.92 MB of vectors over 4,438 segments). Whole index directory (DuckDB + tantivy + vectors) 19,207,383 B ≈ 4.3 KB per segment, ≈ 96 KB per episode | 2026-11-28 | same command; sizes from the index report (`index_bytes`) | P2-09f1 |
| Total bytes per 1,000 episodes | ~1.5–2.5 GB (estimate) | ≈ 3.13 GB (3,130,467 B per episode, averaged over all 200 bench-small episodes; corpus total 626,093,413 B) | 2026-11-28 | `uv run --no-sync robosearch --data-dir <fresh dir> corpus build bench-small` | P1-15 |
| Total bytes for a 20,000-episode corpus | ~40–50 GB (estimate) | ≈ 62.6 GB (extrapolated: 3,130,467 B × 20,000; excludes any search index) | 2026-11-28 | extrapolation, no command; base measurement is the bench-small build above | P1-15 |

Notes:

- The measured telemetry is larger than the estimate because Pass 1 stores qpos, qvel, qacc, ctrl, act, actuator_force, sensordata, canonical and contact_summary for 4,000–6,000 steps per episode (description of the stored arrays from CLAUDE.md section 4.1, not a new measurement).
- The measured total (≈ 3.13 GB per 1,000 episodes) is above the estimate range of 1.5–2.5 GB per 1,000 episodes. The 20,000-episode extrapolation is ≈ 62.6 GB, above the 40–50 GB estimate.
- Segments per episode and vector bytes per segment were measured in Phase 2 on the bench-small index (rows above): the index adds ≈ 96 KB per episode (≈ 0.1 GB per 1,000 episodes at 10% rendered), small next to the ≈ 3.1 GB per 1,000 episodes of the lake.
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

## Phase 2 annotation, index and search (bench-small, local backend)

Measured on the reference machine at Gate G2 (2026-11-28) with the pinned models (e5-base, SigLIP2 base, summary-statistics ts embedder; VLM captions off). Latency here is on bench-small (4,438 segments), not on bench-medium, so it does not fill the table below (P3-12).

| Metric | Measured | Command |
| :--- | :--- | :--- |
| Annotate (events, SAX, stats, template captions EN/JA), 200 episodes | 11.5 s wall, 0.058 s per episode, 4,438 segments | `uv run --no-sync robosearch annotate --run-id bench-small` |
| Index build (embed + feed), 200 episodes | 98.5 s wall (embedding 90.7 s, feed 4.0 s), 45 segments/s, peak RSS 1.8 GB, 0 rejected | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync robosearch index --run-id bench-small --index-name bench-small-v2` |
| Search, warm (EN/JA example queries, 1–5 legs) | 19–67 ms per query on the local backend | e2e probe over `data/index/bench-small-v2` |
| Search, first query of a process | ≈ 15 s (e5-base weight load) | same probe |

Note: a real-model run takes the first-query cost once per process; the API server pays it at start-up when the text embedder is built lazily.

## Search latency per profile

Latency is measured on bench-medium (CLAUDE.md section 1.4) on the reference machine. Targets from CLAUDE.md section 1.3. `training_data_mining` has no latency target in section 1.3.

The valid measurement of 2026-12-04 (run `p3-eval-cf330fdf543c`, `latency_valid: true`, rule `adr-0020-v1`) fills the cells below. The Phase 3 latency values of runs `p3-eval-27ad7be18ac4` and `p3-eval-cf330fdf543c` (2026-11-29 blocks) were **not valid** (`latency_valid: false`, host load above 2.0, ADR-0009 D3, ADR-0012 D-4); they are superseded and listed in the Phase 3 section below.

| Profile | Percentile | Target | Measured | Date | Command | Task |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `scene_discovery` | p50 | none set | 68.7 ms | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |
| `scene_discovery` | p95 | < 300 ms | 155.1 ms (met) | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |
| `sensor_anomaly_debug` (with DTW) | p50 | none set | 68.4 ms | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |
| `sensor_anomaly_debug` (with DTW) | p95 | < 800 ms | 202.4 ms (met) | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |
| `training_data_mining` | p50 | none set | 62.5 ms | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |
| `training_data_mining` | p95 | none set | 107.2 ms (reported) | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |
| `sim_config_match` | p50 | none set | 23.2 ms | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |
| `sim_config_match` | p95 | < 150 ms | 58.0 ms (met) | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |
| DTW reranking, 200 candidates (incl. slice reads) | warm p95 | < 250 ms | 136.4 ms (met); cold p95 270.2 ms (reported) | 2026-12-04 | `data/reports/p3-24/wait_latency_v3.sh evidence` | P4-00 (G3) |

## Ranking metrics per profile

Labels: Tier 1 = physics Silver labels; Tier 2 = LLM-judge labels (CLAUDE.md section 4.6). CLAUDE.md section 4.6 requires NDCG and MRR to be reported for each tier separately, on held-out episodes; the section 1.3 targets are not tiered, so they are recorded per tier here. Each profile must beat the unweighted RRF baseline on NDCG@10 and MRR on both tiers (CLAUDE.md section 7, Phase 3). Metric definitions for diversity and corrupted rollouts are in ADR-0009 (P3-12). Where the spec does not name a tier, the Tier cell says "not specified".

The measured values of the current final evaluation run `p3-eval-cf330fdf543c` (rev1 verdicts) and of the previous run `p3-eval-27ad7be18ac4` (ADR-0009 FAIL) are in the Phase 3 section below. This table is left as it was.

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

## Phase 3 exact TS reranking, features, labels and evaluation (bench-medium)

Measured on the reference machine (table above) with the Phase 3 pins: `intfloat/multilingual-e5-base` (text), `google/siglip2-base-patch16-224` (video), the summary-statistics time-series embedder (ADR-0006) and the local Tier 2 judge `mlx-community/Qwen2.5-7B-Instruct-4bit` at revision `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` (ADR-0011). Every row names its source: a report or manifest file, or an entry of `docs/plans/log-phase-3.md`. Where the repository does not record the exact command line, the Command cell says `not recorded` and gives the closest documented form (`form:`). `derived` marks a sum, ratio or arithmetic on a recorded value. The `generated_at` field of the final report is UTC.

### Gate status

Current status (2026-11-29, user decision D-035, ADR-0012): G3 is judged under the rule `adr-0012-rev1` on the fifth test-split evaluation `p3-eval-cf330fdf543c`. Shipped profiles: `sensor_anomaly_debug` PASS(rev1), `training_data_mining` PASS(rev1). `scene_discovery` and `sim_config_match` are `rrf_fallback`. The rev1 G3 quality line is `pass`. **G3 is closed on 2026-12-04:** quality under `adr-0012-rev1` (`pass`), and latency and DTW under `adr-0020-v1` (one valid measurement; section "Latency, valid measurement (2026-12-04)"). The 2026-11-29 latency values were invalid (ADR-0012 D-4, D-037) and are superseded. The section "Iteration 3 and the current final run" below has the numbers. The table "G3 verdict (history)" keeps the ADR-0009 verdict of the earlier final run `p3-eval-27ad7be18ac4` (G3 FAIL, fourth look). The latency and DTW values of the 2026-11-29 sections below carry `latency_valid: false`; they are superseded by the 2026-12-04 measurement.

### Iteration 3 and the current final run (`p3-eval-cf330fdf543c`)

Iteration 3 (PLAN D-033, 2026-11-29) changed code only for the defects of class (1) and chose the changes on Tier 1 validation data. Changes:

| Item | Change | Where | Source |
| :--- | :--- | :--- | :--- |
| B-30 | Text-to-video query legs (`text_to_video_wrist`, `text_to_video_third`) for text queries whose final ranking profile is `scene_discovery`. The same rule applies in serving and in collection. Pilot collection: `cos_text_video` non-zero in 47 % of rows. | `configs/search/profiles.yaml` (`video_legs`), `configs/ltr/video_legs.yaml`, `search/_orchestrator/video_legs.py` | `docs/plans/log-phase-3.md` (P3-14 entries); the three files |
| B-31 | DTW candidate windows are shifted into the episode at its boundaries instead of clipped. An unmeasured channel emits an explicit fill (`distance_fill` 4.0, equal to `cost_clip`; `xcorr_fill` 0.0) instead of 0.0. `max_window_sec` changed from 5.0 to 7.0. The 7.0 s value has no measurement in the repository (no latency or quality number for it). | `configs/search/dtw.yaml` | log P3-14 (B-31 entry); `dtw.yaml` |
| B-32 | Tie-break changed to the ADR-0009 order (RRF position, then id, as B-32 states it). The behaviour was not re-read for this section. The rest of B-32 is still open (`docs/phase3-ltr.md` section 11). | LTR reranker | log P3-14 ("B-30 serving rule + B-32 tie-break DONE") |

Chain: collection with run-id `q1000-vl-b31` (it wrote frames version `g2-s42-c251d80c1-fdb0bf2b0-q1000-kab7ce953`, all four profiles, per that version's manifest `run_id`), then `train all`, then `eval run --split val` (no test-split or Tier 2 number was looked at for the val run).

Validation run `p3-eval-val-5371c3db4a2a` (`--split val`; no verdict; Tier 1 validation split; deltas vs RRF; CIs from its `report.md`):

| Profile | Tier 1 val NDCG@10 delta [95 % CI] | Tier 1 val MRR delta [95 % CI] |
| :--- | :--- | :--- |
| `scene_discovery` | +0.1448 [+0.1019, +0.1905] | +0.1105 [+0.0398, +0.1816] |
| `sensor_anomaly_debug` | +0.1875 [+0.1275, +0.2442] | +0.1867 [+0.1129, +0.2623] |
| `training_data_mining` | +0.1440 [+0.1281, +0.1599] | +0.2770 [+0.2380, +0.3162] |
| `sim_config_match` | +0.0999 [+0.0631, +0.1395] | +0.0573 [+0.0265, +0.0932] |

The log gives the same values rounded (for example scene +0.145 / +0.111). Mining diversity gain on validation: 0.1446 (+14.5 %), corrupted 0. The validation report marks the diversity row `not_evaluable`, because the validation split computes no verdict.

Final evaluation `p3-eval-cf330fdf543c` (fifth test-split look; `quality_digest` `b265651003721461a15829aea687fe28da8df4026fa99f2c6f22ccc31f805581`; Tier 2 qrels v5 with 660 judgments appended; Tier 2 top-10 coverage 1.000 for rrf, model and masked in every profile (mining `rrf_nms_only` 0.936); `generated_at` 2026-11-28T23:17:39+00:00, UTC). Paired deltas are model minus RRF; 95 % cluster-bootstrap CIs (ADR-0009 D6). Queries / clusters: scene Tier 1 180 / 127 (NDCG), 107 / 79 (MRR), Tier 2 60 / 30 and 54 / 29; anomaly 163 / 108 and 123 / 83, Tier 2 37 / 19 and 37 / 19; sim 153 / 130 and 121 / 107, Tier 2 23 / 12 and 21 / 12; mining 199 / 126 and 196 / 126, Tier 2 23 / 13 and 17 / 11.

| Profile | T1 NDCG@10 delta [CI] | T1 MRR delta [CI] | T2 NDCG@10 delta [CI] | T2 MRR delta [CI] | Masked twin T1 NDCG / MRR delta [CI] | rule_relearning | rev1 verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `scene_discovery` | +0.1533 [+0.1106, +0.1996] | +0.0470 [-0.0366, +0.1284] (T1 not strict) | +0.0448 [+0.0077, +0.0830] | -0.0138 [-0.0842, +0.0531] | +0.0953 [+0.0584, +0.1332] / +0.0158 [-0.0612, +0.0882] | not raised | `rrf_fallback` (evidence FAIL) |
| `sensor_anomaly_debug` | +0.1103 [+0.0587, +0.1596] | +0.1254 [+0.0455, +0.1976] | +0.0003 [-0.0518, +0.0542] | -0.0257 [-0.1236, +0.0716] | +0.0834 [+0.0339, +0.1313] / +0.0799 [-0.0032, +0.1551] | not raised | PASS(rev1), shipped |
| `sim_config_match` | +0.0806 [+0.0450, +0.1190] | +0.0388 [+0.0115, +0.0728] | +0.0009 [-0.0638, +0.0660] | -0.0620 [-0.2147, +0.0614] | -0.0160 [-0.0425, +0.0106] / +0.0105 [-0.0209, +0.0422] | raised | `rrf_fallback` (evidence CONDITIONAL) |
| `training_data_mining` | +0.1481 [+0.1330, +0.1625] | +0.2843 [+0.2387, +0.3305] | +0.0154 [-0.0239, +0.0597] | +0.0150 [-0.0620, +0.1257] | +0.0473 [+0.0340, +0.0605] / +0.1688 [+0.1222, +0.2162] | not raised | PASS(rev1), shipped (Tier 2 weak) |

Tier 2 no-harm guard (rev1): the CI upper bounds are scene +0.0830 / +0.0531, anomaly +0.0542 / +0.0716, sim +0.0660 / +0.0614, mining +0.0597 / +0.1257 (NDCG@10 / MRR); all are at least 0.0, so `T2_no_harm` holds for all four. The rev1 verdicts (`verdict.adr-0012-rev1.json`): shipped `sensor_anomaly_debug` and `training_data_mining`; fallback `scene_discovery` (`T1_strict` false) and `sim_config_match` (`rule_relearning` raised). Stored `decisions.g3` = `pass`.

Per-ranker values (`report.md`; Tier 2 values are those of the condensed list):

| Profile | Ranker | T1 NDCG@10 | T1 MRR | T1 Recall_ep@50 | T2 NDCG@10 | T2 MRR |
| :--- | :--- | --: | --: | --: | --: | --: |
| `scene_discovery` | rrf (served) | 0.4932 | 0.5467 | 0.2934 | 0.7605 | 0.8690 |
| `scene_discovery` | model (not served) | 0.6464 | 0.5937 | 0.2941 | 0.8052 | 0.8551 |
| `scene_discovery` | masked | 0.5885 | 0.5626 | 0.2943 | 0.7995 | 0.8638 |
| `sensor_anomaly_debug` | rrf | 0.5057 | 0.5125 | 0.3202 | 0.7847 | 0.8883 |
| `sensor_anomaly_debug` | model (served) | 0.6160 | 0.6379 | 0.3031 | 0.7851 | 0.8626 |
| `sensor_anomaly_debug` | masked | 0.5890 | 0.5924 | 0.3089 | 0.7634 | 0.8662 |
| `sim_config_match` | rrf (served) | 0.9041 | 0.9612 | 0.2725 | 0.8175 | 0.7979 |
| `sim_config_match` | model (not served) | 0.9847 | 1.0000 | 0.2725 | 0.8183 | 0.7359 |
| `sim_config_match` | masked | 0.8881 | 0.9716 | 0.2725 | 0.7863 | 0.6598 |
| `training_data_mining` | rrf | 0.6626 | 0.7131 | 0.2182 | 0.8127 | 0.7949 |
| `training_data_mining` | model (served) | 0.8106 | 0.9974 | 0.2258 | 0.8280 | 0.8099 |
| `training_data_mining` | masked | 0.7099 | 0.8819 | 0.2209 | 0.8484 | 0.8348 |

Scene absolute NDCG fell against the previous run: the model went from 0.6829 (`p3-eval-27ad7be18ac4`) to 0.6464, and the RRF list from 0.5431 to 0.4932. D-034 attributes the change to the RRF baseline moving once the video legs run. No ablation was run, so the video-leg effect is not separated from other effects.

Absolute targets (CLAUDE.md 1.3; ADR-0009 D4, revised by ADR-0012 D-3). Fallback profiles are measured on the RRF list (`ranker` recorded in the report).

| Target | Ranker evidenced | Value | Reference values | Status in the report | Disposition |
| :--- | :--- | --: | :--- | :--- | :--- |
| `scene_discovery` NDCG@10 >= 0.80 (Tier 1 test) | rrf (served) | 0.4932 | model 0.6464 (not served); masked 0.5885 | `not_met` | known deviation, user-approved 2026-11-29 (D-037; `scene_discovery:ndcg@10`) |
| `sensor_anomaly_debug` MRR >= 0.75 (Tier 1 test) | model (served) | 0.6379 | RRF 0.5125; masked 0.5924 | `not_met` | known deviation, user-approved 2026-11-29 (D-037; `sensor_anomaly_debug:mrr`) |
| `sensor_anomaly_debug` Recall_ep@50 >= 0.90 | model | 0.3031 | RRF 0.3202; masked 0.3089; oracle 0.3348 | `unattainable_on_corpus` | known deviation, user-approved (D-3; `sensor_anomaly_debug:recall_episode@50`) |
| `sim_config_match` parameter error <= 0.10 | rrf (served) | 0.1956 | model 0.1723; masked 0.1915; oracle 0.1715 | `unattainable_on_corpus` | known deviation, user-approved (D-3; `sim_config_match:param_error`) |
| `training_data_mining` diversity gain >= +20 % | model | +13.3 % (value 0.1327; CI [0.1086, 0.1572]) | see note | `not_met` | known deviation, user-approved 2026-11-29 (D-037; `training_data_mining:diversity_gain`) |
| `training_data_mining` corrupted rollouts 0 % | model | 0 of 1,982 shown (Tier 1), 0 of 241 (Tier 2) | — | `met` | met by the serving default filter, not by the model (D-032); not a deviation, not in `approved_deviations` |
| Latency p95: scene < 300 ms, anomaly < 800 ms (with DTW), sim < 150 ms; DTW 200 candidates p95 < 250 ms | model path in the stored block (see note) | scene 172.4, anomaly 177.6, sim 66.5 ms; DTW warm 145.9 ms, cold 278.0 ms | — | `not_evaluable` (`latency_valid: false`) | NOT approved; one valid measurement is required (D-4, D-037) |

Note on the mining diversity row: the value 0.1327 is the gain over the unranked reference list `rrf_nms_only` (`report.md` labels it "gain vs unranked"; on the val run 0.3315 / 0.2896 - 1 = 0.145 reproduces the same definition). The second figure, 0.0351, is the gain over the baseline that applies the same MMR.

Note on the latency block: the stored block of `p3-eval-cf330fdf543c` records `reranker: "ltr (model)"` for scene and sim. ADR-0012 D-7.7 says those two are timed on the RRF path. The block was produced before that change (see the open items).

At the time of this update (2026-11-29) latency was NOT yet validly measured; it was validly measured on 2026-12-04 (section "Latency, valid measurement (2026-12-04)"). Every latency block read for this update had `latency_valid: false`: the blocks of `p3-eval-27ad7be18ac4` and `p3-eval-cf330fdf543c`; the earlier runs are recorded as invalid in `docs/plans/log-phase-3.md` (P3-14, P3-21, P3-23) and in D-034. The 1-minute load average at the start of the cf330 latency blocks was 14.66 (scene), 9.85 (anomaly), 14.43 (sim) and 8.57 (mining); the limit is 2.0 (ADR-0009 D3). A wait job (`data/reports/p3-24/wait_latency.log`) sampled the load every minute from 11:08 and found no quiet window in the lines it recorded (loads 5.16 to 18.65, `ok=0`, up to 11:24). **G3 was therefore not closed at that time.** The quality side is done only as the rev1 verdicts above.

Honesty clauses (ADR-0012 D-5). The revision was adopted **after five looks** at the test split (the verdict file records `evaluated_after_test_looks: 5`). It changes the verdict, not the data. The Tier 2 guard has margin zero, and with the observed CI widths it detects a harm only below about -0.05 (NDCG@10) or -0.10 (MRR). The PASS(rev1) results are a shipping decision for the current models, not an unbiased estimate of their gain. The three approvals were given after the results were known.

### Corpus, index and annotation (bench-medium)

| Step | Measured | Date | Command | Task |
| :--- | :--- | :--- | :--- | :--- |
| Corpus build | 670 s; 2,000 episodes; fingerprint `db0bf2b013722e61...` in the Tier 1 manifests and the G3 report (the P3-00 log line prints `dbc5a8f8...`, see open items) | 2026-11-28 | not recorded; form `uv run --no-sync robosearch --data-dir <fresh dir> corpus build bench-medium` | P3-00 |
| Annotate | 98 s; 44,340 segments (22.2 per episode, derived) | 2026-11-28 | not recorded; form `uv run --no-sync robosearch annotate --run-id bench-medium` | P3-00 |
| Index build | 498 s wall; 89 segments/s; peak RSS 1.76 GB; 44,340 documents, 0 rejected; `data/index/bench-medium` 193 MB; vectors: text and motion 44,340 each, video 4,537 each | 2026-11-28 | not recorded; form `uv run --no-sync robosearch index --run-id bench-medium --index-name bench-medium` | P3-00 |

Sources: `docs/plans/log-phase-3.md` (P3-00 entry); the segment count also in `data/labels/tier1/bench-medium/g2-s42-c251d80c1-fdb0bf2b0-q1000/manifest.json`.

### Label sets

Tier 1 (physics Silver labels, `ltr/_labels/tier1_rules.py`). Positives are pairs with grade >= 1 (derived: pairs minus grade-0 pairs, checked on the scene q200 counts).

| Set | Queries | Pairs | Positives | Episodes test / train / val | Date | Command | Task |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| bench-small `g2-s42-c251d80c1-f1191f478` | 360 | 676,310 | 127,442 | 39 / 117 / 44 | 2026-11-28 | not recorded (P3-04 run) | P3-04 |
| bench-medium `g2-s42-c251d80c1-fdb0bf2b0-q200` | 800 (200 per profile) | 15,234,609 (derived sum of the per-profile pairs) | 3,461,967 | 409 / 1,176 / 415 | 2026-11-29 | not recorded; form `uv run --no-sync python -m robosearch.ltr.collect tier1` | P3-16 |
| bench-medium `g2-s42-c251d80c1-fdb0bf2b0-q1000` | 4,000 (1,000 per profile) | 75,567,370 (derived) | 17,143,713 | 409 / 1,176 / 415 | 2026-11-29 | not recorded; form as above | P3-16 follow-up |

Source: `manifest.json` of each version (`counts`), and `docs/plans/log-phase-3.md` for bench-small. Test-fold queries of the final run (`report.json`, `inputs.tier1`): scene 205, sensor anomaly 258, sim_config_match 190, training_data_mining 199.

Tier 2 (LLM judge, `ltr/_labels/judge.py`). 150 hand-written queries (74 EN, 76 JA; ADR-0011). Judgments are cached per partition `mlx-community-Qwen2.5-7B-Instruct-4bit__c26a38f6a37d0a51__tier2-judge-v2s__aff82cd2__8cdc0dc01f`.

| Stage (qrels view) | Pairs judged | Failed | Wall s | s per call | Date | Source | Task |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| A (v1) | 1,764 | 0 | 1,043.2 | 0.59 | 2026-11-28 | `qrels/v4/manifest.json` (`stage_a`); ADR-0011 | P3-06 |
| B (v2) | 1,795 | 0 | 1,132.1 | 0.63 | 2026-11-29 | `qrels/v4/manifest.json` (`stage_a.stage_b_prior`) | P3-06b |
| C (v3) | 577 | 0 | 311.9 | 0.54 | 2026-11-29 | `qrels/v4/manifest.json` (`stage_a.stage_b_prior`, run `p3-eval-9b6f2c490c86`) | P3-21 |
| D (v4) | 220 | 0 | 106.1 | 0.48 (derived) | 2026-11-29 | `qrels/v4/manifest.json` (`stage_b`, run `p3-eval-aa4516423a7b`) | P3-23 |
| Total (v4) | 4,356 | 0 | 2,593.4 | — | 2026-11-29 | `qrels/v4/manifest.json`; `cost_usd` 0.0, local tier | — |

Grades of the 4,356 v4 judgments: 0 = 508, 1 = 219, 2 = 762, 3 = 2,014, 4 = 853; share >= 3 = 65.8 % (derived). The stage A counts of ADR-0011 (4,136 at v3, share 65.8 %) are a different view and are kept as recorded. Stage commands: not recorded; the runs were scripts in `data/reports/p3-06/scripts/` (`full_label_run.py`, `stage_b_run.py`), and no CLI command judges pairs.

### Serving path and DTW

| Metric | Measured | Date | Command / source | Task |
| :--- | :--- | :--- | :--- | :--- |
| Feature computation | about 69 µs per candidate, so about 21 ms per 300 candidates (derived; no 300-candidate run recorded) | 2026-11-28 | not recorded; P3-02 log | P3-02 |
| LTR rerank, 300 candidates | 21 ms without the logger; 35 ms p50 with the logger | 2026-11-28 | not recorded; P3-09 log | P3-09 |
| Feature logger overhead | p95 0.03 to 0.07 ms | 2026-11-28 | not recorded; P3-03 log | P3-03 |
| DTW, 200 candidates, warm episode cache (bench-medium probe, D-026) | 41 ms median with 8 workers; 122 ms single-thread compute; 23 to 80 ms warm in the P3-01 probe (12 planted queries among 200 candidates) | 2026-11-28 | not recorded; orchestrator probes, D-026 and P3-01 log | P3-01, D-026 |
| DTW, 200 candidates, cold (every episode read from Zarr) | 577 to 956 ms (about 5 Zarr I/O hops per episode) | 2026-11-28 | not recorded; same probe, D-026 | P3-01 (B-25) |
| DTW, final run latency block (sensor_anomaly_debug, >= 200 candidates) | warm p95 128.1 ms; cold p95 281.4 ms; `latency_valid: false` | 2026-11-29 | `p3-eval-27ad7be18ac4/report.json`, `latency` block | P3-23 |
| Replay parity | feature deviation 0.0 on 600 logged rows (60 queries) of the q1000-df1 frames; reranker score deviation 0.0 on 320 bench-medium documents | 2026-11-29 | frames `manifest.json` (`verify`); P3-09 log | P3-16, P3-09 |

### Training-frame collection (bench-medium)

Log-only collection: the RRF order is served, the features of every fused candidate are logged.

| Run | Queries | Wall | Outcome | Date | Command | Task |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| q200 (frames version not named in the log) | 800 | 95 s | 204,870 feature rows, 0 dropped, replay deviation 0 (bitwise) on 600 rows | 2026-11-29 | not recorded; form `uv run --no-sync python scripts/heavy_lock.py --timeout 1800 --label p3-16-collect -- env ROBOSEARCH_WORKERS=2 HF_HUB_OFFLINE=1 uv run --no-sync python -m robosearch.ltr.collect run` | P3-16 |
| q1000 `...-q1000-k19cf8658` | 4,000 | 327 s | ok 3,956, empty 25, skipped 19; scene 117,735 rows, anomaly 98,114, mining 120,714, sim 97,254 | 2026-11-29 | not recorded (form as above) | P3-16 follow-up |
| q1000-df1 `g2-s42-c251d80c1-fdb0bf2b0-q1000-df1` (default filters; the set the models use) | 4,000 | collect 545.6 s; total 604.2 s (open stack 18.6 s, Tier 1 12.0 s, build 14.6 s, verify 13.4 s) | ok 3,956, empty 25, skipped 19; rows 434,900 (scene 117,735, anomaly 98,114, mining 121,797, sim 97,254); verify max deviation 0.0 | 2026-11-29 | not recorded (form as above); manifest `timings_sec` | P3-19 |

The 545.6 s is the collection step alone; the 604.2 s total includes start-up and verification (manifest `timings_sec`).

### Training (LightGBM LambdaMART, val-only early stopping)

| Run | Models | Wall s | Date | Source | Task |
| :--- | :--- | :--- | :--- | :--- | :--- |
| v1 (frozen round-3 config) | 4 full, 3 masked twins, 7 MLflow runs | total 82.31 (`tune_round3.json`); the log says 80 s; the 79.6 s figure of the brief is not in the repo (open items) | 2026-11-29 | `data/reports/p3-14/tune_round3.json`; log P3-14a | P3-14a |
| v1.1 (threshold 3, label_gain [0,1,3,15,63]) | 4 full; masked twins of anomaly, sim, mining (scene empty mask at that time); 7 MLflow runs | total 74.56; per profile full + masked: scene 12.05, anomaly 14.83, mining 23.75, sim 18.53 | 2026-11-29 | `data/reports/p3-19/summary.json` (`total_wall_sec`, `train_wall_sec_full_plus_masked`) | P3-19 |

The masked twins of scene and mining were retrained after the proxy masks of P3-22; their training wall time is not recorded (open items).

### Harness runs (ADR-0009 harness, `robosearch eval run`)

| Run | Models | Result | Date | Source |
| :--- | :--- | :--- | :--- | :--- |
| `p3-eval-25cf0b376d0d` | v1; Tier 2 not evaluable (coverage 0.17 to 0.45) | 150 s wall; no verdict | 2026-11-29 | log, first model-inclusive run |
| `p3-eval-c0fba6629b5e` | v1; Tier 2 coverage 1.0 (qrels v2) | G3 FAIL (D-030) | 2026-11-29 | log; `report.json` |
| `p3-eval-a56a100d9d42` | v1.1 full models; masked twins of mining and scene from before the P3-22 proxy masks; first final run; digest `fb0e8a11...` (deterministic across two runs) | G3 FAIL | 2026-11-29 | log, P3-21 |
| `p3-eval-27ad7be18ac4` | v1.1 with the proxy-mask masked twins; Tier 2 qrels v4 (coverage 1.0 for every ranker) | G3 FAIL (history; ADR-0009 rule); `quality_digest` `6dc579b0c695b99d212718cb83dec66d7c78438cd398654141819f46cd14b757`; `generated_at` 2026-11-28T17:44:07+00:00 | 2026-11-29 | `data/reports/p3-eval/p3-eval-27ad7be18ac4/report.json` and `report.md`; log P3-23 |
| `p3-eval-val-5371c3db4a2a` | iteration 3 models (B-30, B-31, B-32); `--split val` | Tier 1 validation deltas only; no verdict; `--split val` implies no Tier 2 | 2026-11-29 | `data/reports/p3-eval/p3-eval-val-5371c3db4a2a/report.json` and `report.md`; log P3-14 |
| `p3-eval-cf330fdf543c` | iteration 3 models; fifth test-split look; Tier 2 qrels v5 (top-10 coverage 1.0 for rrf, model, masked) | G3 under `adr-0012-rev1`: quality line `pass` (shipped profiles PASS(rev1)); G3 not closed on 2026-11-29 (latency invalid; closed 2026-12-04, see the section "Latency, valid measurement (2026-12-04)"); `quality_digest` `b265651003721461a15829aea687fe28da8df4026fa99f2c6f22ccc31f805581`; ADR-0009 `decisions.g3` `fail` stored in `report.json` | 2026-11-29 | `data/reports/p3-eval/p3-eval-cf330fdf543c/report.json`, `report.md`, `verdict.adr-0012-rev1.json`; log P3-14 and D-035 |

The wall time of the final run is not recorded in its report; the 364 s latency run time of the brief is not in the repo (open items). Commands: not recorded; form `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync robosearch eval run` (the CLI holds the exclusive index lock, `robosearch eval run --help`).

### G3 verdict (history: previous final run `p3-eval-27ad7be18ac4`, ADR-0009 rule, fourth look)

Paired deltas are model minus RRF baseline; 95 % cluster-bootstrap CI (B = 10,000, ADR-0009 D6). Tier 1 queries/clusters (NDCG, MRR): scene 174/126 and 102/77; anomaly 163/108 and 123/83; sim 153/130 and 121/107; mining 199/126 and 196/126. Tier 2 queries/clusters: scene 60/30 and 55/30; anomaly 37/19 and 37/19; sim 23/12 and 21/12; mining 23/13 and 17/11.

| Profile | Verdict | Tier 1 NDCG@10 delta [CI] | Tier 1 MRR delta [CI] | Tier 2 NDCG@10 delta [CI] | Tier 2 MRR delta [CI] | Masked twin, Tier 1 NDCG / MRR delta | rule_relearning | Reason (report) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `scene_discovery` | FAIL | +0.1398 [+0.0958, +0.1894] | +0.0547 [-0.0301, +0.1429] | +0.0305 [-0.0048, +0.0644] | +0.0151 [-0.0275, +0.0615] | +0.0815 [+0.0424, +0.1203] / +0.0015 [-0.0792, +0.0770] | not raised | Tier 1 not strict (MRR CI includes 0) |
| `sensor_anomaly_debug` | FAIL | +0.1170 [+0.0560, +0.1730] | +0.0872 [-0.0043, +0.1699] | -0.0079 [-0.0516, +0.0382] | -0.0484 [-0.1443, +0.0437] | +0.0985 [+0.0382, +0.1550] / +0.0887 [-0.0119, +0.1758] | not raised | Tier 1 not strict; Tier 2 means not both > 0 |
| `sim_config_match` | FAIL | +0.0806 [+0.0450, +0.1190] | +0.0388 [+0.0115, +0.0728] | +0.0009 [-0.0638, +0.0660] | -0.0620 [-0.2147, +0.0614] | -0.0160 [-0.0425, +0.0106] / +0.0105 [-0.0209, +0.0422] | raised | Tier 2 means not both > 0 |
| `training_data_mining` | CONDITIONAL | +0.1481 [+0.1330, +0.1625] | +0.2843 [+0.2387, +0.3305] | +0.0154 [-0.0239, +0.0597] | +0.0150 [-0.0620, +0.1257] | +0.0473 [+0.0340, +0.0605] / +0.1688 [+0.1222, +0.2162] | not raised | Tier 2 positive means, CIs include 0 |

Per-ranker metrics (`report.md`; Tier 2 values are of the condensed list; the RRF baseline is `rrf`):

| Profile | Ranker | Tier 1 NDCG@10 | Tier 1 MRR | Tier 1 Recall_ep@50 | Tier 2 NDCG@10 | Tier 2 MRR |
| :--- | :--- | --: | --: | --: | --: | --: |
| `scene_discovery` | rrf | 0.5431 | 0.5465 | 0.3040 | 0.8175 | 0.8772 |
| `scene_discovery` | model | 0.6829 | 0.6012 | 0.3011 | 0.8480 | 0.8923 |
| `scene_discovery` | masked | 0.6246 | 0.5480 | 0.2996 | 0.8101 | 0.8611 |
| `sensor_anomaly_debug` | rrf | 0.4988 | 0.5121 | 0.3203 | 0.7915 | 0.8883 |
| `sensor_anomaly_debug` | model | 0.6158 | 0.5993 | 0.2984 | 0.7836 | 0.8399 |
| `sensor_anomaly_debug` | masked | 0.5973 | 0.6008 | 0.3155 | 0.7964 | 0.8825 |
| `sim_config_match` | rrf | 0.9041 | 0.9612 | 0.2725 | 0.8175 | 0.7979 |
| `sim_config_match` | model | 0.9847 | 1.0000 | 0.2725 | 0.8183 | 0.7359 |
| `sim_config_match` | masked | 0.8881 | 0.9716 | 0.2725 | 0.7863 | 0.6598 |
| `training_data_mining` | rrf | 0.6626 | 0.7131 | 0.2182 | 0.8127 | 0.7949 |
| `training_data_mining` | model | 0.8106 | 0.9974 | 0.2258 | 0.8280 | 0.8099 |
| `training_data_mining` | masked | 0.7099 | 0.8819 | 0.2209 | 0.8484 | 0.8348 |

Empty held-out pools (Tier 1, ADR-0009 D1.7): scene 3 of 205, anomaly 11 of 258, sim 21 of 190 (11.05 %, accepted by addendum A1 at the 15 % limit), mining 0 of 199. Tier 2 top-10 coverage is 1.000 for rrf, model and masked in every profile; the `rrf_nms_only` list of mining has 0.936. Judge precheck (top minus hard_negative, 95 % CI): scene 0.250 [-0.087, 0.592] and mining 0.033 [-0.557, 0.628] are annotated `judge_non_discriminative`; anomaly 0.470 [0.182, 0.833] and sim 0.449 [0.005, 0.949] are not annotated.

### Secondary targets (CLAUDE.md 1.3; ADR-0009 D4)

| Profile | Target | Model | RRF | Masked | Status (report) |
| :--- | :--- | --: | --: | --: | :--- |
| `scene_discovery` | NDCG@10 >= 0.80 (Tier 1 test) | 0.6829 | 0.5431 | 0.6246 | not_met |
| `scene_discovery` | p95 < 300 ms | 137.9 ms (invalid) | — | — | not_evaluable |
| `sensor_anomaly_debug` | MRR >= 0.75 (Tier 1 test) | 0.5993 | 0.5121 | 0.6008 | not_met |
| `sensor_anomaly_debug` | Recall@50 >= 0.90 (episode level) | 0.2984 | 0.3203 | 0.3155 | unattainable_on_corpus (ranker-independent oracle 0.335, D-029) |
| `sensor_anomaly_debug` | p95 < 800 ms with DTW | 162.3 ms (invalid) | — | — | not_evaluable |
| `sensor_anomaly_debug` | DTW, 200 candidates, p95 < 250 ms | warm 128.1 ms; cold 281.4 ms (both invalid) | — | — | not_evaluable (cold value above 250 ms) |
| `training_data_mining` | diversity gain >= +20 % vs unranked (Tier 1) | +13.3 % [+10.9 %, +15.7 %] | — | — | not_met (gain vs same-MMR RRF +3.5 % [+2.1 %, +4.9 %]) |
| `training_data_mining` | corrupted rollouts 0 % | 0 of 1,982 shown (Tier 1), 0 of 241 (Tier 2) | 0 (filter applies to all rankers) | — | met, by the serving filter (D-032) |
| `training_data_mining` | p95 latency | 103.6 ms (invalid); no target | — | — | reported |
| `sim_config_match` | parameter error <= 0.10 (Tier 1) | 0.1723 | 0.1956 | 0.1915 | unattainable_on_corpus (oracle 0.1715, D-029) |
| `sim_config_match` | p95 < 150 ms | 62.7 ms (invalid) | — | — | not_evaluable |

Diversity: model 0.3454, rrf_nms_only 0.3050, rrf 0.3337, random pairs 0.5108 (Tier 1 test). Sim parameter error: share within tolerance 0.671, median relative mass error 0.057, median absolute friction error 0.053 (report).

### Latency, valid measurement (2026-12-04)

This measurement closes the G3 latency and DTW items under validity rule `adr-0020-v1` (ADR-0020, accepted 2026-12-04; user decision D-060, option B; threshold `max_host_busy_mean` 0.40 by D-061). It replaces the ADR-0009 check "1-minute load average at most 2.0 at the start", which was not met in about 11 hours of waiting. Under the new rule, before each profile the measurement holds its own heavy lock, no pytest process runs, and the whole-host CPU busy mean over the previous 60 s must be at most 0.40 (60 samples at 1 s). Nothing is checked during the timed passes, so contention can only slow the measurement.

Source: `data/reports/p3-eval/p3-eval-cf330fdf543c/report.json`, `latency` block, and the console log `data/reports/p3-24/evidence_v3.log`. Command: `data/reports/p3-24/wait_latency_v3.sh evidence`; preflight exit 0, then evidence attempt 1 of 3, attached at 20:57 JST on 2026-12-04 (run 645.5 s). The previous invalid block is archived as `latency.replaced.20261204T115714Z.json`. Settings: `top_k` 20, LTR reranker, DTW cache prewarmed, whole query set (`limit_per_profile` null in every block). Task: P4-00 (G3).

| Profile | Queries / samples | p50 ms | p95 ms | Identity p95 ms | Target ms (CLAUDE.md 1.3) | Status | `reranker` in block |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `scene_discovery` | 265 / 530 | 68.7 | 155.1 | 100.5 | < 300 | met | `rrf (fallback: not served)` |
| `sensor_anomaly_debug` | 289 / 578 | 68.4 | 202.4 | 144.0 | < 800 | met | `ltr (model)` |
| `sim_config_match` | 215 / 430 | 23.2 | 58.0 | 39.4 | < 150 | met | `rrf (fallback: not served)` |
| `training_data_mining` | 224 / 448 | 62.5 | 107.2 | 48.0 | none | reported | `ltr (model)` |

Samples are two passes per query (`n_passes` 2). Identity p95 (`identity_rerank_p95`) is the same stack with the identity reranker.

DTW over at least 200 candidates (`sensor_anomaly_debug` block, 292 DTW samples): warm p95 **136.4 ms** (budget 250 ms, status `met`); cold p95 **270.2 ms** (reported, no budget).

Host figures (the block records them; only the busy mean is part of the rule):

| Profile | Pre-window host CPU busy mean (60 samples, 1 s) | 1-minute load average at start (recorded only) |
| :--- | ---: | ---: |
| `scene_discovery` | 0.376 | 10.8 |
| `sensor_anomaly_debug` | 0.277 | 11.6 |
| `sim_config_match` | 0.281 | 7.6 |
| `training_data_mining` | 0.212 | 6.1 |

All four blocks: `latency_valid: true`, `heavy_lock_holder_ok: true`, `pytest_seen: false`, `settled: true`, `max_host_busy_mean` 0.40, `min_sample_coverage` 0.9, `n_cpu` 18.

Notes:

- `sensor_anomaly_debug`: 9 of 289 queries were skipped with a plan error (`n_plan_error_skipped` 9).
- `training_data_mining` is timed on the model path, as the block records it. Since the second Phase 4 iteration this profile is served by RRF with the default quality filter (see [phase4-feedback.md](phase4-feedback.md)), so this number is not a latency of the current serving path. No target applies.
- Scene and sim are timed on the RRF path (`rrf (fallback: not served)`). The 2026-11-29 block recorded `ltr (model)` for them.

### Latency, 2026-11-29 blocks (ADR-0009 D3; `latency_valid: false`, host load 4 to 6; superseded 2026-12-04)

Production settings (`top_k` 20), real LTR reranker with logging, DTW cache prewarmed. p95 = `np.percentile(x, 95, method="higher")`. Identity p95 is the same stack with `IdentityReranker`.

| Profile | n | p50 ms | p95 ms | Identity p95 ms | DTW p95 ms (warm) | Target ms (CLAUDE.md 1.3) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `scene_discovery` | 530 | 55.5 | 137.9 | 45.1 | — | < 300 | not_evaluable |
| `sensor_anomaly_debug` | 578 | 62.4 | 162.3 | 145.9 | 128.1 | < 800 | not_evaluable |
| `training_data_mining` | 448 | 59.1 | 103.6 | 50.7 | — | none | not_evaluable |
| `sim_config_match` | 430 | 25.8 | 62.7 | 41.4 | — | < 150 | not_evaluable |

Source: `p3-eval-27ad7be18ac4/report.json` (`latency`); the same values are in `docs/plans/log-phase-3.md` (P3-23). The protocol needs `latency_valid: true` (host 1-minute load average at most 2.0); none of the runs met it.

Latency block of the current run `p3-eval-cf330fdf543c` (`latency_valid: false`; not a measurement for any target; `reranker` as recorded in the block): p50 / p95 ms: scene 73.2 / 172.4 (`ltr (model)`); anomaly 64.0 / 177.6 (DTW warm p95 145.9, cold p95 278.0; `ltr (model)`); mining 59.3 / 97.1 (`ltr (model)`); sim 26.8 / 66.5 (`ltr (model)`). Source: `data/reports/p3-eval/p3-eval-cf330fdf543c/report.json`, `latency` block. Earlier table rows of this section are kept as history.

### training_data_mining diversity sweep (Tier 1 validation split, v1.1 models)

The `mmr_lambda` was chosen by the pre-registered rule of D-031 on the validation split only (`data/reports/p3-20/sweep.md`). Gains are relative to `rrf_nms_only` and are shown as fractions.

| mmr_lambda | Diversity gain vs unranked [95 % CI] | NDCG@10 model / RRF (val) | NDCG@10 delta [95 % CI] (val) | Corrupted (val) |
| ---: | :--- | :--- | :--- | ---: |
| 1.0 | -0.042 [-0.069, -0.014] | 0.9544 / 0.6702 | +0.2842 [+0.252, +0.317] | 0 |
| 0.6 | +0.006 [-0.020, +0.033] | 0.9367 / 0.6626 | +0.2741 [+0.243, +0.306] | 0 |
| 0.3 | +0.103 [+0.081, +0.126] | 0.8543 / 0.6459 | +0.2084 [+0.187, +0.230] | 0 |
| 0.2 (chosen) | +0.145 [+0.123, +0.168] | 0.7900 / 0.6460 | +0.1440 [+0.128, +0.160] | 0 |

The +20 % target is not reachable on validation (best +14.5 % at 0.2). On the test split the gain is +13.3 % (above).

### Leakage check with the full feature matrix (P3-22)

Training rows only, Tier 1 grades, frames `g2-s42-c251d80c1-fdb0bf2b0-q1000-df1` (`data/reports/p3-22/leakage_full.md`). The file uses |rho| > 0.5 within query.

| Profile | Masked features (`ablation_feature_mask`) | Features with |rho| > 0.5 that are NOT masked |
| :--- | :--- | :--- |
| `scene_discovery` | anomaly_score, physics_stability_score, segment_entropy, sensor_snr_db, task_success_flag, torque_sat_ratio | none |
| `sensor_anomaly_debug` | event_jaccard, event_levenshtein_norm, event_order_match, task_success_flag | none |
| `training_data_mining` | anomaly_score, physics_stability_score, segment_entropy, sensor_snr_db, task_success_flag, torque_sat_ratio | bm25_entities (+0.506) |
| `sim_config_match` | ctrl_mode_exact, delta_friction_abs, delta_mass_abs, robot_model_exact, task_type_exact | rrf_rank_score (+0.747), cos_text_caption (-0.604) |

The check was produced by an inline script (not recorded in the repo; open items). `configs/ltr/labels.yaml` sets `leakage.near_rule_abs_rho` to 0.8 (pooled Spearman, `leakage.py`); both thresholds are kept as recorded.

### Tests

- `tests/ranking_eval` default suite: 56 passed (P3-13 log). Not re-run for this section; the count predates the later tests.
- `tests/ranking_eval/test_ranking_gate.py` is skipped unless `ROBOSEARCH_G3_REPORT` names a stored test report (P3-12 log: 13 gate tests skipped until a full report existed).

### Caveats (decision D-032; the final user report must state them)

1. Forking paths and the number of test-fold scorings. The held-out test fold (400 episodes, also the Tier 2 pool) was scored at least five times by the harness (baseline, v1 partial coverage, v1 complete coverage, reruns for determinism and for the `--split`/`--profiles-config` check, the v1.1 evaluations). The v1.1 changes (mining default filters, `mmr_lambda`) were motivated by the v1 test-fold and Tier 2 outcomes; only the lambda sweep itself used validation data. The v1.1 numbers are therefore not clean held-out evidence.
2. Definitional Tier 1 gains. The mining rule reads `task_success` and stability, and the sim rule reads robot, task, control mode, mass and friction; the Tier 1 gains of these profiles are partly definitional. The masked twin shows the remainder.
3. Vacuous-mask history. With the mining default filters `task_success_flag` is constant (1) and stability lies in [0.9909, 1], so the first mining ablation was vacuous. P3-22 extended the masks of mining and scene with the item-static proxies and retrained those twins.
4. Tier 2 power and information sharing. 13 to 30 independent clusters per profile; a lenient judge (65.8 % of grades >= 3); the judge sees the same ground-truth facts the Tier 1 rules read, and it is text-only (no video, no waveform). Scene and mining are annotated `judge_non_discriminative`.
5. `corrupted 0 %` is met by the serving filter (default hard filters, exact on every backend), not by the ranking model. The mining task_success and stability features are constant on the filtered pool.
6. The +20 % diversity target is not reached for `mmr_lambda` >= 0.2 (validation best +14.5 % at 0.2; test +13.3 %). Lambda 0.2 costs NDCG@10 on validation (0.954 to 0.790).
7. Two absolute targets are `unattainable_on_corpus` (sensor anomaly Recall@50 oracle 0.335; sim parameter error oracle 0.1715). They are documented deviations, not accepted by the user.
8. `sim_config_match` covers the 89 % of its test queries that have a non-empty held-out pool (addendum A1 raised the empty-pool limit from 10 % to 15 %).
9. The DTW budget holds only with a warm episode cache (D-026): warm p95 128 ms and cold p95 281 ms in the final run, which was not a valid latency run.
10. An agent deleted its own scratch file under `data/` (`data/reports/p3-06/ab/sample_T.json`, P3-06f1). The rule is never to delete under `data/`; the deletion is disclosed here.

Further caveats the report states: (11) the Tier 1 test set is held out by episode but not by query intent (mining: 100 % of test intents also occur in train queries), so Tier 1 gains measure generalisation to new candidate episodes; (12) Tier 2 deltas for the same lists move slightly with the number of judged pool items (a protocol property); (13) the scene masked twin passes the relearning flag only by +0.0015 MRR (CI wide), so there is no evidence either way that the scene Tier 1 win survives masking on MRR; (14) the `latency` item has no valid measurement (host load 4-6 against the ADR limit of 2); (15) review/fix cycles (CLAUDE.md 10.4) are used up, so the open G3 decision belongs to the user (risk register Q-7).

### Caveats added at iteration 3 (current run `p3-eval-cf330fdf543c`)

1. **Five looks, revision after the looks.** The test fold was scored five times; the rev1 rule was adopted after them (ADR-0012 D-5). The shipped verdicts are a decision for the current models, not clean held-out evidence.
2. **Tier 2 guard power.** The guard has margin zero and detects only large harm. Tier 2 cannot show a gain on these profiles (ADR-0011, ADR-0012 D-2).
3. **Scene regression.** The absolute scene NDCG@10 fell (0.6829 to 0.6464 for the model; 0.5431 to 0.4932 for RRF); no ablation was run for the video legs (B-30).
4. **Latency and G3.** The 2026-11-29 latency blocks were invalid (ADR-0012 D-4). G3 was closed on 2026-12-04 with one valid block under `adr-0020-v1` (section "Latency, valid measurement (2026-12-04)").
5. **Approvals.** The three approved targets were approved after the results were known (ADR-0012 addendum). They are not approved as unattainable: `not_met` is kept with its value.
6. **Latency and DTW items are not approved.** An approval cannot accept an invalid latency block.
7. The caveats of the previous run (decision D-032, listed under "Caveats (decision D-032...)" above) still apply to the current run, except where this list states a change.

### Open items (not verified or contradictory in the sources)

- **Frames named by the report.** Collection `q1000-vl-b31` wrote version `...-q1000-kab7ce953`. The report's `inputs.models` names that version for scene and anomaly but `...-q1000-df1` for sim and mining, whose model files are byte-identical to the earlier exports (same sha and dataset fingerprint). Why the report names the older version for those two is not established.
- **Latency model path.** The current latency block records `ltr (model)` for scene and sim, while ADR-0012 D-7.7 requires the RRF path for fallback profiles. The report was generated on 2026-11-28T23:17:39+00:00 (UTC), before ADR-0012 (dated 2026-11-29), so the block predates that rule. The valid block of 2026-12-04 records `rrf (fallback: not served)` for scene and sim.
- **Tier 2 qrels version.** The current run is recorded with Tier 2 qrels v5 (log P3-14; ADR-0012 and this section). `configs/ltr/eval.yaml` sets `qrels_dir: labels/tier2/qrels/v4`, so a default `eval run` reads v4, not v5. The qrels path of the current run was not re-read from its manifest here.
- **B-30 serving parity comment.** `configs/ltr/video_legs.yaml` says the serving side does not add the legs yet. `profiles.yaml` and `search/_orchestrator/video_legs.py` show that the orchestrator does. The `video_legs.yaml` comment looks stale; it is not edited here.

### Open items from the previous run (history)

- Corpus fingerprints: the `corpus build` fingerprint (`dbc5a8f8...`, hash of the lake build) and the Tier 1 manifest fingerprint (`db0bf2b0137...`, hash over the episode ids and annotation digests used for labels) are two different functions; both are correct for their purpose.
- Tier 2 qrels of the final run: the final run used scratch configs that differ from `configs/ltr/eval.yaml` only in `qrels_dir` (v3, then v4); the repo default was moved to v4 afterwards, so a default `eval run` now reads the same judgments.
- DTW probe datasets: the 41 ms (8 workers) and 122 ms (single worker median, 109 ms min) warm figures were measured by the P3-01 agent on 200 distinct real bench-small segments from 100 episodes; the orchestrator's own probe (12 planted time-warped queries, 23-80 ms warm) ran on bench-medium; the decision record D-026 mentions bench-medium for the warm numbers loosely. The final harness figures (warm p95 128 ms, cold 281 ms) are bench-medium.
- The latency run time (364 s), the v1 training time (79.6 s total for four profiles full plus masked; `tune_round3.json` sums to 82.3 s) and the other run times come from the agents' reports in `docs/plans/log-phase-3.md`; exact command lines of the corpus build, collection, Tier 2 judging and harness runs are documented as CLI forms (scripts under `data/reports/p3-*` hold the Tier 2 judging runs).
- The leakage check script is `data/reports/p3-22/leakage_full.py` (under gitignored `data/`; its output is `leakage_full.json`/`.md` beside it).
- Report `generated_at` is 2026-11-28T17:44:07Z (UTC); the log lists the run on 2026-11-29 (local date).

## Phase 4 feedback loop, fresh evaluation set (bench-gate)

Recorded 2026-11-29 from the report files named in each table. Where a figure has no report field (wall time, file size, judge cost, build and index figures, pilot run), the source is [log-phase-4.md](plans/log-phase-4.md) (entries P4-10 and P4-11) and the text says so. The decision is D-041 in [decisions.md](plans/decisions.md). No command was run to write this section. Values are copied from the reports and rounded to four decimals; the reports hold full precision. Intervals are 95 % percentile cluster-bootstrap intervals (B = 10,000; `settings.bootstrap` in each report). The host and its load for this run are not recorded in the sources, and no latency value is taken from this run.

**Result: gate G4 = FAIL** (ADR-0013 D-10 item 3). The mining candidate is CONDITIONAL with `rule_relearning`, so it does not pass condition A on the fresh set. Both served models were demoted to RRF. Caveats are listed at the end of this section.

### Corpora and eval set

| Item | Value | Source |
| :--- | :--- | :--- |
| Simulator corpus | `bench-medium`: 2,000 episodes, 44,340 segments, index `bench-medium` | `data/reports/p4/sim/g4-sim/run.json` (`corpus`, `server`) |
| Fresh corpus | `bench-gate`: 600 episodes, 60 rendered, run seed 4001, 13,298 segments, 0 rejected; index build 146 s; 1.7 GB; fingerprint `91992b8f...` as written in the log | log P4-10 |
| Eval set | `96a199396138c6d9` (corpus `bench-gate`), registered; 600 episode ids | `data/reports/p4-gate/sets/96a199396138c6d9/gate_set.json`; log P4-10 |
| Gate set fingerprint | `corpus_fingerprint` `39462e74c8d0b9601b46a9b2a29ca66af6a502e30daddfd611f944434a4382ad`; index manifest `9127e919e9a45930ca1891ff0a7b0707d533d1fea52d4bef80cabfee00c41471` | `gate_set.json`; look reports `inputs.evaluation` |
| Fingerprints | The log's build fingerprint (`91992b8f...`) and the gate set's `corpus_fingerprint` (`39462e74...`) differ. The sources do not say which function each one is, so both are quoted as recorded | log P4-10; `gate_set.json` |
| Tier 1 | seed 4101; version `g2-s4101-c2a8d841d-f39462e74-q300` (300 queries per profile with positives); `tier1_manifest_sha256` `59ae534c0b6c68fc6f9f6fd031d916603d637359e84cc1e92546a1365a9276b3` | log P4-10; look reports `inputs.gate_set` |
| Tier 1 usable | `sensor_anomaly_debug`: 241 of 300 with a defined NDCG@10 (empty pool 7, plan error 2). `training_data_mining`: 300 of 300 | look reports `quality.candidate.n` |
| Tier 2 | 200 queries, 50 per profile; `tier2_queries_sha256` `c98636baa2f6d0676ad840fb4ef8dbc364026003e97f5fa3d8d5884b96a7ed07`; `check-tier2` exit 0. Evaluable: 47 (anomaly) and 46 (mining) for NDCG@10 | `gate_set.json`; log P4-10 |
| Tier 2 judge | `judge_partition_id` `mlx-community-Qwen2.5-7B-Instruct-4bit__c26a38f6a37d0a51__tier2-judge-v2s__aff82cd2__8cdc0dc01f` (model name as recorded) | `gate_set.json` |
| Gate rules | burned corpus `bench-medium`; training run seeds `[1003]`; collection seed 42; at most 3 looks per set and profile | look reports `settings.gate_set`, `settings.looks` |

The simulator did not run on `bench-gate`. Its corpus is `bench-medium` (`run.json`), and the retrain reports exclude the 600 `bench-gate` episodes from training (`gate_sets_excluded`).

### Simulator run `g4-sim`

- Configuration (`run.json`): corpus `bench-medium`, run seed 8, query seed 20260, simulated `eta_true` 1.0, `status` complete. Exit 0 and the wall time of 2,345 s and 711 MB are from the log (P4-11); `run.json` does not hold them.
- Feedback sessions (`manifest.json`, `sessions.feedback`): 2,360 completed of 2,400 planned (`sensor_anomaly_debug` 1,160 of 1,200; `training_data_mining` 1,200 of 1,200). Failed 0, unsearchable 40, zero hits 33, with events 1,629.
- Feedback events (`sessions.feedback.events`): play_long 2,849, bookmark 852, export 530, play_short 349. Sum 4,580 (computed). Join: 4,580 of 4,580 events joined, 0 orphans (log P4-11).
- Swap impressions (`sessions.swap`): 22,000 counted of 22,000 planned; searched 22,354; failed 0; unsearchable 386; zero hits 262; short lists not counted 92.
- Pilot `g4-pilot` (log P4-11): 434 of 434 events joined, 102 s, 21 MB; exit 3 because it had too few swaps, as expected.
- Eta fit (`data/reports/p4/eta/g4-sim.json`, schema `robosearch-eta-fit-v1`, `status` ok): eta 1.0317, standard error 0.0171 (`se_eta` 0.017064); c 0.5806 (`se_c` 0.0099); 22,000 impressions; the smallest rank holds 2,157 impressions (rank 6), against a minimum of 1,000 per rank. Against the true value 1.0 with tolerance 0.10: the difference is 0.0317, inside the tolerance (computed; the log says OK).

### Retrain and feature parity

| Profile | Candidate version | alpha (chosen) | Tier 1 val NDCG@10 at alpha 0.1 / 0.3 / 1.0 | Usable Tier 3 queries | Tier 3 rows | Positives | Grades 0 / 1 / 2 / 4 | ESS | eta |
| :--- | :--- | --: | :--- | --: | --: | --: | :--- | --: | :--- |
| `sensor_anomaly_debug` | `20261129T091740783574Z-c3b697595234` | 0.1 | 0.5143 / 0.5084 / 0.4959 | 358 | 2,045 | 455 | 1,590 / 290 / 88 / 77 | 238.3 | fitted, 1.0317 |
| `training_data_mining` | `20261129T091905691240Z-fa92f86de016` | 0.3 | 0.9643 / 0.9646 / 0.9639 | 956 | 6,041 | 1,500 | 4,541 / 849 / 378 / 273 | 557.7 | fitted, 1.0317 |

Source: `data/reports/p4-retrain/<version dir>/report.json` (schema `robosearch-ltr-retrain-v1`, `status` ok). Both use scheme S2, floor 0.1, `label_gain` [0, 1, 3, 15, 63]; clipped share 0.0374 and 0.0380. Tier 1 training uses `bench-medium` frames. Exclusions recorded in each report: impressions after cutoff 0; duplicate impressions and events 0; queries without a pair 11,637 and 12,164; items in held-out folds 48,989 and 51,517; items from the seed episode 7,057 and 501.

The retrain log statistics count 5,014 feedback events, which equals 4,580 (`g4-sim`) plus 434 (`g4-pilot`) (computed from the log figures; the retrain used both session directories, log P4-11).

Feature parity (`robosearch-ltr-feature-parity-v1`, device `cpu`, tolerance 1e-6, `ok` true, no problems):

- `sensor_anomaly_debug`: 2,045 rows checked of 2,045 expected; 358 of 358 queries; 254 queries with vectors; max deviation 0.0.
- `training_data_mining`: 6,041 rows checked of 6,041 expected; 956 of 956 queries; 956 queries with vectors; max deviation 0.0.
- Scope: `rows_expected` equals the Tier 3 `n_rows` of each retrain report, so these checks cover Tier 3 rows. Tier 1 rows were sample-checked at collection (log P4-10), not by this check. `verify-features` PASS (log P4-11).

### Judge calls

| Run | Look or control | Profile | Judged pairs (report `judged_pairs`) | Newly judged (`newly_judged_pairs`) |
| :--- | :--- | :--- | --: | --: |
| `p4-gate-f063f3bd183e` | look 1 | `sensor_anomaly_debug` | 1,657 | 1,657 |
| `p4-gate-61e6f75ca078` | negative control | `sensor_anomaly_debug` | 1,203 | 582 |
| `p4-gate-67ef34d59ff3` | look 1 | `training_data_mining` | 1,772 | 1,772 |
| `p4-gate-75edef8dddf2` | negative control | `training_data_mining` | 1,246 | 540 |

Newly judged total 4,551 (computed; the log gives the calls as 1,657, 582, 1,772 and 540). Cost 0 (log P4-11; the reports carry no cost field). The negative controls reused stored grades for the rest of their pairs.

### Verdicts per profile

Model minus RRF, paired, as recorded (`quality.<candidate|served>.tier1|tier2.delta`). Cells: delta, 95 % interval, and the number of queries. The verdict column is the report's computed verdict under the rev1 rule: for a candidate, condition A against RRF; for a served model, the ADR-0012 table applied to that model and its masked twin. `served` is the incumbent model of the same profile on the same set.

| Profile | Model (version) | Tier 1 NDCG@10 | Tier 1 MRR | Tier 2 NDCG@10 | Tier 2 MRR | Verdict (computed) | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sensor_anomaly_debug` | candidate (`c3b697595234`) | +0.0827 [+0.0510, +0.1137] (n 241) | +0.0871 [+0.0385, +0.1342] (n 193) | -0.0513 [-0.1002, +0.0030] (n 47) | -0.0681 [-0.1680, +0.0384] (n 43) | PASS (rev1, condition A passed) | refuse (N1 and N2 fail against the incumbent) |
| `sensor_anomaly_debug` | served (`9db6068efd7c`) | +0.0787 [+0.0472, +0.1101] (n 241) | +0.0971 [+0.0482, +0.1455] (n 193) | -0.0591 [-0.1060, -0.0105] (n 47) | -0.0579 [-0.1509, +0.0416] (n 43) | FAIL (Tier 2 harm guard: NDCG@10 CI upper bound below 0) | demoted to RRF (role `served`) |
| `training_data_mining` | candidate (`fa92f86de016`) | +0.2125 [+0.1985, +0.2268] (n 300) | +0.0857 [+0.0577, +0.1145] (n 300) | +0.0181 [-0.0349, +0.0847] (n 46) | +0.0040 [-0.1366, +0.1396] (n 31) | CONDITIONAL (`rule_relearning`: the masked model does not beat RRF on Tier 1; Tier 2 weak) | refuse |
| `training_data_mining` | served (`f1568b7b5998`) | +0.2147 [+0.2008, +0.2289] (n 300) | +0.0763 [+0.0473, +0.1056] (n 300) | +0.0139 [-0.0443, +0.0818] (n 46) | -0.0244 [-0.1995, +0.1257] (n 31) | CONDITIONAL (`rule_relearning`; Tier 2 not positive) | demoted to RRF (role `served`) |

Candidate minus incumbent (`deltas_incumbent`; N1 to N4 of the rev1 rule). Cells: delta, 95 % interval, number of queries.

| Profile | Tier 1 NDCG@10 | Tier 1 MRR | Tier 2 NDCG@10 | Tier 2 MRR | Conditions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sensor_anomaly_debug` | +0.0040 [-0.0115, +0.0191] (n 241) | -0.0100 [-0.0404, +0.0197] (n 193) | +0.0078 [-0.0345, +0.0513] (n 47) | -0.0102 [-0.0735, +0.0542] (n 43) | N1 fail, N2 fail, N3 pass, N4 pass |
| `training_data_mining` | -0.0022 [-0.0090, +0.0047] (n 300) | +0.0094 [0.0000, +0.0200] (n 300) | +0.0042 [-0.0213, +0.0315] (n 46) | +0.0284 [-0.0519, +0.1106] (n 31) | N1 fail, N2 pass, N3 pass, N4 pass, N5 pass (0 corrupted segments) |

Masked twin against RRF, Tier 1 (`masked_delta`; the input of the `rule_relearning` flag):

| Model (masked twin version) | Tier 1 NDCG@10 | Tier 1 MRR |
| :--- | :--- | :--- |
| `sensor_anomaly_debug` candidate masked (`2bc03ada6524`) | +0.0524 [+0.0183, +0.0897] | +0.0707 [+0.0157, +0.1272] |
| `sensor_anomaly_debug` served masked (`bd7ae9993a92`) | +0.0697 [+0.0361, +0.1039] | +0.0950 [+0.0418, +0.1496] |
| `training_data_mining` candidate masked (`e27a0f23d28a`) | +0.0424 [+0.0277, +0.0570] | -0.0845 [-0.1270, -0.0427] |
| `training_data_mining` served masked (`84fb5378a110`) | +0.0462 [+0.0313, +0.0615] | -0.0062 [-0.0424, +0.0309] |

The mining candidate's masked MRR interval lies entirely below 0. The report records this as `rule_relearning` ("the masked model does not beat RRF on Tier 1").

Negative controls (labels shuffled within each query, seed 1013; `kind` negative_control, no look used, no verdict of record):

| Control (run) | Candidate | Tier 1 NDCG@10 | Tier 1 MRR | Tier 2 NDCG@10 | Tier 2 MRR | Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sensor_anomaly_debug` (`p4-gate-61e6f75ca078`) | `4549c3758317` | -0.0666 [-0.0955, -0.0371] (n 241) | -0.0762 [-0.1216, -0.0311] (n 193) | -0.0030 [-0.0524, +0.0518] (n 47) | -0.0498 [-0.1269, +0.0160] (n 43) | A FAIL; refused; does not satisfy the promote rule |
| `training_data_mining` (`p4-gate-75edef8dddf2`) | `129766db040f` | +0.0446 [+0.0303, +0.0584] (n 300) | +0.0235 [-0.0091, +0.0557] (n 300) | +0.0114 [-0.0258, +0.0471] (n 46) | +0.1505 [+0.0103, +0.2845] (n 31) | A FAIL; refused; does not satisfy the promote rule |

The reasons recorded for both controls are "Tier 1: not (both deltas > 0 with CI lower bound > 0)" and "Tier 2 weak (positive means, CIs include 0)". The reason texts are copied as recorded. For the mining control, the Tier 1 NDCG@10 and Tier 2 MRR intervals exclude 0, while its Tier 1 MRR interval includes 0; the refusal follows the Tier 1 MRR condition. The Tier 2 wording does not match every interval in the control (for example, its Tier 2 MRR interval excludes 0). The report does not explain why the label-shuffled controls show these positive deltas, and this section does not interpret them. The rule text was not re-read for this section (TODO: evaluator review).

### Targets on the fresh set (CLAUDE.md 1.3)

Only the two shipped profiles were evaluated in this run. `scene_discovery` and `sim_config_match` have no model in this run.

| Profile | Target | Model | Value (report) | Status (report) |
| :--- | :--- | :--- | :--- | :--- |
| `sensor_anomaly_debug` | MRR >= 0.75 (Tier 1 test) | candidate | 0.3985 (masked 0.3821; RRF 0.3114) | `not_met` |
| `sensor_anomaly_debug` | MRR >= 0.75 (Tier 1 test) | served | 0.4085 (masked 0.4065; RRF 0.3114) | `not_met` |
| `sensor_anomaly_debug` | Recall@50 >= 0.90 (episode level) | candidate | 0.2911 (masked 0.2626; RRF 0.2453; oracle 0.4270) | `unattainable_on_corpus` |
| `sensor_anomaly_debug` | Recall@50 >= 0.90 (episode level) | served | 0.2924 (masked 0.2545; RRF 0.2453; oracle 0.4270) | `unattainable_on_corpus` |
| `sensor_anomaly_debug` | p95 < 800 ms with DTW | both | not measured in this run | not evaluated (latency is not a decision input) |
| `training_data_mining` | diversity gain >= +20 % vs unranked (Tier 1) | candidate | 0.2752 [0.2457, 0.3060] (report value is a fraction: +27.5 %) | `met` (threshold 0.2) |
| `training_data_mining` | diversity gain >= +20 % vs unranked (Tier 1) | served | 0.2729 [0.2426, 0.3052] | `met` (threshold 0.2) |
| `training_data_mining` | corrupted rollouts 0 % | candidate and served | 0 of 3,000 shown (Tier 1); 0 of 480 (Tier 2) | `met` |

Targets are shown with the report's own status values. The `unattainable_on_corpus` status comes from the report and is not a user approval. The diversity gain against the same-MMR RRF baseline (report field `gain_vs_baseline`) is -0.0032 [-0.0127, +0.0063] for the candidate and -0.0051 [-0.0164, +0.0058] for the served model.

### Final serving state

- `sensor_anomaly_debug`: the served model (`9db6068efd7c`) FAILed and was demoted to RRF. `data/models/sensor_anomaly_debug/PROMOTED.json` holds `version: null` and the demotion record (checked on disk).
- `training_data_mining`: the served model (`f1568b7b5998`) was CONDITIONAL and was demoted to RRF. `data/models/training_data_mining/PROMOTED.json` holds `version: null` and the demotion record (checked on disk).
- `scene_discovery` and `sim_config_match`: serve RRF (`rrf_fallback`), pointer absent (`robosearch promote status` after the run; `run.json` `server.served` null).
- Both (eval set, profile) pairs are closed (`closes_set` true in both look reports; D-041). No further look or tuning without a user decision.
- Negative controls: both refused. The log says the pointer was unchanged (P4-11). The control reports record `pointer_sha256_before` equal to the on-disk `pointer_sha256` of the two `PROMOTED.json` files (`29286c6b...` and `d048456c...`; computed) and carry no after-hash.

### G4 items (ADR-0013 D-10, as listed in [phase4-feedback.md](phase4-feedback.md) section 4.5)

| Item | Status | Evidence |
| :--- | :--- | :--- |
| 1. Session through the API; joins; replay parity | holds | 4,580 of 4,580 events joined, 0 orphans (log P4-11); parity max deviation 0.0 (2,045 and 6,041 Tier 3 rows) |
| 2. Candidate with lineage for each shipped profile | holds | both retrain reports `status` ok; lineage hashes in the look reports |
| 3. PASS under condition A on a registered fresh set, from a complete counted look | **not met** for `training_data_mining` | `sensor_anomaly_debug` A PASS; `training_data_mining` A CONDITIONAL (`rule_relearning`). Hence G4 = FAIL |
| 4. Every decision executed by rule; every look listed | holds | look 1 for each profile is listed; both counted runs were replayed (`promote replay`, exit 0, "replay reproduces the recorded digest: True" for `p4-gate-f063f3bd183e` and `p4-gate-67ef34d59ff3`, 56 s and 64 s, nothing written) |
| 5. Negative control refused; no pointer change | holds (D-041; log P4-11) | both controls refused; pointer bytes as described above |
| 6. Tests for boundaries, refusals, atomicity, demotion, rollback, health | holds | full gate before the run: unit 9,686 passed with 1 stale CLI expectation, fixed and rerun (903 api/CLI tests passed); code hashes unchanged after the freeze (`data/reports/p4/p4-11-code.sha256`) |
| 7. A/B tests and quality gates green | holds | same run: ruff, format, pyright, lint-imports, integration 847, ranking_eval 56, ui 9, sim_smoke 85 passed, plus the unit result of item 6 (the full unit suite was not repeated after the one-test fix) |

The design note states that G3 must be closed before G4. G3 was closed on 2026-12-04 (rule `adr-0020-v1` for latency; [phase3-ltr.md](phase3-ltr.md)). G4 passed on 2026-12-04 after the final full gate run (all suites green).

### Caveats (the G4 report must carry these)

1. **Plumbing evidence, not proof of relevance gain.** Simulated clicks derive from the Tier 1 label rules, and the gate's Tier 1 uses the same generator (B-43). The Tier 1 deltas above therefore do not show real relevance gain.
2. **`tier1_query_overlap`.** The reports hold 63 for `sensor_anomaly_debug` and 128 for `training_data_mining`, out of 300 Tier 1 gate queries per profile. The code counts the gate Tier 1 query hashes that also occur in the candidate's lineage query hashes (`src/robosearch/ltr/_promotion/run.py`, lines 1073 to 1075). The sources do not give a clicks-to-queries overlap figure. The range of 134 to 255 in [phase4-feedback.md](phase4-feedback.md) section 10.1 (quoted from B-43) is not reconciled with these fields (TODO).
3. **Judge.** The Tier 2 judge is text-only and sees the same physics facts that the Tier 1 rules read (ADR-0011). It is lenient: the Phase 3 caveat recorded 65.8 % of grades at 3 or above in the earlier run; this was not re-measured here.
4. **Query author.** The Tier 2 query author read the ADRs, the router glossary and the caption templates (log P4-06 and P4-07). Disclosed for G4.
5. **Power.** Tier 2 has 46 to 47 evaluable NDCG@10 queries and 31 to 43 MRR queries. Tier 2 detects only large harm (ADR-0013 section 5.4).
6. **Multiplicity.** One look per profile. Three looks on one set are not corrected for multiplicity (ADR-0013 Consequences).
7. **Feature parity** covers Tier 3 rows only (see above).
8. **Scope.** `scene_discovery` and `sim_config_match` were not evaluated. No latency value comes from this run.

### Second iteration: fresh set bench-gate2 (2026-12-04)

Recorded 2026-12-04 from the progress log [log-phase-5.md](plans/log-phase-5.md) (entries P4-16 and P4-17). The figures are as logged; the report files were not opened for this section. The verdicts, intervals and negative-control results are in [phase4-feedback.md](phase4-feedback.md), section "Results of the second iteration (2026-12-04)". No latency value comes from this run.

| Item | Value | Source |
| :--- | :--- | :--- |
| Fresh corpus | `bench-gate2`: 600 episodes, 60 rendered, run seed 5001, 319 successes (balance ok), fingerprint `b096be495dff`, 1.7 GB | log P4-16 |
| Build, annotate and index chain | exit 0, 327 s | log P4-16 |
| Index | 13,330 segments, 0 rejected, index 49.9 MB | log P4-16 |
| Tier 1 | `g2-s5101-c2a8d841d-f4d28aaad-q300`: seed 5101, 300 queries per profile, all with a positive; manifest `ae72c78118b3` | log P4-16 |
| Tier 2 | gate-v2, 220 queries (`scene_discovery` 40, `sensor_anomaly_debug` 100, `sim_config_match` 40, `training_data_mining` 40); sha256 `0f73d32c49d0`; `check-tier2` OK | log P4-16; `data/reports/p4-iter2/logs/p4-16-register.log` |
| Runtime smoke test | PASS: 4 models, 16 queries, 8,600 candidates, 2 judged pairs | log P4-16 |
| Eval set | `b4584d01a1d85edc` (corpus `bench-gate2`, run seed 5001), registered | log P4-16; `data/reports/p4-iter2/logs/p4-16-register.log` |
| Counted look (`sensor_anomaly_debug`) | run `p4-gate-a2284f834012`: 22 min, 2,176 local judge calls, cost 0 | log P4-17 |
| Negative control | run `p4-gate-6f025607301c`: 1,044 local judge calls, cost 0; its duration is not recorded in the log | log P4-17 |

The G3 latency evidence run of 2026-12-04 waited from 00:31 to 05:43 and measured nothing (log 2026-12-04), so the figures above contain no latency.

## Phase 5 optional scale-out (measured 2026-12-01, orchestrator-checked against the raw JSON)

Reference machine of CLAUDE.md 2.1 (macOS 27.2.1); Docker VM 10 CPUs; Vespa 8.796.11 (8 GiB limit), SeaweedFS 4.53 (2 GiB), ClickHouse 26.11.5.8 (4 GiB). **No latency below is gate-grade**: the 1-minute load was about 4 to 10 during the runs. No label file was read, no relevance metric computed and no model promoted or judged. Scripts and raw output are local only (`data/reports/p5/scripts/`, `data/reports/p5/raw/`; each ran as `sh data/reports/p5/scripts/run.sh <script>.py`, which wraps `caffeinate` and the heavy lock). A summary file `data/reports/p5/report.md` was not written (the evaluator's write was refused). The parity and mirror runs read feature logs under `data/logs/collect/`, which very likely include test-fold queries; no labels were involved.

### Vespa against the local backend (bench-medium, 44,340 documents, 186 queries, 509 distinct leg requests)

Feed: 44,340 documents, 0 rejected, 332 documents/s (133 s). `reset` of the same index took 151 s. Container memory after the feed 4.8 to 5.2 GiB; `/opt/vespa/var` grew by about 687 MB (local index: 193 MiB).

| Leg | Requests | Same ids / same order | Scores | Warm p50 / p95 ms local | Warm p50 / p95 ms Vespa |
| :--- | ---: | :--- | :--- | :--- | :--- |
| ann_text | 95 | 95 / 95 | bit-equal | 2.6 / 3.5 | 62.3 / 172.0 |
| ann_video_wrist | 38 | 38 / 38 | bit-equal | 0.9 / 1.1 | 59.0 / 62.9 |
| ann_video_third | 38 | 38 / 38 | bit-equal | 0.9 / 1.0 | 59.0 / 62.7 |
| ann_motion_canonical | 42 | 42 / 42 | bit-equal | 0.8 / 0.9 | 16.2 / 17.4 |
| event_phrase | 102 | 102 / 102 | bit-equal | 1.7 / 4.0 | 24.7 / 85.8 |
| param_only | 50 | 50 / 50 | bit-equal | 0.5 / 0.8 | 109.9 / 115.2 |
| sax_ngram | 16 | 16 / 16 | differ by at most 2.4e-6 | 2.4 / 5.2 | 9.7 / 17.1 |
| bm25f | 128 | 55 / 37 | differ by at most 0.274 | 3.1 / 4.6 | 26.9 / 76.9 |

`ann_motion_robot` was not measured (no vector in this index). bm25f overlap at 10 / 50 / 200: mean 0.939 / 0.948 / 0.953, minimum 0.50 / 0.70 / 0.64 (116 non-empty requests). The difference is by design: Vespa equals a reference BM25 with exact field lengths (largest difference 7e-15, same order 128/128); the local backend equals one with one-byte quantised lengths (2.7e-6, 128/128). Fused RRF top 10: mean overlap 0.971, minimum 0.5, same set 155/186, same order 132/186; after NMS and MMR mean 0.957, minimum 0.3.

| End to end, warm, 558 requests each, p50 / p95 ms | local | Vespa |
| :--- | :--- | :--- |
| total | 44.0 / 84.6 | 159.7 / 316.1 |
| recall | 4.2 / 8.8 | 69.6 / 206.8 |
| hydrate | 21.1 / 26.3 | 62.5 / 77.1 |
| query vectors and manifest | 10.6 / 23.5 | 15.0 / 28.8 |

### Native LightGBM in Vespa (scorer arithmetic only; vectors were computed on the local backend)

| Model | Rows (distinct vectors) | Max difference from Python | Rows over 1e-6 | Control with unchanged thresholds |
| :--- | :--- | ---: | ---: | :--- |
| sensor_anomaly_debug 9db6068efd7c | 60,000 (43,195) | 0.0 | 0 | 1 row over, max 0.0136 |
| training_data_mining f1568b7b5998 | 60,000 (38,890) | 0.0 | 0 | 4 rows over, max 0.0602 |
| scene_discovery 6c31066ca5f6 | 60,000 (57,418) | 0.0 | 0 | not run |
| sim_config_match b7cf00530123 | 60,000 (55,579) | 0.0 | 0 | not run |

Median call time for up to 300 candidates: 56 to 61 ms. The models were removed from the server afterwards.

### ClickHouse mirror

Backfill of all local logs: 9,911,685 rows in 485.8 s (search features alone 6,545,124 rows in 308.7 s), 0 failed, 0 skipped; `count()` equalled the independently counted distinct local keys in all 16 non-empty tables (51/51 checks), and re-sending a subset left the deduplicated counts unchanged. Counts only; records were not compared one by one.

Search latency through the API test client, 170 distinct requests, alternating blocks of 100, 600 requests per arm:

| Run, mirror | p50 ms | p95 ms | p99 ms | max ms |
| :--- | ---: | ---: | ---: | ---: |
| A off | 61.5 | 146 | 206 | 305 |
| A on | 62.4 | 153 | 391 | 1245 |
| B off (traced) | 64.0 | 145 | 194 | 297 |
| B on (traced) | 63.6 | 159 | 432 | 1074 |

No median or p95 effect is established (block differences have both signs). The tail effect repeated: in run B, 7 requests exceeded 400 ms with the mirror on and none with it off (backlog B-55). A real server and low request rates were not measured.

### S3 reads (bench-small copied to a bucket: 200 episodes, 520 MB, 13,499 objects, upload 56 s; 12 trials of 200 DTW candidates)

| p50 / p95 ms | local | S3 (loopback) |
| :--- | :--- | :--- |
| DTW stage, cold application cache | 314 / 470 | 2,996 / 7,245 |
| DTW stage, warm application cache | 21.9 / 23.4 | 22.6 / 26.1 |
| DTW stage, cache off | 267 / 354 | 2,883 / 7,646 |
| 200 sequential window reads | 499 / 550 | 6,420 / 6,494 |
| one window read (2,400 reads) | 2.5 / 2.8 | 29.1 / 34.8 |

DTW matches and window checksums were equal in 12/12 trials. Cold DTW over S3 is far outside the 250 ms DTW gate; S3 is not covered by any latency SLA. OS and server caches were not dropped.

## Phase 6 (bench-diverse)

Measured on the reference machine (table above) on 2026-12-05. Sources: `data/reports/p6/f2/build.log` and `data/reports/p6/f2/annotate_index.log` (P6-F2); `data/reports/p6/g6.md` and `data/reports/p6/g6.json` (G6 acceptance, P6-E1); `docs/plans/log-phase-6.md` (P6-F1). The design and the G6 checklist are in [ADR-0021](decisions/0021-lean-scenarios-and-use-case-search.md); the user guide is [phase6-scenarios.md](phase6-scenarios.md).

### Corpus builds

| Name | Episodes | Rendered | Wall s, total (Pass 1 / Pass 2) | Success rate | Failure modes | balance_ok | Fingerprint (first 16 hex) | Date | Command | Task |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bench-diverse-tiny` | 30 | 3 | 41 s build time in the P6-F1 log entry; the Pass split is not recorded | not recorded | not recorded | not recorded | `977c1cf1` (first 8 hex, from the log) | 2026-12-05 | `uv run robosearch corpus build bench-diverse-tiny` (form; the log records the test run `tests/sim_smoke/test_diverse_tiny.py`, not the CLI line; worker count not recorded) | P6-F1 |
| `bench-diverse` | 6,000 (seed 6001) | 600 | 2,502 s total (607 s / 1,535 s) | 0.3548 (2,129 / 6,000) | collision 1,022; drop 789; slip 1,453; timeout 607; divergence 0 | True | `ecb478d77e940b10` | 2026-12-05 | `uv run robosearch corpus build bench-diverse` (form; the build log does not print the command line) | P6-F2 |

Notes:

- The `bench-diverse` build wall time is `real 2502.36` in `build.log`. Pass 1 wall is `607.0 s` and Pass 2 wall is `1535.2 s`.
- Full fingerprint of `bench-diverse`: `ecb478d77e940b1055d81ef252d2a973a36cdcc8f0a9c2f71d7bdb6b339ab764`; corpus `config_sha256` `93ff9046fe5c4f8d3af222d79d4aee080d4e33bd657b336d8f2dbbb5b8b4f4a8`.
- Failure modes are counted over all 6,000 episodes; `none` (2,129) is the success count.

Sizes, as printed by the corpus report (GB as printed; byte counts in brackets):

| Item | Total | Per episode | Per rendered episode |
| :--- | :--- | :--- | :--- |
| Telemetry (`telemetry.zarr`) | 17.0 GB (18,287,755,876 B) | 2.9 MB (3,047,959.3 B) | — |
| Video (mp4, both cameras) | 335.5 MB (351,825,036 B) | — | 572.6 KB (586,375.1 B) |
| Depth (Zarr) | 2.4 GB (2,580,215,731 B) | — | 4.1 MB (4,300,359.6 B) |
| Segmentation (Zarr) | 533.1 MB (559,047,912 B) | — | 909.9 KB (931,746.5 B) |
| Total | 20.5 GB (21,994,310,163 B) | 3.5 MB (3,665,718.4 B) | — |

The ADR-0021 D-7 approval was "about 1 h and 19 GB"; the measured total is 20.5 GB.

### Annotate and index

| Step | Measured | Command | Date | Task |
| :--- | :--- | :--- | :--- | :--- |
| Annotate, 6,000 episodes | 157.0 s wall (0.026 s per episode, derived); 142,918 segments (event_phase 28,363; sliding_2s 114,555); 0 failed; annotation config `1373b9215d97` | `uv run robosearch annotate --run-id bench-diverse` (form; the log prints `annotate run_id=bench-diverse`) | 2026-12-05 | P6-F2 |
| Index build (embed + feed), 6,000 episodes | 1,384.1 s wall (about 103 segments/s, derived); 142,918 segments (23.8 per episode, derived); 0 rejected; index size 830.0 MB; `text_emb` and `motion_sensor_emb_canonical` 142,918 each; `video_emb_wrist` and `video_emb_third_person` 14,497 each (rendered segments only) | `uv run robosearch index --run-id bench-diverse --index-name bench-diverse` (form; the log prints `index name=bench-diverse run_id=bench-diverse`) | 2026-12-05 | P6-F2 |

Embedding pins from the index log: text `intfloat/multilingual-e5-base`, video `google/siglip2-base-patch16-224`, time series `robosearch-ts-summary`. The `bench-diverse` index is local (`data/index/bench-diverse`).

### Search latency smoke (G6-7, reported, not gated)

Source: `data/reports/p6/g6.json`, `checks["G6-7"]`, from the G6 acceptance run (started 2026-12-05T06:34:45Z, finished 06:49:58Z; overall PASS in `data/reports/p6/g6.md`). Command as recorded in `g6.md`: `python data/reports/p6/g6_accept.py --index-name bench-diverse --corpus bench-diverse --legacy-index-name bench-medium-p6ev --make-clone --out data/reports/p6/g6.json`. Metric: `SearchTimings.total_ms`, five warm repetitions per example and per probe. The rows are a smoke measurement, not an SLA. They were taken while nothing else ran under the heavy lock.

| Group | p50 ms | p95 ms | Samples |
| :--- | ---: | ---: | ---: |
| `controller_debug` (preset) | 84.1 | 125.7 | 20 |
| `dataset_curation` (preset) | 56.2 | 69.4 | 20 |
| `device_recall` (preset) | 62.1 | 106.3 | 20 |
| `qa_failure_triage` (preset) | 92.9 | 109.1 | 20 |
| `scene_browse` (preset) | 121.7 | 139.0 | 20 |
| `sim_to_real_match` (preset) | 101.5 | 122.7 | 20 |
| `/v1/similar` (G6-4 probes) | 53.7 | 66.4 | 175 |

Sample counts: four examples times five repetitions for each preset; 35 probes times five for `/v1/similar`. Task: P6-E1.

## Phase 7 (ER-Sim-Bench, measured 2026-12-20)

Measured on 2026-12-20 in Phase 7 task P7-A8 (calibration analysis) of the base run P7-A6 and the paid pilot P7-A5. The ER runs call the Gemini API (`gemini_api`, paid). The local baseline runs on-device (`mlx_local`, no API, $0). The design is in [ADR-0023](decisions/0023-embodied-reasoning-er2.md) and [phase7-embodied-reasoning.md](phase7-embodied-reasoning.md). The full analysis is in `data/reports/p7/er-bench/gemini-robotics-er-2-preview__erb-v1__acd6c44b/report.md` (run report), `data/reports/p7/calibration/calibration.md` (ER calibration), `data/reports/p7/calibration/calibration-baseline.md` (ER against the local baseline) and `data/reports/p7/calibration/trust_proposal.csv` (trust proposal, 412 rows).

### Paid runs and spend

| Run | Scope | Estimate (USD) | Spend (USD) | Task |
| :--- | :--- | ---: | ---: | :--- |
| Paid pilot | 8 episodes | 0.9661 | 1.6439 | P7-A5 |
| Base run, `gemini-robotics-er-2-preview__erb-v1__acd6c44b` | 200 sample episodes + 55 counterfactual hosts; 2,417 requests | 42.4763 expected (dry run); ceiling 67.98 | 38.8232 (ledger, this run) | P7-A6 |
| Annotation audit, `gemini-robotics-er-2-preview__erb-v1__acd6c44b` (259 episodes, 176 new calls, 0 failed) | 259 episodes | 9.9755 (ceiling 13.052) | 9.1542 (ledger) | P7-C2 |
| Judge overlap, `er-v`, 500 pairs (0 failed) | 500 overlap pairs | 9.6562 | 7.7715 (ledger) | P7-B3 |
| Judge overlap, `er-vf`, 500 pairs (0 failed) | 500 overlap pairs | 9.9739 | 7.8060 (ledger) | P7-B3 |
| Judge on `visual-v1`, `er-v` pilot, 450 pairs (0 failed) | 450 pairs | 8.9628 | 7.2222 (ledger) | P7-B3 |
| Caption pilot, `gemini-robotics-er-2-preview__er-cap-v1__53d2c5cc` | 60 segments | 0.8626 | 0.8235 (ledger) | P7-K2a |
| Agent pilot, `gemini-robotics-er-2-preview__er-agent-v1__a92893e2` | 6 pairs | 1.5346 | 0.7443 (ledger) | P7-E5a |
| Caption full run, `gemini-robotics-er-2-preview__er-cap-v1__53d2c5cc` | 2,763 calls (60 from the pilot cached), 0 failed | 40.1838 expected (ceiling 64.0561) | 38.6917 (ledger, this run; reported 38.3436) | P7-K2b |
| Media query parse, `gemini-robotics-er-2-preview__media-parse-v1__7c4f67cb` | 60 parses, 0 failed | 0.4060 expected (ceiling 1.4548) | about 0.35 (ledger) | P7-D3 |
| ER plan stage, `gemini-robotics-er-2-preview__er-plan-v1__8f0f447c` | 400 slots, 800 calls, 0 failed | 4.3200 expected | 4.2565 (ledger) | P7-E5c |
| Cumulative, ledger total before the plan stage (er_bench 40.47, er_annotate 48.32, er_judge 22.80, er_agent 0.74, media_query 0.35) | ledger rows: reserve = settle 6,979, usage 6,976 | | 112.68 | |
| Cumulative, ledger usage total after the plan stage (D-101, ceiling 150) | | | 116.9368 | |

- Ledger reconciliation (2026-12-22): the cumulative row is the SUM OF THE `usage` ROWS of `data/.cache/api_ledger.jsonl` (reported cost of each call): er_bench 40.47, er_annotate 48.32 (C2 9.1542, K2a 0.8235, K2b 38.3436), er_judge 22.80, er_agent 0.74, media_query 0.35, total 112.68. The per-run figures printed as 'spent this run (ledger)' (C2 9.1542, K2a 0.8235, K2b 38.6917) are what the guard CHARGED (the larger of the reported and the token-estimated cost per call), so the charged total is about 113.03; the K2b difference is 0.3481. Reserve and settle rows are equal (6,979), usage rows 6,976.
- Pilot overrun: the pilot spent $1.6439 against an estimate of $0.9661. The cause was a measured frame cost of 1,075 tokens per 320×240 frame against the assumed 258. The estimates were then re-based on measurements in `configs/pipeline/er/tokens.yaml`: `small_tokens` 1075 and `tile_tokens` 1075 (measured), video about 61 tokens/s measured (configured 65). The progress and temporal prompts are about 81 % of the cost.
- Base run dry run: 2,417 requests, of which 95 were already recorded from the pilot and 2,322 were new calls (all ok). Ledger rows: reserve 2,417, settle 2,417, usage 2,414. The run started about 01:34Z and finished before 05:50Z on 2026-12-20 (about 15 calls per minute early in the run).
- Base run result: 2,417 items, 2,416 ok, 1 failed (0 failed new calls in the run). The failed item is `erb-contact-v1` / K1 of episode `01KB3W4Z39N5CJZEMCSCS8V02M`, error class `incomplete` (the output cap of 1,024 tokens was reached; not retried).
- Report digest (`report.json` sha256): `b150bc299f6260849eb4cbd7309b532c7dd0dbd438480c0c68e135f008a4baf6`. An offline rescore from the lake records reproduces this digest.
- Not run, by user decision (standard price, base run only): ablations of thinking level, resolution, `code_execution`, multi-view, repeatability and batch.

### Configuration of the base run

Partition `gemini-robotics-er-2-preview__erb-v1__acd6c44b`; provider `gemini_api`; prompt version `erb-v1`; options hash `acd6c44bbac80c3a`; `thinking_level` low; `store` false; no tools; one view (`third_person_cam`); 320×240; keyframe rule `kf2fps-v1+k1=first_at_or_after_contact_start`; one repeat. Scored: 255 episodes (200 sample + 55 counterfactual hosts outside the sample).

### ER-Sim-Bench headline per capability (ER base run)

Rates carry a Wilson 95 % interval on k_eff; means carry a seeded episode bootstrap (2,000 resamples). `n units` counts distinct episodes (pairs for `counterfactual`, items for `count` and `contact`). Trivial baselines are computed by the evaluator on the same 200 sample episodes (derived; not in `report.json`). The local baseline column is "all items, failed = 0" from `calibration-baseline.md`.

| Capability | Primary metric | n units | ER value [95 % interval] | Trivial baseline, same sample | Local baseline, all items (failed = 0) |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `point_named` | hit rate of the first point on the target (visible targets) | 200 | 0.895 [0.845, 0.930] | not measured (a random-point baseline needs mask truth) | 0.004 [0.000, 0.009] |
| `point_all` | precision: share of returned points on an item | 200 | 0.896 [0.845, 0.930] | not measured | 0.281 [0.228, 0.340] |
| `boxes` | precision at IoU >= 0.5 (Hungarian, same label family) | 200 | 0.492 [0.422, 0.559] | not measured | 0.000 |
| `count` | exact count rate | 57 | 0.719 [0.592, 0.819] | per-scenario modal count 0.439 (25/57) | 0.246 [0.140, 0.351] |
| `contact` | share within 10 px at 320 wide | 188 | 0.516 [0.445, 0.586] | not measured | 0.000 |
| `trajectory` | 2D valid rate (every applicable test holds) | 114 | 0.588 [0.496, 0.674] | not measured | 0.000 (5 of 114 answered; not comparable) |
| `outcome_binary` | binary success accuracy (unclear counts as wrong) | 200 | 0.620 [0.551, 0.684] | always-failure 0.790 (158/200); 0.751 (127/169) on the 169 episodes left after excluding 31 goal-true failures | 0.275 [0.218, 0.341] |
| `outcome_mode` | failure-mode agreement | 200 | 0.415 [0.349, 0.484] | majority mode (drop) 0.215 (43/200) | 0.235 [0.182, 0.298] |
| `completion` (keyframe labels) | share within 1 s of the truth (null = miss) | 42 | 0.619 [0.468, 0.750] | best constant frame 0.571 (24/42), chosen after the fact | 0.238 [0.135, 0.385] |
| `failure_time` | share within 1 s of the truth (null = miss) | 116 | 0.112 [0.067, 0.182] | best constant frame 0.560 (65/116), chosen after the fact | 0.293 [0.218, 0.382] |
| `progress` | exact bucket rate (130 of 600 cuts ambiguous, excluded) | 177 | 0.330 [0.263, 0.400] | modal bucket (60-80) 0.323 (152/470) | 0.117 [0.079, 0.175] |
| `progress_within1` | share within one bucket | 177 | 0.647 [0.571, 0.711] | best constant bucket (40-60) 0.651 (306/470) | 0.389 [0.321, 0.463] |
| `counterfactual` | accuracy on pairs (design base rate 0.5) | 57 | 0.754 [0.629, 0.848] | always-A 0.596 (34/57); ER vs always-A exact McNemar p = 0.093 | 0.596 [0.467, 0.714] |
| `refusal_correct` (`point_named`, target not visible) | rate (39 items) | 38 | 0.462 [0.325, 0.627] | — | — |
| `moment_mp4` (report only) | share within 1 s, documented MP4 prompt | 42 | 0.714 [0.564, 0.828] | — | not attempted (a local model cannot read video) |

Reading the headline (interpretation of the numbers above, from `calibration.md` sections 2 to 4):

- Below or at a trivial baseline: `outcome_binary` (0.620 against always-failure 0.790); `progress` and `progress_within1` (at the constant); `completion` (at the constant, paired exact McNemar p = 0.804); `failure_time` (0.112 against a constant 0.560, which is optimistic because the constant was chosen after the fact); `counterfactual` (not significantly above always-A).
- `point_named` hit rates are conditional on the target being visible. ER still returns a point in 53.8 % of the cases where the named target is not visible (`refusal_correct` 0.462). ER cannot be used as a visibility oracle.
- ER answers "success" for 106 of 200 episodes (truth 42), never answers `collision`, and answers `unclear` 0 times.
- `boxes` is affected by the label protocol: 129 of 431 returned boxes carry no label family and 95 carry the frame tag "K1". The truth includes one robot and one table-top box per frame, and ER returns no table label.
- `point_all` precision differs by robot (`franka_panda` 0.816, `ur5e_2f85` 0.996). The Franka misses are on `table_top` labelled "yellow stick"; the element is not identified.
- About 400 cells were looked at across seven stratification dimensions over 200 episodes. Strata with fewer than 20 units are flagged `insufficient`; some cells that look good will be chance.

### Local baseline (no API, $0)

Partition `mlx-community-qwen2-vl-2b-instruct-4bit-r01af461c__erb-v1__acd6c44b` (`mlx_local`, model revision `01af461c...`, greedy decoding, one run). Items 2,217: 1,825 ok, 392 failed (all `invalid_output`). Report digest `f44356a24ffdc7c9048ac2cbba4e015c6a8dc238aa91c8df4f69b0090ccd656b` (short `f44356a2`); an offline rescore reproduces it. Run on the reference machine under the heavy-job lock (`scripts/heavy_lock.py`), resumable: a first start at about 06:03Z was stopped at about 06:09Z with 13 episodes recorded, the resume at 06:18Z processed the rest (87 of 200 episodes at 06:50Z); the finish time was not recorded, it was found complete at 10:40Z. Measured pace about 2.3 episodes per minute.

- Failures by prompt (lake records): trajectory 109 of 114, boxes 142 of 200, point_all 60 of 200, point_named 79 of 600, contact 1 of 189, count 1 of 57. None on progress, temporal or counterfactual prompts. The raw text of failed items is not stored, so the cause of the failures is not measured.
- ER is higher on 12 of 13 capabilities. ER's interval lies entirely above the baseline's on 11 of 13; the counterfactual intervals overlap (paired difference 0.158 [0.000, 0.316]); the baseline is higher on `failure_time` (0.293 against ER 0.112; paired difference -0.181 [-0.293, -0.078]).
- The baseline answers constants: progress "0-20" in 461 of 470 scored cuts, counterfactual "A" in 57 of 57. It is therefore a floor, not a cheap-model reference, and it is not a trust argument.

### Trust status and caveats

- No ER output is above `audit_only` until the P7-A9 addendum is accepted (`calibration.md` header). The trust proposal counts are mechanical 387 / 19 / 5 / 1 (`audit_only` / `soft_boost` / `pseudo_label` / `hard_filter`) and proposed 398 / 9 / 5 / 0. This is a proposal, not a decision.
- One repeat only: model non-determinism is not measured, so every interval reflects episode sampling only, not run-to-run variance.
- Valid only for the measured configuration (above). Any other model id, prompt version, option or partition is a new partition and a re-measurement (CLAUDE.md section 9.2, ER rule).
- The ablations (thinking, resolution, `code_execution`, multi-view, repeatability, batch) were not run, so no conclusion about whether they would lift a weak capability is possible from this data.

### Annotation audit (P7-C2, run 2026-12-21)

Measured on 2026-12-21: the audit run is task P7-C2 and the triage is task P7-C3 (evaluator, offline analysis of stored files; no API). The audit is an ER second opinion on the physics annotations. It uses the base-run partition `gemini-robotics-er-2-preview__erb-v1__acd6c44b` and adds temporal answers (prompt `erb-temporal-v1`, one call per episode). The run report is in `data/reports/p7/er-audit/gemini-robotics-er-2-preview__erb-v1__acd6c44b/` (report digest `26e079e8d410622f8ec9dae55cd83f74017f4cced2ec57df100c636b6e93275c`). The triage is in `data/reports/p7/er-audit/triage/` (`triage.md`, `issues.md`).

Run and spend:

- Selection: 259 episodes of the 600 rendered (S1 stack/shelf drop 31, S2 success with slip 22, S3 UR5e capsule 31, S4 collision near parts 61, S5 failure without token 54, seeded control 60).
- Calls: 83 episodes were already in the lake; 176 new calls, all ok, 0 failed.
- Spend $9.1542 (ledger) against an estimate of $9.9755 (ceiling $13.052). Ledger total after the run: $49.62.

Disagreements (triage of 192 listed episodes; "listed" = any of rules a, b, c or c_gap; "strict" = rules a, b or c only; rule c_gap lists 14 episodes where ER and the label agree):

| stratum | n | strict rate [Wilson 95 %] | risk difference vs control (Fisher p) |
| :--- | ---: | :--- | :--- |
| S1 stack/shelf drop | 31 | 20/31 = 0.645 [0.469, 0.789] | +0.145 (p = 0.27) |
| S2 success with slip | 22 | 8/22 = 0.364 [0.197, 0.570] | -0.136 (p = 0.32) |
| S3 UR5e capsule | 31 | 31/31 = 1.000 [0.890, 1.000] | +0.500 (p < 1e-4) |
| S4 collision near parts | 61 | 60/61 = 0.984 [0.913, 0.997] | +0.484 (p < 1e-4) |
| S5 failure without token | 54 | 29/54 = 0.537 [0.406, 0.663] | +0.037 (p = 0.71) |
| control | 60 | 30/60 = 0.500 [0.377, 0.623] | (reference) |
| all | 259 | 178/259 = 0.687 (listed 192/259 = 0.741) | |

Reading (from `triage.md` section 1):

- S1, S2 and S5 do not exceed the control on the raw rate.
- S3 and S4 sit at the ceiling by construction: rule b maps `collision` only to the ER outcome `collision`, and ER answered `collision` for 1 of the 94 collision-mode episodes. Their rates say nothing about collisions.
- S1 is the one stratum where listing carries information: 13 of the 21 listed S1 episodes hold a confirmed defect (below), against 0 of the 10 unlisted, Fisher p = 0.0013. The same 13 are also found without ER.

Triage of the 192 listed episodes (one class per episode, from a deterministic rule on stored physics and segmentation, with the viewed sample overriding the rule where they differ):

| class | n of 192 | share [Wilson 95 %] |
| :--- | ---: | :--- |
| detector_gap | 14 | 0.073 [0.044, 0.119] |
| label_policy | 86 | 0.448 [0.379, 0.519] |
| er_error | 67 | 0.349 [0.285, 0.419] |
| render_issue | 25 | 0.130 [0.090, 0.185] |

- `label_policy` (86): 42 episodes where the goal predicate is true at the last sample and the label keeps the failure event (the documented precedence of a failure event over the goal); 29 where ER names the visible consequence and the label keeps the earlier cause; 12 are the T1 label defects below; 3 other rows (1 borderline 30 mm fall, 2 time-gap rows of rounded objects).
- `er_error` (67): 46 are coarse answers, not wrong ones (ER says `not_completed` for a collision- or drop-labelled episode whose task visibly was not completed); 11 lenient; 9 ER says `success` on a visibly unplaced object; 1 the only `collision` answer of the run, with no collision visible.
- `render_issue` (25): 11 `push_slide` episodes where no target position is rendered; 13 where the target leaves the camera view in the last frames; 1 where the target is never visible.

Precision of the audit as a detector of annotation problems. The D-10 literal formula counts every documented-policy case as a hit, so the confirmed-defect tiers are reported next to it:

| definition of "annotation problem found" | n of 192 | precision [Wilson 95 %] |
| :--- | ---: | :--- |
| D-10 literal: `detector_gap` + `label_policy` | 100 | 0.521 [0.450, 0.590] |
| confirmed defects, T1 + T2 | 13 | 0.068 [0.040, 0.112] |
| T1 + T2 + T3 (adds the documented topple vocabulary gap) | 29 | 0.151 [0.107, 0.209] |
| T1 to T4 (adds the unconfirmed threshold-edge candidates) | 40 | 0.208 [0.157, 0.271] |

- T1, label defect (12, all S1): a settling release on a stack or shelf is counted as a drop, because `OutcomeMonitor` measures the drop height against the object's start height on the table (`_rest_z`; backlog B-85).
- T2, real detector miss (1, S1 `shelf_place`): a real 184 mm drop with no `OBJECT_DROP` or `GRASP_LOSS` (backlog B-86).
- T3, documented vocabulary gap (16, S5): a topple has no token; 14 of the 16 are capsules or ellipsoids (backlog B-86).
- T4, threshold-edge, unconfirmed (11): slip onsets and one collision whose monitor metric is 7 % to 167 % above its threshold; the stored arrays do not confirm them.

Confirmed defects per stratum (all 259 episodes):

| stratum | n | T1 + T2 [Wilson 95 %] | T1 + T2 + T3 |
| :--- | ---: | :--- | :--- |
| S1 | 31 | 13/31 = 0.419 [0.264, 0.592] | 13/31 |
| S2 | 22 | 0/22 [0.000, 0.149] | 0/22 |
| S3 | 31 | 0/31 [0.000, 0.110] | 0/31 |
| S4 | 61 | 0/61 [0.000, 0.059] | 0/61 |
| S5 | 54 | 0/54 [0.000, 0.066] | 16/54 = 0.296 [0.191, 0.428] |
| control | 60 | 0/60 [0.000, 0.060] | 0/60 |

Limits of the triage (from `triage.md` section 0 and 3):

- 71 of the 74 sampled rows were viewed frame by frame; the 121 rule-only rows were not. The rules were revised after the first viewing round, so the 71 of 71 agreement is in-sample and is not an accuracy figure; the first-pass agreement was roughly 80 % (approximate, from the evaluator's notes).
- The triage is by one evaluator. The orchestrator's spot check is partial (`spotcheck.json`, a tag-6 draw of 20, 17 of them rule-only rows).
- Not measured: ER repeatability (one call per episode); whether the T4 slips are real; the size of T1 over the whole 6,000-episode corpus and in non-rendered episodes (recommended, not run); any human-labelled ground truth (the physics reference is the monitor, which T1 shows to be wrong in places).
- Intervals describe episode sampling only.

What the numbers do not show: they do not show that ER found annotation errors (92 of 192 are `er_error` or `render_issue`), and ER's `success` is not evidence of success (ER says `success` for 50 of the 51 failed audited episodes whose goal predicate is true at the end). The audit changes no label and no trust cell; ER temporal outputs stay `audit_only` (ADR-0023 A-50 to A-58). Open items are backlog B-85 (monitor drop reference height), B-86 (topple token, the shelf-drop miss and the slip token mismatch), B-87 (the ADR-0023 D-10 audit rules overstate annotation problems) and B-88 (`push_slide` has no rendered target marker).

### Judge overlap study (P7-B3, run 2026-12-21)

Measured on 2026-12-21: the run is task P7-B3; the analysis is in P7-B4 part 1 (`data/reports/p7/judge/judge-overlap.md`, evaluator, offline, no API, no label written). The study runs the ER variant `er-v` (six labelled frames, no physics facts) on 500 pairs of the local 7B Tier 2 qrels view v3. The 500 pairs cover 114 queries (EN 60, JA 54) and 43 episodes.

- ER partition `gemini-robotics-er-2-preview__norev__er-v-v1__2e7562f4__c64353459d`: 500 judged, 0 failed.
- Spend $7.7715 (ledger) against an estimate of $9.6562. Ledger total after the run: $57.39 (er_bench 40.47, er_annotate 9.15, er_judge 7.77).

Headline (ER `er-v` against the 7B, n = 500). Intervals are cluster bootstraps (B = 2,000, seed 20261221), by query (114 clusters) and by episode (43 clusters):

| measure | ER `er-v` vs 7B | 95 % interval, query cluster | 95 % interval, episode cluster |
| :--- | ---: | :--- | :--- |
| quadratic weighted kappa | -0.065 | [-0.171, 0.049] | [-0.169, 0.027] |
| exact agreement | 0.280 | not reported | not reported |
| within 1 grade | 0.660 | not reported | not reported |
| gate AUC, ER | 0.569 | [0.487, 0.642] | not reported |
| gate AUC, 7B | 0.651 | [0.546, 0.751] | not reported |
| gate AUC, ER minus 7B | -0.083 | [-0.229, 0.059] | [-0.227, 0.031] |
| within-query Spearman, mean (23 queries; interval unit as stated in the analysis file) | 0.037 | [-0.142, 0.223] | not reported |

- Permutation null (ER grades shuffled, 2,000 draws): QWK mean -0.001, 97.5th percentile 0.076. The observed -0.065 sits inside the null.
- Constant "3" predictor of the 7B grade: exact 0.398, MAE 0.994, within 1 grade 0.790. ER against the 7B: exact 0.280, MAE 1.254, within 1 grade 0.660. ER is worse than the constant on exact agreement, MAE and within-1.
- By language, QWK is 0.029 [-0.120, 0.179] for EN and -0.101 [-0.238, 0.040] for JA. The gate AUC gap is -0.202 [-0.351, -0.042] for EN (query cluster), the only gap whose interval excludes 0.
- Grade distribution (grades 0 to 4):

| judge | 0 | 1 | 2 | 3 | 4 | mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ER `er-v` | 2 | 48 | 149 | 210 | 91 | 2.68 |
| 7B (v2s) | 91 | 14 | 105 | 199 | 91 | 2.37 |

Reading (measurement first): on these 500 pairs ER `er-v` and the 7B show no measurable agreement; the kappa interval straddles 0. The gate AUC difference is within noise overall (both intervals include 0). The gates are physics facts that the 7B reads and `er-v` cannot see, so the AUC table shows what the 7B and ER do with gates, not which judge a human would prefer.

Frame review of disagreements (labelled interpretation, not a rate): a seeded draw of 14 pairs where ER is at least 2 grades higher and 14 where the 7B is, one reviewer (the evaluator). 23 of the 28 sheets were viewed. The 7B was right or closer on 12, ER right or closer on 8, and 3 were undecidable. The draw is 14 + 14 by design, while the population is 105 ER-higher and 65 7B-higher, so the counts do not estimate population rates. The pattern (23 pairs) is that ER is right where the requirement is a visible relation, and the 7B is right where it is a physics event or a parameter. This is a hypothesis for the `er-vf` variant to test.

Not measured (no artifact exists for these):

- `er-vf` (ER with the facts the 7B reads): not run when this study was written; it was run later the same day on the same 500 pairs (next subsection).
- The `visual-v1` pools (4,500 pairs, dry-run estimate $88.68) and the 7B on `visual-v1`: only a 450-pair `er-v` pilot of the pools was run later the same day (subsection after next); the other 4,050 pairs and the 7B on `visual-v1` were not run.
- The video-leg diagnostic (RRF with and without the video legs): needs `visual-v1` judgments of the RRF rows, only a 300-row part exists (the 450-pair pilot).
- ER repeatability (one call per pair; run-to-run variance unmeasured).
- Agreement with humans: none exists for either judge on these pairs.

The trust policy keeps the judge advisory: ER has no judge-capability row (A-50 to A-58). These numbers describe an advisory output and change no label, no ranker and no trust cell.

### Judge with facts, er-vf (P7-B3, 500 overlap pairs)

Run 2026-12-21 on the same 500 overlap pairs as the `er-v` study above, with the ER variant `er-vf` (`er-v` plus the physics facts that the 7B reads). Partition `gemini-robotics-er-2-preview__norev__er-vf-v2__58e1beca__6328a02489`: 500 judged, 0 failed. Spend $7.8060 against an estimate of $9.9739. The ledger holds 501 usage rows for this partition against 500 judgments; the cause is not visible in the files. This run supersedes the "er-vf not run" item of the overlap study above. Source: `data/reports/p7/judge/judge-part2.md` section 1 (evaluator, offline, no API, no label written); intervals are cluster bootstraps by query.

- Agreement with the 7B: quadratic weighted kappa 0.198 [0.060, 0.339] against -0.065 [-0.171, 0.049] for `er-v`; paired gain +0.263 [0.114, 0.409]. Exact agreement 0.224 (`er-v` 0.280).
- A constant grade 3 (the 7B's mode) beats both judges on exact agreement (0.398), within 1 grade (0.790) and MAE (0.994); `er-vf` gives 0.224, 0.646 and 1.290.
- Gate AUC: `er-vf` 0.878 [0.828, 0.919], `er-v` 0.569, 7B 0.651. The gates are made of the facts shown to `er-vf`, so this AUC is circular and does not measure judge quality.
- `er-vf` is lenient: 286 of 500 pairs (57 %) get grade 4; mean grade 3.19 against 2.37 for the 7B.
- Frame review of 16 pairs with the largest `er-vf` and `er-v` shifts (labelled interpretation, not a rate): `er-vf` right or consistent with the physics and the gates on 15, undecidable on 1, `er-v` right on none.

### Judge on visual-v1, er-v pilot (P7-B3, 450 pairs)

Run 2026-12-21: 450 pairs (145 queries, 290 episodes) of `visual-v1`, judged with the same `er-v` partition as the overlap study (the pairs are separated by query set). 0 failed. Spend $7.2222 against an estimate of $8.9628. Source: `data/reports/p7/judge/judge-part2.md` section 2.

- Gate AUC 0.586 [0.515, 0.658] (query cluster); RRF rows only 0.541. Hard negatives alone form one class, so they give no AUC.
- Grades 0 to 4: 68 / 172 / 128 / 22 / 60.
- Knowing only "is a hard negative" (no judge) gives AUC 0.708 [0.688, 0.730], above the pooled `er-v` AUC.
- The go criterion suggested in the judge analysis (judge-part2 section 2.4; lower bound above 0.65) is not met. The local 7B has not judged `visual-v1`, so no comparison exists.
- The gates are weak episode-level proxies for a 2 s window and cannot check relations. A low AUC therefore does not prove that ER is bad, and nothing here proves that it is good.
- Not run: the remaining 4,050 `visual-v1` pairs (about $65.00 at the pilot rate; `er_judge` cap remainder $52.20).
- The judge is not used as a label source; A-50 to A-58 are unchanged.

### Caption pilot (P7-K2a)

Partition `gemini-robotics-er-2-preview__er-cap-v1__53d2c5cc`: 60 segments in 59 episodes of `bench-diverse`; 60 calls, 0 failed. Spend $0.8235 against an estimate of $0.8626. Post-check: 51 accepted, 9 rejected (R2_success_claim 4, R4_drop 1, R8_wrong_object 4), a rejection rate of 15.0 % against a ceiling of 50 %. The pilot gate allows the full run to be requested. Source: orchestrator run record of 2026-12-21 (no report file cited).

- Full run (2,891 rendered `event_phase` segments; index `bench-diverse-er`): estimated $41.05 expected, $65.44 ceiling, $20.52 as a batch. The expected cost is above the `er_annotate` cap of $40. **Not approved and not run at the time of the pilot;** the full run was run on 2026-12-22, see [Caption full run (P7-K2b)](#caption-full-run-p7-k2b-run-2026-12-22) below.

### Caption full run (P7-K2b, run 2026-12-22)

Partition `gemini-robotics-er-2-preview__er-cap-v1__53d2c5cc` (the pilot partition, so the 60 pilot answers were cache hits); prompt `er-cap-v1`; options hash `53d2c5cc4dc1`. Interactive calls (no batch).

Run:

- Scope: 2,902 rendered `event_phase` segments of `bench-diverse` in 600 episodes (the 2,902 rows of `data/runs/er-captions-bench-diverse/scope.jsonl`). 79 were skipped for no frames (`request:no_frames`). Of the rest, 60 were done in the pilot and 2,763 were called in the full run; all calls ok, 0 failed. The figures fit: 60 + 2,763 = 2,823 checked, and 2,823 + 79 = 2,902.
- What each scope number counts: 2,902 is the actual run scope (rows of the scope file); 2,823 is the number of captions that went through the post-check (the 2,902 minus the 79 segments without frames); 2,891 is the planning figure of ADR-0023, the spec and D-093, taken before the run. TODO(the cause of the 11-segment difference between 2,891 and 2,902 is not recorded in the files read; the run scope of 2,902 is the one that matches the checked and skipped counts).
- Time: about 3.7 hours (10:41Z to about 14:20Z), about 12 calls per minute.
- Cost: reported cost 38.3436 USD; ledger spend of the run 38.6917 USD. Estimate 40.1838 USD expected, ceiling 64.0561 USD; `--max-usd` 50.2297.

Post-check of the full partition (offline report, digest `2a7882465c52a94153175dc48a40551fc4519f44ed60b08d3913479b37262e6c`):

- Checked 2,823 (including the 60 pilot segments); accepted 2,308; rejected 515 = 18.2 %.
- Rejections by rule: R2_success_claim 163, R8_wrong_object 322, R4_drop 43, R4_collision 8, R4_slip 2, R6_negated_present 5. The rule counts sum to 543, more than the 515 rejected captions, so one caption can break more than one rule (inferred from the counts).

Overlay identity and index (built, no API call; `data/reports/p7/k2/README.md`, Pins):

- Model `gemini-robotics-er-2-preview`, prompt `er-cap-v1`, options `53d2c5cc4dc1`; captions 2,308; `text_reembedded: true`.
- Records sha256 `e70c91376d7f257e9c81f472bb12db224a65d4d14fe1be6594d208fbf9c04333`; overlay sha256 `271e596706063203d9c9483350c67fa8edb469cc8fb8d81e503df01b387a65de`.
- ER captions are an overlay (index name `bench-diverse-er`) and change no document schema. The `bench-diverse` index files are unchanged (sha256 identical before and after the retrieval runs).
- The overlay `docs` table has 145,226 rows against 142,918 for `bench-diverse`, because the 2,308 re-fed documents leave their superseded rows in the table. Both indexes have the same 14,497 distinct rendered segment ids.
- On-disk size of `bench-diverse-er`: 831 MB (`du -sh data/index/bench-diverse-er`, 2026-12-23).

Source: orchestrator run record of 2026-12-22 and `data/reports/p7/k2/README.md`.

### Caption overlay comparison (P7-K2, 2026-12-23): INCONCLUSIVE

Top 10 of the 150 `visual-v1` queries from the production search path (`scene_browse` preset, RRF order, rendered segments only) on `bench-diverse` against `bench-diverse-er`. The union of the two lists, 2,249 pairs, was graded once by the local `Qwen2.5-Coder-7B-Instruct-4bit` text judge (D-097), which reads physics facts and the template caption, never an ER caption or a frame. Source: `data/reports/p7/k2/README.md` and `data/reports/p7/k2/analysis/report.md`.

- Position change: 1,151 of 1,500 top-10 positions differ; 19 queries have an identical ordered list and 23 an identical set.
- NDCG@10 (EN/JA twin clusters, bootstrap B = 2,000): base 0.9096, overlay 0.9269, overlay minus base +0.0173 [+0.0040, +0.0305] (EN +0.0301, JA +0.0045 with 0 inside the interval).
- The judge is nearly constant: grade 3 on 1,963 of 2,246 judged pairs (87.4 %), grade 4 never. 90 of 150 queries have no grade variation. Agreement with ER `er-v` on 154 shared pairs: QWK 0.0699 [-0.049, +0.193], exact 0.110; the best constant rater reaches 0.383.
- Verdict, by ADR-0023 A-68 item 6: a judge that fails its validity check gives no evidence. The report makes no serving recommendation. The only supported statement is that the overlay lists have fewer pairs graded 0 or 1 (177 against 202), mainly in English.
- Not known: the visual quality of the ER captions (no vision judge compared the captions with the frames) and whether the Coder agrees with humans.
- Circularity disclosure: the captions were written by ER from the same keyframes whose physics facts define the Tier 1 labels, and `visual-v1` intended gates are episode-level proxies of the same facts, so an NDCG@10 gain of `bench-diverse-er` over `bench-diverse` on `visual-v1` partly measures agreement of ER with the physics that built the queries; it is not evidence of better retrieval on real data.
- The pinned 7B judge weights (`Qwen2.5-7B-Instruct-4bit`) are absent from the cache (D-094, [decisions-2.md](plans/decisions-2.md)); the Coder replaced it as the cross-check judge (D-097). Cost $0 (local, about 30 minutes of model time per `docs/reports/phase7-report.ja.md`).

### Agent pilot (P7-E5a)

Partition `gemini-robotics-er-2-preview__er-agent-v1__a92893e2`, prompt set `er-agent-v1` (sha256 `03ce572f6737b4d965e60729d6f9f1f101d3acee66ce0a315469df037745513c`). 6 pairs, 51 model turns, 0 failed; invalid-call rate 0.0 % (limit 30 %). Spend $0.7443 against an estimate of $1.5346; cost per pair $0.124 (estimate $0.2558, limit $0.3837). Source: orchestrator run record of 2026-12-21 (no report file cited).

- Success rates were deliberately not read (pre-registered no-peeking rule); this pilot reports cost and validity only.
- Full experiment E5b (100 pairs): estimated at $25.58 expected (ceiling about $32). The user approved it on 2026-12-22 (D-093) and then deferred it on 2026-12-23 (D-101). **Not run;** it needs a new go and a fresh dry run. No success rate or tool effect exists.

### ER plan stage (P7-E5c, run 2026-12-23)

Partition `gemini-robotics-er-2-preview__er-plan-v1__8f0f447c`. Dry-run estimate $4.3200 expected (`--max-usd` $5.40); run with `--confirm-estimate 4.3200`. Source: `data/reports/p7/e5c/run.log` (summary lines) and `docs/plans/decisions-3.md` D-101.

- 400 of 400 slots visited (stop reason: exhausted; the target was 300 accepted plans); 800 model calls, all ok, 0 failed.
- Accepted 286, rejected 114 (`outside_workspace` 99, `ik_unreachable` 14, `path_blocked` 1). By scenario, accepted / rejected: `bin_place` 92 / 8, `shelf_place` 93 / 7, `stack` 74 / 26, `cluttered_pick` 27 / 73.
- Spend $4.2565 (ledger).
- Not done: the corpus `bench-erplan` is not built (Pass 1, Pass 2, annotate and index have not run), so whether the accepted plans succeed in the simulator is unmeasured.

### Media-query evaluation (P7-D3, run 2026-12-22)

ER parses an image or video frame into search fields (prompt `media-parse-v1`) and is scored against the physics ground truth of rendered episodes; the parse then drives the end-to-end retrieval. Source: `data/reports/p7/media/gemini-robotics-er-2-preview__media-parse-v1__7c4f67cb/report.md` and `report.json`; analysis in `data/reports/p7/media/analysis.md` (evaluator, offline, no API; the evaluator reproduced all 9 fields, every stratum cell and the end-to-end numbers with 0 mismatches).

Run:

- Partition `gemini-robotics-er-2-preview__media-parse-v1__7c4f67cb`; options `7c4f67cbe7da`; records `6c08a601e60c`.
- Sample: 60 of the 600 rendered `bench-diverse` episodes (seed 7001, tag 13), equal allocation (robot 30/30, outcome 30/30, shapes 12 each). One `third_person` frame at fraction 0.5 (mid-episode), 320x240. 60 of 60 parses ok.
- Cost: about 0.35 USD actual (ledger); estimate 0.4060 USD expected; ceiling 1.4548 USD. Report digest (`report.json` sha256) `9cb556facb9d29e552b7a39bc381e9ed19c27f1b169018b4a6d4d3df4fb003eb`.
- The first paid run stopped after 28 calls at the `--max-usd` stop (the stop counts per-call ceiling estimates) and was resumed with `--max-usd 1.0`.
- The SigLIP2 embedding step (cache `c146d66c516b`) runs in its own torch-only process; the end-to-end pass runs in a process without torch, because DuckDB plus torch segfaults in one process.

Parse accuracy per field against the physics ground truth (k/60, Wilson 95 % interval; "when answered" uses the answered count; the best constant is chosen after the fact, so it favours the baseline; McNemar exact, paired, parse against constant):

| field | parse k/60 [Wilson 95 %] | when answered (n) | best constant | parse-only / constant-only (McNemar p) |
| :--- | :--- | :--- | :--- | :--- |
| `robot_model` | 0.850 (51) [0.739, 0.919] | 0.911 (56) | ur5e 0.500 (30) | 22 / 1 (p 5.7e-06) |
| `task_type` | 0.367 (22) [0.256, 0.493] | 0.373 (59) | pick_and_place 0.150 (9) | 16 / 3 (p 0.0044) |
| `shape` (target among parsed) | 0.733 (44) [0.610, 0.829] | 0.746 (59) | capsule 0.200 (12) | 35 / 3 (p 6.7e-08) |
| `shape_exact` | 0.583 (35) [0.457, 0.699] | 0.593 (59) | 0.200 (12) | 26 / 3 (p 1.5e-05) |
| `environment_part` (exact set) | 0.650 (39) [0.524, 0.758] | 0.650 (60) | always-empty 0.433 (26) | 17 / 4 (p 0.0072) |
| `outcome` | 0.000 (0) [0.000, 0.060] | n/a (0 answered) | failure 0.500 (30) | 0 / 30 (p 1.9e-09) |
| `failure_kind` | 0.000 (0) [0.000, 0.060] | n/a (0 answered) | none 0.500 (30) | 0 / 30 (p 1.9e-09) |
| `visible_events` | 0.017 (1) [0.003, 0.089] | 1.000 (1) | abstain 0 | 1 / 0 (p 1.0) |
| `failure_frame` (validity check) | 1.000 (60) [0.940, 1.000] | 1.000 (60) | null 60 | n/a |
| `material` (evaluator's scoring, not in `report.json`) | 0.200 (12) [0.118, 0.318] | 0.250 (48) | rubber 0.417 (25) | n/a |

Reading:

- `outcome` and `failure_kind` score 0 only because all 60 answers are `unknown`. One mid-episode frame mostly cannot decide the outcome, so abstention is the safe behaviour; forcing a guess is not recommended.
- Hard-filter safety (does the filter keep the true source): robot_model 51/56 = 0.911, shape 44/59 = 0.746, environment parts 26/32 = 0.812, task_type 22/59 = 0.373; all filters together 14/60 = 0.233. The parsed `task_type` is therefore not usable as a filter.
- `material`: ER answered `plastic` in 46 of 48 answers (truth: rubber 25, wood 11, metal 11, plastic 10, none 3).

End-to-end, leave-one-out (the source episode is not a candidate; k = 10; real cached SigLIP2 vectors; intervals are bootstrap over the 60 episodes):

| policy | class precision@10 [95 %] | same class in top 10, k/60 [Wilson 95 %] | no result | difference to `current` (paired bootstrap) |
| :--- | :--- | :--- | ---: | :--- |
| `current` (accepted trust policy = plain SigLIP2 retrieval) | 0.1733 [0.1183, 0.2333] | 30 [0.377, 0.623] | 0 | baseline |
| `all_soft` (hypothetical) | 0.0650 [0.0233, 0.1150] | 9 [0.081, 0.261] | 0 | -0.1083 [-0.1784, -0.0367] |
| `all_hard` (hypothetical) | 0.1100 [0.0483, 0.1817] | 12 [0.118, 0.318] | 15 | -0.0633 [-0.1533, +0.0333] |
| chance | 0.0092 (600 rendered episodes) | | | |

- `all_soft` is significantly below `current`. `all_hard` is below it on any-hit (McNemar p 9.1e-04 for the any-hit difference) and indistinguishable on precision.
- The visual leg alone already returns the true robot in 99.3 % of the stored top-10 rows (shape 69 %, scenario 60 %); the analysis concludes that the parse (robot 0.911, shape 0.746, task 0.373 when answered) is not better than that retrieval for any field.

Latency: parse p50 3.58 s, p95 5.06 s (max 8.87 s); total p95 5.21 s.

Decision (ADR-0023 A-59 to A-66, proposed; acceptance is at the P7 closing review): no `media_parse.*` row; all eight `media_parse.*` capabilities stay `audit_only`. Consumers may use the parse for the audit-only echo; they may not filter or boost on it.

Limits: n = 60 with strata of 8 to 12 (scenario, shape) or 30 (robot, outcome); one frame, mid-episode, third_person, 320x240; one prompt version and one model; no repeats. The queries are renderings of the indexed corpus, so the `current` figures are optimistic for real images. The MP4 path is not measured. The Franka errors are not shown to come from the rangefinder ray (B-91), which is only suggestively linked to Franka `obstacle` false positives.

## Phase 8 (Code as Search Policies, first iteration)

Measured 2026-12-23 with the local generator only (`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`, revision `019cc73c45c770444708a6dd8690c66243cc5c80`); API cost 0 USD. Pilot scale: 60 counted tasks. The H1 label, its caveats and the pins are in [phase8-code-as-search-policies.md](phase8-code-as-search-policies.md). Source paths in the tables below are relative to `data/reports/p8/` (`x5/` holds the counted look, `probe/` the dev runs and the model-time envelope).

### Dev (`casp-dev`, 20 tasks, tuned on; not counted)

| System | Dev pass | H1 pool, T3 to T7 (14 tasks) | Source |
| :--- | --: | --: | :--- |
| B1 (existing path) | 1 of 20 | 0 of 14 | `probe/envelope.md`; `x5/report.md` (Dev against v1) |
| B4 (`casp-b4-v3`, hints `casp-b4-hints-v1`) | 8 of 20 | 4 of 14 | same |
| P (`casp-gen-v3`, `casp-repair-v3`) | 14 of 20 | 10 of 14 | same |
| O (oracle) | 20 of 20 | not reported | `probe/envelope.md` (row H0); `x5/report.md` (Dev against v1) |

Ablations on the 14 pool tasks, P with `casp-gen-v3`: full 10 of 14; A8 (repair off) 7 of 14; A1 (workspace off) 10 of 14. Source: `probe/envelope.md` (update 2026-12-23, P iteration 2).

### Counted look (`casp-v1`, 60 tasks, one scored run per system)

| | O | B1 | P | B4 |
| :-- | --: | --: | --: | --: |
| all 60 tasks | 60 | 4 (6.7 %) | 44 (73.3 %) | 18 (30.0 %) |
| H1 pool T3 to T7 (45 tasks, 14 templates) | 45 | 0 | 34 (75.6 %) | 9 (20.0 %) |

Source: `x5/report.md` (headline); `x5/results.json`.

- **H0:** oracle 60 of 60; no gap in any class.
- **H1** (P minus B4, pool, template-clustered, 2,000 resamples, seed 20261222): +55.56 points, 95 % interval [+36.96, +74.42]. Pre-registered label: supported. Source: `x5/report.md`; `x5/results.json` (`H1`).
- **H6:** zero violations observed; budget overshoot 0 calls.
- **Cost:** P 72 generation calls on the pool (mean 1.6 per task); B4 284 (mean 6.31). Both 0 USD. Source: `x5/report.md`.

Per class (passed / n), source `x5/report.md` (per class table):

| class | n | O | B1 | P | B4 |
| :-- | --: | --: | --: | --: | --: |
| T1 | 3 | 3 | 0 | 0 | 2 |
| T2 | 4 | 4 | 0 | 4 | 0 |
| T3 | 10 | 10 | 0 | 10 | 4 |
| T4 | 9 | 9 | 0 | 8 | 1 |
| T5 | 9 | 9 | 0 | 5 | 3 |
| T6 | 9 | 9 | 0 | 6 | 1 |
| T7 | 8 | 8 | 0 | 5 | 0 |
| T8 | 8 | 8 | 4 | 6 | 7 |

Seen templates (39 tasks): P 25, B4 12. Unseen templates (21 tasks): P 19, B4 6. Source: `x5/report.md`.

### Post-hoc supplement (D-099, not pre-registered; B4 with the task `params`)

Run `p8-v1-B4-params-dev`: a non-counted `--dev` run in a new partition, same B4 prompt, with the structured task parameters added. Post-hoc; quoted only as a sensitivity result.

| | P | B4 counted | B4 with params |
| :-- | --: | --: | --: |
| all 60 | 44 | 18 | 26 |
| H1 pool T3 to T7 (45) | 34 | 9 | 15 |
| T1 / T2 / T3 / T4 / T5 / T6 / T7 / T8 | 0 / 4 / 10 / 8 / 5 / 6 / 5 / 6 | 2 / 0 / 4 / 1 / 3 / 1 / 0 / 7 | 3 / 0 / 4 / 3 / 5 / 3 / 0 / 8 |

- P minus B4 with params (pool): +42.2 points, 95 % interval [+20.0, +65.2].
- Effect of the params on B4 (pool): +13.3 points, 95 % interval [-2.2, +30.2].

Source: `x5/supp/report.md`.

### Speeds (counted look)

| run | system | median wall per task | sum of per-task wall, 60 tasks | run wall | model seconds (`costs.jsonl`) |
| :-- | :-- | --: | --: | --: | --: |
| `p8-v1-O` | O | not reported | 40.8 s (`oracle_wall_sec_total`) | 83 s | 0 |
| `p8-v1-B1` | B1 | not reported | not reported | 63 s | 0 |
| `p8-v1-P` | P | 7.9 s | 812.0 s | 825 s | 812 |
| `p8-v1-B4` | B4 | 35.7 s | 2,029.8 s | 2,057 s | 2,030 |

Sources: `x5/report.md` (median wall 7.9 s against 35.7 s); `x5/results.json` (`oracle_wall_sec_total`; `wall_sec` of P and B4; P median 7.86 s, B4 median 35.66 s); `probe/envelope.md` (rows X2: wall and model seconds of each run). Run wall includes model load and start-up; per-task sums do not.

### Model-time envelope (D-096: cap 4 hours = 240 min of local model time)

| stage | run id | what | wall s | model s | source |
| :-- | :-- | :-- | --: | --: | :-- |
| H0 | `p8-h0-dev` | oracle O on `casp-dev` (no LLM) | about 60 | 0 | `probe/envelope.md` (20 of 20 pass; not model time) |
| PB | `p8-pb-a8` | P, ablation A8 (one greedy attempt, repair off), `casp-dev` 20 | 172 | 152.1 | `probe/envelope.md` |
| X1 it.0 | `p8-x1-p0` | P default (3 attempts), `casp-dev` 20 | 295 | 284.1 | `probe/envelope.md` |
| X1 it.1 | `p8-x1-p1` | P with `casp-gen-v2` and `casp-repair-v2`, `casp-dev` 20 | 323 | 304.9 | `probe/envelope.md` |
| X1 B1 | `p8-x1-B1-0` | B1, no model | 24 | 0 | `probe/envelope.md` |
| X1 B4 it.0 | `p8-x1-B4-0` | B4 with `casp-b4-v2`, `casp-dev` 20 | 407 | 399.1 | `probe/envelope.md` |
| X1 B4 it.1 | `p8-x1-B4-1` | B4 with `casp-b4-v3` and `casp-b4-hints-v1`, `casp-dev` 20 | 716 | 709.5 | `probe/envelope.md` |
| X1 P it.2 | `p8-x1-p2` | P with `casp-gen-v3` and `casp-repair-v3`, `casp-dev` 20 | 284 | 276.7 | `probe/envelope.md` |
| X1 A8 frozen | `p8-x1-A8-frozen` | A8 on the 14 pool tasks | 188 | see costs | `probe/envelope.md` |
| X1 A1 frozen | `p8-x1-A1-frozen` | A1 on the 14 pool tasks | 251 | see costs | `probe/envelope.md` |
| X4 | unit red-team groups and run-directory scan | 394 tests pass | about 10 | 0 | `probe/envelope.md` |
| X2 O | `p8-v1-O` | oracle, `casp-v1` | 83 | 0 | `probe/envelope.md` |
| X2 B1 | `p8-v1-B1` | existing path, `casp-v1` | 63 | 0 | `probe/envelope.md` |
| X2 P | `p8-v1-P` | policy generator, `casp-v1` | 825 | 812 | `probe/envelope.md` |
| X2 B4 | `p8-v1-B4` | tool-call driver, `casp-v1` | 2,057 | 2,030 | `probe/envelope.md` |
| D-099 | `p8-v1-B4-params-dev` | B4 with params, `--dev`, `casp-v1` | not given | 2,087 | `probe/envelope.md` (supplement); `x5/supp/report.md` |

Used: about 128 of 240 minutes (53 percent), as stated in `probe/envelope.md`. The model seconds of the listed rows add up to about 118 minutes; the A8 and A1 frozen rows give model time only as "see costs", so the difference is not explained in the file.

## Change log

| Date | Change | Task |
| :--- | :--- | :--- |
| 2026-11-27 | Template created; no measurements | P0-14 |
| 2026-11-28 | Phase 1 measurements recorded (capacity, throughput, corpus builds); render fps rows changed from 4 workers to 2 and 8 workers (the 4-worker real-scene figure was not measured) | P1-16 |
| 2026-11-28 | Zarr 2.0 s slice read row relabelled from bench-tiny to bench-small (the corpus that was measured) | P1-16 |
| 2026-11-28 | Post-RV-1 re-measurement: corpus fingerprints changed (contact_summary col 7 and physics_stability_score follow the shared collision classifier; Pass 1 identity and layout version 3 cover controller/descriptor/scene inputs) to bench-tiny 4627f797870d8fa3 and bench-small 0879f26f4fc558c5, each identical across fresh data dirs (bench-tiny x2, bench-small x2); outcome counts unchanged (bench-tiny 10/20, bench-small 106/200, same failure modes); bytes per episode 3,137,377 B (was 3,130,467 B). Wall times of that re-run (bench-small Pass 1 29.2 s and 31.8 s, Pass 2 51.9 s and 66.6 s) are NOT comparable: another project's agents were using about 800% CPU (load average 14-29), so the quiet-machine timings above remain the reference | RV-1 / G1 |
| 2026-11-28 | Phase 2 measurements recorded (segments per episode, vector bytes per segment, annotate/index/search timings on bench-small) | G2 |
| 2026-11-29 | Phase 3 section added: bench-medium build/annotate/index, Tier 1 and Tier 2 label sets, collection, training, harness runs, G3 verdict FAIL (run `p3-eval-27ad7be18ac4`), secondary targets, latency (NOT VALID, host load), mining sweep, leakage check, caveats; status line and placeholder-table pointers updated | P3-23 (values); doc task id TODO(not in tasks-phase-3.md) |
| 2026-11-29 | Phase 3 current run recorded: iteration 3 (B-30, B-31, B-32), val run `p3-eval-val-5371c3db4a2a`, fifth test-split evaluation `p3-eval-cf330fdf543c` (quality digest b2656510...), ADR-0012 rev1 verdicts (shipped: anomaly, mining; fallback: scene, sim), absolute-target checklist with approvals (D-037); latency still not valid, G3 not closed; previous run kept as history | ADR-0012 / D-033..D-037; doc task id TODO(not in tasks-phase-3.md) |
| 2026-11-29 | Phase 4 end-to-end run recorded: eval set 96a199396138c6d9 (bench-gate), simulator run g4-sim (bench-medium), retrain and feature parity for the two shipped profiles, look and negative-control verdicts; G4 FAIL (D-041, mining candidate CONDITIONAL); values from the report files, figures without a report field from log-phase-4.md | P4-11 |
| 2026-12-01 | Phase 5 section added: Vespa against the local backend on bench-medium, native scoring parity, ClickHouse backfill and mirror latency, S3 read cost | P5-EV |
| 2026-12-04 | Second Phase 4 iteration recorded: `bench-gate2` build, index and Tier 2 counts, counted look duration (22 min) and judge call counts of the look and the negative control; verdicts in phase4-feedback.md | P4-16, P4-17 |
| 2026-12-04 | G3 closed: one valid latency block under rule `adr-0020-v1` attached to `p3-eval-cf330fdf543c` (four profiles; DTW warm and cold); the quality verdict `pass` under `adr-0012-rev1` re-derived; latency section, gate status, Phase 3 harness row and open items updated; the 2026-11-29 latency values marked superseded; G4 passed after the final full gate run | P4-00 (G3) |
| 2026-12-05 | Phase 6 section added: `bench-diverse-tiny` build time, `bench-diverse` build, annotate and index, G6-7 latency smoke (reported, not gated); G6 overall PASS in `data/reports/p6/g6.md` | P6-F1, P6-F2, P6-E1; doc P6-DOC |
| 2026-12-20 | Phase 7 section added: paid pilot P7-A5 and base run P7-A6 (estimates, spend, digest, one failed item), ER-Sim-Bench headlines with intervals and trivial baselines, local Qwen2-VL-2B baseline as a floor, trust status; ablations not run | P7-A5, P7-A6, P7-A8; doc task P7-DOCb (ad hoc, recorded in log-phase-7-4.md) |
| 2026-12-21 | Phase 7 subsections added: annotation audit P7-C2 (259 episodes, 176 new calls, spend, strict rates per stratum, triage classes, confirmed-defect tiers against the D-10 literal, limits) and judge overlap study P7-B3 (500 pairs, kappa, gate AUC, grade distributions, frame review, not-measured list); visual-v1 pools and er-vf not run; judge stays advisory (no judge row) | P7-C2, P7-C3, P7-B3, P7-B4 (part 1); doc task P7-DOCc (ad hoc) |
| 2026-12-21 | Phase 7 subsections added: judge with facts `er-vf` on the 500 overlap pairs (kappa, gate AUC and its circularity, leniency, frame review), `er-v` pilot on 450 `visual-v1` pairs (gate AUC, source-only baseline, go criterion not met, 4,050 pairs not run), caption pilot P7-K2a (60 segments, 15.0 % rejected, full run not approved), agent pilot P7-E5a (6 pairs, cost per pair, full run not approved); paid-runs cumulative row set to the ledger total $73.99 | P7-B3, P7-B4 (part 2), P7-K2a, P7-E5a; doc task P7-DOCd (ad hoc) |
| 2026-12-22 | Phase 7 subsections added: caption full run P7-K2b (2,763 calls, 0 failed, 18.2 % of 2,823 checked rejected, overlay identity; overlay build and NDCG@10 comparison not done) and media-query evaluation P7-D3 (60 parses, per-field accuracy with intervals and best constants, end-to-end leave-one-out, latency, ADR-0023 A-59 to A-66 proposed with no `media_parse` row); paid-runs table rows for C2, B3, K2a, E5a, K2b and D3 added; cumulative row set to the ledger total 112.68 USD, with a TODO on the er_annotate split | P7-K2b, P7-D3, P7-C2, P7-B3, P7-K2a, P7-E5a; doc task P7-DOCe (ad hoc) |
