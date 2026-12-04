# Phase 3: exact TS reranking and profile LTR (how-to and design note)

Status: the Phase 3 code is in place. G3 is decided under the revised rule `adr-0012-rev1` ([ADR-0012](decisions/0012-g3-revision-rev1.md)) on the shipped profiles of `configs/ltr/ship.yaml`: `sensor_anomaly_debug` and `training_data_mining` PASS(rev1) and shipped; `scene_discovery` and `sim_config_match` serve the RRF order (`rrf_fallback`). The quality side of the current final run `p3-eval-cf330fdf543c` is `pass`, and **G3 is closed on 2026-12-04** (quality under `adr-0012-rev1`, latency under `adr-0020-v1`; see the paragraph below). The earlier latency blocks had host load above 2.0 and are not valid (history). The previous final run `p3-eval-27ad7be18ac4` was FAIL under the ADR-0009 rule and is kept as history. Measured values, caveats and open items: [benchmarks.md, Phase 3 section](benchmarks.md#phase-3-exact-ts-reranking-features-labels-and-evaluation-bench-medium). Phase 4 promotion is covered by [ADR-0013](decisions/0013-feedback-loop-and-promotion.md) (pointer only).

**G3 closed (2026-12-04).** Quality: `robosearch eval verdict --report <data dir>/reports/p3-eval/p3-eval-cf330fdf543c/report.json --rule adr-0012-rev1 --write` gives `G3: pass (rule adr-0012-rev1)`; the stored decisions equal the re-derived ones, the verdicts are unchanged and the `quality_digest` is `b2656510...`. Latency: one valid latency block was attached on 2026-12-04 under validity rule `adr-0020-v1` (ADR-0020; user decisions D-060 and D-061). This rule replaces the ADR-0009 check "1-minute load average at most 2.0 at the start", which was not met in about 11 hours of waiting. It requires a whole-host CPU busy mean of at most 0.40 over the 60 s before each profile; each profile holds its own heavy lock, and no pytest process may run. Nothing is checked during the timed passes. All four blocks are `latency_valid: true`. The gate test `tests/ranking_eval/test_ranking_gate.py` (with `ROBOSEARCH_G3_REPORT` and `ROBOSEARCH_G3_RULE=adr-0012-rev1`) passes 24 tests; before the valid block it was 19 passed and 5 failed on the latency items. p95 end to end: scene_discovery 155.1 ms (target < 300, met), sensor_anomaly_debug 202.4 ms (target < 800, met), sim_config_match 58.0 ms (target < 150, met), training_data_mining 107.2 ms (reported, no target). DTW over at least 200 candidates: warm p95 136.4 ms (budget 250, met), cold p95 270.2 ms (reported). Values, samples and host figures: [benchmarks.md, Latency, valid measurement (2026-12-04)](benchmarks.md#latency-valid-measurement-2026-12-04). The 2026-11-29 invalid blocks are kept as history.

Decisions this note relies on: [ADR-0009](decisions/0009-evaluation-metrics.md) (metric definitions and the G3 rule), [ADR-0010](decisions/0010-recall-request-and-candidate-contract.md) (addendum 2026-11-29: query-by-example, default filters, candidate filter, DTW hook), [ADR-0011](decisions/0011-tier2-judge.md) (Tier 2 judge). Plan decisions D-025 to D-032 are in [docs/plans/decisions.md](plans/decisions.md).

## 1. What Phase 3 adds

| Layer | Module (under `src/robosearch/`) | Role |
| :--- | :--- | :--- |
| L4 `search/` | `dtw_reranker.py`, `_dtw/`, `query_by_example.py`, `_orchestrator/defaults.py` | exact Subsequence DTW on `canonical_50hz`; query-by-example; per-profile default filters; per-call candidate filter (evaluation hook) |
| L5 `ltr/` | `features.py`, `_features/` | the only mapper from raw measurements to the 36 `FEATURE_SPEC` values |
| L5 `ltr/` | `ranker.py`, `_ranker/`, `feature_logger.py`, `_logging/` | LightGBM reranker behind the `Reranker` Protocol; asynchronous search log |
| L5 `ltr/` | `_labels/tier1_*.py`, `leakage.py`, `labeler.py` | Tier 1 Silver labels, leakage report, ablation masks |
| L5 `ltr/` | `_labels/judge*.py` | Tier 2 judge runner, prompt variants, partitioned cache |
| L5 `ltr/` | `collect.py`, `_collect/` | log-only collection of training frames and their verification |
| L5 `ltr/` | `trainer.py`, `_training/`, `exporter.py`, `_export/` | per-profile training, export, MLflow |
| L5 `ltr/` | `evaluation.py`, `_eval/` | ADR-0009 harness: `run`, `latency`, `verdict`; G3 gate logic (`_eval/gate.py`) |
| L6 `api/`, `cli.py` | `api/serving.py`, `api/routes_search.py`, `robosearch train / eval / serve` | wiring: models, DTW prewarm, endpoints, CLI |

Configuration: `configs/search/profiles.yaml` and `dtw.yaml`; `configs/ltr/` holds `collect.yaml`, `labels.yaml`, `trainer.yaml`, `eval.yaml`, `judge.yaml`, `ranker.yaml`, `logger.yaml`, `video_legs.yaml`, and `ship.yaml` (ADR-0012: the shipped and `rrf_fallback` profiles). The Tier 2 judge model is the `judge` row of `configs/providers.yaml` (local, MLX, pinned revision).

## 2. Pipeline: collect, train, export, serve, evaluate

1. **Tier 1 labels.** `ensure_tier1` builds the queries and graded qrels of the corpus (`bench-medium`), seed 42, with pools restricted to the query's own episode split and the seed episode excluded.
2. **Collect.** Every Tier 1 query runs through the production stack with the LTR reranker in log-only mode: the RRF order is served and the features of every fused candidate are logged. The logged features are joined with the Tier 1 grades, verified by a parity replay, and written as one training set per profile.
3. **Train.** One LightGBM LambdaMART model per profile. Early stopping and configuration choice use the validation split only. The test split is printed only with `--report-test`.
4. **Export.** Full and masked models are exported with a manifest (`feature_spec_hash`, trainer config hash, sha256), and each training run is logged to a local MLflow store.
5. **Serve.** `robosearch serve` loads the model that the promoted pointer `<data dir>/models/<profile>/PROMOTED.json` names, not the latest export (ADR-0013 D-7; see [phase4-feedback.md](phase4-feedback.md)). A model that is stale, corrupt or rejected is skipped and that profile serves the RRF order. A profile listed in `rrf_fallback_profiles` of `configs/ltr/ship.yaml` serves the RRF order unless a promoted pointer with qualifying fresh evidence names a version (ADR-0012 D-8 as amended by ADR-0013 D-7); a demotion recorded in the pointer also serves the RRF order. Serving writes the feature log.
6. **Evaluate.** `robosearch eval run` compares RRF, model and masked model on the Tier 1 test fold and the Tier 2 set, and writes `report.json` and `report.md`. `eval verdict` re-derives the verdicts from a stored report.

Tier 2 labels are made separately by the judge (section 6). Stage B, C and D judging adds pairs that the harness lists in `stage_b_pairs.json`.

## 3. Commands

Repository root, macOS defaults (CLAUDE.md 9.3). Commands below were checked against the source (`--help` could not be run in this session; see the report). Heavy jobs run under the machine-wide lock (CLAUDE.md 10.6): `uv run --no-sync python scripts/heavy_lock.py -- <command>`. The lock wrapper accepts `--timeout`, `--grace`, `--label`, `--lock-path` and `--status` (`scripts/heavy_lock.py`).

Tier 1 only (creates or reads the qrels, no models):

```bash
uv run --no-sync python -m robosearch.ltr.collect tier1
```

Collection (heavy; opens the index with its exclusive writer lock; form from the module docstring):

```bash
uv run --no-sync python scripts/heavy_lock.py --timeout 1800 --label p3-16-collect -- env ROBOSEARCH_WORKERS=2 HF_HUB_OFFLINE=1 uv run --no-sync python -m robosearch.ltr.collect run --tier1-version <version>
```

`collect run` requires `--tier1-version <version>`: the EXISTING Tier 1 version to collect, given explicitly (ADR-0019 D-6 pins every development command to a version). A missing, empty or floating version is refused with exit 2 before anything is opened (`ltr/collect.py`, `main`). `collect tier1` prints the version to use (`tier1 version: <version>`). `collect run` also accepts `--limit-per-profile N` (pilot), `--run-id ID` and `--version V` (frames version). The global `--config PATH` goes before the subcommand. `collect.py` does not pin `OMP_NUM_THREADS`; set it in the environment for collection too (section 7).

Training (`--profile` takes `scene_discovery`, `sensor_anomaly_debug`, `training_data_mining`, `sim_config_match` or `all`):

```bash
uv run --no-sync robosearch train --profile all
```

- Prints validation metrics against RRF; `--report-test` also prints test metrics (look at the test split once per frozen config).
- `--frames-version V` (default: the newest version holding the profile), `--corpus` (default `bench-medium`), `--masked/--no-masked` (default on; skipped with a note when a profile's mask is empty), `--export/--no-export` (default on: writes `data/models` and `data/models-masked`; an export does not change what is served, only `robosearch promote` moves the pointer, ADR-0013 D-6 and D-7), `--config PATH`, `--json`.

Evaluation (heavy; holds the exclusive index lock; a completed run exits 0 whatever the verdict):

```bash
uv run --no-sync robosearch eval run --split val
uv run --no-sync robosearch eval run --split test
uv run --no-sync robosearch eval verdict --report <data dir>/reports/p3-eval/<run id>/report.json
uv run --no-sync robosearch eval verdict --report <data dir>/reports/p3-eval/<run id>/report.json --rule adr-0012-rev1
uv run --no-sync robosearch eval verdict --report <data dir>/reports/p3-eval/<run id>/report.json --rule adr-0012-rev1 --write
uv run --no-sync robosearch eval latency
```

- `--split val` picks settings without reading the test fold; it implies `--no-tier2` and computes no verdict. `--split test` (default) is the gate run.
- `run` options: `--model-root` (default `<data dir>/models`), `--masked-model-root` (default none: the masked rows are `not_run`), `--tier1-version`, `--no-tier2`, `--profiles-config`, `--fresh-vectors`, `--limit-per-profile N`, `--run-id`, `--out-dir`, `--config`, `--json`.
- `latency` takes `--model-root`, `--masked-model-root`, `--tier1-version`, `--limit-per-profile`, `--run-id`, `--out-dir`, `--config` and `--json`.
- `verdict` exits 1 only when the stored decisions differ from the re-derived ones.
- `verdict --rule adr-0009` or `--rule adr-0012-rev1` derives the verdicts under that rule. Without `--rule` the rule stored in the report is used; a report without `g3_rule` is `adr-0009`. A different rule is data (exit 0). `--write` writes `verdict.<rule>.json` beside the report (for the current run: `verdict.adr-0012-rev1.json`); it never modifies `report.json`.
- The stored final run `p3-eval-cf330fdf543c` has no `g3_rule` field in `report.json`, so the gate test (section 10) needs `ROBOSEARCH_G3_RULE=adr-0012-rev1` for it.
- Output goes to `data/reports/p3-eval/<run id>/` unless `--out-dir` is given.

Serving:

```bash
uv run --no-sync robosearch serve --index-name bench-medium
```

- Default bind `127.0.0.1:8000`; `--allow-remote` is needed for another address (the API has no authentication).
- `--index-name` defaults to `default`. `--check` builds the app, runs its startup once, prints the health summary and exits (0 ok, 1 degraded), without binding a port.
- LTR flags: `--no-ltr` (serve RRF order, no models, no feature log), `--no-ltr-log` (serve models without writing the feature log), `--models-dir DIR` (default `<data dir>/models`; the version each `PROMOTED.json` names, ADR-0013 D-7), `--no-dtw-prewarm` (do not load the index's episodes into the DTW cache at startup).
- Ship config (ADR-0012 D-8): a profile in `rrf_fallback_profiles` of `configs/ltr/ship.yaml` is served with the RRF order (`model_version` null, mode `rrf`); its model files stay on disk. If `ship.yaml` is missing or invalid, no model is served and the process still starts. At startup the command prints one `ltr:` line to stderr (LTR on); with `--check` it prints `profiles: <profile>=<model version or rrf>` and a `serving models: ...; ...; rrf fallback: ...` line (reasons included; ADR-0013 D-14 adds the experiment and promotion-warning lines).
- Endpoints (`api/routes_search.py`): `POST /v1/search`, `POST /v1/search/example` (query by segment, waveform and/or clip), `GET /v1/similar/{segment_id}`, `GET /v1/segments/{segment_id}`, `GET /v1/health`. Media: `GET /v1/media/episodes/{episode_id}/video/{camera}`, `GET /v1/media/episodes/{episode_id}/telemetry`. Phase 4 routes: `POST /v1/feedback`, `POST /v1/export`, `GET|HEAD /v1/export/{export_id}/download` and the web UI at `/ui/` (see [phase4-feedback.md](phase4-feedback.md)).

Do not start the app with `uvicorn robosearch.api.app:app` directly for LTR: only `robosearch serve` pins OMP (B-29).

## 4. Artifacts

Paths are under the data directory (`ROBOSEARCH_DATA_DIR`, default `./data`).

| Path | Content | Written by |
| :--- | :--- | :--- |
| `labels/tier1/<corpus>/<version>/` | `qrels.parquet`, `queries.jsonl`, `manifest.json` (counts, sha256), `leakage_report.json` and `.md` | `collect tier1`, `collect run` |
| `labels/tier2/queries/v1/` | 150 hand-written queries (path in `eval.yaml`) | evaluator (hand-written) |
| `labels/tier2/<partition>/` | `judgments.jsonl`, `partition.json` (one judge identity per partition) | judge runner |
| `labels/tier2/qrels/v1` to `v4/` | read-only views over one partition: `qrels.jsonl`, `query_map.json`, `manifest.json` | judge stages |
| `labels/frames/<corpus>/<version>/` | `<profile>.parquet` per profile, `manifest.json` (feature names, `feature_spec_hash`, verify block, per-profile counts) | `collect run` |
| `logs/collect/<run id>/` | collection journal, run descriptor, feature partitions | `collect run` |
| `logs/search/` | serving feature log (`QueryLogRecord` and `FeatureLog` partitions) | `serve` (unless `--no-ltr-log`) |
| `models/<profile>/<version>/` | full model with manifest and sidecar | `train` (export) |
| `models/<profile>/PROMOTED.json` | the pointer that serving resolves: the served version, experiment, demotions (ADR-0013 D-7) | `promote init, run, rollback, share` only |
| `models-masked/<profile>/<version>/` | masked (ablation) twin | `train` (export) |
| `mlruns/` | local MLflow store (`file://<data dir>/mlruns`) | `train` |
| `reports/p3-eval/<run id>/` | `report.json` (authoritative), `report.md`, `lists.parquet`, `query_vectors.npz/json`, `per_query.json`, `stage_b_pairs.json` | `eval run` |
| `index/bench-medium/` | the search index used for collection and evaluation | `index` |

Existing `reports/p3-eval/` runs (the scoring history) are listed in the benchmarks section.

## 5. Tier 1 label rules

Summary of `src/robosearch/ltr/_labels/tier1_rules.py`. Grades 0 to 4; the rules read ground-truth scenario metadata only (episode parameters, outcomes, GT event tokens, phase, seed episode), never a search-time value such as DTW, BM25, cosine or RRF.

- **scene_discovery.** 0 when the failure mode differs. 1 when the outcome is equal but a mentioned robot, task or object shape differs. 2 when the scene matches but no alignment fact matches. 3 or 4 for partial or full matches of the mentioned phase and event subsequence.
- **sensor_anomaly_debug.** 0 when the failure mode differs or the signature is empty. Otherwise `s = 1 - lev / max(len)` between the GT signature and the segment's GT event sequence: 4 when identical, 3 when `s >= 0.75`, 2 when `s >= 0.5`, 1 when `s > 0`, else 0 (`labels.yaml`).
- **training_data_mining.** 0 unless the segment is a clean success (`task_success` true, not divergence, stability >= 0.8). 1 when a mentioned robot, task or shape differs. 2 when the segment contains an anomaly token or lies in an approach phase. 3 in a contact phase (CONTACT, RELEASE), or in a core phase (GRASP_LIFT, MANIPULATE) with stability below 0.99. 4 in a core phase with stability >= 0.99.
- **sim_config_match.** 0 when a mentioned robot, task or control mode differs or a value is missing. Otherwise `d` is the larger of the normalised log-mass distance (span `ln(1.5/0.05)`) and the friction distance (span 1.3): 4 when `d <= 0.05`, 3 when `<= 0.10`, 2 when `<= 0.20`, 1 when `<= 0.35`, else 0.

The seed episode of a query is excluded (grade 0), and candidates come from the query's own split. Queries are mutated copies of a seed segment (`_labels/queries.py`).

## 6. Tier 2 judge

- Model: `mlx-community/Qwen2.5-7B-Instruct-4bit` at revision `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` (local tier, `configs/providers.yaml` `judge`). Prompt variant `v2s` (`PROMPT_VERSION` `tier2-judge-v2s`, `configs/ltr/judge.yaml`). Zero API cost; the API tier was not used (ADR-0011).
- Cache: `(query_hash, segment_id)` inside a partition of the judge identity. A different model, revision, prompt variant or option starts a new partition; labels never mix.
- Runner: `JudgeRunner` in `_labels/judge.py`. **No CLI command runs it.** The recorded stage runs were scripts in `data/reports/p3-06/scripts/` (`full_label_run.py`, `stage_b_run.py`); their invocations follow the heavy-lock pattern `uv run --no-sync python scripts/heavy_lock.py --label <name> -- env HF_HUB_OFFLINE=1 ROBOSEARCH_WORKERS=2 uv run --no-sync python data/reports/p3-06/scripts/<script>.py` (the scripts are under gitignored `data/`).
- Limits (ADR-0011): lenient (65.8 % of grades >= 3), weaker on Japanese queries, text-only, and it sees the same ground-truth facts as the Tier 1 rules. It is a leakage check with limited power, not a second significance test.

## 7. Leakage report, ablation masks and the OMP pin

- `_labels/leakage.py` holds `FINDINGS`: for each rule signal and feature, an exposure (`direct`, `indirect`, `proxy`, `none`) and a handling (`accepted_by_design`, `different_source`, `masked_in_ablation`). Import-time checks reject unknown features and signals.
- `ablation_feature_mask(profile)` is the union of the `direct` and `proxy` findings with `masked_in_ablation`. Current masks (`data/reports/p3-22/leakage_full.md`):
  - scene_discovery: anomaly_score, physics_stability_score, segment_entropy, sensor_snr_db, task_success_flag, torque_sat_ratio (proxies only; the scene rule has no direct feature).
  - sensor_anomaly_debug: event_jaccard, event_levenshtein_norm, event_order_match, task_success_flag.
  - training_data_mining: task_success_flag and physics_stability_score (direct; constant after the default filters, so the mask is nearly vacuous, D-032) plus four item-static proxies: anomaly_score, segment_entropy, sensor_snr_db, torque_sat_ratio (P3-22).
  - sim_config_match: ctrl_mode_exact, delta_friction_abs, delta_mass_abs, robot_model_exact, task_type_exact.
- The masked twin is trained with the same config, seed and thread count, without the mask. The harness reports it as `masked` and sets `rule_relearning` when its Tier 1 mean delta is <= 0 on NDCG@10 or MRR (ADR-0009 D6).
- The full-matrix check (`leakage_full.md`, all 36 features, training rows only) found |rho| > 0.5 for `bm25_entities` (mining, not masked), and for `rrf_rank_score` and `cos_text_caption` (sim, not masked). The generating script is not in the repo (benchmarks open items).
- Empirical part: `empirical_check` takes the feature matrix as an argument and never imports `ltr/features.py`.
- OMP: `robosearch train`, `eval` and `serve` call `_pin_omp_threads()`, which sets `OMP_NUM_THREADS=1` when it is unset (`cli.py`); the Phase 4 commands `retrain`, `promote` and `simulate` pin it too. `ltr.collect` and `uvicorn` do not. Torch and LightGBM in one process crash otherwise (finding F2, B-28). For the eval and collect commands, also set `OMP_NUM_THREADS=1` in the environment, as the P3-13 and P3-14 runs did.

## 8. Feature rule: what to do when FEATURE_SPEC changes

CLAUDE.md 9.2 (feature rule) requires, in one change: `schemas/ltr.py` (`FEATURE_SPEC`), `ltr/features.py` (the only mapper; invariant 6), `tests/ranking_eval/test_feature_skew.py`, and a retraining note in `docs/`. `vespa_app/` only if a native scorer exists (not in Phase 3).

The code enforces the rest:

- A features partition written under another `FEATURE_SPEC` raises `FeatureSpecMismatch` when read (`_logging/reader.py`). Old logs cannot be reused as they are.
- A saved training dataset with a stale spec, or altered data, is refused on load (`_training/dataset.py`).
- `exporter.load_model_dir` raises `StaleModelError` when the model's `feature_spec_hash` differs from the running spec. `robosearch serve` skips such a model and serves RRF for that profile; health reports the skip with a `ModelSkipCode` (`api/models.py`), not the reason `stale`.

Steps after a feature change:

1. Update `FEATURE_SPEC` and `ltr/features.py` together; run `tests/ranking_eval/test_feature_skew.py` and the features unit tests.
2. Re-collect the training frames (`collect run`; a new frames version). Each frames manifest records the spec hash.
3. Retrain (`train --profile all`), which exports new versions with the new hash.
4. Use `eval run --split val` while tuning. A test-split run is for a frozen configuration only (ADR-0009: definitions are frozen; a change to a definition needs a new ADR).
5. Write the retraining note in `docs/` (benchmarks Phase 3 section). Any feature change after a G3 run needs a new harness run before a verdict is quoted.

## 9. G3 decision rule (ADR-0009 D6, one line per step)

1. Paired delta per query: metric(model) minus metric(RRF baseline), over queries defined for both; metrics NDCG@10 and MRR; tiers 1 and 2.
2. Cluster bootstrap: B = 10,000; resampling unit = seed episode (Tier 1) or EN/JA twin pair (Tier 2); 95 % percentile CI; rng `default_rng([0, tier, profile_idx, metric_idx])`.
3. `T1_strict`: both Tier 1 metrics have mean delta > 0 and CI lower bound > 0.
4. `T2_positive`: both Tier 2 mean deltas > 0. `T2_strong`: additionally CI lower bound > 0 for both.
5. `rule_relearning`: raised when the masked twin's Tier 1 mean delta is <= 0 on NDCG@10 or MRR.
6. PASS: `T1_strict`, `T2_strong`, flag not raised.
7. CONDITIONAL: `T1_strict`, `T2_positive`, and (`T2_weak` or flag raised). Counts as a pass only when the user accepts it.
8. FAIL: not `T1_strict`, or not `T2_positive`.
9. not_evaluable: fewer than 50 Tier 1 test queries with defined NDCG@10; more than 15 % empty pools (addendum A1); Tier 2 mean top-10 coverage below 0.95 for any ranker (then the Tier 2 numbers are provisional).
10. G3 passes iff all four profiles are PASS (or CONDITIONAL and accepted). The absolute targets (ADR-0009 D4) are a separate checklist.

### 9.1 Rule in force for the shipped profiles: `adr-0012-rev1` (ADR-0012)

ADR-0012 (2026-11-29, a user decision taken after five looks at the test split) replaces the verdict table of ADR-0009 D6 for the shipping decision. Steps 1 to 3 and 5 above are unchanged (paired deltas, cluster bootstrap, `T1_strict`, `rule_relearning`); the rev1 changes are these.

1. `T2_no_harm` (replaces `T2_positive` and `T2_strong` as a verdict input): for **both** NDCG@10 and MRR on Tier 2, the CI **upper** bound is `>= 0.0`. The margin is zero: an upper bound of exactly 0.0 passes. The config is `configs/ltr/eval.yaml` (`g3_rule: adr-0012-rev1`, `t2_no_harm.ci_upper_min: 0.0`).
2. `T2_positive` and `T2_strong` are still computed and reported as annotations, not as inputs.
3. Verdict, checked in this order: `not_evaluable` (the step 9 conditions) → `FAIL` if not `T1_strict` or not `T2_no_harm` → `PASS(rev1)` if `T1_strict`, `T2_no_harm` and not `rule_relearning` → `CONDITIONAL` if `T1_strict`, `T2_no_harm` and `rule_relearning` is raised (or `not_run`).
4. Fallback profiles get `verdict: "rrf_fallback"` and an informational `evidence_verdict`. They are not in the G3 conjunction.
5. G3 (rev1) is `pass` iff every **shipped** profile is PASS(rev1); `fail` if any is FAIL; else `not_evaluable` if any is; else `conditional`.
6. Power: at the observed CI widths the guard detects a Tier 2 harm only when the mean is below about -0.05 (NDCG@10) or -0.10 (MRR). It is a protection against large harm, not evidence of equivalence. There is no multiple-comparison correction.
7. Targets: a shipped profile's target is measured on the model list; a `rrf_fallback` profile's target on the RRF list (`ranker` recorded). The approved deviations are listed in `ship.yaml` (`approved_deviations`), and an approval changes no status or value.

The stored `report.json` of the final run carries the ADR-0009 `decisions`; the rev1 decisions are in `verdict.adr-0012-rev1.json` beside it (schema `robosearch-g3-verdict-v1`, field `evaluated_after_test_looks: 5`).

## 10. Gate test and its acceptance variables

`tests/ranking_eval/test_ranking_gate.py` reads one stored test-split report and recomputes nothing. Logic: `src/robosearch/ltr/_eval/gate.py`.

- `ROBOSEARCH_G3_REPORT`: path of the `report.json` to check. Required; the module is skipped without it (no guessing of "the newest report"). A val-split report fails.
- `ROBOSEARCH_G3_RULE`: the G3 rule for a report that carries no `g3_rule` field. Default `adr-0009`. A report that carries a rule is never read under another one. The stored final run `p3-eval-cf330fdf543c` needs `ROBOSEARCH_G3_RULE=adr-0012-rev1`.
- `ROBOSEARCH_G3_ACCEPT_CONDITIONAL`: comma-separated profile names accepted as CONDITIONAL. Not needed for the current run (no CONDITIONAL is expected under rev1; the old `training_data_mining` CONDITIONAL is PASS(rev1)); it stays supported for a future flag-raised or `not_run` case.
- `ROBOSEARCH_G3_ACCEPT_DEVIATIONS`: comma-separated `<profile>:<target>` ids that may be `not_met` or `unattainable_on_corpus`. Under rev1 the gate also accepts the five ids listed in `configs/ltr/ship.yaml` (`approved_deviations`, approved 2026-11-29: `sensor_anomaly_debug:recall_episode@50`, `sim_config_match:param_error`, `sensor_anomaly_debug:mrr`, `training_data_mining:diversity_gain`, `scene_discovery:ndcg@10`). An approval changes no status: the item is still reported as stored. Ids used by the tests: `scene_discovery:ndcg@10`, `sensor_anomaly_debug:recall_episode@50`, `sensor_anomaly_debug:mrr`, `training_data_mining:diversity_gain`, `training_data_mining:corrupted_rate`, `sim_config_match:param_error`, `<profile>:latency_p95` (three profiles), `sensor_anomaly_debug:dtw_200`.
- Latency and DTW items fail when the latency block is not valid, and a deviation cannot accept an invalid block (`gate.py`). A latency block is evidence only if it passes the provenance checks of `ltr/_eval/latency_gate.py`: it timed the whole query set of the report (no `--limit-per-profile`), on the path the profile serves (the report's model for a served profile, no model for an `rrf_fallback` one), against the committed budgets; `latency_valid` is true and the block's `validity_rule` is met (`adr-0020-v1` from 2026-12-04: the whole-host CPU busy mean over the 60 s before each profile is at most 0.40; the 1-minute load average at the start is recorded only, replacing the ADR-0009 load-average check); `met` and `not_met` agree with the stored p95 and budget.
- Approvals in `ship.yaml` are honoured only for a report whose `quality_digest` equals `evidence_quality_digest` in `configs/ltr/ship.yaml`, and whose quality and decisions sections recompute to that digest (`gate.py`). A new evaluation run needs new approvals from the user. The latency ids (`<profile>:latency_p95`) and `sensor_anomaly_debug:dtw_200` are not approved by the user. Under rev1 a `rrf_fallback` profile must carry `verdict` `rrf_fallback` and must not be on the shipped list of `ship.yaml`.

Form: `ROBOSEARCH_G3_REPORT=<path to report.json> uv run pytest tests/ranking_eval/test_ranking_gate.py` (the suite form of CLAUDE.md 9.3 is `uv run pytest tests/ranking_eval`; the gate module is skipped without the variable).

For the current run (rev1), the user approved on 2026-11-29 the five deviations listed above (ADR-0012 D-3, its addendum and PLAN D-037). The latency items were closed on 2026-12-04 by one valid measurement under `adr-0020-v1` (see the "G3 closed" paragraph at the top). No environment variable is set in this repository.

## 11. Known weak points (backlog B-24 to B-32)

- **B-24.** Feature edge cases: `cross_modal_gap` reads `|0 - cos_motion|` for single-camera segments; BM25 features read 0.0 without a query text embedding (gated by `has_query_text`); `delta_*` = 0.0 is ambiguous (disambiguated by `has_param_targets`); `unordered_match` is exponential in query tokens.
- **B-25.** Cold DTW reads cost 577 to 956 ms for 200 candidates; the 250 ms budget holds warm only (D-026). The cache is keyed by URI and goes stale after a rewrite unless `clear_cache()` is called.
- **B-26.** Answered: E-B26 chose per-query weights, scheme S2 (ADR-0008 addendum A1). Still open: the MLflow file store refuses without `MLFLOW_ALLOW_FILE_STORE`.
- **B-27.** The `param_only` leg cuts k = 200 by `segment_id` among tied scores; example queries down-weight it (0.25). On the test fold, 21 of 190 sim queries have an empty held-out pool (11 %, baseline-only run; addendum A1). 4.9 % of segments are shorter than 0.2 s and have no DTW distance.
- **B-28.** Torch and LightGBM in one process crash unless `OMP_NUM_THREADS=1`; pinned by the CLI commands (section 7).
- **B-29.** Closed on 2026-11-29 (P4-06 and P4-07): `model_version` is now a per-query value (`SearchResponse.model_version`, the version of that query's reranked candidates). The OMP pin is applied by `robosearch serve`, `retrain`, `promote` and `simulate`, not by a bare `uvicorn` start.
- **B-30.** Text-video features are 0.0 in every collected row: the router emits video vectors only for visual queries, so the video legs never ran during collection. Scene relevance therefore cannot use them yet.
  *Status (iteration 3, 2026-11-29): fixed for `scene_discovery` by the video legs (`configs/search/profiles.yaml` `video_legs`, `configs/ltr/video_legs.yaml`, `search/_orchestrator/video_legs.py`; pilot: `cos_text_video` non-zero in 47 % of scene rows). The mining ablation mask was extended with the item-static proxies (P3-22; section 7). Open: no ablation of the video legs was run, and the absolute scene NDCG@10 fell in the current run (benchmarks, Phase 3 section).*
- **B-31.** DTW windows are clipped at episode boundaries and capped at `max_window_sec` 5.0 s (`dtw.yaml`); an unmeasured force channel reads 0.0, which means "perfect" for `subseq_dtw_force` and `xcorr_peak_force`. Both need re-collection and retraining.
  *Status (iteration 3, 2026-11-29): fixed in code (`configs/search/dtw.yaml`: the window is shifted into the episode at boundaries; unmeasured channels get an explicit fill, `distance_fill` 4.0 and `xcorr_fill` 0.0; `max_window_sec` 5.0 to 7.0). Re-collection and retraining were run in iteration 3. Open: the real-lake test is not recorded as run in the log, and the 7.0 s window has no latency measurement.*
- **B-32.** `LTRReranker` breaks score ties by candidate id, while ADR-0009 and the trainer break ties by RRF position; logged `rank_pre_postprocess` in model mode is the previous model's rank; early stopping and the harness use different gains and skip rules; `not_evaluable` hides a Tier 1 failure in the G3 summary; `event_levenshtein_norm` is whole-sequence.
  *Status (iteration 3, 2026-11-29): the tie-break part is fixed (log P3-14, "B-32 tie-break DONE"). Still open: the early-stopping mismatch (LightGBM's gain and skip rules differ from the harness), and `rank_pre_postprocess` in model mode (it is the previous model's rank; IPW uses `rank_displayed` and `rrf_position`, D-036). The other sub-items are not recorded as fixed in the log.*

Mining default filters and `mmr_lambda` 0.2 (D-030, D-031) trade NDCG@10 for diversity; the +20 % diversity target is not reached (benchmarks caveat 6).

## 12. Design choices in one place

- **Log-only collection, persisted query vectors.** Training uses the features logged at serving time, replayed by `verify_frames` (tolerance 1e-6; deviation 0.0 in the q1000-df1 run). Query vectors are stored, so device numerics cannot cause skew (ADR-0009 D7).
- **Candidate filter (evaluation hook).** The harness restricts pools to held-out episodes right after RRF fusion, before DTW, reranking and NMS/MMR, with no back-fill (ADR-0010 addendum).
- **Default filters (training_data_mining).** `task_success = true` and `physics_stability_score >= 0.8` are hard filters for the profile. They enforce the 0 % corrupted target by construction; the model does not earn it (D-032).
- **Query by example.** `param_only` weight 0.25 for example queries, because the leg's cut is in `segment_id` order (D-027, B-27).
- **DTW prewarm.** The server loads the index's `canonical_50hz` episodes at startup (about 38 KB per episode; 77 MB for bench-medium); `--no-dtw-prewarm` turns this off (D-026).
- **Tier 2 partitions.** Labels are keyed by the judge identity; qrels views never mix partitions (ADR-0011).
