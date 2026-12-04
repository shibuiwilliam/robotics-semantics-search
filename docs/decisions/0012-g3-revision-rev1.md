# ADR-0012: G3 revision rev1 (ship only the profiles that earn a model; Tier 2 as a harm guard)

- **Status:** accepted (user decision, 2026-11-29; written by the architect, registry status to be confirmed by the orchestrator) [validity condition amended by ADR-0020 (2026-12-04): rule adr-0020-v1; the load-average rule remains as adr-0009-load]
- **Date:** 2026-11-29
- **Owner task:** G3 / P3-14 (risk register Q-7, option c); implementation task for dev-ltr and dev-api to be created by the orchestrator

## Context

Gate G3 (CLAUDE.md section 7, Phase 3) requires every profile to beat the unweighted RRF baseline on NDCG@10 and MRR on held-out episodes on both the Tier 1 and the Tier 2 set, plus the section 1.3 targets. ADR-0009 D6 turned that into a three-state rule (PASS / CONDITIONAL / FAIL) and ADR-0009 D4 into a separate checklist of absolute targets.

The test fold was scored **five times** by the harness (baseline, v1 with partial coverage, v1 complete, v1.1, iteration 3; PLAN D-030 to D-034 and the benchmarks caveat 1). All five gave G3 = FAIL. The final run is `p3-eval-cf330fdf543c` (`data/reports/p3-eval/p3-eval-cf330fdf543c/report.json`, Tier 2 qrels v5, coverage 1.0, `quality_digest` `b2656510...`, deterministic across a rerun). The review/fix cycles of CLAUDE.md 10.4 are used up (D-032), the remaining blockers are not code defects (D-034), and the decision was handed to the user. On 2026-11-29 the user decided, in this session, to revise the acceptance rule and to ship models only for the profiles that earn them.

What the final run shows (details in the evidence table):

- `sensor_anomaly_debug` and `training_data_mining` are Tier 1 strict (both metrics: mean delta > 0 and CI lower bound > 0) and their masked twins do not relearn the label rule. Their Tier 2 numbers are not significantly different from RRF in either direction.
- `scene_discovery` is not Tier 1 strict: MRR delta +0.047 with a CI that includes 0.
- `sim_config_match` is Tier 1 strict, but the masked twin does not beat RRF (NDCG@10 delta -0.016), so the Tier 1 win is attributable to features that carry the label rule (`rule_relearning` raised).
- Tier 2 cannot demonstrate a gain here: the judge is lenient (65.8 % of grades >= 3), text-only, and non-discriminative on `training_data_mining` (precheck CI includes 0; ADR-0011); RRF is already near the judge's ceiling (Tier 2 NDCG@10 0.76 to 0.88 for RRF); and Tier 2 has only 23 to 60 queries and 11 to 30 clusters per profile. It can detect a harm of sufficient size; it cannot show a benefit.

## Options considered

1. **Keep ADR-0009 D6 unchanged.** G3 stays FAIL, Phase 4 stays blocked. Honest, but it blocks shipping two profiles that are Tier 1 strict with no sign of Tier 2 harm.
2. **Ship all four models and relax Tier 2 to a positive mean (or drop it).** Ships `scene_discovery` without Tier 1 evidence (MRR CI includes 0) and `sim_config_match` with a raised relearning flag. Rejected: it hides the two weakest profiles in the pass.
3. **Scope G3 to the shipped profiles and turn Tier 2 into a harm guard (chosen by the user).** Profiles without a model serve the RRF order, which serving already supports.
4. **Iterate again on the same test fold.** Rejected: five looks, so further iterations have little validity left (D-034).
5. **Generate fresh data now (new episodes, new Tier 2 queries and judging) and re-run the original rule.** Not chosen by the user because of cost; it becomes a requirement of the Phase 4 promotion gate (D-6 below).

## Decision

This ADR revises **ADR-0009 D6** (the verdict rule and the meaning of "G3 passes") and **ADR-0009 D4** (how the absolute targets are evidenced and recorded) for the shipping decision. ADR-0009 D1, D2, D3, D5 and D7 are unchanged, including every metric definition, threshold, the bootstrap, the coverage gate, the empty-pool rule (with addendum A1) and the determinism rules.

### D-1. Scope of G3: shipped profiles

- A new config `configs/ltr/ship.yaml` lists `shipped_model_profiles` and `rrf_fallback_profiles` (contract in D-8). Today: shipped = `sensor_anomaly_debug`, `training_data_mining`; `rrf_fallback` = `scene_discovery`, `sim_config_match`.
- G3 is decided on the shipped profiles only.
- A `rrf_fallback` profile does not serve its model: serving skips that profile's model and serves the RRF order (the existing no-model path). Its model files stay on disk, unchanged. It can be promoted later by the Phase 4 promotion gate (D-6).
- A profile is on the shipped list only if its rev1 verdict (D-2) is PASS. A profile whose rev1 verdict is not PASS is `rrf_fallback`.
- Reasons recorded for the two fallbacks (from the final run; both are Tier 1 or masked-twin reasons, see the note below):
  - `scene_discovery`: Tier 1 MRR delta +0.047 [-0.037, +0.128] (CI includes 0, not `T1_strict`); Tier 2 MRR delta -0.014.
  - `sim_config_match`: `rule_relearning` raised (masked twin NDCG@10 delta -0.016 [-0.043, +0.011]); Tier 2 MRR delta -0.062.
- Note on the reasons (found while writing this ADR): the Tier 2 negative means of both fallback profiles are quoted as context, but under the revised guard (D-2) neither is a failure by itself, because both CI upper bounds are above 0 (scene MRR upper +0.053; sim MRR upper +0.061, sim NDCG upper +0.066). The rule-level cause is `T1_strict` false for scene and `rule_relearning` for sim. Applying the rev1 table to the stored evidence gives scene FAIL and sim CONDITIONAL (flag raised); neither is PASS, so neither is shipped.

### D-2. The rev1 verdict rule (replaces ADR-0009 D6 per-profile table)

Per profile, with the paired deltas and the cluster-bootstrap CIs exactly as ADR-0009 D6 defines them (B = 10,000, resampling unit seed episode on Tier 1 and EN/JA twin pair on Tier 2, 95 % percentile CI):

- `T1_strict` (unchanged): for **both** NDCG@10 and MRR on Tier 1, mean delta > 0 **and** CI lower bound > 0.
- `T2_no_harm` (new, replaces `T2_positive` / `T2_strong` as a decision input): for **both** NDCG@10 and MRR on Tier 2, the CI **upper** bound is `>= 0.0`. Equivalently: no Tier 2 metric is significantly worse than RRF. The margin is exactly zero: there is no tolerance, no minimum effect, and an upper bound of exactly 0.0 passes.
- `rule_relearning` (unchanged): the masked twin's Tier 1 mean delta vs RRF is `<= 0` for NDCG@10 or for MRR; `not_applicable` for an empty ablation mask; `not_run` when a non-empty mask has no masked model.
- `T2_positive`, `T2_strong` stay **computed and reported** (they are annotations, not inputs of the verdict).

| Condition (checked in this order) | Verdict |
| :--- | :--- |
| minimum sample, empty-pool share, Tier 2 coverage (ADR-0009 D1.8, addendum A1, D5.3), model not run, or an undefined delta | `not_evaluable` |
| not `T1_strict`, or not `T2_no_harm` | `FAIL` |
| `T1_strict` and `T2_no_harm` and `rule_relearning` is `False` or `not_applicable` | `PASS` (printed as PASS(rev1)) |
| `T1_strict` and `T2_no_harm` and `rule_relearning` is `True` or `not_run` | `CONDITIONAL` (unchanged meaning; passes the gate only if the user names the profile) |

**PASS(rev1) iff `T1_strict` and `T2_no_harm` and not `rule_relearning`.** The table rows other than PASS keep the ADR-0009 semantics for the cases the user's wording does not mention (see the flagged ambiguity 1 in the report of this ADR).

**Tier 2 annotation** (mechanical, added to `reasons`; it is how the old CONDITIONAL case is reported): `Tier 2 strong` when `T2_strong`; `Tier 2 weak (positive means, CIs include 0)` when `T2_positive` and not `T2_strong`; `Tier 2 not positive (a mean <= 0; no CI entirely below 0)` otherwise. The user accepted the old CONDITIONAL verdict of `training_data_mining` and it is reported as PASS(rev1) with the note `Tier 2 weak (positive means, CIs include 0)`. The `judge_non_discriminative` annotations of ADR-0009 D5.7 and every Tier 2 number stay in the report.

**Fallback profiles** get `verdict: "rrf_fallback"` in the decisions block, plus `evidence_verdict` = the verdict the table above gives them (informational, never counted).

**G3 (rev1)** = over the shipped profiles only: `pass` iff all are PASS; `fail` if any is FAIL; else `not_evaluable` if any is; else `conditional` (needs explicit user acceptance, as before). Fallback profiles do not enter the conjunction.

**Power of the guard (stated, not hidden).** With the observed CI half-widths (Tier 2 NDCG@10 about 0.05; MRR about 0.10) the guard detects a harm only when the mean is below about -0.05 (NDCG@10) or -0.10 (MRR). For example the anomaly Tier 2 MRR delta -0.026 [-0.124, +0.072] passes the guard and is also compatible with a real loss of that size. The guard is a protection against large harm, not evidence of equivalence. The two metrics are not corrected for multiple comparisons (same stance as ADR-0009 D6).

### D-3. Absolute targets (revises ADR-0009 D4)

The targets stay a separate checklist outside the verdict, as in ADR-0009 D4, and each keeps its definition and measured set.

- **Evidence ranker.** For shipped profiles a target is measured on the model list; for `rrf_fallback` profiles it is measured on the **served** list, i.e. the RRF list (`ranker: "rrf"` recorded next to the value; the model value stays in the report as a reference). Reason (found while writing this ADR): the final report's `scene_discovery` NDCG@10 of 0.6464 is the model's value; the served RRF value is 0.4932, and the sim parameter error of the model (0.1723) is not what a user would get (RRF 0.1956).
- **Approved by the user as known deviations (`unattainable_on_corpus`, ranker-independent oracle):** `sensor_anomaly_debug` Recall@50 >= 0.90 (value 0.303, oracle 0.335) and `sim_config_match` parameter error <= 0.10 (RRF served 0.1956, model 0.1723, oracle 0.1715).
- **Not met, NOT approved, flagged for the user's review (`not_met`; the report and the gate keep them red until the user names them):**

| Target | Value | Note |
| :--- | :--- | :--- |
| `sensor_anomaly_debug` MRR >= 0.75 | 0.638 (model), RRF 0.5125 | shipped model |
| `training_data_mining` diversity gain >= +20 % (vs `rrf_nms_only`) | +13.3 % | shipped model; `mmr_lambda` 0.2 already trades NDCG for diversity (D-031) |
| `scene_discovery` NDCG@10 >= 0.80 | 0.4932 served (RRF); model 0.6464 | RRF fallback |
| `training_data_mining` corrupted 0 % | 0 of 1,982 (Tier 1) and 0 of 241 (Tier 2) shown | status `met`, but met by the serving default filter (D-032), **not earned by the model**; recorded as such for the user's review rather than as a deviation, because the harness status is `met` |

### D-4. Latency

Unchanged rule: `latency_valid` requires the 1-minute host load average at most 2.0 at the start (ADR-0009 D3). The p95 targets (`scene_discovery` < 300 ms, `sensor_anomaly_debug` < 800 ms with DTW, `sim_config_match` < 150 ms) and the DTW budget (< 250 ms, warm, >= 200 candidates) must still be **demonstrated by one valid measurement**. Scene and sim latency is measured on the RRF path (their model is not served); mining has no target. All five previous runs were invalid (host load 7 to 46 in the harness blocks), so the latency items of G3 are open. The latency run times queries; it computes no quality metric and is not a sixth look at the test fold (D-5, item 6).

[validity condition amended by ADR-0020 (2026-12-04): rule adr-0020-v1; the load-average rule remains as adr-0009-load]

### D-5. Honesty clauses (normative: every report and summary that cites G3 quotes them)

1. **Post-hoc.** This revision was made **after** the results of five test-split evaluations were seen. ADR-0009 said a definition change after the first G3 evaluation needs a new ADR "dated before the result it affects"; this ADR cannot satisfy that and does not claim to. It is a user decision taken with the results in view.
2. **Not tuned to a margin.** The harm guard has margin zero. No threshold of the rule was chosen by looking at how close a profile is to it. For the record, the decision-relevant bounds are in the evidence table; the closest bound to the guard is the `sim_config_match` Tier 2 MRR upper bound (+0.061) for a profile that is not shipped anyway.
3. **The revision changes the verdict, not the data.** Every number in the five reports is unchanged; the rev1 verdict is derived from the stored report `p3-eval-cf330fdf543c` and no model was retrained for it.
4. **The test fold is no longer a clean held-out set.** It was scored five times and informed the v1.1 changes and this revision. PASS(rev1) is a shipping decision for the current models, not an unbiased estimate of their gain.
5. **Shipped means shipped for now.** See D-6 for what a later promotion needs.
6. **Do not rescore the test fold to implement this ADR.** The verdict is re-derived from the stored report (D-7); only `eval latency` runs again.

### D-6. Phase 4 gate must use fresh data

Any promotion of a model for a `rrf_fallback` profile, and any re-evaluation of a shipped model, by the Phase 4 promotion gate must be evaluated on data that none of the five test-split looks has seen. "Fresh data" means **episodes** that were never scored (a new corpus with a different run seed, or at least a fresh held-out episode set with models retrained excluding it) **and** new Tier 2 queries with new judgments, plus a new Tier 1 test seed. A new Tier 1 test seed or new Tier 1 queries on the same 400 test episodes, or a re-split of the same 2,000 episodes without retraining, is **not** fresh (the latter would put training episodes into the test set); see the flagged ambiguity 3. The Phase 4 gate wording ("retrain a model which passes the Phase 3 gate", CLAUDE.md section 7) means PASS under the rule in force for the gate, evaluated on that fresh data.

### D-7. Implementation contract for dev-ltr (verdict computation from a stored report)

Owned by dev-ltr (`src/robosearch/ltr/`, `configs/ltr/`, `tests/ranking_eval/`, matching unit tests). No change to `schemas/`, `settings.py` or `FEATURE_SPEC`.

1. **Rule identifier.** Two values: `adr-0009` (current code behaviour) and `adr-0012-rev1`. A report without a `g3_rule` field is an `adr-0009` report. The harness default for new runs becomes `adr-0012-rev1`; `adr-0009` stays selectable (for example `--rule adr-0009`) so old reports re-derive to their stored decisions.
2. **Pure verdict function.** `decide_profile(evidence, rule)` and `decide_g3(...)` in `ltr/_eval/verdict.py` implement D-2 as a pure function of the evidence the stored report already contains (Tier 1 and Tier 2 deltas with `ci95`, masked deltas, counts, coverage). `evidence_from_report` needs no new input except the ship config. `rederive_decisions(report, rule=None)` re-derives under `rule` (default: the report's `g3_rule`, else `adr-0009`) and the ship config.
3. **`g3_rule` field.** `report.json` (new runs) carries top-level `g3_rule` and `ship` (`{sha256, shipped_model_profiles, rrf_fallback_profiles}`); `decisions.<profile>` gains `t2_no_harm`, `tier2_note`, `serving` (`model` or `rrf_fallback`) and, for a fallback profile, `evidence_verdict`; `decisions.g3` is computed per D-2 (shipped profiles only). `DECISION_KEYS` and `validate_report` in `ltr/_eval/report.py` accept the new keys and the new verdict value `rrf_fallback`; the `quality_digest` still covers `quality` and `decisions` (so a rev1 report has a different digest than the adr-0009 one, by construction). JSON verdict strings stay `PASS`/`FAIL`/`CONDITIONAL`/`not_evaluable`/`rrf_fallback`; `report.md` and the CLI print `PASS(rev1)`.
4. **Existing report, no rewrite.** `robosearch eval verdict --report <path> [--rule adr-0012-rev1] [--write]` re-derives and prints the verdicts. With `--write` it writes `verdict.adr-0012-rev1.json` **beside** the report (schema `robosearch-g3-verdict-v1`: `g3_rule`, `source_run_id`, `source_report_sha256`, `source_quality_digest`, `source_g3_rule`, `ship_config_sha256`, `decisions`, and the honesty line `evaluated_after_test_looks: 5`). It never modifies `report.json` (it is the evidence of five looks, and its digest is pinned). The exit-code rule of the command (1 only when the stored decisions differ from the re-derived ones under the **stored** rule) is unchanged; deriving a different rule is data, exit 0.
5. **Config.** `configs/ltr/eval.yaml` gains `g3_rule: adr-0012-rev1` and `t2_no_harm: {ci_upper_min: 0.0}` (margin zero); every other value is unchanged and the pin test (`tests/unit/ltr/test_eval_config.py`) pins both, plus that no other threshold moved.
6. **Targets for fallback profiles.** The quality assembly evaluates the D4 targets of `rrf_fallback` profiles on the RRF list and records `ranker: "rrf"` (D-3); shipped profiles keep `ranker: "model"`. This is a re-presentation of lists the harness already holds; it must not require a new scoring pass over the test fold (a new `eval run` re-scores the fold: a sixth look; avoid it unless the orchestrator and user decide otherwise). If it cannot be done from the stored report, the targets of the fallback profiles are derived by `eval verdict` from `per_query.json` / `lists.parquet`, and the implementation task reports that choice.
7. **Latency.** `ltr/_eval/latency_run.py` builds the `LTRReranker` without the models of `rrf_fallback` profiles (`on_missing_model: rrf` already exists), and records `reranker: "rrf (fallback: not served)"` for them, so scene and sim are timed on the RRF path. `eval latency` attaches its block as today.
8. **Gate test (`tests/ranking_eval/test_ranking_gate.py`, `ltr/_eval/gate.py`).**
   - It re-derives the decisions under the report's `g3_rule`; for a report without `g3_rule` it uses the env `ROBOSEARCH_G3_RULE` (default `adr-0009`), and fails if the rule in force differs from the stored one (no silent mixing).
   - `test_every_profile_beats_rrf_on_both_tiers`: shipped profile must be PASS; fallback profile must have `verdict == "rrf_fallback"` and must not appear among the profiles the serving config loads (checked against the ship config).
   - `check_g3_overall` reads the rev1 `g3` (shipped only).
   - **Acceptance variables obsoleted for the final run:** `ROBOSEARCH_G3_ACCEPT_CONDITIONAL` is not needed (no CONDITIONAL is expected: the old mining CONDITIONAL is PASS(rev1)); it stays supported for a future flag-raised or `not_run` case. `ROBOSEARCH_G3_ACCEPT_DEVIATIONS` stays supported; the two user-approved deviations (D-3) are recorded in `ship.yaml` (`approved_deviations`, below) and accepted from there with the approval date, in addition to the env var. The four open items of D-3 are **not** accepted anywhere in the repository; their tests stay red until the user names them. The tests for `scene_discovery:ndcg@10` read the RRF value.
   - Latency and DTW tests still fail on a missing or invalid block and a deviation cannot accept an invalid block.
9. **Ship config contract (`configs/ltr/ship.yaml`, loader `robosearch.ltr.ship.load_ship_config`, imports only `schemas` and `yaml`):**

```yaml
version: 1
adr: "0012"
g3_rule: adr-0012-rev1
decided_on: 2026-11-29
evidence_run: p3-eval-cf330fdf543c
shipped_model_profiles: [sensor_anomaly_debug, training_data_mining]
rrf_fallback_profiles:
  scene_discovery:
    reason: "Tier 1 MRR delta +0.047 [-0.037, +0.128] (CI includes 0); Tier 2 MRR delta -0.014"
  sim_config_match:
    reason: "rule_relearning raised (masked twin NDCG@10 delta -0.016); Tier 2 MRR delta -0.062"
approved_deviations:        # user-approved 2026-11-29; target ids as in gate.py
  - sensor_anomaly_debug:recall_episode@50
  - sim_config_match:param_error
```

   Validation: unknown keys rejected; `shipped_model_profiles` and the keys of `rrf_fallback_profiles` are disjoint, are `RankingProfile` values, and together cover all of them; every fallback entry has a non-empty `reason`; at least one profile is shipped; `approved_deviations` ids must be gate target ids. A unit test pins the lists above.

### D-8. Serving contract (dev-api; reads the loader of D-7.9)

1. `robosearch.api.serving.wire_ltr` (and `load_latest_models`) does not pass the model of a `rrf_fallback` profile to `LTRReranker`; it is reported as `SkippedModel(code="rrf_fallback", reason=<ship reason>)` (extend `ModelSkipCode`). `/v1/search` then reports `model_version` null and the profile mode `rrf` for that profile, as for any profile without a model.
2. Fail safe: if `ship.yaml` is missing or invalid, **no** model is served (RRF for every profile), an error is logged and the note is exposed in the serving info, and the process still starts (`wire_ltr` never raises). A config override (`LtrServingConfig.ship_config`) exists for tests.
3. Feature logging for fallback profiles stays as for a profile without a model; dev-api and dev-ltr confirm that these queries still log features with `rank_pre_postprocess` = the RRF position, because Phase 4 promotion will need them.
4. The mining default hard filters (`profiles.yaml`) and `mmr_lambda` 0.2 are unchanged and apply to the shipped mining model as before.
5. `robosearch serve` logs, at startup, the shipped and the fallback profiles.

## Consequences

- G3 changes from "FAIL" to a gate that can pass on shipped profiles. With the stored final run, the rev1 verdicts are: `sensor_anomaly_debug` PASS, `training_data_mining` PASS (Tier 2 weak), `scene_discovery` and `sim_config_match` `rrf_fallback` (evidence verdicts FAIL and CONDITIONAL). G3 (rev1) would be `pass` on the quality side, **but G3 as a whole is not closed**: the latency items need a valid measurement, and four target items are open for the user (D-3).
- CLAUDE.md sections 1.3 (profile targets), 7 (Phase 3 gate: "each profile beats the unweighted RRF baseline ... on both Tier 1 and Tier 2") and the status line still carry the old wording. They are single-writer hotspots and are **not edited here**; the orchestrator must update them to reference ADR-0012, and PLAN.md (G3 line, ADR registry), `docs/plans/**` (decision entry; Q-7 answered), `docs/phase3-ltr.md` sections 9 and 10, and `docs/benchmarks.md` (Phase 3 section; the final run is now `p3-eval-cf330fdf543c`, the sections still quote `p3-eval-27ad7be18ac4`) are forced to change (doc-writer or orchestrator).
- Files forced on other owners: dev-ltr (`ltr/_eval/verdict.py`, `report.py`, `gate.py`, `evaluation.py`, `latency_run.py`, new `ltr/ship.py`, `configs/ltr/ship.yaml`, `configs/ltr/eval.yaml`, `tests/ranking_eval/test_ranking_gate.py`, `tests/unit/ltr/test_eval_config.py`, new unit tests for verdict and ship config); dev-api (`api/serving.py`, `cli.py` for `eval verdict --rule/--write` and the `serve` startup log, matching tests).
- Coupling rules (CLAUDE.md 9.2): no schema, feature or provider change; no manifest bump; no re-index.
- Invariant 6 (zero training-serving skew) is unaffected: serving skips a model, the features are unchanged.
- Risk: PASS(rev1) rests on a guard that detects only large Tier 2 harm. If the judge hides a real loss on the shipped profiles, this rule will not see it; the Phase 4 gate on fresh data (D-6) is the control.

## Measurements / evidence

All values from `data/reports/p3-eval/p3-eval-cf330fdf543c/report.json` (`quality.<profile>.tier1|tier2.delta`, `.targets`, `.param_error`, `inputs`, `latency`), read-only. Deltas are model minus RRF; CIs are 95 % cluster-bootstrap (ADR-0009 D6). Host: Apple M5 Max, macOS 27.0.1; harness `host.load_avg_start` 45.97, `load_avg_end` 28.09 (quality run; latency blocks also invalid: scene 14.66 to 14.16).

| Profile | Metric | Delta [95 % CI] | Queries / clusters | Source key | Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sensor_anomaly_debug` | Tier 1 NDCG@10 | +0.1103 [+0.0587, +0.1596] | 163 / 108 | `quality.sensor_anomaly_debug.tier1.delta.ndcg@10` | 2026-11-29 |
| `sensor_anomaly_debug` | Tier 1 MRR | +0.1254 [+0.0455, +0.1976] | 123 / 83 | `...tier1.delta.mrr` | 2026-11-29 |
| `sensor_anomaly_debug` | Tier 2 NDCG@10 | +0.0003 [-0.0518, +0.0542] | 37 / 19 | `...tier2.delta.ndcg@10` | 2026-11-29 |
| `sensor_anomaly_debug` | Tier 2 MRR | -0.0257 [-0.1236, +0.0716] | 37 / 19 | `...tier2.delta.mrr` | 2026-11-29 |
| `sensor_anomaly_debug` | masked twin Tier 1 NDCG@10 / MRR | +0.0834 [+0.0339, +0.1313] / +0.0799 [-0.0032, +0.1551] | 163 / 108; 123 / 83 | `...tier1.masked_delta` | 2026-11-29 |
| `training_data_mining` | Tier 1 NDCG@10 | +0.1481 [+0.1330, +0.1625] | 199 / 126 | `quality.training_data_mining.tier1.delta.ndcg@10` | 2026-11-29 |
| `training_data_mining` | Tier 1 MRR | +0.2843 [+0.2387, +0.3305] | 196 / 126 | `...tier1.delta.mrr` | 2026-11-29 |
| `training_data_mining` | Tier 2 NDCG@10 | +0.0154 [-0.0239, +0.0597] | 23 / 13 | `...tier2.delta.ndcg@10` | 2026-11-29 |
| `training_data_mining` | Tier 2 MRR | +0.0150 [-0.0620, +0.1257] | 17 / 11 | `...tier2.delta.mrr` | 2026-11-29 |
| `training_data_mining` | masked twin Tier 1 NDCG@10 / MRR | +0.0473 [+0.0340, +0.0605] / +0.1688 [+0.1222, +0.2162] | 199 / 126; 196 / 126 | `...tier1.masked_delta` | 2026-11-29 |
| `scene_discovery` | Tier 1 NDCG@10 / MRR | +0.1533 [+0.1106, +0.1996] / +0.0470 [-0.0366, +0.1284] | 180 / 127; 107 / 79 | `quality.scene_discovery.tier1.delta` | 2026-11-29 |
| `scene_discovery` | Tier 2 NDCG@10 / MRR | +0.0448 [+0.0077, +0.0830] / -0.0138 [-0.0842, +0.0531] | 60 / 30; 54 / 29 | `...tier2.delta` | 2026-11-29 |
| `scene_discovery` | masked twin Tier 1 NDCG@10 / MRR | +0.0953 [+0.0584, +0.1332] / +0.0158 [-0.0612, +0.0882] | 180 / 127; 107 / 79 | `...tier1.masked_delta` | 2026-11-29 |
| `sim_config_match` | Tier 1 NDCG@10 / MRR | +0.0806 [+0.0450, +0.1190] / +0.0388 [+0.0115, +0.0728] | 153 / 130; 121 / 107 | `quality.sim_config_match.tier1.delta` | 2026-11-29 |
| `sim_config_match` | Tier 2 NDCG@10 / MRR | +0.0009 [-0.0638, +0.0660] / -0.0620 [-0.2147, +0.0614] | 23 / 12; 21 / 12 | `...tier2.delta` | 2026-11-29 |
| `sim_config_match` | masked twin Tier 1 NDCG@10 / MRR | -0.0160 [-0.0425, +0.0106] / +0.0105 [-0.0209, +0.0422] | 153 / 130; 121 / 107 | `...tier1.masked_delta` | 2026-11-29 |

Rev1 conditions computed by hand from the rows above (the implementation must reproduce them): anomaly `T1_strict` true, `T2_no_harm` true (upper bounds +0.054, +0.072), flag not raised (masked means > 0) so PASS; mining `T1_strict` true, `T2_no_harm` true (+0.060, +0.126), flag not raised so PASS with `Tier 2 weak (positive means, CIs include 0)`; scene `T1_strict` false (MRR lower bound -0.037) so evidence FAIL; sim `T1_strict` true, `T2_no_harm` true (+0.066, +0.061), flag raised so evidence CONDITIONAL.

Absolute targets and latency (same report, `quality.<profile>.targets`, `.param_error`, `latency`):

| Target | Value | Status in the report | Date |
| :--- | :--- | :--- | :--- |
| anomaly Recall_ep@50 >= 0.90 | model 0.3031 (RRF 0.3202); ranker-independent oracle 0.335 (D-029) | `unattainable_on_corpus` | 2026-11-29 |
| anomaly MRR >= 0.75 | model 0.6379; RRF 0.5125 | `not_met` | 2026-11-29 |
| mining diversity gain >= +20 % | +0.1327 (model vs `rrf_nms_only`) | `not_met` | 2026-11-29 |
| mining corrupted 0 % | 0 | `met` (by the serving default filter, D-032) | 2026-11-29 |
| scene NDCG@10 >= 0.80 | model 0.6464; RRF 0.4932 (served under fallback) | `not_met` | 2026-11-29 |
| sim parameter error <= 0.10 | model 0.1723; RRF 0.1956; masked 0.1915; oracle 0.1715 | `unattainable_on_corpus` | 2026-11-29 |
| latency (all blocks) | `latency_valid: false`, host load 7 to 46 | `not_evaluable`; the five runs were invalid | 2026-11-29 |

Commands: the report was produced by `uv run --no-sync robosearch eval run` under the heavy lock (exact line not recorded in the repo; see `docs/benchmarks.md` open items); the rows above were read with a short read-only Python snippet over `report.json`.

## Follow-ups

- [ ] Orchestrator: update CLAUDE.md sections 1.3, 7 and the status line, PLAN.md, `docs/plans/**` (decision entry referencing ADR-0012, Q-7 closed) in a serialized step.
- [ ] dev-ltr task: implement D-7 (verdict rule, `g3_rule`, `ship.yaml`, `eval verdict --rule/--write`, gate test, latency without fallback models) with unit tests that reproduce the hand-computed rev1 conditions above, a margin-zero boundary test (upper bound exactly 0.0 passes; slightly below fails), and the ship-config validation tests.
- [ ] dev-api task: implement D-8 (serving skips fallback models; fail-safe on a bad `ship.yaml`; startup log).
- [ ] Run `eval verdict --report .../p3-eval-cf330fdf543c/report.json --rule adr-0012-rev1 --write` and compare with the hand-computed verdicts.
- [ ] One valid latency run (host load <= 2.0, heavy lock held, nothing else running) to close the latency and DTW items.
- [ ] User review of the four open target items of D-3 (`not_met`) and confirmation that "corrupted 0 %" is acceptable as met-by-filter.
- [ ] Phase 4: write the promotion-gate task so that its evaluation set satisfies D-6 (new episodes, new Tier 2 queries and judgments, new Tier 1 test seed).
- [ ] doc-writer: `docs/benchmarks.md` Phase 3 section and `docs/phase3-ltr.md` sections 9 and 10 (rev1 rule, `ship.yaml`, final run `p3-eval-cf330fdf543c`).

## Related

- Tasks: G3, P3-14, P3-12, P3-23; Phase 4 promotion gate
- Spec sections: CLAUDE.md 1.3, 4.6 (label-leakage guard), 7 (Phase 3 and Phase 4 gates), 10.4 (review/fix cycles), 11
- Decisions and risks: PLAN D-028 to D-034, R-6, Q-7
- Other ADRs: 0009 (revised by this ADR: D6 and D4), 0011 (judge limits), 0010 (candidate contract), 0001 (Reranker injection)

---

## Addendum 2026-11-29 (PLAN D-037): three further known deviations approved by the user

This addendum records a later user decision; the body above is unchanged. On 2026-11-29 the user approved (`docs/plans/decisions.md` D-037; asked again after a reboot because no earlier answer had been recorded) three of the targets that D-3 lists as "not met, NOT approved". Values are from the same stored report as the body (`p3-eval-cf330fdf543c/report.json`).

| Target id (as in `ltr/ship.py` `GATE_TARGET_IDS`) | Target | Value | Status (unchanged) |
| :--- | :--- | :--- | :--- |
| `sensor_anomaly_debug:mrr` | MRR >= 0.75 | 0.638 (served model; RRF 0.5125) | `not_met`, approved |
| `training_data_mining:diversity_gain` | diversity gain >= +20 % | +13.3 % (served model vs `rrf_nms_only`; 95 % CI +10.9 % to +15.7 %) | `not_met`, approved |
| `scene_discovery:ndcg@10` | NDCG@10 >= 0.80 | 0.4932 (served: RRF fallback); model value 0.6464, for reference only, not served | `not_met`, approved |

- **Meaning of the approval.** The three stay `not_met` (approved, **not** `unattainable_on_corpus`: no oracle shows that they cannot be reached). No definition, threshold, measured set, verdict or stored number changes. Reports and verdict files keep printing `not_met` with the value; they do not carry the approval date (it is recorded in `ship.yaml` `approved_on` / `approved_deviations`, whose hash the verdict file stores, and in this addendum). Written summaries state the approval date. Improving them is a Phase 4 follow-up.
- **`training_data_mining:corrupted_rate`** stays `met` **by the serving default filter, not by the model** (D-3, D-032). It is not a deviation and is not added to `approved_deviations`.
- **Not approved:** every latency item (`scene_discovery:latency_p95`, `sensor_anomaly_debug:latency_p95`, `sim_config_match:latency_p95`) and the DTW budget (`sensor_anomaly_debug:dtw_200`). They still need **one valid measurement** (D-4: 1-minute load average at most 2.0 at the start) [validity condition amended by ADR-0020 (2026-12-04): rule adr-0020-v1; the load-average rule remains as adr-0009-load]. An approval cannot accept an invalid latency block. G3 as a whole closes only after that run.
- **What this supersedes, for the three ids only:** the "Not met, NOT approved" bullet and its table in D-3; the sentence of D-7.8 that the open items of D-3 are accepted nowhere in the repository; the `approved_deviations` list in the D-7.9 example (it becomes five ids); the follow-up "User review of the four open target items".
- **Config change is separate.** `configs/ltr/ship.yaml` `approved_deviations` gets the three ids in a **separate change** (after the test gate that is running while this addendum is written), together with its comment block ("ONLY these two are approved") and the pin in `tests/unit/ltr/test_ship_config.py`, which currently asserts that the three ids are absent. `approved_on` stays `2026-11-29` (the same day as the first two approvals). This addendum edits neither file. The change alters the ship-config hash, so a verdict file written afterwards carries another `ship_config_sha256` than the stored `verdict.adr-0012-rev1.json`.
- **Honesty clauses (D-5) still apply.** These approvals were given after the results were known. They do not apply to a Phase 4 evaluation on fresh data (ADR-0013), where targets are reported again with their own values.
