# ADR-0019: Second Phase 4 iteration (G4 scope, null-model condition, Japanese baseline, anomaly training data and features, fresh set)

- **Status:** accepted (2026-12-02, orchestrator; open items 5 and 6 settled below). Written 2026-12-01 with no code, config, model, label or ledger change. Addendum 2026-12-03: P4-15 decisions and RV-5 clarifications (no rule changed). Addendum 2026-12-04: open item 5 re-settled by the user (D-058), `P4-16` and `P4-17` before the G3 latency run.
- **Date:** 2026-12-01
- **Owner task:** P4-13 (implemented by P4-14 to P4-17)

## Context

Gate G4 is FAIL (D-041) and all four profiles serve RRF. The root-cause analysis is `docs/phase4-iteration-2.md` (P4-12). The user decided (`docs/plans/decisions.md` D-048, D-050 to D-053):

1. `training_data_mining` is served by the default quality filter plus RRF and leaves the scope of G4. G4 is decided on `sensor_anomaly_debug` only.
2. Approved: (a) fix the weakness of the RRF baseline for Japanese queries (B-58); (b) add anomaly training queries that are descriptive text without an event query, and clean up the anomaly model's query-independent features, in particular `has_video_emb` (B-59); (c) report-only diagnostics beside retrain and looks; (d) a stricter promotion condition that rejects meaningless models.
3. Local jobs of up to 2 h and 20 GB each, with no API, are approved. Larger jobs need the user.
4. One counted look on a new registered fresh set. A failure is recorded as failed; no re-tuning followed by a re-judgement.

Every change below was formulated after the gate results of the first run were seen. It is therefore fixed here before any result of this iteration exists, and judged only on a new fresh set.

**What the author of this ADR saw.** `docs/phase4-iteration-2.md`, the Phase 4 section of `docs/benchmarks.md` (aggregate gate results), the two `PROMOTED.json` pointers (demotion reasons) and the directory names at the top of `data/reports/p4-gate`. Not opened: `data/labels/tier2/queries/gate-v1`, any gate report, list or qrels under `data/reports/p4-gate`, and `data/reports/p4-12`. The author writes no training or evaluation query.

## Options considered

**How decision 1 is represented**

1. Edit `ship.yaml` or add a field to `ShipConfig`: breaks G3 (the latency block and the gate test bind the hash of the validated ship config, which includes every model field). Rejected.
2. A new section of `promotion.yaml`: serving would have to read the gate config, and an unreadable file would have to be mapped to RRF by hand. Rejected.
3. **Constants in L1 `schemas/` read by serving and the gate (chosen).**

**Tiers of the null-model condition**

1. Both tiers gating: the top-10 of 198 null rankers would have to be judged, close to the whole pool (up to about 300 candidates per query, so up to about 30,000 pairs for 100 queries, 4 to 5 h at the measured 0.48 to 0.63 s per call). Above the approved 2 h. Rejected for this iteration.
2. Tier 2 on condensed lists of already judged pairs, gating: coverage of the null lists is uncontrolled, so a pass or fail could be an artefact of what was judged. Rejected.
3. **Tier 1 gating, Tier 2 report-only (chosen).** Noise models were shown to pass Tier 1 strict (P4-12), and Tier 1 labels are total, so it costs no judge call.

**Japanese fix location**

1. Captions, index or embedder: needs a re-index. Forbidden.
2. Glossary or stopword additions: they would be fitted to the templated Japanese wording of the Tier 1 generator, which the gate's Tier 1 shares (B-43). Not a candidate here.
3. **Query-side text embedding and fusion weight, Japanese-conditional (chosen).**

## Decision

### D-1. Constraints and how they are met

| Constraint | How it is met |
| :--- | :--- |
| `configs/ltr/ship.yaml` byte-identical until G3 is closed | never edited; `ShipConfig` gains no field; `ltr/ship.py` unchanged |
| Files the G3 verdict command and `test_ranking_gate.py` read from the working tree | `configs/ltr/ship.yaml`, `eval.yaml`, `labels.yaml` stay byte-identical (today equal to the snapshot copies); these modules stay byte-identical: `ltr/ship.py`, `ltr/_eval/{gate,latency_gate,rederive,report,verdict,served,config,verdict_file,split}.py`, `ltr/_labels/tier1_config.py`, `schemas/ltr.py`; `robosearch.ltr.evaluation` must keep importing and exporting `rederive_decisions`; the `eval verdict` command (also in `cli.py`) keeps its behaviour; `RankingProfile` unchanged. No change in this ADR needs any of those files to change; the gate test must keep giving 19 passed and the same 5 latency failures until the latency run |
| Frozen data until G3 is closed | `data/index/bench-medium`, the bench-medium lake corpus, Tier 1 `g2-s42-c251d80c1-fdb0bf2b0-q1000`, Tier 2 `queries/v1` and `qrels/v5`, `reports/p3-eval/p3-eval-cf330fdf543c` are never opened for writing. All development opens a clone, `data/index/bench-medium-i2` (`cp -c -R`, server stopped); a serving or collection process takes the writer lock of what it opens, so no command may use the original name (collect, simulate, serve, eval, `verify-features`, `smoke-runtime`, and any `-m models` test that opens it) [see Addendum 2026-12-03, item 9] |
| Frozen-input check | a new script (WP-2) hashes every file under the frozen paths and digests the bench-medium catalog rows; run before the first and after every heavy job; any difference stops the iteration |
| Shared catalog | building a new corpus rewrites `data/lake/catalog/episodes.parquet` (as the bench-gate build did). Rows of other runs and the catalog schema must be unchanged (row digest above). Never run a heavy job while the G3 latency run waits or measures |
| No re-embed or re-index of an existing index; `providers.yaml` unchanged | only the new fresh corpus is indexed, with the current pins |
| `FEATURE_SPEC` unchanged | the feature restriction is a training mask; every feature is still computed and logged (invariant 6) |
| Development on bench-medium train and val only | the dev tool refuses the test split, Tier 2 data and gate corpora |
| Closed gate sets not used to choose or tune | all selection rules below read bench-medium train and val only |
| Gate rules only stricter | condition Z added; look budget 3 to 1; bench-gate added to the burned corpora; no threshold relaxed. The config loader refuses looser values and a test pins the new ones |

### D-2. G4 scope (user decision 1)

New module `schemas/scope.py`, exported from `schemas/__init__`, pinned by a unit test (**not yet written; WP-0**):

```python
G4_PROFILES: Final[tuple[RankingProfile, ...]] = (RankingProfile.sensor_anomaly_debug,)
RRF_ONLY_PROFILES: Final[frozenset[RankingProfile]] = frozenset({RankingProfile.training_data_mining})
```

- **Serving** (amends ADR-0013 D-7): a profile in `RRF_ONLY_PROFILES` serves RRF whatever the ship config and pointer say. New skip code `rrf_only` (L5 `SkipCode`, L6 `ModelSkipCode`), reason "ADR-0019: default quality filter plus RRF"; `fresh_status` null. Health and `promote status` still show the demotion recorded in the pointer. Feature logging continues. The default filters (`task_success = true`, `physics_stability_score >= 0.8`) and `mmr_lambda` 0.2 are unchanged and pinned by test.
- **Existing records**: the demoted mining pointer, the ledger, the closed sets and the candidates are history and are never rewritten. No new ledger entry type.
- **Commands** for a profile in `RRF_ONLY_PROFILES`: `retrain`, `promote run` (also `--negative-control`), `promote share` and any `rollback` that would restore a model (with or without `--restore-demoted`) refuse with a usage error and write nothing, including no ledger entry. `rollback --to-rrf` stays allowed. `promote init` skips the profile with a notice. `promote replay`, `promote status` and the evaluation harness are unchanged. Library functions take the set as a parameter that defaults to the constant (so the N5 tests keep running); the CLI exposes no override.
- **G4** (replaces ADR-0013 D-10 items 2, 3 and 5; items 1, 4, 6, 7 stay, with item 1 read for `G4_PROFILES`): (2) `retrain` produces a candidate with lineage for each profile of `G4_PROFILES`; (3) that candidate passes condition A **and condition Z** on the new fresh set in its single counted look; (5) the negative control is judged by the rule **without Z** (P, A, N5, N1 to N4): if it satisfies that rule, G4 fails [see Addendum 2026-12-03, item 6]. Item 4 still lists every look on every registered set, including the mining history. G3 must be closed before G4 can be declared passed (D-039).

### D-3. Condition Z: a candidate must beat meaningless rankers (amends ADR-0013 D-8)

**Null families**, both evaluated on the candidate's own pools with the same default filters, NMS, MMR and top-K:

- **S, label-shuffled models** (99): for `k = 0..98`, the candidate's mixed training set with labels permuted inside every query, train and val rows (`shuffle_labels_within_query`, seed `20000 + k`), trained by the identical procedure: same trainer config (config search and early stopping on the shuffled val rows), same weights and the candidate's `alpha` (not re-selected), same training exclusion. No masked twin.
- **R, random orderings** (99): score of `(query_id, segment_id)` under `k = 0..98` is the first 8 bytes, big endian, of `sha256(f"{30000 + k}|{query_id}|{segment_id}")`.

**Statistic.** Tier 1 of the gate set, metrics NDCG@10 and MRR as ADR-0009, over the queries for which the metric is defined (a ranker-independent set). `V_m(r)` is the mean of metric `m` for ranker `r`. For each family `F` in {S, R} and metric `m`, the condition `Z.<shuffled|random>.<ndcg@10|mrr>` passes iff both:

1. **rank:** `V_m(C) > max over f in F of V_m(f)` (strict; equality fails); and
2. **interval:** the lower bound of the 95 % cluster-bootstrap percentile interval of `mean over q of [v_m(C, q) - mean over f in F of v_m(f, q)]` is `> 0` (B = 10,000, cluster = seed episode, `default_rng([2, 1, profile_idx, metric_idx, family_idx])`, S = 0, R = 1).

The rank test covers training randomness (a candidate exchangeable with 99 noise models ranks first with probability at most 0.01); the interval covers query sampling.

**Decision.** `promote` iff P, A, **Z (all four)**, N5 and, with a model incumbent, N1 to N4. A failed Z is `refuse`. Z is not part of the served verdict, the verdict of record or demotion (D-13 unchanged). Null rankers are never part of the stage-B pairs (no judge call) and never counted for coverage. Their per-ranker means go into the report (they are inside `quality_digest`); their lists need not be written to `lists.parquet`.

**It cannot pass vacuously.** Exactly 99 members per family with exactly the configured seeds. Before `look_start`, the gate recomputes each shuffled training set's fingerprint from the candidate's persisted training set (the fingerprint covers features, labels, weights and splits) and checks it against the null manifest, together with trainer config hash, feature mask, `FEATURE_SPEC` hash, profile and model file hash. Anything missing, extra, duplicated or different rejects the run (no look used). If more than half of the S members return exactly the RRF list on every query, the ensemble is degenerate and the candidate is `not_evaluable`. A candidate equal to a null member fails the strict test. The 50-query minimum of condition P applies. Residual trust, stated: that a null model file was fitted on the set its manifest names (the same trust the candidate's manifest gets).

**It cannot fail vacuously.** All rankers share pools and query set, so an empty or unjudged list cannot lower the candidate alone; an undefined metric is `not_evaluable`, never a failed comparison. A genuine candidate fails only if a noise ranker reaches it or its paired gain over the noise mean is not distinguishable from zero, which is what the condition is for. The planted-signal and planted-noise unit tests must show a pass and a refusal.

**Artifacts.** `<data_dir>/models-candidates-null/<profile>/<candidate version>/`: `training_set.parquet` (fingerprint equal to the candidate manifest's `dataset_fingerprint`), `nulls.json` (sealed: schema, profile, candidate model hash, dataset fingerprint, trainer config hash, mask, seeds, per-member model hash and fingerprint) and 99 model directories, written before the candidate becomes visible. Lineage gains the optional field `null_ensemble_sha256` (omitted when absent, so old lineage bytes and seals are unchanged). `retrain` builds the ensemble unless `--no-null-ensemble` (development only); the gate rejects a candidate without a verified one. The negative control needs none.

**Replay.** Z is applied iff the stored report's `settings` hold `null_models`, so the new rule itself never changes the digest of an older run; loaders accept lineage without the new fields. A change of search behaviour (D-5) does: after an adopted D-5 change the two Phase 4 look runs no longer reproduce from the new tree, only from the earlier commit.

**Config** (`configs/ltr/promotion.yaml`, loader bounds in brackets): `null_models: {n_shuffled: 99 [>= 99], shuffled_seed_base: 20000 [literal], n_random: 99 [>= 99], random_seed_base: 30000 [literal], ci_lower_bound_gt: 0.0 [>= 0], bootstrap_seed_prefix: 2 [literal]}`; `looks.max_per_set_and_profile: 1` [loader upper bound lowered to 1]; `gate_set.burned_corpora: [bench-medium, bench-gate]` [both required].

### D-4. Report-only diagnostics (user decision 2c)

A `diagnostics` block in the retrain report (val) [see Addendum 2026-12-03, item 4] and the gate report: per ranker, deltas against RRF by language (EN, JA) and by query kind (event, waveform, event_waveform, description); RRF against the random family by language; distribution of the null members (min, median, max, share at or above the candidate); share of queries whose top score is tied; tree count and used features; on Tier 2, per-query better/equal/worse counts, deltas split by whether the routed plan has an event query, and the contribution of render-status-dependent features. Null-family numbers on Tier 2, if shown, use judged pairs only and print their coverage. Diagnostics are **outside** `quality_digest` and are never an input of a decision, selection rule or stop criterion (test: altering them changes neither decision nor digest).

### D-5. Japanese baseline (user decision 2a)

All candidates apply only to query text matching the router's CJK pattern. Plans and rankings of other text must be unchanged (tested on the gold queries). Defaults after P4-14 stay at C0 until the rule below selects otherwise.

| Id | Change | Where |
| :--- | :--- | :--- |
| C0 | current: `text_to_text_emb` embeds `"<original> (<lexical_query>)"` | |
| J1 | embeds the cleaned original text only | router config switch |
| J2 | embeds the lexical query only when it is non-empty, else the original | router config switch |
| J3 | RRF weight 0.5 for the `ann_text` leg | profiles config, all profiles |

Not candidates: anything that encodes a Tier 1 label rule (phase, anomaly, success or stability boosts or filters), glossary or stopword edits, per-profile variants, combinations.

**Measurement.** RRF only, production recall, default filters, NMS and MMR; the Japanese text queries of the base Tier 1 version `...-q1000` (read only) on index `bench-medium-i2`; paired deltas candidate minus C0 per profile (4) and metric (NDCG@10, MRR).

**Selection, train fold only.** Eligible: all eight mean deltas `>= -0.01` and both `sensor_anomaly_debug` deltas `>= 0`. Chosen: the eligible candidate with the largest `training_data_mining` MRR delta, if that is `> 0`; ties in the order J1, J2, J3. No eligible candidate: **no fix**.

**Confirmation, val fold, once, chosen candidate only.** All must hold (B = 10,000, cluster = seed episode, `default_rng([3, profile_idx, metric_idx])`): (a) mining MRR interval lower bound `> 0` and mining NDCG@10 mean `>= 0`; (b) every profile and metric: mean `>= -0.01` and interval upper bound `>= 0`; (c) anomaly: both means `>= 0` (the comparator of G4 never gets weaker on this measure). Otherwise **no fix**; no second candidate is tried on val.

**Effects.** An adopted change alters what users get today for Japanese queries (all profiles, mining included), the candidate pools, `cos_text_caption`, `rrf_rank_score` and `channel_hit_count`, and therefore training frames and the comparator of the fresh set (stored rule hashes change, which is intended). The G3 evidence is unaffected (snapshot configs). Tier 3 logs of the first run were collected under the old baseline and served models: **they are excluded from the new retrain whatever the outcome** (D-8). Limit: the measurement is on templated Tier 1 text; the effect on free text is untested.

### D-6. Anomaly training queries (user decision 2b, first part)

- New L5 module `ltr/_labels/augment.py` with `configs/ltr/augment.yaml`. `labels.yaml` and `tier1_rules` are not touched: **the label rule is unchanged**.
- New query kind `description`, profile `sensor_anomaly_debug`: English or Japanese prose built from ground-truth facts of the seed segment (outcome, one to three tokens of the signature narrated in words, optionally phase, robot, object), with paraphrase pools that differ from the caption templates. No event query, waveform, parameter target or filter. `intent` is built exactly as for the other anomaly kinds (failure mode plus full signature), so grading is identical.
- Acceptance per query: routed by the production router with the profile forced, the plan has no event query and has a `text_to_text_emb` vector. Otherwise redraw (at most 20 attempts, then skip and count). A filter the router derives from the text stays (production behaviour). The router config hash is recorded.
- Volume, fixed: 300 queries with train-fold seeds and 100 with val-fold seeds, half Japanese, generator seed 52, never a test-fold seed, seed sampling as for the other anomaly kinds. No volume search.
- Output: a new create-only Tier 1 version `<base>-aug<hash8>` under `labels/tier1/bench-medium/` holding the base queries and qrels unchanged plus the new ones; the manifest records both config hashes. Every development command pins its version (an unpinned `eval run` would pick the newest). Gate Tier 1 has no augmentation.
- **Adoption** (once): candidates with and without the new rows (without: `description` queries removed from train and val), unrestricted features, compared on the val `description` queries: paired NDCG@10 interval lower bound `> 0` (B = 10,000, cluster = seed episode, `default_rng([4, metric_idx])`), and the augmented candidate meets S1. Otherwise **no augmentation**. This shows only that the model handles the generator's style; it is not evidence for Tier 2.

### D-7. Training exclusion versus leakage mask (user decision 2b, second part)

Two different masks:

| Mask | Applies to | Defined by | Changed here |
| :--- | :--- | :--- | :--- |
| training exclusion (new) | full model, masked twin, null models | `trainer.yaml` `feature_exclusions: {<profile>: [features]}`, default empty | yes, anomaly only |
| leakage ablation | masked twin only | `ablation_feature_mask` (leakage `FINDINGS`) | **no** |

The twin's mask becomes exclusion plus ablation, so **the `rule_relearning` twin changes**: it also loses the excluded features. The twin sees fewer inputs, never more, so an excluded feature cannot be what lets it beat RRF.

Candidates, tried in this order; the first that meets S1, S2 and S3 (D-9) wins:

- **R2** = `has_video_emb, has_robot_emb, sensor_snr_db, segment_entropy, task_success_flag, physics_stability_score`
- **R1** = `has_video_emb, has_robot_emb`
- Neither: **no fix**, reported; unrestricted features, which must themselves meet S1 to S3.

`anomaly_score` and `torque_sat_ratio` stay (signals of the profile by design). Render status still reaches the model through the video cosines, which are 0 for unrendered segments; D-4 reports their share [see Addendum 2026-12-03, item 4].

Contract: lineage optional field `training_exclusion` (omitted when empty). Loaders (gate artifacts, serving resolver, harness model check, MLflow run lookup) require full mask = lineage exclusion and twin mask = exclusion union ablation; absent means empty, so old models still load. A new look rejects a candidate whose exclusion differs from the committed `trainer.yaml` [see Addendum 2026-12-03, item 3]. The new config field changes `trainer.yaml` hashes of future models only.

### D-8. Retrain inputs

`retrain` gains: development switches that leave the `description` queries out [see Addendum 2026-12-03, item 2] and that take a scratch trainer config (the gate compares with the committed file) [see Addendum 2026-12-03, item 3]; an explicit Tier 1 frames version (today it follows the incumbent, which for an RRF incumbent is the old Phase 3 frames); and an `only-sessions` mode that keeps only impressions of the given session runs and counts all others as excluded (with or without events). One new simulator session after D-5 is decided, on the new serving configuration: `configs/ltr/simulator_i2.yaml` (index `bench-medium-i2`, seed 9, query seed 20261, profiles `sensor_anomaly_debug` only, 1,800 feedback sessions, 22,000 swap impressions, acceptance settings unchanged). It is required (G4 item 1, and the old logs do not match the new frames). Below 200 usable queries: one further session with the next seed, else stop and report. Frames are collected with `configs/ltr/collect_i2.yaml` (index clone, log root `logs/collect-i2`).

### D-9. Development protocol and stop criteria (fixed before any result)

Order, each decision taken once: (1) D-5 train selection and val confirmation; (2) augmented Tier 1 version, collection, simulator session; (3) D-6 adoption; (4) D-7 restriction; (5) criteria on the chosen candidate. All model candidates are `retrain` outputs (Tier 1 plus Tier 3). Val is also the early-stopping and `alpha` fold, so val figures are optimistic; the report counts every val evaluation made, including failed or repeated ones [see Addendum 2026-12-03, item 5]. A rerun is allowed only for a defect, which is recorded.

**Criteria before the fresh set may be built** (anomaly; intervals as ADR-0009 D6):

- **S1** base val queries (without `description`): candidate minus RRF, NDCG@10 and MRR mean `> 0` with interval lower bound `> 0`; masked twin mean `> 0` on both.
- **S2** condition Z (all four) on the same val queries.
- **S3** val `description` queries, computed whether or not augmentation was adopted: candidate minus RRF, NDCG@10 and MRR interval upper bound `>= 0`.
- **S4** `verify-features` deviation `<= 1e-6`; null ensemble verifies; ruff, format, pyright, lint-imports, unit and ranking_eval tests pass; frozen-input check clean; RV-5 without open blocker or major.

If S1, S2 or S3 fails after the permitted variants: **stop**. No fresh set, no look; report "no candidate" and ask the user. "No fix" is an allowed result for D-5, D-6 and D-7.

### D-10. Fresh set, freeze and the single look

- **Burned:** `bench-medium` (training and five test looks), `bench-gate` (set `96a199396138c6d9`, run seed 4001, closed). Run seeds in use: 1001 to 1004 and 4001.
- **Corpus:** `configs/sim/bench-gate2.yaml`, a copy of `bench-gate.yaml` with run seed **5001** (600 episodes, 60 rendered); index `bench-gate2`.
- **Tier 1:** seed **5101**; counts of `gate_data.yaml` unchanged (300 per profile; required 50, 163, 199, 50). `gate_data.yaml` moves to the new corpus, seed and Tier 2 path, and its `smoke.index_name` to `bench-medium-i2`.
- **Tier 2:** `labels/tier2/queries/gate-v2/queries.yaml`: 100 anomaly queries (50 EN/JA pairs) and 40 (20 pairs) for each other profile, because registration requires at least 40 per profile (unchanged); only anomaly is judged. About 80 % power for a -0.05 NDCG@10 harm at 100 queries (P4-12 estimate), which makes the harm guard stronger.
- **Query writers.** The augmentation pools are written by the WP-3 developer, who must not read `data/labels/tier2/**`, `data/reports/{p3-06,p3-eval,p4-gate,p4-12}` or `data/logs/**`. The gate-v2 queries are written by a new agent that has opened none of those and receives only the brief below: it may read CLAUDE.md sections 1.3 and 4.4; it must not read anything under `data/`, `src/robosearch/ltr/`, `configs/ltr/`, `docs/phase4-iteration-2.md`, `docs/benchmarks.md`, `docs/plans/` or this ADR. It writes only the gate-v2 file. The P4-12 agent and anyone who opened gate files write no query, and no gate content goes into any brief.
- **Brief for the gate-v2 writer:** intent of each profile (CLAUDE.md 1.3); robots Franka and UR5e with a two-finger gripper; pick-and-place and lift-and-hold-under-disturbance of boxes and cylinders; possible outcomes and physical events described in plain words; file format `version: 1`, `queries: [{id, lang, profile, text, intended}]` with ids containing `-en-` or `-ja-`, twins sharing the rest of the id; the counts above; write what a user would type, without looking at any system output.
- **Freeze and order** (replaces the P4-16 then P4-17 order of the board): (1) after RV-5, hash `src/robosearch/`, `configs/`, `scripts/`, `pyproject.toml`, `uv.lock` into `data/reports/p4-iter2/freeze.sha256`; (2) final `retrain --negative-control` with the ensemble, with the inputs and cutoff of the selected development candidate (the model hash must be equal, else stop), `verify-features`, record candidate and control versions and hashes: **the candidate is fixed before the fresh data exist**; (3) build, annotate, index, Tier 1, `check-tier2`, `smoke-runtime`, register; (4) one counted look, negative control, replay. Hashes are checked before registration and before the look [see Addendum 2026-12-03, items 7 and 8].
- **Failure.** After `look_start` only a resume of the identical look is possible (budget 1). FAIL, CONDITIONAL, `not_evaluable` that a resume cannot complete, or a failed Z means G4 is recorded as not passed. No new candidate, set or tuning without a new user decision. A defect found before `look_start` and before any score of the set was seen may be fixed with a new freeze, disclosed.

### D-11. Long jobs (estimates; each is within 2 h and 20 GB)

| Job | Time estimate | Disk estimate | Basis |
| :--- | :--- | :--- | :--- |
| index clone | under 1 min | near 0 (APFS clone; 193 MB logical) | CLAUDE.md 2.4 |
| D-5 train: up to about 1,200 JA queries x 4 settings | 10 to 15 min | under 0.2 GB | 545.6 s per 4,000 queries (P3-19) |
| D-5 val confirmation | 3 min | under 0.1 GB | same |
| augmented Tier 1 and collection (4,400 queries) | 15 min | about 1 GB (not measured) | 604 s per 4,000 |
| simulator session | 40 min | 0.8 GB | g4-sim 2,345 s, 711 MB |
| development retrains without ensemble and val scoring (up to 4) | 5 min each | under 0.1 GB each | 14.8 s full plus twin (P3-19) |
| ensemble plus Z on val, per restriction tried (up to 3) | 20 to 35 min each | under 0.2 GB each | about 7 to 15 s per model, scaled for the larger set |
| final retrain with ensemble and negative control | 20 to 35 min | under 0.2 GB | same |
| fresh corpus build, annotate, index | 10 min | 1.7 GB | bench-gate: 80 s, 149 s, 146 s |
| Tier 1, check, smoke, register | 5 min | under 0.1 GB | not measured |
| counted look: evaluation, about 2,500 to 3,300 judged pairs | 30 to 45 min | under 0.3 GB | 1,657 pairs for 50 queries; 0.48 to 0.63 s per call |
| negative control (about 1,200 new pairs) and replay | 25 min | under 0.2 GB | 582 new pairs for 50 queries |

All heavy jobs run under the heavy lock with `ROBOSEARCH_WORKERS=2`, `HF_HUB_OFFLINE=1`, no API.

## Consequences

- A G4 pass is not guaranteed. It is harder than before: Z is added and one look is allowed.
- Decision 1 ends the mining model line: restoring it needs a new decision and a code change, also for the user.
- Mining stays in `ship.yaml` as shipped (the G3 record); health shows both that and `rrf_only`.
- The G3 latency run still times the mining model from the snapshot, as the ship config says. This is evidence about the G3 models, not about what is served today.
- No schema of segments, `FEATURE_SPEC`, provider or index change; no manifest bump. New L1 constants only (WP-0).
- Tier 2 stays a harm guard judged by a lenient text-only judge (ADR-0011); Tier 1 shares its generator with training and with the simulated clicks (B-43).

### Work packages (P4-14)

`ltr/` is split by files. Nobody edits the byte-frozen modules of D-1 or `tests/ranking_eval/test_ranking_gate.py`. The frozen `ltr/_eval/split.py` knows only `test` and `val`, so the dev tool scores the train fold with its own loop over the evaluation stack. Every package runs, on its own paths, `uv run --no-sync pytest <own tests>`, `ruff check`, `ruff format --check`, `pyright`, and `uv run --no-sync lint-imports`.

| Id | Agent | Goal | Owned paths (under `src/robosearch/` unless prefixed) | Depends on |
| :--- | :--- | :--- | :--- | :--- |
| WP-0 | architect (serial, first) | D-2 constants and pin test | `schemas/scope.py`, `schemas/__init__.py`, `tests/unit/schemas/test_scope.py` | none |
| WP-1 | dev-search | J1 to J3 switches, default C0, non-CJK unchanged | `search/`, `configs/search/router.yaml`, `configs/search/profiles.yaml`, `tests/unit/search/` | none |
| WP-2 | dev-ltr | dev tool (RRF and candidate scoring on train or val by language and kind, D-5, D-6 and D-9 rules, refusals of test, Tier 2 and gate corpora), frozen-input check, new run configs | `ltr/dev_eval.py`, `ltr/_dev/`, `tests/unit/ltr/test_dev_*.py`, `scripts/frozen_inputs.py`, `configs/ltr/collect_i2.yaml`, `configs/ltr/simulator_i2.yaml`, `ltr/_simulation/` (only if its loader refuses the new file) | WP-1, WP-4 |
| WP-3 | dev-ltr | augmentation and collection from an explicit augmented version | `ltr/_labels/augment.py`, `ltr/_collect/`, `ltr/collect.py`, `configs/ltr/augment.yaml`, `tests/unit/ltr/test_augment*.py`, collect tests | none |
| WP-4 | dev-ltr | training exclusion, lineage fields, null ensemble build and verification, random family and Z statistic as pure functions in `ltr/_nulls/`, retrain options and scope refusal | `ltr/_training/`, `ltr/trainer.py`, `ltr/exporter.py`, `ltr/_export/`, `ltr/_nulls/`, `ltr/retrain.py`, `ltr/_labels/tier3_dataset.py`, `configs/ltr/trainer.yaml`, matching trainer, lineage, retrain, tier3 and null tests | WP-0 |
| WP-5 | dev-ltr | Z, null rankers outside judging, replay rule, config bounds, scope in resolver and commands, mask checks, diagnostics, gate data config | `ltr/_promotion/`, `ltr/promotion.py`, `ltr/gate_data.py`, `ltr/_eval/{data,runner}.py`, `configs/ltr/promotion.yaml`, `configs/ltr/gate_data.yaml`, matching promotion, gate and resolver tests | WP-0, WP-4 |
| WP-6 | dev-api | `rrf_only` in serving and health, new CLI options and refusals | `api/`, `cli.py`, `tests/unit/api/`, `tests/unit/test_cli*.py` | WP-4, WP-5 |
| WP-7 | dev-sim | fresh corpus config and pin test | `configs/sim/bench-gate2.yaml`, one new test file under `tests/unit/sim/` | none |

Required tests include: Z boundaries (equality fails, interval bound 0 fails, 98 or 100 members rejected, altered member rejected, degenerate ensemble, planted signal passes, planted noise refused); negative control judged without Z; null rankers add no judge pair; replay of a report without `null_models`; loader refuses looser values; scope refusals write nothing and mining serves RRF with a restored pointer or an unreadable ship config; exclusion and ablation masks per variant; augmentation determinism, split discipline and no event query; non-CJK plans unchanged; `eval verdict` on the stored report unchanged.

## Measurements / evidence

No result of this iteration exists. Facts used for the design:

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| G3 gate before any change | `test_ranking_gate.py` | 19 passed, 5 failed (the latency and DTW items; no valid block) | `ROBOSEARCH_G3_REPORT=<abs>/data/reports/p3-eval/p3-eval-cf330fdf543c/report.json ROBOSEARCH_G3_RULE=adr-0012-rev1 uv run --no-sync pytest tests/ranking_eval/test_ranking_gate.py -q -p no:cacheprovider` | 2026-12-01 |
| snapshot against working tree | `ship.yaml`, `eval.yaml`, `labels.yaml` sha256 | equal (first 12 hex `ae7269f8f5fa`, `4212719c11e4`, `5265a80991c8`) | `shasum -a 256` on both copies | 2026-12-01 |
| snapshot against working tree | modules listed in D-1 | byte-identical; `latency_run.py` and `evaluation.py` differ (producer side and pointer resolution) | `cmp` | 2026-12-01 |
| Noise models on val (context for Z) | label-shuffled mining models passing Tier 1 strict | 2 of 60 | `docs/phase4-iteration-2.md` section 4 (P4-12) | 2026-12-01 |

## Open and needs the user

Nothing below is decided by this ADR; the default in brackets applies unless the user says otherwise.

1. Condition Z on Tier 2 as a gating condition would need up to about 30,000 judged pairs (4 to 5 h, above the approval). [report-only]
2. B-59, second half: leakage `FINDINGS` for `has_video_emb` (and anomaly findings for `sensor_snr_db`, `segment_entropy`) would change leakage ablation masks. [masks unchanged]
3. Condition Z for served models (demotion). [not applied]
4. Moving mining to `rrf_fallback_profiles` in `ship.yaml` after G3 is closed (manual edit, addendum). [no edit]
5. Reading of "nothing may modify the bench-medium lake corpus": **settled 2026-12-02 by changing the order, not the reading**: `P4-16` (the first step that rewrites the shared catalog) starts only after the G3 latency run has finished. Development until then never writes the catalog. [see Addendum 2026-12-04]
6. D-2 refuses, in code, any restore of a demoted mining model, also by the user. **Confirmed by the user on 2026-12-02.**
7. What to do if the stop criteria or the single look fail. [stop and report]

## Follow-ups

- [ ] Architect: WP-0 (specified in D-2; not implemented).
- [ ] Orchestrator: accept or amend this ADR; add 0019 to the PLAN.md registry; decision entry; P4-14 to P4-17 and G4 rows (D-2, D-9, D-10, order of final retrain before the fresh set); CLAUDE.md status line and Phase 4 gate wording (no SLA number changes).
- [ ] P4-14 work packages; P4-15 under D-9; RV-5; P4-16 and P4-17 under D-10.

## Related

- Tasks: P4-12 to P4-17, G4, G3
- Spec sections: CLAUDE.md 1.3, 4.4, 4.6, 7, 8, 9.2, 10
- Decisions and backlog: D-039, D-041, D-048 to D-053; B-43, B-58, B-59
- Other ADRs: 0008, 0009, 0011, 0012; amends 0013 (D-7, D-8, D-9 look budget, D-10)

## Addendum 2026-12-03 (P4-15 results; RV-5 fix cycle 1)

This addendum was written by the architect after P4-15 and the three RV-5 reviews. It records the development decisions as they were taken. It clarifies D-4, D-8 and D-10 and discloses two risks. **No rule, threshold, seed, count or order of this ADR is relaxed.** Item 3 is stricter than the original wording.

Sources:
- The development reports under `data/reports/p4-iter2/` (read only), with their ledger `dev_ledger.jsonl` and the run logs in `logs/`.
- The R2 retrain report `data/reports/p4-retrain/20261203T140245584953Z-2ee6fc06719d/report.json`.
- `docs/plans/decisions.md` D-054 to D-057 and the progress log `docs/plans/log-phase-5.md` (2026-12-02 and 2026-12-03).

Paths below without a directory are in `data/reports/p4-iter2/`. Not opened: Tier 2 data, gate reports, `data/logs/`, `docs/phase4-iteration-2.md`.

### 1. Development decisions (D-9 order; each taken once)

**D-5: no fix.** Measured on the train fold only, on index `bench-medium-i2` with Tier 1 `g2-s42-c251d80c1-fdb0bf2b0-q1000`. The Japanese query counts were 285 (scene), 205 (anomaly), 96 (sim) and 300 (mining). No candidate was eligible (`ja-select-db8be22f4e07.json`). The paired means below are candidate minus C0, and only the failing ones are listed:

| Candidate | Failing means |
| :--- | :--- |
| J1 | scene NDCG@10 -0.022, scene MRR -0.033, anomaly NDCG@10 -0.005 |
| J2 | anomaly NDCG@10 -0.002, anomaly MRR -0.005, mining NDCG@10 -0.037 |
| J3 | scene NDCG@10 -0.025, scene MRR -0.047, anomaly NDCG@10 -0.009, anomaly MRR -0.002 |

What followed from that:
- `ja-confirm` was not run, so no val evaluation was used.
- `configs/search` stays at C0. The replay caveat of D-3 for an adopted D-5 change therefore does not arise.
- The paired means drop queries whose metric is defined on one side only. For MRR this is up to 95 of the 205 anomaly queries (RV-5 review B, minor). The report's zero-filled means leave every candidate ineligible too (for example J2 anomaly NDCG@10 -0.0015 and MRR -0.0029).
- `ja-select-04641b6452b9.json` is an earlier smoke run (2 queries per profile, train fold, `smoke: true`). It was not used.

**D-6: no augmentation.** The inputs were:
- The augmented version `g2-s42-c251d80c1-fdb0bf2b0-q1000-aug3d9dbebe` (400 of 400 description queries accepted).
- The frames `g2-s42-c251d80c1-fdb0bf2b0-q1000-aug3d9dbebe-k48d1b97b` on `bench-medium-i2`.
- Two development retrains without a null ensemble, both with the trainer config committed at the time (`config_sha256` `543f9d298496...`). With the description rows: `20261203T135739385429Z-4087ff0d1370` (twin `...-8c03eb545540`). Without them: `20261203T135919539990Z-1589d8c91758` (twin `...-9cbd8c1a2d5d`).

There was one counted val evaluation (`augment-adopt-616b4c18f6b8.json`, ledger seq 1 and 2). The paired NDCG@10 on the val `description` queries was +0.055 with interval [-0.026, +0.136] (61 queries, 53 clusters). The lower bound is not > 0, so there is no augmentation. The augmented candidate did meet S1 (NDCG@10 +0.177 [+0.116, +0.235], MRR +0.170 [+0.092, +0.243], twin +0.145 and +0.140). The paired MRR, which is not a criterion, was -0.005 [-0.192, +0.193] on 15 queries.

**D-7: R2 selected.** R2 was the first variant tried, and R1 was not trained. This was counted val evaluation 2 (`criteria-1c681c696b6d.json`, ledger seq 3 and 4).
- Candidate `20261203T140245584953Z-2ee6fc06719d`, twin `20261203T140245584953Z-bffb9a1928f7`.
- Model sha256 `2ee6fc06719d8e0520c09d617d53f5fac87b02c11c931c5561b9d1b05b5b8c1c`. On 2026-12-03 this was checked equal to the sha256 of the candidate's `model.txt`.

Results (intervals are 95 %, as ADR-0009 D6):

| Criterion | Measure | Value | Result |
| :--- | :--- | :--- | :--- |
| S1 | candidate minus RRF, NDCG@10 | +0.162 [+0.118, +0.204]; 165 queries, 105 clusters | pass |
| S1 | candidate minus RRF, MRR | +0.156 [+0.085, +0.228]; 116 queries, 87 clusters | pass |
| S1 | twin minus RRF, NDCG@10 and MRR | +0.108 and +0.114 | pass |
| S2 | Z.shuffled.ndcg@10 | candidate 0.524, null max 0.387, gain lower bound +0.160 | pass |
| S2 | Z.shuffled.mrr | candidate 0.520, null max 0.396, gain lower bound +0.146 | pass |
| S2 | Z.random.ndcg@10 | candidate 0.524, null max 0.341, gain lower bound +0.172 | pass |
| S2 | Z.random.mrr | candidate 0.520, null max 0.372, gain lower bound +0.153 | pass |
| S3 | `description`, NDCG@10 | +0.061 [+0.008, +0.118]; 61 queries | pass |
| S3 | `description`, MRR | +0.128 [-0.019, +0.291]; 15 queries | pass |

S2 detail: 99 members per family; the share of members at or above the candidate is 0 in all four comparisons; the ensemble is not degenerate.

S4 status:
- Done: `verify-features` PASS on `bench-medium-i2`. All 1828 of 1828 rows were checked over 336 queries (263 with query vectors), with max deviation 0 against a tolerance of 1e-6 on device cpu (`logs/verify-R2.log`).
- Done: the frozen-input check was clean, 204383 files with an equal catalog digest. It ran after R2 (`logs/variant-R2.txt`) and after every earlier heavy job (`logs/chain1.txt`, `logs/chain2.txt`).
- Open: gate verification of the null ensemble, the full gates, and RV-5 without an open blocker or major.

Retrain inputs of the candidate, from its retrain report:
- **Tier 1 frames** `g2-s42-c251d80c1-fdb0bf2b0-q1000-aug3d9dbebe-k48d1b97b`, given explicitly (qrels `...-aug3d9dbebe`).
- **`--only-sessions`** with session `sim-s9-eta1-ec44cebe` (session manifest sha256 `1fb580aae906...`). All other impressions are excluded, 11,995 of them as unknown session, so the Tier 3 logs of the first run are not used (D-5 Effects).
- **Eta report** sha256 `ac5772aad64b...`; eta 0.9312, fitted.
- **`--leave-out-description`**: 300 train and 100 val `description` queries were left out.
- **Trainer config**: the R2 scratch file `trainer_R2.yaml`, parsed `config_sha256` `b6feec22cfbe...`.
- **Tier 3**: cutoff `2026-12-03T14:02:45.584953+00:00`; 336 queries (minimum 200, so no second session) and 1828 rows.
- **Model**: `alpha` 0.3; null ensemble of 99 members, sha256 `34a0185c46d3...`.

Since D-057 the committed `configs/ltr/trainer.yaml` parses to the same `config_sha256` `b6feec22cfbe...` (checked 2026-12-03 with `load_trainer_config`). The R1 scratch file parses to `3a780706...`.

### 2. D-056: the final candidate leaves out the `description` rows

Augmentation was not adopted, so the final candidate of D-10 step 2 is trained like the development candidates. It uses the augmented frames with `--leave-out-description`, so that its model hash can equal the hash in item 1 (D-10 step 2; a different hash stops the iteration). The switch is no longer labelled development-only. The gate cannot see it, because it is not in lineage. The retrain report records it under `tier1.description_queries_left_out`.

### 3. D-8 clarification: the gate compares the whole trainer config (stricter)

Before `look_start`, the gate compares **both** of the following with the committed `configs/ltr/trainer.yaml`:
- the candidate's lineage `training_exclusion`;
- its whole trainer `config_sha256` (the parsed hash, not the file bytes).

Any difference rejects the run, and no look is used. The sentences of D-7 ("exclusion differs") and D-8 ("the gate compares with the committed file") are read this way. A candidate trained from a scratch config is therefore accepted only if that config parses to the hash of the committed file; this holds for R2 since D-057. This check is part of RV-5 fix cycle 1, and S4 is not met until it is in the tree with tests.

### 4. D-4 amendment: where the val-side diagnostics come from

The val-side diagnostics come from `python -m robosearch.ltr.dev_eval breakdown` and `criteria`, not from the retrain report. They are the deltas per language and per query kind, and the null distribution (min, median, max, share at or above the candidate). The retrain report has no `diagnostics` block (RV-5 reviews B and C).

For R2, these diagnostics are already in `criteria-1c681c696b6d.json` (`body.breakdown`, `body.s2`). NDCG@10 deltas of the candidate against RRF:
- by language: EN +0.129 (76 queries), JA +0.160 (97 queries);
- by kind: event +0.144, event_waveform +0.229, waveform +0.097, description +0.061;
- masked twin on `description`: -0.0001.

No further val run is needed for them. A `breakdown` run on val would be counted by the dev ledger. The gate-report part of D-4 is unchanged.

**Residual render-status path (D-7).** The RV-5 reviewer measured that in the R2 model `cross_modal_gap_text_video_vs_motion` is used in 3 of about 150 splits and the video cosines are not used. This is the reviewer's figure; it was not re-measured here.

### 5. How many times val was used

The dev ledger counts 2 val evaluations (`augment-adopt` 1, `criteria` 1), with 0 failed and 0 defects. The train-fold `ja-select` runs are not counted.

Val was also used inside training. Each of the three development retrains (`4087ff0d1370`, `1589d8c91758`, `2ee6fc06719d`) did three things on val rows that contain the same base val queries that S1 and S2 score:
- selected `alpha` (R2 val NDCG@10: 0.4753 at 0.1, 0.4810 at 0.3, 0.4679 at 1.0; retrain report `val_scores`);
- ran its config search;
- early-stopped, as did its masked twin.

The null members early-stop on shuffled val labels, by design (D-3). The S1 to S3 figures are therefore optimistic, as D-9 already says. They are development evidence; the verdict comes only from the fresh set.

### 6. Risk: the negative control can beat RRF on its own (G4 item 5)

Under G4 item 5 (D-2), the single negative control is one label-shuffled model, judged by the rule without Z. If it meets P, A and N5 (and N1 to N4 when they apply), G4 fails, whatever the candidate does.

On val the shuffled family reached a maximum NDCG@10 of 0.387 (median 0.322), against RRF at about 0.362 (candidate 0.524 minus the S1 delta 0.162; `criteria-1c681c696b6d.json`). Some shuffled models therefore beat RRF on the mean. A negative control could meet the rule without Z by chance, and G4 would then fail independently of the candidate.

**The rule is pre-registered and is NOT changed because of this.** Before the look, the probability will be estimated and disclosed with a new report-only dev command, `null-pass-share`. It reports the share of the candidate's 99 val shuffled members that meet Tier 1 strict against RRF on val. It is counted as a val evaluation (D-9) and is never an input to a decision. It is a val estimate; the fresh set can differ.

### 7. D-10 is procedural, not enforced in code

Neither the freeze nor the order "candidate fixed before the fresh data exist" is enforced in code. The orchestrator carries them out and checks them:

1. **Freeze.** After RV-5 closes, write `data/reports/p4-iter2/freeze.sha256`: the sha256 of every file under `src/robosearch/`, `configs/`, `scripts/`, plus `pyproject.toml` and `uv.lock`, one line per file, paths sorted.
2. **Final retrain.** Run the final retrain of D-10 step 2 with the committed `trainer.yaml`, the inputs and cutoff of item 1, `--leave-out-description`, the ensemble and `--negative-control`. Then:
   - check that the candidate's `model.txt` sha256 is `2ee6fc06719d8e0520c09d617d53f5fac87b02c11c931c5561b9d1b05b5b8c1c`, and stop if it is not;
   - run `python -m robosearch.ltr.retrain verify-features --index-name bench-medium-i2`;
   - record the versions and file sha256 of candidate, twin and negative control and the null ensemble sha256 in the progress log.

   All of this happens while `data/index/bench-gate2` does not exist and the catalog has no row of run seed 5001; check both and log them.
3. **Checks before registration and again before `look_start`.** Every one must hold, or the run stops before `look_start` and D-10 "Failure" applies:
   1. The recomputed file list and hashes over the same paths equal `freeze.sha256`: nothing changed, missing or added.
   2. The candidate, twin and negative-control model files hash to the recorded values, and the candidate's lineage `model_sha256` equals the recorded value.
   3. `configs/ltr/trainer.yaml` parses to `config_sha256` `b6feec22cfbe...`, and the candidate's lineage exclusion equals the committed one. The gate also enforces this (item 3).
   4. The frozen-input check is clean.
   5. The candidate's `created_at` precedes the oldest file of the `bench-gate2` run and index.

### 8. Ordering (D-055)

`P4-16` is the first step that writes the shared catalog `data/lake/catalog/episodes.parquet`. It starts only after the G3 latency run has finished (open item 5). [see Addendum 2026-12-04] No heavy job runs while the latency run waits or measures (D-1); this includes the final retrain of item 7.2.

### 9. `verify-features` refuses the original index (being implemented)

`python -m robosearch.ltr.retrain verify-features` will require `--index-name` and refuse `bench-medium` while G3 is open (D-1: a process takes the writer lock of the index it opens). This is part of RV-5 fix cycle 1. P4-15 already ran it with `--index-name bench-medium-i2`.

## Addendum 2026-12-04 (open item 5 re-settled; D-058)

The architect wrote this addendum after the user's decision D-058 (`docs/plans/decisions-2.md`). It changes the order of open item 5 and Addendum 2026-12-03 item 8 only. **No rule, threshold, seed, count, frozen path or freeze is relaxed.**

### 1. New order

`P4-16` and `P4-17` run **before** the G3 latency run. `P4-16` no longer depends on G3. The old order was settled on 2026-12-02 and repeated in Addendum 2026-12-03 item 8. It existed only because `P4-16` appends rows to the shared catalog `data/lake/catalog/episodes.parquet`. The reading of "nothing may modify the bench-medium lake corpus" (open item 5) is unchanged.

### 2. Evidence checked (architect, 2026-12-04, by reading the code)

**The latency run reads the catalog.** The script `data/reports/p3-24/wait_latency_v2.sh` runs the code of `data/reports/p3-24/g3_snapshot` with `ROBOSEARCH_DATA_DIR=<repo>/data`, so it reads the live shared catalog.

In both the snapshot and the working tree, `ltr/_eval/latency_run.py` (`run_latency`) calls `load_corpus_table(lake, "bench-medium", ...)`. That function calls `Catalog(lake).query_episodes(run_id="bench-medium")`, which runs `SELECT ... FROM read_parquet(...) WHERE run_id = ? ORDER BY episode_id` after a check of the column set. `ltr/_eval/latency.py` does not touch the catalog.

Corrected claim: **the latency run reads the catalog only through `query_episodes(run_id='bench-medium')`, filtered by run id, ordered by episode id, from an atomically replaced file.** Catalog writers publish with `os.replace`, and readers take no lock. Appending `bench-gate2` rows therefore leaves the result of that query and the frozen digest unchanged, provided that:

- the column schema is unchanged; and
- no catalog write overlaps a latency run.

The claim made to the user, that the latency run does not read the catalog, was wrong. D-058 records the correction.

**The frozen-input check digests only `bench-medium`.** `scripts/frozen_inputs.py` (`_catalog_digest`) digests only the catalog rows whose `run_id` is the frozen corpus `bench-medium`, sorted by episode id, together with the catalog column schema. Appending rows of another corpus does not change the digest. A change of the column schema does.

### 3. Conditions (all kept or added; each is checked and logged by the orchestrator)

1. **Column schema unchanged.** The `bench-gate2` build must leave the catalog column schema unchanged. The frozen-input check run after the build verifies this, because its catalog digest covers the schema. Any difference stops the iteration, as in D-1.
2. **No overlap with a latency run.** No catalog write may overlap a latency run, and no heavy job runs while a latency run waits or measures (D-1, unchanged).
3. **Checks around each heavy step.** The freeze check (`freeze.sha256`, Addendum 2026-12-03 item 7) and the frozen-input check run before and after each heavy step of `P4-16` and `P4-17`.
4. **D-1 frozen data unchanged.** This includes `data/index/bench-medium`, the bench-medium lake corpus and its catalog rows, the label versions, `reports/p3-eval/p3-eval-cf330fdf543c`, `data/reports/p3-24/g3_models` and `g3_snapshot`.

### 4. G4 and G3

- The G4 verdict of the single counted look (`P4-17`) is computed before G3 is closed.
- G4 can be **declared passed only after G3 is closed** (D-2, last sentence; D-039).
- A G4 result obtained earlier is recorded as it is. It waits for G3 and is not re-judged.
