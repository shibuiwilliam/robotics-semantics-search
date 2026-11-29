# ADR-0008: Position-bias propensity, Tier 3 labels and IPW training

- **Status:** accepted (2026-11-29; addendum A1 of 2026-11-29: experiment E-B26 chose scheme S2 for D-6 under the D-7 criterion, and the Tier 3 builder rules are settled)
- **Date:** 2026-11-29
- **Owner task:** P4-01 (implemented by P4-04 and P4-08)

## Context

CLAUDE.md section 4.6 defines Tier 3 (Gold) labels: `play_ge_2s=1`, `bookmark=2`, `export_to_dataset=4`, joined to impressions, with an inverse-propensity weight `w_r = 1 / P(examined | rank = r)` as `sample_weight`. Section 3.2 step 6 retrains from them and section 7 (Phase 4) needs a simulated-user session whose logs retrain a model. PLAN D-005 left the propensity source open. No feedback code exists yet (D-036).

Facts of the current code that constrain the choice:

- `TrainingSet.weights` is one weight per row, and `ltr/_training/model.py` passes it to `lgb.Dataset(weight=...)` for the train and the val set. How LightGBM `lambdarank` uses a per-row weight was unconfirmed (backlog B-26). It is now measured (evidence below).
- `FeatureLog.rank_pre_postprocess` is the RRF position only in log-only (RRF) mode. In model mode it is the serving model's rank before NMS/MMR (B-32). `TrainingFrame.rrf_position` recovers the RRF baseline order from the logged `rrf_rank_score`.
- `FeatureLog.rank_displayed` is written by `Reranker.finalize` after NMS/MMR; it is `None` for candidates that were removed or cut off, and for every candidate when `finalize` never ran.
- There are no real users. Phase 4 runs against a simulated user.

The log records and the promotion gate are in ADR-0013.

## Options considered

**Examination model**

1. **Parametric position-based model, `P(examined | rank r) = r^(-eta)` (chosen).** One parameter. It can be fitted from a small randomised sample and audited, and it extrapolates to ranks with few observations. It is wrong if real examination is not a power law of the rank.
2. Non-parametric per-rank propensities from the same randomisation: no shape assumption, but one parameter per rank, and deep ranks get very few clicks at local data volumes.
3. Estimation from ordinary logs without randomisation (regression-EM, dual learning): needs no intervention, but propensity and relevance are weakly identified, and there is nothing to check the estimate against.
4. LightGBM's built-in position debiasing (`lgb.Dataset(position=...)`, present in the installed 4.7.0): learns the bias inside training. No explicit propensity to log or audit, and it does not use the randomisation measurement. Not measured, not used.

**Weighting under lambdarank** (decided by experiment E-B26, D-7)

- S0: no weights (control).
- S1: per-row weights (the IPS weight on each positive row).
- S2: per-query weights (one weight on all rows of a query).
- S3: one LambdaMART group per positive (pairwise IPS).

## Decision

### D-1. Estimator

Position-based examination model: a click needs examination and attractiveness, and `theta_r = P(examined | r) = r^(-eta)` with `theta_1 = 1` and `eta` in `[0, 3]`. The inverse-propensity weight of a positive item displayed at rank `r` is

```text
w(r) = 1 / max(theta_r, f) = min(r^eta, 1 / f)          f = propensity floor = 0.1, so w(r) <= 10
```

### D-2. Which rank

- The propensity uses **`rank_displayed`**: the 1-based position the user was shown, taken from the server-side `ImpressionRecord` (ADR-0013). When the matching `FeatureLog.rank_displayed` is not null the two must be equal; a query with a mismatch is excluded and counted.
- **`rank_pre_postprocess` is never used for a propensity**, in any mode: it is a rank before NMS/MMR, and in model mode it is the model's own rank.
- The `rank_pre` column of a Tier 3 `TrainingSet` is `TrainingFrame.rrf_position` (the RRF baseline order used by the trainer metrics), never the logged `rank_pre_postprocess`.
- The UI (P4-05) renders results in server order in one vertical list and does not re-sort on the client; otherwise `rank_displayed` is not what was seen.

### D-3. Grade map

| Observation for a `(query_id, segment_id)` | Grade |
| :--- | :--- |
| displayed, no qualifying action | 0 |
| `play` with `watched_sec >= 2.0` | 1 |
| `bookmark` | 2 |
| `export` | 4 |
| only `play` events below 2.0 s | 0 |
| not displayed (not an item of the `ImpressionRecord`) | **excluded** from the group (not a negative) |

Events are first de-duplicated by `event_id`; several events on the same `(query_id, segment_id)` give the **maximum** grade (not the sum), so replays cannot change a label. Grade 3 is never produced. A query is used only if the grades of its displayed items are not all equal (otherwise LambdaMART has no pair); excluded queries are counted. The constants (grades, `min_play_sec` 2.0, floor, scheme, mixing grid, minimum query count) live in `configs/ltr/tier3.yaml` and are pinned by a unit test.

### D-4. Tier 3 training-set builder

Per profile, from the logs only, features exactly as logged (invariant 6). Each exclusion below is counted and written to the candidate's lineage (ADR-0013 D-6):

- events or impressions that cannot be joined (no impression, no query record, no feature rows for a displayed item), and rank mismatches (D-2);
- impressions whose `corpus_name` is not the training corpus, and anything from a registered gate corpus (ADR-0013 D-9);
- candidates from the episode of the example segment (query by example) and from the seed episode of a simulated query (taken from the simulator's session manifest), mirroring the Tier 1 seed exclusion;
- candidates whose episode is not in the `train` fold (`episode_split`, `n_folds` 5, seed 0), so Tier 3 never trains on a Tier 1 val or test episode;
- events received after the build's `cutoff` timestamp (recorded, so a rebuild is reproducible).

All Tier 3 rows have split `train`.

### D-5. Clipping and self-normalisation

Clipping is the floor of D-1, applied before anything else. Self-normalisation is per profile over the Tier 3 training queries of one build: raw weights are divided by their mean, so that the mean query mass is 1 (S2, S3) or the mean weight of positive rows is 1 (S1). The build reports `eta` and its source, the share of clipped positives, the largest weight and the effective sample size `(sum w)^2 / sum w^2`.

### D-6. Per-row or per-query weighting

What the measurement shows (LightGBM 4.7.0):

1. A weight that is constant within a query behaves like replicating the query.
2. A per-row weight multiplies that row's own gradient and hessian **after** the pairwise lambdas are computed. It does not reach the pair partners. Per-row IPS therefore is **not** the pairwise IPS estimator, which weights both sides of the pair `(i, j)` by the weight of the positive `i`.

Scheme definitions, with `P_q` the positives of query `q`, `w_i = w(rank_displayed_i)` and `G_i` the trainer's `label_gain` of grade `i`:

| Scheme | Groups | Weight of the rows (before D-5 and D-8 scaling) |
| :--- | :--- | :--- |
| S0 | one per query | 1 |
| S1 | one per query | positive row `i`: `w_i`; other rows: 1 |
| S2 | one per query | every row: `w_q = sum_{i in P_q} G_i w_i / sum_{i in P_q} G_i` |
| S3 | one per positive, id `<query_id>#<n>`: positive `i` plus all displayed grade-0 items | every row: `w_i G_i / sum_{k in P_q} G_k` (the groups of one query add up to `w_q`; the gain is in the weight because lambdarank normalisation cancels it inside a one-positive group) |

**Default until E-B26 has run: S2** (native group weighting, graded NDCG normalisation unchanged, no trainer change). E-B26 decides.

### D-7. Experiment E-B26 (run by dev-ltr in P4-04; hermetic, synthetic, no heavy lock)

For each seed `s` in `0..19`, with `rng = np.random.default_rng([8, s])`:

- **Queries.** 30 candidates each; true grade `g` drawn from `{0..4}` with probabilities `(0.55, 0.20, 0.12, 0.08, 0.05)`. Six informative or noise columns, placed in the first six `FEATURE_SPEC` columns (all other columns 0): `x1 = g/4 + N(0, 0.35)`, `x2 = g/4 + N(0, 0.50)`, `x3 = N(0, 1)`, `x4 = 0.3 g/4 + N(0, 0.50)`, `x5 = N(0, 1)`, `x6 = N(0, 1)` (second argument = standard deviation).
- **Logging.** The logging ranker sorts by `x4` (a weak signal that also decides what is seen, which creates the bias); the top 10 are displayed; clicks and grades follow D-9 (click model) and D-3 with `eta_true = 1.0`.
- **Sets.** Train: 2,000 sessions (displayed rows, usable queries). Val: 500 queries with all 30 candidates and true grades (it plays the role of Tier 1 VAL). Test: 2,000 queries, 30 candidates, true grades. No Tier 1 mixing here: the experiment isolates the weighting.
- **Variants.** S0, S1, S2, S3 with `eta = eta_true` and floor 0.1, and Oracle (the same displayed rows with true grades, no weights). Trainer: `train_profile`, profile `scene_discovery`, `configs/ltr/trainer.yaml` with `search.max_configs: 1` and `num_threads: 1`.
- **Metric.** Mean test NDCG@10 (gain `2^g - 1`) per seed. Paired per-seed deltas; 95 % percentile bootstrap over the 20 deltas, B = 10,000, `rng = default_rng([8, 26])`.

**Accept criterion (fixed now):**

1. Informative only if `mean(Oracle - S0) >= 0.02`. If not, the generator may be changed looking at Oracle and S0 only, before S1 to S3 are computed; every change is recorded.
2. A scheme `S` is **valid** iff `mean(S - S0) >= 0.005` and the CI lower bound of `S - S0` is `> 0`.
3. If S2 is valid, choose S2 unless a valid `T` in `{S1, S3}` has a CI lower bound of `T - S2` `> 0`; then choose the best such `T` by mean.
4. If S2 is not valid, choose the valid scheme with the highest mean.
5. If no scheme is valid, B-26 stays open, P4-04 returns `blocked` and no Tier 3 candidate is trained.

Reported but not deciding: the same runs with `eta_true` 0.5 and 1.5, and with an assumed `eta` off by -0.5 and +0.5. The numbers and the choice are appended to this ADR as a dated addendum and written to `configs/ltr/tier3.yaml`; the report goes to `data/reports/p4/b26/`. The pipeline of the experiment also has a small unit test (2 seeds).

### D-8. Tier 1 + Tier 3 mixing

- Tier 1 part: the `train` rows of the Tier 1 frames version the incumbent (ADR-0013 D-8) was trained on, recorded; weight 1. With an RRF incumbent, which includes a demoted profile (ADR-0013 D-13): the version behind the profile's model listed in the report of `ship.evidence_run`.
- Tier 3 part: all rows get the D-6 weights after D-5, times `alpha * N1 / N3` (`N1` Tier 1 train queries, `N3` usable Tier 3 queries before any S3 splitting). `alpha` is therefore the Tier 3 mass relative to the Tier 1 mass.
- `alpha` is chosen from `{0.1, 0.3, 1.0}` by the trainer's Tier 1 VAL NDCG@10 (ties: the smallest). Early stopping and config search use **Tier 1 VAL only**. No test fold and no gate set is read.
- The trainer config is unchanged, so `label_gain [0, 1, 3, 15, 63]` applies to both parts: one export (grade 4, gain 63) weighs far more in a pair than one play (gain 1). This follows the grade map of the spec and is stated in every retrain report.
- The masked twin is trained from the same mixed set with the profile's ablation mask.
- Fewer than **200** usable Tier 3 queries for a profile: status `insufficient_feedback`, no candidate.

### D-9. Fitting `eta`, and the simulator

**Click model of the simulated user** (P4-08; also used by E-B26; explicit seeded `np.random.Generator`): `P(examined | r) = r^(-eta_true)`, default `eta_true = 1.0`. Attractiveness `a(g) = 0.05 + 0.90 (2^g - 1) / 15`, where `g` is the ground-truth Tier 1 grade of the item for the query (never a feature value). Click iff examined and `Bernoulli(a(g))`. A click gives a play with `watched_sec >= 2` with probability 0.9 (else a shorter play); a bookmark with probability 0.3 if `g >= 3`; an export with probability 0.2 if `g = 4` and 0.05 if `g = 3`.

**Randomised top-k swaps (run only inside the simulator for G4).**

- Randomisation sessions are a separate stream. For each, draw `r` uniformly from `1..min(10, n)` and exchange the items at displayed ranks 1 and `r` in what the simulated user sees. Record `(r, clicked)` for the probe item (the server's rank-1 item).
- Under the model `P(probe clicked | r) = c r^(-eta)`, where `c` (the attractiveness of rank-1 items) does not depend on `r`. Fit `(c, eta)` by maximum binomial likelihood with `c` in `(0, 1]` and `eta` in `[0, 3]`, with a deterministic optimiser and a bootstrap standard error.
- The stream posts **no** feedback events, because the presented rank differs from the recorded `rank_displayed`. Its impressions have no positive and so never enter training (D-3).
- Minimum: 20,000 randomised impressions and at least 1,000 for each `r` in `1..10`. Acceptance (P4-08): `abs(eta_hat - eta_true) <= 0.10` for `eta_true` in `{0.5, 1.0, 1.5}` with fixed seeds.
- Output: a JSON report under `data/reports/p4/eta/` (counts per rank, `eta`, `c`, standard error, seeds, sha256). `retrain` reads it and records `eta_source: fitted`. Without a report it uses `eta = 1.0` with `eta_source: assumed`, shown in the lineage and in the gate report. Training never reads `eta_true`.

**What real traffic would need** (none of this is built in Phase 4): either server-side randomisation of a small share of real queries, applied and recorded by the server (a new impression field, so a schema change, and the user's approval because it makes some results worse); or intervention harvesting from rankers that placed the same query and segment at different ranks (needs repeated queries across A/B arms); otherwise `eta` stays assumed and is reported as assumed.

## Consequences

- S1 and S2 need no trainer change; S3 needs only the builder (new group ids). No `schemas/`, `FEATURE_SPEC`, manifest or provider change comes from this ADR (the log models are in ADR-0013).
- A wrong `eta` biases a candidate but cannot promote a harmful one by itself: the promotion gate of ADR-0013 evaluates on ground-truth labels of fresh data and on the judge, not on clicks. The same evaluation, never a click metric, decides the automatic demotion of a served model (ADR-0013 D-13).
- **Limits.**
  - Simulated users prove the plumbing and the estimator under its own assumptions, **not real relevance**. The simulator's examination model is the one being fitted, so recovering `eta` says nothing about people.
  - Simulated relevance comes from the Tier 1 rules, so Tier 3 from the simulator is not independent of Tier 1. The Tier 2 harm guard remains the only independent signal.
  - Not modelled: trust bias, cascade behaviour, attractiveness of thumbnails or video, bias on the negative side of a pair.
  - Items that were never displayed get no correction (top-k selection bias). Clipping trades variance for bias. "Not clicked" is treated as grade 0 although it may be relevant.

## Measurements / evidence

Reference machine Apple M5 Max, macOS 27; LightGBM 4.7.0, numpy 2.5.5, `num_threads=1`, `OMP_NUM_THREADS=1`. These are mechanism probes on synthetic arrays of 4 to 10 rows, not ranking results. E-B26 has **not** been run.

Common parameters: `objective=lambdarank`, `deterministic`, `force_row_wise`, `learning_rate=1.0`, `num_leaves=31`, `min_data_in_leaf=1`, `min_sum_hessian_in_leaf=0`, `min_data_in_bin=1`, `lambda_l2=0`, `min_gain_to_split=0`, `label_gain=[0,1,3,15,63]`; one integer feature `x` = 0, 1, ... within the arrays; compared quantity = raw predictions at those `x`.

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| Probe A: queries `y=[4,0,0,0]` and `[0,0,2,0]`; weight 3 on all rows of query 1 vs query 1 replicated 3 times | max abs prediction difference, 1 / 20 rounds | 4.1e-08 / 3.2e-07 | `OMP_NUM_THREADS=1 uv run --no-sync python <session scratchpad>/b26/b26_probe.py` (temporary script) | 2026-11-29 |
| Probe A: weight 3 on the positive row only vs query 1 replicated 3 times | same | 1.07 / 20.8 | same | 2026-11-29 |
| Probe B: one query `y=[4,2,0,0,0,0]`, `init_score=[-0.4,0.9,0.3,-1.1,0,0.6]`, one row per leaf; row weights `[5,2,1,1,1,1]` vs none | max abs prediction difference, 1 round | 6.0e-08 (each leaf is `-wg / wh`; partners unchanged) | same | 2026-11-29 |
| Probe C: the same data split into one group per positive; group weights (5, 2) vs (1, 1) | max abs difference on the grade-0 rows, 1 round | 0.430 (partners change under pairwise weighting) | same | 2026-11-29 |

The probe script was not kept in the repository. The core of Probe B, which E-B26's unit test should pin:

```python
x = np.arange(6.0).reshape(-1, 1); y = [4, 2, 0, 0, 0, 0]
init = [-0.4, 0.9, 0.3, -1.1, 0.0, 0.6]
def fit(w):
    d = lgb.Dataset(x, label=y, group=[6], weight=w, init_score=init,
                    params={"min_data_in_bin": 1, "feature_pre_filter": False})
    return lgb.train(PARAMS, d, num_boost_round=1).predict(x, raw_score=True)
assert np.allclose(fit(None), fit(np.array([5.0, 2, 1, 1, 1, 1])), atol=1e-6)
```

## Follow-ups

- [ ] P4-04 (dev-ltr): `ltr/_labels/tier3_*.py`, the Tier 3 builder, `configs/ltr/tier3.yaml` with a pin test, E-B26 and its addendum here.
- [ ] P4-08 (dev-ltr): simulator, click model, randomisation stream, `eta` fit and its acceptance.
- [ ] Orchestrator: close B-26 in the backlog after the E-B26 addendum.

## Related

- Tasks: P4-01, P4-04, P4-06, P4-08
- Spec sections: CLAUDE.md 3.2 (step 6), 4.6 (labels, leakage guard), 7 (Phase 4), 8 (invariants 6, 9), 9.2
- Decisions and backlog: PLAN D-005, D-036; B-26, B-32
- Other ADRs: 0013 (feedback loop and promotion), 0009 (metrics), 0010 (candidate and log contract), 0012 (rev1 rule)

## Addendum A1 (2026-11-29, P4-04): E-B26 result and the Tier 3 builder rules

This addendum supersedes the "default until E-B26 has run" sentence of D-6 and the "E-B26 has **not** been run" sentence under Measurements.

### A1.1 Evidence and what was checked

Raw output in **`data/reports/p4-eb26/`**. D-7 named `data/reports/p4/b26/`; that was not followed, the files were not moved, and `configs/ltr/tier3.yaml` points to the actual path. `data/` is gitignored, so the tables below are the durable record.

| File | sha256 |
| :--- | :--- |
| `results.json` | `e7f6c6e2a7859598e9933e820c22cddcdf1c17873e7c724233fadbecdab1c66e` |
| `stage1.json` | `14cd2391c877917b2ccad56aa1c8c4d92d02e4eee807b59d221dc059606d611c` |
| `summary.txt` | `13d89a1e67ac260f3acd17d64188448775c732ece4855bb8b5f8f5e9cb4253d0` |
| `run.log` | `9478bc40d4aa60caa32e3e4868b9efd2dc7454d45c92ed3252eb20fea388b90c` |

- Run by the P4-04 agent: `OMP_NUM_THREADS=1 uv run --no-sync python -m robosearch.ltr._labels.tier3_eb26 --out data/reports/p4-eb26`. Python 3.12.9, darwin-arm64, LightGBM 4.7.0, numpy 2.5.5, `num_threads` 1, wall 151.1 s (not a latency measurement).
- 20 seeds; 30 candidates, 10 displayed; 2,000 train sessions, 500 val and 2,000 test queries; profile `scene_discovery`; floor 0.1; `label_gain [0,1,3,15,63]`; trainer config sha256 `2d10620265c0556b...`. Tier 3 config sha256 at run time `0203d4e660d9f249...` equals the hash of the parsed `tier3.yaml` after its later comment edit.
- Checked for this addendum, without training anything: means, paired deltas, bootstrap intervals and the criterion recomputed from the per-seed values with a separate implementation of D-7 equal every stored value (tolerance 1e-12); the 420 per-seed values printed in `run.log` and the 205 items parsed from `summary.txt` match `results.json`. Not repeated: the training. `summary.txt` reports that replaying seeds 0 and 18 of the main condition gave identical results.

### A1.2 Pre-registration

- The generator, click model, variants, trainer settings, metric, bootstrap and criterion in `tier3_eb26.py` and `tier3_clicks.py` match the D-7 and D-9 text. Before this addendum the ADR file was last modified 11:57:14 (sha256 `f0234d6b58ced95c...`); the experiment source files carry file times of 13:34 or later, and the run lasted from about 13:41:38 to 13:44:09. File times are weak evidence: the tree is uncommitted.
- `stage1.json` (Oracle and S0 only) was written at 13.9 s of the run, before the first S1 to S3 value (14.9 s). The condition was informative, so the generator was not changed.
- **Disclosed timing probe.** The implementing agent disclosed a timing probe run before the experiment. Neither its command nor its output is in the report directory. The implementing agent's final report states it "trained Oracle, S0 and S3 on seed 0 and printed only times, iterations and row counts" (and that the 2-seed unit tests also run all schemes on small data without their values being read; the generator was not changed after any result). That is the agent's statement; **it is not independently established here**. The generator and criterion that ran are the earlier D-7 text; the choices D-7 leaves open (next bullet) could in principle have been made with knowledge of the probe, and the files cannot rule that out.
- Choices D-7 does not fix: rows of a training group in candidate-index order; one generator per seed drawing train queries, click uniforms, val, test in that order; five uniforms per displayed item (common random numbers across `eta_true`); conditions that change only the assumed `eta` reuse Oracle and S0 of the main condition; the other `eta_true` conditions assume `eta = eta_true`.
- `tier3_eb26.py` was modified at 13:41:54, after the run had started (start inferred from the log offsets and the `stage1.json` time), so the run executed the earlier text. The report stores no source hash. The seed 0 and 18 replays above used the later file (sha256 `f7cfb2024020cf39...` now).

### A1.3 Result: S2

Criterion of D-7, applied in order: (1) informative, `Oracle - S0` = +0.1041 >= 0.02; (2) S1, S2 and S3 are all valid; (3) S2 is valid and neither S1 nor S3 has a CI lower bound of `T - S2` above 0, so **S2** is chosen. `configs/ltr/tier3.yaml` holds `weighting.scheme: S2`; no code change follows.

Main condition (`eta_true` = assumed `eta` = 1.0), mean test NDCG@10 over 20 seeds, paired deltas with 95 % bootstrap intervals; 909 to 994 usable train sessions per seed (mean 945.8):

| Variant | Mean NDCG@10 | Variant - S0 [95 % CI] | Seeds above S0 | Valid |
| :--- | :--- | :--- | :--- | :--- |
| Oracle | 0.8315 | +0.1041 [+0.0957, +0.1141] | 20/20 | n/a |
| S0 | 0.7274 | n/a | n/a | n/a |
| S1 | 0.7662 | +0.0388 [+0.0246, +0.0495] | 19/20 | yes |
| **S2** | **0.7712** | **+0.0438 [+0.0313, +0.0531]** | 19/20 | yes |
| S3 | 0.7665 | +0.0391 [+0.0253, +0.0505] | 19/20 | yes |

| Paired delta (main) | Mean [95 % CI] | Seeds above 0 |
| :--- | :--- | :--- |
| S1 - S2 | -0.0050 [-0.0095, -0.0004] | 7/20 |
| S3 - S2 | -0.0047 [-0.0095, +0.0001] | 6/20 |
| Oracle - S2 (recomputed here; not a stored field) | +0.0603 [+0.0475, +0.0802] | 20/20 |

S2 recovers 42 % of the Oracle gap in this setting (S1 37 %, S3 38 %).

Per seed, main condition:

| Seed | Usable | Oracle | S0 | S1 | S2 | S3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 913 | 0.8345 | 0.7232 | 0.7821 | 0.7900 | 0.7851 |
| 1 | 955 | 0.8351 | 0.7353 | 0.7727 | 0.7717 | 0.7761 |
| 2 | 953 | 0.8342 | 0.7202 | 0.7875 | 0.7812 | 0.7916 |
| 3 | 949 | 0.8301 | 0.7389 | 0.7848 | 0.7912 | 0.7828 |
| 4 | 959 | 0.8322 | 0.7466 | 0.7894 | 0.7801 | 0.7801 |
| 5 | 934 | 0.8338 | 0.7344 | 0.7781 | 0.7628 | 0.7445 |
| 6 | 938 | 0.8334 | 0.7603 | 0.7776 | 0.7817 | 0.7792 |
| 7 | 934 | 0.8247 | 0.6894 | 0.7567 | 0.7440 | 0.7150 |
| 8 | 931 | 0.8321 | 0.7058 | 0.7578 | 0.7731 | 0.7912 |
| 9 | 949 | 0.8288 | 0.7300 | 0.7467 | 0.7656 | 0.7574 |
| 10 | 937 | 0.8238 | 0.7304 | 0.7867 | 0.7848 | 0.7801 |
| 11 | 923 | 0.8322 | 0.7439 | 0.7716 | 0.7864 | 0.7736 |
| 12 | 994 | 0.8358 | 0.7393 | 0.7970 | 0.8013 | 0.7899 |
| 13 | 992 | 0.8343 | 0.7119 | 0.7724 | 0.7723 | 0.7792 |
| 14 | 980 | 0.8294 | 0.7468 | 0.7837 | 0.7992 | 0.7760 |
| 15 | 948 | 0.8325 | 0.7344 | 0.7672 | 0.7774 | 0.7794 |
| 16 | 975 | 0.8322 | 0.7374 | 0.7609 | 0.7827 | 0.7847 |
| 17 | 925 | 0.8258 | 0.7293 | 0.7784 | 0.7851 | 0.7844 |
| 18 | 909 | 0.8297 | 0.6598 | 0.5888 | 0.6064 | 0.5998 |
| 19 | 918 | 0.8347 | 0.7301 | 0.7840 | 0.7870 | 0.7795 |

### A1.4 Sensitivity conditions (reported, never deciding)

| Condition | `eta_true` / assumed | Oracle | S0 | S1 | S2 | S3 | Criterion would pick | Usable per seed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| main | 1.0 / 1.0 | 0.8315 | 0.7274 | 0.7662 | 0.7712 | 0.7665 | S2 | 909 to 994 |
| `eta_true_0.5` | 0.5 / 0.5 | 0.8331 | 0.7971 | 0.8108 | 0.8110 | 0.8122 | S2 | 1259 to 1353 |
| `eta_true_1.5` | 1.5 / 1.5 | 0.8291 | 0.6628 | 0.7099 | 0.7115 | 0.7179 | S2 | 702 to 788 |
| `assumed_eta_minus_0.5` | 1.0 / 0.5 | 0.8315 | 0.7274 | 0.7567 | 0.7562 | 0.7655 | **S3** | 909 to 994 |
| `assumed_eta_plus_0.5` | 1.0 / 1.5 | 0.8315 | 0.7274 | 0.7719 | 0.7738 | 0.7765 | S2 | 909 to 994 |

| Condition | S1 - S0 | S2 - S0 | S3 - S0 | S1 - S2 | S3 - S2 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `eta_true_0.5` | +0.0138 [+0.0089, +0.0181] | +0.0139 [+0.0102, +0.0173] | +0.0151 [+0.0111, +0.0190] | -0.0002 [-0.0027, +0.0020] | +0.0012 [-0.0003, +0.0026] |
| `eta_true_1.5` | +0.0471 [+0.0348, +0.0583] | +0.0487 [+0.0355, +0.0609] | +0.0551 [+0.0411, +0.0676] | -0.0016 [-0.0107, +0.0063] | +0.0064 [-0.0011, +0.0133] |
| `assumed_eta_minus_0.5` | +0.0294 [+0.0243, +0.0341] | +0.0289 [+0.0193, +0.0354] | +0.0382 [+0.0324, +0.0436] | +0.0005 [-0.0046, +0.0066] | +0.0093 [+0.0046, +0.0152] |
| `assumed_eta_plus_0.5` | +0.0445 [+0.0380, +0.0501] | +0.0464 [+0.0392, +0.0529] | +0.0491 [+0.0411, +0.0569] | -0.0019 [-0.0063, +0.0026] | +0.0027 [-0.0015, +0.0069] |

`Oracle - S0`: +0.0360 [+0.0322, +0.0398] (`eta_true_0.5`), +0.1663 [+0.1604, +0.1726] (`eta_true_1.5`), as the main condition otherwise.

- All three IPS schemes are valid against S0 in every condition.
- **If `eta` were under-assumed by 0.5, the same rule would pick S3** (`S3 - S2` +0.0093 [+0.0046, +0.0152]). S3 also has the highest mean of S0 to S3 in all four sensitivity conditions, while it is below S2 in the main one. The choice of S2 therefore rests on the pre-registered rule applied to the pre-registered condition, not on a general superiority over S3. Changing it needs a new pre-registered experiment. P4-08 accepts a fitted `eta` within 0.10 of the truth, a much smaller error than the 0.5 tested.
- In this generator under-assuming `eta` cost S2 more than over-assuming it (means 0.7562, 0.7712, 0.7738 for assumed 0.5, 1.0, 1.5).
- Post hoc check, computed for this addendum and deciding nothing (rule re-applied with one seed left out): no single seed changes the pick in the main or the `assumed_eta_minus_0.5` condition; it turns to S3 without seed 6 or 16 (`eta_true_0.5`), without seed 4, 14 or 15 (`eta_true_1.5`) and without seed 9 (`assumed_eta_plus_0.5`).

### A1.5 Clip activity (floor 0.1)

| Condition | Positives clipped, all seeds (per-seed range) | Largest raw IPS weight | Largest normalised S2 weight | S2 effective sample size / queries (means) |
| :--- | :--- | :--- | :--- | :--- |
| main | 0 of 23,882 | 10.00 | 3.47 | 588 / 946 |
| `eta_true_0.5` | 0 of 39,022 | 3.16 | 1.71 | 1160 / 1295 |
| `eta_true_1.5` | 2,214 of 16,970 = 13.05 % (10.8 to 15.2 %) | 10.00 | 3.47 | 382 / 738 |
| `assumed_eta_minus_0.5` | 0 of 23,882 | 3.16 | 2.02 | 823 / 946 |
| `assumed_eta_plus_0.5` | 5,806 of 23,882 = 24.32 % (22.7 to 25.8 %) | 10.00 | 2.40 | 584 / 946 |

In the main condition the floor cannot act: with `eta` = 1 and 10 displayed ranks, `theta_10` equals the floor. **E-B26 therefore does not test the value of the floor.** No condition varied it.

### A1.6 Seed 18

Seed 18 is the only seed of the main condition on which the IPS schemes lose to S0: S1 -0.0710, S2 -0.0534, S3 -0.0600 (S0 0.6598, Oracle 0.8297). The ground-truth validation set of that seed shows the same sign (val NDCG@10 S0 0.6715, S2 0.6077; best iteration 3 and 32). With the same data and assumed `eta` 0.5, S2 is again below S0 (-0.0431); with assumed 1.5 the three schemes are within 0.009 of S0. `summary.txt` reports an identical replay of the seed. The cause was not investigated. Post hoc, without seed 18: `S2 - S0` +0.0489 [+0.0429, +0.0546], `S1 - S2` -0.0043 [-0.0089, +0.0004] (it then includes 0), `S3 - S2` -0.0046 [-0.0097, +0.0003]; the pick stays S2.

Consequence: IPS-weighted training can end below unweighted training on a particular draw. In the pipeline the alpha grid of D-8 has no 0, so alpha selection cannot reject the Tier 3 data altogether; the promotion gate of ADR-0013 is the protection.

### A1.7 Limits of this evidence

- **Entirely synthetic.** Six informative or noise columns, labels drawn from the generator, and a click model that is exactly the examination model the weights assume (known power law, no trust or cascade bias). It shows how LightGBM 4.7.0 lambdarank responds to the four weighting schemes under these assumptions. It says nothing about real relevance, real users or the shipped feature distributions.
- One profile's trainer settings, one config (`max_configs: 1`), no Tier 1 mixing, no NMS or MMR in the logged lists.
- 702 to 1353 usable train queries per seed; behaviour near the builder's minimum of 200 was not measured.
- The mean differences among S1, S2 and S3 are below 0.01 in every condition; the intervals come from 20 seeds and are not corrected for multiple comparisons.

### A1.8 Tier 3 builder rules (`ltr/_labels/tier3_*.py`): all eight accepted, now normative

They refine D-3, D-4, D-8 and D-9. Read from the code; the unit tests were not run for this addendum.

| # | Rule | Reason and consequence |
| :--- | :--- | :--- |
| 1 | A query whose seed or example episode is in a gate set or outside the `train` fold is excluded as a whole | The Tier 1 labeler gives a query the split of its seed episode, the query's features derive from that episode, and the leak check counts seed episodes, so such a query in a train row is a leak and mixing would refuse the set. Stricter than the candidate-level text of D-4. With 60 % of episodes in `train`, a simulator that picks seeds uniformly is expected to lose about 40 % of its queries (not measured), before displayed held-out candidates are dropped |
| 2 | Impressions after the cutoff are excluded, as events are | A later duplicate impression of a query would otherwise replace the item list, so a rebuild at the same cutoff could differ. The builder applies no cutoff to query records and feature rows (loaded by the caller): reproducibility also relies on append-only logs and server-generated unique query ids. The after-cutoff counters grow with the log |
| 3 | A missing feature row for any displayed item excludes the query; a candidate whose `rank_displayed` is set but which is not an impression item counts as a rank mismatch | D-4 lists a missing feature row as an unjoinable impression. The impression is built from the same final list that is passed to `finalize`, so a stray rank means the two logs disagree. Fails closed; lost feature rows (backlog B-37) cost whole queries and show in `queries_missing_features` |
| 4 | "Grades not all equal" is tested on the items left after candidate exclusions; ranks are never renumbered | LambdaMART needs a pair among the rows that train. The propensity belongs to the position the user saw (D-2). `w_q` and the self-normalisation use kept rows only |
| 5 | `training_set` is `None` when the status is `insufficient_feedback`; mixing raises | D-8: no candidate. The report still carries the counts |
| 6 | `select_alpha` compares `metrics["val"]["ndcg@10"]` of the trained model (gain `2^g - 1`, queries with all grades 0 skipped), Tier 1 val rows only; ties keep the smallest alpha | This is the trainer's reported NDCG of D-8. Early stopping and the config search keep LightGBM's own metric with `label_gain` (B-32) |
| 7 | Mixing refuses a Tier 1 set with an episode outside the fold of its split under the `tier3.yaml` split settings | Same split function as the Tier 1 labeler, and a unit test pins the settings to `labels.yaml`. Fails closed for frames built under other settings or with pools across splits |
| 8 | The click-model constants stay as code defaults of `ClickModel`, **not** in `tier3.yaml` | They are the D-9 definition of the simulated user, not a tunable of training or serving; D-3 does not list them among the `tier3.yaml` constants; the builder and mixing do not import them. Putting `eta_true` into a training config whose hash goes into candidate lineage would mix simulator truth with training settings. CLAUDE.md 9.1 "config over constants" does not require a move. Conditions below |

Conditions on later work:

- P4-08: write every `ClickModel` value, including `eta_true`, into the session manifest; operator-chosen run values (session counts, seeds, the `eta_true` of acceptance runs) come from the command line or a separate simulator config, never from `tier3.yaml`; pin every default (including `eta_true` = 1.0) in a test; changing a default needs an ADR addendum. Draw seed and example episodes from the `train` fold, or size the sessions for the loss of rule 1.
- P4-06: pass the corpora and episode ids of **every** registered gate set to `build_tier3_set`. Its `gate_corpora` and `gate_episode_ids` default to empty, so an omission is silent (D-4; ADR-0013 D-9.5).

### A1.9 Follow-ups

- [x] E-B26 run and appended (this addendum).
- [ ] Orchestrator: close B-26 and update the ADR registry line of PLAN.md.
- [ ] P4-06 and P4-08: the conditions of A1.8.
