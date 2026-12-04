# ADR-0009: Evaluation metrics and the G3 decision rule

- **Status:** accepted (2026-11-29, orchestrator; user-visible consequences in docs/plans/decisions.md D-028) [validity condition amended by ADR-0020 (2026-12-04): rule adr-0020-v1; the load-average rule remains as adr-0009-load]
- **Date:** 2026-11-29
- **Owner task:** P3-12 (written in P3-12a, before the ranking-eval harness and before any trained model is compared with the RRF baseline)

## Context

Gate G3 (CLAUDE.md section 7, Phase 3) says each profile must beat the unweighted RRF baseline on NDCG@10 and MRR on held-out episodes, on both the Tier 1 and the Tier 2 held-out sets (section 4.6, label-leakage guard), and meet the per-profile targets of section 1.3. Risk R-6 (Silver-label circularity) and PLAN D-025 (the RRF baseline is `IdentityReranker` followed by the same NMS/MMR post-processing) already constrain the design. Nothing yet fixes how "beats" is decided, how the targets are computed, or how Tier 2 is scored when only a sample of pairs is judged.

Every definition below is fixed **before** a model is compared with the baseline, so that none can drift towards a favourable result. A change to any definition after the first G3 evaluation is a new ADR that supersedes this one and is dated before the result it affects.

Facts that shape the decisions (details and commands in the evidence table):

- Tier 1 qrels are exact and total: positives are stored, absent means grade 0, the candidate pool of a query is its own split, and its seed episode is excluded (`configs/ltr/labels.yaml`). The held-out set is the TEST fold (5 folds, seed 0).
- Tier 2 is 150 hand-written EN/JA queries, 1,764 judged pairs by a local lenient 7B judge (65% of grades >= 3). The judged pairs were sampled from the RRF baseline's own candidates, and only 72% of the baseline top-10 is judged.
- A production pool (fuse N = 300) restricted to one fifth of the episodes is small (about 60 candidates before NMS), so metrics that depend on the pool size saturate (Recall@50).
- The corpus has no `divergence` episodes and every successful episode has stability >= 0.99, so some section 1.3 targets are met by construction by any model that learns `task_success`.

## Options considered

**Candidate universe (D1)**
1. Whole corpus, any split: leaks training episodes into the candidates. Rejected (CLAUDE.md 4.6, GroupKFold rule).
2. Widen the recall breadth until enough held-out candidates survive (the P3-06 pools used 1,000): different from what production serves, and the RRF baseline numbers would not be the ones users see.
3. **Production recall settings, then restrict to held-out episodes before reranking (chosen).**

**Relevance threshold for MRR (D3)**
1. Keep the trainer's `relevance_threshold: 2`: grade 2 means "same family but not the asked-for aspect" in three of four profiles (see the rules in `ltr/_labels/tier1_rules.py`), so MRR saturates near 1 for any ranker.
2. **Grade >= 3 (chosen).** Every profile still has several grade >= 3 positives per test query (evidence table).

**Recall@50 (D3)**
1. Pool-relative recall as in `ltr/_training/metrics.py`: with about 40 to 60 candidates left, the top-50 list is nearly the whole pool, so any order scores about the same. Kept for training monitoring only.
2. Segment-level recall over all positives of the split: positives per test query reach hundreds for three profiles, so 0.90 is unattainable with 50 slots, and NMS makes overlapping positives impossible to display together.
3. **Episode-level end-to-end recall with a capped denominator (chosen).**

**Tier 2 under partial judgments (D5)**
1. Unjudged = 0: biased against the model, because the judged set was drawn from the baseline's list. Rejected as the primary score; kept as a pessimistic bound.
2. Rerank only the judged pool: about 12 to 14 items per query, so NDCG@10 over a pool of that size is almost insensitive to order, and the list is not the one a user sees.
3. **Condensed list over the real displayed list, plus a coverage gate and a stage-B judging round (chosen).**

**Tier 2 decision strictness (D6)**
1. Require the 95% CI lower bound > 0 on Tier 2 for a pass (strict): per-profile Tier 2 has 13 to 30 independent clusters and a judge whose own signal CI includes 0 for two profiles, so a real improvement would often fail on noise.
2. Require nothing but a positive mean (lenient): a no-effect model passes about half of the time.
3. **Three-state verdict PASS / CONDITIONAL / FAIL, where Tier 2 with a positive mean but a CI containing 0 is CONDITIONAL and is put to the user (chosen).**

## Decision

### D1. Universe and the RRF baseline

1. **Corpus and sets.** Corpus and index `bench-medium`. Tier 1 evaluation queries = the `split == "test"` queries of the Tier 1 qrels of `configs/ltr/collect.yaml` (seed 42), run through the same call mapping as P3-16 (`ltr/_collect/calls.plan_call`) so that the evaluated stack is the collected stack. Tier 2 evaluation queries = `data/labels/tier2/queries/v1/queries.yaml` (150 queries), profile forced to the query's own profile. Held-out episodes = `episode_split(episode_id, n_folds=5, seed=0) == "test"` (read from `configs/ltr/labels.yaml`, never copied).
2. **Candidate pool per query** = the fused RRF top-N of the production orchestrator (`configs/search/profiles.yaml` as committed: `recall_k` 200, `fuse_top_n` 300, `rrf_constant` 60, the profile's own channels and weights), **minus** candidates outside the held-out episodes and, on Tier 1, minus the query's seed episode. The restriction is applied to the fused list **before** DTW, reranking and post-processing (MMR is list dependent, so dropping after MMR would leave holes; NMS is per episode, so it commutes with the filter). RRF scores and ranks are not recomputed after the filter.
3. **Identical candidate sets.** The baseline, the model and the masked model are scored on exactly the same filtered pool, and the harness asserts equal sets of `segment_id`.
4. **Post-processing and list length.** Every ranker's displayed list is `postprocess(pool, scores)` with the production NMS (`nms_iou_threshold` 0.3, `nms_interval` as configured for the profile) and the production MMR lambda of the profile (0.6 for `training_data_mining`, else off), cut at **top_k = 50**. Metrics at 10 use the first 10 of that list. NMS and MMR are the same for baseline and model; this is the D-025 baseline.
5. **RRF baseline** = `IdentityReranker`: order = fused RRF order (`rank_pre_postprocess` = RRF position, ties by `segment_id`), then step 4. Model order = LightGBM score (float64, descending); ties are broken by `rank_pre_postprocess`, then `segment_id` (the same stable rule as `ltr/_training/metrics.rank_order`).
6. **A third list, `rrf_nms_only`** (RRF order, NMS, no MMR), exists only as the "unranked" reference of the diversity target (D3, diversity).
7. **Empty pools.** A query whose filtered pool is empty is counted in `n_empty_pool` and is dropped from every paired comparison (the set is identical for all rankers, so the comparison stays fair). It is a pipeline failure, so it is reported per profile; if more than 10% of a profile's test queries are empty, the profile verdict is `not_evaluable`.
8. **Minimum sample.** A profile verdict needs at least 50 Tier 1 test queries with defined NDCG@10; below that the verdict is `not_evaluable` (underpowered), never PASS. At 200 queries per profile in `collect.yaml` the test fold holds about 40, so G3 needs `queries_per_profile >= 500` (about 100 test queries) or the Tier 1 eval set must be generated larger than the training set (see follow-ups).
9. **No leakage into the model under test.** The harness asserts that no evaluated Tier 1 query id and no episode of an evaluated candidate appears in the training manifest of the model (the trainer already asserts GroupKFold by episode).

### D2. Common conventions

- **DCG.** `DCG@k = sum_{i=1..min(k,|L|)} (2^g_i - 1) / log2(i + 1)` (exponential gain, `1/log2(rank+1)` discount, rank 1-based; this is the formula of `ndcg_query` in `ltr/_training/metrics.py`, whose zero-based `log2(i + 2)` is the same number).
- **Relevant** = grade >= **3** for MRR and Recall on both tiers. The trainer's `relevance_threshold: 2` stays as its training monitor; the harness reads its own value from the harness config. NDCG uses all grades.
- **Ranker-independent skipping.** A query is skipped for a metric only when the metric is undefined for the pool itself (no gain in the ideal, no relevant item in the pool). Baseline and model therefore always skip the same queries. Queries are never skipped because of what a ranker returned.
- **Macro averages** over queries; the paired unit of all tests is the query.

### D3. Metric definitions

**NDCG@10 (Tier 1).** `NDCG = DCG@10(L) / IDCG@10`, with `L` the displayed list and grades from the Tier 1 qrels (absent = 0, valid because every candidate is in the query's own split and is not the seed). `IDCG@10` is the DCG of the **feasible oracle list**: the pool ordered by (grade descending, RRF position ascending), then the same NMS (no MMR), top 10 (so overlapping near-duplicates that NMS would suppress do not inflate the ideal). Skipped when `IDCG = 0`. A value above 1 (possible in principle because greedy NMS is not optimal for the ideal) is clipped to 1 and counted in `n_clipped`; the expected count is 0.

**NDCG@10 (Tier 2).** Condensed list (Sakai): take `L`, delete the items without a judgment, keep the order, compute DCG@10. `IDCG@10` is built like the Tier 1 ideal but over the judged items of the pool only. Coverage columns and the pessimistic variant are in D5.

**MRR.** `RR = 1 / rank` of the first relevant item (grade >= 3) in `L` (Tier 2: in the condensed list), 0 when `L` has none; the query is skipped when the pool has no relevant item. On Tier 2 the saturation caused by a lenient judge is expected; `MRR@>=4` is reported as a diagnostic only.

**Recall@50 (Tier 1 only, episode level, end to end).** `R_q` = held-out episodes, other than the seed episode, that contain at least one segment with grade >= 3 for the query (known exactly from the qrels, independent of the pool). `Recall@50 = |{e in R_q : some segment of e in L[:50] has grade >= 3}| / min(50, |R_q|)`. Skipped when `R_q` is empty. It measures retrieval plus reranking together, so it is **not** part of the beats-RRF rule; it exists for the section 1.3 target. The denominator is capped at 50 because 50 slots cannot show more than 50 episodes; `|R_q|` is reported next to it. Tier 2 has no Recall@50 (only judged items are known; judged-only recall is saturated and meaningless). The trainer's pool-relative `recall@k` is unchanged and remains a training-time monitor.

**Diversity score (`training_data_mining`; ground-truth fields only, no vectors, no judge).** For two segments `a, b`, `d(a, b)` is the mean of 8 per-field distances, all in [0, 1]:

| Field (source) | Per-field distance |
| :--- | :--- |
| `robot_model`, `task_type`, `lighting_preset` (document params) | 0 if equal else 1 |
| object shape (`SegmentFacts.object_shape`), dominant phase (`SegmentFacts.phase`; none counts as its own value) | 0 if equal else 1 |
| `object_mass_kg` | `abs(ln m_a - ln m_b) / ln(1.5 / 0.05)` |
| `surface_friction` | `abs(f_a - f_b) / 1.3` |
| `disturbance_force_n` | `abs(x_a - x_b) / 15` |

The numeric spans are the domain-randomisation bounds of `configs/sim/dr/default.yaml` (mass 0.05 to 1.5 kg log scale, friction 0.2 to 1.5, disturbance 0 to 15 N), the same constants as the Tier 1 sim rule. `ctrl_mode` is excluded (a single value in the corpus). `diversity@10(q)` = mean `d` over the `C(n, 2)` pairs of `L[:10]`, `n = min(10, |L|)`; skipped when `n < 2` for either ranker. The MMR similarity (`search/postprocess.py`) reads mass, friction, robot, task, ctrl and the stored video and motion vectors; this metric deliberately adds shape, lighting, phase and disturbance and reads no vector, so MMR does not optimise the metric directly (the overlap on robot, task, mass and friction is acknowledged). The report also carries `div_random`, the mean `d` of 100,000 seeded random segment pairs of the held-out episodes, as the scale reference.

**Diversity gain** `= mean_q diversity(model) / mean_q diversity(rrf_nms_only) - 1` over the queries defined for both. "Unranked" in section 1.3 is read as plain RRF with the mandatory NMS and without MMR, because MMR is part of the profile's product (section 4.6); the gain against the D1 baseline (same MMR on both) is reported as well and isolates the reranker. The target (`>= +20%`) is **met** iff the point estimate is `>= 0.20` and the cluster-bootstrap 95% CI (D6) excludes 0. It is evaluated only for a model that passes the NDCG@10 and MRR rule on `training_data_mining`, so diversity cannot be bought with relevance. Measured on the Tier 1 test queries of the profile and, separately, on the 25 Tier 2 profile queries (ground-truth fields, so the weak judge does not matter).

**Corrupted-rollout rate (`training_data_mining`).** A displayed segment is **corrupted** iff its episode has `failure_mode == divergence` **or** `physics_stability_score < corrupt_stability_below` (0.8, read from `rules.training_data_mining` in `configs/ltr/labels.yaml`, never copied). Rate = `(corrupted segments in the displayed top-10) / (displayed segments)`, micro-pooled over the profile's queries, separately on Tier 1 test queries and the 25 Tier 2 queries. The target (0%) is **met** iff the corrupted count is exactly 0 on both. Also reported: baseline rate, `queries_with_any_corrupted`, and the diagnostic `unsuccessful_rate` (`task_success == false`; a failed but physically valid rollout is not corrupted). The threshold is the grade-0 rule of the Tier 1 labels (an intended overlap: this is a safety floor, not a skill measure), and because every successful episode has stability >= 0.99 the target is met by construction by any model that learns `task_success`; it guards against regression.

**Parameter error (`sim_config_match`).** For a Tier 1 test query with numeric targets (mass and/or friction; at least one always exists) and a displayed segment `s`: `d_s = max` over the present targets of `abs(ln(m_s / m*)) / ln(1.5 / 0.05)` and `abs(f_s - f*) / 1.3` (the Tier 1 normalised distance; the spans come from `rules.sim_config_match` of `labels.yaml`), set to 1.0 when a targeted robot, task or ctrl differs or a value is missing, and capped at 1.0. `PE(q)` = mean `d_s` over `L[:10]`. Reported: macro `PE`, `share_within_tol` per displayed segment, and the physical errors (median relative mass error, median absolute friction error). **Tolerance `tau = 0.10`**: every targeted parameter within 10% of its DR span, i.e. mass within a factor `exp(0.10 * 3.4012) = 1.405` and friction within +-0.13, which is the `band3` boundary (grade >= 3, "near") of the label rules. The target is **met** iff macro `PE <= tau` on the Tier 1 test queries. The oracle value `PE_oracle` (the feasible oracle list ordered by `d`) is reported; if `PE_oracle > tau` the target is declared `unattainable_on_corpus` instead of failed. On Tier 2 the check is the `in_range_rate`: the share of displayed top-10 segments whose parameters fall inside the hand-written `intended.ranges` (reported, not gating).

**Latency (all profiles).** Timed quantity: `SearchResponse.timings.total_ms` of one `SearchOrchestrator.search` call with production settings (`top_k` 20, not the evaluation `top_k` 50), the real LTR reranker with its asynchronous feature logging, the router, the query-vector embedding, recall legs, RRF, hydration, DTW (episode cache **prewarmed**, per D-026), rerank and post-processing; the HTTP layer is excluded (reported as not measured). The stage columns of `SearchTimings` are reported next to the total, plus the same measurement with `IdentityReranker` so the cost added by LTR is visible. Query set per profile: the profile's Tier 1 test queries plus its Tier 2 queries. Protocol: one unmeasured warm-up pass over the whole set, then `max(2, ceil(100 / n_queries))` measured passes (at least 100 samples per profile), strictly sequential, one caller thread, `ROBOSEARCH_WORKERS` unchanged from production, machine otherwise idle (heavy lock held). p95 = `np.percentile(x, 95, method="higher")`. The harness records `os.getloadavg()` before and after, the chip and the OS; a run with a 1-minute load average above 2 at the start is stamped `latency_valid: false` and cannot close the latency item. DTW budget: p95 of `dtw_ms` over the `sensor_anomaly_debug` queries that run DTW with at least 200 candidates, warm cache (the cold-read number is reported next to it, D-026). Targets: `scene_discovery` p95 < 300 ms, `sensor_anomaly_debug` p95 < 800 ms, `sim_config_match` p95 < 150 ms, DTW < 250 ms; `training_data_mining` has no target and is reported.

[validity condition amended by ADR-0020 (2026-12-04): rule adr-0020-v1; the load-average rule remains as adr-0009-load]

### D4. Per-profile absolute targets (secondary checks, section 1.3)

They are checks on the final model, never part of the beats-RRF rule, and each is measured on one stated set:

| Profile | Target | Measured on | Definition |
| :--- | :--- | :--- | :--- |
| `scene_discovery` | NDCG@10 >= 0.80 | Tier 1 test queries (the only set with a known ideal); Tier 2 value reported beside it | D3 NDCG@10 |
| `scene_discovery` | p95 < 300 ms | latency set | D3 latency |
| `sensor_anomaly_debug` | Recall@50 >= 0.90 | Tier 1 test queries | D3 episode recall |
| `sensor_anomaly_debug` | MRR >= 0.75 | Tier 1 test queries (grade >= 3) | D3 MRR |
| `sensor_anomaly_debug` | p95 < 800 ms (with DTW) | latency set | D3 latency |
| `training_data_mining` | diversity gain >= +20% | Tier 1 test queries; Tier 2 25 queries beside it | D3 diversity gain vs `rrf_nms_only` |
| `training_data_mining` | corrupted 0% | Tier 1 test queries and Tier 2 25 queries, both | D3 corrupted rate |
| `sim_config_match` | `PE <= 0.10` | Tier 1 test queries | D3 parameter error |
| `sim_config_match` | p95 < 150 ms | latency set | D3 latency |

Each target is reported with the masked-model value (D6) next to the full-model value, because the Tier 1 targets of profiles with direct exposures are partly definitional (leakage report).

### D5. Tier 2 protocol under partial coverage

1. **Pools are the harness' own pools.** Tier 2 lists come from the D1 pipeline (production recall, held-out restriction, forced profile), not from the breadth-1000 pools of P3-06. The old judgments stay valid because the judge cache is keyed by `(query_hash, segment_id)` and the identity of the judge partition.
2. **Stage B before any Tier 2 verdict.** After the models exist, the union of the displayed top-10 of every compared ranker (RRF baseline, model, masked model) is judged with the same judge partition (same model, revision, prompt version and options hash; the harness refuses a qrels set that mixes partitions). Judging the baseline's overlap is free (cache).
3. **Coverage columns** per profile and ranker: `top10_coverage` = judged items among `L[:10]` / `min(10, |L|)` (mean over queries), `share_queries_full` (coverage = 1), and `n_judged_in_pool`. A Tier 2 verdict is computed only if the mean `top10_coverage` is `>= 0.95` for **each** ranker in the profile; otherwise it is `provisional` (numbers reported, verdict withheld). The stage-A baseline coverage was 0.717, so no Tier 2 verdict is possible before stage B.
4. **Scoring.** Primary: condensed list (D3). Sensitivity (reported only when coverage < 1): `unjudged = 0`. Neither score ever reads the judge strata (top, mid, hard_negative), which exist only to sample pairs, and never the hand-written `intended` gates, which define hard negatives only.
5. **Breakdowns** (descriptive, no decision): per profile, per language (en, ja; JA grades are lower than EN, so the language is never pooled for a verdict without the split beside it), per Tier 1 query kind (event, waveform, event_waveform for the anomaly profile; params, text for `sim_config_match`).
6. **Empty-pool queries** (`sa-en-16`, `sa-ja-16`: no held-out candidate after the restriction) have no judged item, so NDCG and MRR are undefined; they are dropped identically for all rankers and listed under `dropped_queries` with the reason. They are not hidden: `n_empty_pool` is part of the report (D1.7).
7. **Judge sanity precheck** (reported per profile, taken from the stage-A strata): the paired per-query difference of the mean judged grade of `top` and `hard_negative`. If its 95% CI includes 0 the profile is annotated `judge_non_discriminative` (scene_discovery and training_data_mining in stage A). The annotation does not change the decision rule; it tells the reader how much weight the Tier 2 column carries.
8. **`training_data_mining`.** The judge shows no ordering signal there (stage A: top minus mid -0.07, CI [-0.253, 0.09]), so its Tier 2 NDCG and MRR are reported and decided by the same rule and annotated `judge_non_discriminative`. The profile's quality evidence that does not depend on the judge is the ground-truth pair of D3 (diversity gain, corrupted rate) on the 25 Tier 2 queries and on Tier 1.

### D6. The G3 decision rule

**Paired deltas.** For profile `p`, tier `t` and metric `m` in {NDCG@10, MRR}: `delta_q = m(model, q) - m(RRF, q)` over the queries defined for both (the same set, D2).

**Cluster bootstrap.** Queries are not independent: several Tier 1 queries of a profile share a seed episode (bench-small test fold: 56 queries fall into 40 (profile, seed episode) clusters; 27 clusters have one query, 10 have two, 3 have three), and each Tier 2 query has an EN or JA twin of the same intent (74 twin pairs and 2 singletons). The resampling unit is therefore the cluster: **Tier 1 = seed episode id** (within the profile), **Tier 2 = twin pair** (the query id with the `-en-`/`-ja-` token removed). Procedure: draw `n_clusters` cluster indices with replacement, take the mean of `delta_q` over all queries of the drawn clusters (ratio estimator, consistent with the full-data mean), repeat **B = 10,000** times, CI = percentiles **2.5 and 97.5** of the B means (95%, two-sided). Random source: `np.random.default_rng([0, tier, profile_idx, metric_idx])` with `tier` in {1, 2}, `profile_idx` the position in the `RankingProfile` declaration order, `metric_idx` 0 for NDCG@10 and 1 for MRR. The same resampling is used for the diversity gain (ratio of two means, resampled jointly).

**Per-tier outcomes of a profile.**
- `T1_strict`: for **both** metrics, mean delta > 0 **and** CI lower bound > 0.
- `T2_positive`: for both metrics, mean delta > 0. `T2_strong`: additionally CI lower bound > 0 for both. `T2_weak`: `T2_positive` and not `T2_strong`.
- `rule_relearning` flag: the masked model (all features except the leakage ablation mask of `ltr/_labels/leakage.ablation_feature_mask(profile)`, same trainer config, seed and thread count) is evaluated on the Tier 1 test queries with the same definitions; the flag is raised iff its mean delta vs RRF is `<= 0` for NDCG@10 or for MRR. A profile with an empty mask has the flag `not_applicable`. A flagged profile has its Tier 1 win attributed to features that carry the label rule, and the leakage report must explain it at review (RV-3).

**Verdict per profile.**

| Condition | Verdict |
| :--- | :--- |
| not `T1_strict`, or not `T2_positive` | **FAIL** |
| `T1_strict` and `T2_strong` and flag not raised | **PASS** |
| `T1_strict` and `T2_positive` and (`T2_weak` or flag raised) | **CONDITIONAL** |
| minimum sample, empty-pool share or Tier 2 coverage condition of D1 / D5 unmet | **not_evaluable** (no verdict) |

**What a CONDITIONAL means.** A Tier 2 CI that includes 0 is expected with this judge (lenient, JA lower than EN, 13 to 30 clusters per profile), and it cannot be read as "no improvement". The profile is reported as **"passes with weak Tier 2 evidence"** and the orchestrator must tell the user, in Japanese, the exact deltas and CIs; the G3 checklist item "each profile beats RRF, Tier 1 and Tier 2" is ticked only for PASS, or for CONDITIONAL profiles that the user explicitly accepts. A `T2_weak` mean delta > 0 is not a statistical pass: a model with no effect has a positive mean about half of the time. That is why the Tier 1 requirement (exact labels, CI lower bound > 0, both metrics) is strict and Tier 2 serves as the independent leakage check that can veto (FAIL when the mean is not positive), not as a second significance test. G3 as a whole passes iff all four profiles are PASS or user-accepted CONDITIONAL.

**Multiple comparisons.** The G3 claim is a conjunction (every profile, both metrics, both tiers must hold), i.e. an intersection-union test: a false overall pass requires every component to be falsely passed, so each 95% CI is used uncorrected and no Bonferroni correction is applied. With 4 profiles x 2 metrics x 2 tiers the report lists 16 paired comparisons; per-language, per-kind and target results are descriptive and are never used to rescue a failed comparison. The cost of the conjunction is power, which is why the minimum sample of D1.8 exists.

**Frozen.** The rule, the thresholds (relevance 3, tau 0.10, 0.8 stability, 0.95 coverage, 50 queries, B, seed) and the metric code are fixed by this ADR and pinned by a unit test of the harness against the values in its config; thresholds are never tuned after a model has been scored.

### D7. Determinism and reporting

1. **Fixed inputs, recorded by hash in the report:** the sorted Tier 1 test query ids with the Tier 1 manifest sha256 and `config_sha256`; `queries.yaml` sha256 (`8a4530259ab1b8b6e7a7322ff3be835eb75506883592be87b881504f1beac0b2` for v1) and the Tier 2 qrels version files; the index manifest and corpus fingerprint; `configs/search/*.yaml` and `configs/ltr/*.yaml` sha256; the model sidecars (`config_sha256`, feature-spec hash); this ADR number.
2. **Query vectors are persisted.** The first run embeds every evaluation query on `device=cpu` and writes the keyed vectors under the run directory with their sha256; the baseline and every model of a run use the stored vectors, and reruns replay them. This removes embedder device nondeterminism from the baseline.
3. **Bit-for-bit baseline.** With the same inputs and the stored vectors, two runs must produce identical per-query metric values (compared as float64 reprs), identical displayed `segment_id` lists, identical `n_*` counts and identical bootstrap endpoints (seeded, D6). The report's `quality_digest` (sha256 of the canonical JSON of its `quality` and `decisions` sections) must be equal across the runs. Latency, `generated_at`, host and load-average fields are outside the digest.
4. **Files.** `data/reports/p3-eval/<run-id>/report.json` (authoritative), `report.md` (rendered from the JSON only, no extra computation), the displayed lists as `lists.parquet` (`tier, query_id, ranker, rank, segment_id, score, grade`), and the query-vector cache. Nothing outside `data/reports/p3-eval/` is written.
5. **`report.json` schema `robosearch-eval-report-v1`:**

```text
schema, adr: "0009", run_id, generated_at, host{chip, os, load_avg_start, load_avg_end}
inputs{tier1{version, manifest_sha256, config_sha256, n_test_queries_by_profile},
       tier2{queries_sha256, qrels_files{name: sha256}, judge_partition_id},
       index{name, manifest_sha256, corpus_fingerprint}, configs{name: sha256},
       models{profile: {sha256, feature_spec_hash, trainer_config_sha256, masked_sha256|null}},
       query_vectors_sha256}
settings{relevance_threshold, ndcg_k, recall_k, top_k_eval, bootstrap{B, seed_prefix, ci}, tau,
         corrupt_stability_below, min_queries, min_coverage, max_empty_pool_share}
quality{<profile>{
   n{tier1_test, tier1_defined_ndcg, tier2, tier2_defined, empty_pool, clipped},
   tier1{rrf{ndcg@10, mrr, recall_episode@50, ...}, model{...}, masked{...}|null,
         delta{<metric>{mean, ci95, n_queries, n_clusters}}},
   tier2{rrf{...}, model{...}, delta{...}, coverage{rrf, model}, by_lang{en, ja},
         pessimistic_unjudged_zero{...}, judge_precheck{diff, ci95, annotation}},
   targets{<name>{value, threshold, set, status: met|not_met|unattainable_on_corpus|not_evaluable}},
   diversity{div_model, div_rrf_nms_only, div_rrf, div_random, gain_vs_unranked{value, ci95},
             gain_vs_baseline{value, ci95}},                       # mining only
   corrupted{tier1{rate, count, baseline_rate, queries_with_any}, tier2{...}}, # mining only
   param_error{pe, pe_oracle, share_within_tol, median_rel_mass_err, median_abs_friction_err,
               in_range_rate_tier2},                                # sim_config_match only
   dropped_queries[{id, tier, reason}]}}
decisions{<profile>{t1_strict, t2_positive, t2_strong, rule_relearning, verdict, reasons[]}, g3}
latency{<profile>{n_samples, p50, p95, stages_p95{plan, vectors, recall, fusion, hydrate, dtw,
        rerank, postprocess}, identity_rerank_p95, dtw_p95_ms, latency_valid, target_ms}}
quality_digest
```

## Consequences

- The ranking-eval harness (next task, dev-ltr) is implemented from this ADR with a harness config (`configs/ltr/eval.yaml`, owned by dev-ltr) whose values equal the ones above; a unit test asserts the equality. `ltr/_training/metrics.py` stays as the trainer's monitor (pool-relative recall, relevance threshold 2, pool ideal); the harness shares its DCG formula and tie rule but has its own ideal (feasible oracle), threshold and recall, and the difference is documented in the harness docstring.
- The harness needs, from other owners: a way to run the orchestrator on production settings with a post-fusion candidate filter (no change to a Protocol is implied; the filter lives in the harness' call of the existing hydrate, rerank and postprocess steps, or in the `ltr/_collect` call mapping), the displayed list with `top_k = 50`, and `SearchTimings` per stage. If one of these needs a change in `search/`, it is raised as a separate task to dev-search.
- The G3 evidence needs stage B (judging the top-10 union of the compared rankers) after P3-14 produces the first models; P3-06b already has that scope. No Tier 2 verdict exists before it.
- G3 needs a Tier 1 test set of at least 50 (recommended 100) queries per profile on bench-medium; `collect.yaml` currently yields about 40. This is a follow-up for the orchestrator, not a change made here.
- A masked-model training run per profile with a non-empty ablation mask is added to P3-14; `ablation_feature_mask` is the single source of the masks.
- Coupling rules (CLAUDE.md 9.2): no schema or feature changes; `docs/benchmarks.md` receives the latency and ranking tables from the report at G3.

## Measurements / evidence

Counts and facts available before any model exists. Inline scripts only read the named files (read-only). Reference machine: Apple M5 Max, 128 GB, macOS 27 (CLAUDE.md 2.1).

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| Tier 1 qrels, bench-small | queries, positives, segments, test-fold size | 360 queries, 127,442 positives, 4,438 segments; episodes per split train 117, val 44, test 39; `exclude_seed_episode` true, `pool_scope` split | `cat data/labels/tier1/bench-small/g2-s42-c251d80c1-f1191f478/manifest.json` | 2026-11-29 |
| Tier 1 test queries per profile (bench-small) | count | scene_discovery 10, sensor_anomaly_debug 18, sim_config_match 19, training_data_mining 9 (of 100 / 100 / 100 / 60 queries) | inline python over `.../g2-s42-c251d80c1-f1191f478/queries.jsonl` (group by profile, split) | 2026-11-29 |
| Seed-episode clustering (bench-small test fold) | test queries per (profile, seed episode) | 27 seeds with 1 query, 10 with 2, 3 with 3 (56 queries, 40 clusters) | same script | 2026-11-29 |
| Relevance threshold (bench-small test fold) | median positives per test query, grade >= 2 / grade >= 3 | anomaly 18 / 5, sim_config 33 / 19, scene 52.5 / 10, mining 193 / 158 | inline python over `qrels.parquet` and `queries.jsonl` joined on `query_id`, test split | 2026-11-29 |
| Pool size (Tier 2 pools, bench-medium, breadth 1000) | held-out candidates per query, 150 queries | median 96.5, mean 93.7, min 0, max 221; in the first 300 displayed (post-NMS) ranks: median 61, min 0, max 117 | inline python over `data/reports/p3-06/pools.json` | 2026-11-29 |
| Pool size, production (expectation) | held-out share of the fused top 300 | test fold = 400 of 2,000 episodes = 20%, i.e. about 60 candidates before NMS; fewer after NMS (the 61 above is an upper bound) | arithmetic from the Tier 1 split (`n_folds` 5) | 2026-11-29 |
| Tier 2 qrels v1 | judged pairs, failures, grades | 1,764 pairs, 0 failed; grades 0/1/2/3/4 = 244/87/280/835/318; share >= 3 = 0.654, mean 2.508; strata top 888, mid 592, hard_negative 284 | `cat data/labels/tier2/qrels/v1/manifest.json` | 2026-11-29 |
| Tier 2 queries | count, language, twins | 150 queries (en 74, ja 76); 74 EN/JA twin pairs and 2 singletons by id | `cat data/labels/tier2/queries/v1/manifest.json`; inline python over `queries.yaml` (id with `-en-`/`-ja-` removed) | 2026-11-29 |
| Tier 2 coverage of the baseline | top-10 judged share; usable queries; hard-negative queries | mean 0.717, min 0.6, 19.6% of queries fully covered; 148 usable (empty held-out pool: sa-en-16, sa-ja-16); hard negatives for 74 queries | `data/reports/p3-06/full_run_results.json` keys `top10_coverage`, `queries_empty_heldout_pool`, `strata_means` | 2026-11-28 |
| Judge signal (gate vs grade) | mean grade, satisfying vs violating | 2.847 vs 2.038 (all pairs); scene 2.986 vs 2.395, anomaly 2.984 vs 1.944, sim 2.705 vs 2.005, mining 2.34 vs 1.419 | same file, key `gate_vs_grade` | 2026-11-28 |
| Judge ordering precheck (top minus hard_negative, paired) | mean and 95% CI | all 0.287 [0.084, 0.491] (n 74); scene 0.25 [-0.078, 0.567] (n 30); anomaly 0.47 [0.129, 0.871] (n 11); sim 0.449 [0.106, 0.81] (n 18); mining 0.033 [-0.511, 0.606] (n 15); mining top minus mid -0.07 [-0.253, 0.09] (n 25) | same file, key `strata_means` | 2026-11-28 |
| Judge language gap | mean top-stratum grade | en 2.977, ja 2.331 | same file, key `strata_means` / `lang=en`, `lang=ja` | 2026-11-28 |
| Corpus corruption facts, bench-medium | episodes, stability < 0.8, divergence, successes, min stability of successes | 2,000; 94; 0; 1,060; 0.990915 | inline duckdb over `data/lake/catalog/episodes.parquet` where `run_id = 'bench-medium'` | 2026-11-29 |
| Trainer defaults | gain, relevance, eval cut-offs | `ndcg_gain` exponential, `relevance_threshold` 2, `eval_at` [5, 10], `recall_at` [10, 50] (pool-relative) | `configs/ltr/trainer.yaml` | 2026-11-29 |
| Parameter tolerance basis | DR spans, label bands | mass 0.05 to 1.5 (log span 3.4012), friction 0.2 to 1.5 (span 1.3), disturbance 0 to 15 N; bands 0.05 / 0.10 / 0.20 / 0.35; `exp(0.10 * 3.4012)` = 1.405 | `configs/sim/dr/default.yaml`, `configs/ltr/labels.yaml` | 2026-11-29 |
| DTW budget basis | 200 candidates with a warm episode cache | 41 ms median with 8 workers (cold Zarr reads 577 to 956 ms) | PLAN decision D-026 (`docs/plans/decisions.md`) | 2026-11-28 |
| Worked NDCG example (D3) | NDCG@10 of the list below | 16.1254 / 33.8567 = 0.4763 | arithmetic, see the example | 2026-11-29 |

## Worked examples

**NDCG@10, Tier 1.** Displayed grades at ranks 1 to 10: `[3, 0, 4, 2, 0, 0, 1, 0, 0, 0]`, gains `2^g - 1` = `[7, 0, 15, 3, 0, 0, 1, 0, 0, 0]`, discounts `1/log2(i+1)` = `[1, 0.6309, 0.5, 0.4307, 0.3869, 0.3562, 0.3333, 0.3155, 0.3010, 0.2891]`. `DCG@10 = 7 + 15 * 0.5 + 3 * 0.4307 + 1 * 0.3333 = 16.1254`. The feasible oracle list (after NMS) has grades `[4, 4, 3, 3, 2, 2, 1, 1, 0, 0]`, `IDCG@10 = 15 + 15 * 0.6309 + 7 * 0.5 + 7 * 0.4307 + 3 * 0.3869 + 3 * 0.3562 + 0.3333 + 0.3155 = 33.8567`. `NDCG@10 = 16.1254 / 33.8567 = 0.4763`.

**Cluster bootstrap.** Six queries with paired deltas `[+0.10, +0.05, -0.02, +0.08, +0.12, +0.03]` in clusters A = {q1, q2}, B = {q3}, C = {q4}, D = {q5, q6}. Point estimate = 0.36 / 6 = 0.06. One resample draws the four clusters with replacement, for example `[D, A, D, C]`: the queries are q5, q6, q1, q2, q5, q6, q4, the deltas sum to 0.53 over 7 queries, so that resample's mean is 0.0757. Repeating this 10,000 times with the seeded generator and taking the 2.5th and 97.5th percentiles of the 10,000 means gives the 95% CI; the pass test is `mean > 0 and CI_lo > 0`.

## Follow-ups

- [ ] P3-12 (dev-ltr): implement the harness and `configs/ltr/eval.yaml` from this ADR, with a unit test that pins every setting of the ADR; a golden test on a tiny fixture (the two worked examples above) for the metric and bootstrap code.
- [ ] Orchestrator: raise the number of Tier 1 test queries on bench-medium to at least 50 per profile (recommended 100): `queries_per_profile >= 500` in `configs/ltr/collect.yaml` for the G3 run, or a separate eval-only Tier 1 set generated from test-fold seeds.
- [ ] P3-06b / stage B: judge the union of the displayed top-10 of baseline, model and masked model with the same judge partition; target mean `top10_coverage >= 0.95` per ranker.
- [ ] P3-14: train the masked ablation model per profile with a non-empty mask.
- [ ] After the first harness run: review whether `tau = 0.10` is attainable (`PE_oracle`) and whether the Recall@50 target is attainable; the answer is reported as `unattainable_on_corpus`, never by changing the definition silently.
- [ ] Orchestrator, at acceptance: set the registry status of ADR-0009 to accepted (the registry title cell still carries the placeholder title and no link).

## Related

- Tasks: P3-12, P3-12a, P3-06b, P3-14, P3-16, G3 checklist
- Spec sections: CLAUDE.md 1.3, 4.6, 7 (Phase 3 gate), 8 (invariant 6), 9.2
- Risks and decisions: R-6, R-10; PLAN D-025, D-026, D-027
- Other ADRs: 0001 (Reranker injection), 0010 (candidate and log contract), 0006 (motion embedder); ADR-0008 (IPW propensity) is independent

## Addendum A1 (2026-11-29, orchestrator; written after the baseline-only harness run and BEFORE any model was scored against RRF)

The baseline-only run (`data/reports/p3-eval/p3-eval-cf0b384d7e54`) showed that `sim_config_match` has 21 of 190 Tier 1 test queries (11.05%) with an empty held-out pool, above the 10% limit of D1.7, so the profile would be `not_evaluable` whatever the model does. All 21 are `params` queries whose 200 fused hits contain no test-fold episode. Cause (backlog B-27, not a model property): the `param_only` leg cuts k=200 among thousands of tied scores in `segment_id` order, so which episodes survive is arbitrary but identical for every ranker.

Decision: `max_empty_pool_share` is raised from 0.10 to 0.15 (`configs/ltr/eval.yaml`). Reasoning: an empty pool is identical for the baseline, the model and the masked model by construction (it is a property of recall plus the held-out filter, not of a ranker), so it cannot bias a paired comparison; it only restricts the claim to the queries that have a held-out candidate, and the binding protection stays the minimum sample of 50 evaluable test queries. The report keeps `n_empty_pool` and the share, and the user-facing G3 summary must state that the `sim_config_match` result covers only the queries with a non-empty held-out pool (89%). Every other rule of this ADR is unchanged. This is a post-hoc change of a threshold after seeing the baseline pool statistics (not any model result); the Phase 3 report discloses it.

---

D6 and D4 are revised for the shipping decision by ADR-0012; definitions D1-D3, D5, D7 unchanged.
