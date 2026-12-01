# Phase 4, second iteration: why gate G4 failed, and what can be done

Status (2026-12-01): the root-cause analysis (`P4-12`) is done. The design (`P4-13`) waits for the user's decisions in section 5. Nothing was changed in code, configuration, models or the gate ledger. G4 is still FAIL (D-041) and all four profiles serve RRF.

## 1. How to read this

- **Source.** A subagent analysed bench-medium train and validation (val) data and the stored reports of the closed gate set. Scripts and raw output are in `data/reports/p4-12/` (local only, gitignored). The 3,112 files of the models, gate reports, G3 reports and labels hashed before the run were unchanged after it.
- **Checked** marks a number the orchestrator re-computed from the stored gate lists or read again in the raw output. Other numbers are as the subagent reported them.
- **Limits.** val is also the early-stopping fold, so it shows mechanisms, not unbiased effect sizes. The stored gate reports, lists and query texts of the closed set were read for diagnosis (allowed by D-048), and extra statistics were computed on the stored ranks. No model or ranking was newly scored on it. Every option below was formulated after seeing gate results: anything adopted must be fixed in advance and judged only on a new fresh set.

## 2. `training_data_mining`: the `rule_relearning` flag is correct

The candidate beats RRF, but its masked twin (trained without the quality features) loses to RRF on Tier 1 MRR, so the candidate's gain is attributed to the label rule.

| Finding | Evidence |
| :--- | :--- |
| The twin's loss is at rank 1 | relevant at rank 1: twin 192, RRF 250, full candidate 290 of 300 queries; 107 of the twin's 108 misses are grade 2 (checked) |
| The full model's gain hardly depends on the query | val: a model with static and presence features only gains NDCG@10 +0.140 and MRR +0.266 over RRF, against +0.144 and +0.277 for the served model (checked) |
| The twin is nearly degenerate and unstable | candidate twin has 6 trees; its top score is tied in 201 of 211 val queries; over retraining seeds the mean pairwise rank-1 agreement is 0.52 (Tier 1 only) and 0.40 (mixed) (checked) |
| The RRF baseline is weak at rank 1 in Japanese | val MRR: Japanese RRF 0.541 against 0.720 for random scores; English RRF 0.857 against 0.864 (checked). The Japanese rank-1 hit is an APPROACH segment in 59 of 89 queries, mostly from the dense text leg alone |
| The sign of the twin's delta depends on the baseline | the served twin's own MRR is stable (0.882, 0.882, 0.891 on G3 test, val, gate); RRF's MRR is what moved |
| Not causes | Tier 3 mixing, MMR, a mask or training bug (the twins reproduce byte for byte) |

**Conclusion.** The relevance rule for mining (family match, no anomaly, contact or core phase) is largely expressed by item properties. The non-rule inputs give no stable rank-1 advantage over RRF. A model or feature tweak that removes the flag without changing the labels or the rule is unlikely to be honest. A "core phase" feature would carry the label rule itself.

## 3. `sensor_anomaly_debug`: Tier 2 harm

Gate: candidate Tier 2 NDCG@10 -0.051 [-0.100, +0.003], served -0.059 [-0.106, -0.011].

| Finding | Evidence |
| :--- | :--- |
| Training does not cover the Tier 2 kind of query | 97 of 523 training queries carry query text, and none has text without an event query; 25 of the 50 gate Tier 2 queries have no event query (checked) |
| Query-independent features dominate reordering for text queries | about 59% (served) and 66% (candidate) of the within-query contribution spread, on a val feature counterfactual |
| Event features matter for event queries | removing them on 58 val event queries drops the served model from +0.137 / +0.145 to +0.066 / +0.022 (NDCG@10 / MRR delta) |
| `has_video_emb` is a proxy for the failure mode and is not in the leakage findings | rendered share on bench-medium: none 4%, slip 9%, drop 16%, collision 26%, timeout 100% (checked) |
| Whether the harm is real is **unknown** | sign tests p is about 0.09 to 0.11; the same served model showed +0.0003 NDCG@10 on the G3 Tier 2 pool; power is low (47 queries) |

No serving defect was found (zero DTW features are by design for text-only queries); Tier 2 feature rows are not stored, so serving parity there was not checked.

## 4. Negative controls and a weakness of the gate

- On val, mining RRF is below random ordering at rank 1: random scores give MRR +0.084 over RRF in 20 of 20 seeds (checked). A label-shuffled model can therefore "beat" RRF.
- The bootstrap covers query sampling, not training randomness. Over 60 label-shuffle seeds, the 95% interval of the delta excluded 0 in 29 seeds, for each of NDCG@10 and MRR (checked from the summary).
- **2 of the 60 noise models passed Tier 1 strict on val. Both were stopped only by `rule_relearning`** (checked). Tier 2 was not evaluated for them. Loosening that flag would open a demonstrated hole.
- Why the mining control's gate Tier 1 delta (+0.045) exceeds every val draw (maximum +0.023) is unknown. Its Tier 2 MRR delta is probably noise (sign test p about 0.12).

## 5. Options and the decisions needed

| # | Option | Kind | Effect and cost |
| :--- | :--- | :--- | :--- |
| 1 | Mining: keep it on the quality filter plus RRF and take it out of the scope of G4 | gate scope: user decision, ADR addendum | honest end of the mining LTR line; 0% corrupted rollouts already comes from the filter |
| 2 | Mining: define new relevance labels that item properties cannot decide | label rule: user decision | large; no guarantee of passing; risk of tuning labels until it passes |
| 3 | Improve the Japanese rank-1 weakness of RRF | changes the comparator: fix before the new set | the only option that changes what users see today; effect untested; re-collect (about 10 min) and retrain |
| 4 | Anomaly: add training queries that are descriptive text without an event query, written without access to the gate queries; drop or constrain query-independent features | query set: user decision; features: normal development | effect unknown (a cheap proxy was inconclusive; dropping static features lowered val NDCG@10 from +0.187 to +0.152) |
| 5 | Require a candidate to also beat random ordering and a label-shuffled null | stricter gate: user decision, ADR addendum | closes the 2-in-60 hole; minutes, more judge calls if applied to Tier 2 |
| 6 | Report-only diagnostics beside every retrain and look (random ranker, null seeds, per-language deltas, tie share, tree count) | normal development | no verdict change |
| 7 | More Tier 2 anomaly queries for power (about 100 for 80% power on a -0.05 NDCG@10 harm, estimate) | long job: user approval | about 30 to 55 min of local judging per 100 queries, plus a new 600-episode set |

Not recommended, because they would pass the gate without improving ranking: judging mining's twin on NDCG@10 only, or serving RRF for text-only anomaly requests (every Tier 2 query is text-only, so the harm guard would pass with nothing measured).

**Orchestrator's recommendation:** 1, then 3, 4, 5 and 6, fixed in one ADR before the new fresh set is built; 7 when its run time is approved. Even then a G4 pass is not guaranteed, and G4 cannot be declared passed while G3 is open (D-039).
