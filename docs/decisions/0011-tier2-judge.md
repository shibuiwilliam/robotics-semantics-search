# ADR-0011: Tier 2 judge (local Qwen2.5-7B-Instruct-4bit, prompt v2s, partitioned cache)

- **Status:** accepted
- **Date:** 2026-11-29
- **Owner task:** P3-05 (judge hook), P3-06 (labeling); documented in P3-24

## Context

CLAUDE.md section 4.6 requires Tier 2 (Silver+) labels from a multimodal or large judge, and gate G3 (section 7, Phase 3) requires every profile to beat the RRF baseline on a held-out Tier 2 set as well as on Tier 1 (label-leakage guard, risk R-6, PLAN D-008). Section 2.2 allows the `api` tier for the judge (allowlist) behind the budget guard, or a local large model.

At the start of Phase 3 no API route was usable (PLAN D-025): `.env` had no API key and `configs/api_prices.yaml` had no prices, so the budget guard could not price a call. The only local judge ever measured was the 3B model of the Phase 2 caption bake-off, and it was unusable for faithfulness checks (ADR-0004 decision 5, PLAN D-021: Cohen kappa 0.07 against manual labels, 72 % of 200 Qwen captions declared contradictory). The judge choice was therefore a user decision (question Q-6, `docs/plans/risks.md`), asked before P3-06; the answer on 2026-11-28 was a local 7B-class model (Qwen2.5-7B-Instruct-4bit on MLX, about 4.3 GB download approved, the `judge` pin in `configs/providers.yaml` approved, no API).

This ADR records that decision, the prompt that was chosen by an A/B, the measured behaviour of the judge, the cache layout and the limits of what Tier 2 can show. It is written before the final G3 report so that the report can cite it (RV-3 review A: "no ADR for the judge pin").

## Options considered

1. **API judge (Gemini or OpenAI, allowlisted in section 2.2).** Independent model family, probably the best agreement with human graders. Needs an API key, a price table for the guard, `ROBOSEARCH_ALLOW_API=1` and the user's approval above $1 / 1,000 calls (section 11); none of these existed. Not chosen; not measured (no key, so no number is claimed for it).
2. **Larger local model than 7B (download above 4 GB).** Better expected agreement, unmeasured here; heavier per call on the laptop and a larger download that needs approval. Not chosen; no candidate was run.
3. **The weak local 3B (Qwen2.5-3B-Instruct-4bit, already on disk).** No download. Rejected on evidence: kappa 0.07 as a direct judge and 0.30 as a claim extractor in the P2-S3 caption check (ADR-0004), a different task from relevance grading, but the only measurement of that model and a bad one.
4. **Local 7B judge, 4-bit MLX (chosen by the user, Q-6).** About 4.0 GB downloaded, 0.5 to 0.6 s per call on the reference machine, deterministic enough to cache, zero API cost, offline. Known weaknesses are measured below (lenient, weaker on Japanese queries, weak ordering signal for two profiles).

**Prompt variants (P3-06f1).** `v2` (P3-05f1 rubric, one-sentence rationale), `v2s` (v2 content, English rationale of at most 10 words), and the strict-checklist family `v3a` (checklist with hard grade caps), `v3b` (+ worked examples), `v3c` (verdict-first rationale), `v3d` (+ field map), `v3e` (fixed rationale template). All variants see the same information; they differ only in instructions (`src/robosearch/ltr/_labels/judge_prompt.py`, `PromptVariant`).

## Decision

- **Model.** `judge` in `configs/providers.yaml` is `tier: local`, `provider: mlx_local`, `model: mlx-community/Qwen2.5-7B-Instruct-4bit`, `revision: c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed`, `extra: {max_new_tokens: 160}`. Only the Tier 2 labeler uses it; it never embeds index content (invariant 11 is unaffected). The `api` tier was not used and `ROBOSEARCH_ALLOW_API` was never set.
- **Prompt.** Variant **v2s**, `PROMPT_VERSION = tier2-judge-v2s` (`DEFAULT_VARIANT` in `judge_prompt.py`, `prompt.variant: v2s` in `configs/ltr/judge.yaml`). The prompt travels in the new optional `JudgeRequest.prompt` field (contract added in P3-05f1, described in the 2026-11-28 update of ADR-0004), not through `candidate_caption`: task statement, the query verbatim, a deterministic factual rendering of the segment (`render_segment`: segment interval and phase, robot, task, control mode, outcome, failure mode, stability score, parameters, entities, ordered physics events, sensor statistics, the English template caption), five grade anchors 0 to 4 (`GRADE_ANCHORS`) and a strict JSON answer format. Rationale: at most 10 English words. No keyframes (`include_keyframes: false`) and no Japanese caption (`include_caption_ja: false`). Retries: `max_retries: 2`, a pair that exhausts them is stored as `failed` and never given a made-up grade.
- **Why v2s and not a stricter prompt.** The A/B (below) found no variant better than v2 beyond noise; v2s keeps the v2 content and fixes only the rationale (shorter, English, faster). The stricter v3 family shifted grades up (v3d mean grade 2.90 against 2.27) without a gain that is distinguishable from noise.
- **Cache.** Judgments are cached by `(query_hash, segment_id)` inside a **partition** of the judge identity (provider, model, revision, prompt version, prompt options hash): `data/labels/tier2/<partition>/judgments.jsonl` (+ `partition.json`). A different model, revision, prompt variant or prompt option starts a new partition and can never mix with old labels. The partition of this ADR is `mlx-community-Qwen2.5-7B-Instruct-4bit__c26a38f6a37d0a51__tier2-judge-v2s__aff82cd2__8cdc0dc01f` (options hash `aff82cd2`). Qrels are read-only views over one partition: `data/labels/tier2/qrels/v1` (stage A, 1,764 pairs), `v2` (+ stage B, 3,559), `v3` (+ stage C, 4,136), each with a `manifest.json` of file sha256 values and the judge identity. The ranking-eval harness refuses a qrels set that mixes partitions (ADR-0009 D5).
- **Independence statement (normative for any report that cites Tier 2).** Tier 2 is independent of Tier 1 and of the ranker in **labels and queries**: its 150 queries (74 EN, 76 JA; 148 with a non-empty held-out pool) were hand-written by the evaluator, not produced by the Tier 1 query generator; its grades come from a language model reading the query and the segment text, not from any feature value or Tier 1 rule; the "intended gates" stored with each query only define hard negatives and are never shown to the judge. It is **not independent in information**: the judge sees the same ground-truth facts the Tier 1 rules read (outcome, failure mode, parameters, events, sensor statistics) plus the template caption that the lexical and text-vector channels index. It never sees video (text-only), and Tier 2 sensor-anomaly queries are text-only too (no waveform or example query), so it cannot assess DTW matching. A model that exploits the caption or the physics facts can therefore win on both tiers without being better for a human.
- **What would change this decision.** An API judge or a larger local model is a new decision: it needs the user's approval (API budget and key, or a download above 2 GB), a new ADR or an addendum with a measured agreement against the current labels on overlapping pairs, and it starts a new cache partition (old labels are not reused or edited). A change of prompt variant or options also starts a new partition. Re-grading the final comparison with another judge would be the right way to test whether the lenient 7B hides ranker differences.

## Consequences

- **Provider rule (CLAUDE.md section 9.2).** A model, revision and pin were added to `configs/providers.yaml`; the judge is not an index embedder, so no manifest, no re-index and no schema bump follow (invariant 12 is unaffected). The pin is mirrored in `tests/unit/test_settings.py` and `tests/unit/providers/test_factory.py`.
- **Cost and offline.** Zero API cost, zero usage tokens in the ledger, no network at label time (`usage_in_tokens` and `usage_out_tokens` are 0 in `data/reports/p3-06/logs/full_analyze_stdout.log`). Labeling needs the heavy lock (it loads weights) and about 17 to 19 minutes per 1,800 pairs.
- **Tier 2 is a leakage check with limited power, not a second significance test.** Per ADR-0009 D6, a Tier 2 CI that contains 0 is expected and gives CONDITIONAL, not FAIL. The judge's weak signal on two profiles is why ADR-0009 D5 item 7 annotates `judge_non_discriminative`.
- **The lenient judge compresses differences.** 65.8 % of all grades are 3 or 4, so the RRF baseline already scores 0.80 to 0.83 NDCG@10 on Tier 2 (PLAN D-030); gains on Tier 2 are hard to show.
- **Japanese queries are graded lower than English ones** (mean 2.23 against 2.80 in stage A). Reports split Tier 2 by language (ADR-0009 `by_lang`); a ranker that is better at Japanese retrieval is judged by a judge that is itself weaker on Japanese.
- **The prompt text is part of the label identity.** Editing `judge_prompt.py` instructions without a new variant name and a bumped `PROMPT_VERSION` would silently reuse stale labels; the docstring of `PROMPT_VERSION` states the rule and `tests/unit/ltr/test_judge_prompt.py` covers the prompt rendering.
- **Known unmeasured detail.** The answer format appears twice in the local request (rubric and the provider's JSON-schema suffix, log entry of 2026-11-28 for P3-05f1). The A/B does not isolate its effect; no failure was observed (0 failed of 4,136).

## Measurements / evidence

Reference machine: Apple M5 Max, 128 GB, macOS 27 (CLAUDE.md section 2.1). All numbers copied from the files named; the judge is the pinned 7B above unless a row says otherwise. Scripts live in `data/reports/p3-06/scripts/` (labeling) and `data/reports/p3-06/ab/` (A/B); `*_run.py` scripts run under `uv run python scripts/heavy_lock.py -- ...`, `*_analyze.py` and `stage_b_finalize.py` are light. Exact command-line arguments were not recorded in the logs: the script name and its default invocation are given. Dates are the local (JST) dates of the plan log; the `timestamp` fields inside `judgments.jsonl` are UTC (stage A ran 14:35Z to 14:53Z on 2026-11-28, stages B and C together span 16:03Z to 17:42Z on 2026-11-28).

| Option | Metric | Value | Command / file | Date |
| :--- | :--- | :--- | :--- | :--- |
| Weak 3B judge | kappa vs manual labels (direct judge; claim extractor) | 0.07 (precision 0.17, n = 30); 0.30 (precision 0.31, n = 25 usable) | ADR-0004 evidence rows, `data/reports/p2-s3/judge_check.py`, `judge_check2.py` | 2026-11-28 |
| 7B, prompt v2 (smoke, 40 pairs) | s per call (median); valid JSON; quadratic kappa vs derived Tier 1 grades (n = 25 comparable) | 0.97; 40 of 40; 0.37 (exact 0.20, within one 0.64) | `data/reports/p3-06/scripts/judge_smoke.py`, `smoke_analysis.json` | 2026-11-28 |
| A/B, 478 pairs (143 queries, 43 % gate-satisfying) | gate AUC (grade vs intended gates; bootstrap SE 0.034 each) | v2 0.688, v2s 0.673, v3a 0.719, v3d 0.719 | `python data/reports/p3-06/ab/ab_analyze.py P v2 v2s v3a v3d`; `ab/analysis_P.txt`, `analysis_P.json` | 2026-11-28 |
| A/B, 478 pairs | paired AUC difference vs v2 (SE; P(difference > 0)) | v2s -0.015 (0.012; 0.10), v3a +0.032 (0.029; 0.86), v3d +0.031 (0.029; 0.87) | same | 2026-11-28 |
| A/B, S1 only (240 pairs, seven variants) | gate AUC | v2 0.695, v2s 0.680, v3a 0.719, v3b 0.577, v3c 0.702, v3d 0.729, v3e 0.692 | `ab/analysis_S1.txt` (S2: 238 pairs, `ab/analysis_S2.txt`) | 2026-11-28 |
| A/B, 478 pairs | mean grade; share of grades >= 3 | v2 2.27, 0.51; v2s 2.29, 0.58; v3a 2.54, 0.44; v3d 2.90, 0.67 | `ab/analysis_P.txt` | 2026-11-28 |
| A/B, 478 pairs | rationale words mean; rationales > 10 words; CJK rationales | v2 17.8, 413, 68 (14.2 %); v2s 4.1, 0, 8 (1.7 %) | `ab/analysis_P.txt` | 2026-11-28 |
| A/B, 478 pairs | s per call; output tokens per call | v2 0.871, 37.1; v2s 0.629, 17.6 | `ab/analysis_P.txt` | 2026-11-28 |
| A/B, 478 pairs | quadratic kappa v2 vs v2s | 0.915 | `ab/analysis_P.txt` | 2026-11-28 |
| A/B, 478 pairs, v2s | gate AUC by profile (scene / anomaly / sim / mining) | 0.62 / 0.72 / 0.71 / 0.66 | `ab/analysis_P.txt` | 2026-11-28 |
| Stage A labeling (v2s) | pairs; ok; failed; attempts; wall; s per call | 1,764; 1,764; 0; all 1; 1,043.2 s; 0.59 | `python data/reports/p3-06/scripts/full_label_run.py` (heavy lock); `logs/full_analyze_stdout.log` | 2026-11-28 |
| Stage B labeling (v2s) | pairs; failed; wall; s per call | 1,795; 0; 1,132.1 s; 0.63 | `python data/reports/p3-06/scripts/stage_b_run.py`; `data/labels/tier2/qrels/v3/manifest.json` (`stage_a.stage_b_prior`) | 2026-11-29 |
| Stage C labeling (v2s) | pairs; failed; wall; s per call | 577; 0; 311.9 s; 0.54 | `data/labels/tier2/qrels/v3/manifest.json` (`stage_b`, run `p3-eval-9b6f2c490c86`) | 2026-11-29 |
| Partition total | judgments; status ok; distinct queries; grades 0/1/2/3/4 | 4,136; 4,136; 148; 487/200/727/1,918/804 | `data/labels/tier2/<partition>/judgments.jsonl` (counted with a short Python read) | 2026-11-29 |
| Leniency | share of grades >= 3 | 0.654 (stage A, n = 1,764); 0.658 (all 4,136) | `logs/full_analyze_stdout.log`; judgments file | 2026-11-29 |
| Gate validity, stage A | mean grade, intended gates satisfied vs violated (share >= 3) | 2.847 vs 2.038 (0.77 vs 0.49) | `full_run_results.json` key `gate_vs_grade` | 2026-11-28 |
| Gate validity by profile | mean grade satisfied vs violated | scene 2.986 vs 2.395; anomaly 2.984 vs 1.944; sim 2.705 vs 2.005; mining 2.34 vs 1.419 | same | 2026-11-28 |
| Stratum ordering, stage A | paired difference of mean grade [95 % CI] | top - mid +0.143 [0.049, 0.239]; top - hard_negative +0.287 [0.084, 0.491]; mid - hard_negative +0.096 [-0.061, 0.250] | `full_run_results.json` key `strata_means` | 2026-11-28 |
| Language | mean grade, share >= 3 (stage A) | EN 2.798, 0.733 (n = 863); JA 2.23, 0.577 (n = 901) | `logs/full_analyze_stdout.log` | 2026-11-28 |
| Coverage of the baseline top-10, stage A | mean; min | 0.717; 0.60 (2 queries `sa-en-16`, `sa-ja-16` have empty held-out pools) | `full_run_results.json` key `top10_coverage` | 2026-11-28 |
| Judge precheck in the final harness run (top - hard_negative, [95 % CI]) | scene / anomaly / sim / mining | 0.250 [-0.087, 0.592] `judge_non_discriminative`; 0.470 [0.182, 0.833]; 0.449 [0.005, 0.949]; 0.033 [-0.557, 0.628] `judge_non_discriminative` | `data/reports/p3-eval/p3-eval-a56a100d9d42/report.json` (`quality.<profile>.tier2.judge_precheck`) | 2026-11-29 |
| Tier 2 sets in the final run | queries per profile (n tier2) and judged-set coverage | scene 60, anomaly 40, sim 25, mining 25; coverage 1.0 for all rankers | same report; `docs/plans/log-phase-3.md` (P3-21 entry) | 2026-11-29 |

## Follow-ups

- [ ] If the user wants a stronger Tier 2 verdict: re-grade the final comparison pairs with a larger local judge or the API tier (needs approval; new partition; measure agreement with this partition on the overlapping pairs first).
- [ ] The Phase 3 gate report quotes the independence statement above verbatim (D-032 caveat list).
- [ ] Optional: isolate the effect of the duplicated answer-format text on the 7B judge (not measured).

## Related

- Tasks: P3-05, P3-05f1, P3-06, P3-06b, P3-06f1, P3-12, P3-21, P3-24
- Spec sections: CLAUDE.md 2.2 (API allowlist, local tier), 4.6 (labels, leakage guard), 7 (Phase 3 gate), 9.2 (provider rule)
- Decisions: PLAN D-021, D-025, D-030, D-032; user question Q-6
- Other ADRs: ADR-0004 (weak 3B judge, `JudgeRequest.prompt` update), ADR-0009 (Tier 2 protocol, `judge_non_discriminative`)
