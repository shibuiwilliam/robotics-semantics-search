# ADR-0005: Router LLM (rules-only router for Phase 2; LLM fallback optional and parked)

- **Status:** accepted
- **Date:** 2026-11-28
- **Owner task:** P2-S4

## Context

CLAUDE.md section 3.2 (read path, step 1) and section 4.5 make the query router rules first: numeric bounds, event and causal phrases, the JA to EN glossary. A local LLM is asked only for what the rules cannot parse, and its output is always validated against `ParsedSearchPlan`; invalid output falls back to the rule plan or the safe default plan. The finished rule router (task P2-12, `search/query_router.py`) exposes this as the optional `fallback` hook of `QueryRouter` (`Callable[[str], ParsedSearchPlan | None]`). The hook is called only when the rules extracted no filter, boost or event query, the query has at least 8 characters (`fallback_min_chars`) and at least 2 words the rules did not explain (`fallback_min_residue_tokens`, both in `configs/search/router.yaml`). Any exception from the hook is caught and noted (`fallback_failed`).

The plan's acceptance for task P2-S4 was: schema validity of at least 98 % and p95 latency below 1.5 s for the chosen model, or a documented rules-only decision. Risk: the LLM adds latency, memory and hallucinated filters for little gain.

The bake-off (task P2-S4, evaluator; raw outputs, prompts, scripts and per-query results under `data/reports/p2-s4/`, gitignored and regenerable with the commands in its `README.md`) compared the rules alone with two local candidates behind the real hook, on two query sets:

- **Hard set**: 119 new queries (52 JA, 59 EN, 8 mixed; 11 categories) written to be difficult for the rules, with expected plans fixed by conventions C1 to C8 (`conventions.md`). The file `hard_set.yaml` was frozen **before any model or router ran on it** (sha256 `7e1f686957769804c8f88dfdb7eb005df8d4c5f7ccfeba43e46a3282c1fef63d`, recorded in `hard_set.sha256` and re-checked while writing this ADR). A seeded, per-category alternating split gives a 60-query dev half (used for all prompt tuning) and a **59-query held-out half**.
- **Gold set**: `configs/search/gold_queries.yaml`, 132 of its 145 queries (the 13 `invalid` queries are screened by the router before the hook can run, so no LLM can see them).

Metric: `exact_core` = hard filters (value level), soft boosts (if specified) and event tokens with their order all match. Paired comparisons are exact binomial (McNemar). Models run through the `mlx_local` provider, greedy decoding, offline, under `scripts/heavy_lock.py` with `ROBOSEARCH_WORKERS=2`. No API tier was used. The orchestrator decision text is D-023 in `docs/plans/decisions.md`; this ADR records it with its evidence. Every number below was checked against `results/rules_baseline.json`, `results/final/summary.json` and `results/final/tables.md`.

## Options considered

1. **Rules-only for Phase 2; the `fallback` hook stays as the extension point, nothing is plugged in; `router_llm` stays `mock`.** Zero added latency or memory, zero model-induced hallucination. Rules solve 60 of 119 hard queries and 132 of 132 gold queries.
2. **`mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b403126fc14f14cfc99bb4cfa72ecbc129ea677` as the fallback** (flat-slot prompt `slots_v4` or `compact_v2`). Meets the plan's thresholds, shows no end-to-end gain.
3. **`mlx-community/Qwen2.5-3B-Instruct-4bit@4f83f8f146fdf28b512a06562b671d7af4fab457` as the fallback** (`slots_v4` plus a deterministic grounding guard). The only configuration with a positive effect, not statistically significant, and it misses both thresholds.
4. **Not measured:** a 7B-class 4-bit model (needs a download of about 4.3 GB, not approved), models served by Ollama (`ollama serve` was not running; the `ollama` provider stays supported and is tested against a fake server only), prompt-prefix KV caching, and the API-tier `router_llm_fallback` (not allowed for subagents; CLAUDE.md section 2.2 allowlist applies).

## Decision

**Option 1: a rules-only router for Phase 2.**

- `router_llm` stays `mock` in `configs/providers.yaml`; no `router_llm_fallback` row is added. No file under `configs/` changes.
- The optional `fallback` hook of `QueryRouter` stays as the only LLM extension point. The hook exists and is tested; nothing is injected into it by L6.
- The original task P2-13 ("schema validity of at least 98 % with the chosen model") is **dropped**, because there is no chosen model.
- An optional LLM fallback is **parked** (backlog B-17). If it is ever built, it follows the adapter contract in the appendix and ships OFF by default.

Rationale. The acceptance thresholds are necessary, not sufficient:

- The only candidate that meets them (1.5B) gives no end-to-end gain (exact-core 62 with `compact_v2` and 58 with `slots_v4` against 60 of 119 for the rules; held-out 34 against 34).
- The candidate with a measurable gain (3B, 65 of 119) is not significant (paired p = 0.23), misses both thresholds (validity 90.4 %, per-call p95 2.29 s) and roughly doubles the rate of queries with a hallucinated filter or event (19 of 119 with the guard, against 10 of 119 for the rules), at about 2 GB of resident model memory.
- The hook as designed is reached by only 27 of 119 hard queries and by 0 of 132 gold queries, and covers 20 of the 59 queries the rules fail. Even a trigger that knew exactly which queries the rules fail could gain at most +20 of 119 (oracle bound, 3B with the guard).
- Every gain is an upper bound for real traffic (caveats below), so the gain does not justify a model in the serving path, its memory, and its failure modes.

## Consequences

- **P2-13 is dropped; P2-13r replaces it.** P2-13r improves the deterministic rules for the failure classes the bake-off found (spelled-out and fractional numbers, per-second units, negated comparators, numeric `in`, ordinal event chains, typos, "X or Y control", a paraphrase lexicon) and houses the 119-query hard set as a regression set outside `data/reports/`. Of the 59 rule failures the categories are: paraphrase 19, units 14, order 9, typo 6, long 5, disjunction 3, negation 2, enum 1 (`results/rules_failures.md`; recomputed from `rules_baseline.json`). The hand estimate of 25 to 30 of the 59 that deterministic rules can fix is **an estimate, not measured**; paraphrases are the residue that only glossary growth or an LLM can cover. The hard set may be used to guide rule changes only with the dev half; the held-out half is the regression check (otherwise it stops being held out).
- **Where an LLM was better, and the cheaper fix.** Paraphrased events (category `paraphrase`, rules 4 of 23, rules plus the 3B hook 10 of 23) and profile choice (47 of 51 for the 3B hook with the guard in the offline policy run, 46 of 51 in the real hook run, against 39 of 51 for the rules). Profile cues are cheaper to fix in `configs/search/router.yaml` than to call a model for.
- **No coupling rule of CLAUDE.md section 9.2 is triggered.** No change to `configs/providers.yaml` (the provider rule does not apply: no model, revision or dimension changes, no re-index), to `schemas/`, to `FEATURE_SPEC` or to the index manifest. Invariants 8, 11 and 13 are untouched. The API tier is not involved.
- **Router behaviour is deterministic and offline** in Phase 2, so JA and EN routing in the Phase 2 gate does not depend on cached model weights.
- **If B-17 is picked up** the router needs a small change first (`QueryRouter._try_fallback` must accept a structure-only merge, see the appendix); that is owned by dev-search, not by this ADR.
- **Re-open this decision only if** (a) the user approves a bake-off of a 7B-class model (about 4.3 GB) or an Ollama-served model, (b) the provider gains prompt-prefix caching (see the note under Follow-ups), or (c) Phase 4 query logs show a material share of queries that reach the hook and fail.

## Evidence weaknesses (read before relying on the numbers)

1. **The hard set was authored by one author, with the explicit aim of defeating the rules.** The rules solve 50.4 % of it and 100 % of gold; every gain an LLM shows on it is an upper bound for real use. How common such queries are in real traffic is unknown.
2. **The gold set was authored together with the rules** (they score 132 of 132 by construction), so it is not independent evidence for the rules. It is used only to measure what an LLM would break.
3. **The expectations are one author's judgement** under stated conventions. Errata left in the frozen set: `en-p10` ("the grip failed ...") is ambiguous (a model that adds `task_success=false` is penalised); `ja-p01` and `en-p01` accept two readings.
4. **The prompts were written by the same author**, and the conventions in the prompt mirror the expectations. The held-out half tests generalisation to unseen phrasings, not independent expectations. The prompt variants `compact_v3` and `slots_v4` were written after reading dev results (dev half only).
5. **Only 59 held-out queries** (Wilson intervals of about 12 percentage points or wider); most paired differences are within noise and are reported with exact p.
6. **Latency was measured under machine load 8 to 20 on 18 cores** (other agents were running; the heavy lock excludes only other heavy jobs), so the latencies are probably pessimistic by an unknown margin. Memory is per process, one model per process.
7. **Ollama, a 7B-class model, prefix caching and the API tier were not measured.**

## Measurements / evidence

Reference machine: Apple M5 Max, macOS 27; mlx 0.32.5, mlx-lm 0.32.2, transformers 5.24.1; models cached, `HF_HUB_OFFLINE=1`; greedy decoding, `max_new_tokens = 320`, provider corrective retries `max_retries = 2`, `timeout_sec = 30` per attempt (to bound the experiment only). Hard set 119 queries (dev 60, held-out 59), gold 132, 251 queries per candidate for validity and latency. Full tables, Wilson intervals and per-category results: `data/reports/p2-s4/README.md` and `results/final/tables.md`. "Real hook" = rules router plus the proposed adapter (`run_llm.LlmFallback`, with the grounding guard) through `QueryRouter`'s `fallback`; "offline policy" = the same stored LLM outputs replayed under a trigger policy.

Reproduce (repo root; the model runs hold the heavy lock):

```bash
uv run --no-sync python data/reports/p2-s4/rules_baseline.py
bash data/reports/p2-s4/run_stage.sh p2-s4-1.5b-final final_1.5b --model 1.5b --variants compact_v2,slots_v4 --sets hard,gold --tag final --e2e compact_v2 --micro 20
bash data/reports/p2-s4/run_stage.sh p2-s4-1.5b-final-e2e-v4 final_1.5b_e2e_v4 --model 1.5b --variants slots_v4 --sets gold --tag final --e2e slots_v4
bash data/reports/p2-s4/run_stage.sh p2-s4-3b-final final_3b --model 3b --variants slots_v4 --sets hard,gold --tag final --e2e slots_v4 --micro 20
uv run --no-sync python data/reports/p2-s4/analyze.py --tag final --final 1.5b:compact_v2,1.5b:slots_v4,3b:slots_v4
```

### Acceptance: schema validity and latency (hard + gold = 251 queries)

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| 1.5B `slots_v4` | valid after retries (hard test half / gold / all) | 59/59 / 129/132 / 248/251 (98.8 %) | `run_stage.sh ... final_1.5b` (above) | 2026-11-28 |
| 1.5B `slots_v4` | LLM-call p50 / p95 / max (retries included); first-attempt p95 | 0.35 / 0.55 / 2.11 s; 0.48 s | same | 2026-11-28 |
| 1.5B `compact_v2` | valid after retries (hard test half / gold / all) | 58/59 / 130/132 / 247/251 (98.4 %) | same | 2026-11-28 |
| 1.5B `compact_v2` | LLM-call p50 / p95 / max; first-attempt p95 | 0.49 / 0.91 / 6.20 s; 0.87 s | same | 2026-11-28 |
| 3B `slots_v4` | valid after retries (hard test half / gold / all) | 53/59 / 122/132 / 227/251 (90.4 %) | `run_stage.sh ... final_3b` (above) | 2026-11-28 |
| 3B `slots_v4` | LLM-call p50 / p95 / max; first-attempt p95 | 0.72 / 2.29 / 5.54 s; 0.91 s | same | 2026-11-28 |
| 1.5B / 3B | RSS after load; MLX peak; load time; cold first call | 1249 / 2076 MB; 1556 / 2551 MB; 5.0 / 5.4 s; 0.30 / 1.28 s (1.5B `compact_v2` row; `slots_v4` cold call 0.54 s) | `meta_*.json` in `results/final/` | 2026-11-28 |

Against the plan's acceptance (validity at least 98 %, p95 below 1.5 s): 1.5B passes with both prompts; 3B fails both.

### Rules baseline and the hook

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| rules-only | exact_core hard (all / held-out half) / gold | 60/119 (50.4 %) / 34/59 (57.6 %) / 132/132 | `uv run --no-sync python data/reports/p2-s4/rules_baseline.py` | 2026-11-28 |
| rules-only | queries that reach the hook: hard / gold | 27/119 (22.7 %) / 0/132 | same | 2026-11-28 |
| rules-only | of the 59 rule failures, how many reach the hook; rule-solved queries that reach it | 20 of 59; 7 of 60 (no-structure queries for which "no structure" is the expected plan) | same | 2026-11-28 |
| rules-only | hard queries with a hallucinated filter or event | 10/119 (held-out half 4/59) | same | 2026-11-28 |

### End to end through the real hook (hard set)

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| 1.5B `compact_v2` | exact_core rules to rules+hook; paired | 60 to 62 of 119; fixed 8 / broken 6, p = 0.791; held-out 34 to 34 | `analyze.py --tag final --final ...` | 2026-11-28 |
| 1.5B `slots_v4` | exact_core rules to rules+hook; paired | 60 to 58 of 119; fixed 4 / broken 6, p = 0.754; held-out 34 to 34 | same | 2026-11-28 |
| 3B `slots_v4` | exact_core rules to rules+hook; paired | 60 to 65 of 119; fixed 8 / broken 3, p = 0.227; held-out 34 to 37 of 59 (fixed 4 / broken 1, p = 0.375) | same | 2026-11-28 |
| all three | gold exact_core with the hook | 132/132 (hook reached by 0 queries) | same | 2026-11-28 |
| 1.5B `compact_v2` / `slots_v4` / 3B | hook-called routing latency p50 / p95 / max (27 calls) | 0.44 / 0.76 / 1.17 s; 0.45 / 1.01 / 1.09 s; 0.71 / 0.96 / 2.17 s | same | 2026-11-28 |
| 3B `slots_v4` | hard queries with a hallucinated filter or event: offline hook policy with guard / real hook run / rules | 19/119 / 20/119 / 10/119 | same | 2026-11-28 |
| 3B `slots_v4` | offline hook policy with guard: profile accuracy, event-token F1, against rules | 47/51, 0.815 against 39/51, 0.746 (real hook run: 46/51, 0.810) | same | 2026-11-28 |
| 3B `slots_v4` | paraphrase category, exact_core rules to rules+hook | 4 to 10 of 23 (1.5B: 8 with `compact_v2`, 7 with `slots_v4`; profile category 6 to 2 for `compact_v2`, 6 to 4 for 3B) | same | 2026-11-28 |

### Trigger policies and the oracle bound (offline, with guard)

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| 3B `slots_v4` | hook (27 calls): exact_core; paired | 66/119; fixed 8 / broken 2, p = 0.109 | same | 2026-11-28 |
| 3B `slots_v4` | rules left at least 2 unexplained words (60 calls) | 66/119 (ties the hook with 2.2 times the calls; mean added 443 ms against 191 ms per query) | same | 2026-11-28 |
| 3B `slots_v4` | at least 1 word (87 calls) / union at least 1 word (87 calls) | 63/119 / 61/119 | same | 2026-11-28 |
| 3B `slots_v4` | LLM always (replace): hard; gold | 51/119 (fixed 20 / broken 29, p = 0.253); 95/132 (broken 37) | same | 2026-11-28 |
| 3B `slots_v4` | oracle: LLM plus guard solves of the rule-unsolved / rule-solved queries | 20 of 59 / 29 of 60 (a trigger that knew the failures gains at most +20) | same | 2026-11-28 |
| 1.5B (both prompts) | every wider trigger, hard exact_core (rules 60) | `compact_v2`: 48 to 57 (always: 27); `slots_v4`: 42 to 52 (always: 21); none beats rules or its own hook | same | 2026-11-28 |
| 1.5B `compact_v2` | structure-only merge against LLM-text replacement: expected English words found in `lexical_query` | 26/26 against 18/26 (exact_core unchanged at 62) | same | 2026-11-28 |

### LLM-only plan quality on the held-out half and gold (invalid output counts as an empty plan; guard = grounding guard)

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| rules | exact_core held-out half / gold | 34/59 / 132/132 | `analyze.py` (above) | 2026-11-28 |
| 1.5B `compact_v2` / `slots_v4` | exact_core held-out half, without / with guard | 9/59 / 12/59; 6/59 / 11/59 | same | 2026-11-28 |
| 3B `slots_v4` | exact_core held-out half, without / with guard | 9/59 / 27/59 | same | 2026-11-28 |
| 1.5B `compact_v2` / `slots_v4` / 3B | exact_core on gold with guard | 63/132 / 49/132 / 89/132 | same | 2026-11-28 |

## Follow-ups

- [ ] P2-13r (dev-search): improve the deterministic rules and add the hard set (`hard_set.yaml`, with its dev and held-out split and the sha256 as an integrity check) as a router regression set under `tests/`; tune only on the dev half.
- [ ] B-17 (backlog, parked): optional LLM fallback per the appendix; ship OFF by default.
- [ ] Prompt-prefix caching: the roughly 2.1 k-token static prompt prefix is prefilled on every call (about 2.1 k tokens at 4.6 k tokens per second is 0.46 s of the 0.72 s median on 3B; an estimate of the saving, not measured). Re-measure if the provider gains prefix caching.
- [ ] If the user approves a 7B-class (about 4.3 GB) or Ollama-served bake-off, repeat the hard-set run with the frozen `hard_set.yaml` (never edited after the freeze).

## Appendix: adapter contract for the parked LLM fallback (B-17)

Reference implementation: `data/reports/p2-s4/run_llm.py` (`LlmFallback`), `prompts.py` (`slots_v4`), `common.py` (`guard_plan`); rendered prompt and schema in `prompts_rendered/slots_v4.{prompt.txt,schema.json}`.

1. **Location and layering.** `src/robosearch/search/_router/llm_fallback.py` (L4). It receives a `StructuredLLM` by injection (built in L6 with `providers.factory.build_provider("router_llm", cfg)`, tier `local`, never the API tier) and imports only `robosearch.providers.base` types, the router's `Lexicon` and `robosearch.schemas`.
2. **Interface.** `LlmFallback(llm, lexicon, *, timeout_sec=1.5, max_retries=1)`; `__call__(text: str) -> ParsedSearchPlan | None`, satisfying the router's `Fallback` type.
3. **Slot schema with deterministic assembly.** The model fills flat slots (`SlotPlan`: robot, task, ctrl, outcome, failure, numeric, approx, events with `immediate` and `ordered`, profile, lexical). The adapter assembles filters, `max_gap` (single event 0, unordered 3, immediate 2, otherwise 5, from the router config), the failure and outcome conventions (C3, C3b), plus or minus 10 % boosts and `vector_queries` (`text_to_text_emb` of the query) deterministically. Static prompt prefix first, the query last, then the provider-appended JSON schema. Greedy decoding; `max_new_tokens` at least 256 (observed outputs: mean 38 to 45 tokens, p99 118 to 204, one runaway to the 320 cap).
4. **Safe default to the rules on any failure.** Generate with `max_retries <= 1`. Any `StructuredOutputError`, `ProviderUnavailableError` (including timeout) or `ValueError` returns `None`; the router keeps the rule plan or the safe default (the existing `fallback_failed` note records it). The adapter never raises.
5. **Grounding guard (mandatory).** Numeric filters and boosts need a number in the query (digit, kanji numeral, English number word, half or tenth); `robot_model`, `task_type` and `ctrl_mode` values need a glossary mention of exactly that value; numeric bounds outside the router's `quantities.valid_min/valid_max` are dropped; then `ParsedSearchPlan.model_validate`; return `None` if no structure (filter, boost, event query) survives. Without the guard the held-out exact_core is 9 of 59 instead of 27 of 59 (3B) and 6 to 9 instead of 11 to 12 (1.5B).
6. **Structure-only merge.** Take only `hard_filters`, `soft_boosts`, `event_query` and `ranking_profile` from the adapter plan; keep the rule-derived `lexical_query` and `vector_queries` (26/26 expected words against 18/26 when the LLM text replaces them, above). This needs a small change in `QueryRouter._try_fallback` (dev-search).
7. **Trigger.** The existing hook policy, unchanged; no wider trigger (table above).
8. **Config.** Ship OFF by default (a feature flag or the `mock` row). A row, when enabled, is an orchestrator-applied change to the single-writer `configs/providers.yaml`: `router_llm: {tier: local, provider: mlx_local, model: mlx-community/Qwen2.5-1.5B-Instruct-4bit, revision: 8b403126fc14f14cfc99bb4cfa72ecbc129ea677, extra: {max_new_tokens: 256}}`. Enabling it is a model choice for the provider rule of section 9.2 (ADR note; no index manifest effect, since the router model does not touch the embedding spaces).
9. **Latency budget as measured (1.5B `slots_v4`, under load 8 to 20).** Per call p50 0.35 s and p95 0.55 s (retries included), first-attempt p95 0.48 s, load about 5 s, RSS about 1.25 GB, hook-called routing latency p50 0.45 s and p95 1.01 s (max 1.09 s over 27 calls). No prefix caching in the provider.
10. **Tests (hermetic by default).** Fake `StructuredLLM` unit tests (valid output, invalid JSON, schema error, timeout, empty plan after the guard, injection-like text still screened by the router first); guard unit tests; the merge test; and a `models`-marked test over the hard and gold queries asserting validity of at least 98 % after retries and that the gold plans are unchanged (the hook is not reached on gold).

## Related

- Tasks: P2-S4 (bake-off), P2-12 (rule router), P2-13 (dropped), P2-13r (replacement), backlog B-17.
- Spec sections: CLAUDE.md 2.2, 3.2, 4.5, 9.2, 10.8.
- Other ADRs: 0001 (injection; the `Reranker` is unaffected), 0010 (candidate contract; unaffected), 0003 (embedders; unaffected).
- Decisions: D-023 in `docs/plans/decisions.md`.
