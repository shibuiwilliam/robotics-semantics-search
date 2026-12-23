# Embodied-reasoning contract fixtures (ADR-0023, Phase 7)

Hand-curated documents that pin the L1 contracts of `robosearch.schemas.er`. They are NOT
produced by `scripts/make_fixtures.py` (the directory is listed in its `HAND_CURATED_DIRS`, so
`--check` skips it) and are validated by `tests/unit/schemas/test_er.py`. All numbers are
illustrative, none is a measurement, and nothing here was returned by a real model.

```
answers.json                    25 model responses (raw text) with the expected parse
media_query_parse.json          one MediaQueryParse in canonical dump form (ADR-0023 D-11)
trust_policy.yaml               a valid trust policy, one capability per tier (D-9)
trust_policy_fail_closed.yaml   version 0: every capability is audit_only
record.json                     an ERRecord in canonical bytes (D-5): two ok items, one failed
record.sha256                   sha256 of record.json (the digest a report would pin)
caption_answers.json            6 caption responses (ERCaptionAnswer, addendum A-20): 2 ok, 4 invalid
plan_exec.json                  an er-plan-exec-v1 in canonical bytes (NO trailing newline)
plan_exec.sha256                plan_exec_sha256 of it (= sha256 of exactly those bytes)
plan_exec_invalid.json          a plan exec whose pick point lies 2.69 m from the origin
plan_record.json                an accepted er-plan-v2 in canonical bytes (one trailing newline)
plan_record.sha256              sha256 of plan_record.json
plan_record_rejected.json       a rejected er-plan-v2 (depth_invalid), canonical bytes
plan_record_invalid.json        plan_record.json with a failed blocking check but status accepted
agent_trace.json                an er-agent-trace-v1, arm t, three turns (search, run_attempt, finish)
agent_trace.sha256              sha256 of agent_trace.json
agent_trace_invalid.json        agent_trace.json with an out-of-bounds knob in an ok turn
```

* `answers.json` `cases[]`: `id`, `schema` (a key of `ER_ANSWER_MODELS`), `raw_text` (exactly what
  the model returned), `expect` (`ok` or `invalid`), `expected` (the canonical `model_dump` after
  `parse_er_json`, `ok` cases only) and a `note`. The documented layouts (`point = [y, x]`,
  `box_2d = [ymin, xmin, ymax, xmax]`, bare lists, a fenced block, a bare `"40-60"`), the null
  moment, prose instead of JSON, an out-of-range coordinate, swapped axes and the other invalid
  answers of ADR-0023 D-6 (`invalid_output`) are all here.
* `trust_policy.yaml`: every `wilson_lower` and `allowed_uses` is derived from `n` and
  `successes`; `TrustPolicy` re-derives them at load time, so editing a number without its
  consequences fails the test. Strata of 28 episodes reach at most `pseudo_label` (Wilson bound
  0.879) and a weak stratum vetoes the default (`outcome_binary`).
* `record.json` is byte-exact canonical output of `ERRecord.canonical_bytes()` (sorted keys,
  compact, items sorted, one newline, no timestamps, paths or latency). Do not pretty-print it.

Regenerating is a deliberate act (a contract change): rebuild the documents with the L1 helpers
and update `record.sha256`.

The P7-E0b files (`caption_answers.json` .. `agent_trace_invalid.json`) are validated by
  `tests/unit/schemas/test_er_agent.py`. `*_invalid.json` files are plain JSON (not canonical
  bytes), each with exactly one defect named in the table above. `plan_exec.json` is the one file
  without a trailing newline because the ADR defines the digest over the canonical JSON itself.
  Every value is illustrative (thought signatures, digests, frame hashes and usage are made up).
  They are rebuilt with the L1 helpers (`ERPlanExec`, `ERPlanRecord`, `ERAgentTraceRecord`,
  `er_options`, `ERPartition.build`) and the three `.sha256` pins are updated with them.

P7-RV3a: `plan_record*.json` are `er-plan-v2` (the version bump of ADR-0023 addendum P7-RV3a): the
two required slot-binding fields `slot_key_sha256` and `mjcf_sha256` (the Pass 0 scene facts'
digests; illustrative values here: sha256 of the strings `er-plan-fixture-slot-key` and
`er-plan-fixture-mjcf`) are added, and `schema` is `er-plan-v2`. A record without them, or with
`er-plan-v1`, is refused. The partition id inside the records keeps `er-plan-v1`: that is the
plan PROMPT version of `configs/pipeline/er/plan.yaml`, a different identifier. `plan_record.sha256`
was regenerated with the files; `plan_exec.sha256` is unchanged.
