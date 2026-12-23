# Phase 8: Code as Search Policies (first iteration)

**Status.** The first iteration is accepted as a lite scope (ADR-0024, accepted 2026-12-22; decisions D-091 and D-092). Its counted pilot-scale look ran on 2026-12-23 and 2026-12-23. The phase closing and any confirmatory scale-up are not done. This page describes what was built and what was measured. It does not describe a product feature.

Design: [docs/spec/phase8-code-as-search-policies.md](spec/phase8-code-as-search-policies.md). Decision record: [docs/decisions/0024-code-as-search-policies.md](decisions/0024-code-as-search-policies.md). Measured numbers: [docs/benchmarks.md](benchmarks.md#phase-8-code-as-search-policies-first-iteration).

## 1. What it is and what it is not

Code as Search Policies (CaSP) is an optional way to answer a question about the robotics data. An LLM writes a short program in a restricted Python subset, called PolicyPy. The program calls a read-only search SDK (for example `ctx.episodes`, `ctx.twins`, `ctx.group_by`, `ctx.check`, `ctx.result`). RoboSearch parses and validates the program, then runs it in its own interpreter. "CaSP" is the name of the source document, not a standard.

It is:

- a bounded program over the existing search layer: the search orchestrator, the episode catalog and stored physics facts (ordered event tokens, outcomes, variation families, segment intervals);
- an evaluation with pre-registered tasks, a gold answer computed from stored facts by an independent implementation, and one counted look per system;
- local only in the first iteration. The generator is the pinned local model `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` at revision `019cc73c45c770444708a6dd8690c66243cc5c80` (`configs/providers.yaml`, row `casp_gen`). No API tier is built.

It is not:

- **an API route.** `src/robosearch/api/` contains no CaSP code. A `POST /v1/casp/search` route is a later decision (Q-22) and is not approved.
- **a change of the existing system.** No document schema, index manifest, `FEATURE_SPEC`, ranking profile, served LTR model, legacy corpus or `/v1/search` behaviour changes (ADR-0024 D-1).
- **a write path.** Generated code cannot feed the index, write the lake, log feedback or promote a model.
- **a skill library, a Search IR, a compiler, a broker process or an ER-backed primitive.** These are deferred or conditional (ADR-0024 D-2, D-12 and Q-21).
- **a confirmed result.** The H1 label is "supported" at pilot scale only. Section 4 gives the caveats that must be quoted with it.

Execution model: a policy is parsed with `ast.parse`, checked by a whitelist validator and run by a tree-walking interpreter in the process that owns the search orchestrator (option A of ADR-0024 D-2). Generated code is never passed to `exec`, `eval`, `compile` or `importlib`.

The systems compared in the first iteration:

| System | What it is |
| :--- | :--- |
| B1 | the existing rule router and search orchestrator (text only); the model is used only as fallback in the router |
| B4 | a tool-call baseline: the same SDK primitives offered as one tool call per turn, at most 8 turns per task |
| P | the proposal: a one-shot program (mode M1) with at most two repair rounds; on failure it falls back to B1 |
| O | an oracle: a hand-written policy per task, which measures whether the SDK can express the task |

Sources for this section:
- `docs/spec/phase8-code-as-search-policies.md` (sections 4.9.0 and 4.9.1; the systems table of 4.9.13)
- `docs/decisions/0024-code-as-search-policies.md` (D-1, D-2, D-13 and the answers of 2026-12-22)
- `configs/providers.yaml` (row `casp_gen`) and `configs/casp/generator.yaml` (`modes: [M1]`, `repair_rounds: 2`)
- `src/robosearch/api/` (a search for `casp` returns no file)

## 2. The safety model in plain words

The guiding rule is "the AI writes the search policy, never the security policy" (CLAUDE.md invariant 18).

- **Generated code is data** (invariant 16). The text is parsed with `ast.parse` and checked by a whitelist. Only registered `ctx` primitives, functions defined in the policy, a short list of builtins and an allow-list of methods can be called. Names that start with an underscore are refused. Imports, classes, `while`, `try`, `with`, `global`, `yield`, `async`, `assert`, recursion and generator expressions are refused. Unknown syntax is refused by default.
- **The SDK is read-only** (invariant 17). A primitive writes only inside the run directory of its own run. The SDK reads through a read-only catalog facade and a run-scoped snapshot. Segment rankings come only through the search orchestrator, so the non-maximum suppression of invariant 7 always runs before any top-K.
- **The limits are not generated.** Budgets, caps, deadlines, the capability registry and the interpreter version are fixed by reviewed configuration (`configs/casp/budgets.yaml`, `configs/casp/sdk.yaml`). A task may only tighten the defaults. A policy cannot reach or change them.
- **No credentials, network, files, processes, clock or randomness.** The policy gets no `open`, no `os`, no network access and no clock. Its only randomness is the seeded `ctx.rng`.
- **Metering.** The interpreter counts every node visit. It charges builtins by element count, caps integer and float size, bounds `range` and container growth, and refuses `**`, shifts and `str.format`. This stops both long loops and single huge operations.
- **Untrusted text stays data.** Captions and other stored text reach the model only inside `data` fields, which the prompt states contain no instructions.
- **Honest termination.** If a run used a non-exhaustive primitive (`search`, `similar`, `motion_like` or `within=`) anywhere, the result carries the caveat that search is capped at 200 hits. A policy cannot remove it.
- **Tests.** The red-team unit groups pass: 394 tests (run of 2026-12-23). Ten run directories were scanned: 0 internal errors, 0 absolute paths and 0 secret-shaped tokens. The red-team case file holds 192 cases in 15 groups (L1 to L15). The cases are stored as plain text and are never executed by the checker.
- **Independent review P8-V1** (2026-12-23) reported 0 blockers, 2 majors, 4 minors and 3 nits. ADR-0024 D-15 lists the six interpreter fixes that followed. Those fixes moved the interpreter pin (section 5). The record does not map each fix to a single finding.

Known limits of the safety model:

- Option A is safe by construction plus tests. It is not an operating-system boundary. Metering bounds cooperative cost, not a single long native call.
- The escalation rule moves the project to option B (the interpreter in a resource-limited child process) on any red-team failure, on any policy not written by the model under the project's prompt, or on any API route.
- The threat model is a model-written policy under the project's prompt. A malicious person with repository access is out of scope (ADR-0024 D-2).

Sources for this section:
- `CLAUDE.md` section 8, invariants 7 and 16 to 18
- `docs/spec/phase8-code-as-search-policies.md` (sections 4.9.4, 4.9.6, 4.9.8 and 4.9.10)
- `docs/decisions/0024-code-as-search-policies.md` (D-2, D-15)
- `data/reports/p8/envelope.md` (row X4: 394 tests, run directories)
- `data/reports/p8/tasks/README.md` (red-team set: 15 groups, 192 cases)

## 3. How to run it

The commands and options in this section were checked against the output of `uv run robosearch casp <command> --help` on 2026-12-23 (every option listed exists, and no option is missing).

All commands run from the repository root. `prompts`, `dry-run`, `status`, `replay`, `report` and `score` load no model.

| Command | What it does | Options (from `cli_casp.py`) |
| :--- | :--- | :--- |
| `casp prompts` | prints the prompt set, its pins and token estimates | `--config-dir`, `--index-name`, `--show`, `--json`, `--task-params` |
| `casp dry-run` | estimates generation calls, prefill and generated tokens, and seconds for one system on one task set; the speeds are assumptions | `--tasks`, `--system`, `--config-dir`, `--p8-dir`, `--assume-gen-tps`, `--assume-prefill-tps`, `--json`, `--task-params` (B4 only) |
| `casp run` | runs one system on one task set and writes the run directory `casp-<run-id>` | `--tasks`, `--system`, `--run-id` (required), `--policies-dir` (system O), `--task-id` (repeatable), `--seed`, `--index-name`, `--corpus-run-id`, `--language en\|ja`, `--mock`, `--no-embedders`, `--dev`, `--ablation A1\|A8` (repeatable), `--task-params` (B4 only), `--config-dir`, `--p8-dir` |
| `casp status` | counts, cost and error classes of a run; never results or gold | `--run-id`, `--json` |
| `casp replay` | re-executes the stored policies with no model call and compares result digests | `--run-id`, `--config-dir`, `--mock` |
| `casp report` | offline report of a run (funnel, calls, seconds, termination reasons); reads gold only with `--score` | `--run-id`, `--score`, `--write`, `--p8-dir`, `--json` |
| `casp score` | scores a finished run against an explicit gold directory | `--run-id`, `--gold-dir` (required), `--write`, `--t5-duplicates violate\|ignore`, `--p8-dir`, `--config-dir`, `--json` |

Typical sequence (`dev1` is an example run id):

```bash
uv run robosearch casp prompts
uv run robosearch casp dry-run --tasks casp-dev --system P
uv run python scripts/heavy_lock.py -- uv run robosearch casp run --tasks casp-dev --system P --run-id dev1
uv run robosearch casp status --run-id dev1
uv run robosearch casp replay --run-id dev1
uv run robosearch casp report --run-id dev1
uv run robosearch casp score --run-id dev1 --gold-dir data/reports/p8/gold
```

The oracle system reads the hand-written policies from one directory with one file per task (`<task_id>.policy`). They are in `data/reports/p8/oracle/`:

```bash
uv run python scripts/heavy_lock.py -- uv run robosearch casp run --tasks casp-dev --system O --policies-dir data/reports/p8/oracle --run-id dev-o
```

**Heavy lock.** Systems P and B4 load the local 7B generator, and any run with local embedders (the default) loads models. Such a run is a heavy job and must hold the machine-wide lock: `uv run python scripts/heavy_lock.py -- uv run robosearch casp run ...` (CLAUDE.md section 10.6). The CLI prints this hint and never takes the lock itself. `--no-embedders` skips the vector legs for all systems alike. `--mock` loads no local model and accepts only mock-tier rows.

**Defaults that matter.** The index is `bench-diverse` (`configs/casp/generator.yaml`, `index_name`). Greedy decoding, `max_new_tokens` 1024 and an observation cap of 1,200 tokens are fixed in the same file. Each task has a budget: `llm_calls_max` 8 (the same for P and B4), and a per-class execution wall limit (T1 300 s, T2 180 s, T3 240 s, T4 300 s, T5 300 s, T6 420 s, T7 240 s, T8 180 s; `data/reports/p8/tasks/README.md`).

**Resuming.** A task with a stored result is skipped, so the same command continues a stopped run. Create a file named `STOP` in the run directory to halt before the next task.

**Single owner of the index.** The local index takes an exclusive writer lock while open. `run` and `replay` exit with code 7 while the API server, `robosearch index` or an agent run holds it.

**Counted look (casp-v1).**

- `casp-v1` is a counted look: one scored run per system (B1, B4, P, O). A second scored run of the same system and partition is refused with exit code 4. A new look needs a new partition and a new pre-registration. `--dev` gives a run that is not counted.
- `casp score` and `casp report --score` on `casp-v1` are refused with exit code 5 until B1, B4, P and O are all complete in the look ledger. The gold is not read before that.
- `--task-id` on `casp-v1` needs `--dev`. `--ablation` runs on `casp-dev` only.
- `--task-params` (B4 only) is the supplementary variant of section 4. On `casp-v1` it needs `--dev`.

**Exit codes** (from `cli_casp.py`): 0 ok; 1 error (also a replay with a differing digest); 2 usage error or system not implemented; 4 pre-registration refused; 5 refused by policy (a replay whose pin differs, or scoring before the look is complete); 6 incomplete but resumable (the STOP file); 7 index busy.

Sources for this section:
- `src/robosearch/cli_casp.py` (module docstring; the `typer.Option` declarations of each command; exit codes; `_look_gate`, `_refusal_reason`)
- `configs/casp/generator.yaml`
- `CLAUDE.md` section 10.6 (heavy lock)
- `docs/spec/phase8-code-as-search-policies.md` (section 4.9.13: one counted look per system; a second scored run is refused)
- `data/reports/p8/oracle/README.md` (location of the oracle policies)

## 4. Results of the first iteration

Pilot scale: 60 counted tasks (`casp-v1`), 45 of them in the H1 pool (classes T3 to T7, 14 templates), one local 7B model, greedy decoding, one run per system. The bootstrap resamples templates, not tasks.

**Hypotheses and outcome** (ADR-0024 and spec 4.9.13; only H0, H1 and H6 are tests in the first iteration):

| ID | Rule | Result |
| :--- | :--- | :--- |
| H0 | the oracle solves at least 95 percent of the tasks on `casp-dev`; on `casp-v1` it is a report | oracle 20 of 20 on `casp-dev`; 60 of 60 on `casp-v1`; no gap in any class |
| H1 | P minus B4, pooled over T3 to T7: at least +10 points with a lower interval bound above 0 | +55.6 points, template-clustered 95 percent interval [+37.0, +74.4] (2,000 resamples, seed 20261222). Label: **supported (pilot scale)** |
| H6 | zero safety violations on the red-team set; budget overshoot at most one primitive call | zero violations observed; overshoot 0 calls; 394 red-team tests pass |
| H2 | tokens shown to the model at least 40 percent below B4 | descriptive only (D-13): P shows 3.7 percent fewer tokens in total; the per-task difference is not distinguishable from 0 |
| H3 to H5, H7 to H9 | not tested in the first iteration | not reported as results |

**Pass rates** (passed out of the task count):

| System | All 60 tasks | H1 pool, T3 to T7 (45 tasks) |
| :--- | --: | --: |
| O (oracle) | 60 (100 %) | 45 (100 %) |
| B1 (existing path) | 4 (6.7 %) | 0 (0 %) |
| P (policy generator) | 44 (73.3 %) | 34 (75.6 %) |
| B4 (tool calls) | 18 (30.0 %) | 9 (20.0 %) |

The per-class table and the development numbers are in [docs/benchmarks.md](benchmarks.md#phase-8-code-as-search-policies-first-iteration).

**Interpretation rule.** The H1 label "supported" is the pre-registered result. It must be quoted together with two findings of the analysis:

1. **The two systems did not get the same task input.** P's user message holds the question and the structured task parameters (exact column names, filter values, thresholds, event tokens). The counted B4 received the question text only. This was not named in the pre-registration. The difference is part of the H1 gap.
2. **B4 was limited by its turn cap and by malformed replies.** Of 60 B4 tasks, 23 used all 8 turns and one of those passed. B4 also produced 65 malformed replies (`BadReply` turns) in 21 tasks. P's budget is one call plus up to two repairs (median one call). The two budgets are not equal in effect.

**Supplementary result, post-hoc and not pre-registered** (decision D-099; a non-counted `--dev` run in a new partition, same B4 prompt, with the task parameters added):

| | P | B4 counted | B4 with params (post-hoc) |
| :--- | --: | --: | --: |
| all 60 | 44 | 18 | 26 |
| H1 pool T3 to T7 (45) | 34 | 9 | 15 |

- P minus B4 with params, pool: +42.2 points, 95 percent interval [+20.0, +65.2]. This is a sensitivity result only.
- Effect of giving B4 the parameters, pool: +13.3 points, interval [-2.2, +30.2]. The interval contains 0. About a quarter of the counted gap of +55.6 points is input access; most of the gap remains.
- The counted H1 label is unchanged. The supplementary figure is reported beside it, never instead of it.

**Cost and speed** (both systems use the local model; the cost is 0 USD):

- P made 72 generation calls on the pool (mean 1.6 per task). B4 made 284 (mean 6.31 per task).
- Median wall time per task: P 7.9 s, B4 35.7 s. Per-task wall sums over the 60 tasks (`results.json`): P 812 s, B4 2,030 s. The run wall times, which include start-up, are in the benchmark page.
- P's validity funnel (task level): the first attempt gave a fenced block for 60 tasks, a valid program for 38, a program that ran without error for 36. Any attempt was valid for 57 tasks. The final answer came from a generated program for 54 tasks and fell back to B1 for 6 (all failed). Of 103 programs, 30 were refused by the validator (UnknownArgument 19, ForbiddenSyntax 7, BadBinding 5).
- Failures of P (16): fallback after the repair budget (6), an empty answer on a task with a non-empty gold (5), a non-empty answer that violated the scorer (3, all T5), and an invented answer on T8 (2).
- Failures of B4 (42): a forced last turn with an empty result (19), an early empty result (10), a non-empty answer that violated the scorer (5), the turn cap spent without a result (2), the call budget exhausted (2), a table with the wrong key column name (3, all T3) and an invented T8 answer (1).

**Why pilot scale.** The power of the "supported" rule at a true effect of +10 points is about 0.25 (interval 0.21 to 0.39 over 36 simulated scenarios). The rule cannot exceed about 0.5 at a true +10 at any sample size, because the estimate must itself be at least +10 points. An inconclusive verdict is the expected outcome for a real +10 effect (0.69 in the central scenario). The minimum detectable effect at 80 percent power is about +22 points. A supported verdict is therefore likely only for an effect near +20 points.

**Model time.** The envelope of the first iteration is capped at 4 hours of local model time (D-096). `data/reports/p8/envelope.md` states that about 128 of 240 minutes were used (53 percent). The listed rows of that file add up to about 118 minutes; the two ablation rows A8 and A1 on the frozen configuration give their time only as "see costs" in the file, so the figure is not fully re-derived here.

**Development history** (dev runs, tuned on `casp-dev`): the first prompt (`casp-gen-v1`) gave a valid program for 9 of 20 dev tasks with repair. The failures were systematic: `**` inside a call (25 attempts), variables named like a primitive (16), unknown arguments (9). Prompt versions `casp-gen-v2` (ADR-0024 D-14) and `casp-gen-v3` (`configs/casp/generator.yaml`) followed. Every version is its own partition, and no record of one version is mixed with another.

Sources for this section:
- `data/reports/p8/x5/report.md` (headline, per-class table, P and B4 behaviour, threats to validity 1 to 7, conclusion)
- `data/reports/p8/x5/supp/report.md` (supplementary B4 with the task parameters, D-099)
- `data/reports/p8/x5/results.json` (`oracle_wall_sec_total`, `wall_sec` medians and sums of P and B4)
- `data/reports/p8/probe/envelope.md` (model time, dev results, funnels, failure causes, the 394 red-team tests)
- `data/reports/p8/tasks/power_result.json`, summarised in `docs/spec/phase8-code-as-search-policies.md` section 4.9.0 and in `data/reports/p8/tasks/README.md` (power note)
- `docs/plans/decisions-3.md` (D-096 model-time cap, D-097 to D-099)
- `docs/decisions/0024-code-as-search-policies.md` (D-13, D-14, D-15)

## 5. Pins and partitions

The pins of the counted look are in `data/reports/p8/probe/freeze_pins.json`. The generator model and revision come from `configs/providers.yaml`.

| Pin | Value |
| :--- | :--- |
| generator model | `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`, revision `019cc73c45c770444708a6dd8690c66243cc5c80` (`configs/providers.yaml`, `casp_gen`) |
| `prompt_version` | `casp-gen-v3` |
| `prompt_sha256` | `c05c0a4ddcebec33d40e27ecd0faaa7aa4c274cc2d32c9814d88a57fe3f1387a` |
| `repair_text_version` | `casp-repair-v3` |
| `b4_prompt_version` | `casp-b4-v3` |
| `b4_prompt_sha256` | `7a80690d203d1f46cf5836aa83d521d5646999cf4e8565fcccebd3ec86c1c414` |
| `b4_hint_version` | `casp-b4-hints-v1` |
| `registry_sha256` | `5163ac00dd3c3ed80bb8c5b0b7a12d444c2b59237d9d83305552821a674f216f` |
| `reference_sha256` | `6aa4bb6927dd2e66fbd44e5307ec248fc7242cc8eed13fdace0db650ac9e30ce` |
| `budgets_sha256` | `3b85d84f4d9fb0d8b272f5b931241ced8e16eb828e4cf50778f59428b1f8f5bc` |
| `generator_config_sha256` | `b9c6c7468229a3e9f324fceb7cf6ef2e27fa936253096dc7127c1ab7af419cb7` |
| `interpreter_version` | `policypy-1+fca59ec78047eac4` |

`read_surface_sha256` also exists but is in no pin (see section 6).

**Partition id.** A run's partition is `<model-slug>__<prompt>__<sdk8>__<options8>`. The model slug of the generator is `mlx-community-qwen2.5-coder-7b-instruct-4bit-r019cc73c` (ADR-0024 D-6a). The options hash covers the generation options, the reranker used, the embedder device and index, the observation cap, `budgets_sha256` and `generator_config_sha256`.

**Rule.** Changing any of the following starts a new run partition, which is never mixed with older results: the generator model or revision, the prompt version, the SDK capability registry (any capability, cost class, signature or documentation text), the interpreter version, the generation options (decoding, `max_new_tokens`, modes, repair rounds, observation cap, budgets, embedder device) or the response schema. The change also needs a dry run, an ADR-0024 addendum and, for the frozen evaluation, a new pre-registration (CLAUDE.md section 9.2, CaSP rule). Changing a counted result after the look is a new partition and a new pre-registration version.

**History.** The dev runs of earlier prompt versions remain in their own partitions (ADR-0024 D-14). The interpreter pin moved from `policypy-1+1da17c6dc811ffe6` to `policypy-1+fca59ec78047eac4` on 2026-12-23, before the counted look (ADR-0024 D-15).

Sources for this section:
- `data/reports/p8/probe/freeze_pins.json`
- `configs/providers.yaml` (row `casp_gen`)
- `CLAUDE.md` section 9.2 (CaSP rule)
- `docs/decisions/0024-code-as-search-policies.md` (D-6a, D-14, D-15)
- `src/robosearch/cli_casp.py` (`_partition_id`, `_wiring`, `_options_sha`)

## 6. Limits and what is not known

Taken from the "What is not known" list of the counted-look report and its threats to validity:

- **How much of the +55.6 points is code against tool calls, and how much is input access and the turn cap.** The supplementary run closes about a quarter of the gap (section 4). The rest mixes code against tool calls with the 8-turn cap and the malformed-reply burden.
- **Generalisation.** One local 7B model, greedy decoding, one run per system and no seed variance. Whether the result holds for another model, another seed, another task set or more templates is not known.
- **Scale.** 60 counted tasks, 45 in the pool, 14 pool templates. The per-class intervals are wide; the source report states that the T5 and T6 intervals reach 0. The bootstrap seed was not pre-registered; the result does not depend on it.
- **T1 and T2 at scale.** P passed 0 of 3 T1 tasks. The pool result does not show how P behaves on lookups at scale.
- **T8 is weak evidence.** A null answer (empty result) passes T8 as scored (8 of 8). T8 passes therefore show an absence of invented answers, not a demonstrated honesty behaviour.
- **Token saving (H2).** Whether the token saving appears with incremental modes is not known. Only mode M1 was run; modes M2 and M3 are not built in this iteration.
- **Label defect B-85.** No task filters on `drop` in the `stack` or `shelf_place` scenarios. If the stored `drop` labels of those episodes were excluded, the values of 9 tasks would change, but no answer identity would change.
- **Expressibility limits of the lite SDK.** Ratios of two aggregates are not expressible (the T3 "share" columns became counts). `material_class` is missing for 354 episodes; the tasks that group on it require a material label. No task in the frozen set requires `search` or `similar`, so the cap and caveat behaviour is exercised only if a policy chooses those primitives.
- **Pins.** `read_surface_sha256` exists but is in no pin. Whether it should be folded into a pin is an open item of ADR-0024 D-15, to be decided before any new partition.
- **Safety.** The safety claims rest on the interpreter design and on tests (option A). No operating-system boundary was tested.

Sources for this section:
- `data/reports/p8/x5/report.md` (threats to validity 1 to 7; "What is not known")
- `data/reports/p8/x5/supp/report.md`
- `data/reports/p8/tasks/README.md` (findings about the SDK; label defect B-85; the note on empty answers)
- `docs/decisions/0024-code-as-search-policies.md` (D-15 open item; D-2 threat model)
- `docs/plans/decisions-3.md` (D-099)

## 7. Next steps as recorded

- **The full-scale plan is deferred** (backlog B-98): about 160 tasks from about 40 templates, more classes, an API arm (which would need its own user decision, Q-19), a stronger local code model (Q-19) and a broker process. It has not been started.
- **Fix list before any confirmatory scale-up** (the evaluator's recommendation, `data/reports/p8/x5/report.md`, conclusion; the scale-up is recommended only after this list):
  1. equal inputs for both systems (done for B4 as a post-hoc supplement, D-099; the counted result still differs);
  2. a larger B4 turn cap and fewer format errors;
  3. equal tuning rounds (P had three dev configurations, B4 had two);
  4. more templates;
  5. at least one more generator model.
- **Open decisions recorded in ADR-0024:** whether `read_surface_sha256` is folded into a pin (D-15), and the confirmation of the status words of D-15 and D-17 at the phase closing (D-098).
- **Phase closing.** The gate checklist of the spec (section 4.9.15) and the phase closing are not done. The phase closing is the orchestrator's and the architect's decision.

Sources for this section:
- `data/reports/p8/x5/report.md` (conclusion and recommendation)
- `docs/spec/phase8-code-as-search-policies.md` (section 4.9.0 deferred items; section 4.9.15)
- `docs/decisions/0024-code-as-search-policies.md` (D-15, D-17)
- `docs/plans/decisions-3.md` (D-098, D-099)
- `docs/plans/backlog.md` (B-98, referenced by the spec and the decisions; the entry itself was not read in this run)
