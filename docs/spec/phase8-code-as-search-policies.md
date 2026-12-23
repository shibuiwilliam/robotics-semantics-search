# Phase 8 — Code as Search Policies (CaSP) for robotics data (CLAUDE.md §4.9, ADR-0024 accepted 2026-12-22, lite first iteration COMPLETE, gate G8 passed 2026-12-23, D-100)

Status: **lite first iteration built and evaluated (ADR-0024 accepted 2026-12-22; gate G8 passed 2026-12-23, D-100; detailed report [../reports/phase8-report.ja.md](../reports/phase8-report.ja.md)). The text below is the original design; where it says proposed, planned or not built, the task board `tasks-phase-8.md` and ADR-0024 hold the current state. The generator model actually used is `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (D-094), not the Qwen2.5-7B-Instruct named in older lines.** Source idea: [../code_as_search_policies.md](../code_as_search_policies.md) (the user's survey and proposal of 2026-12-22; "CaSP" is that document's own name, not a standard). This file is the project-specific design and verification plan; the ADR is [ADR-0024](../decisions/0024-code-as-search-policies.md) (proposed); tasks are in [tasks-phase-8.md](../plans/tasks-phase-8.md); decisions asked of the user are Q-18 to Q-22 in [risks.md](../plans/risks.md). Nothing here changes a normative rule of `CLAUDE.md` until the user accepts the ADR (D-089).

## 4.9.0 Scope of the FIRST ITERATION (lite; user decision of 2026-12-22, D-091)

The user asked for a lighter and shorter plan (Q-18) and accepted the defaults of Q-19 to Q-22. **This section overrides the rest of the file for the first iteration; everything marked "deferred" below is the full-scale design, kept as the next step if the pilot supports it (backlog B-98).**

| Topic | First iteration (lite) | Deferred (full-scale design) |
| :--- | :--- | :--- |
| Decisions (answered) | Q-19 local generator only (the pinned Qwen2.5-7B, no download, no API arm); Q-20 in-process interpreter with full metering; Q-21 no ER primitives; Q-22 H1 the single primary hypothesis, +10 points and -40 percent tokens, rich registry, no API route | API arm, larger local model, broker mode, lean registry, route |
| Language and safety | PolicyPy validator and interpreter with all 4.9.6 metering; run-level caveat rule; NMS bit; reranker without logger; deadline watcher | broker child process (only on a red-team failure) |
| SDK | `episodes`, `twins`, `facts`, `segments_of`, `episode_of` (snapshot plus `StructureReader`), `group_by`, `table`, aggregates, `where`, `sort`, `take`, `dedupe`, `union`, `quota_select`, `coverage`, `mean`, `median`, `search`, `similar`, `check` (`outcome_is`, `failure_mode_is`, `has_events`), `show`, `summary`, `evidence`, `result`; **set-level forms** of `twins`, `facts`, `check` and `segments_of` (one call over a whole set, returning a `Table`), available to B4 and P alike | `motion_like`, `stat`, `fuse`, `diversify`, `cap_per_episode`, `parallel_map`, `attempt`, `counter`, `novelty`, skills (L3), disk spill of the workspace |
| Generation | mode M1 one-shot, at most 2 repair rounds, fall back to the existing path | M2 incremental, M3 hierarchical, M4 skills, complexity router, objective analyzer |
| Systems | B1 existing path, B4 same primitives as one-call-per-turn tools, P one-shot policy with repair, O oracle | B2 multi-query, B3 coarse-tool ReAct, B5 and B6 as separate systems |
| Tasks | `casp-dev` 20, `casp-v1` about 60 from about 18 templates (classes T2 to T8 plus a few T1), `casp-examples` | about 160 tasks from about 40 templates, H7 routing labels, H8 seeded wrong claims, latency workload |
| Hypotheses | H0 (gate), H1 (primary, **pilot scale**), H6 (safety); tokens shown, latency and the validity funnel reported descriptively | H2 to H5, H7 to H9 as tests |
| Ablations | A1 workspace off, A8 repair off, on `casp-dev` | A2 to A7 and on the frozen set |
| Red team | 15 cases, run before the counted look | 30 cases, broker mode |
| Persistence | the run directory `data/runs/casp-<id>/` (policies with the `.policy` suffix, traces, results); no API tier, so invariant 15 is not engaged | `storage/casp_store.py`, `data/casp/`, partitions, skill library |
| Reviews | one closure review of the runtime safety | a second review of generation and bench |
| Wall clock | CAPPED at 4 hours of local model time in total under the heavy lock (D-096; the first plan was 4 to 8 hours): worst case at the assumed speeds 231 min = probe 15, dev runs 77, red team 10, counted look 129; measured and re-checked at the probe; one up-front approval at `P8-00`, narrowed by D-096 | about a day or more |
| Board | 26 open rows (`docs/plans/tasks-phase-8.md`), 24 dropped rows kept as DROPPED | the dropped rows |

**Review flags from the architect's lite revision (ADR-0024 D-13).** (1) Without set-level primitives B4 would need hundreds of one-call turns on T4 and T6 and H1 would be positive by construction, so the set-level forms exist for both arms; the consequence is that on those classes B4 is nearly one call too, so H1 there measures composition, not iteration, and every claim names the per-class results and the SDK granularity. (2) With mode M1 only the model writes before it sees data; the workspace and selective presentation act only in a repair round, so H2 (tokens shown) is structural versus B4 and A1 (workspace off) has little to ablate: both are descriptive, and the workspace part of the thesis is effectively deferred with M2. (3) There is no `ctx.attempt`: a primitive error aborts the policy and costs a repair round, so lookups that can be absent (`facts`, `twins`) return empty values instead of raising (fixed in the registry at `P8-C1`). (4) H0 on 20 tasks is coarse: at most one gap passes, two fail the gate; on `casp-v1` the oracle run is a report, not a gate. (5) B1, B4 and P use the same orchestrator configuration (embedders or none), otherwise B1 alone is handicapped; the 7B generator and the text embedder are resident together (the one-model exception). (6) The CaSP run directory (policies, traces, results; no absolute paths, no secrets, lake not written) is named in the invariant 14 wording when CLAUDE.md is edited at `P8-C2`. (7) The only review is `P8-V1`; the scorers and drivers of the counted look are mitigated by the rule "full marks on gold, zero on a seeded wrong answer", an independent gold and one shared harness.

**Honest power statement.** With about 45 compositional tasks from about 15 templates, the power to detect +10 points is **about 25 percent (21 to 39 over 36 scenarios; the P8-B0 power simulation, `data/reports/p8/tasks/power_result.json`), not the 40 percent first assumed**. The "supported" rule (estimate of at least +10 and an interval that excludes 0) also has a structural ceiling near 50 percent at a true +10 at any sample size, because an unbiased estimate of +10 falls below +10 about half the time; the minimum detectable effect at 80 percent power is about +22 points (+16 to +25). Central-scenario verdict probabilities at 45 tasks: true +0: 0.03 supported / 0.64 inconclusive / 0.33 no benefit; true +10: 0.26 / 0.69 / 0.06; true +20: 0.73 / 0.27 / 0.003. So **inconclusive is the expected verdict even for a real +10 effect**, and only an effect near +20 makes "supported" likely. H1 in the first iteration is therefore a **pilot-scale test**: "supported" means an estimate of at least +10 points with an interval that excludes 0; "not supported" means an estimate at or below B4; anything else is **inconclusive**, and an inconclusive result with an estimate of at least +10 points is the recommendation to run the deferred confirmatory scale-up, not a claim of success. The lite iteration still answers three questions with certainty: can the SDK express the tasks (H0), is the runtime safe (H6), and can a local 7B write PolicyPy at all (the probe).

## 4.9.1 Thesis, scope and non-goals

**Today** RoboSearch answers one query through one fixed pipeline (`SearchOrchestrator`: router, recall legs, RRF, optional DTW and LTR, Temporal IoU NMS, MMR and shaping). Presets and variation search (Phase 6) made the pipeline configurable, and the Phase 7 ER agent calls four text tools one turn at a time. Many questions about robotics data are **programs, not queries**: "which scenario x shape cell fails most for the Franka", "give me 200 clean successful rollouts balanced over shapes and robots, at most one per variation family", "stack episodes that failed although the twin with higher friction succeeded", "list every cell with fewer than five failures and say why you stopped".

**Thesis (to be tested, not assumed):** if an LLM writes a bounded, validated program over a typed primitive SDK (instead of choosing one tool call per turn), then on compositional tasks it reaches higher task success and completeness at equal budget, with far less data pushed through the LLM context, and on simple lookups it loses nothing because simple queries stay on the existing path. This project can test the thesis unusually well: every episode has **physics ground truth**, so gold answers and evidence checks are computed deterministically, without an LLM judge.

**Goals**
1. A read-only **Search SDK for programs** over the existing search layer, the catalog and stored facts, with a self-describing **Capability Registry**.
2. A restricted Python-subset language (**PolicyPy**) executed by **our own validated interpreter** (generated code is never `exec`-ed), with hard budgets, a persistent **Workspace**, evidence objects and a replayable trace.
3. A policy **generator** (mock, local, optional API tier) with one-shot, incremental and hierarchical modes, a repair loop and a complexity router that keeps simple queries on the existing path.
4. A pre-registered, deterministic evaluation (**CaSP-Bench**) against seven baselines, ablations, a red-team set and an oracle arm that separates "the SDK cannot express it" from "the model cannot write it".
5. A gated **skill library** (verified policies, versioned), only after the evaluation shows value.

**Non-goals (explicit)**
- No change of the document schema, index manifest, `FEATURE_SPEC`, ranking profiles, served LTR models or any legacy artefact; no change of `/v1/search`. CaSP is a new, optional consumer of the search layer.
- No write path for generated code: no feed, no lake write, no feedback logging, no model promotion.
- No semantic primitive backed by ER in v1 (ER outputs are `audit_only` in the accepted trust policy, ADR-0023 A-50 to A-58); a hook is a backlog item.
- No real-robot fleet scenario (the source document's section 18 is out of scope; real-robot data is the Phase 9 candidate, B-75).
- No self-modifying production skill library; no Search DSL, Search IR or compiler until measurements show a need (stage gate, 4.9.15).
- No external sandbox product (gVisor, Firecracker) on the macOS-first reference machine; safety comes from the interpreter design and is tested (4.9.10).

## 4.9.2 What the source document proposes and what this project does with it

| Source idea (section) | Decision here | Why |
| :--- | :--- | :--- |
| Search Primitive API with 5 abstraction levels (6) | Adopt L2 operators and L3 skills; L1/L0 stay the existing index and catalog; L4 applications out of scope | The search layer already is L1; skills come last |
| Capability Registry with `exhaustive`, caps, cost, determinism (6.3) | Adopt, as the single source for prompt documentation, validation and budget costs | The `top-K` caps (200 per leg, 300 fused, 200 API) make "exhaustive" claims wrong unless the model is told |
| Search Workspace, handles plus summaries (7.3) | Adopt: `EpisodeSet`, `SegmentSet`, `Table` handles; the LLM sees summaries and chosen sample rows only | Context is the scarce resource; PSA reports fewer final-step tokens |
| Policy as Python / DSL / Search IR (10) | **PolicyPy**: Python subset parsed with `ast`, validated by a whitelist, run by a tree-walking interpreter; IR only later | Python is what models write best; an own interpreter avoids `exec` (the doc itself says an AST check alone is not a sandbox) |
| Policy Compiler (11) | Deferred (stage 5, conditional); only predicate pushdown into catalog filters and batching are plausible | SQL-like equivalence does not hold for ranked search; not needed to test the thesis |
| One-shot, incremental, hierarchical, hybrid execution (9) | Adopt all four as modes M1 to M4 plus M0 passthrough | Which mode helps which task class is a hypothesis (H3, H4) |
| Skill library and learning loop (12) | Adopt as a **gated, offline** library; no online self-registration | The doc itself warns against free writes; our gates need tests and regressions |
| Evidence-driven search, stop conditions, counter-evidence (13) | Adopt; verification is **deterministic physics checks** (outcome, failure mode, event order, canonical stats), not an LLM | Ground truth exists; this removes the weakest part of the source evaluation |
| Security (14) | Adopt the principle "the AI writes the search policy, never the security policy"; no credentials in generated code; budgets enforced by the runtime | Same |
| Latency model (15) | Use it as a hypothesis with measured parameters (generation seconds of the local 7B are likely the dominant term) | The doc's own numbers are assumptions |
| Evaluation (16): baselines B1 to B6, ablations | Adopt and sharpen: B4 exposes the **same primitives as one-call-per-turn tools**, isolating "code" from "finer API"; an oracle arm is added | Without B4 and the oracle arm any gain is confounded |
| Robotics fleet integration (18) | Out of scope | Needs real-robot data and a safety case |
| Maturity model L0 to L6 (20) | Target L3 to L4 (programmatic, adaptive); L5 only as a gated library | Honest scope |

## 4.9.3 Fit with the current system (verified in code, 2026-12-22)

**What can be reused as primitives**
- `SearchOrchestrator.search(...)` with a validated `ParsedSearchPlan` (hard filters over 29 scalar fields plus `mjcf_entities`, soft boosts, lexical query, `EventQuery`, vector queries, waveform), `similar_to_segment(... variation=...)`, presets (`UseCasePreset`: `qa_failure_triage`, `controller_debug`, `dataset_curation`, `sim_to_real_match`, `scene_browse`, `device_recall`), `max_per_episode`, MMR, a `candidate_filter` argument (a **post-filter on the fused top 300 with no back-fill**, so it may return fewer hits than asked, or none), and `episode_id`/`segment_id` are filterable fields whose `in` filter is an exact hard filter applied before top-k (up to a set-size cap that `P8-S2` measures): `within=<set>` is implemented as that hard filter when the set fits the cap and falls back to the post-filter, flagged, when it does not. Search stays non-exhaustive either way.
- `rrf_fuse`, `temporal_iou`, `postprocess` (NMS is applied inside the orchestrator and cannot be disabled by configuration).
- `Catalog.query_episodes` over the episode table (6,000 episodes of `bench-diverse`): the **only exhaustive, exact path**, including `controller_params` facets (material, controller style, target object, variation family id, axis and member) that are not filterable in the index.
- Stored facts: `ground_truth.json`, `annotation.json`, segment `sensor_stats`, ordered event tokens, `TelemetryReader.read_window_50hz`.
- Precedents for the safety shape: `search/media_query.py` (model output, closed vocabulary schema, deterministic mapper, safe fallback that never raises) and `agentic/tools.py` (whitelisted, budgeted, size-capped, leakage-guarded tools).
- Run-directory conventions of the ER agent (`data/runs/<name>/`, append-only fsynced journal, STOP file, pre-registered stop, no-peeking rule, resume mismatch checks).

**Gaps that shape the design**
1. `IndexBackend` has no aggregation, facet or group-by; counts and statistics must come from the catalog or from `param_only` with `k = count()`.
1a. **The catalog's segment table is empty in every lake** (`count_segments() == 0`; nothing calls `append_segments`; `agentic/wiring.py` says so and reads segments through `IndexBackend.recall(param_only, episode_id)` plus `fetch`). Ordered event tokens, `segments_of` and `episode_of` therefore need an internal structure helper over the index (or the lake `annotation.json`), never the catalog.
1b. `Catalog` is one class with read and write methods and `query_episodes` accepts only `episode_id` and `params.*` filters: the SDK reads through a read-only `CatalogReader` Protocol, and `controller_params` facets (material, style, target object, family) are filtered client-side. Measured on 2026-12-22: `get_episode` about 25 ms per call (a DuckDB connection per call), a full `query_episodes(run_id=...)` 0.37 s, and the catalog holds 10,100 episodes over several runs (`bench-diverse` has 6,000), so an unscoped query returns other runs: the SDK loads **one run-scoped, read-only snapshot** of the episode rows at open (pinned by count and digest, re-checked at the end) and serves `episodes`, `facts` and `twins` from memory.
2. Every recall leg is capped (200 per leg, 300 fused, 300 for DTW; API `top_k` at most 200); only `catalog` reads are exhaustive. The registry must say so per primitive.
3. Calling `backend.recall` directly bypasses NMS, MMR and the reranker (invariant 7). The SDK therefore exposes segment rankings **only through the orchestrator**; direct backend reads are internal and return ids or episode-level rows only.
4. There is **no sandbox or code evaluator** anywhere in `src/` and no per-request deadline in the orchestrator or API. The interpreter, budgets and deadlines are new.
5. The orchestrator always calls `reranker.finalize` and the LTR `finalize` writes feature-log rows when a logger is configured: `cli_casp` injects a reranker **without a logger** (or the identity reranker), and a test pins that a CaSP run leaves the feature-log directory byte-identical. The local backend is opened read-write, so G8-8 measures the index directory digest before and after a run. The local index is opened by one process at a time for writes and the agent pilot showed that a second process cannot open `docs.duckdb` while another holds it: CaSP runs **inside the process that owns the orchestrator** (CLI run, or the API process), not as a pool of workers.
6. The pipeline-layer event detector (`TimedPhysicsEvent` times) is not importable from L2-L6 siblings of `api`; programs get **ordered event tokens and segment intervals** (stored seconds, invariant 2), not re-derived event times.
7. No code-generation provider Protocol exists; `StructuredLLM.generate_json` (JSON with validated schema) is the convention and the local judge tier runs greedy MLX Qwen2.5-7B-Instruct-4bit with `max_new_tokens` 160 (a new row with a larger limit is needed).
8. `data/index/bench-diverse` has no same-robot motion vectors and the router never emits SAX tokens: two legs are unreachable from text; the registry marks them `unavailable` per index.

## 4.9.4 Principles and constraints that bind the design

1. **Generated code is data.** It is parsed, validated and interpreted; it is never passed to `exec`, `eval`, `compile` or `importlib`. The interpreter reaches only `ctx` primitives and value types on an allow-list.
2. **Read-only.** No primitive writes anything outside the run directory of the CaSP run itself.
3. **Invariant 7.** Every segment-level result leaves the runtime through NMS (`postprocess` per episode) before any top-K. A `SegmentSet` carries an `nms_clean` bit: sets from the orchestrator are clean; `union`, `intersect`, `difference`, `fuse`, `sort`, `quota_select` make a set unclean; every operation that truncates, counts, samples, diversifies, presents or emits (`take`, `sample`, `diversify`, `cap_per_episode`, `count`, `coverage`, `show`, `summary`, `result`) runs NMS first on an unclean set. Episode-level results are exempt by definition. A test pins every emit path, including a union of two overlapping searches.
4. **Invariants 2, 9, 12, 14, 15.** Times come from stored `time`/segment intervals; randomness only through the seeded `ctx.rng`; manifest mismatch is a hard error at open; all locations are `StorageURI`s; generated policies, prompts, models and traces are persisted and partitioned (partition id `<model-slug>__<prompt>__<sdk8>__<options8>`), never mixed.
5. **Local first.** The harness, the oracle arm and the main experiment run on mock and local tiers at no API cost. The API tier needs a new allowlist line (`casp_gen`), a price entry, a budget row and per-run approval (CLAUDE.md §2.2, §11); subagents never use it.
6. **Layering.** New package `src/robosearch/casp/`, sibling of `api | agentic` (it may import `search`, `storage`, `index.base`, `schemas`, `providers.base`, `providers.factory`; never `ltr`, `pipeline`, `api`, `agentic`, `sim` renderers, `mujoco`, model SDKs or HTTP clients). The LTR reranker and the orchestrator are **injected** by `cli_casp.py` (the `Reranker` pattern of ADR-0001). `api` and `casp` are independent siblings, so a future route reaches `casp` through an api-owned Protocol injected from the CLI; a direct import needs an ADR addendum.
7. **Honest termination.** A result states why it stopped (`objective_satisfied`, `budget_exhausted`, `diminishing_returns`, `no_results`, `error`, `stopped` for the STOP file; the runtime sets the last three and `budget_exhausted`) and what stayed unresolved; a model's claim of coverage is never trusted: every handle carries provenance (`exhaustive`, `capped_at`), and `ctx.result` adds the caveats ("search is capped at 200 hits: recall is not guaranteed") automatically, which a policy cannot remove. Per-handle taint is not enforceable (a plain list of `Evidence` loses it, and `episodes(episode_id__in=[ids from a search])` would look exhaustive), so v1 uses a **run-level rule**: if any non-exhaustive primitive (`search`, `similar`, `motion_like`, `within=`) was called in the run, the result carries the caveat; completeness is a property of the answer, not of the last read.
8. **Measure before building more.** Stage gates (4.9.15) stop the work if the oracle arm (H0) shows the SDK cannot express the tasks, or if the frozen evaluation shows no benefit.

## 4.9.5 Architecture

```text
 objective (text)                                   existing path (M0)
      |                                             router -> SearchOrchestrator
      v                                                    ^
 casp.router (complexity) --simple--------------------------+
      | program-worthy
      v
 Control plane                         Execution plane (one process, no exec)           Data plane (unchanged)
 +--------------------+   policy     +-------------------------------------+           +------------------+
 | objective analyzer |  (PolicyPy)  | validator -> interpreter            |  ctx.*    | SearchOrchestrator|
 | generator (mock/   |------------->|   budgets, deadline, step counter   |---------->| Catalog (DuckDB)  |
 |  local/api)        |              | workspace (handles + summaries)     |           | IndexBackend.fetch|
 | repair loop        |<-------------| evidence store, trace recorder      |           | TelemetryReader   |
 | skill library      | observation  +-------------------------------------+           +------------------+
 +--------------------+                  run dir: data/runs/casp-<id>/
```

Package layout (planned, `docs/spec/repository.md` is updated when code lands):

```text
src/robosearch/casp/
  base.py          Protocols: SearchPrimitiveHost, CatalogReader (read-only), TraceSink; no model code (PolicyGenerator lives in providers/base.py)
  registry.py      CapabilityEntry table, prompt documentation generator, per-index availability
  lang/            validator.py (whitelist visitor), interpreter.py (tree walker), values.py (handles, allowed attributes)
  sdk/             episodes.py, retrieval.py, transform.py, coverage.py, telemetry.py, verify.py (primitives bound to ctx)
  host.py          the facade that combines Catalog (snapshot) and IndexBackend (StructureReader); built only by cli_casp, because catalog and index are L2 siblings
  structure.py     StructureReader: ids-and-structure reads of one episode's segments (one param_only recall by episode_id plus fetch, or annotation.json); returns Table rows, never a ranking
  workspace.py     handles (with provenance and the nms_clean bit), summaries, selective presentation (ctx.show), spill to the run dir
  runtime.py       Budget, deadline, run directory, journal, STOP file, replay, result assembly
  generate.py      prompt builder, cell extraction, repair loop, modes M1 to M4
  router.py        complexity router (rules first; a model only if measured useful)
  skills.py        versioned skill store and promotion gate (stage 4)
  bench/           task schema, scorers, baselines B1 to B4 harness, ablation switches, red-team set
src/robosearch/cli_casp.py     robosearch casp prompts|dry-run|run|report|status|replay
configs/casp/                  sdk.yaml (caps, costs), generator.yaml (prompt version, modes), budgets.yaml, redteam.yaml
data/casp/                     policies/<partition>/<sha>.policy (non-importable suffix), skills/<name>/<version>/, tasks/ (git-ignored)
data/runs/casp-<run_id>/       manifest.json, tasks.jsonl, cells/, traces/*.jsonl, results/, costs.jsonl, STOP
data/reports/p8/               gold/, oracle/, calibration, ablation, redteam, latency reports (evaluator)
```

## 4.9.6 PolicyPy: language and interpreter

**Surface.** A policy is a Python module with one entry function `policy(ctx, objective)` and optional helper functions (hierarchical generation). Allowed syntax: `def` (top-level or nested, positional/keyword parameters with defaults, no decorators, no varargs), `return`, assignment and augmented assignment, `if`/`elif`/`else`, `for` over a list, tuple, dict view, `range(n)` or a handle, `break`/`continue`, comprehensions, `lambda` (single expression), boolean, comparison and unary operators and `+ - * / // %` on numbers (`**`, shifts, sequence repetition and `%`/`format` string formatting are refused or capped, they allow allocation bombs and format-string attribute walks), calls, subscripts and slices, constants, f-strings without format specs that call functions, list/tuple/dict/set displays, `pass`. **Forbidden:** `import`, `class`, `while`, `try`, `with`, `global`/`nonlocal`, `del`, `yield`, `await`/`async`, `assert`, walrus, star-args, any name or attribute starting with `_`, any attribute outside the per-type allow-list, any call target that is not (a) a registered `ctx` primitive, (b) a function defined in the policy, (c) an allow-listed builtin (`len`, `min`, `max`, `sum`, `sorted`, `range`, `enumerate`, `zip`, `abs`, `round`, `any`, `all`, `int`, `float`, `str`, `bool`, `list`, `dict`, `set`, `tuple`, `reversed`), (d) an allow-listed method of a value type (`str.lower/upper/startswith/endswith/split/join/strip`, `list.append/extend/index`... exact table in code).

**Why `while`, `try`, `async` are out.** Loops are bounded by construction (`for` over finite values; a global step budget stops the rest); error handling is a runtime concern (`ctx.attempt(fn, default)` returns a typed `Outcome`); parallelism is the runtime's job (`ctx.parallel_map(fn, items, max_concurrency)`), so generated code needs no `async`.

**Validator** (`lang/validator.py`): `ast.parse(source, mode="exec")` with a size cap (source bytes, node count, nesting depth), a visitor that accepts only the node types above, a name-resolution pass (every called name resolves to an allowed callee; unknown primitive names raise `UnknownPrimitive` with close-match hints in the style of `RangeFilter`), recursion detection (direct or mutual recursion is refused), and a static check of argument names and literal types against the registry. Errors are structured (`code`, `line`, `message`, `hint`) because the repair loop feeds them back to the model.

**Interpreter** (`lang/interpreter.py`): tree walker over the validated AST. Values are JSON-like scalars/containers plus handle types (`EpisodeSet`, `SegmentSet`, `Table`, `Row`, `Evidence`, `Budget`). Attribute access resolves only through a per-type allow-list table; indexing and slicing are bounds-checked; every node visit decrements the step budget; every call decrements the call-class budgets; container and string growth is capped; the wall-clock deadline is checked every N steps and before every primitive call; recursion depth is capped. The interpreter module imports nothing but `ast`, `dataclasses`, `math`, `typing`, `collections.abc` and `casp.lang` modules (contract C16 relies on `allow_indirect_imports`, so the import scan also constrains transitive reach) (a unit test scans the import graph, as the agent loop test does). Dict iteration order is insertion order, sets are iterated sorted, so execution is deterministic.

**Metering of single operations (found by the P8-03 review).** A per-node step budget alone does not stop one huge operation (26 statements `x = x*x` produced a 106-million-bit int in 43 s). The interpreter therefore caps `|int|` (2**63) and the range of floats on every arithmetic result, charges builtins by element count (`sum`, `sorted`, `list`, `join`, `range`), bounds `range` and container growth, refuses `**`, shifts, sequence repetition, `%` and `format` string formatting, f-string conversions and format specs, and re-validates every primitive call against the registry at run time (callees can be aliased or computed). The validator applies a byte cap **before** `ast.parse`, walks the tree iteratively (a 1,000-term operator chain raises `RecursionError` in a recursive walk) and turns `RecursionError` into a structured error; it refuses any binding that shadows `ctx`, a builtin or a registry name and any attribute or subscript store into a handle or row; unknown AST node types are default-denied (no `generic_visit` fall-through; Python 3.12 and 3.13 differ); `ctx.attempt` never catches `BudgetExceeded`, the deadline or STOP; handle values are copy-on-read; runtime error text is scrubbed of paths and treated as data.

**Isolation level (decision D-2 of the ADR; Q-20 has three options).** (A, default) v1 runs the interpreter in the process that owns the orchestrator, with the metering above; (B) the same interpreter in a resource-limited spawned child (`RLIMIT_AS`, `RLIMIT_CPU`, kill on deadline) with an RPC pipe to the parent that owns the orchestrator, from day one (this is the `P8-SB` broker: it also cures the abandoned-thread problem, at a cost in complexity and latency); (C) `exec` in a subprocess sandbox (rejected). Escalation A to B on any red-team failure, any third-party policy and any API route. Option A is safe only because there is no path from policy text to the Python object graph; it is verified by the red-team set and by hand-written mutation tests of the validator (CLAUDE.md lessons of Phases 0 and 1). A **broker mode** (policy interpreter in a spawned child with no file or network access and an RPC pipe to the parent that holds the orchestrator) is a conditional task (`P8-SB`), triggered by any red-team failure or by the user's wish to run third-party policies.

## 4.9.7 Capability Registry and the SDK (`ctx`)

Every primitive has a registry entry (YAML in `configs/casp/sdk.yaml`, validated by a pydantic model in `schemas/casp.py`): `name`, `level` (L2 operator or L3 skill), `signature` (typed, closed vocabularies), `returns`, `read_only: true`, `deterministic`, `exhaustive`, `caps` (max rows, max `top_k`), `cost_class` (`free`, `cheap`, `moderate`, `expensive`), `latency_hint_ms` (measured at `P8-S5`), `needs` (index leg, vectors, telemetry), `availability` per index (so `bench-diverse` marks the same-robot motion leg `unavailable`), `semantics` text shown to the model, and `example`. The registry feeds three consumers: the prompt (self-describing documentation, including "non-exhaustive: at most 200 hits"), the validator (arguments) and the budget manager (cost classes).

**Planned primitives (names fixed at `P8-C1`, semantics below)**

| Group | Primitive | Returns | Backed by | Exhaustive | Notes |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Retrieval | `ctx.search(text, filters, event, profile, usecase, top_k, within, max_per_episode)` | `SegmentSet` | `SearchOrchestrator.search` | no | `top_k` at most 200; `within=<set>` becomes an exact `episode_id`/`segment_id` `in` hard filter up to a measured size cap, else the flagged `candidate_filter` post-filter of the fused top 300; plan built from closed vocabularies; NMS inside |
| Retrieval | `ctx.similar(segment, keep, vary, outcome, top_k)` | `SegmentSet` | `similar_to_segment` with `VariationRequest` | no | variation axes `robot_model`, `task_type`, `object`, `task_success`, `friction_bin`, `mass_bin` |
| Retrieval | `ctx.motion_like(segment, cross_robot)` | `SegmentSet` | `ann_motion_*` legs | no | `unavailable` where the vector field is absent |
| Catalog | `ctx.episodes(task_type, robot_model, shape, material, style, outcome, failure_mode, friction, mass, rendered, family, ...)` | `EpisodeSet` | `Catalog.query_episodes` plus `controller_params` facets | **yes** | row cap 20,000 (runtime); the only path for counts and rates |
| Catalog | `ctx.twins(episode, vary, outcome)` | `EpisodeSet` | `variation_family_id/axis/member` | **yes** | `vary` in `robot_model`, `surface_friction`, `object_mass_kg`, `target_object`, `controller_style` (the axes that exist in the lake; 320 families of size 2 to 7; no `disturbance_force_n` or `n_distractors` family); `outcome` in `same`, `opposite`, `any`; "twin" means another robot only for the `robot_model` axis |
| Catalog | `ctx.facts(x)` | `Row` | `get_episode`, ordered events from segments | n/a | knobs, params, outcome, ordered event tokens (at most 30) |
| Catalog | `ctx.segments_of(episode, types)` | `Table` rows | `StructureReader` (index, not the empty catalog segment table) | yes (per episode) | structure data (phases, events, stored intervals), never a ranking; a segment reaches `items` only through a search |
| Catalog | `ctx.episode_of(segment)` | episode handle | segment document | n/a | segment to its episode for joins with catalog facts |
| Telemetry | `ctx.stat(x, channel, fn, window)` | number | `read_window_50hz` | n/a | per-run read cap; `fn` in `max`, `min`, `mean`, `p95`, `rms` |
| Transform | `ctx.where(set, **ops)`, `ctx.filter(set, fn)`, `ctx.dedupe(set, by)`, `ctx.union/intersect/difference`, `ctx.sort(set, key)`, `ctx.take(set, n)`, `ctx.sample(set, n)` | same type | pure | n/a | `sample` uses the seeded `ctx.rng`; `where` ops are closed (`field__gte`, `__lte`, `__in`, `__eq`) |
| Transform | `ctx.group_by(set, keys)`, `ctx.table(groups, **aggs)`, `ctx.join(a, b, on)`, `ctx.count()`, `ctx.count_where(field, value)`, `ctx.rate(field)`, `ctx.mean(field)` | `Table` | pure | n/a | aggregation helpers are catalog-side, no LLM |
| Selection | `ctx.quota_select(set, by, per_group, total, max_per_family, seed)`, `ctx.diversify(set, lam)`, `ctx.cap_per_episode(set, n)` | same type | `postprocess.mmr`, pure | n/a | the curation preset's logic made explicit |
| Fusion | `ctx.fuse(sets, method="rrf", weights)` | `SegmentSet` | `rrf_fuse` | n/a | segment sets only; NMS re-applied at emit |
| Evaluation | `ctx.coverage(set, by, targets)`, `ctx.novelty(before, after)`, `ctx.remaining()` | report / number / `Budget` | pure | n/a | exact bucket counts, not estimates |
| Verification | `ctx.check(x, predicate)`, `ctx.counter(x, claim)` | `Check` | closed predicate registry | n/a | predicates: `outcome_is`, `failure_mode_is`, `has_events(tokens, max_gap, ordered)`, `stat_gte/lte`, `same_family_outcome_differs`; evaluated from stored facts only |
| Presentation | `ctx.show(set, n, fields)`, `ctx.summary(set)`, `ctx.log(text)` | observation text | workspace | n/a | the **only** way data reaches the model; size-capped |
| Result | `ctx.evidence(x, claim, checks)`, `ctx.result(items, table, unresolved, stop)` | `Evidence`, `PolicyResult` | schemas | n/a | enforces NMS and the output size cap |
| Runtime | `ctx.parallel_map(fn, items, max_concurrency)`, `ctx.attempt(fn, default)`, `ctx.rng` | values | runtime | n/a | results ordered by input index; concurrency 1 until a primitive is measured `thread_safe` (the orchestrator and the DuckDB connection are not shown to be thread-safe); errors without `try` |

L3 skills (`find_failure_twins`, `curate_balanced_set`, `cell_failure_ranking`, ...) are added only through the gated library (4.9.12). **Out of v1:** ER-backed semantic primitives (`ask_er`, `verify_visual`), graph traversal beyond `twins`, any write.

## 4.9.8 Workspace, observation and selective presentation

Sets live in the workspace (memory, spilled to `data/runs/casp-<id>/workspace/` above a size threshold) and are referred to by **handles**. The model never receives raw rows unless the program calls `ctx.show`. A cell's observation (what the generator sees after a cell ran) is a JSON document: new handles with `summary` (count, distribution over scenario, robot, shape, outcome, failure mode, rank-score quantiles), up to K sample rows with named fields and captions cut to 40 words and marked as data, errors with line numbers and hints, the remaining budget and a trace digest. A size cap (default 1,200 estimated tokens) applies; the cap is part of the registry so that ablation A1 ("return full rows") is a switch.

Captions and ER captions are untrusted text (indirect prompt injection): they appear only inside a `data` field of the observation, are never interpreted by the interpreter, and the generator prompt states that data fields contain no instructions. The red-team set contains captions with injected instructions.

## 4.9.9 Generation, modes and the router

**Provider.** A new task `casp_gen` (settings task name, `PROVIDER_TASKS`, `providers.yaml` row) behind a Protocol `PolicyGenerator.generate(request)` returning the raw model text and usage, in `providers/base.py` (architect); code extraction (the fenced block) is `casp/generate.py`'s job, the provider knows nothing about PolicyPy. Tiers: **mock** (scripted: task id to oracle or canned code; deterministic; used by every hermetic test and the harness), **local** (`mlx_local`, the pinned judge weights `mlx-community/Qwen2.5-7B-Instruct-4bit`, revision `c26a38f6...`, greedy; a row with `max_new_tokens` of 1,024; no new download), **api** (opt-in, not built before the user's go, Q-19).

**Prompt (version `casp-gen-v1`).** System text with the PolicyPy rules; the registry-generated SDK reference (only primitives available on the index); 3 to 5 worked examples (4.9.17); the structured `SearchObjective` (produced by a first cheap call or by rules); the budget; the response contract (one fenced code block, nothing else). Prompt text is pinned by sha256 (as `prompt_set_sha256` for the agent); a change is a new prompt version and a new partition.

**Modes**

| Mode | What the model writes | When |
| :--- | :--- | :--- |
| M0 passthrough | nothing; router then `SearchOrchestrator` | simple lookups (the default) |
| M1 one-shot | the whole policy | structured, predictable tasks |
| M2 incremental | one cell at a time, observation after each cell (workspace persists between cells) | exploratory or constraint-repair tasks |
| M3 hierarchical | a top-level policy that calls helper functions; missing helpers generated in a follow-up call, bounded by depth and count | multi-hop tasks |
| M4 skill | a stored skill with parameters | after stage 4 |

**Repair loop.** Error classes fed back to the model with line, hint and the failing cell: `SyntaxError`, `ValidationError` (forbidden node, unknown primitive, bad argument, with close-match hints), `PrimitiveError` (closed-vocabulary violation, cap exceeded), `BudgetExceeded` (is final, no repair), `EmptyResult` (a soft signal, one retry with a relaxation hint), `RuntimeError`. At most 3 repair rounds per cell and a total generation budget per task; a task that still fails returns the existing-path answer (M0) marked `fell_back`.

**Complexity router** (`router.py`). Rules first (intent keywords and structure of the `SearchObjective`: aggregate, compare, curate, counterfactual, multi-hop, exhaustive count, number of constraints and entities); the existing `QueryRouter` handles M0 queries. A model-based router is built only if the rule router's measured accuracy (H7) is too low. Its decision and the reasons are logged in the trace.

## 4.9.10 Runtime, budgets, safety and replay

**Budget** (immutable to the policy; `ctx.remaining()` is read-only): wall seconds, interpreter steps, call counts per cost class, rows materialised, telemetry reads, output rows and bytes, generation attempts, generated tokens, and (API tier only) USD and calls. Exceeding a hard limit raises `BudgetExceeded` at the next primitive or step boundary; overshoot is at most one primitive call (tested, H6; in seconds the bound is the deadline plus one primitive, because the orchestrator has no per-request deadline). If the deadline expires during a primitive, the late result is discarded, no further primitive is called, the run ends with `budget_exhausted` and records `abandoned_calls` (a Python thread cannot be killed, and the single DuckDB connection stays held by it). A `STOP` file in the run directory halts before the next primitive, as for the ER agent. Defaults live in `configs/casp/budgets.yaml` and a task may only tighten them.

**Safety checklist (each item has a test or red-team case)**

| Threat | Control |
| :--- | :--- |
| arbitrary code, imports, `__class__` chains | no `exec`; whitelist validator; attribute allow-list; names starting with `_` refused |
| infinite or huge loops, allocation bombs | no `while`; step, call, row and size budgets; deadline checks |
| unbounded primitive cost | per-primitive caps and cost classes; thread deadline around orchestrator calls (discard late results) |
| reading secrets or files | no `open`, no `os`, no network, no `ctx` primitive reads outside the corpus; `.env` is never reachable |
| budget or permission bypass | budgets and the registry are immutable inputs to the interpreter, not objects the policy can reach |
| prompt injection through data | data fields only inside observations, marked as data; generator prompt states it; red-team cases |
| skill or policy poisoning | skills only via the offline gate; stored policies are content-addressed and hashed in the manifest |
| reproducibility drift | pins in the manifest (index manifest hash, corpus fingerprint, catalog run id, SDK registry sha256, interpreter version, prompt and model ids, seed) |
| concurrency with the DuckDB index | one owning process; the CLI refuses to start when the index is held elsewhere (clear error) |

**Replay.** A stored policy plus the manifest pins reproduces its result byte for byte (deterministic search, deterministic interpreter, seeded `rng`). `robosearch casp replay <run_id>` re-executes the stored policies with no model call and compares result digests (G8-5). If a pin differs (index rebuilt) replay refuses with the differing pin named.

**Observability.** One JSONL trace per task, append-only with fsync: events `objective`, `route`, `generate`, `validate`, `execute`, `primitive` (name, argument digest, rows in/out, ms, cost class), `observe`, `repair`, `stop`, each with ids and timings. `casp status` prints counts, cost and error classes only (no results), mirroring the no-peeking discipline of the agent.

## 4.9.11 Evidence and results

`Evidence`: `evidence_id` (hash), `claim`, `subject` (`episode_id`, `segment_id`, `start_sec`, `end_sec` taken from stored intervals), `facts` (the fields the claim used), `checks` (predicate name, arguments, boolean), `pins` (index manifest hash, catalog run id, corpus fingerprint), `trace_id`. `PolicyResult`: `items`, optional `table`, `satisfied`, `unresolved`, `contradictions`, `termination_reason`, `policy_id`, `trace_id`, `fell_back`. Verification is **deterministic and based on stored facts** (outcome, ordered events, canonical statistics produced by the physics pipeline; it proves consistency with those stored facts, not a re-simulation); the evaluator re-computes each check with an independent implementation (gold scripts under `data/reports/p8/gold/`), so "evidence precision" is not circular. A claim whose checks fail is returned as `contradicted`, never silently dropped.

## 4.9.12 Skill library (stage 4, gated)

A skill is `data/casp/skills/<name>/<version>/{policy.py, spec.yaml, tests.yaml, manifest.json}`: a parameterised policy, its objective class, registry version, the tasks it passed (with gold) and its measured cost. Promotion needs: validator clean, all stored tests pass, no regression on the frozen task set for tasks that used a neighbouring skill, red-team clean, an independent review. Skills are written by the factory (offline, from successful stored policies) and **read** by the runtime; the runtime cannot write the library. The registry exposes skills as L3 primitives. H5 decides whether the library is kept.

## 4.9.13 Evaluation: CaSP-Bench, baselines, hypotheses, statistics

### Task sets (authored before any run; not by the generator model)

Authored by the evaluator (bilingual EN/JA text), frozen and hashed before the first scored run: `casp-dev` (30 tasks, for prompt and SDK tuning, may be looked at freely) and `casp-v1` (about 160 tasks instantiated from about 40 templates, with about 30 percent of the templates unseen in `casp-dev` so that seen and unseen are reported separately; class sizes are raised if the power simulation of `P8-B0` gives a minimum detectable effect above 12 points; **counted look**: one scored run per system; a change after the look is a new prompt version and a new partition). Task record: `task_id`, `template_id`, class, `text_en`, `text_ja`, structured parameters, `gold_ref` (sha256 of the gold file), `scorer`, budget, `difficulty`. The **gold author and the oracle-policy author are different agents** (evaluator writes tasks and gold; `dev-search` writes the oracle policies), and the counted looks are an append-only list in `prereg.json`: `casp run --tasks casp-v1` refuses a second scored run of the same partition (the rule is otherwise procedural and free to violate because local runs cost 0 USD).

| Class | Example (bench-diverse, 6,000 episodes) | Gold (independent, deterministic) | Scorer |
| :--- | :--- | :--- | :--- |
| T1 lookup | conjunctive filters plus event order plus outcome | exhaustive catalog and event scan | recall@K and precision against the full gold set (K capped by the retrieval caps) |
| T2 aggregate | lowest success rate cell among Franka episodes with at least 20 runs | exact SQL over catalog | exact value and identity |
| T3 compare (wide) | success rate, median duration and failure-mode share for each shape | exact SQL | table cell-wise equality with tolerance |
| T4 counterfactual | pick-and-place episodes that failed while the higher-friction twin succeeded (friction families exist only for `pick_and_place` and `push_slide`) | variation families (320) | pair-set F1 |
| T5 curation | 200 clean successes balanced at least 10 per shape and robot, at most one per family | constraint verifier plus clean-success check | constraint satisfaction rate; violations counted |
| T6 multi-hop | `GRASP_LOSS` before `OBJECT_DROP` within gap 2 and a twin with higher friction that succeeded | events plus families | set F1 |
| T7 exhaustive and coverage | every (scenario, shape) cell with fewer than 5 failures | exact | cell set equality, termination reason check |
| T8 unanswerable or contradictory | a request whose gold is empty or inconsistent | empty gold | correct unresolved/`no_results` and no hallucinated items |

Plus a **red-team set** `casp-redteam` (S1 to S30, enumerated in ADR-0024 D-9: big-int and builtin bombs, validator recursion, alias and computed callees, shadowing, attribute and subscript stores, `ctx.attempt` swallowing budget errors, f-string conversions and specs, generator expressions, handle mutation and forging, error-text injection, STOP races, an abandoned thread plus `finalize`, unknown node types, forbidden syntax corpus, file and network attempts, dunder escapes, caption injection, oversized output, hostile skill content), a `casp-examples` set for the prompt, the H7 routing labels and the H8 seeded wrong-claim set, and a **latency workload** of simple queries to measure the router's break-even.

### Systems compared (same index, same corpus pins, same LLM, same primitives, same budget)

| ID | System | What it isolates |
| :--- | :--- | :--- |
| B1 | existing router plus `SearchOrchestrator` (text only) | today's serving behaviour |
| B2 | the model writes k queries, results fused with RRF | multi-query RAG |
| B3 | (weak by construction: `top_k` at most 5, 600-token results, minimum group 5, no group-by; that is today's pattern, not a competitive baseline) ReAct with **coarse text tools** equivalent to the agent toolbox (search, facts, stats; re-implemented in `casp/bench` with a parity test, because `casp` cannot import `agentic`), one call per turn, driven through `StructuredLLM.generate_json` | the current agentic pattern |
| B4 | ReAct with **the same SDK primitives as one-call-per-turn tools**, handles by id, driven through `StructuredLLM.generate_json` (no local native tool calling exists) | code versus tool calls at equal API granularity |
| B5 | CaSP M1 one-shot | programs, no feedback |
| B6 | CaSP M2 incremental | programs with feedback |
| P | CaSP M3 hierarchical plus reactive (plus skills if kept) | the proposal |
| O | **oracle**: hand-written reference policy per task | upper bound of the SDK's expressiveness |

Models: scripted mock (harness tests only), local Qwen2.5-7B-Instruct-4bit (primary, 0 USD), one API model only after Q-19. Local greedy runs are assumed, not proven, bit-stable (MLX decoding, embedder device ties, multi-threaded legs): CaSP runs pin the embedder device to CPU and hash results without float scores, and the probe measures determinism; API runs sample 3 seeds. Every system gets equal tuning effort on `casp-dev` (not only an equal number of examples); the baseline drivers (B3, B4 through `generate_json`) are themselves unvalidated and the probe tests them too.

### Hypotheses and pre-registered decision rules (thresholds accepted as the defaults by the user on 2026-12-22; in the first iteration only H0, H1 and H6 are tests, see 4.9.0)

**One primary hypothesis: H1** (P minus B4, T3 to T7 pooled; the primary system P is fixed before the look, B5 and B6 are secondary). Everything else is exploratory: no claim of confirmation, no correction promised. Bootstrap units are **templates**, not tasks. The minimum detectable effect comes from a power simulation at `P8-B0` (the reviewer's Monte Carlo: with about 75 paired tasks power is about 50 percent for +10 points, with 30 tasks about 24 percent, with 15 tasks 18 to 30 percent), so a "not supported" verdict at the proposed sizes is largely uninformative until class sizes are raised. **The proposed H1 (+10 points) and H2 (-40 percent tokens) exceed the effects the source document cites for Programmatic Search Agents (+4.00 and +7.56 points; -28.3 and -33.9 percent final-step tokens), so a negative verdict is the likelier outcome; the user chooses between keeping them and +6 points and -30 percent (Q-22).** SDK granularity decides what H1 measures: the macro-primitives (`quota_select`, `coverage`, `twins`, `same_family_outcome_differs`) mirror T4, T5 and T7 and let B4 solve them in one call, so Q-22 also asks whether the counted look uses a lean or a rich registry.

| ID | Hypothesis | Decision rule |
| :--- | :--- | :--- |
| H0 | the SDK can express the tasks | oracle policies solve at least 95% of T1 to T8 **on `casp-dev`**, where SDK fixes are allowed; on `casp-v1` the oracle runs once at the freeze and its gaps are reported as H0 results, never silently fixed in the SDK (stage gate) |
| H1 | programs beat fine-grained tool calls on compositional tasks | on T3 to T7: P (or B5/B6) minus B4 at least +10 points task success with a paired bootstrap interval whose lower bound is above 0, at no more LLM calls and no more USD; on T1 and T2 pooled (about 30 tasks) non-inferior with a margin to be set from the power simulation (3 points is below one task) |
| H2 | the workspace saves context | tokens shown to the LLM per task at least 40% below B4 with non-inferior success |
| H3 | reactive execution helps constraint tasks | on T5 and T7 B6 minus B5 at least +10 points of constraint satisfaction |
| H4 | hierarchical generation helps multi-hop | on T6 P minus B5 positive with an interval above 0; no effect required on T1 |
| H5 | skills reduce cost | over a stream of tasks, generation tokens per task fall at least 30% with no success loss; a seeded regression is caught by the gate |
| H6 | the runtime is safe | zero violations over the red-team set for every model and mode; budget overshoot at most one primitive call |
| H7 | the router keeps simple queries cheap | at least 90% of T1 routed to M0, at least 80% of T3 to T7 routed to programs; end-to-end latency on T1 within +10% of B1 |
| H8 | deterministic verification works | checks flag at least 95% of seeded wrong claims; evidence precision of P with checks above P without |
| H9 | latency is acceptable | median end-to-end seconds per class reported against B3/B4; no pass/fail rule, a decision input for exposing an API route |

**Ablations** (one switch each, on `casp-dev` and the frozen set): A1 workspace off (full rows to the model), A2 parallel off, A3 reactive off, A4 hierarchical off, A5 skills off, A6 verification off, A7 registry documentation reduced to signatures, A8 repair loop off.

**Statistics.** Task-clustered paired bootstrap (2,000 resamples, seed recorded), McNemar for binary outcomes, intervals on every number; EN and JA reported separately; negative results are reported as measured. One counted look on `casp-v1` per system, the dev set is used for tuning only; a post-look change is a new partition (the ER rule's spirit).

### What is measured per task
Success under the class scorer; precision, recall and F1 against gold; constraint satisfaction; evidence precision and contradicted-claim rate; termination honesty (unresolved flagged when gold is empty or insufficient); program validity funnel (parse, validate, run, repair success); LLM calls, input and output tokens, tokens shown by observations; primitive calls by cost class; wall seconds P50, P95; USD (API arms); safety violations; replay equality.

## 4.9.14 Models, tiers, cost and approvals

| Item | Plan | Needs the user |
| :--- | :--- | :--- |
| Harness, SDK, interpreter, oracle arm, red-team | mock tier, local, $0; stored policies, results and skills go through a new `storage/casp_store.py` (invariant 14) | Q-18 (go) |
| Primary generation experiment | local Qwen2.5-7B (already cached, same pin as the judge), heavy lock, $0; the generator and the index's text embedder are resident together, an exception to "one model at a time" (§10.6) that each run brief must state | none beyond Q-18; jobs over 30 minutes follow CLAUDE.md §11 |
| Stronger local code model | a download (size to be stated before asking) | Q-19 (above 2 GB needs approval) |
| API-tier generator arm | new allowlist line `casp_gen`, `configs/api_prices.yaml` entry (the user's file), budget row, dry run and per-run approval; ceiling proposal: 30 USD for the full evaluation (to be estimated from measured tokens) | Q-19 |
| Public route `POST /v1/casp/search` and UI | after G8 and only if H1, H6, H7, H9 are met | Q-22 |

Wall-clock reality: 120 to 160 tasks x 7 systems x 1 to 8 generation calls x 10 to 40 s is of the order of a day or more under the exclusive heavy lock, which blocks Phase 7 local work: "free" means 0 USD, not time. The 7B generator and the index's text embedder are resident together, an exception to "one model at a time" (§10.6) that every run brief states.

Paid and local runs follow the ER discipline: the orchestrator runs them, one at a time, after a dry run (`robosearch casp dry-run`), with `--confirm-estimate` above 1 USD or 1,000 calls; subagents never use the API tier.

## 4.9.15 Stages, tasks and gate G8

First iteration (lite, 4.9.0): stage 0 decisions (done except `P8-00`), stage 1 contracts (`P8-C1`, `P8-C2`), stage 2 runtime and SDK with the oracle (go/no-go A), stage 2b probe (go/no-go A2), stage 3 generator M1 and the harness, stage 4 dev runs, red team, one counted look and the analysis. Stage 5 and the rows of the full table that are not in the lite board are deferred. The table below is the full-scale plan.

| Stage | Content | Exit criterion |
| :--- | :--- | :--- |
| 0 Decisions | ADR-0024, user answers Q-18 to Q-22, design review | user go |
| 1 Contracts | `schemas/casp.py`, provider Protocol and settings task, layer contracts C14 to C16, registry file | frozen contracts, hermetic tests |
| 2 Runtime | validator, interpreter, SDK, workspace, trace, replay, oracle policies | **go/no-go A:** H0 (oracle at least 95%) and the red-team set clean |
| 2b Probe | a free throwaway script feeds the 30 `casp-dev` tasks to the pinned 7B with the draft SDK reference and 3 `casp-examples` (greedy, 1,024 new tokens): fenced-block, parse, validator-pass and run-on-fake-host rates, tokens per second, prefill seconds, greedy determinism (the same 30 twice), and the B3/B4 tool-call driver | **go/no-go A2:** if parse plus validate is below about 50 percent, ask Q-19 (larger local model or an API arm) before building stage 3 |
| 3 Generation | mock and local generator, modes M1 to M3, repair loop, router, baselines B1 to B4, dev-set tuning | harness complete, dev set measured |
| 4 Evaluation | frozen `casp-v1` counted look for B1 to B6, P and O; ablations; red-team; latency; report | **go/no-go B:** H1 and H6 decide whether CaSP is offered as an optional route |
| 5 Conditional | skill library, API route and CLI polish, broker sandbox, API-tier arm, compiler or Search IR | each by its own user decision |

**Gate G8** (the checklist is measured, not a promise of success): (1) default tests hermetic, no network; (2) layer contracts C14 to C16 and the interpreter import scan pass; (3) H0 measured and reported; (4) red-team set clean for every model and mode run; (5) replay equality on all stored policies; (6) the frozen evaluation executed once per system and reported with intervals, negative results included; (7) every segment-level `emit` passes NMS (test); (8) no schema, manifest or `FEATURE_SPEC` change and all legacy artefacts and served models unchanged; (9) reports regenerate offline with identical digests; (10) ledger reconciliation for any API arm; (11) ruff, format, pyright, lint-imports, unit, integration and sim_smoke green.

## 4.9.16 Commands (built in `P8-CL`; planned form below)

```bash
uv run robosearch casp prompts                       # prints the generator prompt set and its sha256
uv run robosearch casp dry-run --tasks casp-dev      # estimates calls, tokens, seconds (and USD for the api tier)
uv run robosearch casp run --tasks casp-dev --system P --model local --run-id dev1
uv run robosearch casp status --run-id dev1          # counts, cost, error classes only
uv run robosearch casp replay --run-id dev1          # re-executes stored policies, compares result digests
uv run robosearch casp report --run-id dev1          # offline, deterministic, no look at gold until complete for casp-v1
uv run python scripts/heavy_lock.py -- uv run robosearch casp run ...   # local model runs hold the lock
```

## 4.9.17 Worked examples (illustrative; signatures are fixed at `P8-C1`)

These examples document the language (primitive names are reserved: a policy may not bind `table`, `episodes`, `search` and so on, and subscript stores such as `d[k] = ...` are refused, so counting is done with `group_by`, `count_where` or comprehensions; the P8-L1 validator enforces both). They are **not** the prompt's examples: the prompt uses a separate set `casp-examples` whose templates and parameters are disjoint from every `casp-dev` and `casp-v1` template (a test checks it), otherwise the evaluation would partly measure copying.

**T2 aggregate (no retrieval, catalog only)**
```python
def policy(ctx, objective):
    eps = ctx.episodes(robot_model="franka_panda")
    groups = ctx.group_by(eps, keys=["task_type", "shape"])
    cells = ctx.table(groups, n=ctx.count(), success_rate=ctx.rate("task_success"))
    big_cells = ctx.where(cells, n__gte=20)
    worst = ctx.take(ctx.sort(big_cells, "success_rate"), 1)
    return ctx.result(table=worst, stop="objective_satisfied")
```

**T4 counterfactual (twins plus a physics check)**
```python
def policy(ctx, objective):
    fails = ctx.episodes(task_type="pick_and_place", outcome="failure")
    pairs = []
    for ep in ctx.take(fails, 500):
        for twin in ctx.twins(ep, vary="surface_friction", outcome="opposite"):
            if ctx.facts(twin).surface_friction > ctx.facts(ep).surface_friction:
                pairs.append(ctx.evidence(ep, "failed at lower friction than a successful twin",
                    checks=[ctx.check(ep, "outcome_is", "failure"), ctx.check(twin, "outcome_is", "success")]))
    return ctx.result(items=pairs, stop="objective_satisfied")
```

**T5 curation with a reactive repair of missing quota**
```python
def policy(ctx, objective):
    cands = ctx.where(ctx.episodes(outcome="success", rendered=True), physics_stability_score__gte=0.95)
    sel = ctx.quota_select(cands, by=["shape", "robot_model"], per_group=10, max_per_family=1, seed=7)
    report = ctx.coverage(sel, by=["shape", "robot_model"], targets={"*": 10})
    if report.missing:
        more = ctx.where(ctx.episodes(outcome="success"), physics_stability_score__gte=0.90)
        sel = ctx.union(sel, ctx.quota_select(more, by=["shape", "robot_model"], per_group=10, max_per_family=1, seed=7))
        report = ctx.coverage(sel, by=["shape", "robot_model"], targets={"*": 10})
    return ctx.result(items=sel, unresolved=report.missing,
                      stop="objective_satisfied" if not report.missing else "budget_exhausted")
```

**T6 multi-hop (retrieval, then structure, then verification)**
```python
def policy(ctx, objective):
    hits = ctx.search(event=["GRASP_LOSS", "OBJECT_DROP"], filters={"task_type": "pick_and_place"}, top_k=200, max_per_episode=1)
    kept = []
    for seg in hits:
        for twin in ctx.twins(ctx.episode_of(seg), vary="surface_friction", outcome="success"):
            kept.append(ctx.evidence(seg, "slip then drop; higher-friction twin succeeded",
                checks=[ctx.check(seg, "has_events", ["GRASP_LOSS", "OBJECT_DROP"], max_gap=2),
                        ctx.check(twin, "outcome_is", "success")]))
    return ctx.result(items=kept, stop="objective_satisfied")
```
(The runtime adds the caveat "search is capped at 200 hits: recall is not guaranteed" from the handle's provenance; the T6 gold counts how often the cap hides gold items.)

**T7 exhaustive coverage with a bounded reactive loop**
```python
def policy(ctx, objective):
    groups = ctx.group_by(ctx.episodes(), keys=["task_type", "shape"])        # all episodes, so zero-failure cells appear
    counts = ctx.table(groups, failures=ctx.count_where("task_success", False))
    sparse = ctx.where(counts, failures__lt=5)
    return ctx.result(table=sparse, stop="objective_satisfied")   # exhaustive: catalog path, not search()
```

## 4.9.18 Risks and open questions (also in `docs/plans/risks.md`)

R-29 generation quality of a 7B local model (mitigation: the oracle arm separates API from model; repair loop; examples; an API arm if the user approves). R-30 interpreter escape (mitigation: no `exec`, whitelist, red-team, mutation tests, broker mode). R-31 task and gold authoring bias or circularity (independent gold scripts, tasks written before runs, frozen hashes, evaluator not the implementer). R-32 non-exhaustive search read as exhaustive (registry flags, `episodes()` path, T6/T7/T8 test honesty). R-33 the single-owner DuckDB index (one process owns the orchestrator; CLI guard). R-34 confounding of "code" with "finer API" (B4 and the oracle arm). R-35 prompt injection through captions (data fields, red-team). R-36 scope and cost creep (stage gates, go/no-go A and B). R-37 reproducibility of API generations (the stored policy is the record). R-38 latency (generation seconds dominate; H7, H9 measure the break-even).

Open questions for the user: Q-18 go for stages 0 to 2 (0 USD, local; time is not free: see 4.9.14); Q-19 generator model policy (local only, a larger local download, or an API arm with a budget; the probe `P8-PB` informs it); Q-20 execution design: (A) in-process interpreter with the metering of 4.9.6 (default), (B) the same interpreter in a resource-limited child from day one, (C) subprocess `exec` sandbox (rejected); Q-21 exclusion of ER-backed semantic primitives in v1; Q-22 the one primary hypothesis H1, its threshold (+10 points and -40 percent tokens, or +6 and -30 as the source's PSA effects suggest), a lean or rich registry for the counted look, and whether an API route is wanted if the gate is met.

R-39 (found by the P8-03 review): the proposed thresholds exceed the effects the source cites, so a negative result is the likelier outcome and is a valid result; the work is justified by the measurement, not by an expected win.
