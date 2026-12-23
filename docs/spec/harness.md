# Subagent harness details (§10.4, §10.5, §10.7, §10.9)

Part of the RoboSearch specification: [CLAUDE.md](../../CLAUDE.md) is the entry point and [README.md](README.md) maps every section. Section numbers are those of CLAUDE.md, so a reference such as "CLAUDE.md §4.6" resolves to the same number here; numbers that are not in this file (for example §8) refer to CLAUDE.md or to another spec file.

### 10.4 Dispatch loop (orchestrator)
1. **Decompose** the request into WPs: `{id, goal, owned_paths, inputs (contracts/fixtures), acceptance commands, agent, model, depends_on}`. Draw the dependency graph; everything with no unmet dependency launches now.
2. **Contract step (serial, if needed):** `architect` updates schemas/Protocols/fixtures; the orchestrator reviews and freezes them in the tree before fan-out.
3. **Fan-out:** one message, all independent WPs. Writers use `isolation: "worktree"` whenever ≥2 writers run concurrently (§10.5). Long WPs run in the background; the orchestrator keeps working on integration prep meanwhile and does not poll.
4. **Fan-in:** read each report (§10.7); integrate worktrees in dependency order; re-run gates post-merge via `test-runner`.
5. **Independent review:** launch `reviewer`s (sonnet) in parallel on the integrated diff, by dimension — (a) invariants §8 / layers §3.1 / coupling §9.2, (b) correctness, numerics and edge cases, (c) test adequacy. Give reviewers the **diff and the relevant CLAUDE.md sections, not the implementer's conclusions**. Ranking-affecting changes also get an `evaluator` run (Tier 1 **and** Tier 2 sets, §4.6).
6. **Fix loop:** the orchestrator deduplicates and spot-verifies findings, then reassigns confirmed ones (original dev agent or `debugger`). At most **2** review/fix cycles, then escalate to the user.
7. **Gate & report:** `test-runner` executes the phase/WP gate; `doc-writer` (haiku) updates `docs/benchmarks.md` / status lines from the verified numbers. The orchestrator reports exact pass/fail to the user in Japanese.

### 10.5 Isolation, integration and git
- Concurrent writers each get their own worktree (`isolation: "worktree"`): a shared tree would let one agent's `pyright src tests` / `pytest` trip over another's half-written files. A lone writer may work in the main tree. Disjoint owned paths still apply inside worktrees.
- **Uncommitted-base exception:** a worktree is created from committed `HEAD`, so it cannot see uncommitted contract/foundation files. While the relevant base is uncommitted (e.g., before the user's first commit), concurrent writers instead share the main tree under the rules: strictly disjoint owned paths; agents run only **scoped** checks (`uv run --no-sync pytest <own tests>`, `ruff`/`pyright` on own paths); the orchestrator runs the full gates after fan-in; agents never run `uv sync`/`uv lock` (only P0-01 and the orchestrator do). Record the exception in `docs/plans/decisions.md`.
- Each worktree runs `uv sync` (fast: global uv cache) and sets `ROBOSEARCH_DATA_DIR=<worktree>/data`; large read-only corpora (`bench-medium`) are shared via `ROBOSEARCH_SHARED_DATA_DIR`. Agents never write to the shared dir.
- **Agents do not commit, push, rebase, or rewrite history.** Per the user's commit policy, commits happen only when the user asks. Integration is by diff: in the worktree `git add -A` (staging only), then `git diff --cached --binary | git -C <main> apply`, in dependency order; conflicts are resolved by the orchestrator, followed by a full gate run.

### 10.7 Briefs and reports
A subagent knows only its prompt. Every brief contains: **goal**; **owned paths** (may write) and **forbidden paths**; **inputs** (which CLAUDE.md § to read, contract files, fixtures); **acceptance commands** (exact); **constraints** (local-first §2; no API tier; heavy-job lock; no commit); and the **report format**:

```text
status: done | partial | blocked
files_changed: [path, ...]                 # verified with git status
commands_run: [{cmd, exit_code}, ...]       # as actually executed
not_done / skipped: [..., reason]
assumptions: [...]
risks_or_questions: [...]                   # blocked => the exact decision needed from the user
```
Reports are short (they replace file dumps); detail stays in the files. Never accept a report that omits skipped checks.

**Paid steps (Phase 7, §4.8.13).** No brief ever asks a subagent to make an `api`-tier call, read `.env` or submit a Batch API job. Every paid run is a separate orchestrator task (`orchestrator (O)` row): dry run, the user's approval above $1 or 1,000 calls, execution, ledger check, log line. Subagents build and test against the ER mock and analyse stored lake records and label partitions.

### 10.9 Parallelism plan by phase (dependency-aware)

| Phase | Serial first | Parallel fan-out | Serial after |
| :--- | :--- | :--- | :--- |
| 0 | `architect`: schemas, Protocols, settings, fixtures | `dev-ml` (mock providers, `api_guard`, `StorageURI`) · `dev-sim` (`configure_mujoco_gl`) · tooling/lint/import-linter config (sonnet) · `.claude/agents/*` + `scripts/heavy_lock.py` · layer-contract tests | integrate; `test-runner` gate |
| 1 | — (contracts frozen) | `dev-sim`×3: (storage: zarr/video/catalog) · (sampler + mjcf_builder + canonical) · (controllers); then Pass 1 ‖ Pass 2 (Pass 2 develops against a fixture Zarr) | smoke gate under heavy lock; `log-collector` gathers throughput/bytes → `doc-writer` updates §2.4 numbers |
| 2 | spikes in parallel: `evaluator` index-capability spike ‖ `evaluator` model bake-off → ADRs by `architect` | `dev-pipeline`: physics_events ‖ sax ‖ segmenter ‖ captioner_template ‖ embedders; `dev-ml`: LocalIndexBackend; `dev-search`: query_router ‖ postprocess | `orchestrator.py` + `indexer.py` integration; `dev-api` routes; backend-contract gate |
| 3 | — | `dev-search`: dtw_reranker ‖ `dev-ltr`: features+logger ‖ labeler ‖ trainer/exporter | wiring into `orchestrator`; `evaluator` runs Tier 1 + Tier 2; gate |
| 4–5 | per-item contract check | independent items (UI, retrain loop, Vespa backend, MJX backend) as separate WPs | gates per item |
| 6 (lean, D-063) | `architect`: ADR-0021, then contracts `P6-03` | `dev-sim`: scenario specs and families ‖ object/environment library, then task controllers; `dev-pipeline`: caption templates, event check; `dev-ml`: `mjcf_entities` filter; `dev-search`: shaping ‖ router, then presets → variation search; `dev-api`: API/CLI/UI | `bench-diverse-tiny`; `bench-diverse` under the heavy lock; one review; acceptance script; G6 |
| 7 (planned, D-071) | user go `P7-00`; `architect`: ADR-0023, then contracts `P7-02`; orchestrator hotspot edits `P7-03` | W1 `dev-ml`: provider ‖ mock; `dev-sim`: camera and keyframe renderer ‖ ER store; `dev-search`: media mapper; `evaluator`: `visual-v1` queries. W2 `dev-ml`: guard and batch; `dev-pipeline`: ground truth, then runner ‖ scorer ‖ audit; `dev-ltr`: ER judge; `dev-api`: media route, then CLI | closure review `P7-RV1`; core review `P7-RV2`; paid runs one at a time by the orchestrator (pilot, full bench, judge, audit, media); analyses by `evaluator`; trust policy; `P7-GO2`; conditional waves; `P7-EV`; reports; G7 |
| 8 (proposed, D-089) | user go `P8-00`; `architect`: ADR-0024, then contracts `P8-C1`; orchestrator hotspot edits `P8-C2`, `P8-C4` | W1 `evaluator`: tasks, gold, oracle policies (independent of the generator) ‖ `dev-api`: validator, then interpreter ‖ SDK (catalog, retrieval, telemetry) ‖ workspace and runtime; `dev-search`: only conditional gap fixes; `reviewer`: closure review before any model-written code runs. W2 `dev-ml`: mock and local generator; `dev-api`: generator loop, router, bench harness; local model runs hold the heavy lock | mock tier everywhere in tests; the counted look runs once per system; subagents never use the API tier (an API arm is an orchestrator task after Q-19) | two reviews (runtime safety, generation and bench); the G8 acceptance script |
