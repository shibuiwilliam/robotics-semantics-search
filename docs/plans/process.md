# Plan process

## 0.1 Status vocabulary
`TODO` not started · `DOING` dispatched to an agent (date + agent noted in the log) · `DONE` acceptance **verified by the orchestrator from raw command output** · `BLOCKED` waiting on a decision or resource (also listed in [risks.md](risks.md)) · `DROPPED` abandoned (reason in the log).
Review rows (`RV-n`) and gate rows (`G-n`) are tasks too. A review that finds defects **reopens** the affected task (`DONE → TODO`, with a log line) or adds a fix task with a suffixed id (e.g., `P1-08f1`).

## 0.2 Task row format (machine-parsed)
`| ID | Task | Agent | Deps | Size | Acceptance | Status |` — exactly 7 cells, **no `|` characters inside cells**, deps are explicit comma-separated IDs (no ranges). IDs are never renumbered or reused.
- **Agent** = roster name from CLAUDE.md §10.3 with model `(S)`=Sonnet 5.5, `(H)`=Haiku 5.5, `(O)`=orchestrator.
- **Size:** S ≈ one focused agent run; M ≈ one run plus a fix round; L ≈ likely several rounds — **split it if it stalls**.
- ★ in a task title marks the critical path.

## 0.3 Orchestrator loop
1. Start of session: read [handoff.md](handoff.md), then `python3 scripts/plan_status.py` → ready queue (all deps `DONE`). Read the last 10 lines of the newest progress log (`log-phase-N.md`). At the end of a session, rewrite `handoff.md` to match the boards.
2. Choose a wave: ready tasks whose **owned paths are disjoint**, within caps (≤4 writers, ≤3 helpers, one heavy job at a time — CLAUDE.md §10.6). Set them `DOING`; log `date | IDs | dispatched | agent`.
3. Fan out in **one message**; writers in worktrees when ≥2 are concurrent (§10.5).
4. On return: check `git status`/diff, have `test-runner (H)` re-run the acceptance commands, read the raw output. Only then set `DONE` and log the evidence (command + result + date).
5. Run `python3 scripts/plan_status.py --update` (refreshes the dashboard) and `--check` (must exit 0) after every edit of this file.
6. Plan changes: add rows with new IDs; mark obsolete rows `DROPPED`; never silently delete. Record spec changes in [decisions.md](decisions.md) and `CLAUDE.md` in the same change.
7. When a gate row turns `DONE`: update the status line in `CLAUDE.md`, replace estimates with measured numbers (`docs/spec/capacity.md` = CLAUDE.md §2.4, `docs/benchmarks.md`), and suggest a commit to the user (commits only when asked).

## 0.4 Definition of Done (every task)
- Acceptance column met and **verified** (not merely claimed by the agent).
- `ruff check`, `ruff format --check`, `pyright` (strict) and `lint-imports` clean for touched code; unit tests added for new logic (edge cases per CLAUDE.md §9.1: zero variance, empty arrays, NaN guards).
- Coupling rules (CLAUDE.md §9.2) honoured; no invariant (§8) weakened.
- No API-tier call, large download, or Docker use occurred without user approval (§11).
- Non-trivial work is covered by the next `RV-n` review row.

