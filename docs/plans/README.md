# Plan files

Index of the plan files that replaced the former single-file `PLAN.md`. The hub stays at [PLAN.md](../../PLAN.md).

| File | Contents | Who writes |
| :--- | :--- | :--- |
| [PLAN.md](../../PLAN.md) | Hub: dashboard, roadmap and critical path, ADR registry | orchestrator |
| [handoff.md](handoff.md) | Resume here: current state, blocked rows, waiting decisions, resume commands, local-only state; rewritten at the end of each session | orchestrator |
| [process.md](process.md) | Status vocabulary, task row format, orchestrator loop, Definition of Done | orchestrator |
| [assumptions.md](assumptions.md) | Assumptions in force | orchestrator |
| [tasks-phase-0.md](tasks-phase-0.md) ... [tasks-phase-8.md](tasks-phase-8.md) | Task board per phase: rows and gate checklist | orchestrator |
| [backlog.md](backlog.md), [backlog-2.md](backlog-2.md) | Unscheduled ideas (B-85 onwards in part 2; part 1 is full) | orchestrator |
| [decisions.md](decisions.md) | Decisions and spec issues found during planning | orchestrator |
| [decisions-2.md](decisions-2.md) | Decisions continued (D-058 to D-095; decisions.md is full) | orchestrator |
| [decisions-3.md](decisions-3.md) | Decisions continued (D-096 onwards; decisions-2.md is full) | orchestrator |
| [risks.md](risks.md) | Risk register, blockers, decisions requested from the user | orchestrator |
| [log-phase-0.md](log-phase-0.md) | Progress log of Phase 0, append-only | orchestrator |
| [log-phase-1.md](log-phase-1.md) | Progress log of Phase 1, append-only | orchestrator |
| [log-phase-2.md](log-phase-2.md) | Progress log of Phase 2, append-only | orchestrator |
| [log-phase-3.md](log-phase-3.md) | Progress log of Phase 3, append-only | orchestrator |
| [log-phase-4.md](log-phase-4.md) | Progress log of Phase 4, append-only | orchestrator |
| [log-phase-5.md](log-phase-5.md) | Progress log of Phase 5, append-only; later phases get `log-phase-N.md` | orchestrator |
| [log-phase-6.md](log-phase-6.md) | Progress log continued (2026-12-04 to 2026-12-05; log-phase-5.md is full) | orchestrator |
| [log-phase-7.md](log-phase-7.md) | Progress log of Phase 7 (2026-12-18 onwards) | orchestrator |

## Rules

- `PLAN.md` and `docs/plans/**` are one single-writer hotspot. Only the orchestrator writes them. Subagents report; they never edit these files.
- Size policy: each plan file must stay at or below 32 KB. When a file nears the limit, split it (for example, a new `log-phase-N.md` per phase). `python3 scripts/plan_status.py --check` enforces the limit.

## Section mapping (former PLAN.md numbering)

| Former section | Now |
| :--- | :--- |
| §0 How to use this file | [process.md](process.md); a short pointer stays in PLAN.md |
| §1 Dashboard | PLAN.md (the DASHBOARD block is rewritten by `--update`) |
| §2 Roadmap & Critical Path | PLAN.md |
| §3 Assumptions in force | [assumptions.md](assumptions.md) |
| §4 Task Board | `tasks-phase-N.md` (one per phase) and [backlog.md](backlog.md) |
| §5 Decisions & spec issues | [decisions.md](decisions.md); the ADR registry stays in PLAN.md |
| §6 Risks, blockers & decisions | [risks.md](risks.md) |
| §7 Progress log | `log-phase-N.md` (Phase 0: [log-phase-0.md](log-phase-0.md)) |
