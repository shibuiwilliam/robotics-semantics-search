# PLAN.md — RoboSearch Delivery Plan, Task Board & Progress Log

This file is the **single source of truth for what to build next, who builds it, and how far along we are**. The spec lives in `CLAUDE.md` (architecture, invariants, gates); rationale in `IDEATION.md`. If this file and `CLAUDE.md` disagree about *what* the system is, `CLAUDE.md` wins; about *what to do next*, this file wins.

- **Maintainer:** the orchestrator (main session) only. Subagents never edit this file or `docs/plans/**` (they are a single-writer hotspot, CLAUDE.md §10.3); they report, the orchestrator records.
- **Created:** 2026-11-27. **Reference machine:** Apple M5 Max / 128 GB / macOS 27 (CLAUDE.md §2.1).

---

## Plan files

| File | Contents | Who writes |
| :--- | :--- | :--- |
| [PLAN.md](PLAN.md) | Hub: this file, dashboard, roadmap and critical path, ADR registry | orchestrator |
| [docs/plans/README.md](docs/plans/README.md) | Index of the plan files, single-writer rule, size policy, section map | orchestrator |
| [docs/plans/handoff.md](docs/plans/handoff.md) | Resume here: current state, blocked rows, waiting decisions, resume commands, local-only state | orchestrator |
| [docs/plans/process.md](docs/plans/process.md) | Status vocabulary, task row format, orchestrator loop, Definition of Done | orchestrator |
| [docs/plans/assumptions.md](docs/plans/assumptions.md) | Assumptions in force (A-1 to A-12) | orchestrator |
| [docs/plans/tasks-phase-0.md](docs/plans/tasks-phase-0.md) | Task board of Phase 0 (Gate G0) | orchestrator |
| [docs/plans/tasks-phase-1.md](docs/plans/tasks-phase-1.md) | Task board of Phase 1 (Gate G1) | orchestrator |
| [docs/plans/tasks-phase-2.md](docs/plans/tasks-phase-2.md) | Task board of Phase 2 (Gate G2) | orchestrator |
| [docs/plans/tasks-phase-3.md](docs/plans/tasks-phase-3.md) | Task board of Phase 3 (Gate G3) | orchestrator |
| [docs/plans/tasks-phase-4.md](docs/plans/tasks-phase-4.md) | Task board of Phase 4 (Gate G4) | orchestrator |
| [docs/plans/tasks-phase-5.md](docs/plans/tasks-phase-5.md) | Task board of Phase 5 (optional scale-out) | orchestrator |
| [docs/plans/tasks-phase-6.md](docs/plans/tasks-phase-6.md) | Task board of Phase 6 (scenario diversity and use-case search; complete, Gate G6) | orchestrator |
| [docs/plans/tasks-phase-7.md](docs/plans/tasks-phase-7.md) | Task board of Phase 7 (embodied reasoning with Gemini Robotics ER 2; planned, Gate G7) | orchestrator |
| [docs/plans/tasks-phase-7b.md](docs/plans/tasks-phase-7b.md) | Task board of Phase 7, part 2: conditional waves K, E1, E2 (go given 2026-12-19, D-080) | orchestrator |
| [docs/plans/tasks-phase-8.md](docs/plans/tasks-phase-8.md) | Task board of Phase 8 (Code as Search Policies for robotics data; proposed 2026-12-22, Gate G8) | orchestrator |
| [docs/plans/backlog.md](docs/plans/backlog.md) | Unscheduled ideas | orchestrator |
| [docs/plans/backlog-2.md](docs/plans/backlog-2.md) | Backlog continued (B-85 onwards; backlog.md is full) | orchestrator |
| [docs/plans/decisions.md](docs/plans/decisions.md) | Decisions and spec issues found during planning (D-001 to D-057) | orchestrator |
| [docs/plans/decisions-2.md](docs/plans/decisions-2.md) | Decisions continued (D-058 to D-095) | orchestrator |
| [docs/plans/decisions-3.md](docs/plans/decisions-3.md) | Decisions continued (D-096 onwards) | orchestrator |
| [docs/plans/risks.md](docs/plans/risks.md) | Risk register, blockers, decisions requested from the user | orchestrator |
| [docs/plans/log-phase-0.md](docs/plans/log-phase-0.md) | Progress log of Phase 0, append-only | orchestrator |
| [docs/plans/log-phase-1.md](docs/plans/log-phase-1.md) | Progress log of Phase 1, append-only | orchestrator |
| [docs/plans/log-phase-2.md](docs/plans/log-phase-2.md) | Progress log of Phase 2, append-only | orchestrator |
| [docs/plans/log-phase-3.md](docs/plans/log-phase-3.md) | Progress log of Phase 3, append-only | orchestrator |
| [docs/plans/log-phase-4.md](docs/plans/log-phase-4.md) | Progress log of Phase 4, append-only | orchestrator |
| [docs/plans/log-phase-5.md](docs/plans/log-phase-5.md) | Progress log of Phase 5, append-only; `--log` appends to the newest `log-phase-N.md` | orchestrator |
| [docs/plans/log-phase-6.md](docs/plans/log-phase-6.md) | Progress log continued (2026-12-04 to 2026-12-05) | orchestrator |
| [docs/plans/log-phase-7.md](docs/plans/log-phase-7.md), [log-phase-7-2.md](docs/plans/log-phase-7-2.md) | Progress log of Phase 7 (2026-12-18 onwards; part 2 from 2026-12-19, size split); `--log` appends to the newest part | orchestrator |

---

## 0. How to use this file

The full process (status vocabulary, task row format, orchestrator loop, Definition of Done) is in [docs/plans/process.md](docs/plans/process.md). The four rules that matter most:

- **Statuses are evidence-based:** `DONE` is set only after the orchestrator verifies the acceptance from raw command output.
- **Task rows have exactly 7 cells** (`| ID | Task | Agent | Deps | Size | Acceptance | Status |`), with no `|` inside a cell.
- **After every edit** run `python3 scripts/plan_status.py --check` (must exit 0), then `python3 scripts/plan_status.py --update` to refresh the dashboard.
- **Commits only when the user asks.**

---

## 1. Dashboard

<!-- DASHBOARD:START -->
_Auto-generated by `scripts/plan_status.py --update` on 2026-12-23; do not edit by hand._

| Phase | Total | DONE | DOING | BLOCKED | TODO | Progress |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 32 | 32 | 0 | 0 | 0 | 100% |
| 1 | 23 | 23 | 0 | 0 | 0 | 100% |
| 2 | 34 | 34 | 0 | 0 | 0 | 100% |
| 3 | 31 | 31 | 0 | 0 | 0 | 100% |
| 4 | 30 | 30 | 0 | 0 | 0 | 100% |
| 5 | 13 | 13 | 0 | 0 | 0 | 100% |
| 6 | 22 | 22 | 0 | 0 | 0 | 100% |
| 7 | 72 | 66 | 0 | 0 | 6 | 91% |
| 8 | 29 | 29 | 0 | 0 | 0 | 100% |
| **all** | 286 | 280 | 0 | 0 | 6 | 97% |

**DOING:** none

**BLOCKED:** none

**Ready queue (1):** all dependencies DONE, status TODO

- `P7-E5` (orchestrator (O), M) Paid E runs: paired-seed agent experiments with and without RoboSearch tools, and the `bench-erplan` corpus (about 300 episodes, heavy lock for simulation and rendering)
<!-- DASHBOARD:END -->

**Current focus:** (2026-12-04) **All phase gates G0 to G5 are passed** (G5 with reduced scope, D-047). G3 closed with a valid latency measurement under rule `adr-0020-v1` (ADR-0020, D-059 to D-061) and the ADR-0012 rev1 quality verdict; G4 passed in the second Phase 4 iteration (ADR-0019, Addenda 2026-12-03 and 2026-12-04; fresh set `bench-gate2`, eval set `b4584d01a1d85edc`, single counted look: `sensor_anomaly_debug` PASS rev1 plus condition Z, promoted; negative control refused). Serving: `sensor_anomaly_debug` LTR, the other three profiles RRF. That work is committed and merged into `main` (see handoff). Open follow-ups are backlog items (B-58 to B-64). **Phase 6 (scenario diversity and use-case search) is COMPLETE: gate G6 passed 2026-12-05** (D-063 lean scope; section 3 below, [tasks-phase-6.md](docs/plans/tasks-phase-6.md), [docs/phase6-scenarios.md](docs/phase6-scenarios.md)). Follow-ups are backlog B-65 to B-74. **(2026-12-18) Phase 7 (embodied reasoning with Gemini Robotics ER 2) is STARTED** (D-071 to D-076; section 4 below, [tasks-phase-7.md](docs/plans/tasks-phase-7.md), design [docs/spec/phase7-embodied-reasoning.md](docs/spec/phase7-embodied-reasoning.md), ADR-0023 accepted): the user's instruction of 2026-12-18 released the core scope without paid calls (D-075); 14 of 52 rows are DONE (contracts, guarded provider, mock, guard batch extension, lake store, camera geometry, ground truth, ER judge, media planner, baseline, `visual-v1`); **no paid call has been made**; work paused by the user on 2026-12-18 and resumes the next day (handoff section 1). **To resume work, read [docs/plans/handoff.md](docs/plans/handoff.md) first.**

**Lessons carried from Phases 0 and 1 (apply to every later phase):**
- Reviews found real defects in every round, mostly in concurrency, safety and spec gaps; keep independent read-only reviewers, hand-written mutation testing for safety-critical code, and orchestrator-run probes before marking `DONE` (agent reports were right on structure but twice wrong on root causes).
- Agents write tests first and show them failing; the orchestrator re-runs probes, never only the agent's tests. Verify env hygiene (tests must leave `os.environ`, the repo and `~/.cache` untouched).
- Safety-critical modules (API guard, locks, manifests) get closure review after fixes; policy D-017 limits later rounds to blockers/majors.
- Phase 1: independent mutation testing found real test gaps in safety paths (resume adoption checks, commit ordering, fingerprint coverage, outcome labels); a correctness review found a label/flag contradiction and a missing-identity-input bug that all green tests had missed; write regression tests before fixes and keep the orchestrator's own end-to-end probes (they caught the Pass 1/Pass 2 row-0 time bug). Beware env-dependent tests (a real `~/.cache` lock file broke a Phase 0 unit test) and foreign CPU load when timing.
- Resource governance worked: at most 4 writers; heavy jobs via the machine-wide lock; the laptop load average reached ~50 with parallel test runs, so keep timing assertions generous.

---

## 2. Roadmap & Critical Path

```text
P0 contracts ─► P1 generation+lake ─► P2 annotation + local hybrid search ─► P3 DTW + LTR ─► P4 feedback loop ─► P5 optional scale-out
 (G0)             (G1)                  (G2)                                  (G3)            (G4)               (user go)
                                                                                                    └─► P6 scenario diversity + use-case search
                                                                                                         (G6 passed 2026-12-05, lean scope D-063)
                                                                                                         └─► P7 embodied reasoning (Gemini Robotics ER 2)
                                                                                                              (planned 2026-12-18, D-071; gate G7)
                                                                                                              └─► P8 Code as Search Policies (CaSP)
                                                                                                                   (proposed 2026-12-22, D-089; gate G8; waits for the user's go Q-18)
```
- **Phase 7 critical path:** `P7-00 → P7-01 → P7-02 → P7-S1 → P7-A1 → P7-A2 → P7-A4 → P7-A5 (paid pilot) → P7-A6 (paid full run, after P7-RV2) → P7-A8 → P7-A9 (trust policy) → P7-D3 / P7-GO2 → P7-EV → P7-DOC → G7`. The trust policy gates every consumer of ER output (media-query hard filters, the conditional waves).
- **Critical path:** `P0-02 → P0-04 → CP-0 → P1-S1 → P1-10 → P1-15 → P2-S2/S3 → P2-10 → P2-15 → G2 → P3-01 → P3-09 → P3-12 → P3-14 → G3`. Everything else is scheduled around it.
- **Parallelizable early:** `P2-S1` (index spike) needs only fixtures, so it runs during Phase 1; `P0` wave 0B and Phase 1 storage tasks are independent of each other.
- **Highest technical risks to retire first:** macOS GLFW rendering in spawned workers (`P1-S1`), controller success/failure balance (`P1-07a`), local index capabilities (`P2-S1`), local VLM faithfulness (`P2-S3`).

| Milestone | Gate | Meaning |
| :--- | :--- | :--- |
| M0 | G0 | Contracts frozen, clean `uv sync` on macOS, agent harness in place |
| M1 | G1 | Reproducible, synchronized 500 Hz + 30 fps data lake; measured capacity/throughput |
| M2 | G2 | Local hybrid search MVP (RRF + NMS) satisfying backend contract tests |
| M3 | G3 | Exact DTW + per-profile LTR beating RRF on independent labels; SLAs met |
| M4 | G4 | Closed feedback loop with guarded model promotion |
| M5 | (user go) | Optional: Vespa, MJX/Warp on CUDA, S3, ClickHouse, orchestration |
| M6 | G6 | Scenario-diverse corpora (7 scenarios, 5 object shapes, environment parts, controller styles, variation families) and use-case search (presets, per-episode cap, variation search) with no document schema change, passing a deterministic checklist |
| M7 | G7 | Gemini Robotics ER 2 calibrated against physics ground truth (ER-Sim-Bench with a trust policy), a vision-only Tier 2 judge with an agreement report, an annotation audit and image/video queries, all guarded, offline-reproducible and with no schema change; captions and agents only if the user approves them at `P7-GO2` |
| M8 | G8 | Code as Search Policies measured: a validated interpreter, a read-only Search SDK with a Capability Registry, evidence with deterministic physics checks, a pre-registered evaluation (CaSP-Bench, oracle arm, baselines B1 to B6, ablations, red team) reported with intervals, negative results included; no schema, manifest or served-model change |

---

## 3. Phase 6 plan (complete, G6 passed 2026-12-05, lean scope)

**Goal:** generate data of many different patterns with MuJoCo and serve search that varies with the scene and the use case. **User directive (D-063): add data wherever possible, keep the search-index change minimal, cut development and verification work.** Ideation: `IDEATION.md` (last Q&A, section 8 is the lean revision); design: [docs/spec/phase6-scenarios.md](docs/spec/phase6-scenarios.md) (§4.7) and [docs/spec/build-blueprint.md](docs/spec/build-blueprint.md) (§7 Phase 6); board: [tasks-phase-6.md](docs/plans/tasks-phase-6.md) (21 active rows, 9 dropped).

- **No document schema change.** A manifest schema bump would make every legacy index, including the frozen `bench-medium`, refuse to open. Variety rides on existing fields: scenarios are new `task_type` values, object shapes and environment parts are `mjcf_entities` names, material, controller style, distractor count and variation-family ids are `controller_params` keys plus caption words.
- **Data (most of the work):** 7 scenarios (`pick_and_place`, `lift_and_hold_with_disturbance`, `cluttered_pick`, `bin_place`, `shelf_place`, `stack`, `push_slide`), 5 object shapes, material classes, bin, shelf, obstacles and distractors, controller styles as DR sub-ranges, one-factor sweeps and cross-robot twins; only `push_slide` needs a new controller. Corpora: `bench-diverse-tiny` (CI) and `bench-diverse` (about 6,000 episodes, about 1 h and 19 GB, approved).
- **Search (minimal):** the only index change is an exact `mjcf_entities` filter on both backends; router glossary entries; use-case presets as YAML (`qa_failure_triage`, `controller_debug`, `dataset_curation`, `sim_to_real_match`, `scene_browse`, `device_recall`); `max_per_episode` and same-episode exclusion; `keep`/`vary` on `/v1/similar`; a UI preset selector.
- **Verification (deterministic):** unit and contract tests, one review with at most one fix cycle, one acceptance script on `bench-diverse` plus the legacy regression on `bench-medium`. No Tier 2 run, no LTR retraining, no fresh gate set, no counted look; served models unchanged.
- **Dropped to backlog (B-65 to B-69):** fault overlay, third arm, peg insertion and new event/phase/failure vocabulary, dedicated schema fields, facets, episode grouping, a separate variations route, Tier 2 and LTR for the new axes.

---

## 4. Phase 7 plan (planned 2026-12-18, D-071; STARTED 2026-12-18 on the core scope without paid calls, D-075; 2026-12-19: all code rows of the core scope and of the conditional waves K, E1, E2 are DONE and reviewed (54 of 72 rows), the paid runs wait for the user's price entry and per-run approvals, see handoff.md)

**Goal:** extend RoboSearch with Gemini Robotics ER 2 (`gemini-robotics-er-2-preview`, API-only, preview) as `ENHANCEMENT.md` proposes. **Thesis:** calibrate ER against the physics ground truth every episode has, then use the calibrated ER only where ground truth does not exist or judgement is needed. Design: [docs/spec/phase7-embodied-reasoning.md](docs/spec/phase7-embodied-reasoning.md) (§4.8) and [docs/spec/build-blueprint.md](docs/spec/build-blueprint.md) (§7 Phase 7); board: [tasks-phase-7.md](docs/plans/tasks-phase-7.md) (48 rows, gate G7).

- **Design (development):** contracts (`schemas/er.py`, `EmbodiedReasoner`, ER settings tasks) and ADR-0023 first; then the guarded `gemini_api` ER provider, the ER mock with ground-truth oracle, batch reservations in the guard, ER lake records, camera geometry and selective keyframe rendering (workstream F).
- **ER-Sim-Bench (A, the core):** ground truth from segmentation, depth, contacts, events and goals; 200 stratified rendered `bench-diverse` episodes; pointing, boxes, counts, contact points, trajectories, outcome, completion and failure moments, progress, counterfactual family pairs; ablations and the local Qwen2-VL-2B baseline; the result is a trust policy that decides where ER may be a hard filter, a soft boost, a pseudo label or audit only.
- **Uses (B, C1, D1):** a vision-only Tier 2 judge (`er-v`, information-independent of Tier 1) with the agreement study against the local 7B and a hand-written `visual-v1` query set; an audit of physics annotations by ER second opinion (labels never changed); `POST /v1/search/media` with a deterministic plan mapping and a SigLIP2-only fallback.
- **Verification:** hermetic tests with the ER mock; closure review of the provider and guard; one core review before the full paid runs; the G7 acceptance script (offline report reproducibility, ledger reconciliation, unchanged legacy artefacts and served models).
- **Reports:** calibration, judge, audit and media reports under `data/reports/p7/`; the ER-Sim-Bench technical report `docs/er-sim-bench-report.md`; the user guide `docs/phase7-embodied-reasoning.md`; measured tokens, latency and cost in `docs/benchmarks.md`.
- **Paid runs:** orchestrator only, one at a time, each with a dry run and (above $1 or 1,000 calls) the user's approval; estimated core spend about $85 (about $50 with batch). Key `GEMINI_API_KEY` from `.env` (D-072); prices entered by the user.
- **Conditional (second go `P7-GO2`):** ER captions as an index-time overlay into a new index name, simulation-only agents with RoboSearch tools, ER-planned rollouts (`bench-erplan`). **Out of scope (backlog B-75 to B-81):** real-robot data (Phase 9 candidate, D-090), LTR retraining with ER labels, Live API demo, ER-derived features, real2sim scenario synthesis, publishing ER outputs, further local VLMs.

---

## 5. Phase 8 plan (lite first iteration COMPLETE, gate G8 passed 2026-12-23, D-100; originally PROPOSED 2026-12-22, D-089; redesigned LITE on the user's request, D-091)

**Goal:** test whether letting an LLM write a bounded, validated program over a typed search SDK (Code as Search Policies, CaSP) beats one-tool-call-per-turn agentic search on compositional questions about robotics data, at equal budget and with no loss on simple queries. The idea comes from the user's survey [docs/code_as_search_policies.md](docs/code_as_search_policies.md) (2026-12-22); the project-specific design is [docs/spec/phase8-code-as-search-policies.md](docs/spec/phase8-code-as-search-policies.md) (CLAUDE.md §4.9, proposed), the decision record is ADR-0024 (proposed), the tasks are [docs/plans/tasks-phase-8.md](docs/plans/tasks-phase-8.md). **First iteration (lite, §4.9.0):** 26 open rows (24 dropped rows kept as DROPPED), local generator only, systems B1, B4, P (one-shot policy with at most 2 repair rounds) and the oracle O, no router, no skills, no API tier, a pilot-scale H1, about 4 to 8 hours of local generation in total; the full-scale design is deferred (backlog B-98).

- **Why here:** every episode has physics ground truth, so gold answers (aggregates, counterfactual twins, quota-constrained curation, event chains, exhaustive coverage) and evidence checks are computed deterministically; the source document's weakest part (an LLM-judged evaluation) is avoided.
- **Design in one paragraph:** new package `casp/` beside `api | agentic`; a Python-subset policy language (PolicyPy) run by an own validated interpreter (generated code is never `exec`-ed); a read-only SDK over the existing orchestrator, catalog, stored facts and telemetry windows with a Capability Registry (exhaustive and cap flags); a workspace of handles so that the model sees summaries, not rows; budgets, STOP file, trace and byte-exact replay; evidence objects with deterministic checks; a complexity router that keeps simple queries on the existing path; a gated skill library last.
- **Verification:** hermetic tests with a scripted mock generator; an **oracle arm** (hand-written policies) measures whether the SDK can express the tasks before any model is tested (H0, go/no-go A); a pre-registered evaluation on a frozen task set (`casp-v1`, one counted look per system) against B1 to B6 (B4 = the same primitives as one-call-per-turn tools); ablations A1 to A8; a red-team set; latency and router break-even; independent gold; two review rows.
- **Cost:** stages 0 to 2 and the main experiment use the mock and the local pinned 7B (no download, no API). An API generator arm is a conditional row that needs a new allowlist line, a price entry, a budget and per-run approval (Q-19).
- **Out of scope:** schema or index changes, any write path, ER-backed primitives in v1, fleet and real-robot scenarios (real-robot data is the Phase 9 candidate B-75), Search IR and compiler (conditional `P8-IR`), a production skill auto-learning loop.
- **Decisions:** Q-19 to Q-22 answered 2026-12-22 (read as the defaults: local only, in-process interpreter with metering, no ER primitives, H1 primary at +10 points and -40 percent tokens, no route); Q-18 redesigned lighter and shorter, still to be confirmed.

## ADR registry

**ADR registry:** 0001 Reranker injection (P0-04) · 0002 local index stack (P2-S1) · 0003 embedders (P2-S2) · 0004 captioner (P2-S3) · 0005 router LLM (P2-S4) · 0006 time-series encoder (P2-S5) · 0007 macOS render process model (P1-S1, accepted) · 0008 position-bias propensity and IPW (P4-01, accepted; addendum A1: E-B26 chose scheme S2) · 0009 evaluation metrics (P3-12, accepted; addendum A1) · 0010 recall request and candidate contract (P0-17, accepted; addenda 2026-11-28 and 2026-11-29) · 0011 Tier 2 judge (P3-05/P3-06, accepted) · 0012 G3 revision rev1 (P4-00, accepted; addendum 2026-11-29) · 0013 feedback loop and promotion gate (P4-01, accepted) · 0014 Vespa backend (P5-01, accepted) · 0015 S3 lake (P5-01, accepted) · 0016 ClickHouse log mirror (P5-01, accepted) · 0017 Dagster orchestration (P5-01, accepted) · 0018 MJX Pass 1 backend (P5-01, accepted) · 0019 second Phase 4 iteration (P4-13, accepted; addenda 2026-12-03 and 2026-12-04) · 0020 G3 latency validity: host CPU before each profile (G3, accepted 2026-12-04, D-060) · 0021 lean scenario model and minimal search changes, with the deterministic G6 checklist (P6-01, accepted 2026-12-05, D-065) · 0022 not used (merged into 0021 by D-063) · 0023 embodied reasoning integration with Gemini Robotics ER 2 (P7-01, reserved; addenda planned at P7-A9 trust policy and P7-E0 conditional scope) · 0024 Code as Search Policies for robotics data (P8-01, proposed 2026-12-22, D-089).
