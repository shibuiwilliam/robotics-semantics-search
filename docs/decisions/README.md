# Architecture Decision Records

An ADR records one decision that is hard to reverse, or that needs measured evidence to justify: a component choice, a process model, a metric definition, or a deviation from the spec. ADRs live in this directory. The template is [TEMPLATE.md](TEMPLATE.md).

## When to write one

- A spike or bake-off has produced numbers that pick a component (CLAUDE.md section 7, Phase 2 spikes; section 4.5 model choice). The ADR records the numbers and the choice.
- A choice changes a model, revision or dimension in `configs/providers.yaml`. CLAUDE.md section 9.2 requires an ADR or bake-off note with a re-index plan.
- A spec-level decision is made that the spec does not yet cover (for example, ADR-0001 for the `Reranker` injection after PLAN D-001).
- A metric or label definition needs to be fixed before it is reported (ADR-0009, ADR-0008).

Small implementation choices do not need an ADR; record them in the code or in docs/plans/decisions.md if they affect the plan.

Per CLAUDE.md section 10.3, the `architect` agent writes files here. Other agents do not.

## Naming and status

- File name: `NNNN-short-title.md`, where `NNNN` is the registry number from the table below. Numbers are never reused.
- Status values for an ADR file: `proposed` (under review), `accepted` (in force), `superseded` (replaced; the file names its successor).
- Registry-only status values: `planned` (no file yet), `being written in <task id>` (file in progress).

## ADR registry

Copied from the ADR registry line in PLAN.md. Update the status column when a file is added.

| Number | Title | Owner task | Status |
| :--- | :--- | :--- | :--- |
| 0001 | [Reranker injection (L4 never imports L5)](0001-reranker-injection.md) | P0-04 | accepted |
| 0002 | [Local index stack](0002-local-index-stack.md) | P2-S1 | accepted |
| 0003 | [Embedders (model id and revision per task)](0003-embedders.md) | P2-S2 | accepted |
| 0004 | [Captioner (local VLM, optional) and caption post-check](0004-vlm-captioner.md) | P2-S3 | accepted |
| 0005 | [Router LLM (rules-only for Phase 2; LLM fallback optional and parked)](0005-router-llm.md) | P2-S4 | accepted |
| 0006 | [Time-series encoder (weight-free summary statistics)](0006-time-series-encoder.md) | P2-S5 | accepted |
| 0007 | [macOS render process model](0007-macos-render-process-model.md) | P1-S1 | accepted |
| 0008 | [Position-bias propensity, Tier 3 labels and IPW training](0008-position-bias-ipw.md) | P4-01 | accepted (2026-11-29; addendum A1 2026-11-29: E-B26 chose S2, Tier 3 builder rules) |
| 0009 | [Evaluation metrics and the G3 decision rule](0009-evaluation-metrics.md) | P3-12 | accepted (as written; addendum A1 for the empty-pool limit, PLAN D-029; D6 and D4 revised by ADR-0012) |
| 0010 | [RecallRequest, QueryVectorKey and the candidate/log contract](0010-recall-request-and-candidate-contract.md) | P0-17 | accepted (addenda 2026-11-28 backend contract, 2026-11-29 Phase 3 query-by-example/default filters/DTW hook) |
| 0011 | [Tier 2 judge (local Qwen2.5-7B-Instruct-4bit, prompt v2s, partitioned cache)](0011-tier2-judge.md) | P3-05, P3-06 | accepted |
| 0012 | [G3 revision rev1 (ship only profiles that earn a model; Tier 2 as a harm guard)](0012-g3-revision-rev1.md) | G3 / P3-14 (Q-7) | accepted (user decision 2026-11-29; revises ADR-0009 D6 and D4; addendum 2026-11-29: three more approved deviations, PLAN D-037) |
| 0013 | [Feedback contract, candidate promotion gate, automatic demotion and A/B serving](0013-feedback-loop-and-promotion.md) | P4-01 | accepted (2026-11-29, user decisions PLAN D-038; amends ADR-0012 D-1 and D-8; addendum 2026-11-29 on the D-12 Host check, pending the user) |
| 0014 | [Vespa backend (exact contract, client-side lexical statistics, native model parity)](0014-vespa-backend.md) | P5-01 | accepted |
| 0015 | [Data lake on S3-compatible storage through StorageURI](0015-s3-lake.md) | P5-01 | accepted |
| 0016 | [ClickHouse as an optional mirror of the local serving logs](0016-log-mirror-clickhouse.md) | P5-01 | accepted |
| 0017 | [Dagster as an optional scheduler of the CLI stages](0017-dagster-orchestration.md) | P5-01 | accepted |
| 0018 | [MJX Pass 1 backend (Franka box scenes only, refusal otherwise)](0018-mjx-pass1-backend.md) | P5-01 | accepted |
| 0019 | [Second Phase 4 iteration (G4 scope, null-model condition, Japanese baseline, anomaly data and features, fresh set)](0019-phase4-iteration-2.md) | P4-13 | accepted (2026-12-02; addendum 2026-12-03: P4-15 decisions, stricter trainer-config check at the gate, D-4 and D-10 clarifications, negative-control risk disclosed) |
| 0020 | [Validity condition of the G3 latency measurement (host CPU before each profile instead of load average)](0020-g3-latency-validity.md) | G3 (D-059, D-060) | accepted (2026-12-04, option B by the user's decision D-060; implementation after P4-17) |
| 0021 | [Lean scenario model and minimal search changes (scenario catalog, entity filter, use-case presets, variation search, deterministic G6 checklist)](0021-lean-scenarios-and-use-case-search.md) | P6-01 | accepted (2026-12-05, D-065 within D-063) |
| 0022 | Use-case search (separate ADR) | P6-02 | not used (merged into 0021, D-063) |
| 0023 | [Embodied reasoning integration with Gemini Robotics ER 2 (partitions, guard and batch reservations, ground-truth definitions, trust policy, ER judge, annotation audit, media query, deterministic G7 checklist)](0023-embodied-reasoning-er2.md) | P7-01 | accepted (2026-12-18, D-075 within D-071 to D-074; addenda 2026-12-19 P7-01a, P7-RV2a (legacy fingerprint, config digests, guard and CLI protocol, D-11 additions) and P7-E0 (conditional scope after P7-GO2 D-080: `agentic/` layer and contracts, E1 paired experiment, E2 ER-planned rollouts and `bench-erplan`, K caption overlay `bench-diverse-er`, per-run approvals and budgets) proposed, appended; P7-RV3a (from the P7-RV3 reviews: K stage through `reason_json_detailed`, overlay deviations, scenario round-robin slot order, per-kind surface band, `ERPlanRecord` `er-plan-v2` slot binding, E1 definitions, frame labels without realised time, leakage audit scope, resume and provider-failure rules) proposed, appended; further addenda: P7-A9 trust policy (accepted 2026-12-21) and P7-D4 media trust (proposed); addendum 2026-12-23 P7-K2 A-67 to A-69: the Coder as a local cross-check judge, D-097, recorded as the user's decision, validity check proposed; addendum 2026-12-23 A-70: P7 closing facts (E5c ran, E5b deferred, base run only, caption scope, B-91 finding, K2 report location), no status word changed) |
| 0024 | [Code as Search Policies (CaSP: PolicyPy interpreter without exec, read-only SDK and Capability Registry, layer contracts C14 to C16, `casp_gen` provider task, partitions, pre-registered evaluation against physics ground truth, invariants 16 to 18)](0024-code-as-search-policies.md) | P8-01 | accepted (2026-12-22, D-092: the lite scope D-13 confirmed and in force, one-time approval of the local runs within an 8 hour envelope, Q-19 to Q-22 stand as the defaults; invariants 16 to 18 accepted, to be applied to CLAUDE.md section 8 by the orchestrator at P8-C2; the deferred full-scale plan stays deferred, B-98; addenda 2026-12-22 D-6a pinned generator, and 2026-12-23 D-14 to D-18: `casp-gen-v2` partition pins, interpreter pin move after P8-V1, 4 hour model-time cap D-096, P8-B3a scorer rules (confirmed by the user 2026-12-23, D-098), C15 tightened; addendum 2026-12-23 D-19: G8 closing facts, counted look and input-difference finding, D-15 read-surface question and D-17 confirmed, two location corrections) |
