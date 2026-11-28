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
| 0002 | Local index stack | P2-S1 | planned |
| 0003 | Embedders (model id and revision per task) | P2-S2 | planned |
| 0004 | Captioner (local VLM) | P2-S3 | planned |
| 0005 | Router LLM | P2-S4 | planned |
| 0006 | Time-series encoder | P2-S5 | planned |
| 0007 | [macOS render process model](0007-macos-render-process-model.md) | P1-S1 | accepted |
| 0008 | IPW propensity model | P4-01 | planned |
| 0009 | Evaluation metrics (diversity score, corrupted rate) | P3-12 | planned |
| 0010 | [RecallRequest, QueryVectorKey and the candidate/log contract](0010-recall-request-and-candidate-contract.md) | P0-17 | accepted |
