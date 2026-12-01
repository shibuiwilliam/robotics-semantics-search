# Tasks — Phase 5

Back to the hub: [PLAN.md](../../PLAN.md)

## Phase 5 — Optional scale-out (each item independent; none required for the local product)
Started on the user's instruction (D-042) although G3 is not closed and G4 is FAIL; neither gate changes and all profiles keep serving RRF. Scope and approvals: D-043.

Wave plan: W0 (P5-00, P5-01 contracts) -> W1 (P5-A1+A2, P5-B1, P5-C1, P5-D1 in parallel, disjoint paths, shared tree) -> W2 (P5-A3, P5-E1) -> P5-RV reviews and fix loop -> P5-EV evaluation -> P5-DOC -> G5. `P5-B2` was dropped on 2026-12-01 (D-047).

| ID | Task | Agent | Deps | Size | Acceptance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P5-00 | Start Phase 5: record D-042 and D-043, add the optional extras and markers (single-writer), add `docker-compose.yml` with pinned images | orchestrator (O) | | S | `uv lock` adds packages without changing existing versions; the three services are healthy on loopback with outbound reporting off | DONE |
| P5-01 | ADRs for Phase 5 (Vespa backend and native ranking; S3 lake, log sink, orchestration, MJX backend), settings and schema contracts, layer placement of new code | architect (S) | P5-00 | M | ADRs accepted; contracts frozen; unit schema, settings and layering tests pass; `lint-imports` kept | DONE |
| P5-A1 | Vespa application package under `vespa_app/` and its deployment helper (ADR-0014) | dev-ml (S) | P5-01 | M | deploys to Docker Vespa twice (second is a no-op); schema parity test with `SegmentDocument` passes | DONE |
| P5-A2 | `index/vespa_backend.py` passing the same backend contract suite | dev-ml (S) | P5-A1 | L | the whole contract suite passes against Vespa with no weakened assertion | DONE |
| P5-A3 | Native LightGBM execution in Vespa with parity to the Python ranker | dev-ltr (S) | P5-A2 | M | scores equal the Python path within 1e-6 on exported models; features still come only from `ltr/features.py` | DONE |
| P5-B1 | `mjx` Pass 1 backend (ADR-0018): Franka box scenes, CPU JAX, same Zarr and catalog contract; every other scene refused | dev-sim (S) | P5-01 | L | ADR-0018 task contract: `mjx` tests pass on CPU; one shared contract assertion for both engines; refusals write nothing; bench-tiny fingerprint unchanged | DONE |
| P5-B2 | GPU acceptance of the MJX backend on a Linux CUDA host | dev-sim (S) | P5-B1 | M | gpu-marked tests pass on the CUDA host | DROPPED |
| P5-C1 | S3 through `StorageURI` against SeaweedFS (ADR-0015, D-043) | dev-sim (S) | P5-01 | L | ADR-0015 task contract: `s3` pipeline test equals the local run on bench-tiny Pass 1 and 2 rendered; fault tests; local fingerprint unchanged | DONE |
| P5-D1 | ClickHouse mirror of the local search and feedback logs (ADR-0016) | dev-ltr (S) | P5-01 | M | ADR-0016 task contract: `clickhouse` round trip equals the local readers; sink failures never affect serving or the local log | DONE |
| P5-E1 | Dagster orchestration of the CLI stages and the Phase 5 CLI and server wiring (ADR-0017) | dev-api (S) | P5-A2, P5-B1, P5-C1, P5-D1 | L | ADR-0017 task contract: a scheduled run equals the manual smoke run (fingerprint and index documents), negative control unequal, telemetry off | DONE |
| P5-RV | Independent reviews of the Phase 5 diff and fix loop (at most two cycles) | reviewer (S) | P5-A3, P5-B1, P5-C1, P5-D1, P5-E1 | M | no open blocker or major finding | DONE |
| P5-EV | Evaluation: Vespa versus local backend (recall agreement, latency), native scoring parity on real candidates, scale-out smoke runs | evaluator (S) | P5-RV | M | numbers, commands and load state recorded: raw output and scripts under `data/reports/p5/`, summary in `docs/benchmarks.md` (report.md not written, the evaluator's write was refused) | DONE |
| P5-DOC | `docs/phase5-scaleout.md`, `docs/benchmarks.md`, README, CLAUDE.md status line and repository notes | orchestrator (O) | P5-EV | S | doc tests pass; every number traces to a command | DONE |
| G5 | Phase 5 closing check: every item's acceptance verified from raw output by the orchestrator, full quality gates on the final tree | orchestrator (O) | P5-DOC | S | all item rows DONE with evidence in the log (P5-B2 dropped by the user, D-047); ruff, format, pyright, lint-imports and the test suites pass | DONE |
