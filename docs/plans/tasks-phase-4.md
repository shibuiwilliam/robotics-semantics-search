# Tasks — Phase 4

Back to the hub: [PLAN.md](../../PLAN.md)

## Phase 4 — Feedback loop, still local (Gate G4)
Depends on G3.

| ID | Task | Agent | Deps | Size | Acceptance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P4-01 | ADR-0008: position-bias propensity model (parametric examination curve vs randomized top-k swaps) and clipping rules | architect (S) | G3 | S | ADR states estimator, clipping, and the experiment needed to fit it | TODO |
| P4-02 | `routes_feedback.py`: impression, play, bookmark, export events keyed by `query_id`; Parquet feedback log | dev-api (S) | G3 | M | events join to feature logs by `query_id`; malformed events rejected | TODO |
| P4-03 | Dataset export (`/v1/export`): Parquet, HDF5, LeRobot-style episodes — verify the current LeRobot format specification before implementing | dev-api (S) | P4-02 | L | exported datasets round-trip and validate against the documented schema of each format | TODO |
| P4-04 | `ltr/labeler.py` Tier 3: feedback joined to impressions with IPW sample weights | dev-ltr (S) | P4-01, P4-02 | M | weights clipped per ADR-0008; unit tests on a synthetic click model | TODO |
| P4-05 | Minimal static web UI (A-6): query box, profile selector, filters, result list with video and telemetry plot, bookmark and export buttons | dev-api (S) | P4-02 | M | Playwright smoke test passes (dev extra); UI works with the API bound to 127.0.0.1 only | TODO |
| P4-06 | `robosearch retrain` with MLflow promotion gate that blocks regressions | dev-ltr (S) | P4-04 | M | a deliberately degraded model is refused promotion; a better one is promoted | TODO |
| P4-07 | A/B split by profile-model version in the orchestrator via the Reranker registry | dev-search (S) | P4-06 | S | traffic split is deterministic per query_id; assignments logged | TODO |
| P4-08 | Simulated-user session generator with a known click model | evaluator (S) | P4-02 | M | generated logs retrain a model that recovers the click model's ranking preference | TODO |
| RV-4 | Review Phase 4 | reviewer (S) | P4-03, P4-05, P4-07, P4-08 | M | findings fixed or recorded | TODO |
| G4 | **Gate G4** | test-runner (H) | RV-4 | S | scripted simulated-user session produces logs that retrain a model passing the Phase 3 gate; promotion blocks on regression | TODO |

