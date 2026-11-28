# Tasks — Phase 5

Back to the hub: [PLAN.md](../../PLAN.md)

## Phase 5 — Optional scale-out (each item needs an explicit user go)
Depends on G4. None is required for the product to work locally.

| ID | Task | Agent | Deps | Size | Acceptance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P5-A1 | Vespa application package: `services.xml`, `episode.sd`, `segment.sd` | dev-ml (S) | G4 | M | `deploy_vespa` deploys to Docker Vespa; schema parity test with `SegmentDocument` passes | TODO |
| P5-A2 | `index/vespa_backend.py` passing the same backend contract suite | dev-ml (S) | P5-A1 | L | whole contract suite passes against Vespa | TODO |
| P5-A3 | Native LightGBM execution in Vespa with parity to the Python ranker | dev-ltr (S) | P5-A2 | M | scores equal the Python path within 1e-6 | TODO |
| P5-B1 | `sim/pass1_mjx.py` on a Linux CUDA host emitting the identical Zarr and catalog contract | dev-sim (S) | G4 | L | gpu-marked tests pass on the CUDA host; output contract tests identical to CPU path | TODO |
| P5-C1 | MinIO and S3 through `StorageURI` | dev-sim (S) | G4 | M | integration tests pass against MinIO | TODO |
| P5-D1 | ClickHouse sink for feature and impression logs | dev-ltr (S) | G4 | M | log round-trip test against a local ClickHouse | TODO |
| P5-E1 | Dagster or Airflow orchestration of the CLI stages | dev-api (S) | G4 | M | a scheduled run reproduces the manual smoke pipeline | TODO |

