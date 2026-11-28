# Tasks — Phase 1

Back to the hub: [PLAN.md](../../PLAN.md)

## Phase 1 — Generation & data lake (Gate G1)
Depends on G0. Wave 1A (parallel) → 1B (Pass 1 / Pass 2) → measurement and gate. All sim runs above `bench-tiny` hold the heavy lock.

| ID | Task | Agent | Deps | Size | Acceptance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P1-S1 | ★ Spike: offscreen `mujoco.Renderer` under glfw in 1 and 4 spawned worker processes on this Mac (RGB, depth, segmentation); frames per second; hidden-window behaviour; failure modes; ADR-0007 | dev-sim (S) | G0 | M | ADR-0007 states what works, measured fps per worker count, the supported process model, and a fallback if multi-worker rendering fails | DONE |
| P1-00 | Menagerie submodule at pinned commit; choose Franka and UR5e plus Robotiq 2F-85; base scene XML (table, cylinder and box objects, camera mounts); license note | dev-sim (S) | G0 | M | each scene loads with `MjModel.from_xml_path` and runs 1000 steps without NaN; submodule commit recorded in the log | DONE |
| P1-01 | `storage/zarr_store.py`: writer and time-slice reader per CLAUDE.md §4.1 layout incl. `canonical_50hz` | dev-sim (S) | G0 | M | layout and chunking asserted; 2.0 s slice read under 10 ms on bench-tiny; block-mean downsample correct; context-manager use | DONE |
| P1-02 | `storage/video_io.py`: short-GOP H.264 writer, segment seeker, 16-bit lossless depth store | dev-sim (S) | P0-08 | M | ffprobe confirms keyframe every 15 frames; seek-and-decode of an arbitrary time under 100 ms; depth roundtrip is lossless; lossy depth is refused | DONE |
| P1-03 | `storage/catalog.py`: Parquet and DuckDB episode and segment catalog | dev-sim (S) | G0 | M | schema-validated append; exact filter queries; re-append by id is idempotent | DONE |
| P1-04 | `sim/sampler.py`: seeded Sobol and Latin hypercube sampling | dev-sim (S) | G0 | S | same seed gives identical samples; bounds respected; discrepancy lower than iid sampling in a test | DONE |
| P1-05 | `sim/mjcf_builder.py`: inject sensors and cameras, apply parameters, compute `mjcf_sha256` and asset-manifest hash | dev-sim (S) | P1-00, P1-04 | L | applied friction, mass, damping verified on the compiled model; hashes stable across runs; valid XML for both robots | DONE |
| P1-05f1 | Fix from P1-07a: builder applies the descriptor field `gripper_force_scale` (gainprm[0], biasprm[1:3], forcerange of the gripper actuators) so builder models match the controller tuning; UR5e handled by P1-07b's value | dev-sim (S) | P1-05, P1-07a | S | franka compiled model has 5x gripper force, ur5e 1x (descriptor-driven); hashes change with the scale; existing builder tests still pass; controllers' success-rate helper and builder agree on the gripper actuator parameters | DONE |
| P1-06 | `sim/canonical.py`: 16-channel extractor and 50 Hz block-mean downsample | dev-sim (S) | G0 | M | known-signal tests (constant velocity, step contact); shape `(T,16)`; no NaN when there are zero contacts | DONE |
| P1-07a | ★ `sim/controllers`: framework plus Franka scripted IK pick-and-place and lift-and-hold; success detection; randomized gains, waypoints, noise, disturbance | dev-sim (S) | P1-00 | L | deterministic per seed; on randomized params success rate is between 30% and 80% and slip and drop failure modes each reach at least 5% | DONE |
| P1-07b | UR5e + Robotiq controller reusing the framework | dev-sim (S) | P1-07a | M | same acceptance as P1-07a for UR5e | DONE |
| P1-08 | ★ `sim/pass1_physics.py`: spawn-based worker processes, `.copy()` discipline, divergence abort, mocap recording, resumable, catalog rows | dev-sim (S) | P1-01, P1-03, P1-05, P1-05f1, P1-06, P1-07a, P0-09, P0-12 | L | at least 10 varied episodes end to end; time strictly monotonic; buffered steps not identical; divergence recorded as failure_mode; resume skips finished shards | DONE |
| P1-08f1 | Fix found by the orchestrator at P1-10 integration: Pass 1 stores the initial state (t=0, after mj_forward) as row 0 so Pass 2 frame 0 meets the sync SLA; pass1 layout version bump so stale episodes are re-simulated | dev-sim (S) | P1-08 | S | every stored episode has time[0]==0.0 and plan_frames succeeds with max error <= timestep/2 on >=10 varied episodes; real Pass 1 -> Pass 2 run on the smoke corpus renders with no failures | DONE |
| P1-09 | `sim/pass2_render.py` part 1: stratified selection and farthest-point sampling | dev-sim (S) | P1-03 | S | deterministic; quotas met on a synthetic catalog; unit tests | DONE |
| P1-10 | ★ `sim/pass2_render.py` part 2: `mj_forward` replay, RGB/Depth/Seg render in worker processes, exact `frame_timestamps_sec` | dev-sim (S) | P1-S1, P1-01, P1-02, P1-09 | L | a spy test proves `mj_forward` precedes every render; frame timestamps are members of `time` and within timestep/2 of k/30; renderer in `with` blocks | DONE |
| P1-11 | `tests/sim_smoke` black-box suite written from CLAUDE.md §7 Phase 1 gate (independent author) | dev-pipeline (S) | P1-08, P1-08f1, P1-10 | M | suite covers all gate bullets; passes on this Mac with GL backend auto-selected | DONE |
| P1-12 | `configs/sim/bench-tiny`, `bench-small`, `bench-medium` plus `sim/corpus.py` | dev-sim (S) | P1-07b, P1-08 | M | seed-pinned; bench-tiny builds in under 1 minute; rebuild gives identical catalog hashes | DONE |
| P1-13 | CLI wiring: `pass1`, `pass2`, `corpus build` | dev-api (S) | P1-08, P1-10, P1-12 | S | commands run on bench-tiny end to end | DONE |
| P1-14 | OPTIONAL: GitHub Actions CI on ubuntu with osmesa (lint, types, unit, sim_smoke on bench-tiny) | dev-ml (S) | P1-11 | S | workflow validates locally; marked inactive until the repo is pushed | DONE |
| P1-15 | Measure: throughput (episodes per hour), bytes per episode (telemetry, video), Zarr slice latency, render fps | log-collector (H) | P1-12, P1-13 | S | raw numbers captured under the heavy lock with the exact commands used | DONE |
| P1-16 | Record measurements in `docs/benchmarks.md`; orchestrator replaces CLAUDE.md §2.4 estimates | doc-writer (H) | P1-15 | S | numbers match the raw output; estimates replaced | DONE |
| RV-1 | Review Phase 1 (invariants 2, 3, 5, 9, 10; sync; reproducibility; numerics) | reviewer (S) | P1-14, P1-16, P1-11 | M | findings fixed or recorded | DONE |
| G1 | **Gate G1** | test-runner (H) | RV-1, P1-16 | S | G1 checklist ticked from raw output | DONE |

**G1 checklist**
- [x] `uv run pytest tests/sim_smoke` passes (glfw auto-selected on this Mac)
- [x] At least 10 varied episodes; `time` strictly monotonic; buffered steps not identical (catches missing `.copy()`)
- [x] Every `frame_timestamps_sec` value is in `time`; max deviation from k/fps ≤ timestep/2
- [x] Same `(mjcf + asset hash, seed)` reproduces `qpos` within 1e-6 on this platform
- [x] 2.0 s Zarr window read under 10 ms
- [x] Success rate and failure-mode balance on bench-small within the P1-07a bounds
- [x] Measured throughput and sizes recorded; CLAUDE.md §2.4 updated

