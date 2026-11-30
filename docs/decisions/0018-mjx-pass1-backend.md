# ADR-0018: MJX Pass 1 backend (Franka box scenes only, host view, refusal otherwise)

- **Status:** accepted
- **Date:** 2026-11-30
- **Owner task:** P5-01 (implemented by P5-B1; CUDA acceptance P5-B2 stays blocked)

## Context

CLAUDE.md 4.2 step 6 and 7: an MJX (or Warp) Pass 1 backend must emit the identical Zarr and catalog contract. D-043: implement and test on CPU JAX; the CUDA acceptance stays BLOCKED. MuJoCo Warp needs CUDA and is not covered. Installed: mujoco and mujoco-mjx 4.0.1, jax 0.12.1.

## What MJX (JAX implementation) does with our scenes

| Finding | Evidence |
| :--- | :--- |
| Franka scene, target object **cylinder**: `put_model` refuses (cylinder-mesh collision not implemented) | probe 1 |
| **UR5e scene, either object**: refused. The robot's `wrist_3_link` cylinder geom has 10 unsupported pairs (against boxes and meshes) | probes 1, 5 |
| Franka scene, target object **box**: accepted | probe 1 |
| `wrist_range` rangefinder is **silently 0.0** (CPU: 0.58; `mjx.ray` hits another geom) | probes 2, 4 |
| `mjx.Data` has no `efc_vel`, `warning`, `nisland`; no automatic state reset on NaN (NaN propagates) | probes 2, 3 |
| `mjx.get_data_into` leaves `efc_vel` and `contact.exclude` uninitialised (values like 1e295) | probes 2, 4 |
| `mj_contactForce` on such a view disagreed with the constraint rows by +1.0 N on one contact, while the rows themselves were right. Cause not established **[outdated: Addendum 2026-12-01, item 1]** | probes 6, 7, 8 |
| float32: accumulated `data.time` drifts (0.50000066 after 250 steps), which breaks the sync contract | probe 2 |
| float64 (`jax_enable_x64`): 315 to 1560 ms per step on this host | probes 3, 4, 5 |

The other sensor kinds (accelerometer, gyro, force, torque, joint, actuator and frame sensors) agreed closely with CPU MuJoCo. Touch sensors read 0 on both sides in the per-sensor comparison; a loaded touch sensor was not isolated (UNVERIFIED, B1 tests it). **[outdated: Addendum 2026-12-01, items 7, 9]**

## Options considered

1. **Substitute the Menagerie `mjx_*.xml` simplified models, or replace unsupported geoms.** Changes the physics and the scene identity behind the user's back. Rejected for Phase 5.
2. **Support exactly what MJX simulates faithfully and refuse the rest (chosen).**
3. **Declare MJX impossible.** Not the case: Franka box scenes run closed loop with the scripted controller and the canonical recorder.

## Decision

`mjx` backend for `robot_model=franka_panda` with `target_object=box`, float32, one episode at a time, through the Protocols of `sim/base.py`; every other scene raises `UnsupportedPhysicsError` before anything is simulated. **UR5e and cylinder objects are not available on MJX 4.0.1**: Phase 5 makes no cross-robot claim for this backend.

### Interface

- The shared episode loop is refactored onto `PhysicsEngine` / `EpisodeEngine`. `MujocoEngine` (reference) wraps today's calls; its stored bytes do not change. `MjxEngine` lives in `sim/pass1_mjx.py` (+ `sim/_mjx/`); `jax` and `mujoco.mjx` are imported only there and only when selected.
- Controllers, `OutcomeMonitor`, `CanonicalRecorder`, stability and divergence code are shared and read the host view (`CONSUMED_VIEW_FIELDS`). The controller runs on the host once per step and writes `ENGINE_INPUT_FIELDS`.
- **`OutcomeMonitor` stops calling `mj_contactForce`** and reads `efc_force[contact.efc_address[i]]` (the normal force for elliptic cones, which the recorder already requires; equal to `mj_contactForce` on CPU data).
- Host view rules: a real `MjData` is the suggested carrier (the IK needs `mj_jacSite`; its Jacobian matched CPU to 4e-15). It must not rely on what `get_data_into` leaves unset: contacts and constraint rows are written explicitly from the MJX arrays (only contacts with `dist <= 0`, `efc_address` remapped, `exclude` 0), `efc_vel = efc_J @ qvel(before the step)`, `nisland` 0, `solver_niter` from MJX, `warning` counters 0. **[outdated: Addendum 2026-12-01, items 1, 4]**
- Row 0 comes from `mjx.forward` of the initial state.
- Host-computed quantities, listed in `PhysicsProvenance.host_computed`: `time` (float64, accumulated by one timestep per step from 0), `sensor:wrist_range` (`mj_ray` from the view poses, excluding the site's body), `efc_vel`. **[outdated: Addendum 2026-12-01, item 4]**
- `unsupported(model)` refuses: any collision pair without an MJX function (and any other `put_model` `NotImplementedError`); any sensor kind outside the verified list above, rangefinder being allowed only through the host rule; `max_contact_points` / `max_geom_pairs` custom numerics (they truncate contacts); non-elliptic cone; `noslip_iterations > 0`; nonzero enable flags; flex or plugins. Solver options of the compiled model are used unchanged. **[incomplete: Addendum 2026-12-01, items 2, 3]**

### Config, identity, provenance

- `Pass1Config` gains `physics_backend: PhysicsBackend = mujoco` and `max_steps: int | None = None` (cap on physics steps, for tests; a truncated episode keeps the labels the outcome monitor gives it). `identity()` includes `physics_backend`, `max_steps` and the engine versions, device and precision **only when they differ from the defaults**, so existing runs resume.
- Preflight in the parent: build one scene per distinct `(robot_model, target_object)` among all sampled jobs and collect `unsupported`; if any, raise listing all of them. Episodes are never skipped.
- MJX episode ids use `episode_epoch_ms + MJX_EPISODE_EPOCH_OFFSET_MS`. In addition, Pass 1 refuses to overwrite an episode whose commit marker records another backend.
- Provenance (`schemas/physics.py`) goes to `controller_params["physics_backend"]`, `ground_truth.json["physics_backend"]` and the Zarr attribute `physics_backend`; reference episodes get none. `EpisodeRecord` is unchanged; `platform` and `mujoco_version` keep their meaning. `backend` is part of the reproducibility key.
- Configs: `configs/sim/pass1/mjx_franka_box.yaml` with `configs/sim/dr/mjx_franka_box.yaml` (franka only, `target_object: box`); default `workers: 0` (each spawned worker would recompile). **[incomplete: Addendum 2026-12-01, item 5]**
- Persistent XLA cache under `Settings.jax_cache_dir` (effect UNVERIFIED; must not change results). **[outdated: Addendum 2026-12-01, item 9]**

### Comparison with CPU MuJoCo (statistical, never bit-wise)

Reruns on the same `(platform, backend, device, precision)` are expected to reproduce `qpos` within 1e-6 (UNVERIFIED on MJX; B1 tests it and, if it fails, reports the measured bound instead of loosening silently). **[outdated: Addendum 2026-12-01, item 9]** Across backends only these are asserted, at fixed states: kinematics and `efc_vel` atol 1e-5; total normal contact force rtol 1e-3; actuator forces and non-host sensors atol 1e-2; free-motion `qpos` over 200 steps atol 1e-4. Long contact-rich trajectories and outcome labels are reported as distributions, not asserted. **[incomplete: Addendum 2026-12-01, item 7]**

## Consequences

- CPU cost makes this a correctness backend: compile 45 to 75 s per process, then about 120 ms per closed-loop step at load 13 (61 ms raw step), so a 10 s episode (5000 steps) takes roughly 10 minutes against well under a second per episode on CPU MuJoCo. No corpus is generated with it. **[outdated: Addendum 2026-12-01, item 6]**
- P5-B1's acceptance is the narrow one above. P5-B2 (CUDA) additionally has to re-probe every row of the findings table on GPU.
- The `mjx` pytest marker is not excluded by the default `addopts`; the tests are far slower than the 120 s default (orchestrator: add `and not mjx`). **[outdated: Addendum 2026-12-01, item 10]**
- Existing UR5e and cylinder corpora cannot be reproduced with MJX at all.

## Measurements / evidence

Probes `mjx_probe1.py` .. `mjx_probe8.py` and `contact_view_probe*.py` (P5-01 session scratch), `JAX_PLATFORMS=cpu`, under the heavy lock, 2026-11-30, host load average 8 to 23.

| Measurement | Value |
| :--- | :--- |
| first jitted step (float32 / float64) | 44.8 to 75 s / 43 to 57 s |
| step, float32 | 55 ms (250 steps), 61 ms (40 synced) |
| step, float64 | 315, 488, 1490 to 1560 ms in separate runs |
| closed loop with controller, host view and recorder, 700 steps | 117.8 and 227 ms per step (two runs) |
| other parameter values, same shapes (mass, friction, gravity, damping, gains) | no recompile (first step 0.05 s) |
| float32 vs CPU, 250 steps near home: max `qpos` / `qvel` difference | 4.2e-6 / 2.2e-4 |
| host view vs CPU `mj_forward` at the same state, 40 contacts: kinematics / `efc_vel` max / actuator force / sensors | <= 2.2e-7 / 0.04410326 both / 1.6e-4 / 2.3e-4 |
| the same state: total normal force, recorder on the view vs CPU | 16.33699 vs 16.33691 N |
| the same state: sum of `mj_contactForce` on the view | 17.895 N (wrong) |
| rows of `efc_J` / padded contacts (Franka box) | 3034 / 1008, no truncation configured |

The controller was run only up to the grasp phase (1.4 s of an 8 s program): a complete pick-and-place on MJX has **not** been observed. **[outdated: Addendum 2026-12-01, item 6]**

## Task contract: P5-B1 (wave 1)

Owns `sim/pass1_mjx.py`, `sim/_mjx/`, `sim/_engine/` (reference engine), `sim/_pass1/`, `sim/pass1_physics.py`, `sim/controllers/`, `configs/sim/pass1/mjx_*.yaml`, `configs/sim/dr/mjx_*.yaml`, `tests/sim_smoke/test_pass1*.py`, `tests/unit/sim/` except `test_pass2*.py` and `test_corpus*.py`. Must not touch `sim/pass2_render.py`, `sim/corpus.py`, `storage/`, `cli.py`.

Acceptance:

1. `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/sim_smoke/test_pass1_mjx.py -m mjx -q` with module timeout 900 s and `max_steps` about 200: at least 2 episodes through `run_pass1`; the same contract assertions as the CPU engine (one shared helper applied to both: arrays, dtypes, shapes, strictly increasing float64 `time`, `canonical_50hz`, commit marker, catalog row), provenance present; a differential test iterating `CONSUMED_VIEW_FIELDS` on a contact-rich state, with the view pre-filled with NaN or sentinel values before refresh; `OutcomeMonitor` forces equal to the MJX rows; the comparison tolerances above; every refusal (UR5e, cylinder, an extra unsupported sensor, contact-limit numeric) raises before any file is written; a run on a lake holding a reference episode never overwrites it. Skips cleanly without the `mjx` extra.
2. Reference unchanged: `uv run --no-sync pytest tests/unit/sim -q`; under the heavy lock `tests/sim_smoke` and a fresh bench-tiny build whose fingerprint is `4627f797870d8fa31eab8915788babda3ac769e77234aec180aef6b845d94eaa` (recorded before wave 1 with `ROBOSEARCH_WORKERS=2`); `jax` not in `sys.modules` after a reference run.

## Follow-ups

- [ ] P5-B2: CUDA host; re-probe, decide float32 vs float64, batching.
- [ ] Backlog: an explicitly named, separately identified MJX scene variant for UR5e and cylinders.

## Related

- Tasks: P5-01, P5-B1, P5-B2
- Spec sections: CLAUDE.md 1.3, 2.3, 4.2, 4.3, 8 (invariants 2, 3, 9)
- Other ADRs: ADR-0007

## Addendum 2026-12-01: what the implementation does after review

Derived from the tree after implementation, the review rounds and their fixes. Everything here was exercised on CPU JAX only. The decision stands; the items below replace or complete the statements marked above. Paths are under `src/robosearch/` unless they start with `tests/`, `configs/` or `docs/`.

1. **Cause of the contact-force offset** (`sim/_mjx/view.py`). `mjx.get_data_into` also leaves `contact.adhesion` unset, and MuJoCo 4.0.1 `mj_contactForce` subtracts it from the normal force. The view does not use `get_data_into`: every consumed field is copied or computed by a host rule, other contact fields get MuJoCo's neutral values, and re-allocated contact and constraint arrays are written in full. Kept contacts are those with `dist <= 0` or a NaN distance. `OutcomeMonitor` refuses at construction a non-elliptic cone or contact adhesion. A test requires `mj_contactForce` on the view to equal the constraint row.
2. **Further refusals** (`sim/_mjx/support.py`), because MJX ignores these fields silently: contact margin or gap, adhesion, geom surface velocity, ellipsoid fluid forces; actuator early activation, delay, history, armature, damping, polynomial damping and control specification; polynomial joint and tendon stiffness or damping; spring yield; sensor delay, history and interval; joint- or tendon-attached and multi-input or multi-output actuators; disabled actuator groups; disable flags unknown to MJX. The only rangefinder accepted is `wrist_range` on a site, distance only, without cutoff. `jax_enable_x64` is refused.
3. **Integrator:** `implicitfast` only (for example, under RK4 the engine's last Jacobian belongs to a substage, so `efc_vel` would be wrong).
4. **Warning counters** are host computed and listed in the provenance (`host_computed` is `time`, `efc_vel`, `sensor:wrist_range`, `warning`). After a step the view raises what `mj_step` would: `BADQPOS`, else `BADQVEL` (state at the start of the step), else `BADQACC`, where bad means NaN or a magnitude above `mjMAXVAL`; only the first applies. All other counters, and all after a forward evaluation, are 0. An absurd and a NaN force end both backends as `engine_reset` after the same number of steps (`test_a_bad_force_diverges_the_same_way_on_both_backends`).
5. **Resume and overwrite** (`sim/_pass1/episode.py`, `sim/pass1_physics.py`). An episode is "not committed" only for a missing object (`FileNotFoundError`) or unusable content (torn JSON, other layout, run, parameters or provenance). Any other storage error propagates, fails the shard and modifies nothing; presence is established by reading, never by `exists`. Before writing anything, a non-reference run checks every scene kind and every episode id of the corpus; `run_episode` refuses to overwrite another backend's episode, and a malformed provenance entry is never read as the reference. With `workers` unset, MJX runs inline (0 workers). The CLI prints the heavy-job notice for an MJX run whatever its size.
6. **Timing, and one full episode.** `sim/pass1_mjx.py` records about 70 s of kernel compilation per process, 50 to 70 ms per closed-loop step under load, and one complete 8.4 s episode in 293 s; `configs/sim/pass1/mjx_franka_box.yaml` gives 0.05 to 0.1 s per step and the same 293 s, compilation included. A complete episode has thus been observed once. The tree records no command, load figure, outcome label or reference comparison for it, and the tests cap episodes with `max_steps`.
7. **Contact quantities disagree outside the four fixed states** (D-045 in `docs/plans/decisions.md`). The ADR-0018 tolerances hold at the four fixed states (home, approach, first loaded grasp, 200 steps later). In a 200-state sweep of one pick-and-place, D-045 records a differing contact count at 31 states and a normal force beyond the 1e-3 relative tolerance at 28, worst 0.153 (a scratch case 0.91). The state-only quantities (kinematics, actuator force, rangefinder, state sensors, the `efc_vel` host rule) are asserted at all 200 states; the contact-dependent ones (per-contact velocities, normal force, accelerometer, force, torque and touch sensors) are a **strict xfail** with unchanged tolerances. **MJX force and touch signals are therefore not interchangeable with reference data.** D-045 states that no corpus mixes backends and that MJX episodes are identified by their provenance. In code, one run has one backend, ids are offset and overwriting is refused, but both backends may share one lake and no code outside `sim/` reads the provenance: whoever combines runs must filter on it.
8. **Open item B-48:** after a bad value on the very first step the reference stores the post-reset row while MJX stores a row holding NaN (both episodes are labelled `engine_reset`); to be fixed by storing no non-finite row, with a test at step 0.
9. **Formerly unverified, now tested on CPU JAX** (`tests/sim_smoke/test_pass1_mjx.py`): a loaded touch sensor is compared at the two grasp states (within the 1e-2 tolerance there only, see item 7); `qpos` reproduces within 1e-6 on a rerun in the same process and in a fresh process using the cached kernels; the persistent XLA cache is written under the data directory (it is set only if JAX has none configured).
10. **Test selection:** the default `addopts` now exclude the `mjx` marker.

Evidence: `tests/sim_smoke/test_pass1_mjx.py`, `tests/unit/sim/test_pass1_mjx_support.py`, `test_pass1_mjx_view.py`, `test_pass1_resume_errors.py`. `docs/plans/log-phase-5.md` (P5-B1, fix round 1) records 42 `mjx` tests passing with 1 xfail and the reference fingerprint unchanged.
