# ADR-0021: Lean scenario model and minimal search changes (scenario catalog, entity filter, use-case presets, variation search, deterministic G6 checklist)

- **Status:** accepted (2026-12-05 by the orchestrator under the user's instruction D-065, which accepts ADR-0021 within the lean scope D-063)
- **Date:** 2026-12-05
- **Owner task:** P6-01 (contracts in P6-03; implemented by P6-A1 to P6-F2, see D-13)

## Context

Phase 6 adds data of many patterns and search that varies with the scene and the use case ([design intent](../spec/phase6-scenarios.md), CLAUDE.md §4.7; [board](../plans/tasks-phase-6.md)). The user approved it with the lean directive D-063 and asked for completion in D-065 ([decisions](../plans/decisions-2.md)): add data wherever possible, keep the index change minimal, verify deterministically. D-063 fixes the hard limits this ADR works within:

- no change to `SegmentDocument`, `Episode`/`EpisodeRecord`, `FEATURE_SPEC`, `PhysicsEventType`, `PhaseLabel`, `FailureMode`, the index manifest or `SCHEMA_VERSION` (the manifest compares `schema_version` strictly; a bump makes every legacy index refuse to open);
- scenarios are new `task_type` values; shapes and environment parts are `mjcf_entities` names; material, controller style, distractor count and variation-family id and axis are `controller_params` keys plus caption words;
- the only index change: `mjcf_entities` becomes an exact filterable field with contains semantics on both backends;
- search variation: presets, `max_per_episode`, `exclude_same_episode`, `keep`/`vary` on `GET /v1/similar/{segment_id}`, glossary entries, a UI preset selector;
- deterministic verification only; served models, `configs/ltr/ship.yaml`, legacy corpora (`bench-tiny/small/medium/gate/gate2`) and their indexes unchanged; legacy DR specs keep identical sample vectors, `qpos` (<= 1e-6) and fingerprints.

### Code facts that bound the design (read on 2026-12-05)

| # | Fact | Consequence |
| :--- | :--- | :--- |
| F1 | `Pass1Config.identity()` (`sim/_pass1/config.py`) hashes the DR spec file, every top-level `configs/sim/controllers/*.yaml` (`controller_configs_sha256`) and, per selected robot, the descriptor YAML, scene XML, robot XML and asset manifest. The corpus manifest stores the resulting `config_sha256`; a different value raises `CorpusMismatchError`. | No file under `configs/sim/dr/`, `configs/sim/controllers/` (top level), `configs/sim/robots/`, `configs/sim/scenes/` may be added, removed or edited. |
| F2 | Every episode writes `controller_configs_sha256` into `controller_params` and `ground_truth.json` (`sim/_pass1/episode.py`); the corpus fingerprint hashes catalog rows and every episode file. | Same rule as F1, now for the fingerprint, not only the config identity. |
| F3 | `ProgramController.controller_params()` dumps every `ControllerParams` field; `ground_truth.json` dumps `AppliedParams` (incl. `SceneParams`). | `ControllerParams`, `SceneParams` and `AppliedParams` gain **no field**. Literal value sets may widen (values are what is dumped, not the type). |
| F4 | `FILTERABLE_FIELDS` is mirrored column by column in `storage/catalog.py` (`segments.parquet`), `index/_local/columns.py`, `_local/duck_store.py` (DuckDB DDL), `_local/tantivy_store.py` (fast fields) and `index/_vespa/{layout,app}.py`. | Putting `mjcf_entities` into `FILTERABLE_FIELDS` would change the DuckDB, tantivy and catalog layouts of every legacy index and catalog. It must live in a separate map. |
| F5 | The local index keeps entities only as analysed text (`t_entities` and the tantivy `entities` field; the simple tokenizer turns `object_box` into `object` `box`) and exactly inside the zlib document JSON `doc_z`. `Query.term_set_query` on the `ordinal` fast field exists. | The local backend can derive exact entity membership from `doc_z` at open, with no new persisted column. |
| F6 | `entities_from_xml` (`pipeline/_annotate/entities.py`) returns `object_*` bodies (document order) then the configured surface names present (`table_top`). | Environment parts need a config-driven extension; legacy entity lists stay `(object_box or object_cylinder, table_top)`. |
| F7 | The annotation identity hashes `annotator.yaml`, `caption_templates.yaml`, `physics_events.yaml`, `windowing.yaml`, `sax.yaml`; the index does not check it. | Caption and entity config changes re-annotate a run only if `annotate` is run on it again; legacy indexes are not touched. |
| F8 | The router's `object` glossary category is lexical only; 20 of the 264 gold and hard router queries (`gold_queries.yaml` 10 of 145, `hard_queries.yaml` 10 of 119) name box, cube or cylinder. The hard-set scorer caps "hallucinated" filters. | Those 20 plans gain an `mjcf_entities` filter; the router tests need a documented expectation rule (D-11). |
| F9 | LTR collection and evaluation (`ltr/_collect/calls.py`, `ltr/_eval/stack.py`) route query texts with the production router. | A future retrain or evaluation sees the new filters. Phase 6 runs neither (D-063); recorded as a risk. |
| F10 | `tests/unit/schemas/test_sweep.py` pins the JSON schema of `ParsedSearchPlan`; `RangeFilter.field` carries a JSON-schema `enum` of the filterable names and the `RangeFilter` docstring. | Adding `mjcf_entities` changes that pin, but not `SegmentDocument`'s pin or `SCHEMA_VERSION` (the plan is not an indexed document). |

## Options considered

**Where the new variety lives**

1. Dedicated fields (`scenario_id`, `object_shape`, `material`, ...) on `SegmentDocument` with a manifest bump and re-index: rejected by D-063 (every legacy index, including the frozen `bench-medium`, refuses to open).
2. **Existing fields (chosen):** `task_type`, `mjcf_entities`, `controller_params`, caption words.

**How `mjcf_entities` becomes filterable**

1. Add it to `FILTERABLE_FIELDS`: rejected (F4: legacy DuckDB, tantivy and catalog layouts change).
2. Exact filtering over the analysed `entities` text field: rejected (F5: `object_box` and `object box` are indistinguishable; not exact).
3. **A separate list-field map in L1; the local backend derives membership from `doc_z`; Vespa gets one array attribute (chosen).**

**How scenario parameters reach the simulator**

1. New fields in `ControllerParams` / `SceneParams`, or new controller YAMLs: rejected (F1 to F3 change every legacy fingerprint).
2. **A scenario layer (chosen):** scenario specs and library files outside the hashed directories, resolved by a pure function; scenario keys are written only for scenario episodes; identity entries only when a corpus uses scenarios (the pattern `physics_backend` already uses).

**Corpus mixing**

1. One run per scenario: rejected (a corpus is one Pass 1 run, `run_id` = corpus name).
2. **`scenario_mix` and `families` in `Pass1Config` (chosen),** absent for legacy configs.

**Variation search**

1. A new `POST /v1/variations` with grouped results: rejected (backlog B-68).
2. **`keep`/`vary`/`outcome` on `GET /v1/similar/{segment_id}` (chosen):** keep axes become exact filters, vary axes a display filter.

## Decision

### D-1. What does not change (normative)

| Item | Rule | Checked by |
| :--- | :--- | :--- |
| `SegmentDocument`, `EpisodeRecord`, `FEATURE_SPEC`, `PhysicsEventType`, `PhaseLabel`, `FailureMode`, `IndexManifest`, `SCHEMA_VERSION` | unchanged | `test_sweep.py` pins (SegmentDocument pin, `SCHEMA_VERSION == 1`), FEATURE_SPEC hash test |
| `FILTERABLE_FIELDS` (the 29 scalar paths mirrored as columns) | unchanged content and order | `test_search.py`, `test_schema_index_parity.py` |
| `configs/sim/dr/`, top-level `configs/sim/controllers/*.yaml`, `configs/sim/robots/`, `configs/sim/scenes/` | no file added, removed or edited | G6-6a (legacy `config_sha256` equal to the pins in "Measurements") |
| `ControllerParams`, `SceneParams`, `AppliedParams` | no new field; `target_object` / `object_shape` / `ObjectSpec.shape` / descriptor `objects` keys may widen to the five shapes | G6-6c (fingerprints) |
| MJCF builder | `build_scene(robot, params, cameras=...)` without a scenario layout produces byte-identical `xml_text` | A2 test over a pinned parameter grid |
| Outcome monitor, collision classifier, canonical recorder | legacy calls give identical results; new behaviour only behind new arguments or new goal types | G6-6c |
| `configs/pipeline/physics_events.yaml`, `windowing.yaml`, `sax.yaml` | values unchanged | B1 test; legacy annotation equality |
| `configs/providers.yaml`, `configs/ltr/**`, `configs/search/profiles.yaml` | unchanged | diff review at P6-RV |
| Served models, legacy lakes, legacy indexes | unchanged; legacy indexes open without a rebuild | G6-6d |
| `tests/fixtures/` (generated by `scripts/make_fixtures.py`, MANIFEST-checked) | unchanged | `test_fixtures.py` |

### D-2. Scenario catalog

Seven `task_type` values. Both existing arms (`franka_panda`, `ur5e_2f85`) run every scenario. Each scenario is one spec `configs/sim/scenarios/<task_type>.yaml`. `cluttered_pick`, `bin_place`, `shelf_place` and `stack` reuse the pick-and-place state machine (`ProgramController` programs built from `grasp_prefix`) with a scene place target; `push_slide` is the only new controller. The existing `PickPlaceController` and `LiftHoldController` are unchanged; a scenario version of `pick_and_place` and `lift_and_hold_with_disturbance` uses them with the new shapes, materials and styles.

| `task_type` | Controller (`sim/controllers/`) | Success (outcome monitor, simulator state only) | Failure mapping onto `FailureMode` (normative) | Events expected (informative; detector unchanged, verified by P6-B1) | DR that differs from `configs/sim/dr/default.yaml` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pick_and_place` | `PickPlaceController` (unchanged) | unchanged | unchanged | unchanged | shapes, materials, styles (D-3, D-5) |
| `lift_and_hold_with_disturbance` | `LiftHoldController` (unchanged) | unchanged | unchanged | unchanged | shapes, materials, styles |
| `cluttered_pick` | subclass of `PickPlaceController`, `task_type = "cluttered_pick"`, same program | as `pick_and_place` | arm, hand or finger hits a distractor or obstacle: `collision`; else as `pick_and_place` | `COLLISION_UNEXPECTED` on collision failures; `CONTACT_*`, `GRASP_*` | `n_distractors` 2..5, `n_obstacles` 1..2 |
| `bin_place` | scene-place program: transport above the bin, lower to bin floor + clearance, release, retreat | object centre inside the bin inner footprint (10 mm margin), below the wall top, at rest, released, no failure event | outside the bin or on the rim at the end: `timeout`; finger or hand on a bin wall or floor: `collision`; slip and drop as today | `CONTACT_*`, `GRASP_ACQUIRED`, `GRASP_LOSS` or `CONTACT_END` at release; `COLLISION_UNEXPECTED` on wall hits | bin pose from `place_offset_m`, `place_direction_rad` |
| `shelf_place` | scene-place program with transit height `max(lift height, shelf top + hover)` | object rests on `shelf_board`, centre within `place_tol_m` of the target, height = board top + rest height within `rest_height_tol_m`, at rest, released | not on the board at the end (fell off, unreachable): `timeout`; hand or finger on the board: `collision`; slip and drop as today | as `bin_place`; `TORQUE_SATURATION`, `JOINT_LIMIT_HIT` on high shelves if they occur | `shelf_height_m` 0.08..0.22 above the table top |
| `stack` | scene-place program onto the top base box | target rests on the top `stack_base_<n>` (centre within 20 mm, height within `rest_height_tol_m`), every base displaced < 20 mm and tilted < 30 deg | a base displaced >= 20 mm or tilted >= 30 deg (collapse): `drop`; finger or hand on a base: `collision`; else as `pick_and_place` | `FORCE_SPIKE_Z` at placement; `OBJECT_DROP` only if the gripper loses the object high; a collapse may show no specific event | `n_stack_base` 1..2; target shapes `box`, `cylinder` only |
| `push_slide` | new `PushSlideController`: close the gripper, approach behind the object opposite to the push direction at object-centre height, push along `push_direction_rad` by `push_distance_m`, retreat | object centre within `place_tol_m` of start + push vector, tilt <= 30 deg, at rest, no failure event | tilt > 45 deg at any monitor sample (topple): `drop`; not at the target at the end (stuck, under- or over-slid, rolled away): `timeout`; palm or arm on the object, table or floor: `collision`; `slip` never occurs (no grasp) | `CONTACT_START/END`, `TANGENTIAL_SLIP` (object sliding on the table), `FORCE_SPIKE_X/Y`; `GRASP_ACQUIRED` may fire because `ee_contact_flag` does not tell a push from a pinch (recorded by P6-B1, not fixed: no detector change) | `push_direction_rad`, `push_distance_m` 0.08..0.20 |

Rules for every new outcome path:

- Thresholds of the new goals (place tolerance, tilt limits, base displacement, bin margin) live in `configs/sim/library/tasks.yaml` (D-3), never in `configs/sim/controllers/`.
- Distractors, obstacles, bin, shelf and stack bases are classified as `OTHER_OBJECT` by the shared collision classifier (`sim/_collision.py`, new keyword-only argument; the default keeps today's classification), so arm, hand and finger contacts with them are unexpected (feeds both `failure_mode = collision` and `contact_summary` column 7) while target contacts with them are not.
- The failure mapping above is normative for `failure_mode`. The event column is what the unchanged detector is expected to produce; P6-B1 reports what actually fires. The design-intent phrase "toppled or collapsed is `drop` with `OBJECT_DROP`" is corrected here: the failure mode is `drop`, the `OBJECT_DROP` event is not guaranteed (P6-DOC updates §4.7 to match).
- `controller_id` stays `scripted_ik_<task_type>_<robot_model>_v1`. MJX (ADR-0018) refuses scenario scenes; scenario corpora use the reference backend.

### D-3. Object and environment library

All objects and parts are MuJoCo primitives defined inline in the episode's `model.xml`, so `mjcf_sha256` covers them; no file is downloaded and `asset_manifest_sha256` is unchanged. Geometry, materials, styles and task thresholds live in four new files (none of them in a directory F1 hashes):

| File | Owner | Content |
| :--- | :--- | :--- |
| `configs/sim/library/objects.yaml` | A2 | shape sizes and template slot |
| `configs/sim/library/environment.yaml` | A2 | bin, shelf, obstacle, distractor and stack-base geometry, friction, placement rules |
| `configs/sim/library/materials.yaml` | A1 | material classes |
| `configs/sim/library/styles.yaml` | A1 | controller styles |
| `configs/sim/library/tasks.yaml` | A3 | per-task motion parameters and goal thresholds of the new programs |

**Shapes** (the target object; entity name `object_<shape>`, joint `object_<shape>_joint`, geom `object_<shape>_geom`):

| Shape | Entity | Nominal size (m) | Note |
| :--- | :--- | :--- | :--- |
| box | `object_box` | half-extents 0.03 0.03 0.03 | legacy template body |
| cylinder | `object_cylinder` | radius 0.03, half-height 0.04 | legacy template body |
| sphere | `object_sphere` | radius 0.03 | new |
| capsule | `object_capsule` | radius 0.025, half-length 0.03, axis vertical | new |
| ellipsoid | `object_ellipsoid` | semi-axes 0.035 0.028 0.03 | new |

The width along the finger closing axis stays <= 0.07 m. A scenario scene contains exactly one `object_*` body, the target: both template bodies are removed (or one is renamed and re-shaped) and the home keyframe stays consistent. The target starts at one of the two template home poses with its height set so it rests on the table. Sizes are fixed per shape (no size DR in Phase 6).

**Material classes** (`material_class`; friction is the object's sliding coefficient, recorded as `surface_friction` with today's semantics, i.e. it also sets the table; mass = density x shape volume, recorded as `object_mass_kg`):

| Class | Friction range | Density range (kg/m^3) | Caption EN / JA |
| :--- | :--- | :--- | :--- |
| `wood` | 0.5 .. 0.8 | 400 .. 800 | wooden / 木製 |
| `plastic` | 0.3 .. 0.5 | 900 .. 1400 | plastic / プラスチック製 |
| `metal` | 0.2 .. 0.4 | 2700 .. 7800 | metal / 金属製 |
| `rubber` | 1.0 .. 1.5 | 1000 .. 1300 | rubber / ゴム製 |

A resolved episode carries `material_class` only if its final friction and density both lie in that class's ranges (a family override can move them out, D-6); otherwise the key is absent.

**Environment parts** (`mjcf_entities` names; all static except where marked free):

| Part | Body name(s) | Used by | Geometry (nominal) | Placement |
| :--- | :--- | :--- | :--- | :--- |
| bin | `bin` (one body: floor + 4 wall geoms) | `bin_place` | inner 0.16 x 0.16 m, wall height 0.06 m, wall 0.006 m | centre at the place target on the table |
| shelf | `shelf_board` (one body, one board geom) | `shelf_place` | 0.20 x 0.16 x 0.01 m | centre at the place target, top at table top + `shelf_height_m` |
| obstacle | `obstacle_1`, `obstacle_2` | `cluttered_pick` | static upright box or cylinder, 0.03..0.05 m half-width, 0.08..0.15 m high | beside the approach and transport path, never overlapping target, place point or robot |
| distractor | `distractor_1` .. `distractor_5` (free joint) | `cluttered_pick` | box, cylinder or sphere, 0.02..0.03 m | ring 0.07..0.15 m around the target, non-overlapping |
| stack base | `stack_base_1`, `stack_base_2` (free joint) | `stack` | box, half-extents 0.03 | stacked at the place target |

Placement is a pure function of the resolved scenario parameters and a layout generator `np.random.default_rng(np.random.SeedSequence(episode_seed, spawn_key=(LAYOUT_TAG,)))` (a separate stream, so the controller's `rng` draws are not shifted). Distractor and obstacle shapes are recorded in the `scenario` block of `ground_truth.json` (below), not as entities. Numbering starts at 1 and is dense.

**Recording.** Besides the `controller_params` keys of D-4, a scenario episode's `ground_truth.json` gets one extra top-level key `scenario` (resolved scenario parameters, part names, kinds, poses, sizes, `scenario_config_sha256`); a legacy episode has no such key. The sim-internal interface between A2 and A3 is a frozen pydantic model `ScenarioLayout` defined by A2 in `sim/_mjcf/scenario_parts.py` and passed as `build_scene(..., layout=None)`; `layout=None` is today's code path.

**Legacy byte identity.** A2 captures, before editing, the `mjcf_sha256` of the unmodified builder for a grid (both robots x both legacy shapes x every `ctrl_mode` x every lighting preset x two mass and friction values) and pins them in a test; the modified builder must reproduce every value.

### D-4. `controller_params` keys

Written only for scenario episodes (episodes generated through `scenario_mix` or `families`); a legacy episode carries none of them (absent, not null). Existing keys (the `ControllerParams` dump, program summaries such as `place_xy_m`, `controller_kp_scale`, `controller_kd_scale`, `controller_configs_sha256`) keep their meaning.

| Key | Type | Present in | Meaning |
| :--- | :--- | :--- | :--- |
| `scenario_config_sha256` | sha256 hex str | every scenario episode | sha256 over the sorted `(relative path, file sha256)` lines of `configs/sim/library/*.yaml` and the episode's scenario spec |
| `material_class` | str: `wood`, `plastic`, `metal`, `rubber` | scenario episodes whose friction and density lie in a class (D-3) | material label |
| `controller_style` | str: `cautious`, `nominal`, `aggressive` | every scenario episode | named DR sub-range of D-5 |
| `n_distractors` | int >= 0 | every scenario episode (0 outside `cluttered_pick`) | number of `distractor_<n>` bodies |
| `n_obstacles` | int >= 0 | every scenario episode (0 outside `cluttered_pick`) | number of `obstacle_<n>` bodies |
| `place_target` | str: `table`, `bin`, `shelf`, `stack`, `none` | every scenario episode | `none` for lift-and-hold, `table` for pick, cluttered pick and push |
| `place_height_m` | float | `bin_place`, `shelf_place`, `stack` | world z of the surface the target must rest on |
| `shelf_height_m` | float | `shelf_place` | board top above the table top |
| `n_stack_base` | int 1..2 | `stack` | number of base boxes |
| `push_direction_rad` | float | `push_slide` | world-frame push direction |
| `push_distance_m` | float | `push_slide` | commanded push length |
| `variation_family_id` | str | family members only | D-6 |
| `variation_axis` | str | family members only | D-6 |
| `variation_member` | int >= 0 | family members only | position of the member's value in the family grid |

The target shape is the existing key `target_object` (now one of the five shapes). These keys are catalog-only: no feature reads them and they never reach `SegmentDocument`.

### D-5. Scenario specs, controller styles and resolution

A scenario spec is a plain `SamplerSpec` YAML (the existing format, `sim/sampler.py` unchanged) with `task_type` as a constant. Keys the scenario resolver consumes are reserved and removed before `ControllerParams.from_sampled` / `SceneParams.from_sampled`:

`material_class`, `u_friction`, `u_density`, `controller_style`, `u_approach_speed`, `u_lift_speed`, `u_ik_gain`, `u_kp_scale`, `u_kd_scale`, `n_distractors`, `n_obstacles`, `place_offset_m`, `place_direction_rad`, `shelf_height_m`, `n_stack_base`, `push_direction_rad`, `push_distance_m` (the `u_*` keys are `continuous` on [0, 1)).

A scenario spec must not declare `surface_friction`, `object_mass_kg`, `approach_speed_mps`, `lift_speed_mps`, `ik_gain_per_sec`, `controller_kp_scale` or `controller_kd_scale`: the resolver derives them (friction and density linear in the class range from `u_friction`, `u_density`; mass = density x volume; style knobs from the `u_*` coordinates). All other existing DR keys keep their meaning and may be declared with scenario-specific ranges. Resolution is a pure function of (sampled row, library files).

**Controller styles** (named sub-ranges of existing knobs; no new controller code; `nominal` equals today's default ranges):

| Knob | `cautious` | `nominal` | `aggressive` | Scale |
| :--- | :--- | :--- | :--- | :--- |
| `approach_speed_mps` | 0.12 .. 0.22 | 0.22 .. 0.40 | 0.40 .. 0.60 | linear |
| `lift_speed_mps` | 0.06 .. 0.12 | 0.12 .. 0.30 | 0.30 .. 0.45 | linear |
| `ik_gain_per_sec` | 3.0 .. 5.0 | 4.0 .. 8.0 | 8.0 .. 12.0 | linear |
| `controller_kp_scale` | 0.6 .. 0.9 | 0.6 .. 1.6 | 1.2 .. 1.6 | log |
| `controller_kd_scale` | 1.1 .. 1.6 | 0.6 .. 1.6 | 0.6 .. 0.9 | log |

A1 writes initial ranges; A3 may retune scenario specs, `styles.yaml` and `tasks.yaml` (not `materials.yaml` class definitions or the reserved key set) so that every scenario yields successes and failures on both robots.

### D-6. Variation families and corpus syntax

`Pass1Config` gains two optional fields, absent for every legacy config. When `scenario_mix` is set, `dr_spec` must be the default, `task_types` must be `None`, and `n_episodes` must equal the total of the entries; `robot_models` applies to every spec.

```yaml
pass1:
  robot_models: [franka_panda, ur5e_2f85]
  scenario_mix:                       # independent Sobol samples per scenario spec
    - {spec: configs/sim/scenarios/pick_and_place.yaml, n_episodes: 640}
  families:                           # bases drawn from the scenario's spec, then expanded
    - {kind: twin, scenario: pick_and_place, n_bases: 60}                 # axis robot_model, one member per robot
    - {kind: sweep, scenario: push_slide, axis: surface_friction, values: [0.2, 0.35, 0.5, 0.7, 0.9, 1.2, 1.5], n_bases: 20}
  n_episodes: 6000                    # = sum of scenario_mix + sum of family members
  run_seed: 6001
```

- **Axes.** `twin`: `robot_model` (values = `robot_models` in order). `sweep`: one of `surface_friction`, `object_mass_kg`, `disturbance_force_n`, `target_object`, `controller_style`, `n_distractors`, with an explicit `values` grid (validated against the key's range or vocabulary).
- **Member rule.** A member's job parameters are the base's sampled row with exactly one key replaced or added (the axis key) plus `variation_family_id`, `variation_axis`, `variation_member`. A replaced `controller_style` re-resolves the style knobs from the same `u_*` coordinates; an added `surface_friction` or `object_mass_kg` overrides the resolved value; everything else, including the episode seed (so the controller's jitter and noise draws), is the base's. The material label then follows the D-3 rule.
- **Ids.** `variation_family_id = f"vf{run_seed}-{entry:02d}-{base:04d}"` (`entry` = index in `families`, `base` = base index); `variation_axis` = axis name; `variation_member` = index in `values`.
- **Determinism.** Mix entry `i` samples with the integer seed of `SeedSequence(run_seed, spawn_key=(SCENARIO_TAG, i))`, family entry `j` its bases with `SeedSequence(run_seed, spawn_key=(FAMILY_TAG, j))` (Sobol, prefix-stable per entry; adding an entry never changes another entry's samples). The global episode index orders mix entries, then family entries, then `(base, member)`; episode ids are `episode_id_for(run_seed, global_index, epoch)` as today.
- **Identity.** `Pass1Config.identity()` adds `scenario_mix` (path, spec sha256, count), `families` and `scenario_library_sha256` only when `scenario_mix` is set; a legacy identity is byte-identical.
- Families are never LTR features and never in `SegmentDocument`.

### D-7. Corpora

| Corpus (config file) | Episodes | Rendered | `run_seed` | Mix | Families | Budget |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bench-diverse-tiny` (`configs/sim/bench-diverse-tiny.yaml`) | 30 | 10 % (3) | 6101 | 2 per scenario (14) | twin `pick_and_place` 1 base (2); sweep `surface_friction` `push_slide` [0.3, 0.7, 1.2] (3); sweep `object_mass_kg` `lift_and_hold_with_disturbance` [0.08, 0.3, 1.0] (3); sweep `target_object` `pick_and_place` all five shapes (5); sweep `controller_style` `stack` all three (3) | build < 2 min (CI); every scenario, shape, environment part and family kind at least once (obstacles >= 1, distractors >= 2 by D-2 ranges) |
| `bench-diverse` (`configs/sim/bench-diverse.yaml`) | 6,000 | 10 % (600) | 6001 | 4,880: `pick_and_place` 640, `lift_and_hold_with_disturbance` 640, `cluttered_pick` 800, `bin_place` 700, `shelf_place` 700, `stack` 700, `push_slide` 700 | 1,120 (18.7 %): twins `pick_and_place` 60, `cluttered_pick` 40, `push_slide` 40, `stack` 30 bases (340); `surface_friction` [0.2, 0.35, 0.5, 0.7, 0.9, 1.2, 1.5] `push_slide` 20, `pick_and_place` 15 bases (245); `object_mass_kg` [0.05, 0.08, 0.2, 0.4, 0.7, 1.0, 1.5] `lift_and_hold_with_disturbance` 20, `shelf_place` 10 bases (210); `target_object` five shapes `pick_and_place` 20, `bin_place` 15 bases (175); `controller_style` three styles `stack` 25, `cluttered_pick` 25 bases (150) | approved about 1 h and 19 GB (D-063); built, annotated and indexed (index name `bench-diverse`) under the heavy lock |

Per-scenario totals in `bench-diverse`: `pick_and_place` 965, `lift_and_hold_with_disturbance` 780, `cluttered_pick` 955, `bin_place` 775, `shelf_place` 770, `stack` 835, `push_slide` 920. Pass 2 uses the existing selection (`render_fraction: 0.10`, `min_clean_fraction: 0.30`, `stability_threshold: 0.90`, `seed: 0`) and render settings of `bench-medium`. Seeds 6001 and 6101 differ from every earlier corpus (1001 to 1004, 4001, 5001).

### D-8. The `mjcf_entities` filter

**L1 contract (P6-03, `schemas/search.py`).**

```python
class FilterKind(StrEnum):
    numeric = "numeric"; boolean = "boolean"; enum = "enum"; string = "string"
    string_list = "string_list"   # list-valued field: eq = contains, in = contains any

FILTERABLE_FIELDS              # unchanged: the 29 scalar paths mirrored as columns (F4)
LIST_FILTERABLE_FIELDS: Final[Mapping[str, FilterKind]]  # {"mjcf_entities": FilterKind.string_list}
ALL_FILTERABLE_FIELDS: Final[Mapping[str, FilterKind]]   # FILTERABLE_FIELDS | LIST_FILTERABLE_FIELDS
ENTITY_NAME_PATTERN: Final[str] = r"^[A-Za-z0-9_]{1,64}$"
```

- `RangeFilter` validates `field` against `ALL_FILTERABLE_FIELDS` (JSON-schema `enum` = its sorted keys). For a `string_list` field only `eq` or `in` is allowed (`gte`/`lte` raise); every value is a `str` matching `ENTITY_NAME_PATTERN`. `eq: v` matches a document whose list contains `v`; `in: [a, b]` matches a document whose list contains at least one of them. Matching is exact and case-sensitive. The `RangeFilter` docstring states these semantics (it is part of the pinned plan schema and of the router's structured-output prompt).
- `SoftBoost.filter` on a list field raises `ValueError` (soft boosts stay scalar; no backend needs list boosts).
- Several filters on `mjcf_entities` in one plan are ANDed like any filters.
- The `ParsedSearchPlan` schema pin in `tests/unit/schemas/test_sweep.py` is updated **without** a `SCHEMA_VERSION` bump; its failure message is amended to say that the plan pin is not an indexed contract (this ADR). The `SegmentDocument` pin stays.
- `index/base.py` (Protocol docstring) gains the list-field semantics; "a field outside `ALL_FILTERABLE_FIELDS` raises `ValueError`" replaces the `FILTERABLE_FIELDS` wording.
- Consumers that mirror columns keep iterating `FILTERABLE_FIELDS` and are untouched. `storage/catalog.py` keeps refusing a list-field filter with `ValueError` (unknown field); segment-catalog queries do not support it.

**Local backend (P6-C1).** At open, the backend builds an in-memory entity index (entity -> ordinal set, plus per-row membership usable as a boolean mask) from the stored `doc_z` (F5); it is maintained on `feed`, `delete`, `delete_episode` and published with each snapshot like the alive mask. The DuckDB table, tantivy schema, `LAYOUT_VERSION`, sidecar and manifest are unchanged and nothing is written at open. Vector, event and `param_only` paths AND the entity mask into the exact filter mask; the tantivy paths add a const-score `Query.term_set_query(ORDINAL, ordinals)` clause. The open-time cost on `bench-medium` (44,340 segments) is measured and reported (report-only; expectation a few seconds).

**Vespa backend (P6-C1).** The rendered segment schema gains one field `entities_set` (`array<string>`, `attribute: fast-search`, case-sensitive matching, not indexed, fed from `doc.mjcf_entities`). YQL: `eq` -> `entities_set contains "<v>"`; `in` -> `entities_set in ("<a>", "<b>")` (or an `or` of `contains`, whichever the deployed Vespa accepts; a value is always a bound literal escaped like today's filters). Existing Vespa deployments are refused by the existing stale-application check and must be redeployed (`scripts/vespa_deploy.py`) and re-fed; no Vespa index is frozen or served (Vespa serving is not wired, ADR-0014), and `data/index` holds local indexes only (checked 2026-12-05).

**Contract tests (P6-C1, `tests/integration/test_backend_contract.py` and `reference_backend.py`)** on every channel (`bm25f`, `event_phrase`, `sax_ngram`, the ANN legs, `param_only`): `eq` contains; `in` contains-any; two `mjcf_entities` filters ANDed; combined with a scalar filter; an entity absent from the corpus gives `[]`; `object_box` does not match a document holding only `object_box_2` or `Object_box`; `gte` on `mjcf_entities` raises; filtering happens before top-k (a rare entity still fills k when enough documents hold it); upsert and delete keep membership exact; results agree with a brute-force oracle over the documents. One vespa-marked run on Docker Vespa (approved by D-063) passes the same cases.

**Legacy indexes need no rebuild:** their documents already hold `object_box` / `object_cylinder` / `table_top` in `doc_z`, so a legacy index opens unchanged and filters exactly; a filter on a Phase 6 entity returns `[]` there.

### D-9. Request fields, presets, shaping and variation (L1 placement and L4 semantics)

**L1 (P6-03).** In `schemas/search.py`: `USECASE_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"`, `UseCaseName` (constrained `str`), and on `SearchRequest`: `usecase: UseCaseName | None = None`, `max_per_episode: int | None = Field(default=None, ge=1, le=1000)`, `exclude_same_episode: bool | None = None`. New module `schemas/usecase.py` (imports only sibling schema modules):

```python
class VariationAxis(StrEnum):
    robot_model = "robot_model"; task_type = "task_type"; object_entity = "object"
    task_success = "task_success"; friction_bin = "friction_bin"; mass_bin = "mass_bin"

class OutcomeRelation(StrEnum):
    same = "same"; opposite = "opposite"; any = "any"

FRICTION_BIN_EDGES: Final[tuple[float, float]] = (0.5, 1.0)   # low [0, 0.5), mid [0.5, 1.0), high [1.0, inf)
MASS_BIN_EDGES_KG: Final[tuple[float, float]] = (0.1, 0.65)   # light [0, 0.1), medium [0.1, 0.65), heavy [0.65, inf)
OBJECT_ENTITY_PREFIX: Final[str] = "object_"

def value_bin(value: float, edges: Sequence[float]) -> int: ...      # bisect_right(edges, value)
def object_entity(entities: Sequence[str]) -> str | None: ...       # first entity with OBJECT_ENTITY_PREFIX

class VariationRequest(BaseModel):          # frozen, extra="forbid"
    keep: tuple[VariationAxis, ...] = ()
    vary: tuple[VariationAxis, ...] = ()
    outcome: OutcomeRelation = OutcomeRelation.any
    # validators: no duplicates; keep and vary disjoint; outcome != any forbids task_success in keep or vary

class ResultShaping(BaseModel):             # frozen, extra="forbid"; the resolved values L4 applies
    max_per_episode: int | None = Field(default=None, ge=1, le=1000)
    exclude_same_episode: bool = False

class UseCaseExample(BaseModel):            # frozen, extra="forbid"
    en: NonEmptyStr
    ja: NonEmptyStr

class UseCasePreset(BaseModel):             # frozen, extra="forbid"
    name: UseCaseName
    description: NonEmptyStr
    ranking_profile: RankingProfile | None = None    # None: the router's (or the endpoint's) choice
    default_filters: tuple[RangeFilter, ...] = ()
    top_k: int | None = Field(default=None, ge=1, le=1000)
    mmr_lambda: float | None = Field(default=None, ge=0.0, le=1.0)
    max_per_episode: int | None = Field(default=None, ge=1, le=1000)
    exclude_same_episode: bool | None = None
    keep: tuple[VariationAxis, ...] = ()             # used only with a seed segment (/v1/similar)
    vary: tuple[VariationAxis, ...] = ()
    outcome: OutcomeRelation | None = None
    example_queries: tuple[UseCaseExample, ...] = Field(min_length=2)
    # validator: keep/vary/outcome obey the VariationRequest rules
```

The bin edges equal the router's existing qualifiers (`low_friction` lte 0.5, `high_friction` gte 1.0, `light` lte 0.1, `heavy` gte 0.65), so "low friction" and the friction bin mean the same thing.

**Presets (P6-C3).** One file `configs/search/usecases/<name>.yaml` per preset, validated against `UseCasePreset`; the loader (`search/usecases.py`) requires `name` == file stem and refuses an unknown name with a listing of the known ones (API: 422 `unknown_usecase`). No preset means today's behaviour, bit for bit.

**Precedence.** A request field counts as given iff it is in the request model's `model_fields_set` (JSON key or query parameter present). Request value > preset value > today's default:

| Parameter | Request | Preset | Today's default |
| :--- | :--- | :--- | :--- |
| ranking profile | `profile` | `ranking_profile` | router plan, or the endpoint default (`similar_to_segment.default_profile`, `query_by_example.default_profile`) |
| hard filters | `filters` (and the router's) | `default_filters` | profile `default_filters` |
| `top_k` | `top_k` | `top_k` | profile `top_k` |
| MMR | (none) | `mmr_lambda` | profile `mmr_lambda` |
| `max_per_episode` | `max_per_episode` | `max_per_episode` | none (no cap) |
| `exclude_same_episode` | `exclude_same_episode` | `exclude_same_episode` | false (`/v1/similar` still never returns the seed segment) |
| `keep`, `vary`, `outcome` (each separately) | query parameter | `keep`, `vary`, `outcome` | empty, empty, `any` |

Filter tiers merge by field like today's `merge_default_filters`: request and router filters > keep filters > preset `default_filters` > profile `default_filters` (a higher tier replaces a lower tier's filter on the same scalar field; filters on `mjcf_entities` are ANDed across tiers, never replaced). A keep axis and a request filter on the same scalar field is a contradiction: 422 `variation_conflicts_filter`. Preset default filters and keep filters are merged after `user_plan` is captured, exactly like profile defaults, so they are in `QueryContext.plan` (logged) but never become `param_targets`.

**Variation on `GET /v1/similar/{segment_id}` (P6-C5).** Query parameters `keep`, `vary` (comma-separated axis names), `outcome` (`same`, `opposite`, `any`), plus `usecase`, `max_per_episode`, `exclude_same_episode`. The seed is the stored segment. Axis mapping:

| Axis | Seed value | `keep` (exact hard filter added to the plan) | `vary` (candidate must differ) |
| :--- | :--- | :--- | :--- |
| `robot_model` | `params.robot_model` | `params.robot_model eq seed` | display filter: candidate value != seed |
| `task_type` | `params.task_type` | `params.task_type eq seed` | display filter |
| `object` | `object_entity(seed.mjcf_entities)`; none -> 422 `seed_has_no_object` | `mjcf_entities eq seed` | display filter: candidate's `object_entity` defined and != seed |
| `task_success` | `params.task_success` | `params.task_success eq seed` | exact hard filter `params.task_success eq not seed` (equivalent for a bool, better recall) |
| `friction_bin` | `value_bin(params.surface_friction, FRICTION_BIN_EDGES)` | `params.surface_friction` with the bin's bounds: `gte` lower edge (omitted for bin 0), `lte math.nextafter(upper, -inf)` (omitted for the last bin) | display filter: candidate bin != seed bin |
| `mass_bin` | `value_bin(params.object_mass_kg, MASS_BIN_EDGES_KG)` | as `friction_bin` on `params.object_mass_kg` | display filter |

`outcome=same` is `keep=task_success`; `outcome=opposite` is `vary=task_success`. Every axis is an episode-level value, so all segments of one episode share it. Keep and vary on `/v1/search` and `/v1/search/example` are out of scope; a preset's keep/vary there is ignored with a response note.

**Where shaping runs (L4, `search/postprocess.py`, P6-C4; vary hook used by P6-C5).** Order: per-episode Temporal IoU NMS (mandatory, unchanged) -> display filters (exclusion of the example's episode when `exclude_same_episode` and the request has a seed segment; vary predicates) -> selection to top-K under the per-episode cap (`mmr_lambda == 1`: walk in rank order and skip a candidate whose episode already has `max_per_episode` displayed; `mmr_lambda < 1`: the greedy MMR loop skips such candidates) -> top-K. Because every display filter is episode-level and NMS is per episode, running NMS first is equivalent to running it after the filters. New suppression reasons: `same_episode`, `vary_axis`, `episode_cap`. The pool is not back-filled: a query may return fewer than K hits. Defaults (no cap, no exclusion, no vary) reproduce today's output exactly.

**LTR reranking and logging.** Nothing changes in what is scored or logged per candidate: every hydrated candidate is reranked by the injected `Reranker` and logged as today (`FeatureLog.features` from `ltr/features.py`; `rank_pre_postprocess` = the reranker's rank before NMS and shaping). Shaping only decides what is displayed; `Reranker.finalize` receives the displayed ids, so a shaped-out candidate keeps `rank_displayed = None` like an NMS-suppressed one, and IPW keeps using the displayed rank. `QueryLogRecord.plan` is the effective plan (with preset and keep filters, as it already holds profile defaults); `param_targets` derive from the user plan and the example as today. The use-case name, the shaping values and the vary axes are not in any log record (no log-schema change); they appear in the response `notes` and, with `debug`, in the suppression list. A later retrain cannot tell preset traffic apart except through the plan's filters (backlog B-69).

### D-10. The six presets

| Preset | Intent | `ranking_profile` | `default_filters` | `top_k` | `mmr_lambda` | `max_per_episode` | `exclude_same_episode` | keep / vary / outcome | Example queries (EN / JA) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `qa_failure_triage` | QA: triage failures by cause, one segment per episode | null (router) | `params.task_success eq false` | 20 | null | 1 | true | - | "failed shelf placements" / "棚への配置に失敗したケース"; "collisions on a cluttered table" / "散らかったテーブルでの衝突" |
| `controller_debug` | controls engineer: unstable behaviour by waveform and events | `sensor_anomaly_debug` | none | 20 | null | 2 | true | - | "slip while lifting a heavy object" / "重い物体を持ち上げ中に滑った"; "force spike during stacking" / "積み上げ中の力覚スパイク" |
| `dataset_curation` | clean, diverse episodes for IL / VLA | `training_data_mining` (its defaults: success, stability >= 0.8, MMR 0.2) | none beyond the profile's | 50 | null | 1 | true | - | "clean successful stacking" / "きれいに積み上げに成功した例"; "successful bin placement with the Franka" / "Frankaでビンに置くのに成功した例" |
| `sim_to_real_match` | simulation that matches real conditions | `sim_config_match` | none | 20 | null | 1 | true | - | "UR5e picking a cylinder with friction 0.4 and mass 0.8 kg" / "摩擦0.4、質量0.8kgの円柱をUR5eでつかむ"; "Franka pushing a sphere on a low-friction table" / "低摩擦のテーブルでFrankaが球体を押す" |
| `scene_browse` | find scenes visually | `scene_discovery` | none | 20 | null | 1 | false | - | "grasping a cylinder on a cluttered table" / "散らかったテーブルで円柱をつかむ"; "placing a capsule into a bin" / "カプセルをビンに入れる" |
| `device_recall` | a robot recalls past cases like its current segment (over `/v1/similar`) | `sim_config_match` (RRF-served, lowest latency target, motion and `param_only` legs) | none | 10 | null | 1 | true | keep `robot_model`, `task_type` | "UR5e stacking boxes" / "UR5eで箱を積む"; "Franka push and slide" / "Frankaで押して滑らせる" (text form; keep is ignored without a seed) |

No preset changes a served model: profiles serve what `configs/ltr/ship.yaml` and ADR-0019 say. The example queries are frozen in P6-C3 before `bench-diverse` exists; if G6-5 finds an empty result, the fix and its reason are recorded in the Phase 6 log.

### D-11. Router glossary and caption vocabulary

B2 (captions) and C2 (router) run in the same wave; these words are fixed here so both agree. Captions emit the EN/JA words; the router recognises at least these surfaces (more are allowed).

**Glossary (`configs/search/glossary_ja_en.yaml`), filters:**

| Entry (category) | EN surfaces | JA surfaces | Filter |
| :--- | :--- | :--- | :--- |
| box (object, existing) | box, boxes, cuboid, crate, block, blocks | 箱, ボックス, 直方体, ブロック | `mjcf_entities eq object_box` |
| cube (object, existing) | cube, cubes | 立方体, キューブ | `mjcf_entities eq object_box` |
| cylinder (object, existing) | cylinder, cylinders, cylindrical | 円柱, 円筒, シリンダ, シリンダー | `mjcf_entities eq object_cylinder` |
| sphere (object, existing) | sphere, spheres, ball, balls, spherical | 球体, 球形, ボール | `mjcf_entities eq object_sphere` |
| capsule (object, new) | capsule, capsules, pill | カプセル | `mjcf_entities eq object_capsule` |
| ellipsoid (object, new) | ellipsoid, ellipsoids, egg-shaped, oval | 楕円体, 楕円球, 卵形 | `mjcf_entities eq object_ellipsoid` |
| bin (object, new; ビン and bin move here from `container`) | bin, bins, tote | ビン | `mjcf_entities eq bin` |
| shelf (object, new) | shelf, shelves, rack | 棚 | `mjcf_entities eq shelf_board` |
| obstacle (object, new) | obstacle, obstacles | 障害物 | `mjcf_entities in [obstacle_1, obstacle_2]` |
| `cluttered_pick` (task, new) | cluttered, clutter, cluttered table, messy table | 散らかった, 散らかったテーブル, 雑然とした | `params.task_type eq cluttered_pick` |
| `bin_place` (task, new) | into the bin, in the bin, bin placement, place in a bin | ビンに入れ, ビンに置, ビンへの配置, 箱に入れ, 箱の中に入れ | `params.task_type eq bin_place` |
| `shelf_place` (task, new) | on the shelf, onto the shelf, shelf placement | 棚に置, 棚に載せ, 棚への配置 | `params.task_type eq shelf_place` |
| `stack` (task, new) | stack, stacks, stacking, stacked | 積み上げ, 積む, 積んだ, 積み重ね, スタック | `params.task_type eq stack` |
| `push_slide` (task, new) | push, pushes, pushing, pushed, push and slide | 押して滑らせ, 押す, 押して, 押した, 押し滑らせ, プッシュ | `params.task_type eq push_slide` |
| topple / collapse (failure mode `drop`, new surfaces) | toppled, tipped over, topple, collapsed, collapse | 倒れ, 転倒, 崩れ | `params.failure_mode eq drop`, `params.task_success eq false` (as the existing `drop` entry) |

Rules: longest match wins, so a task phrase consumes the environment or shape word inside it (`箱に入れる` gives `bin_place`, not `object_box`); negated mentions never become filters (existing negation handling); several shape words give one `in` filter over their entities; `container`, `tray`, `容器`, `トレイ` stay lexical; `slide`/`sliding` are not `push_slide` surfaces (they collide with the existing `slip` aliases); the bare `球` is not a surface (compounds). **Lexical only (no filter):** materials (existing `descriptor` entries `metal`, `plastic`, `wooden`, `rubber`) and styles (new `descriptor` entries `cautious` with 慎重, 慎重な and `aggressive` with 攻撃的, アグレッシブ).

**Plans without new vocabulary stay exact.** "New vocabulary" = every surface form of a glossary entry added or changed in Phase 6 (the box, cube, cylinder and sphere entries count as changed). For every query in `configs/search/gold_queries.yaml`, the frozen block of `configs/search/hard_queries.yaml` and the router fixture plans, the Phase 6 plan equals the pre-Phase-6 plan unless the query contains new vocabulary. For the 20 existing queries that name box, cube or cylinder (F8), the router tests apply one documented mechanical rule (the shape word adds its `mjcf_entities` filter to the frozen expectation); the frozen block, its sha256 and the hallucination ceilings stay unchanged. C2 writes a 60-query hard set (`configs/search/hard_queries_p6.yaml`, 30 EN, 30 JA: shapes, environment, new tasks, materials, styles, topple and collapse, numbers mixed with new words, confusables such as `箱に入れる` and negation) before any router code; all 60 must pass; an expectation changed after implementation is recorded as an erratum in that file.

**Caption words (`configs/pipeline/caption_templates.yaml`, B2):** tasks `cluttered_pick` "pick from a cluttered table" / "散らかったテーブルからのピック", `bin_place` "bin placement" / "ビンへの配置", `shelf_place` "shelf placement" / "棚への配置", `stack` "stacking" / "積み上げ", `push_slide` "push-and-slide" / "押し滑らせ"; shapes capsule "capsule" / "カプセル", ellipsoid "ellipsoid" / "楕円体" (box, cylinder, sphere existing); parts bin "bin" / "ビン", shelf "shelf" / "棚", obstacle "obstacle" / "障害物", distractors as a count phrase ("with {n} other objects on the table" / "テーブル上に他の物体が{n}個"), stack bases ("on a stack of {n} boxes" / "{n}個の箱の上"); materials as in D-3; styles "with a cautious controller" / "慎重な制御で", "with an aggressive controller" / "攻撃的な制御で" (`nominal` not narrated); per-task failure wording `push_slide` + `drop` "the object toppling" / "物体の転倒", `stack` + `drop` "the stack collapsing" / "積み上げの崩れ". Captions read these from the episode's `controller_params` (`CaptionFacts` gains optional scenario facts, default `None` = not narrated) and stay byte-identical for legacy episodes. `mjcf_entities` extraction gains `environment_body_patterns` in `annotator.yaml` (`bin`, `shelf_board`, `obstacle_[0-9]+`, `distractor_[0-9]+`, `stack_base_[0-9]+`; full-match regexes, appended after the surfaces in document order; default empty = today's rule).

### D-12. G6 deterministic checklist

One acceptance script (P6-E1, `data/reports/p6/`) computes every check through the public API in process (the UI's path), prints its raw numbers and writes `data/reports/p6/g6.json`. Indexes: `bench-diverse` (built by P6-F2) and a fresh clone of `bench-medium` (`cp -c -R` to `data/index/bench-medium-p6`; the original is only read by `scripts/frozen_inputs.py`). Requests use no preset unless stated, `top_k` 10.

| # | Check | Threshold (all must hold) | Computation |
| :--- | :--- | :--- | :--- |
| G6-1 | Coverage and outcomes (`bench-diverse` catalog, `run_id == "bench-diverse"`) | 6,000 episodes; 7 task types; per task type success rate in [0.10, 0.90] and `divergence` share <= 0.01; per (task type, robot) >= 1 success and >= 1 failure; per (task type, allowed shape) >= 20 episodes; per material class >= 200; per style >= 200; every family complete (all members present) and its members' `controller_params` and episode fields equal except the axis-derived ones (axis key, `object_mass_kg` and `surface_friction` for their sweeps, `material_class` per D-3, robot-specific fields for twins) | DuckDB over the catalog; failure-mode histogram and rendered count per task type printed (report-only) |
| G6-2 | Shape precision@10 | 20 queries: EN "pick up a {s}", "the {s} slipped"; JA "{j}をつかむ", "{j}が滑った" with s in box, cylinder, sphere, capsule, ellipsoid and j in 箱, 円柱, 球体, カプセル, 楕円体. On `bench-diverse`: every plan holds `mjcf_entities eq object_<s>`, exactly 10 hits, every hit's `mjcf_entities` contains `object_<s>` (precision@10 = 1.0). On the `bench-medium` clone: box and cylinder queries likewise precision 1.0 with 10 hits; sphere, capsule, ellipsoid queries return 0 hits | hit documents fetched with `GET /v1/segments/{id}` |
| G6-3 | Result shaping | With `max_per_episode = 1`: for the 20 shape queries, all preset example queries and the regression query set (G6-6e) on `bench-diverse`, distinct episode ids == number of hits for every query; with `max_per_episode = 2` no episode appears more than twice | per-query counts |
| G6-4 | Keep and vary | Probes on `bench-diverse`, seed = the `sliding_2s` segment starting at 2.0 s of member 0 of the first 5 families (by id) of each family kind: twin `keep=task_type,object&vary=robot_model`; friction `keep=robot_model,task_type,object&vary=friction_bin`; mass `keep=robot_model,task_type&vary=mass_bin`; shape `keep=robot_model,task_type&vary=object`; style `keep=robot_model,task_type,object`; plus 5 twin seeds with `keep=robot_model,task_type,object&outcome=opposite` and 5 seeds with `usecase=device_recall`. Every hit equals the seed on each keep axis, differs on each vary axis, satisfies the outcome relation, is never the seed segment and, with `exclude_same_episode`, never from the seed's episode; every family-kind probe returns >= 1 hit; two identical calls return identical hit lists | seed values from the seed document, hit values from fetched documents and `value_bin` |
| G6-5 | Presets | All six YAMLs load; every example (EN and JA) returns >= 1 hit on `bench-diverse`; every hit satisfies the effective default filters (preset and profile); the preset's cap holds; `usecase=no_such_preset` gives 422 | per preset, per example |
| G6-6a | Legacy config identity | `CorpusConfig.config_sha256()` of `bench-tiny`, `bench-small`, `bench-medium`, `bench-gate`, `bench-gate2` equals the pins in "Measurements" | `load_corpus_config(name).config_sha256()` |
| G6-6b | Legacy sample vectors | sha256 of `json.dumps([r.model_dump(mode="json") for r in sample(c.sampler_spec(), c.n_episodes, c.run_seed)], sort_keys=True, separators=(",", ":"), allow_nan=False)` for `bench-tiny`, `bench-small`, `bench-medium` (`c` = the corpus's `pass1`) equals the pins | as stated |
| G6-6c | Legacy fingerprints (implies `qpos` within 1e-6: identical bytes) | `bench-small` rebuilt into a scratch data dir (heavy lock) has fingerprint `0879f26f...` (stored manifest); `bench-tiny` rebuilt into a scratch data dir equals the baseline captured from the pre-Phase-6 code (D-13 baseline step). If the baseline rebuild of `bench-small` already differs from the stored value, the baseline rebuild is the reference and the difference is reported | `robosearch corpus build` + `corpus fingerprint` with `ROBOSEARCH_DATA_DIR=<scratch>` |
| G6-6d | Legacy lakes and indexes untouched | `scripts/frozen_inputs.py check` passes against `data/reports/p4-iter2/frozen.sha256.json`; sha256 of every file under `data/index/{bench-small,bench-gate,bench-gate2}` and of the legacy catalog rows (per run id, the frozen-inputs method) equal the baseline | before and after the Phase 6 heavy jobs |
| G6-6e | Legacy top-10 regression | Query set: all 264 texts of `gold_queries.yaml` and the frozen block of `hard_queries.yaml`. Baseline: plans and top-10 `(segment_id, rank, score)` from the pre-Phase-6 code (commit `b635854`, read-only export) on a fresh `bench-medium` clone with the production services (`build_default_services`, `ship.yaml` as served). Phase 6: the same on another fresh clone. Every query whose plan changed contains new vocabulary (D-11), and the change only adds `mjcf_entities` or new `task_type` filters or the lexical expansions of the changed entries; every query whose plan is unchanged has identical top-10 ids in identical order and scores within 1e-9 | heavy lock; the plan diff and the max score difference are printed |
| G6-7 | Latency smoke (report only, not gated) | p50 and p95 per preset over its examples (5 warm repetitions) and over the G6-4 `/v1/similar` probes, on `bench-diverse` | `SearchTimings.total_ms` |
| G6-8 | Quality gates | `ruff check`, `ruff format --check`, `pyright`, `lint-imports`, `pytest tests/unit`, `pytest tests/sim_smoke`, `pytest tests/integration`; the one vespa-marked contract run of P6-C1 recorded with its output | orchestrator after the last fan-in |

### D-13. Ownership map

Waves as on the board (at most 4 writers; the Phase 0 shared-tree exception of D-065 applies, so paths are strictly disjoint inside a wave and every row runs scoped checks only). No row edits a single-writer hotspot except P6-03 (`schemas/*`). Test file names below are new files unless they already exist.

| Row (wave, agent) | May write |
| :--- | :--- |
| P6-03 (W0, architect) | `src/robosearch/schemas/search.py`, `src/robosearch/schemas/usecase.py` (new), `src/robosearch/schemas/__init__.py`, `src/robosearch/index/base.py` (docstring only), `tests/unit/schemas/test_search.py`, `tests/unit/schemas/test_sweep.py` (plan pin and message), `tests/unit/schemas/test_usecase.py`, `tests/unit/schemas/test_exports.py`, `tests/p6_fixtures.py` (pure-Python builders of Phase 6 `SegmentDocument`s with the new entity names, shared read-only by C1, C4, C5, D1 tests). Not `tests/fixtures/` (generated) |
| P6-A1 (W1, dev-sim) | `src/robosearch/sim/scenario.py` (new: spec loading, reserved keys, resolution, families, scenario job planning), `src/robosearch/sim/_pass1/config.py`, `src/robosearch/sim/pass1_physics.py` (`episode_jobs` delegation only), `configs/sim/scenarios/*.yaml` (7, create), `configs/sim/library/materials.yaml`, `configs/sim/library/styles.yaml`, `tests/unit/sim/test_scenario_spec.py`, `tests/unit/sim/test_scenario_families.py`, `tests/unit/sim/test_scenario_legacy.py` (pins of G6-6a, G6-6b) |
| P6-A2 (W1, dev-sim) | `src/robosearch/sim/_mjcf/scenario_parts.py` (new, incl. `ScenarioLayout`), `src/robosearch/sim/_mjcf/apply.py`, `src/robosearch/sim/_mjcf/params.py`, `src/robosearch/sim/mjcf_builder.py`, `src/robosearch/sim/robot_descriptor.py` (Literal widening, in-memory object specs only), `src/robosearch/sim/_collision.py` (new keyword-only argument), `configs/sim/library/objects.yaml`, `configs/sim/library/environment.yaml`, `tests/unit/sim/test_scenario_parts.py`, `tests/unit/sim/test_builder_legacy_pins.py`, `tests/sim_smoke/test_scenario_parts_smoke.py` |
| P6-C1 (W1, dev-ml) | `src/robosearch/index/local_backend.py`, `src/robosearch/index/_local/**`, `src/robosearch/index/vespa_backend.py`, `src/robosearch/index/_vespa/**`, `vespa_app/templates/**`, `tests/integration/test_backend_contract.py`, `tests/integration/reference_backend.py`, `tests/integration/contract_support.py`, `tests/integration/test_vespa_backend_live.py`, `tests/unit/index/**`, `tests/unit/test_schema_index_parity.py` |
| P6-C4 (W1, dev-search) | `src/robosearch/search/postprocess.py`, `src/robosearch/search/orchestrator.py`, `tests/unit/search/test_postprocess.py`, `tests/unit/search/test_postprocess_shaping.py`, `tests/unit/search/test_orchestrator_shaping.py` |
| P6-A3 (W2, dev-sim) | `src/robosearch/sim/controllers/**`, `src/robosearch/sim/_pass1/episode.py`, `src/robosearch/sim/canonical.py` (only if the recorder needs the scenario object spec), `configs/sim/library/tasks.yaml`, retuning of `configs/sim/scenarios/*.yaml` and `configs/sim/library/styles.yaml`, `tests/unit/sim/controllers/test_scenario_controllers.py`, `tests/unit/sim/test_scenario_episode.py`, `tests/sim_smoke/test_scenario_outcomes.py` (40-episode probe per scenario and robot) |
| P6-B2 (W2, dev-pipeline) | `configs/pipeline/caption_templates.yaml`, `configs/pipeline/annotator.yaml`, `src/robosearch/pipeline/captioner_template.py`, `src/robosearch/pipeline/annotator.py`, `src/robosearch/pipeline/_annotate/config.py`, `src/robosearch/pipeline/_annotate/entities.py`, `tests/unit/pipeline/test_captioner_template.py`, `tests/unit/pipeline/test_captioner_template_p6.py`, `tests/unit/pipeline/test_annotator_entities_p6.py` |
| P6-C2 (W2, dev-search) | `src/robosearch/search/query_router.py`, `src/robosearch/search/_router/**`, `configs/search/glossary_ja_en.yaml`, `configs/search/router.yaml`, `configs/search/hard_queries_p6.yaml` (new), `tests/unit/search/test_router_*.py`, `tests/unit/search/test_query_router_*.py`, `tests/unit/search/gold_support.py` |
| P6-C3 (W2, dev-search) | `configs/search/usecases/*.yaml` (6), `src/robosearch/search/usecases.py` (new), `src/robosearch/search/orchestrator.py`, `src/robosearch/search/_orchestrator/defaults.py`, `src/robosearch/search/_orchestrator/config.py`, `tests/unit/search/test_usecases.py`, `tests/unit/search/test_orchestrator_usecase.py` |
| P6-B1 (W3, dev-pipeline) | `configs/pipeline/physics_events.yaml` (expected: no change, D-1), `tests/unit/pipeline/test_scenario_event_probe.py`, `data/reports/p6/b1/` (probe report; the brief must grant it) |
| P6-C5 (W3, dev-search) | `src/robosearch/search/variation.py` (new: axis to filter or predicate), `src/robosearch/search/orchestrator.py`, `src/robosearch/search/postprocess.py` (new suppression reason only), `tests/unit/search/test_variation.py`, `tests/unit/search/test_orchestrator_variation.py` |
| P6-D1 (W4, dev-api) | `src/robosearch/api/models.py`, `src/robosearch/api/routes_search.py` (incl. `GET /v1/usecases` for the selector), `src/robosearch/api/routes_ui.py`, `src/robosearch/api/ui_static/**`, `src/robosearch/cli.py` (`search --usecase --max-per-episode --exclude-same-episode`, new `similar SEGMENT_ID --keep --vary --outcome --usecase`), `tests/unit/api/test_search_usecase_routes.py`, `tests/unit/api/test_similar_variation_routes.py`, `tests/unit/test_cli_usecase.py`, `tests/ui/test_ui_preset_selector.py` |
| P6-F1 (W4, dev-sim) | `configs/sim/bench-diverse-tiny.yaml`, `configs/sim/bench-diverse.yaml`, `tests/sim_smoke/test_diverse_tiny.py` (build time, pinned fingerprint, reproducibility), `tests/integration/test_diverse_tiny_search.py` (annotate, index, entity filter, presets, keep and vary end to end with mock providers) |
| P6-E1 (W5, evaluator) | `data/reports/p6/` only (the acceptance script and its outputs) |
| P6-F2 (W5, orchestrator) | `data/` (the `bench-diverse` lake rows, corpus manifest and `data/index/bench-diverse`), `docs/benchmarks.md` |

**Sequencing and overlaps.**

- `search/orchestrator.py`: C4 (W1) -> C3 (W2) -> C5 (W3). `search/postprocess.py`: C4 (W1) builds a generic display-filter hook with a reason string; C5 (W3) only adds the `vary_axis` reason and uses the hook.
- `configs/sim/scenarios/*.yaml` and `configs/sim/library/styles.yaml`: A1 creates (W1), A3 may retune (W2); nobody edits them after W2.
- `sim/_pass1/episode.py` is A3's alone (W2): it wires resolution (A1), layout (A2) and controllers; A1 and A2 deliver pure functions and the `ScenarioLayout` model with the interfaces of D-3 to D-6, so W1 needs no shared file.
- Pipeline: B2 (W2) before B1 (W3); disjoint files.
- `tests/integration/`: C1 edits the contract files (W1); F1 adds new files only (W4).
- **Baseline step (orchestrator, before the first Phase 6 source change is integrated, or later from a read-only export of commit `b635854`, which is the pre-Phase-6 source):** rebuild `bench-tiny` and `bench-small` into scratch data dirs and record their fingerprints; record the file digests of the legacy indexes and catalog rows; record the G6-6e plans and top-10 lists. This is not a board row yet (see risks).

## Consequences

- No legacy index, lake, catalog, served model or corpus identity changes; `bench-medium` stays frozen. The only behaviour change on legacy indexes is intended: queries naming box, cube or cylinder now get an exact object filter (blog example 3 is fixed without a rebuild).
- The `ParsedSearchPlan` schema pin changes without a `SCHEMA_VERSION` bump (the plan is not an indexed document); the LLM fallback prompt (parked, ADR-0005) sees the new field name.
- The annotation identity changes for every run (caption, annotator config); a legacy run is re-annotated only if `annotate` is run on it, and must then produce byte-identical segment documents (B1, B2 tests on `bench-tiny`).
- Existing Vespa deployments must be redeployed and re-fed (stale-application check); local indexes need nothing.
- Coupling (CLAUDE.md §9.2): no schema rule trigger (`SegmentDocument` unchanged), no feature rule trigger (`FEATURE_SPEC` unchanged), no provider rule trigger.
- Invariants: 6 (features only in `ltr/features.py`, logged as today), 7 (NMS stays first and mandatory), 9 (all new randomness from seeded `SeedSequence` streams), 12 (manifest unchanged) are preserved by construction.
- More episode-level knobs now live only in `controller_params` (catalog), so they are filterable in DuckDB but not in the index; dedicated index fields stay backlog B-68.

## Measurements / evidence

Reference values for G6-6 (read-only commands on the reference machine, 2026-12-05; the current source equals commit `b635854`).

| Item | Value | Command | Date |
| :--- | :--- | :--- | :--- |
| `config_sha256` bench-tiny | `eb8057502d6df04a376917506179122a960187b459a9ac98f96c9e939264bc79` (no stored manifest) | `uv run --no-sync python -c "from robosearch.sim.corpus import load_corpus_config; print(load_corpus_config('bench-tiny').config_sha256())"` | 2026-12-05 |
| `config_sha256` bench-small | `ae1d5d8188e9bb0eca9491fbbcec59a8dae3bbdddca128dca6312d7f95c3f7f1` (equals `data/corpora/bench-small.json`) | same, `bench-small` | 2026-12-05 |
| `config_sha256` bench-medium | `43b2e6c039f566cca95c4dc9de614bf6a2237d31f4d0ad29b2347cd366f75413` (equals stored) | same | 2026-12-05 |
| `config_sha256` bench-gate | `78b5add9984b73b633f2c51f70335e3b2261ef14d8fe0bda1f40d667093563e4` (equals stored) | same | 2026-12-05 |
| `config_sha256` bench-gate2 | `bd0d2a4140b09cc7132af73ba76737749eb32b2cea9c741480543e6c1c074620` (equals stored) | same | 2026-12-05 |
| stored fingerprint bench-small | `0879f26f4fc558c5e8816d7803250276a0d6594b42e06193e50b03aba8f5509b` | `json.load(open('data/corpora/bench-small.json'))['report']['fingerprint']` | 2026-12-05 |
| stored fingerprint bench-medium | `dbc5a8f833a267d4be5453392fd6193905418eeb8f9f1adf71be8f627056a04e` | same file pattern | 2026-12-05 |
| stored fingerprint bench-gate / bench-gate2 | `91992b8f7da216cd895c878d616c7313080933d7039a4bd470a84b0e16b5ba9b` / `b096be495dffec813aeccc9feda33b174fc119f8d928c4262ba4088430f4253d` | same file pattern | 2026-12-05 |
| sample vectors bench-tiny (20) | `2f65ce3cb88ee033c9c3a96079f36a8e3e5c494fa89556bee4addb615c8e13df` | G6-6b formula | 2026-12-05 |
| sample vectors bench-small (200) | `8d2a8369a8e8e88adea6cd3aa43876904483b256deba8f72f43d1937ab673593` | G6-6b formula | 2026-12-05 |
| sample vectors bench-medium (2,000) | `6bee8dad9ad6b33f8badfaf76d161069e36a33bcfa848e7146d0240dc8dae55c` | G6-6b formula | 2026-12-05 |
| `controller_configs_sha256()` | `0eee7f143be9cc1b653361ebdd2ac23b1e96f50b86685c73cfd313938dd37653` | `from robosearch.sim._pass1.config import controller_configs_sha256` | 2026-12-05 |
| existing router queries naming box, cube or cylinder | gold 10 of 145, hard 10 of 119 | `grep '{id: '` on each file, piped to a case-insensitive `grep -c -E` over the box, cube, cylinder, sphere and bin surfaces (EN and JA) | 2026-12-05 |
| local indexes present | `bench-gate`, `bench-gate2`, `bench-medium`, `bench-medium-i2`, `bench-small`, `bench-small-v2` (all local, no `vespa_index.json`) | `ls data/index/` | 2026-12-05 |

## Follow-ups

- [ ] P6-03: L1 contracts of D-8 and D-9, pins, `tests/p6_fixtures.py`.
- [ ] Orchestrator: the baseline step of D-13 before the first W1 integration (or from commit `b635854`).
- [ ] P6-DOC: update `docs/spec/phase6-scenarios.md` (§4.7) to this ADR (failure-event wording of D-2, `stack_base_<n>`, `n_obstacles`, list-field map), set this ADR to accepted in the registry once the user confirms.
- [ ] Backlog B-69 note: LTR collection and evaluation route texts with the Phase 6 router (F9); Tier 1 query generation mentions shapes (`configs/ltr/labels.yaml` `p_shape: 0.6`), so a future retrain sees `mjcf_entities` filters on those queries.

## Related

- Tasks: P6-00, P6-01, P6-03, P6-A1 to P6-A3, P6-B1, P6-B2, P6-C1 to P6-C5, P6-D1, P6-E1, P6-F1, P6-F2, P6-EV, G6 ([board](../plans/tasks-phase-6.md)); decisions D-062 to D-065.
- Spec sections: CLAUDE.md §3.1, §4.1, §4.5, §4.6, §4.7 ([phase6-scenarios](../spec/phase6-scenarios.md)), §7 Phase 6 ([build blueprint](../spec/build-blueprint.md)), §8, §9.2.
- Other ADRs: [ADR-0001](0001-reranker-injection.md) (reranker injection), [ADR-0002](0002-local-index-stack.md) (local index), [ADR-0005](0005-router-llm.md) (rules-only router), [ADR-0010](0010-recall-request-and-candidate-contract.md) (filter and candidate contract), [ADR-0013](0013-feedback-loop-and-promotion.md) (IPW and displayed rank), [ADR-0014](0014-vespa-backend.md) (Vespa), [ADR-0018](0018-mjx-pass1-backend.md) (MJX scope), [ADR-0019](0019-phase4-iteration-2.md) (served scope, frozen-input check).

## Addendum 2026-12-05 (P6-E0, PLAN D-066)

G6-6d's `frozen_inputs.py check` compares against `data/reports/p6/baseline/frozen.baseline.sha256.json` (taken by P6-E0 from the pre-Phase-6 state) instead of `data/reports/p4-iter2/frozen.sha256.json`, which predates the 2026-12-04 G3 latency evidence run and therefore differs in 89 `p3-eval-cf330fdf543c` paths. Baseline values captured by P6-E0 (`data/reports/p6/baseline/README.md`): G6-6a and G6-6b equal the pins; `bench-tiny` rebuild fingerprint `4627f797870d8fa31eab8915788babda3ac769e77234aec180aef6b845d94eaa` (new reference); `bench-small` rebuild fingerprint `0879f26f4fc558c5e8816d7803250276a0d6594b42e06193e50b03aba8f5509b` (equals the stored value); G6-6e baseline: 264 queries (262 answered, 2 deliberate empty queries rejected with 422), two runs byte-identical.

## Addendum 2026-12-05 (P6-B1 probe, PLAN D-068)

The P6-B1 probe showed that the unchanged drop rule labels successful raised placements as drops (`shelf_place` 12/12, `stack` 11/12 successes with `OBJECT_DROP`). D-1's "detector unchanged" is relaxed for this one rule, with the same legacy guarantee: the detector takes an optional support height (`controller_params.place_height_m`, scenario episodes only) and compares the release with it; episodes without the key (every legacy episode) take the identical code path and annotate byte-identically; the rule works on time relative to the first sample (exact for legacy data, which starts at 0) to remove a float edge found by the existing time-offset property test. `configs/pipeline/physics_events.yaml`, `windowing.yaml` and `sax.yaml` stay byte-identical; no token or phase is added.

## Addendum 2026-12-05 (P6-E1, PLAN D-069)

G6-1's family-equality check treats as axis-derived, in addition to the D-12 list: `object_mass_kg` for `target_object` sweeps (same density, different volume); `controller_id` for twins; the five style knobs for style sweeps; and the geometry-derived controller summaries (`place_xy_m`, `place_height_m`, `transit_z_m`, `place_tool_z_m`, `push_start_xy_m`, `push_end_xy_m`, `push_target_xy_m`, `push_contact_offset_m`, `push_tool_z_m`, `push_tool_yaw_rad`) for twins and shape sweeps. The controllers' random draws must still be equal. Known limitation: a shape sweep also moves the start pose and place side, because each shape uses a fixed template slot (backlog B-72).

## Addendum 2026-12-05 (P6-RV review fix cycle)

- The D-068 drop-rule change also adds a fixed comparison tolerance `HEIGHT_ATOL_M = 1e-9` m on the legacy path (no support height): a legacy clearance within 1e-9 m of the 0.05 m drop threshold or the 0.02 m raised-release threshold may now classify differently. This is a deliberate, named deviation from D-1's byte-identity, taken to make the existing time-offset property test deterministic; it is backed by a re-annotation of every `bench-small` and `bench-medium` episode compared with the stored annotations (P6-RV fix cycle, `data/reports/p6/b1/`).
- The support-aware clearance applies only to a deliberate release (low end-effector speed, no recent slip); a loss in motion keeps the legacy clearance, so mid-lift drops at the support height keep `OBJECT_DROP`.
- `UseCasePreset.top_k` is capped at 200 (the API hard cap); the API checks the resolved top_k (after preset and profile resolution) against `ApiConfig.max_top_k`.
- Import-time contract guards in `schemas/search.py`, `index/_local/entities.py` and `index/_vespa/layout.py` raise `RuntimeError` instead of using `assert` (survives `python -O`).
- Evidence for the legacy tolerance: every `bench-small` (200) and `bench-medium` (2,000) episode re-annotated in memory equals its stored annotation (0 segment and 0 event differences; also 0 differences between `HEIGHT_ATOL_M` 0 and 1e-9), `data/reports/p6/b1/legacy/rv-stored.txt`.
- `stack` + `drop` is narrated as a collapse only when the outcome metrics show the collapse first (`collapse_onset_sec` earlier than every grasp-loss onset; fallback without metrics: no `GRASP_LOSS`/`OBJECT_DROP`); otherwise it reads as an object drop (`task_failures.requires_collapse`, `CaptionFacts.scene_collapse`).

## Addendum 2026-12-05 (G6-8 gate fix)

The existing time-offset property test found a second float edge, in the `TANGENTIAL_SLIP` slide-distance comparison (a slide exactly on `min_slide_m` = 0.006 m flipped with the sample offset). The comparison gains the same kind of fixed tolerance, `SLIDE_ATOL_M = 1e-9` m (no config change). Every `bench-small` and `bench-medium` episode re-annotates identically with and without it (closest real slide distance 3.25e-6 m from the threshold; `data/reports/p6/b1/legacy/g6-8-slide-atol.txt`).
- MJX: the scenario goals (`PushGoal`, `StackGoal`) read `xmat`; the MJX host view now fills `xmat` (added to `CONSUMED_VIEW_FIELDS`, differential check exact), and `Pass1Config` refuses `physics_backend: mjx` with `scenario_mix` so D-2's "MJX refuses scenario scenes" is enforced rather than left to `MjxEngine.unsupported`, which accepted several Franka scenario scenes. Reference-backend numbers are unchanged.

