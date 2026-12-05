# Phase 6: scenario diversity and use-case search

Phase 6 adds more kinds of simulated episode and more ways to search them. It is **complete**: gate G6 passed on 2026-12-05 with a deterministic checklist (ADR-0021). This page is the user guide: what was added, how to build the corpora, how to search, and what was measured. The normative design is [ADR-0021](decisions/0021-lean-scenarios-and-use-case-search.md) and the spec section [§4.7](spec/phase6-scenarios.md).

Phase 6 changed no served model, no LTR configuration and no existing corpus or index. Legacy indexes (`bench-small`, `bench-medium`, and the others) open and search as before. A filter on a Phase 6 shape or part name returns no hits on them, because those names do not occur in their documents.

## What Phase 6 added

### Scenarios

A scenario is a `task_type` value. Seven exist. Both robot arms (`franka_panda`, `ur5e_2f85`) run every scenario.

| `task_type` | What the robot does | Controller |
| :--- | :--- | :--- |
| `pick_and_place` | Grasp the target and place it on the table | existing `PickPlaceController`, with the new shapes, materials and styles |
| `lift_and_hold_with_disturbance` | Lift and hold the target under an external disturbance | existing `LiftHoldController`, with the new shapes, materials and styles |
| `cluttered_pick` | Pick the target from a table with 2 to 5 distractors and 1 to 2 obstacles | `PickPlaceController` subclass |
| `bin_place` | Place the target inside a bin | scene-place program |
| `shelf_place` | Place the target on a shelf board 0.08 to 0.22 m above the table top | scene-place program |
| `stack` | Place the target on top of one or two stacked boxes | scene-place program |
| `push_slide` | Push the target along a direction by 0.08 to 0.20 m, without grasping | `PushSlideController` (the only new controller) |

Failures map onto the existing `failure_mode` values. A topple or collapse is `drop`. A missed target is `timeout`. An arm, hand or finger hitting an environment part is `collision`. Slip and drop work as before. A toppled or collapsed object is `drop` but does not always produce an `OBJECT_DROP` event (see [Known limitations](#known-limitations)).

### Shapes, materials, styles and environment parts

- **Shapes** (target object, entity `object_<shape>`): `box`, `cylinder`, `sphere`, `capsule`, `ellipsoid`. All are MuJoCo primitives written into the episode's `model.xml`, so no asset is downloaded. `stack` uses only `box` and `cylinder`.
- **Materials** (`controller_params.material_class`): `wood`, `plastic`, `metal`, `rubber`. Each class sets a friction range and a density range; the mass is density times volume. An episode gets a material label only when its final friction and density both fall inside one class.
- **Controller styles** (`controller_params.controller_style`): `cautious`, `nominal`, `aggressive`. Each is a named sub-range of the existing gain and speed settings. `nominal` is today's default range.
- **Environment parts** (entities): `bin`, `shelf_board`, `obstacle_<n>`, `distractor_<n>`, `stack_base_<n>`. They are listed in the episode's `mjcf_entities`, so they can be searched like shapes.

The catalog stores the scenario facts in `controller_params` (for example `place_target`, `n_distractors`, `n_obstacles`, `variation_family_id`). These keys are catalog-only: no LTR feature reads them and they never reach the search index.

### Variation families

A family is a group of episodes that differ in one factor. Members share the base episode seed, so the controller's random draws are the same and only the factor changes.

- **Twin**: the same task run with each robot (`robot_model` is the axis).
- **Sweep**: one factor over a grid of values: `surface_friction`, `object_mass_kg`, `target_object` (the five shapes), `controller_style`, `n_distractors` or `disturbance_force_n`.

Family ids look like `vf6001-00-0000`. They are never LTR features.

## Build the corpora

Two corpora are defined under `configs/sim/`. Both are deterministic: the same config gives the same fingerprint on the same platform.

| Corpus | Episodes | Rendered | `run_seed` | Content |
| :--- | ---: | ---: | ---: | :--- |
| `bench-diverse-tiny` | 30 | 3 | 6101 | 14 independent episodes (2 per scenario) and 16 family members (derived from the ADR-0021 D-7 mix) |
| `bench-diverse` | 6,000 | 600 | 6001 | 4,880 independent episodes and 1,120 family members in 320 families |

Run the corpus build, the annotation and the indexing in that order. The heavy-job lock (`scripts/heavy_lock.py`, see [DEVELOPMENT.md](../DEVELOPMENT.md#heavy-jobs)) applies to each step, as in [benchmarks.md](benchmarks.md).

```bash
# 30-episode smoke corpus
uv run python scripts/heavy_lock.py -- uv run robosearch corpus build bench-diverse-tiny
uv run python scripts/heavy_lock.py -- uv run robosearch annotate --run-id bench-diverse-tiny
uv run python scripts/heavy_lock.py -- uv run robosearch index --run-id bench-diverse-tiny --index-name bench-diverse-tiny

# 6,000-episode corpus (about 67 minutes for the three steps in total, derived from the measured step times)
caffeinate -dimsu uv run python scripts/heavy_lock.py -- uv run robosearch corpus build bench-diverse
uv run python scripts/heavy_lock.py -- uv run robosearch annotate --run-id bench-diverse
uv run python scripts/heavy_lock.py -- uv run robosearch index --run-id bench-diverse --index-name bench-diverse
```

The corpus build is resumable (`corpus build` builds or resumes). The corpus run id equals the corpus name. The `bench-diverse` lake takes about 20.5 GB (see [benchmarks.md](benchmarks.md#phase-6-bench-diverse)); keep at least that much free disk.

## Search with presets

A **preset** is a named set of defaults for a use case. Six ship in `configs/search/usecases/`. A preset only fills what the request leaves out. The precedence is:

**request value > preset value > today's default.**

A request field counts as given when it is present in the JSON body or the query string, even if its value is `null`. With no preset, search behaves exactly as before Phase 6.

| Preset | Intent | Ranking profile | Top K | Max per episode | Exclude same episode | Other defaults |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `qa_failure_triage` | QA: triage failures by cause, one segment per episode | router's choice | 20 | 1 | yes | filter `params.task_success eq false` |
| `controller_debug` | Controls engineer: unstable behaviour by waveform and events | `sensor_anomaly_debug` | 20 | 2 | yes | none |
| `dataset_curation` | Clean, diverse episodes for imitation learning and VLA fine-tuning | `training_data_mining` | 50 | 1 | yes | none beyond the profile's |
| `sim_to_real_match` | Simulation that matches real conditions | `sim_config_match` | 20 | 1 | yes | none |
| `scene_browse` | Find scenes visually | `scene_discovery` | 20 | 1 | no | none |
| `device_recall` | A robot recalls past cases like its current segment (over `/v1/similar`) | `sim_config_match` | 10 | 1 | yes | keep `robot_model`, `task_type` (seed only) |

The served model of each profile does not change with a preset. `sensor_anomaly_debug` serves its LTR model; `scene_discovery`, `training_data_mining` and `sim_config_match` serve the RRF order (see the status in [README](../README.md)).

### Search from the CLI

```bash
uv run robosearch search "failed shelf placements" --index-name bench-diverse --usecase qa_failure_triage
uv run robosearch search "stacking" --index-name bench-diverse --usecase dataset_curation --max-per-episode 1
uv run robosearch search "pick up a capsule" --index-name bench-diverse --exclude-same-episode
```

Options: `--usecase NAME`, `--max-per-episode N` (1 to 1000), `--exclude-same-episode` / `--include-same-episode`. Run `uv run robosearch search --help` for the rest.

### Search over the API

`POST /v1/search` accepts `usecase`, `max_per_episode` and `exclude_same_episode` in the body, next to `text`, `filters`, `ranking_profile` and `top_k`:

```bash
curl -s http://127.0.0.1:8000/v1/search -H 'Content-Type: application/json' \
  -d '{"text": "failed shelf placements", "usecase": "qa_failure_triage"}'
```

`GET /v1/usecases` lists the presets in name order. An unknown preset name returns HTTP 422 with code `unknown_usecase`. The API server binds to `127.0.0.1` by default (see `uv run robosearch serve --help` for the index it opens).

### Result shaping

Shaping decides what is displayed, after the per-episode temporal NMS (which stays mandatory) and before top K.

- `max_per_episode` caps how many displayed hits one episode may contribute.
- `exclude_same_episode` removes the seed segment's episode. It only has an effect when the request has a seed segment (`/v1/similar`). A text query has no seed, so the flag is ignored and the response says so in its notes.

There is no back-fill. If the cap leaves fewer candidates than `top_k`, the response has fewer hits. For example, the `dataset_curation` query "successful bin placement with the Franka" returned 8 hits with `top_k` 50 in the acceptance run. Shaped-out candidates keep their logged features; they are only marked as not displayed.

## Shape and part words in queries (entity filter)

Shape and part words in a query become an exact filter on `mjcf_entities`. The router reads the words from the glossary `configs/search/glossary_ja_en.yaml`:

| Words (EN and JA examples) | Filter |
| :--- | :--- |
| box, cube (箱, 立方体) | `mjcf_entities eq object_box` |
| cylinder (円柱) | `mjcf_entities eq object_cylinder` |
| sphere, ball (球体, ボール) | `mjcf_entities eq object_sphere` |
| capsule, pill (カプセル) | `mjcf_entities eq object_capsule` |
| ellipsoid, oval (楕円体) | `mjcf_entities eq object_ellipsoid` |
| bin, tote (ビン) | `mjcf_entities eq bin` |
| shelf, rack (棚) | `mjcf_entities eq shelf_board` |
| obstacle (障害物) | `mjcf_entities in [obstacle_1, obstacle_2]` |

Task words (`cluttered`, `into the bin`, `on the shelf`, `stacking`, `push and slide`) and failure words (`toppled`, `collapsed`) map to `params.task_type` and `params.failure_mode` filters in the same way. Materials (`wooden`, `metal`) and styles (`cautious`, `aggressive`) stay lexical. Negated mentions never become filters.

The filter can also be given explicitly. The field is a list, and the operators are:

- `eq` matches a document whose `mjcf_entities` contains the value;
- `in` matches a document that contains at least one of the values;
- matching is exact and case-sensitive, so `object_box` does not match `object_box_2`;
- `gte` and `lte` on this field are refused, and soft boosts on it are refused.

```json
{"text": "pick up a capsule", "filters": [{"field": "mjcf_entities", "eq": "object_capsule"}]}
```

## Variation search

Variation search finds segments that are like a seed segment, with some properties kept and others changed. The seed is a stored segment, so its id is needed.

```bash
uv run robosearch similar "<episode_id>:sliding_2s:0002" --index-name bench-diverse \
  --keep robot_model,task_type --vary object --outcome any
```

Over the API, the same options are query parameters of `GET /v1/similar/{segment_id}`:

```bash
curl -s "http://127.0.0.1:8000/v1/similar/<segment_id>?keep=task_type,object&vary=robot_model&outcome=any&top_k=10"
```

When `usecase` is given, the preset's `keep`, `vary` and `outcome` apply unless the query sets its own. The seed is never a hit. Axis names are comma-separated.

| Axis | Seed value | `keep` (candidate must match) | `vary` (candidate must differ) |
| :--- | :--- | :--- | :--- |
| `robot_model` | the seed's robot | same robot (exact filter) | different robot (display filter) |
| `task_type` | the seed's task | same task (exact filter) | different task (display filter) |
| `object` | the seed's `object_*` entity | same shape (exact filter) | different shape (display filter) |
| `task_success` | the seed's outcome | same outcome (exact filter) | opposite outcome (exact filter) |
| `friction_bin` | low below 0.5, mid 0.5 to 1.0, high 1.0 and above | same bin (exact range filter) | different bin (display filter) |
| `mass_bin` | light below 0.1 kg, medium 0.1 to 0.65 kg, heavy 0.65 kg and above | same bin (exact range filter) | different bin (display filter) |

`outcome=same` is the same as keeping `task_success`; `outcome=opposite` is the same as varying it. A seed without an object entity returns HTTP 422 with `seed_has_no_object`. A keep axis that contradicts a request filter on the same field returns 422 with `variation_conflicts_filter`. An invalid axis or combination returns 422 with `invalid_variation`. Keep and vary are not applied to `POST /v1/search`: a preset's keep and vary there are ignored, with a note in the response.

## Measured results on `bench-diverse`

Numbers are from the Phase 6 acceptance run (`data/reports/p6/g6.md`, `data/reports/p6/g6.json`, 2026-12-05). The raw report files are local (under the gitignored `data/` directory), so they are cited by path, not linked.

### Coverage and outcomes (G6-1)

Overall success rate 2,129 / 6,000 = 0.355. No divergence in any task type.

| Task type | Episodes | Rendered | Success rate | Most frequent failure modes |
| :--- | ---: | ---: | ---: | :--- |
| `pick_and_place` | 965 | 88 | 0.354 | slip 287, collision 170 |
| `lift_and_hold_with_disturbance` | 780 | 74 | 0.258 | slip 254, drop 184 |
| `cluttered_pick` | 955 | 90 | 0.339 | collision 259, slip 231 |
| `bin_place` | 775 | 77 | 0.418 | slip 228, collision 163 |
| `shelf_place` | 770 | 93 | 0.305 | slip 220, collision 150 |
| `stack` | 835 | 82 | 0.473 | slip 233, collision 82 |
| `push_slide` | 920 | 96 | 0.335 | drop 383, timeout 157 (no slip by design) |

Every task type is inside the 0.10 to 0.90 success band required by G6-1. All 320 families are complete, with 1,120 member episodes. Families per kind: twin 170, friction 35, mass 30, shape 35, style 50. Materials: wood 1,412, plastic 1,406, metal 1,423, rubber 1,405, and 354 episodes with no material label.

### The other checks

| Check | Result |
| :--- | :--- |
| G6-2 shape precision | 20 of 20 queries pass on `bench-diverse` (precision@10 = 1.0); 20 of 20 on the `bench-medium` clone |
| G6-3 result shaping | 308 queries with caps 1 and 2; 0 failures |
| G6-4 keep and vary | 35 of 35 probes pass |
| G6-5 presets | 24 of 24 example queries pass; unknown preset returns 422 `unknown_usecase` |
| G6-6a to G6-6e legacy identity | corpus config hashes, sample vectors, fingerprints, frozen inputs and the legacy top-10 regression all pass; 264 legacy queries: 20 plans changed (only by adding `mjcf_entities` filters), 244 unchanged with identical top-10 ids and scores |

### Example queries (G6-5)

The examples are the first English and Japanese queries of each preset, with the profile the request was served with and the number of hits. Every example passed. The Japanese query of each pair gave the hits shown after the slash.

| Preset | Query (EN) | Profile | Hits (EN / JA) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `controller_debug` | "slip while lifting a heavy object" | `sensor_anomaly_debug` | 20 / 20 | cap 2; exclude-same-episode ignored (no seed) |
| `controller_debug` | "force spike during stacking" | `sensor_anomaly_debug` | 20 / 20 | same |
| `qa_failure_triage` | "failed shelf placements" | `scene_discovery` (router's choice) | 20 / 20 | failed episodes only; cap 1 |
| `dataset_curation` | "clean successful stacking" | `training_data_mining` | 44 / 34 | top K 50 with cap 1: fewer hits than K |
| `dataset_curation` | "successful bin placement with the Franka" | `training_data_mining` | 8 / 18 | small pool after the one-per-episode cap |
| `device_recall` | "UR5e stacking boxes" | `sim_config_match` | 10 / 10 | text form; `keep` needs a seed segment |
| `scene_browse` | "placing a capsule into a bin" | `scene_discovery` | 20 / 20 | no exclusion; cap 1 |
| `sim_to_real_match` | "UR5e picking a cylinder with friction 0.4 and mass 0.8 kg" | `sim_config_match` | 20 / 20 | cap 1 |

### Variation probes (G6-4)

The 35 probes run on `bench-diverse` with seed segments chosen as ADR-0021 D-12 specifies. Seven groups of five ran (twin, friction, mass, shape, style, opposite outcome, and `device_recall`). Three representative probes:

| Probe | Seed | Request | Hits | Notes |
| :--- | :--- | :--- | ---: | :--- |
| twin | `pick_and_place`, `object_sphere`, `franka_panda` | `keep=task_type,object`, `vary=robot_model`, `top_k` 10 | 6 | passes; fewer than `top_k`, not back-filled |
| friction | `push_slide`, `object_sphere`, `ur5e_2f85`, friction bin 0 (low) | `keep=robot_model,task_type,object`, `vary=friction_bin` | 10 | passes |
| twin, opposite outcome | `pick_and_place`, `object_capsule`, `franka_panda`, `task_success` false | `keep=robot_model,task_type,object`, `outcome=opposite` | 0 | passes: ADR-0021 D-12 requires a hit only for the family-kind probes (all 25 returned 1 to 10 hits); this seed has no successful episode with the same robot, task and object, so the opposite-outcome result is empty |

### Latency (G6-7, reported, not gated)

Measured by the acceptance run: `SearchTimings.total_ms`, five warm repetitions per example and per probe, on `bench-diverse`. This is a smoke measurement only. It is not an SLA, and it was taken while nothing else ran under the heavy lock.

| Group | p50 ms | p95 ms | Samples |
| :--- | ---: | ---: | ---: |
| `controller_debug` | 84.1 | 125.7 | 20 |
| `dataset_curation` | 56.2 | 69.4 | 20 |
| `device_recall` | 62.1 | 106.3 | 20 |
| `qa_failure_triage` | 92.9 | 109.1 | 20 |
| `scene_browse` | 121.7 | 139.0 | 20 |
| `sim_to_real_match` | 101.5 | 122.7 | 20 |
| `/v1/similar` probes | 53.7 | 66.4 | 175 |

## Known limitations

These come from the ADR-0021 addenda and from the backlog (`docs/plans/backlog.md`, items B-65 to B-73).

- **Capsules on the UR5e.** Most capsule grasps fail. The palm presses the top of the 0.11 m capsule, because pick-and-place grasps at the object centre (B-70). In `push_slide`, capsules topple (`drop`), ellipsoids roll past 45 degrees (`drop`) and spheres roll away (`timeout`) (B-70).
- **Shape sweeps move the start pose.** Each shape uses a fixed template slot, so a `target_object` sweep also changes the start pose and place side. Shape and pose are confounded in a shape sweep (B-72).
- **Push and grasp events.** `ee_contact_flag` cannot tell a push from a pinch, so `GRASP_ACQUIRED` can fire in `push_slide`. This was recorded by P6-B1 and not fixed, because the detector is unchanged (ADR-0021 D-2).
- **Falls without `OBJECT_DROP`.** A toppled or collapsed object is always `failure_mode` `drop`, but `OBJECT_DROP` is not guaranteed. A shelf or stack object that falls after a clean put-down at the support level has no `OBJECT_DROP` (B-73). A `stack` drop is narrated as a collapse only when the outcome metrics show the collapse first.
- **VLM captions.** The VLM caption path does not receive the collapse fact, so with the VLM pass on, a stack collapse can read "an object drop" (B-73). The VLM pass is off by default.
- **Router compound words.** The router keeps stop surfaces for compound words (for example ball bearing, shelf life, rack and pinion, stack overflow) and for push and disturbance phrasing, after the P6-RV fix. Open-ended families (for example oval trajectory, block diagram, server rack, trash bin) can still add an exact filter; recorded as backlog B-74.
- **Precedence in the API layer.** Preset precedence for `POST /v1/search` with a `plan` and for `POST /v1/search/example` is written in the API route layer as well as in the orchestrator (B-71).
- **Vespa.** Existing Vespa deployments must be redeployed (`scripts/vespa_deploy.py`) and re-fed before the entity filter works on them. Vespa serving is not wired, so no Vespa index is served (ADR-0021 D-8, ADR-0014). The Vespa contract run of Phase 6 (`data/reports/p6/c1-vespa/run.log`) reported 393 passed and 739 deselected.
- **No retraining.** No LTR model was retrained and no Tier 2 judge run was made. The labels for the new axes and a statistical per-preset gate are not done (B-69). LTR collection and evaluation send query texts through the Phase 6 router, so a later retrain sees the new `mjcf_entities` filters (ADR-0021 F9). The preset name is not written to any log record.
- **MJX.** The MJX backend refuses scenario scenes. Scenario corpora use the reference backend (ADR-0021 D-2).
- **Dropped scope.** Fault injection (B-65), the third arm (B-66), peg insertion and the richer event vocabulary (B-67), and dedicated filterable fields such as `scenario_id` and `object_shape` (B-68) are not in Phase 6.
- **Legacy corpora.** `bench-medium` has no sphere, capsule or ellipsoid entities, so queries for those shapes return no hits there. This is expected; the legacy corpora are unchanged.

## Related

- [ADR-0021](decisions/0021-lean-scenarios-and-use-case-search.md): the decision, its addenda and the G6 checklist (D-12).
- [Spec §4.7](spec/phase6-scenarios.md): the design summary.
- [benchmarks.md](benchmarks.md#phase-6-bench-diverse): the measured build, annotation, index and latency numbers.
- [README](../README.md): overview, quickstart and status; [DEVELOPMENT.md](../DEVELOPMENT.md): developer guide and the documentation map.
