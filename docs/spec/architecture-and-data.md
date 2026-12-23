# Data flows, infrastructure and the data side of the design (§3.2, §3.3, §4.1 to §4.4)

Part of the RoboSearch specification: [CLAUDE.md](../../CLAUDE.md) is the entry point and [README.md](README.md) maps every section. Section numbers are those of CLAUDE.md, so a reference such as "CLAUDE.md §4.6" resolves to the same number here; numbers that are not in this file (for example §8) refer to CLAUDE.md or to another spec file.

### 3.2 Data flows

**Write path (offline, local, resumable):**
1. `sim/sampler.py` draws Sobol/LHS vectors from `configs/sim/*.yaml`.
2. `sim/mjcf_builder.py` injects masses, friction, damping, lighting, cameras, `<sensor>` blocks into Menagerie templates; records `mjcf_sha256` **and** an asset manifest hash (meshes/textures) + `menagerie_commit`.
3. **Pass 1** `sim/pass1_physics.py`: headless 500 Hz scripted-controller rollouts in worker processes → canonical channels (`sim/canonical.py`) → Zarr (`storage/zarr_store.py`) → episode row in the Parquet/DuckDB catalog.
4. **Pass 2** `sim/pass2_render.py`: stratified selection → `mj_forward` replay → RGB/Depth/Seg render in worker processes → short-GOP MP4 + exact `frame_timestamps_sec`.
5. `pipeline/`: segment (sliding + event phase) → physics events + SAX → template captions (+ VLM captions on eligible rendered segments) → embeddings.
6. `pipeline/indexer.py` feeds `Episode`/`Segment` documents to the selected `IndexBackend` and writes `index_manifest.json` (§4.5).
7. **Optional, Phase 7 (§4.8), never part of the default path:** ER stages run after step 5 on rendered episodes only: ground truth from segmentation, depth, contacts, events and goals; ER-Sim-Bench, the judge and the audit write ER lake records (`episodes/<episode_id>/er/<partition_id>.json`) and label partitions; the conditional caption overlay is applied at index time into a new index name; the conditional E2 path adds Pass 0 (t=0 render) and the ER plan stage before Pass 1. Paid steps follow §4.8.13.

**Read path (online):**
1. `search/query_router.py`: rules first (numeric bounds, event/causal phrases, JA→EN glossary), local LLM only for what rules cannot parse, always validated against `ParsedSearchPlan`; invalid output → safe default plan (lexical + vector). Output: `{hard_filters, soft_boosts, lexical_query, event_query, vector_queries, ts_query_waveform, ranking_profile}`.
2. `search/orchestrator.py` resolves query vectors (embedding the query text/example once, keyed by `QueryVectorKey`) and SAX tokens, then calls `IndexBackend.recall(RecallRequest)` for each **leg** in parallel (default `K=200`; channels `bm25f`, `event_phrase`, `sax_ngram`, `ann_text`, `ann_video_wrist`, `ann_video_third`, `ann_motion_canonical`, `ann_motion_robot`, `param_only`; an ANN channel may have one leg per query-vector key, leg id `channel:key`). **Hard filters are exact on every backend** (never return an out-of-range doc).
3. RRF fuses to top `N=300`.
4. Hydration + scoring **in Python** (the L4 orchestrator attaches DTW results to each `CandidatePayload` and calls an **injected `Reranker`**; `ltr/ranker.py` (L5) implements it; L6 wires the two, so L4 never imports L5): `search/dtw_reranker.py` (when a query waveform exists) reads the 50 Hz canonical slices from Zarr and computes Subsequence DTW; `ltr/features.py` builds `LTRFeatureVector`; the profile's LightGBM scores; `ltr/feature_logger.py` asynchronously logs a `QueryLogRecord` per query and a `FeatureLog` per candidate (features, candidate inputs, `rank_pre_postprocess`; `rank_displayed` is written by `Reranker.finalize` after post-processing).
5. `search/postprocess.py`: per-episode Temporal IoU NMS (mandatory) → optional MMR.
6. Feedback (play/bookmark/export) joins impressions by `query_id`, IPW-weighted retraining, gate on `tests/ranking_eval/`, promote the model.
7. **Media query (Phase 7, §4.8.11):** `POST /v1/search/media` is a separate entry: ER (when the `media_query` task is allowed) parses the uploaded image or video into `MediaQueryParse`, local SigLIP2 embeds it for the example-video legs, a deterministic mapping builds a `ParsedSearchPlan` (hard filters only where the trust policy allows), and steps 2 to 5 run unchanged. Without the API it falls back to the SigLIP2 legs. It is outside the §1.3 SLAs; ER is never called by the other routes.

### 3.3 Infrastructure: local default vs. scale target

| Component | **Local default (no Docker)** | Optional / scale target |
| :--- | :--- | :--- |
| Sim compute | CPU worker processes (`spawn`) | Ray cluster; MJX / MuJoCo Warp on Linux+CUDA |
| Object storage | local filesystem (`file://` under `data/`) | MinIO (Docker) → S3/GCS |
| Catalog / analytics | DuckDB over Parquet | Iceberg + DuckDB/Trino |
| Search & recall | **`LocalIndexBackend`** (§4.5) | **`VespaIndexBackend`** (Docker single node → cluster) |
| LTR scoring | Python (reference) | + Vespa native second/global-phase (parity-tested) |
| Models | HF/MLX/Ollama on-device | API tier for the allowlist (§2.2); GPU hosts |
| Experiments & logs | MLflow with a local sqlite/file store (no server), Parquet search logs | MLflow server + ClickHouse |
| Orchestration | `robosearch` CLI (idempotent, resumable stages) | Dagster / Airflow |

## 4. Detailed Technical Design (data side)

### 4.1 Three-tier data model & storage

**Tier 1 `Episode`** → `data/lake/catalog/episodes.parquet` (+ `vespa_app/schemas/episode.sd` if the Vespa backend is used)
- Identity/reproducibility: `episode_id` (ULID), `run_id`, `mjcf_sha256`, `asset_manifest_sha256`, `menagerie_commit`, `mjcf_uri`, `mujoco_version`, `platform`, `random_seed`, `controller_id`, `controller_params`, `policy_checkpoint_uri` (nullable).
- Params: `robot_model`, `task_type`, `object_mass_kg`, `surface_friction`, `gravity_mps2`, `ctrl_mode` (`position|velocity|torque|impedance`), `lighting_preset`, `disturbance_force_n`.
- Outcomes: `duration_sec`, `task_success`, `failure_mode` (`none|slip|drop|collision|timeout|divergence`), `total_energy_j`, `physics_stability_score` (0–1; penalized by NaN, deep penetration, solver non-convergence), `rendered`.

**Tier 2 `Segment`** (primary searchable document; `schemas/segment.py` is the contract)
- Dual segmentation: sliding `sliding_2s` (`window=2.0, stride=0.5`), optional `sliding_6s` (`6.0/2.0`), and `event_phase` intervals (`APPROACH, CONTACT, GRASP_LIFT, MANIPULATE, RELEASE, RECOVERY`).
- Keys: `segment_id`, `episode_id`, `segment_type`, `start_sec`, `end_sec`, `phase_label`. Flattened `params.*` copied from the episode (zero-join pre-filtering), **including the episode outcomes** `task_success`, `failure_mode`, `physics_stability_score` (needed as hard filters and as item-quality features).
- `sensor_stats.*`: `peak_contact_force_n`, `mean_contact_force_n`, `max_joint_torque_ratio`, `peak_slip_velocity_mps`, `ee_path_length_m`, `jerk_rms_mps3`, `power_mean_w`, `sensor_snr_db`, `anomaly_score`, `torque_sat_ratio` (fraction of segment time with torque load ≥ 1, in [0,1]), `segment_entropy` (mean normalized Shannon entropy of the SAX-symbol distribution over the SAX channels, in [0,1]).
- Lexical/symbolic: `auto_caption_en`, `auto_caption_ja`, `caption_source` (`template|vlm`), `mjcf_entities`, `event_sequence_tokens` (single-space separated `PhysicsEventType` tokens), and the four SAX fields `sax_tokens_force`, `sax_tokens_slip`, `sax_tokens_torque`, `sax_tokens_ee_vel` (each `FLAT_0` or space-separated 3-grams over `a`..`h`). Captions are never empty.
- Vectors (stored `float16`): `text_emb` and `motion_sensor_emb_canonical` (dimension from the provider config: 80 with the default summary-statistics embedder, ADR-0006) are **always present**; `video_emb_wrist`, `video_emb_third_person` (null if not rendered) and `motion_sensor_emb_robot` (256, null across incompatible embodiments) are optional. **Dimensions come from the provider config, not constants.**
- Pointers: `zarr_uri`, `video_wrist_uri`, `video_third_person_uri`, `video_depth_uri`.

**Tier 3 Raw Stream** (data lake only, never indexed) — `episodes/<episode_id>/telemetry.zarr`
- `time` `float64 (T,)` strictly monotonic `data.time`; `qpos (T,nq)`, `qvel (T,nv)`, `qacc (T,nv)`, `ctrl (T,nu)`, `act (T,na)`, `actuator_force (T,nu)`, `sensordata (T,ns)` as `float32`; `mocap_pos/mocap_quat` if the scene has mocap bodies (needed for exact replay).
- `canonical (T,16)` float32 (§4.3) and **`canonical_50hz (T/10,16)`** float32 (block-mean over 10 steps, anti-aliased) — DTW reads only this small array.
- `contact_summary (T,8)` = `[n_contacts, total_normal_frc_n, max_normal_frc_n, total_tangent_frc_n, max_slip_vel_mps, max_penetration_m, ee_contact_flag, unexpected_collision_flag]`.
- `frame_timestamps_sec/<cam>` `float64 (F,)`.
- Chunking: 500 Hz arrays chunk = 1000 steps (2.0 s), `Blosc(zstd, clevel=3, BITSHUFFLE)`; `canonical_50hz` chunk = 100 samples. A 2 s window with 0.5 s stride touches **at most 2 chunks** (not 1); the 50 Hz array makes this a single tiny read.
- Video: RGB 30 fps H.264 (`libx264 -crf 20 -pix_fmt yuv420p -g 15 -keyint_min 15 -sc_threshold 0 -movflags +faststart`); Depth = 16-bit mm Zarr or lossless 16-bit PNG (never lossy). Default render size 320×240 (config); embedders resize to model input.
- **Phase 7 lake additions (§4.8, invariant 15):** `episodes/<episode_id>/er/<partition_id>.json` (ER records: provenance and parsed answers, canonical bytes, atomic publish) and `episodes/<episode_id>/er_frames/<cam>_<W>x<H>/` (selectively re-rendered keyframes with their own timestamps, used for the resolution ablation and for t=0 frames). Neither is indexed; neither changes an existing file.

### 4.2 Two-pass generation (`sim/`)

**Pass 1 — `pass1_physics.py`**
1. `sampler.py`: `scipy.stats.qmc.Sobol|LatinHypercube` seeded from `run_seed`.
2. `mjcf_builder.py`: attach sensors (`accelerometer, gyro, force, torque, touch, jointpos, jointvel, actuatorfrc, framepos, framequat, rangefinder`) and cameras (`wrist_cam`, `third_person_cam`) to Menagerie models. Menagerie is pinned as a git submodule at `third_party/mujoco_menagerie` (check each model's license).
3. Controllers are **scripted and parameterized** (differential-IK / operational-space pick-and-place with randomized gains, waypoints, noise, disturbances). No RL training is required for the MVP; learned policies (MJX) are a later extension, recorded via `policy_checkpoint_uri`.
4. Loop: `model.opt.timestep = 0.002`; **`.copy()` every `mjData` view** that is buffered; abort on `np.isnan(data.qpos).any()` or `max_penetration > 0.1 m` → `failure_mode="divergence"`. For open-loop batches `mujoco.rollout` (multi-threaded C) may be used as an optimization; closed-loop controllers use the Python loop.
5. Contact aggregation must be cheap: aggregate per step from `data.contact` arrays vectorized; call `mj_contactForce` only where needed, and profile before adding per-contact Python calls.
6. Keep the stepping/controller interface backend-agnostic so an MJX/Warp backend (`sim/pass1_mjx.py`, Linux/CUDA only) can emit the identical Zarr/catalog contract later.

**Pass 2 — `pass2_render.py`**
1. Select by stratified quotas: balance success vs. each failure mode, farthest-point sampling in parameter space, stability threshold for `training_data_mining` candidates. Default render budget ≈ 10% of episodes (config).
2. Replay: load the exact MJCF + Zarr `time/qpos/qvel/act/ctrl/(mocap)`; for target `k/30` pick the nearest stored step and persist that step's exact `time`; per frame assign state → **`mujoco.mj_forward`** → `renderer.update_scene` → render RGB / Depth / Segmentation, all inside `with mujoco.Renderer(...)`.
3. Run in `spawn`ed worker processes sharded by episode (see §2.3).

### 4.3 Canonical physics representation (`sim/canonical.py`)
Every rollout is projected to `C_canon = 16` channels `float32 (T,16)` so similarity and DTW work across embodiments:

| Idx | Channel | Unit/frame | Definition |
| :--- | :--- | :--- | :--- |
| 0..2 | `ee_lin_vel_{x,y,z}` | m/s world | primary EE (torso for legged) linear velocity |
| 3..5 | `ee_ang_vel_{x,y,z}` | rad/s world | EE angular velocity |
| 6..8 | `com_lin_vel_{x,y,z}` | m/s world | whole-robot CoM (`subtree_com`) velocity |
| 9 | `total_normal_force_n` | N | Σ normal contact forces |
| 10 | `total_tangent_force_n` | N | Σ tangential friction forces |
| 11 | `max_slip_vel_mps` | m/s | max tangential relative velocity over contacts |
| 12 | `max_torque_load_ratio` | [0,∞) | max_i(\|τ_i\|/τ_i,max) |
| 13 | `mean_torque_load_ratio` | [0,∞) | mean normalized actuator load |
| 14 | `mechanical_power_w` | W | Σ\|τ_i·q̇_i\| |
| 15 | `ee_jerk_norm_mps3` | m/s³ | EE jerk norm |

MVP scope proves cross-robot behavior with **two arms on the same task** (e.g., Franka + UR5e pick-and-place); legged embodiments come after the canonical contract is stable.

### 4.4 Annotation & encoding (`pipeline/`)
1. **Physics events** (`physics_events.py`): hysteresis thresholds over `contact_summary` and `canonical`. Vocabulary (`schemas/events.py`): `CONTACT_START, CONTACT_END, FORCE_SPIKE_X|Y|Z, TANGENTIAL_SLIP, GRASP_ACQUIRED, GRASP_LOSS, OBJECT_DROP, COLLISION_UNEXPECTED, TORQUE_SATURATION, JOINT_LIMIT_HIT`. Emits timed events `[(t_sec, token, magnitude)]` and the ordered string `event_sequence_tokens`.
2. **SAX** (`sax_encoder.py`) on `total_normal_force_n, max_slip_vel_mps, max_torque_load_ratio, ee_lin_vel_norm`: if `sigma < 1e-6` emit `FLAT_0`; else z-normalize → PAA `W=16` → Gaussian breakpoints `A=8` (`a..h`) → overlapping 3-grams (`abc bcd cde`).
3. **Captions** (`vlm_captioner.py`, `captioner_template.py`):
   - *Template captions* (all segments): deterministic text from robot, entities, events, stats, success — emitted in **English and Japanese**.
   - *VLM captions* (eligible rendered segments only, §2.2): 4–8 keyframes prioritizing event times; the prompt injects `robot_model`, `mjcf_entities`, `event_sequence_tokens`, `peak_contact_force_n`, `task_success` and requires consistency with them; output English, stored in `auto_caption_en`.
   - *ER captions* (Phase 7, conditional on `P7-GO2`, §4.8.12): never written into `annotation.json`; an index-time overlay appends a passing ER caption (same post-check as the VLM path) for rendered `event_phase` segments, into a new index name only.
   - **Language policy:** captions are canonical English. Japanese queries reach them via (a) multilingual dense embeddings, (b) the router's curated JA→EN glossary (`configs/search/glossary_ja_en.yaml`) expanding query terms, (c) `auto_caption_ja` from templates. Japanese text is tokenized with `sudachipy` before lexical indexing.
4. **Embedders** (`embedders.py`, all through providers):
   - Text-Video space: SigLIP2-class model over keyframes, mean/attention-pooled per segment → `video_emb_*`.
   - Text space: multilingual (JA+EN) sentence embedding of caption + task metadata → `text_emb`.
   - Time-series space: the default is the weight-free per-channel summary-statistics embedder over canonical windows `(100,16)` @50 Hz (mean/std/min/max/slope of each channel = 80 d; ADR-0006). The contrastive 1D-CNN/Transformer and Chronos-class encoders were measured and did not earn their cost; they remain documented alternatives (ADR-0006 appendix B).
