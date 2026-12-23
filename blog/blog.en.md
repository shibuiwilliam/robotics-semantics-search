# Why Robotics Needs Semantic Search

*Making robot and physical-AI data searchable by meaning, so that people, business systems and the robots themselves can use it. A hybrid search engine over simulated robot episodes, built and run on a single MacBook.*

Robots and physical AI will be put to work in more and more places: picking in warehouses, assembly and inspection in factories, tidying up in shops and homes. Everywhere they go, robots leave a large amount of data behind every time they move. Joint and motor values are recorded hundreds of times per second, camera video streams in, and events such as "grasped", "slipped" and "dropped" pile up.

Yet this data, however much of it accumulates, is almost **impossible to search** as it is. You may want "every case where a heavy object slipped while being lifted", or "what would have happened if another robot had tried this failed task under the same conditions". File names and folders will not get you there. The more data there is, the more of it sits unused.

This article explains why robotics data needs to be **searchable by meaning**, using **RoboSearch**, a search system I built from scratch, and real searches run on it. People are not the only ones who search. I designed it for a world where business systems and the robots working in the physical world also use search, recalling past experience to make decisions and to improve. The system covers everything from synthetic data generation with [MuJoCo](https://mujoco.org/) to multimodal and time-series hybrid search, Learning to Rank (LTR) per use case, retraining from feedback, use-case presets and "variation search" for devices. It all runs on one MacBook. I describe not only what worked but also the numbers that missed their targets and the places where I stumbled.

- **Source code:** [shibuiwilliam/robotics-semantics-search](https://github.com/shibuiwilliam/robotics-semantics-search) (Apache License 2.0)
- **Dataset:** [cvusk/robotics-semantic-search](https://huggingface.co/datasets/cvusk/robotics-semantic-search) on Hugging Face (CC BY 4.0, 10,100 episodes, about 35 GB)

*This English article combines two articles originally written in Japanese: the build record "[ロボティクスデータのセマンティック検索](https://qiita.com/cvusk/items/0b37f8ab254624bf4a8e)" (Semantic Search for Robotics Data, on Qiita) and its sequel on why robotics needs semantic search. The system accepts both English and Japanese queries, so some examples keep the original Japanese query with an English translation.*

---

## Contents

1. Introduction: physical-world data piles up but cannot be found
2. Problem setting: who searches for what, and how
3. Approach: build meaning from physics, then search per use case
4. Technology choices
5. Technical challenges, solutions and workarounds
6. In practice: results
7. How development was run
8. Future work
9. Summary
10. Source code and dataset
11. Appendix: glossary
12. References

---

## 1. Introduction: physical-world data piles up but cannot be found

### 1.1 What will grow in robotics and physical AI

Over the past few years, the way robot "brains" are built has changed a lot. Imitation learning, which copies human demonstrations, and VLA (Vision-Language-Action) models, which output actions from video and language, have spread. Robots are becoming **things that learn from data**. Synthesizing large volumes of training data in simulation has become routine too.

Looking at the coming use cases from the data point of view:

- **Logistics** (picking, packing, sorting) produces grasp outcomes, force readings and video. The data is wanted for analyzing drops and missed picks, and for raising the success rate per item.
- **Manufacturing** (assembly, screw fastening, inspection) produces force and torque waveforms and records of anomalies. The data is wanted for reproducing defects and tuning control parameters.
- **Service and home** (tidying, serving, stocking shelves) produces trials with many kinds of objects and environments. The data is wanted for finding the objects and layouts a robot is bad at.
- **Research and development** (training VLA and imitation-learning models) produces large numbers of successes and failures. The data is wanted for curating training sets and for comparing simulation with real robots.

What all of these share is that **"what physically happened"** is at the center of the value. Even for the same task, "put the box on the shelf", the right fix is completely different depending on whether the box slipped because friction was low, could not be lifted because it was too heavy, or hit the shelf.

### 1.2 Data piles up but cannot be found

As data grows, "searches" like these become an everyday need:

- **A quality-assurance engineer:** "List the failed shelf placements, one per episode, grouped by cause."
- **A controls engineer:** "Compare the force waveforms of intervals where a heavy object slipped while being lifted."
- **The person curating training data:** "Collect only clean, successful stacking runs."
- **The person running simulations:** "I want cases of a UR5e grasping a cylinder at friction 0.4 and 0.8 kg, the same as the real setup."
- **The robot itself:** "I just dropped the object. What happened in similar situations before, and what made it work?"

Or, more technically:

- "Cases where the object slipped within 0.3 seconds right after the Z-axis force exceeded 40 N"
- "Scenes, seen from the wrist camera, of trying to grasp a tilted metal cylinder"
- "Episodes from a different robot whose waveforms closely resemble this failed episode"

File names and folder rules cannot answer questions like these. Searching videos by eye stops being realistic once there are a few hundred of them. The data "exists" but "cannot be used".

### 1.3 People are not the only ones who search

The world I assume is one where search is not just a handy tool for people but a **platform capability called every day from both business and devices**.

![A world where business systems and robots both search robotics data](en.imgs/diagram-world.png)

*Figure 1: The assumed world. Business work and robots both query a semantic search service over a robotics data lake.*

Two arrows leave the robot on the left. One sends logs to the data platform. The other **uses the robot's current situation as a query to retrieve past cases**. Just as people recall past experience before deciding what to do next, a robot that can recall experience through search can use it to recover from failures or to switch strategies depending on the conditions.

On the business side, search results drive the improvement cycle: find failures, identify causes, fix the control or the data, and send it back to the robot. Search sits at the entrance of this cycle.

### 1.4 Goals of this project

The goal was to **actually build and run the search this world needs, and show concretely what is possible and what is still hard**. I tested five questions:

1. Can data that mixes video, waveforms, physical events and conditions be searched from a single search box in natural language (English and Japanese)?
2. Can natural-language queries correctly retrieve physical conditions and waveform characteristics?
3. When "a good result" means different things for quality assurance, control, training data and simulation, can the search reflect that, including with learned per-use-case rankings?
4. Can a robot retrieve "past cases similar to the current situation" and "cases where exactly one condition differs"?
5. Can all of the above run reproducibly on a single laptop, without relying on GPUs or the cloud?

This is a **proof of concept**. The data is synthesized with the MuJoCo physics simulator, and no real-robot data is used yet. I come back to this in "Future work".

---

## 2. Problem setting: who searches for what, and how

### 2.1 "A good result" depends on who is searching

The first fact I had to face when designing the search was that **for the same data, "a good result" is completely different depending on who is searching**:

- **Quality assurance** looks for failure cases. A good result shows only failures, spread across causes. A bad result is a list full of intervals from the same failed episode.
- **A controls engineer** looks for intervals of unstable behavior. A good result matches force spikes and slips as waveforms. A bad result has similar descriptions but different waveforms.
- **Training-data curation** looks for usable successes. A good result is successful, stable and diverse. A bad result is a heavily biased list of near-identical successes.
- **Simulation** looks for cases with similar physical conditions. A good result has close values of friction, mass and so on. A bad result looks similar but has different conditions.
- **The robot itself** looks for past cases like its current situation. A good result is the same robot and the same task in a similar state. A bad result comes from another robot and is of little help.

One ranking cannot satisfy everyone. So RoboSearch assumed from the start that **search behavior switches per use case**. I defined four "ranking profiles", each with its own targets:

- **`scene_discovery`:** find scenes with natural language or by video. Example query: "a UR5e drops a cylinder". Main signals: text-video similarity and caption matches. Targets: NDCG@10 ≥ 0.80 and p95 latency < 300 ms.
- **`sensor_anomaly_debug`:** analyze force spikes, oscillation and slips. Example query: "slipped right after a force spike". Main signals: waveform matching with DTW and event-sequence matching. Targets: Recall@50 ≥ 0.90, MRR ≥ 0.75 and p95 < 800 ms.
- **`training_data_mining`:** curate training data. Example query: "stable, successful Franka pick-and-place". Main signals: success flag, stability, low noise and diversity. Targets: at least +20% diversity over the unranked list and 0% corrupted data.
- **`sim_config_match`:** match physical conditions or robot setups. Example query: "friction at most 0.3 and mass at least 1 kg". Main signals: parameter distance and kinematic similarity. Targets: parameter error within tolerance and p95 < 150 ms.

On top of these profiles, use-case presets were added later (Section 3.7).

### 2.2 The nature of robotics data

A single episode (one robot trial lasting from a few seconds to a dozen or so) produces data of very different kinds at the same time. The sizes below were measured:

- **Telemetry:** joint angles `qpos`, velocities `qvel`, control inputs `ctrl`, torques, sensor values and a contact summary. Stored at 500 Hz in [Zarr](https://zarr.dev/) with [Blosc](https://www.blosc.org/) zstd compression. About 2.6 MB per episode.
- **Video:** RGB, depth and segmentation from a wrist camera and a third-person camera. 30 fps H.264 MP4 plus 16-bit Zarr. About 0.48 MB of MP4, 3.7 MB of depth and 0.8 MB of segmentation per episode (rendered episodes only).
- **Physics events:** contact start, grasp acquired, slip, force spike, drop, collision (`CONTACT_START`, `FORCE_SPIKE_Z`, `TANGENTIAL_SLIP`, `OBJECT_DROP` and so on). Timestamped discrete events, from a few to a few dozen per episode.
- **Conditions:** robot model, task, object shape, material and mass, friction, disturbance, lighting and more. Static parameters, a few dozen fields.
- **Outcomes:** success or failure, failure mode and a stability score. Per episode, a handful of fields.

Here are frames from episodes that were actually generated. The top two rows are a pick-and-place by a [Franka Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) (success). The bottom two rows are a lift under disturbance by a [UR5e](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e) (failed by dropping the object). Each shows the third-person view and the wrist camera.

![Simulation video from two robots and two cameras](en.imgs/fig-frames.png)

*Figure 2: Frames from episodes generated with MuJoCo.*

Every rendered frame comes as RGB, depth and segmentation, from both cameras, aligned to the same simulation time:

![RGB, depth and segmentation at the same simulation time](en.imgs/fig-modalities-diverse.png)

*Figure 3: Third-person RGB, wrist RGB, depth (mm) and segmentation at the same simulation time. From the top: a Franka Panda pick-and-place, a UR5e placing into a bin, and a UR5e stacking.*

Video is easy to understand, but video alone does not tell you "how many newtons were applied" or "how many seconds later it slipped". Conversely, a waveform alone does not tell you what object the robot was trying to put where. **In robotics search, these only make sense in combination.**

### 2.3 A single search method is not enough

The commonly used ways of finding data each have clear limits:

- **File names and folders** are good for organizing by date or experiment ID, but cannot express "what happened".
- **Conditional search such as SQL** is good at exact filters such as "friction at most 0.3". It cannot handle meanings such as "slipped" or "collided", or the shape of a waveform.
- **Nearest-neighbor search over embeddings** is good at fuzzy meaning, such as "a scene of putting a capsule into a bin". It is weak at numeric, ordering and timing conditions, such as "slipped right after a 40 N spike".
- **Watching videos** works for checking appearance, but stops being realistic beyond a few hundred videos. Force and friction do not show up on camera.

Robotics search needs **both** the precision of conditional search and the fuzziness of vector search at the same time. On top of that, some conditions, such as matching the waveform itself or the order of physical events, cannot be handled directly by either.

### 2.4 Requirements for search used by devices

When a robot uses search itself, requirements beyond those of human search appear:

- **Query by state, not by words.** The robot uses "my current interval" directly as the query. No natural language is needed.
- **Say what may change and what must not.** It must be possible to fix or vary conditions: "same robot and same task", "only the object shape differs", "successes only".
- **Answer fast.** To be used between motions, results should come back in tens to around a hundred milliseconds.
- **Return "nothing found" as a meaningful answer.** "There is no success under the same conditions" is itself information. Silently relaxing the conditions and returning something similar would invite wrong decisions.

### 2.5 Constraints

As a proof of concept, I set myself the following constraints:

- **Local first:** both development and execution run on one MacBook (Apple M5 Max, 18 cores, 128 GB of memory). Everything, including the tests, must work with no GPU, no Docker, no network and no API key.
- **Minimal API use:** cloud LLM APIs are only "allowed" for low-volume, quality-critical tasks, and never for index embeddings. In the end, the project never used an API at all.
- **No human labels:** meanings such as "slipped" or "dropped" are created automatically from the simulator's physical quantities.
- **Reproducibility:** data generation uses fixed seeds, so the same configuration regenerates the same data.
- **Training-serving parity:** every LTR feature must have exactly the same value at serving time and at training time (difference ≤ 1e-6).
- **Grow small:** when adding scenarios or use cases, change the structure of the search index as little as possible, so that existing data and search results are not broken.

---

## 3. Approach: build meaning from physics, then search per use case

### 3.1 Overall architecture

RoboSearch has four stages: generate the data, give it meaning, make it searchable, and rank it for the use case. In code, the system is split into six layers, and dependencies may only point one way, from the upper layer (L6) down to the lower layer (L1). The L2 modules do not depend on one another either. These rules are enforced mechanically by [import-linter](https://github.com/seddonym/import-linter) contracts and a test.

![The six layers of RoboSearch](en.imgs/diagram-layers.png)

*Figure 4: The six layers. Arrows show the only allowed direction of imports.*

Data flows along two paths: an offline **write path** and an online **read path**.

![The write path and the read path](en.imgs/diagram-paths.png)

*Figure 5: The offline write path builds the index; the online read path answers queries.*

The generated data is stored in a data lake as Zarr (telemetry), MP4 (video), MJCF (scene definitions) and [Parquet](https://parquet.apache.org/) (the catalog, read through [DuckDB](https://duckdb.org/)). The data lake is the single source of truth, and the search index can always be rebuilt from it.

### 3.2 Data generation: two passes

Rendering is far heavier than physics simulation, so generation is split into two stages:

1. **Pass 1 (physics only):** every episode is simulated at 500 Hz without rendering, and the telemetry is saved. This runs in parallel CPU worker processes. Conditions are sampled with a [Sobol sequence from SciPy](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html).
2. **Pass 2 (selective rendering):** about 10% of the episodes are selected and rendered, balancing success against each failure mode and spreading them across the parameter space. The stored state is restored and `mj_forward` is applied before rendering, so the video matches the telemetry exactly.

The robot models are the Franka Panda and the UR5e (with a [Robotiq 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotiq_2f85) gripper) from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Control is done by parameterized scripted controllers that grasp and move with differential IK. No reinforcement learning is involved.

### 3.3 Diverse scenarios and variation families

The value of search grows with the diversity of the data. If every episode were a success at the same task, there would be nothing to search for. The first corpora had only two tasks (pick-and-place, and lift-and-hold under disturbance). In Phase 6 I added scenarios, shapes, materials and control styles:

![Eight scenarios](en.imgs/fig-scenarios.png)

*Figure 6: Seven tasks run by two robots (third-person view). The bottom right is a failure that drops the object.*

- **Tasks (scenarios), 7:** pick-and-place, lift-and-hold under disturbance, picking from a cluttered table, placing into a bin, placing on a shelf, stacking, and pushing to slide.
- **Robots:** Franka Panda and UR5e (Robotiq 2F-85 gripper).
- **Object shapes, 5:** box, cylinder, sphere, capsule and ellipsoid.
- **Materials:** wood, plastic, metal and rubber (each defined by ranges of friction and density).
- **Control styles:** cautious, nominal and aggressive.
- **Environment parts:** a bin, a shelf board, obstacles, other objects (2 to 5) and a base to stack on.

On top of that, I generated **groups of episodes that differ in exactly one factor** (variation families). Examples are "twins", where both robots run the same task with the same random seed, and "sweeps", where only the friction is changed over 7 steps. With such groups, search can answer "does the outcome change if the robot changes?" and "below what friction does it start to fail?".

### 3.4 A "canonical" representation that hides the differences between robots

The Franka Panda has 7 joints and the UR5e has 6, and their grippers work differently. Raw joint angles cannot be compared across models. Data from every robot is therefore projected onto **16 common physical channels**:

- **Channels 0–2:** end-effector linear velocity (x/y/z), m/s
- **Channels 3–5:** end-effector angular velocity, rad/s
- **Channels 6–8:** whole-robot center-of-mass velocity, m/s
- **Channel 9:** total normal contact force, N
- **Channel 10:** total tangential friction force, N
- **Channel 11:** maximum slip velocity at the contacts, m/s
- **Channels 12 and 13:** torque load ratio (max and mean), ratio
- **Channel 14:** mechanical power, W
- **Channel 15:** end-effector jerk, m/s³

Motion embeddings and waveform comparisons all work on this representation, so you can search for "UR5e cases that look like this slip on the Franka".

### 3.5 Annotation without humans: building meaning from physics

The foundation of search is "meaning" created automatically from physical quantities. The simulator knows exactly which object touches what, with how much force, at every instant. Using that, "what happened" can be described with no human labeling. The corpus has no human annotation at all (the evaluation queries were written by hand separately).

1. **Segmentation:** two kinds of segments are cut: a sliding 2-second window shifted by 0.5 seconds, and "phase" intervals delimited by physics events.
2. **Physics events:** thresholds with hysteresis over the contact summary and the canonical channels detect `CONTACT_START`, `FORCE_SPIKE_Z`, `TANGENTIAL_SLIP`, `GRASP_LOSS`, `OBJECT_DROP` and others.
3. **SAX (symbolizing waveforms):** the force, slip, torque and velocity waveforms are normalized, averaged over 16 intervals and turned into the 8 letters `a` to `h`. These are then split into overlapping 3-letter n-grams (for example `abc bcd cde`), so full-text search can roughly match waveform shapes.
4. **Captions:** templates turn the physical quantities into English and Japanese descriptions. Video captions by a VLM are implemented but off by default (Section 4 explains why).

The figure below is the telemetry of an episode in which a Franka Panda lifts and holds an ellipsoid and drops it. The colored spans are the phases cut out by physics events.

![Canonical telemetry and phases of a drop episode](en.imgs/fig-telemetry-drop.png)

*Figure 7: A lift-and-hold under disturbance that drops the object. It goes through approach, contact, grasp-and-lift and manipulation; at about 7.2 seconds the contact force vanishes, the slip velocity jumps and the object falls (RECOVERY).*

That last phase becomes one record in the search index (real data, vectors omitted):

```json
{
  "segment_id": "01KB3W4WM4MENNV0NSXC5R9615:event_phase:004",
  "segment_type": "event_phase",
  "phase_label": "RECOVERY",
  "start_sec": 7.236,
  "end_sec": 9.306,
  "event_sequence_tokens": "CONTACT_END GRASP_LOSS OBJECT_DROP",
  "mjcf_entities": ["object_ellipsoid", "table_top"],
  "sax_tokens_force": "bgd gde ded edd ddd ddd ddd ddd ddd ddd ddd ddd dde ded",
  "auto_caption_en": "Franka Panda lift-and-hold with disturbance of a rubber ellipsoid (0.13 kg) on the table, with an aggressive controller under a 1.1 N disturbance (recovery phase). Contact ends, then the grasp is lost, then the object is dropped 0.12 m above its grasp height. Peak contact force 21.4 N (mean 1.5 N). Peak slip speed 0.007 m/s. Surface friction is high (1.34). The episode fails due to an object drop."
}
```

One interval has several "faces" that search can use:

- **The event sequence** (`CONTACT_END GRASP_LOSS OBJECT_DROP`) answers order conditions such as "lost the grasp and dropped it".
- **The names of objects and environment parts** (`object_ellipsoid`) allow exact filtering by shape, such as "ellipsoid".
- **The waveform tokens** (SAX) turn the shape of the force waveform into a string, used to gather intervals with similar waveforms quickly.
- **The English and Japanese captions** are sentences generated deterministically from physical quantities. They are the target of natural-language search and the text embedding.

Every segment also carries numbers and categories for filtering (`params` and `sensor_stats`), vectors for semantic search (text 768-d, motion 80-d, video 768-d × 2) and pointers to the raw data (Zarr and MP4 URIs). The data model has three tiers:

![The three-tier data model](en.imgs/diagram-datamodel.png)

*Figure 8: Episodes (Tier 1), segments (Tier 2) and raw streams (Tier 3).*

Only Tier 2 goes into the search index. The raw data (Tier 3) is read only when computing DTW or playing video. Because captions come from templates, they never contradict the physical quantities.

### 3.6 Hybrid search: turning words into physical conditions

**The query router.** The words a user types are first parsed by a query router into a structured search plan and distributed over several search channels. Rules and an English-Japanese glossary do the parsing; only the parts the rules cannot parse would be handed to an LLM, but based on a comparison it currently runs on rules alone.

![The query router turns words into physical conditions](en.imgs/diagram-router.png)

*Figure 9: How the router parsed "slipped while lifting a heavy object" (asked in Japanese, 「重い物体を持ち上げる途中で滑った」) with the `controller_debug` preset.*

This parse is what the router actually produced. "Heavy" became a mass range and "slipped" became a failure-mode filter and an event condition. The key is to turn physical meaning, which words alone cannot reach, into exact conditions before searching.

**Multi-channel recall and fusion.** Following the plan, up to nine channels are called in parallel, each returning up to 200 results:

- `bm25f`: full-text search over captions, entities and task names (weighted per field)
- `event_phrase`: ordered proximity search over the event sequence
- `sax_ngram`: SAX n-grams of the waveforms
- `ann_text`: nearest neighbors in the text embedding
- `ann_video_wrist` and `ann_video_third`: nearest neighbors from text to video
- `ann_motion_canonical` and `ann_motion_robot`: nearest neighbors in the motion embedding
- `param_only`: parameter proximity

Every channel applies the filters **exactly**. Not a single out-of-range document may be returned. The channel results are fused into one list with RRF (Reciprocal Rank Fusion), and the top 300 go to the next stage. RRF uses ranks only, so channels whose scores live on different scales can be mixed as they are.

**Reranking waveforms with subsequence DTW.** When the query contains a waveform ("something like this change in force"), the canonical waveforms downsampled to 50 Hz are read for 200 to 300 candidates, and the distance is computed with **subsequence DTW** (Subsequence Dynamic Time Warping). Because the start and end positions are free, it can pinpoint "the similar interval" inside a long episode. The computation is JIT-compiled with [Numba](https://numba.pydata.org/), and a Sakoe-Chiba band (15% width) keeps the cost down.

**Post-processing.** **Temporal IoU NMS** is always applied: among segments of the same episode whose time overlap exceeds 0.3, only one is kept. For use cases where diversity matters, MMR additionally thins out similar results. Per-episode caps were added later (Section 5.7).

A measured example of one search (the query 「力覚スパイク直後に滑った」, "slipped right after a force spike", warm): parsing 0.3 ms, recall over 3 channels 6.6 ms, fusion 0.4 ms, fetching documents 20.2 ms, LTR reranking 5.6 ms, NMS/MMR 0.2 ms, **total 33.3 ms**. Most of the time goes into fetching documents.

### 3.7 Per-use-case search: profiles and presets

Use cases are handled by two mechanisms.

**Ranking profiles** (Section 2.1) decide how results are ordered.

**Use-case presets** bundle the "usual settings" of a line of work. Besides the profile, they set the number of results, default filters and a cap on results per episode:

- **`qa_failure_triage`** (quality assurance, failure triage): profile chosen from the query; 1 result per episode; failures only.
- **`controller_debug`** (control, unstable behavior): `sensor_anomaly_debug`; up to 2 results per episode.
- **`dataset_curation`** (training-data curation): `training_data_mining`; 1 per episode; top 50; stability ≥ 0.8.
- **`sim_to_real_match`** (matching simulation to the real world): `sim_config_match`; 1 per episode.
- **`scene_browse`** (browsing scenes): `scene_discovery`; 1 per episode.
- **`device_recall`** (a robot recalling past cases): `sim_config_match`; 1 per episode; same robot and same task kept fixed; top 10.

A preset is only "a default that fills in what the request leaves out". A value the user gives always wins. Without a preset, search behaves exactly as before.

### 3.8 Search for devices: variation search

The core of search used by robots is **variation search**. Starting from an interval at hand (the seed), it finds similar intervals while **keeping** some conditions and **varying** others:

- **`robot_model`:** keep = same robot; vary = another robot.
- **`task_type`:** keep = same task; vary = another task.
- **`object`:** keep = same object shape; vary = another shape.
- **`task_success`:** keep = same outcome; vary = the opposite outcome (`outcome=opposite`).
- **`friction_bin`:** keep = same friction band (low, mid, high); vary = another band.
- **`mass_bin`:** keep = same mass band (light, medium, heavy); vary = another band.

With this, a robot can ask questions like these:

![How a robot recalls past cases through search](en.imgs/diagram-device-recall.png)

*Figure 10: A robot that dropped an object asks for similar past cases, then for successes under the same conditions, and escalates when there are none.*

If it finds "a success under the same conditions", it can use the control from that case as a reference. If it finds none, the fact that "this robot has no success under these conditions" is itself a reason to ask a human. Section 6.6 shows the real results.

### 3.9 Learning to Rank per use case

RRF fuses with "the same weight for every channel", so it cannot reflect what each use case prefers. So I trained one [LightGBM](https://lightgbm.readthedocs.io/) LambdaMART model per profile to reorder the RRF results.

The **36 features** fall into these groups:

- **Full-text and symbolic:** BM25 of captions; Jaccard coefficient, edit distance and order match of the event sequence
- **Embeddings:** cosine similarities between text and captions, text and video, and motion and motion
- **Waveforms:** subsequence DTW distance, peak cross-correlation of force, duration ratio
- **Parameters:** differences in mass and friction; whether the robot model, control mode and task match
- **Data quality:** success flag, stability, SNR, anomaly score, torque saturation ratio, entropy
- **Other:** RRF score, number of channels that hit, modality presence flags

Features are computed in exactly one place, `ltr/features.py`. The values computed at search time are written to a feature log as they are, and training reads that log, so **the features can never drift between training and serving, by construction**. When I recomputed the recorded features and compared them, the maximum difference was 0.0 every time.

**Labels come in three tiers:**

![The three tiers of labels](en.imgs/diagram-labels.png)

*Figure 11: Tier 1 physics labels and Tier 3 user behavior train the models; Tier 2 judge labels are used for a separate evaluation.*

What I paid particular attention to here was **label leakage**. Tier 1 labels are derived from the physical ground truth by rules. If the same information is also in the features, the model merely "relearns the labeling rules". Two mechanisms detect this:

- **Evaluate separately on Tier 2:** check that the model is no worse than RRF on LLM-judge labels whose labels and queries were both created independently of Tier 1. The judge reads the same kind of information as the Tier 1 rules, though, so this is not a fully independent evaluation.
- **Compare against a masked twin:** a "masked" model with the features closest to the labeling rules removed is trained alongside, and it must also beat RRF. If it does not, the result is classified as rule relearning and the model is not shipped.

### 3.10 Feedback and retraining

When a user plays, bookmarks or exports a result in the web UI, the action is recorded as feedback and joined by `query_id` with the log of what was displayed. The bias in how likely each display rank is to be seen is corrected with **IPW** (inverse propensity weighting) before the data is used for retraining.

![The feedback and retraining loop](en.imgs/diagram-feedback.png)

*Figure 12: Feedback is joined with impressions, reweighted with IPW and used to train a candidate, which must pass the promotion gate.*

A new model is judged a fixed number of times (in the end, exactly once) on a **fresh evaluation set** never used for training, and it is promoted only when it satisfies the rules. Section 5.11 describes how this judgment process was revised over time.

---

## 4. Technology choices

Three axes guided the choices: **physics is the ground truth**, **it runs locally**, and **grow small**. Parts that drive the results, such as models and the search engine, were decided after small comparison experiments (bake-offs) or technical spikes, and the decisions were recorded as 21 ADRs (Architecture Decision Records). Items marked "fixed in the spec" were decided at the specification stage without a comparison experiment.

- **Physics simulator: MuJoCo 4.0 + Menagerie** (fixed in the spec). Runs on macOS as is, handles contact physics accurately, and comes with models of real robots.
- **Raw data format: Zarr v3 (Blosc zstd) + H.264 MP4 (libx264 from [FFmpeg](https://ffmpeg.org/))** (fixed in the spec). Partial reads per interval, and the data moves to cloud storage unchanged.
- **Catalog: DuckDB + Parquet** (fixed in the spec). No server needed, and Parquet doubles as the format of the published dataset.
- **Full-text search: [tantivy](https://github.com/quickwit-oss/tantivy) (through [tantivy-py](https://github.com/quickwit-oss/tantivy-py))**, compared with [DuckDB FTS](https://duckdb.org/docs/stable/core_extensions/full_text_search) and [LanceDB](https://lancedb.com/) (desk review only). It runs embedded and combines per-field BM25 with exact filtering.
- **Vector search: exact in-memory inner products ([NumPy](https://numpy.org/), stored as float16)**, compared with [hnswlib](https://github.com/nmslib/hnswlib) (not measured). 4.8 ms for 200,000 vectors of 256 dimensions and 28.4 ms even for 1 million. At this scale approximate search is unnecessary, and the exact results double as ground truth for approximate search.
- **Text embedding: [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) (768-d)**, compared with [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), [e5-small](https://huggingface.co/intfloat/multilingual-e5-small) and the [English-only MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). In quality it was **a statistical tie** with multilingual MiniLM. The decision came down to handling up to 512 tokens (MiniLM truncates 7.6% of the Japanese captions) and having separate query and document prefixes. It puts Japanese and English queries in the same space.
- **Video embedding: [SigLIP2 base](https://huggingface.co/google/siglip2-base-patch16-224)**, compared with [SigLIP (v1)](https://huggingface.co/google/siglip-base-patch16-224). Quality was about the same; its multilingual tokenizer with a 256k vocabulary gives a path to handle Japanese queries directly.
- **Time-series embedding: weight-free summary statistics** (16 channels × mean, standard deviation, min, max and slope = 80 dimensions), compared with contrastively trained 1D-CNN / Transformer encoders and [Chronos-T5 tiny](https://huggingface.co/amazon/chronos-t5-tiny). It did not lose to the trained models and needs neither training nor a GPU (details below).
- **Waveform matching: subsequence DTW implemented with Numba.** It compares waveform shapes exactly and is fast enough on a CPU.
- **Japanese tokenization: [SudachiPy](https://github.com/WorksApplications/SudachiPy) and an English-Japanese glossary** (fixed in the spec). It gives normalized forms, is robust to spelling variants, and maps Japanese words to English physical conditions.
- **Query router: rules and the glossary only**, compared with local LLMs (4-bit [Qwen2.5 1.5B](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit) and [3B](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit)). On 119 hard queries the rules parsed 60 correctly. Adding an LLM as a helper brought no significant overall improvement, so it remains an extension point.
- **Captions: templates (English and Japanese), plus an optional VLM that is off by default**, compared with running a VLM on every segment. Templates never contradict the physical quantities. The VLM ([Qwen2-VL-2B 4-bit](https://huggingface.co/mlx-community/Qwen2-VL-2B-Instruct-4bit)) only works on rendered segments, and whether to turn it on permanently is still undecided.
- **Tier 2 judge: [Qwen2.5-7B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit) (run with [MLX](https://github.com/ml-explore/mlx))**, compared across several prompt designs. It graded 4,356 pairs with zero failures and zero API cost (about 0.6 seconds per pair).
- **Ranking: LightGBM LambdaMART** (fixed in the spec). Trains on small data, keeps one model per use case, is fast enough on a CPU, and can also run inside [Vespa](https://vespa.ai/) unchanged.
- **API and UI: [FastAPI](https://fastapi.tiangolo.com/) and plain HTML/JavaScript** (fixed in the spec). Business systems and robots can call the same HTTP API, and the UI is served from the same process.
- **Experiment tracking: [MLflow](https://mlflow.org/) with a local file store** (fixed in the spec). No server needed.

"Physics is the ground truth" mattered most. With human labeling, every increase in data needs more people, and judgments vary between them. Building meaning from the simulator's physical quantities labels ten times more data by the same standard, automatically.

"Grow small" paid off when scenarios and use cases were added. Adding 7 tasks and 5 shapes changed the structure of the search index in **only one place: the names of objects and environment parts (`mjcf_entities`) became filterable**. Task types and control styles were carried in existing fields. That is how the system could grow without breaking existing corpora and search results.

### The time-series embedding that was better left untrained

The biggest surprise among the choices was the time-series embedding. At first I planned to use a 1D-CNN or Transformer trained contrastively on synthetic data, or a time-series foundation model (Chronos). When I compared them, however, an 80-dimensional vector made simply by lining up the mean, standard deviation, min, max and slope of each of the 16 channels did not lose to the trained models. With the same robot, the summary statistics were significantly better (difference to the CNN -0.043, 95% CI [-0.060, -0.027]), and across robot models they were about the same. The ground truth of this evaluation is built from event detectors that read the same channels, though, which may have favored the summary statistics.

Recall@10 by embedding (same robot / across robot models):

- **Summary statistics (80-d, no weights): 0.299 / 0.257**
- 1D-CNN (contrastive, mean of 3 seeds): 0.256 / about 0.244
- Transformer (contrastive, mean of 3 seeds): 0.262 / about 0.242

The role of this embedding is not the final ranking but "gathering candidates" before the DTW rerank. So rather than spending training effort to gain a little accuracy, I prioritized **being simple, robust and reproducible**.

---

## 5. Technical challenges, solutions and workarounds

### 5.1 Headless rendering on macOS

**Challenge:** EGL, which is commonly used on Linux, does not exist on macOS. MuJoCo's [GLFW](https://www.glfw.org/) backend can only render on a process's main thread. On top of that, repeatedly creating and destroying a `Renderer` leaked memory, and on Python 3.12 `ProcessPoolExecutor(max_tasks_per_child=…)` turned out to deadlock.

**Solution:** rendering runs in dedicated processes started with `spawn`, and each process exits after handling at most 40 episodes. The parent collects results with a deadline and kills any process left over. A single function, in one place, picks the GL backend for each environment, and hardcoding `egl` anywhere in the code is forbidden. With this, 8 workers render about 209 frames per second.

### 5.2 Synchronizing video and telemetry

**Challenge:** mapping 500 Hz telemetry to 30 fps video by multiplying indices risks drifting through floating-point rounding, because the sync criterion of "within 1 ms" is exactly half a step and sits right on the boundary. During implementation I also found a bug where every render failed: Pass 1 recorded states **after** `mj_step`, so there was no step corresponding to the frame at time 0.

**Solution:** Pass 1 was fixed to also store the state at time 0. Then, for each frame, the nearest step in the simulation time `data.time` is chosen, and that exact value is stored as `frame_timestamps_sec`. Frames are matched to telemetry **by time, not by index**. The tests check that each frame timestamp is one of the stored time values and is within half a step of the ideal time. As a result, video and waveforms line up exactly when a search result is played back.

### 5.3 Read speed for DTW

**Challenge:** with 2-second windows shifted by 0.5 seconds, a window crosses the boundary of the 2-second chunks of the 500 Hz arrays, so up to two chunks must be read per window. Reading 200 candidate episodes for every DTW rerank took 577 to 956 ms per rerank (the target is 250 ms).

**Solution:**

- A separate **50 Hz canonical array**, averaged over every 10 steps, is stored just for DTW. A 2-second window read now has a median of 0.98 ms.
- A **prewarm** step loads the 50 Hz waveforms of the indexed episodes into memory when the server starts. With it, DTW over 200 or more candidates stays at p95 136 ms when warm (270 ms when cold).

### 5.4 Correctly searching for "slipped right after"

**Challenge:** at first I tried to implement ordered event search with the phrase proximity search (slop) of the full-text engine. But tantivy's slop counts "total movement", so swapping two words is also accepted as a distance of 2. `near(A, B, 2)` also matched `B A`, and a test on 200,000 segments produced **more than 800,000 false hits** for 152 two-word queries.

**Solution:** I switched to holding the event sequences in memory as a fixed-width `uint8` matrix per segment and computing "the minimum gap while preserving order" for the candidates with vectorized dynamic programming. It differs from a brute-force reference implementation on none of 300 queries. The full-text engine is now used only to find segments that contain the event words.

The same spike also uncovered a problem with English stemming: it turned `ur5e` into `ur5` and `cylinder` into `cylind`. Since that makes model numbers indistinguishable, stemming is turned off.

### 5.5 Japanese queries

**Challenge:** the canonical captions are in English. How do Japanese queries reach English data?

**Solution:** three paths are combined:

1. A multilingual embedding model (e5) puts Japanese queries and English captions in the same space.
2. An English-Japanese glossary expands query terms into English (for example, 「落とす」 "drop" becomes `drop` and `OBJECT_DROP`).
3. Japanese captions are also generated from templates, tokenized with SudachiPy and indexed.

Some problems remain. For 「安定して成功したFrankaのピック＆プレース」 ("stable, successful Franka pick-and-place"), the robot model, the task and the success flag were filtered correctly, but 「安定」 ("stable") is not in the glossary and stayed in Japanese as a full-text term. I tried several improvements for Japanese queries, but none met the acceptance criteria fixed in advance, so it stays as it is.

### 5.6 Turning words into exact conditions

**Challenge:** words such as "cylinder", "shelf" or "heavy" only work fuzzily when left to vector search. In earlier versions, writing "cylinder" could still put boxes at the top (Example C in Section 6.7).

**Solution:** the glossary now turns shape and part words into **exact filters** on the list of objects and parts in the scene:

- box, cube (箱, 立方体) → `mjcf_entities` contains `object_box`
- cylinder (円柱) → `object_cylinder`
- sphere, ball (球体, ボール) → `object_sphere`
- capsule (カプセル) → `object_capsule`; ellipsoid (楕円体) → `object_ellipsoid`
- bin (ビン) → `bin`; shelf (棚) → `shelf_board`
- obstacle (障害物) → `obstacle_1` or `obstacle_2`

On 20 queries containing shape words, the top 10 had the right shape for all 20 (precision@10 = 1.0), both on `bench-diverse` and on a copy of the older `bench-medium` index.

Word mapping has pitfalls, though. The "ball" in "ball bearing" is not a sphere, and the "stack" in "stack overflow" is not stacking. Such compound words are excluded from becoming filters, and negated mentions ("not a sphere") never become filters either. The exclusion list is not complete yet and remains an open issue.

### 5.7 The same episode dominating the results

**Challenge:** searching at the interval level can fill the top with similar intervals from a single episode. When a QA engineer triages failures, five copies of the same failure are useless.

**Solution:** temporal NMS (removing intervals that overlap in time) was always mandatory, but it leaves intervals of the same episode that do not overlap. So I added a **cap on displayed results per episode** (`max_per_episode`) and an option to exclude the seed's own episode (`exclude_same_episode`). When the cap leaves fewer results, nothing is back-filled with other candidates. The cap held on all 308 queries checked.

### 5.8 Building data that differs in exactly one factor

**Challenge:** variation search is only meaningful with groups of data where "really only one factor differs". Simply collecting episodes with similar conditions gives slightly different friction, mass and control all at once, and nobody can tell what decided the outcome.

**Solution:** episodes of a family **share the random seed**, so even the jitter of the controller is identical, and only one factor changes. Of the 6,000 episodes, 1,120 belong to 320 families (170 twins, 35 friction, 30 mass, 35 shape and 50 control-style sweeps).

It is not perfect. In shape sweeps, each shape has its own placement template, so the start pose changes along with the shape. That the effects of shape and pose are mixed is recorded as a known limitation.

### 5.9 Physical judgments are harder than expected

Building meaning automatically from physics has its own difficulties:

- **Pushing versus grasping:** even in the push-to-slide task, "grasp acquired" can fire when the hand touches the object. Contact information alone cannot tell a push from a pinch.
- **Drops versus topples:** when an object placed on a shelf or a stack falls over afterwards, the failure mode is "drop", but the `OBJECT_DROP` event may not fire.
- **Hard combinations:** when the UR5e grasps a capsule, the palm presses the top of the capsule and the grasp almost always fails. That is a problem of the simulated control, not of search. But the fact that search reveals such biases right away shows its value (Section 6.3).

In each case, the detectors were left unchanged and the behavior was documented as a limitation, because changing them would break compatibility with existing data.

### 5.10 Extending without breaking existing search

**Challenge:** the thing I was most careful about when adding use cases and scenarios was **not changing existing search results**. Search without a preset must behave exactly as before.

**Solution:** I ran 264 queries on the existing corpora and compared the results before and after the extension. For 244 of them, the IDs and scores of the top 10 were identical. The other 20 changed their search plans because shape words newly became filters, which is the intended change.

### 5.11 Honest evaluation: label leakage and "looking too many times"

Technically, the hardest part was not search itself but **evaluation**.

**Challenge 1: relearning the rules.** Tier 1 labels are derived from physics rules, so a model could score highly just by relearning the rules (Section 3.9).

**Challenge 2: looking at the test set again and again.** In Phase 3 I repeated the cycle of improving the model and evaluating it on the same test split five times. The more often the same data is looked at, the higher the risk of picking a model that only looks good by chance. The record of the final evaluation states explicitly that it was "the fifth look".

**Challenge 3: is the improvement actually meaningful?** Beating RRF on fresh data is not an improvement if the margin is one that "meaningless reordering" could also produce.

**What happened:** to be honest, the rules did not only move in the "stricter" direction. In Phase 3, under the original rule (all four profiles must beat RRF on both Tier 1 and Tier 2), the test split was judged five times and failed all five times. The rules were then revised by the user's decision (ADR-0012, known as rev1):

- Judge only the profiles that actually ship.
- On Tier 2, check "no regression" instead of "beats RRF".
- Absolute targets that were missed are approved and recorded as "known deviations".

This relaxation came after seeing the results. The record therefore states that a passing result is "a decision that the model may ship", not an unbiased estimate of the size of the improvement.

The Phase 4 promotion gate, on the other hand, was made progressively stricter:

- **Phase 3, Tier 2 and the masked twin:** the model must not regress on Tier 2, and the masked twin must also beat RRF.
- **Phase 4 (first run), a fresh evaluation set:** a new 600-episode set, `bench-gate`, never used for training, with at most three looks per set.
- **Phase 4 (second run), one look plus condition Z:** a single look on another new set, `bench-gate2`. In addition, the model must beat every one of the "null models": 99 models trained on shuffled labels and 99 random rankers.
- **Both runs, a negative control:** a model trained on shuffled labels must correctly fail the gate.

The first Phase 4 run **failed**. The masked twin of the `training_data_mining` candidate fell clearly below RRF on MRR (95% CI [-0.127, -0.043]) and was classified as rule relearning, and the two models already shipping did not meet the conditions on fresh data either, so they were rolled back to RRF. The second run narrowed the plan: decide on `sensor_anomaly_debug` only, serve `training_data_mining` as a quality filter (successful and stability ≥ 0.8) plus RRF, and freeze the candidate and the code before generating the fresh data. Section 6.10 shows the outcome.

As a result, only `sensor_anomaly_debug` serves a learned model today. The other three profiles serve RRF, because the learned improvements could not be confirmed on independent labels. Not adopting numbers just because they look good is, I think, a prerequisite for using search in real work.

### 5.12 The limits of simulated feedback

**Challenge:** there are no real users, so feedback came from "simulated users". Of 2,400 planned sessions, 2,360 recorded 4,580 events, all joined with the impression logs. The position-bias parameter η was estimated correctly: 1.032 (standard error 0.017) against a true value of 1.0. However, the simulated users' clicks are derived from the Tier 1 labeling rules, so they share a generator with the Tier 1 data used for evaluation.

**How it is treated:** the record states that this is evidence that "the feedback plumbing works correctly", not that "relevance actually improved". Confirming it with real users is future work.

---

## 6. In practice: results

### 6.1 Corpora and the public dataset

Every corpus can be regenerated deterministically from its config file and seed:

- **`bench-tiny`:** 20 episodes (2 rendered). Unit and smoke tests. Built in 15.5 s.
- **`bench-small`:** 200 episodes (20 rendered), 4,438 segments. Integration tests. Built in 64.6 s.
- **`bench-medium`:** 2,000 episodes (200 rendered), 44,340 segments. Ranking evaluation, latency and LTR training. 500 episodes for each of 2 robots × 2 tasks. Built in 670 s.
- **`bench-gate` and `bench-gate2`:** 600 episodes each (60 rendered each). Fresh evaluation sets never used for training.
- **`bench-diverse`:** 6,000 episodes (600 rendered), 142,918 segments, 320 variation families (1,120 episodes). 7 tasks, 5 shapes, materials and control styles. Overall success rate 35.5% (2,129 / 6,000). Generation, annotation and indexing took 42 min, 2.6 min and 23 min on one MacBook; the lake is 20.5 GB and the index 830 MB.

These corpora, plus `video-500` (700 rendered episodes for video-model studies), are published on Hugging Face: 10,100 episodes, 1,460 of them rendered, 218,324 segments, about 35 GB. The episode catalog and the segment tables (with captions, events, SAX tokens and embedding vectors) are Parquet, and the raw telemetry and video come as one zip per episode.

```python
from datasets import load_dataset

segments = load_dataset("cvusk/robotics-semantic-search", "segments", split="train")
```

### 6.2 Generation and indexing throughput

- **Pass 1 (physics only):** about 43,600 episodes per hour (16 workers)
- **Pass 2 (rendering):** about 209 frames per second (8 workers, both cameras counted)
- **Annotation:** 98 seconds for 2,000 episodes (44,340 segments)
- **Index build:** 498 seconds for 2,000 episodes (89 segments per second, peak memory 1.76 GB)
- **Index size:** 193 MB for `bench-medium` (about 4.4 KB per segment)
- **Data lake size:** about 3.1 GB per 1,000 episodes (with 10% rendered)
- **Reading a 2-second Zarr window:** median 3.3 ms (0.98 ms from the 50 Hz array)

The index is very small compared with the data lake. Even at 20,000 episodes, the scale assumed for everyday local use, the estimate is about 63 GB for the lake and about 2 GB for the index.

### 6.3 What the data itself shows

Before the search examples, let us look at what the data shows on its own. This is where the reason for search becomes plain.

![Outcomes per scenario](en.imgs/fig-outcomes.png)

*Figure 13: Successes and failures per scenario in bench-diverse. The kind of failure differs greatly between tasks.*

Success rates range from 26% to 47% by task, but what stands out more is **how different the failures are**. In push-to-slide, drops and topples make up 42%; in cluttered picking, collisions make up 27%. Lumping everything together as "failure" gives no clue for improvement. Search that can filter by the kind of failure and compare the contents is needed.

![Success rate per robot and object shape](en.imgs/fig-robot-shape.png)

*Figure 14: Success rate for each combination of robot and object shape (all scenarios).*

By robot and shape, the gaps are even larger. Boxes succeed close to 60% of the time with both robots, but spheres and ellipsoids succeed only about 10% of the time with the Franka Panda versus 40–50% with the UR5e. Both robots struggle with capsules, and the UR5e never succeeded with one. **The same task with the same object can turn out very differently depending on the robot.** That is why search that compensates for a failure on one robot with cases from another (Section 6.6) makes sense.

![Variation families](en.imgs/fig-families.png)

*Figure 15: Success rates of families that change one factor only. Left: friction sweeps. Middle: mass sweeps. Right: outcomes of 170 twins under identical conditions.*

Families that change one factor reveal how the factor relates to the outcome. At friction 0.2 the success rate is 26%; around 0.9 it climbs to 46%, then drops again above that. Above 1 kg of mass, the success rate falls to 13%. And of the 170 twins, where everything is identical except the robot, 39 (23%) ended differently.

Relationships like these only become visible in aggregate; looking at individual episodes, you would not notice them. **Search is both a tool for finding individual cases and an entrance to noticing trends across the whole dataset.**

### 6.4 Searching in the web UI

The web UI is a single page served by FastAPI. When you enter a query, the profile and model chosen by the router and the parsed conditions are shown. Each result lists English and Japanese captions, the event sequence, the conditions and the main physical quantities.

![Search results for a Japanese event query](en.imgs/ui-search-ja-event.png)

*Figure 16: Results for 「力覚スパイク直後に滑った」 ("slipped right after a force spike") on bench-medium. They are reordered by the LTR model of `sensor_anomaly_debug`, and the segments found by the event condition `FORCE_SPIKE_Z then TANGENTIAL_SLIP` are listed.*

Pressing a result's "Telemetry" button shows the force, slip velocity, torque load ratio and end-effector velocity of that segment as 50 Hz waveforms:

![The telemetry viewer](en.imgs/ui-telemetry-viewer.png)

*Figure 17: Telemetry of the top segment (3.42 to 5.18 s). Toward the end of the interval, the contact force and the slip velocity rise at the same time.*

For rendered episodes, the video of the matching interval can be played from either camera, aligned with the telemetry by the same `data.time`:

![Video playback](en.imgs/ui-scene-video.png)

*Figure 18: Results for 「UR5eが円柱を落とす」 ("a UR5e drops a cylinder"). The robot model, the failure mode and the success flag are applied as exact conditions, and intervals hit by several channels rank at the top.*

Results you like can be downloaded directly as a training dataset in Parquet, HDF5 or a [LeRobot](https://github.com/huggingface/lerobot) v3.0-style format (loading it in LeRobot itself has not been verified yet).

### 6.5 Searching per use case on bench-diverse

The following are real searches on `bench-diverse` (6,000 episodes) with the use-case presets. All results are outputs of the API obtained while writing this article.

**Quality assurance: triaging failed shelf placements.** A QA engineer searches 「棚への配置の失敗」 ("failed shelf placements") with the `qa_failure_triage` preset.

![Searching with the QA preset](en.imgs/ui-preset-qa.png)

*Figure 19: The preset filters to task = shelf placement and success = false, and shows one result per episode.*

The router turned "shelf placement" into a task filter and "failed" into an outcome filter. The top 5, all Franka Panda:

1. A 0.21 kg rubber capsule. Timeout. A Z-axis force spike, then a slip, peak force 49.5 N.
2. A 0.21 kg plastic box. Collision. No events in the interval, peak force 17.9 N.
3. A 0.05 kg wooden sphere. Drop. No events, peak force 2.9 N.
4. A 0.14 kg rubber sphere. Slip. Contact start, then grasp acquired, peak force 41.0 N.
5. A 0.20 kg rubber capsule. Collision. Contact end, peak force 17.3 N.

Because there is one result per episode, the top 5 alone already show four kinds of failure: timeout, collision, drop and slip. The same failure never repeats. From here, the engineer can play the video for each kind and narrow down the causes. On the other hand, all five came from the Franka Panda: the failures are spread out, but the robots are not. To triage by robot as well, one would search twice, once per robot.

**Control: slips while lifting heavy objects.** A controls engineer searches 「重い物体を持ち上げる途中で滑った」 ("slipped while lifting a heavy object") with `controller_debug`.

![Searching with the control preset](en.imgs/ui-preset-controller.png)

*Figure 20: At the top, the filters made by the router (mass ≥ 0.65 kg, failure mode = slip) and the event condition (TANGENTIAL_SLIP) are shown.*

The learned ranking model (`sensor_anomaly_debug`) orders these results. The top 5 are all metal objects of 0.74–0.96 kg at low friction (0.29–0.35), with slip events:

1. Franka Panda, a 0.74 kg metal cylinder, friction 0.29, peak slip 0.332 m/s.
2. UR5e, a 0.90 kg metal box, friction 0.29, peak slip 0.488 m/s.
3. UR5e, a 0.96 kg metal box, friction 0.35, peak slip 0.455 m/s.
4. Another interval of the same UR5e episode (this preset allows two per episode for comparing waveforms).
5. Franka Panda, a 0.88 kg metal box, friction 0.29, peak slip 0.896 m/s.

Note that both robots appear. Thanks to the canonical representation, they line up as the same phenomenon, "a heavy object slipped at low friction", even though the robots differ. The results immediately suggest that the combination of "heavy and low friction" causes slips regardless of the robot.

**Training data: clean, successful stacking.** Searching 「きれいに成功した積み上げ」 ("clean, successful stacking") with `dataset_curation` applies top 50, stability ≥ 0.8 and one result per episode. The result had **35 hits, not 50**: after the one-per-episode cap, only 35 episodes met the conditions, and the conditions were not loosened to fill the list.

The top results also reveal a problem. The first interval belongs to a successful episode with stability ≥ 0.8, yet inside the interval there was an unexpected 81.4 N collision and a 453.1 N force spike. "Succeeded in the end" and "was clean along the way" are different things. Results 2 to 4 had no events and small forces: truly clean successes. Curating training data needs filters on what happens along the way, not only on the episode outcome; negative conditions such as "contains no collision" are future work.

**Matching simulation to the real world.** Searching 「摩擦0.4で質量0.8kgの円柱をつかむUR5e」 ("a UR5e grasping a cylinder at friction 0.4 and mass 0.8 kg") with `sim_to_real_match` produced this plan (excerpt of the real output):

```json
{
  "hard_filters": [
    {"field": "params.robot_model", "eq": "ur5e_2f85"},
    {"field": "mjcf_entities", "eq": "object_cylinder"}
  ],
  "soft_boosts": [
    {"filter": {"field": "params.surface_friction", "gte": 0.36, "lte": 0.44}, "weight": 1.0},
    {"filter": {"field": "params.object_mass_kg", "gte": 0.72, "lte": 0.88}, "weight": 1.0}
  ],
  "ranking_profile": "sim_config_match"
}
```

The robot and the shape became **exact filters**, while friction and mass became **soft boosts** within ±10%, so that slightly different values stay among the candidates and close ones rank higher. The top 5:

1. Push-to-slide, friction 0.39, 0.88 kg, success.
2. Lift-and-hold, friction 0.39, 0.87 kg, failed by slipping.
3. Pick-and-place, friction 0.64, 0.10 kg, success.
4. Cluttered pick, friction 0.39, 0.82 kg, failed by collision.
5. Bin placement, friction 0.39, 0.26 kg, failed by collision.

Ranks 1, 2 and 4 are within the requested ranges. Rank 3 is outside on both friction and mass, and rank 5 on mass. A soft boost is only a preference, and after fusion with text and video similarity, cases far from the conditions can still rank high. When matching the numbers matters most, it is safer to give the ranges explicitly as exact filters.

### 6.6 A robot recalls its own past

Finally, a robot using search itself. The seed is the interval from Section 3.5 where the Franka Panda dropped an ellipsoid (the `RECOVERY` phase), queried with the `device_recall` preset. No words are used.

**Query 1: similar past cases (same robot, same task).** Ten results came back in 52 ms. The top 5:

1. A 0.14 kg rubber ellipsoid. Drop. Contact end, grasp lost, drop, slip.
2. A 0.13 kg rubber ellipsoid. Drop. Contact end, grasp lost, drop.
3. A 0.14 kg rubber ellipsoid. Slip. Grasp acquired.
4. A 0.14 kg rubber sphere. Slip. No events.
5. A 0.15 kg rubber ellipsoid. Drop. Contact end, grasp lost, drop, slip.

At the top are cases where the same robot lost its grasp and dropped the object in the same way. The robot learns that "this is not the first time; I have dropped it like this before".

**Query 2: successes under the same conditions** (`outcome=opposite`, with robot, task and object shape fixed). The answer was **zero results**. The catalog confirms it: the Franka Panda handled an ellipsoid in lift-and-hold under disturbance in 79 episodes and succeeded in none. The answer is "there is no success yet with this robot holding this object". Search does not relax the conditions on its own; it returns the empty result as it is.

**Query 3: what about another robot?** (task and object fixed, robot varied):

1. UR5e, a 0.06 kg wooden ellipsoid. Drop.
2. UR5e, a 0.06 kg wooden ellipsoid. Success.
3. UR5e, a 0.14 kg rubber ellipsoid. Success.
4. UR5e, a 0.14 kg rubber ellipsoid. Slip.

The UR5e has successful cases of holding the same ellipsoid. In the catalog, the UR5e succeeded in 46 of 77 episodes (60%) with ellipsoids in the same task.

Putting the three queries together, the robot or its operators can reason like this:

1. "The same kind of drop happened before" → probably a structural problem, not a one-off.
2. "This robot has never succeeded here" → small control tweaks may not solve it; ask a human.
3. "Another robot succeeds" → the gripper shape or the grasp strategy is likely the key; revise the grasp strategy using the UR5e's successes.

This is a concrete picture of "a robot recalling experience through search", as sketched in Section 1.3.

### 6.7 Earlier examples on bench-medium

Before Phase 6, the examples ran on `bench-medium` (2,000 episodes, two tasks). They show the range of conditions one search box can handle. The top three results of each query are summarized; "channels" tells which recall channels found the result.

**Example A: 「力覚スパイク直後に滑った」 ("slipped right after a force spike"; Japanese, event order).** The plan produced by the router:

```json
{
  "hard_filters": [],
  "soft_boosts": [{"filter": {"field": "sensor_stats.peak_contact_force_n", "gte": 40.0}, "weight": 0.5}],
  "lexical_query": "force spike slip",
  "event_query": {"tokens": ["FORCE_SPIKE_Z", "TANGENTIAL_SLIP"], "max_gap": 2, "ordered": true},
  "ranking_profile": "sensor_anomaly_debug"
}
```

From 「直後に」 ("right after"), an **ordered proximity condition** was created: `TANGENTIAL_SLIP` must come within 2 events after `FORCE_SPIKE_Z`. From 「力覚スパイク」 ("force spike"), a soft boost for contact forces of 40 N or more was added.

1. Franka / pick-and-place, 3.42–5.18 s, failed (slip). A 63 N Z-axis spike, then a slip at 0.125 m/s. Channels: `event_phrase`.
2. UR5e / lift under disturbance, 4.00–6.00 s, failed (drop). A 116.6 N spike, then a slip at 1.164 m/s. Channels: `event_phrase`, `param_only`.
3. Franka / lift under disturbance, 6.00–8.00 s, failed (drop). A 73.4 N spike, then a slip at 0.36 m/s. Channels: `event_phrase`.

All three are intervals where "spike, then slip" happens in that order, found across different robots and tasks.

**Example B: 「UR5eが円柱を落とす」 ("a UR5e drops a cylinder"; Japanese, robot and failure mode).** The robot model, the failure mode (drop) and the success flag became exact filters, `OBJECT_DROP` became the event condition, and the text-to-video channels (SigLIP2) contributed. Every top result was a UR5e drop interval, for example one where the grasp is lost and the object falls from 0.12 m with a 73.3 N spike.

**Example C: 「摩擦0.3以下で質量1kg以上の円柱を持ち上げる」 ("lift a cylinder with friction at most 0.3 and mass at least 1 kg"; Japanese, numeric conditions).** The numeric conditions became range filters (`surface_friction ≤ 0.3`, `object_mass_kg ≥ 1.0`) and were respected. But the top object was a **box**, not a cylinder: at that time "cylinder" did not become a filter, and the top three were different intervals of the same episode. Both problems were addressed in Phase 6 (Sections 5.6 and 5.7).

**Example D: "strong disturbance makes the Franka lose its grasp" (English, vague wording).** The only filter was `robot_model = franka_panda`; the rest was found with the text embedding and full-text search. Even with "strong", an expression without numbers, episodes with disturbances of 13 to 15 N that lost the grasp came out on top (the maximum in this corpus is 15 N).

**Example E: similarity search using an interval as the example (`GET /v1/similar/{segment_id}`).** The query can be an interval instead of text. Using a UR5e contact interval (a 133 N spike followed by a slip) as the example, rank 3 was a different episode with nearly the same conditions (0.37 kg, 12.3 N disturbance) where the same pattern happened at nearly the same time, found by the motion embedding. Most of the other top results were nearby intervals of the example's own episode, which is what motivated the "exclude the same episode" option and, later, variation search.

### 6.8 Latency

End-to-end latency was measured on `bench-medium` (44,340 segments) with production settings (top 20, DTW cache prewarmed), using the code and models frozen at the end of Phase 3. This is one valid measurement, taken after checking the machine's load beforehand.

![Latency against targets](en.imgs/fig-latency.png)

*Figure 21: Search latency per profile (p50 and p95) against the targets (red dashed lines).*

- **`scene_discovery`:** p50 68.7 ms, p95 155.1 ms (target < 300 ms). Met.
- **`sensor_anomaly_debug` (with DTW):** p50 68.4 ms, p95 202.4 ms (target < 800 ms). Met.
- **`sim_config_match`:** p50 23.2 ms, p95 58.0 ms (target < 150 ms). Met.
- **`training_data_mining`:** p50 62.5 ms, p95 107.2 ms (no target). For reference.
- **DTW rerank (200 or more candidates, warm):** p95 136.4 ms (target < 250 ms). Met.

For devices, speed matters too. On `bench-diverse` (142,918 segments), the time per search for each use case was:

![Latency per use case](en.imgs/fig-latency-usecase.png)

*Figure 22: p50 and p95 per preset (warm, five repetitions per example). A reference measurement, not used for any gate.*

The variation search a robot would use (`/v1/similar`) took 66 ms at p95, and `device_recall` 106 ms. Even searches that parse words and match against video stayed within 140 ms at p95. That is fast enough to recall past cases between motions. However, this was measured as a server on a MacBook; running on a robot's onboard computer or inside its control cycle has not been tested.

### 6.9 Ranking quality

NDCG@10 per profile in the final Phase 3 evaluation (the `bench-medium` test split):

![Ranking quality per profile](en.imgs/fig-ranking.png)

*Figure 23: NDCG@10 of RRF, the LTR model and the masked twin (Tier 1 test split).*

The differences from RRF (model minus RRF), with 95% cluster-bootstrap confidence intervals, under the revised rules (rev1):

- **`scene_discovery`:** Tier 1 NDCG@10 +0.153 [+0.111, +0.200]; Tier 1 MRR +0.047 [-0.037, +0.128]; Tier 2 NDCG@10 +0.045 [+0.008, +0.083]. Served with RRF (the MRR interval contains 0).
- **`sensor_anomaly_debug`:** Tier 1 NDCG@10 +0.110 [+0.059, +0.160]; Tier 1 MRR +0.125 [+0.046, +0.198]; Tier 2 NDCG@10 +0.000 [-0.052, +0.054]. **Passed and shipped.**
- **`sim_config_match`:** Tier 1 NDCG@10 +0.081 [+0.045, +0.119]; Tier 1 MRR +0.039 [+0.012, +0.073]; Tier 2 NDCG@10 +0.001 [-0.064, +0.066]. Served with RRF (rule relearning detected).
- **`training_data_mining`:** Tier 1 NDCG@10 +0.148 [+0.133, +0.163]; Tier 1 MRR +0.284 [+0.239, +0.331]; Tier 2 NDCG@10 +0.015 [-0.024, +0.060]. Passed and shipped (later rolled back to RRF).

On Tier 1, all four profiles beat RRF. On the independently built Tier 2 labels, however, the differences nearly vanish, and for `sim_config_match` the masked twin could not beat RRF. The numbers make it plain that "judging on Tier 1 alone overestimates the improvement".

Many of the absolute targets were not reached:

- **`scene_discovery` NDCG@10 ≥ 0.80:** 0.493 (the RRF being served). Not met.
- **`sensor_anomaly_debug` MRR ≥ 0.75:** 0.638. Not met.
- **`sensor_anomaly_debug` Recall@50 ≥ 0.90:** 0.303 (theoretical ceiling 0.335). Unreachable on this corpus by construction.
- **`sim_config_match` parameter error ≤ 0.10:** 0.196 (theoretical floor 0.172). Unreachable on this corpus by construction.
- **`training_data_mining` diversity +20%:** +13.3% (+27.5% on `bench-gate`). Depends on the corpus.
- **`training_data_mining` 0% corrupted data:** 0 of 1,982. Met (thanks to the quality filter).

The targets were set in the initial specification, before the evaluation method was settled. Unreachable and unmet targets were recorded as "known deviations" in agreement with the user and kept separate from the gate decisions.

### 6.10 Phase 4, second iteration: a single look

Under the strict rules of Section 5.11, the `sensor_anomaly_debug` candidate was judged exactly once on the newly generated `bench-gate2` (600 episodes, 13,330 segments). The judgment took 22 minutes and included 2,176 gradings by the local LLM (at zero cost).

- **Compared with RRF (Tier 1), NDCG@10:** +0.074 [+0.045, +0.105] (259 queries)
- **Compared with RRF (Tier 1), MRR:** +0.092 [+0.039, +0.146] (201 queries)
- **No regression (Tier 2), NDCG@10 / MRR:** -0.030 / -0.042 (in neither case is the whole interval below 0)
- **Condition Z, compared with the null models:** none of the 99 null models reached the candidate in any of the four comparisons

![Result of condition Z](en.imgs/fig-null-z.png)

*Figure 24: The candidate model compared with the best of 99 null rankers.*

The candidate met every condition and was promoted; `sensor_anomaly_debug` serves this model today. The negative control (a model trained on shuffled labels) correctly failed. The judgment can be replayed from its records, and a replay reproduces the same digest.

### 6.11 Trying scale-out

I also tried the options for growing the scale. All are "optional extensions":

- **[Vespa](https://vespa.ai/) (search engine):** passed the same contract tests. On 7 of 8 channels, the returned IDs and ranks matched the local implementation exactly. BM25 differed because of how document length is quantized, but the fused top 10 agreed 97.1% on average. LightGBM inside Vespa matched Python with a maximum difference of 0.0. On a single node, however, it was slower than the local implementation (p50 44 ms → 160 ms).
- **S3-compatible storage ([SeaweedFS](https://github.com/seaweedfs/seaweedfs)):** DTW results matched exactly. Cold reads were about 10 times slower than local (p50 3.0 s), so a cache is essential.
- **[ClickHouse](https://clickhouse.com/) (log mirror):** a backfill of about 9.9 million rows lost nothing. The median was unaffected, but p99 got worse.
- **[Dagster](https://dagster.io/) (job orchestration):** a job runs each pipeline stage as a subprocess.
- **[MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) (MuJoCo on [JAX](https://github.com/jax-ml/jax)):** on a CPU, it produced the same data format as Pass 1, limited to Franka box scenes. Validation on a GPU was skipped.

"Putting it on a big platform makes it faster" is not always true. At 44,000 segments, the embedded local implementation was both faster and simpler.

---

## 7. How development was run

### 7.1 Phases and gates

Development was split into seven phases (0 to 6), each ending with a measurable pass condition (a gate). As a rule, the next phase did not start until the gate passed. By the user's decision, however, Phase 4 started while the G3 latency measurement was still pending, and Phase 5 started while G4 had failed.

![Timeline of phases and gates](en.imgs/diagram-gantt.png)

*Figure 25: Phases and gates in 2026.*

- **G0:** the environment is set up by `uv sync` alone; type checks, lint and unit tests all pass. Passed (11/28).
- **G1:** generation of 10 or more episodes, monotonic time, video sync, reproducibility, Zarr reads under 10 ms. Passed (11/28).
- **G2:** exact filters, event order, NMS, refusal of mismatched indexes, Japanese and English queries. Passed (11/28).
- **G3:** zero feature skew, quality on Tier 1 and Tier 2, latency of DTW and of each profile. Failed all five looks under the original rules; passed under the revised rules (12/04).
- **G4:** retraining on the logs of simulated users must pass the promotion gate. Failed the first run, passed the second (12/04).
- **G5:** acceptance tests for each scale-out extension. Completed except for a few items (12/01).
- **G6:** a deterministic checklist for scenario diversity and use-case search: coverage of every scenario with a success rate between 10% and 90%, shape precision, result shaping, keep and vary, presets, and an unchanged legacy corpus and index. Passed (12/05).

Phase 6 was deliberately kept lean: "add data, change the index as little as possible, keep development and verification small". That is why only one index field changed (Section 4) and why the gate is a deterministic checklist rather than a new statistical evaluation.

### 7.2 Parallel development with subagents

Development was carried out with [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview), in parallel, by subagents split by role and model:

- **[Claude Sonnet](https://docs.anthropic.com/en/docs/about-claude/models/overview) (work that needs judgment):** design, ADRs, implementation, code review and evaluation
- **Claude Haiku (mechanical work):** running tests, collecting logs, writing documentation from established facts

A coordinator (the orchestrator) decomposes the work and assigns it so that the paths each agent may write never overlap. An agent's "done" was treated as a claim and accepted only after checking the diff and rerunning the tests. Heavy jobs (loading models, rendering) were serialized by a machine-wide lock that lets only one run at a time, so even on a single laptop they never fought over resources. The environment is managed with [uv](https://docs.astral.sh/uv/), and the quality gates use [ruff](https://docs.astral.sh/ruff/) and [pyright](https://github.com/microsoft/pyright) (strict). Before Phase 6, the codebase had about 100,000 lines of source code and about 130,000 lines of test code.

---

## 8. Future work

The proof of concept made both "where search helps" and "what is still missing" concrete.

### 8.1 Validation on real data

All the data was synthetic. Logs from real robots have sensor noise and gaps, calibration drift, and data formats that differ per model. The next step is to bring in real-robot data (for example, public datasets in the LeRobot format) and see how far the canonical representation and the automatic annotation carry over.

### 8.2 Filtering by what happens along the way

As Section 6.5 showed, "succeeded" and "was clean along the way" are different things. Negative and upper-bound conditions on events and physical quantities ("contains no collision", "no force spike") need to be expressible.

### 8.3 Putting search on the robot

The measurements were made on a server on a MacBook. Running on a robot's onboard computer needs a lighter index and a cache of frequently used past cases. It also needs an interface that takes "my current sensor waveform" directly as the query (today the seed is a stored interval). Searching within a robot's control cycle needs even lower latency with limited compute.

### 8.4 Turning results into action

There is no mechanism yet that feeds past cases found by search into policy learning or run-time decisions (retrieval-augmented policies). Automating the reasoning of Section 6.6 is the next big goal.

### 8.5 Growing the ranking with real use

The per-use-case rankings were trained and evaluated with labels derived from physics and with feedback from simulated users. Clicks, saves and exports from real work are needed to check whether results really come in the most useful order. The new use-case presets have not been evaluated statistically yet, and no model was retrained for the new axes.

### 8.6 Label quality

The Tier 2 judge looks only at text and reads the same physical quantities as the Tier 1 rules. Its grading is also lenient: 65.8% of grades were 3 or higher on the 0-to-4 scale. A multimodal judge that also looks at video keyframes, combined with a small amount of human labels, would make the evaluation more independent.

### 8.7 Search quality and unmet targets

- **`scene_discovery` NDCG@10:** 0.49 today (target 0.80). Direction: use video captions (VLM) and improve the video embeddings.
- **`sensor_anomaly_debug` MRR:** 0.40 to 0.64 depending on the evaluation set (target 0.75). Direction: better ways of giving waveform queries and better DTW features.
- **Japanese queries:** words missing from the glossary remain. Direction: add a local LLM to the router and grow the glossary.
- **Diversity gains:** +13% to +28% depending on the corpus. Direction: refine the definition of diversity and tune MMR.

### 8.8 Diversity and correctness of the data

Seven tasks and two robots are still a narrow slice of real work. A third robot, contact-rich tasks such as peg insertion, and fault injection remain future extensions. The data-side limitations of Section 5 (shape sweeps that also move the start pose, pushes that look like grasps) need fixing too.

### 8.9 Permissions, provenance and scale

When both business systems and devices read and write the data, we need ways to manage who may use which data and what was learned from which data. The more search becomes a platform capability, the more this matters. Beyond a million segments, approximate nearest-neighbor search (such as HNSW) and serving from a distributed engine (Vespa) become necessary; the Vespa backend has passed the contract tests but is not wired into the search service yet. Large-scale generation on GPUs (MJX or [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)) is also untested.

---

## 9. Summary

In robotics and physical AI, data accumulates naturally. But if it cannot be searched by what physically happened, it is used neither for improvement nor for learning. Against this "cannot find it" problem, the project showed the following:

- **Building meaning from physics makes data searchable without human labels.** Events, phases, English and Japanese captions and waveform tokens are generated from the simulator's physical quantities and can be searched in natural language.
- **One hybrid search handles very different conditions.** Exact numeric filters, event order, fuzzy meaning, video appearance and waveform similarity all work from one search box, in Japanese or English. At 44,000 segments every profile answered within about 200 ms at p95, and at 143,000 segments every use case within 140 ms.
- **Changing search per use case makes the same data useful for different work.** QA got failures spread across causes, control got intervals whose waveforms match, and curation got one success per episode.
- **Robots can recall experience through search.** From an interval where an object was dropped, similar past cases, successes under the same conditions (including the answer "none") and successes on another robot each came back in about 100 ms.
- **Search is also an entrance to noticing trends.** The success rate differs greatly by robot and object shape, and 23% of twins that differ only in the robot ended differently.

**What I learned:**

- Simple methods (summary-statistics embeddings, exact in-memory vector search, a rule-based router) are strong enough at this scale.
- Per-use-case LTR looks like a big improvement on labels derived from rules. Compared with independently built labels and null models, the real improvement is much smaller.
- Recording every change to the evaluation rules, whether relaxed or tightened, and keeping the failed results lets the results be interpreted correctly later.
- Growing small (adding data rather than changing the index) made it possible to add scenarios and use cases without breaking anything.

**What remains:** validation on real data, filtering by what happens along the way, search on the robot itself, turning results into action, and real users and more independent labels.

When robots working in the field become ordinary, whether their data can be found will decide how fast things improve. I hope the source code and dataset published here are useful material for thinking about search over robotics data.

---

## 10. Source code and dataset

**Source code:** https://github.com/shibuiwilliam/robotics-semantics-search (Apache License 2.0). The robot models come from MuJoCo Menagerie, referenced as a git submodule; follow the license notice of each model.

What is in the repository:

- **`src/robosearch/`:** the system itself, split into the layers `sim/` (data generation), `storage/`, `pipeline/` (annotation), `index/`, `search/`, `ltr/` and `api/` (including the web UI).
- **`configs/`:** simulation conditions, benchmark corpora, scenarios, use-case presets, search parameters, the English-Japanese glossary and the model settings.
- **`tests/`:** unit tests, simulation smoke tests, search-backend contract tests and ranking evaluation.
- **`docs/`:** measurements (`benchmarks.md`), design decisions (21 ADRs), the specification and the results of each phase.
- **`CLAUDE.md`:** the development specification, which doubles as the instructions for Claude Code.
- **`.claude/agents/`:** the definitions of the 13 subagents introduced in Section 7.2.
- **`blog/`:** this article and the Japanese originals.

It targets macOS on Apple Silicon. No GPU, no Docker and no API key are needed:

```bash
git clone --recursive https://github.com/shibuiwilliam/robotics-semantics-search.git
cd robotics-semantics-search
brew install libomp ffmpeg
uv sync --extra ml-local

# build a small corpus with all seven tasks (30 episodes) and search it
uv run python scripts/heavy_lock.py -- uv run robosearch corpus build bench-diverse-tiny
uv run python scripts/heavy_lock.py -- uv run robosearch annotate --run-id bench-diverse-tiny
uv run python scripts/heavy_lock.py -- uv run robosearch index --run-id bench-diverse-tiny --index-name bench-diverse-tiny
uv run robosearch search "failed shelf placements" --index-name bench-diverse-tiny --usecase qa_failure_triage
uv run robosearch serve --index-name bench-diverse-tiny   # http://127.0.0.1:8000/ui/
```

The first index build downloads the embedding models from Hugging Face. See the repository's README for usage and DEVELOPMENT.md for developers.

**Dataset:** https://huggingface.co/datasets/cvusk/robotics-semantic-search (CC BY 4.0; the robot models keep their MuJoCo Menagerie licenses). It contains `bench-small`, `bench-medium`, `bench-gate`, `bench-gate2`, `bench-diverse` and `video-500`: 10,100 episodes, 1,460 rendered, 218,324 segments, about 35 GB. The raw telemetry of one episode can be read with Zarr directly from its zip:

```python
import zarr
from huggingface_hub import hf_hub_download

episode_id, run_id = "01KB3W4WM4MENNV0NSXC5R9615", "bench-diverse"
path = hf_hub_download("cvusk/robotics-semantic-search",
                       f"episodes/{run_id}/{episode_id}.zip", repo_type="dataset")
group = zarr.open_group(zarr.storage.ZipStore(path, mode="r"), mode="r",
                        path=f"{episode_id}/telemetry.zarr")
canonical = group["canonical"][:]   # (T, 16) at 500 Hz
```

---

## 11. Appendix: glossary

- **Episode:** one robot trial (a few seconds to a dozen or so). Includes conditions, outcomes, telemetry and video.
- **Segment:** a piece of an episode cut out in time. The unit of search.
- **Canonical channels:** 16 common physical channels that do not depend on the robot model.
- **Scenario:** a task type, such as stacking or placing on a shelf.
- **Variation family:** a group of episodes that differ in exactly one factor (robot, friction, mass, shape or control style).
- **Use-case preset:** a named bundle of search defaults for a line of work.
- **Variation search:** finding segments like a seed segment while keeping some conditions and varying others.
- **SAX:** Symbolic Aggregate approXimation. A method for turning waveforms into strings.
- **DTW:** Dynamic Time Warping. Measures the distance between two waveforms while allowing time to stretch and shrink. Subsequence DTW looks for a match with a part of a longer sequence.
- **RRF:** Reciprocal Rank Fusion. Fuses several result lists using ranks only.
- **NMS:** Non-Maximum Suppression. Keeps one result out of several that overlap heavily.
- **MMR:** Maximal Marginal Relevance. Selects results considering both relevance and diversity.
- **LTR:** Learning to Rank. Learning the order of search results with machine learning.
- **LambdaMART:** a representative LTR method based on gradient-boosted trees.
- **NDCG@10:** a 0-to-1 measure of how good the order of the top 10 results is.
- **MRR:** the mean of the reciprocal rank of the first correct result.
- **IPW:** Inverse Propensity Weighting. Weights that correct the bias in how likely each display rank is to be seen.
- **ADR:** Architecture Decision Record. A document recording a design decision and its reasons.
- **Null model:** a model trained on shuffled labels, or a ranker that orders at random. Used as the baseline for "meaningless reordering".

---

## 12. References

**This article**

- RoboSearch (source code): https://github.com/shibuiwilliam/robotics-semantics-search
- Dataset: https://huggingface.co/datasets/cvusk/robotics-semantic-search
- The original Japanese article on Qiita, 「ロボティクスデータのセマンティック検索」: https://qiita.com/cvusk/items/0b37f8ab254624bf4a8e

**Simulation and robot models**

- MuJoCo: https://mujoco.org/ (GitHub: https://github.com/google-deepmind/mujoco)
- MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie
- Menagerie Franka Emika Panda: https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda
- Menagerie Universal Robots UR5e: https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e
- Menagerie Robotiq 2F-85: https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotiq_2f85
- MJX: https://mujoco.readthedocs.io/en/stable/mjx.html
- MuJoCo Warp: https://github.com/google-deepmind/mujoco_warp
- GLFW: https://www.glfw.org/
- JAX: https://github.com/jax-ml/jax
- SciPy quasi-Monte Carlo (Sobol sequences): https://docs.scipy.org/doc/scipy/reference/stats.qmc.html

**Data storage and processing**

- Zarr: https://zarr.dev/
- Blosc: https://www.blosc.org/
- Apache Parquet: https://parquet.apache.org/
- DuckDB: https://duckdb.org/ (full-text search extension: https://duckdb.org/docs/stable/core_extensions/full_text_search)
- FFmpeg: https://ffmpeg.org/
- NumPy: https://numpy.org/
- Numba: https://numba.pydata.org/
- LeRobot: https://github.com/huggingface/lerobot
- Hugging Face Datasets: https://huggingface.co/docs/datasets/index

**Search**

- tantivy: https://github.com/quickwit-oss/tantivy (tantivy-py: https://github.com/quickwit-oss/tantivy-py)
- SudachiPy: https://github.com/WorksApplications/SudachiPy
- hnswlib: https://github.com/nmslib/hnswlib
- LanceDB: https://lancedb.com/
- Vespa: https://vespa.ai/

**Embeddings and language models**

- multilingual-e5-base: https://huggingface.co/intfloat/multilingual-e5-base
- multilingual-e5-small: https://huggingface.co/intfloat/multilingual-e5-small
- paraphrase-multilingual-MiniLM-L12-v2: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- SigLIP2 base: https://huggingface.co/google/siglip2-base-patch16-224
- SigLIP base: https://huggingface.co/google/siglip-base-patch16-224
- Chronos-T5 tiny: https://huggingface.co/amazon/chronos-t5-tiny
- Qwen2.5-7B-Instruct (MLX 4-bit): https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit
- Qwen2.5-1.5B-Instruct (MLX 4-bit): https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit
- Qwen2.5-3B-Instruct (MLX 4-bit): https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit
- Qwen2-VL-2B-Instruct (MLX 4-bit): https://huggingface.co/mlx-community/Qwen2-VL-2B-Instruct-4bit
- MLX: https://github.com/ml-explore/mlx
- Hugging Face Transformers: https://huggingface.co/docs/transformers/index
- Sentence Transformers: https://sbert.net/

**Ranking and experiment tracking**

- LightGBM: https://lightgbm.readthedocs.io/
- MLflow: https://mlflow.org/

**Serving and infrastructure**

- FastAPI: https://fastapi.tiangolo.com/
- Pydantic: https://docs.pydantic.dev/
- SeaweedFS: https://github.com/seaweedfs/seaweedfs
- ClickHouse: https://clickhouse.com/
- Dagster: https://dagster.io/
- Playwright (used for the screenshots in this article): https://playwright.dev/

**Development tools**

- Claude Code: https://docs.anthropic.com/en/docs/claude-code/overview
- Claude models (Sonnet and Haiku): https://docs.anthropic.com/en/docs/about-claude/models/overview
- uv: https://docs.astral.sh/uv/
- ruff: https://docs.astral.sh/ruff/
- pyright: https://github.com/microsoft/pyright
- import-linter: https://github.com/seddonym/import-linter

**Papers and articles**

- Reciprocal Rank Fusion (Cormack et al., SIGIR 2009): https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- SAX (Lin et al., "Experiencing SAX", 2007): https://doi.org/10.1007/s10618-007-0064-z (overview page: https://www.cs.ucr.edu/~eamonn/SAX.htm)
- LambdaMART (Burges, "From RankNet to LambdaRank to LambdaMART: An Overview", 2010): https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf
- MMR (Carbonell and Goldstein, SIGIR 1998): https://doi.org/10.1145/290941.291025
- Unbiased Learning to Rank with Biased Feedback (Joachims et al., 2017): https://arxiv.org/abs/1608.04468
- Multilingual E5 technical report: https://arxiv.org/abs/2402.05672
- SigLIP 2: https://arxiv.org/abs/2502.14786
- Chronos: https://arxiv.org/abs/2403.07815
- Qwen2.5 technical report: https://arxiv.org/abs/2412.15115
- RT-2 (a VLA model): https://arxiv.org/abs/2307.15818
- Open X-Embodiment: https://arxiv.org/abs/2310.08864
