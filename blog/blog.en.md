# Semantic Search for Robotics Data

*Building a hybrid search engine over simulated robot episodes (video, 500 Hz telemetry, physics events and simulation parameters) on a single MacBook*

The amount of data handled by robots and physical AI is about to grow very quickly. It is not only camera video. Joint angles and force-sensor readings streaming at 500 Hz, physical events such as "made contact", "slipped" and "dropped", and simulation conditions such as friction and mass are all bundled into a single "episode" and stored.

This article is the record of building **RoboSearch**, a search system that makes such robotics data **searchable by meaning**, from scratch as a proof of concept. Starting from synthetic data generated with [MuJoCo](https://mujoco.org/), it runs multimodal and time-series hybrid search, a Learning to Rank (LTR) model per use case, and retraining from feedback, all on a single MacBook. I describe not only what worked but also the numbers that missed their targets and the places where I stumbled along the way.

The source code is public on GitHub: [shibuiwilliam/robotics-semantics-search](https://github.com/shibuiwilliam/robotics-semantics-search). Section 10 describes what is in the repository and how to run it.

*This is the English version of an article originally written in Japanese. The system accepts both English and Japanese queries, so some examples keep the original Japanese query with an English translation.*

---

## Contents

1. Introduction: why search robotics data?
2. Problem setting
3. Approach: the system as a whole
4. Technology choices
5. Technical challenges, solutions and workarounds
6. In practice: results
7. How development was run
8. Future work
9. Summary
10. Source code
11. Appendix: glossary
12. References

---

## 1. Introduction: why search robotics data?

### 1.1 The growing volume of "physical-world data"

With the progress of VLA (Vision-Language-Action) models and imitation learning, the amount of data used to train robots is growing by orders of magnitude. Besides logs from real robots, large volumes of data synthesized in simulation are now routinely used.

But the more data there is, the bigger the problem of "I cannot find the data I need" becomes. The following searches, for example, are practically impossible with file names and folder structures alone:

- "Cases where the object slipped within 0.3 seconds right after the Z-axis force exceeded 40 N"
- "Scenes, seen from the wrist camera, of trying to grasp a tilted metal cylinder"
- "Stable, successful pick-and-place runs with friction at most 0.3 and mass of at least 1 kg"
- "Episodes from a different robot whose waveforms closely resemble this failed episode"

### 1.2 The world I am assuming

For this project I assumed a world a little ahead of today:

1. **Business systems search robotics data.** In work such as quality assurance, failure analysis and curation of training data, people look for robot data with natural language and conditions.
2. **Devices in the physical world use search themselves.** Before a task or right after a failure, a robot searches for "what happened in similar situations in the past" and uses the results for its decisions and learning.

![A world where both business systems and robots search robotics data](en.imgs/diagram-world.png)

*Figure: The assumed world. Business systems and robots both query a semantic search service over a robotics data lake, and user actions flow back as feedback.*

In such a world, searching robotics data is not "a handy tool researchers use now and then". It becomes a **platform capability** called every day from both business systems and devices.

### 1.3 Goals of this project

The goal was to **actually build and run the search system this world needs, and find out what is possible and what is hard**. Specifically, I tested four questions:

1. Can one search system handle data that mixes video, time series, events and parameters?
2. Can natural-language queries (English and Japanese) correctly retrieve physical conditions and waveform characteristics?
3. When "a good search result" means different things for different use cases, can per-use-case rankings be learned?
4. Can all of the above run reproducibly on a single laptop, without relying on the cloud or GPUs?

This is strictly a **proof of concept**. The data is synthesized with MuJoCo, and no real-robot data is used yet. I come back to this in "Future work".

---

## 2. Problem setting

### 2.1 The nature of robotics data

A single episode (one robot trial lasting from a few seconds to a dozen or so) produces data of very different kinds at the same time. The sizes below were measured:

- **Telemetry:** joint angles `qpos`, velocities `qvel`, control inputs `ctrl`, torques, sensor values and a contact summary. Stored at 500 Hz in [Zarr](https://zarr.dev/) with [Blosc](https://www.blosc.org/) zstd compression. About 2.6 MB per episode.
- **Video:** RGB, depth and segmentation from two cameras. 30 fps H.264 MP4 plus 16-bit Zarr. About 0.48 MB of MP4, 3.7 MB of depth and 0.8 MB of segmentation per episode (rendered episodes only).
- **Physics events:** `CONTACT_START`, `FORCE_SPIKE_Z`, `TANGENTIAL_SLIP`, `OBJECT_DROP` and so on. Timestamped discrete events, from a few to a few dozen per episode.
- **Conditions:** robot model, task, object mass, friction, disturbance, lighting and more. Static parameters, a few dozen fields.
- **Outcomes:** success or failure, failure mode and a stability score. Per episode, a handful of fields.

Here are frames from episodes that were actually generated. The top two rows are a pick-and-place by a [Franka Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) (success). The bottom two rows are a lift under disturbance by a [UR5e](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e) (failed by dropping the object). Each shows the third-person view and the wrist camera.

![Simulation video from two robots and two cameras](en.imgs/fig-frames.png)

*Figure 1: Frames from episodes generated with MuJoCo (from the bench-medium corpus).*

Each video frame comes in three kinds (RGB, depth and segmentation), all aligned to the same instant.

![RGB, depth and segmentation](en.imgs/fig-modalities.png)

*Figure 2: RGB, depth (meters) and segmentation (colored by object ID) at the same instant.*

### 2.2 "A good result" depends on the use case

Even for the same search for "slipped", what should rank at the top depends on who is searching and why:

- Someone training a policy wants **clean and diverse successful examples**.
- A controls engineer wants **unstable failure cases whose waveforms match exactly**.

So I defined four "ranking profiles", one per use case, each with its own targets:

- **`scene_discovery`:** find scenes with natural language or by video. Example query: "a UR5e drops a cylinder". Main signals: text-video similarity and caption matches. Targets: NDCG@10 ≥ 0.80 and p95 latency < 300 ms.
- **`sensor_anomaly_debug`:** analyze force spikes, oscillation and slips. Example query: "slipped right after a force spike". Main signals: waveform matching with DTW and event-sequence matching. Targets: Recall@50 ≥ 0.90, MRR ≥ 0.75 and p95 < 800 ms.
- **`training_data_mining`:** curate training data. Example query: "stable, successful Franka pick-and-place". Main signals: success flag, stability, low noise and diversity. Targets: at least +20% diversity over the unranked list and 0% corrupted data.
- **`sim_config_match`:** match physical conditions or robot setups. Example query: "friction at most 0.3 and mass at least 1 kg". Main signals: parameter distance and kinematic similarity. Targets: parameter error within tolerance and p95 < 150 ms.

### 2.3 A single search method is not enough

The two commonly used approaches each have clear strengths and weaknesses:

- **Nearest-neighbor search over embeddings** is good at fuzzy meaning, such as "a scene of grasping a tilted metal cylinder". It is poor at numeric, ordering and timing conditions, such as "slipped within 0.3 seconds right after exceeding 40 N".
- **Conditional search such as SQL** is good at numeric ranges and exact matches. It is poor at the meaning of natural language, the look of a video and the similarity of waveform shapes.

Searching robotics data needs both at once. On top of that, matching the waveform itself ("intervals similar to this force waveform") cannot be handled directly by either approach.

### 2.4 Constraints

As a proof of concept, I set myself the following constraints:

- **Local first:** both development and execution run on one MacBook (Apple M5 Max, 18 cores, 128 GB of memory). Everything, including the tests, must work with no Docker, no network and no API key.
- **Minimal API use:** cloud LLM APIs are only "allowed" for low-volume, quality-critical tasks, and never for index embeddings. In the end, the project never used an API at all.
- **Reproducibility:** data generation uses fixed seeds, so the same conditions regenerate the same data.
- **Training-serving parity:** every LTR feature must have exactly the same value at serving time and at training time (difference ≤ 1e-6).

---

## 3. Approach: the system as a whole

### 3.1 Overall architecture

The system is split into six layers, and dependencies may only point one way, from the upper layer (L6) down to the lower layer (L1). The L2 modules do not depend on one another either. These rules are enforced mechanically by [import-linter](https://github.com/seddonym/import-linter) contracts and a test.

![The six layers of RoboSearch](en.imgs/diagram-layers.png)

*Figure: The six layers. Arrows show the only allowed direction of imports.*

Data flows along two paths: an offline **write path** and an online **read path**.

![The write path and the read path](en.imgs/diagram-paths.png)

*Figure: The offline write path builds the index; the online read path answers queries.*

The following sections explain each part in turn.

### 3.2 Data generation: two passes

Rendering is far heavier than physics simulation, so generation is split into two stages:

1. **Pass 1 (physics only):** every episode is simulated at 500 Hz without rendering, and the telemetry is saved. This runs in parallel CPU worker processes. Conditions are sampled with a [Sobol sequence from SciPy](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html).
2. **Pass 2 (selective rendering):** about 10% of the episodes are selected and rendered, balancing success against each failure mode and spreading them across the parameter space. The stored state is restored and `mj_forward` is applied before rendering, so the video matches the telemetry exactly.

The robot models are the Franka Panda and the UR5e (with a [Robotiq 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotiq_2f85) gripper) from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Control is done by parameterized scripted controllers that grasp and move with differential IK. No reinforcement learning is involved.

### 3.3 A "canonical" representation that hides the differences between robots

The number and structure of joints differ between robots, so raw joint angles cannot be compared across models. Data from every robot is therefore projected onto **16 common physical channels** and stored:

- **Channels 0–2:** end-effector linear velocity (x/y/z), m/s
- **Channels 3–5:** end-effector angular velocity, rad/s
- **Channels 6–8:** whole-robot center-of-mass velocity, m/s
- **Channel 9:** total normal contact force, N
- **Channel 10:** total tangential friction force, N
- **Channel 11:** maximum slip velocity at the contacts, m/s
- **Channels 12 and 13:** torque load ratio (max and mean), ratio
- **Channel 14:** mechanical power, W
- **Channel 15:** end-effector jerk, m/s³

The figure below is real data from a UR5e lifting a cylinder and dropping it. The background colors show the "phases" (approach, contact, grasp, manipulate, recovery) cut out automatically by the annotation. A force spike of 133 N appears at the contact around 1 second. Just after 4 seconds, at the drop, the force, the friction force and the slip velocity all jump at once.

![Canonical channel time series and phase intervals](en.imgs/fig-telemetry.png)

*Figure 3: Canonical channels of one episode (500 Hz) with the automatically extracted event_phase intervals.*

### 3.4 Annotation without humans

Every search signal is attached **automatically** from the ground truth of the physics simulation. The corpus has no human annotation at all (the evaluation queries were written by hand separately).

1. **Segmentation:** two kinds of segments are cut: a sliding 2-second window shifted by 0.5 seconds, and "phase" intervals delimited by physics events. An episode yields 22.2 segments on average.
2. **Physics events:** thresholds with hysteresis over the contact summary and the canonical channels detect `CONTACT_START`, `FORCE_SPIKE_Z`, `TANGENTIAL_SLIP`, `GRASP_LOSS`, `OBJECT_DROP` and others.
3. **SAX (symbolizing waveforms):** the force, slip, torque and velocity waveforms are normalized, averaged over 16 intervals and turned into the 8 letters `a` to `h`. These are then split into overlapping 3-letter n-grams (for example `abc bcd cde`), so full-text search can roughly match waveform shapes.
4. **Captions:** templates turn the physical quantities into English and Japanese descriptions. Video captions by a VLM are implemented but off by default (Section 4 explains why).

Here is the content of one segment that was actually generated (vectors omitted). The Japanese caption is replaced by its English counterpart, which is also stored:

```json
{
  "segment_id": "01KB3W4XYAFPB5F97YMVW183B9:event_phase:001",
  "segment_type": "event_phase",
  "phase_label": "CONTACT",
  "start_sec": 0.942,
  "end_sec": 1.042,
  "event_sequence_tokens": "CONTACT_START FORCE_SPIKE_Z FORCE_SPIKE_X TANGENTIAL_SLIP",
  "auto_caption_en": "UR5e lift-and-hold with disturbance of a cylinder (0.36 kg) on the table under a 13.2 N disturbance (contact phase). Contact starts, then a vertical (Z) force spike of 133.1 N occurs, then a horizontal (X) force spike of 41.9 N occurs, then the object slips at 0.331 m/s. Peak contact force 133.1 N (mean 25.4 N). Peak slip speed 0.331 m/s. The episode fails due to an object drop.",
  "params": {
    "robot_model": "ur5e_2f85",
    "task_type": "lift_and_hold_with_disturbance",
    "object_mass_kg": 0.357,
    "surface_friction": 0.486,
    "disturbance_force_n": 13.19,
    "task_success": false,
    "failure_mode": "drop",
    "physics_stability_score": 0.952
  },
  "sensor_stats": {
    "peak_contact_force_n": 133.06,
    "mean_contact_force_n": 25.42,
    "peak_slip_velocity_mps": 0.331,
    "max_joint_torque_ratio": 0.270,
    "anomaly_score": 12.58
  }
}
```

A single segment carries every form of data the search can use:

- Text for full-text search (captions, event sequence, SAX tokens)
- Numbers and categories for filtering (`params` and `sensor_stats`)
- Vectors for semantic search (text 768-d, motion 80-d, video 768-d × 2)
- Pointers to the raw data (Zarr and MP4 URIs)

The data model has three tiers:

![The three-tier data model](en.imgs/diagram-datamodel.png)

*Figure: Episodes (Tier 1), segments (Tier 2) and raw streams (Tier 3).*

Only Tier 2 goes into the search index. The raw data (Tier 3) is read only when computing DTW or playing video. The data lake is the source of truth, and the index can always be rebuilt from the lake. The catalog is [Parquet](https://parquet.apache.org/) read through [DuckDB](https://duckdb.org/).

### 3.5 Hybrid search

**The query router.** First, the query is converted into a structured search plan (`ParsedSearchPlan`). Rules and an English-Japanese glossary parse it, and only the parts the rules cannot parse would be handed to an LLM. Based on the Phase 2 comparison, however, it currently runs on rules alone. Section 6.4 shows real examples of the conversion.

**Multi-channel recall and fusion.** Following the plan, the following nine channels are called in parallel, each returning up to 200 results:

- `bm25f`: full-text search over captions, entities and task names (weighted per field)
- `event_phrase`: ordered proximity search over the event sequence
- `sax_ngram`: SAX n-grams of the waveforms
- `ann_text`: nearest neighbors in the text embedding
- `ann_video_wrist` and `ann_video_third`: nearest neighbors from text to video
- `ann_motion_canonical` and `ann_motion_robot`: nearest neighbors in the motion embedding
- `param_only`: parameter proximity

Every channel applies the filters **exactly**. Not a single out-of-range document may be returned.

The channel results are fused into one list with RRF (Reciprocal Rank Fusion), and the top 300 go to the next stage. RRF uses ranks only, so channels whose scores live on different scales can be mixed as they are.

**Reranking waveforms with subsequence DTW.** When the query contains a waveform ("something like this change in force"), the canonical waveforms downsampled to 50 Hz are read from Zarr for 200 to 300 candidates, and the distance is computed with **subsequence DTW** (Subsequence Dynamic Time Warping). Because the start and end positions are free, it can pinpoint "the similar interval" inside a long episode to the second. The computation is JIT-compiled with [Numba](https://numba.pydata.org/), and a Sakoe-Chiba band (15% width) keeps the cost down.

**Post-processing.** When segments from nearly the same time range of the same episode line up at the top, the results become redundant. So **Temporal IoU NMS** is always applied: among segments of the same episode whose time overlap (IoU) exceeds 0.3, only one is kept. For use cases where diversity matters, such as curating training data, MMR additionally thins out similar results.

Here is a measured example of how long each stage of one search takes (the query 「力覚スパイク直後に滑った」, "slipped right after a force spike", run once in a warm state):

- Query parsing (router): 0.3 ms
- Recall (3 channels in parallel): 6.6 ms
- RRF fusion (300 results): 0.4 ms
- Fetching documents: 20.2 ms
- LTR reranking: 5.6 ms
- NMS / MMR: 0.2 ms
- **Total: 33.3 ms**

Of the 300 fused results, 290 were suppressed by NMS and the top 10 were shown. Most of the time goes into fetching the documents (hydration).

### 3.6 Learning to Rank per use case

RRF fuses with "the same weight for every channel", so it cannot reflect what each use case prefers. So I trained one [LightGBM](https://lightgbm.readthedocs.io/) LambdaMART model per profile to reorder the RRF results.

The **36 features** fall into these groups:

- **Full-text and symbolic:** BM25 of captions; Jaccard coefficient, edit distance and order match of the event sequence
- **Embeddings:** cosine similarities between text and captions, text and video, and motion and motion
- **Waveforms:** subsequence DTW distance, peak cross-correlation of force, duration ratio
- **Parameters:** differences in mass and friction; whether the robot model, control mode and task match
- **Data quality:** success flag, stability, SNR, anomaly score, torque saturation ratio, entropy
- **Other:** RRF score, number of channels that hit, modality presence flags

Features are computed in exactly one place, `ltr/features.py`. The values computed at search time are written to a feature log as they are, and training reads that log, so **the features can never drift between training and serving, by construction**. When I recomputed the recorded features and compared them (several checks over hundreds to thousands of rows), the maximum difference was 0.0 every time.

**Labels come in three tiers:**

![The three tiers of labels](en.imgs/diagram-labels.png)

*Figure: Tier 1 physics labels and Tier 3 user behavior train the models; Tier 2 judge labels are used for a separate evaluation.*

What I paid particular attention to here was **label leakage**. Tier 1 labels are derived from the physical ground truth by rules. If the same information is also in the features, the model merely "relearns the labeling rules". Two mechanisms were added to detect this:

- **Evaluate separately on Tier 2:** check that the model is no worse than RRF on LLM-judge labels whose labels and queries were both created independently of Tier 1. The judge reads the same kind of information (physical quantities and events) as the Tier 1 rules, though, so this is not a fully independent evaluation.
- **Compare against a masked twin:** a "masked" model with the features closest to the labeling rules removed is trained alongside, and it must also beat RRF. If it does not, the result is classified as rule relearning (`rule_relearning`) and the model is not shipped.

### 3.7 Feedback and retraining

When a user plays, bookmarks or exports a result in the web UI, the action is recorded as feedback and joined by `query_id` with the log of what was displayed (the impressions). The bias in how likely each display rank is to be seen is corrected with **IPW** (inverse propensity weighting) before the data is used for retraining.

![The feedback and retraining loop](en.imgs/diagram-feedback.png)

*Figure: Feedback is joined with impressions, reweighted with IPW and used to train a candidate, which must pass the promotion gate.*

A new model is judged a fixed number of times (in the end, exactly once) on a **fresh evaluation set** never used for training, and it is promoted only when it satisfies the rules. Section 5.6 describes in detail how this judgment process was revised over time.

---

## 4. Technology choices

Here are the main components that were chosen and why. Parts that drive the results, such as models and the search engine, were decided after small comparison experiments (bake-offs) or technical spikes. The decisions were recorded as 20 ADRs (Architecture Decision Records). Items marked "fixed in the spec" were decided at the specification stage without a comparison experiment.

- **Physics simulator: MuJoCo 4.0 + Menagerie** (fixed in the spec). Runs on macOS as is, handles contact physics, and comes with ready-made robot model assets.
- **Raw data format: Zarr v3 (Blosc zstd) + H.264 MP4 (libx264 from [FFmpeg](https://ffmpeg.org/))** (fixed in the spec). Partial reads per chunk, and the data moves to `s3://` unchanged.
- **Catalog: DuckDB + Parquet** (fixed in the spec). No server needed, and Parquet doubles as an export format.
- **Full-text search: [tantivy](https://github.com/quickwit-oss/tantivy) (through [tantivy-py](https://github.com/quickwit-oss/tantivy-py))**, compared with [DuckDB FTS](https://duckdb.org/docs/stable/core_extensions/full_text_search) and [LanceDB](https://lancedb.com/) (desk review only). It runs embedded and combines per-field BM25 with exact filtering.
- **Vector search: exact in-memory inner products ([NumPy](https://numpy.org/), stored as float16)**, compared with [hnswlib](https://github.com/nmslib/hnswlib) (not measured). 4.8 ms for 200,000 vectors of 256 dimensions and 28.4 ms even for 1 million. At this scale approximate search is unnecessary, and the exact results double as ground truth for approximate search.
- **Text embedding: [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) (768-d)**, compared with [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), [e5-small](https://huggingface.co/intfloat/multilingual-e5-small) and the [English-only MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). In quality it was **a statistical tie** with multilingual MiniLM. The decision came down to handling up to 512 tokens (MiniLM truncates 7.6% of the Japanese captions) and having separate query and document prefixes.
- **Video embedding: [SigLIP2 base](https://huggingface.co/google/siglip2-base-patch16-224)**, compared with [SigLIP (v1)](https://huggingface.co/google/siglip-base-patch16-224). Quality was about the same; its multilingual tokenizer with a 256k vocabulary gives a path to handle Japanese queries directly.
- **Time-series embedding: weight-free summary statistics** (16 channels × mean, standard deviation, min, max and slope = 80 dimensions), compared with contrastively trained 1D-CNN / Transformer encoders and [Chronos-T5 tiny](https://huggingface.co/amazon/chronos-t5-tiny). It did not lose to the trained models and needs neither training nor a GPU (details below).
- **Japanese tokenization: [SudachiPy](https://github.com/WorksApplications/SudachiPy)** (fixed in the spec). It gives normalized forms and is robust to spelling variants. Text is tokenized before it is passed to tantivy.
- **Query router: rules and an English-Japanese glossary only**, compared with local LLMs (4-bit [Qwen2.5 1.5B](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit) and [3B](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit)). On 119 hard queries the rules parsed 60 correctly. Adding an LLM as a helper brought no significant overall improvement, so it remains an extension point.
- **Captions: templates (English and Japanese), plus an optional VLM that is off by default**, compared with running a VLM on every segment. Templates never contradict the physical quantities. The VLM ([Qwen2-VL-2B 4-bit](https://huggingface.co/mlx-community/Qwen2-VL-2B-Instruct-4bit)) only works on rendered segments, and whether to turn it on permanently is still undecided.
- **Tier 2 judge: [Qwen2.5-7B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit) (run with [MLX](https://github.com/ml-explore/mlx))**, compared across several prompt designs. It graded 4,356 pairs with zero failures and zero API cost (about 0.6 seconds per pair).
- **Ranking: LightGBM LambdaMART** (fixed in the spec). Trains on small data, is fast enough on a CPU, and can also run inside [Vespa](https://vespa.ai/) unchanged.
- **API and UI: [FastAPI](https://fastapi.tiangolo.com/) and plain HTML/JavaScript** (fixed in the spec). Few dependencies, and the UI and the API are served from the same process.
- **Experiment tracking: [MLflow](https://mlflow.org/) with a local file store** (fixed in the spec). No server needed.

### The time-series embedding that was better left untrained

The biggest surprise among the choices was the time-series embedding. At first I planned to use a 1D-CNN or Transformer trained contrastively on synthetic data, or a time-series foundation model (Chronos). When I compared them, however, an 80-dimensional vector made simply by lining up the mean, standard deviation, min, max and slope of each of the 16 channels did not lose to the trained models. With the same robot, the summary statistics were significantly better (difference to the CNN -0.043, 95% CI [-0.060, -0.027]), and across robot models they were about the same. Note, though, that the ground truth of this evaluation is built from event detectors that read the same channels, which may have favored the summary statistics.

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

**Challenge:** mapping 500 Hz telemetry to 30 fps video by multiplying indices risks drifting through floating-point rounding, because the sync criterion of "within 1 ms" is exactly half a step (1 ms) and sits right on the boundary. During implementation I also found a bug where every render failed: Pass 1 recorded states **after** `mj_step`, so there was no step corresponding to the frame at time 0.

**Solution:** Pass 1 was fixed to also store the state at time 0. Then, for each frame, the nearest step in the simulation time `data.time` is chosen and its time is stored as `frame_timestamps_sec` exactly. The tests check two things: that each frame timestamp is one of the stored time values, and that it is within half a step of the ideal time.

### 5.3 Read speed for DTW

**Challenge:** with 2-second windows shifted by 0.5 seconds, a window crosses the boundary of the 2-second chunks of the 500 Hz arrays, so up to two chunks must be read per window. And reading 200 candidate episodes from Zarr for every DTW rerank took 577 to 956 ms per rerank (the target is 250 ms).

**Solution:**

- A separate **50 Hz canonical array** (`canonical_50hz`), averaged over every 10 steps, is stored just for DTW. A 2-second window read now has a median of 0.98 ms.
- A **prewarm** step loads the 50 Hz waveforms of the indexed episodes into memory when the server starts. With it, DTW over 200 or more candidates stays at p95 136 ms when warm (270 ms when cold).

### 5.4 Correctly searching for "slipped right after"

**Challenge:** at first I tried to implement ordered event search with the phrase proximity search (slop) of the full-text engine. But tantivy's slop counts "total movement", so swapping two words is also accepted as a distance of 2. `near(A, B, 2)` also matched `B A`, and a test on 200,000 segments produced **more than 800,000 false hits** for 152 two-word queries.

**Solution:** I switched to holding the event sequences in memory as a fixed-width `uint8` matrix per segment and computing "the minimum gap while preserving order" for the candidates with vectorized dynamic programming. It differs from a brute-force reference implementation on none of 300 queries. The full-text engine is now used only to find segments that contain the event words.

The same spike also uncovered a problem with English stemming: it turned `ur5e` into `ur5` and `cylinder` into `cylind`. Since that makes model numbers indistinguishable, stemming is turned off.

### 5.5 Japanese queries

**Challenge:** the canonical captions are in English. The challenge was how to get Japanese queries to reach English data.

**Solution:** three paths are combined:

1. A multilingual embedding model (e5) puts Japanese queries and English captions in the same space.
2. An English-Japanese glossary expands query terms into English (for example, 「落とす」 "drop" becomes `drop` and `OBJECT_DROP`).
3. Japanese captions are also generated from templates, tokenized with SudachiPy and indexed.

Some problems remain, though. For the query 「安定して成功したFrankaのピック＆プレース」 ("stable, successful Franka pick-and-place"), the robot model, the task and the success flag were filtered correctly (example 6 in Section 6.4). But the word 「安定」 ("stable") is not in the glossary and stayed in Japanese as a full-text term. In the second iteration I tried several improvements for Japanese queries, but none met the acceptance criteria fixed in advance, so it stays as it is.

### 5.6 Honest evaluation: label leakage and "looking too many times"

Technically, the hardest part was not search itself but **evaluation**.

**Challenge 1: relearning the rules.** Tier 1 labels are derived from physics rules, so a model could score highly just by relearning the rules (Section 3.6).

**Challenge 2: looking at the test set again and again.** In Phase 3 I repeated the cycle of improving the model and evaluating it on the same test split five times. The more often the same data is looked at, the higher the risk of picking a model that only looks good by chance (multiple comparisons). The record of the final evaluation states explicitly that it was "the fifth look".

**Challenge 3: is the improvement actually meaningful?** Beating RRF on fresh data is not an improvement if the margin is one that "meaningless reordering" could also produce.

**What happened and how it was resolved:** to be honest, the rules did not only move in the "stricter" direction.

In Phase 3, under the original rule (all four profiles must beat RRF on both Tier 1 and Tier 2), the test split was judged five times and failed all five times. The rules were then revised by the user's decision (ADR-0012, known as rev1):

- Judge only the profiles that actually ship.
- On Tier 2, check "no regression" instead of "beats RRF".
- Absolute targets that were missed are approved and recorded as "known deviations".

This relaxation came after seeing the results. The record therefore states that a passing result is "a decision that the model may ship", not an unbiased estimate of the size of the improvement.

The Phase 4 promotion gate, on the other hand, was made progressively stricter:

- **Phase 3, Tier 2 and the masked twin:** check that the model does not regress on Tier 2, whose labels and queries are separate from Tier 1, and that the masked twin also beats RRF.
- **Phase 4 (first run), a fresh evaluation set:** a new 600-episode set, `bench-gate`, never used for training, with at most three looks per set.
- **Phase 4 (second run), one look plus condition Z:** a single look on another new set, `bench-gate2`. In addition, the model must beat every one of the "null models": 99 models trained on shuffled labels and 99 random rankers.
- **Phase 4 (both runs), a negative control:** check that a model trained on shuffled labels correctly fails the gate.

The first Phase 4 run **failed (G4 FAIL)**. The masked twin of the `training_data_mining` candidate fell clearly below RRF on MRR (95% CI [-0.127, -0.043]) and was classified as rule relearning. And the two models that were already shipping did not meet the conditions on fresh data either, so they were rolled back to RRF.

Based on this, the second run narrowed the plan:

- Decide G4 on `sensor_anomaly_debug` only.
- Serve `training_data_mining` with a quality filter (successful and stability ≥ 0.8) plus RRF.
- Fix the candidate model and freeze the code before generating the fresh data, then judge.

Section 6.7 shows the outcome.

### 5.7 The limits of simulated feedback

**Challenge:** there are no real users, so feedback came from "simulated users". Of 2,400 planned sessions, 2,360 recorded 4,580 events, and all of them could be joined with the impression logs. The position-bias parameter η was also estimated correctly: 1.032 (standard error 0.017) against a true value of 1.0.

However, the simulated users' clicks are derived from the Tier 1 labeling rules, so they share a generator with the Tier 1 data used for evaluation.

**How it is treated:** the record states that this is evidence that "the feedback plumbing works correctly", not that "relevance actually improved". Confirming it with feedback from real users is future work.

---

## 6. In practice: results

### 6.1 Benchmark corpora

Every corpus can be regenerated deterministically from its config file and seed:

- **`bench-tiny`:** 20 episodes (2 rendered). Unit and smoke tests. Built in 15.5 s.
- **`bench-small`:** 200 episodes (20 rendered). Integration tests. Built in 64.6 s.
- **`bench-medium`:** 2,000 episodes (200 rendered). Ranking evaluation, latency and LTR training. Built in 670 s.
- **`bench-gate` and `bench-gate2`:** 600 episodes each (60 rendered each). Fresh evaluation sets never used for training. `bench-gate2` took 327 s from generation to indexing.

`bench-medium` contains 500 episodes for each of 2 robots × 2 tasks. The conditions are sampled with a Sobol sequence, and the outcomes and the parameter distribution look like this:

![Composition of the corpus](en.imgs/fig-corpus.png)

*Figure 4: Outcomes in bench-medium, and the distribution of surface friction × object mass (colored by failure mode).*

### 6.2 Generation and indexing throughput

- **Pass 1 (physics only):** about 43,600 episodes per hour (16 workers)
- **Pass 2 (rendering):** about 209 frames per second (8 workers, both cameras counted)
- **Annotation:** 98 seconds for 2,000 episodes (44,340 segments)
- **Index build:** 498 seconds for 2,000 episodes (89 segments per second, peak memory 1.76 GB)
- **Index size:** 193 MB (about 4.4 KB per segment)
- **Data lake size:** about 3.1 GB per 1,000 episodes (with 10% rendered)
- **Reading a 2-second Zarr window:** median 3.3 ms (0.98 ms from the 50 Hz array)

The index is very small compared with the data lake: about 0.1 GB per 1,000 episodes. Even at 20,000 episodes, the scale assumed for everyday local use, the estimate is about 63 GB for the lake and about 2 GB for the index.

### 6.3 Searching in the web UI

This is search in the web UI (a single page served by FastAPI). When you enter a query, the profile and model chosen by the router and the parsed event condition are shown. Each result lists English and Japanese captions, the event sequence, the conditions and the main physical quantities.

![Search results for a Japanese event query](en.imgs/ui-search-ja-event.png)

*Figure 5: Results for 「力覚スパイク直後に滑った」 ("slipped right after a force spike"). They are reordered by the LTR model of the `sensor_anomaly_debug` profile, and the segments found by the event condition `FORCE_SPIKE_Z then TANGENTIAL_SLIP` are listed.*

Pressing a result's "Telemetry" button shows the force, slip velocity, torque load ratio and end-effector velocity of that segment as 50 Hz waveforms.

![The telemetry viewer](en.imgs/ui-telemetry-viewer.png)

*Figure 6: Telemetry of the top segment (3.42 to 5.18 s). Toward the end of the interval, the contact force and the slip velocity rise at the same time.*

For rendered episodes, the video of the matching interval can be played from either the wrist camera or the third-person view. Video and telemetry are aligned by the same `data.time`.

![Video playback](en.imgs/ui-scene-video.png)

*Figure 7: Results for 「UR5eが円柱を落とす」 ("a UR5e drops a cylinder"). The robot model, the failure mode and the success flag are applied as exact conditions, and intervals hit by several channels (video `ann_video_*`, full text `bm25f` and events `event_phrase`) rank at the top.*

Results you like can be downloaded directly as a training dataset in Parquet, HDF5 or a [LeRobot](https://github.com/huggingface/lerobot) v3.0-style format (loading it in LeRobot itself has not been verified yet).

### 6.4 Example queries and results

Here are real searches against `bench-medium` (2,000 episodes, 44,340 segments). All are outputs obtained from the API (`POST /v1/search`) while writing this article. The top three results of each query are shown. Captions are long, so only the key points are given. "Channels" tells which recall channels found the result.

**Example 1: 「力覚スパイク直後に滑った」 ("slipped right after a force spike"; Japanese, event order)**

The search plan produced by the router:

```json
{
  "hard_filters": [],
  "soft_boosts": [{"filter": {"field": "sensor_stats.peak_contact_force_n", "gte": 40.0}, "weight": 0.5}],
  "lexical_query": "force spike slip",
  "event_query": {"tokens": ["FORCE_SPIKE_Z", "TANGENTIAL_SLIP"], "max_gap": 2, "ordered": true},
  "ranking_profile": "sensor_anomaly_debug"
}
```

From the word 「直後に」 ("right after"), an **ordered proximity condition** was created: `TANGENTIAL_SLIP` must come within 2 events after `FORCE_SPIKE_Z`. From 「力覚スパイク」 ("force spike"), a soft boost for contact forces of 40 N or more was added as well.

1. Franka / pick-and-place, 3.42–5.18 s, failed (slip). A 63 N Z-axis spike, then a slip at 0.125 m/s. Channels: `event_phrase`.
2. UR5e / lift under disturbance, 4.00–6.00 s, failed (drop). A 116.6 N Z-axis spike, then a slip at 1.164 m/s. Channels: `event_phrase`, `param_only`.
3. Franka / lift under disturbance, 6.00–8.00 s, failed (drop). A 73.4 N Z-axis spike, then a slip at 0.36 m/s. Channels: `event_phrase`.

All three are intervals where the events happen in the order "spike, then slip", found across different robots and tasks. The `sensor_anomaly_debug` LTR model was used for the ordering.

**Example 2: 「UR5eが円柱を落とす」 ("a UR5e drops a cylinder"; Japanese, robot and failure mode)**

```json
{
  "hard_filters": [
    {"field": "params.robot_model", "eq": "ur5e_2f85"},
    {"field": "params.failure_mode", "eq": "drop"},
    {"field": "params.task_success", "eq": false}
  ],
  "lexical_query": "drop cylinder",
  "event_query": {"tokens": ["OBJECT_DROP"], "max_gap": 0, "ordered": true},
  "vector_queries": [
    {"key": "text_to_text_emb", "embed_text": "UR5eが円柱を落とす (drop cylinder)"},
    {"key": "text_to_video_wrist", "embed_text": "drop cylinder"},
    {"key": "text_to_video_third", "embed_text": "drop cylinder"}
  ],
  "ranking_profile": "scene_discovery"
}
```

1. UR5e / lift under disturbance, 8.17–9.62 s, failed (drop). The grasp is lost and the object falls from 0.12 m with a 73.3 N spike. Channels: both video channels, `bm25f`, `event_phrase`.
2. UR5e / lift under disturbance, 5.19–11.11 s, failed (drop). The grasp is lost and the object falls from 0.07 m. Channels: both video channels, `bm25f`, `event_phrase`.
3. UR5e / lift under disturbance, 6.50–8.50 s, failed (drop). A slip at 1.02 m/s, then the grasp is lost and the object falls. Channels: third-person video, `bm25f`, `event_phrase`.

The robot model and the failure mode become **exact filters**, and every top result is a UR5e drop interval. The text-to-video channels (SigLIP2) also contribute.

**Example 3: 「摩擦0.3以下で質量1kg以上の円柱を持ち上げる」 ("lift a cylinder with friction at most 0.3 and mass at least 1 kg"; Japanese, numeric conditions)**

```json
{
  "hard_filters": [
    {"field": "params.surface_friction", "lte": 0.3},
    {"field": "params.object_mass_kg", "gte": 1.0}
  ],
  "lexical_query": "cylinder lift low friction heavy",
  "ranking_profile": "scene_discovery"
}
```

1. Franka / lift under disturbance, 3.00–5.00 s, mass 1.24 kg, friction 0.26. A 1.24 kg **box**, low surface friction, failed by slipping. Channels: text, both video channels, `bm25f`.
2. The same episode, 0.00–2.00 s. Contact starts and the grasp is established. Same channels.
3. The same episode, 6.00–8.00 s. No events. Same channels.

The Japanese numeric conditions became range filters directly, and they are respected. On the other hand, the top object was a "box", not a "cylinder": "cylinder" did not become a filter and only served as a hint for full-text and vector search. Also, the top three are different intervals of the same episode; they do not overlap in time, so NMS does not suppress them. I include this as an example with room for improvement.

**Example 4: "gripper collides with the table" (English, collision)**

The router made `failure_mode = collision` and `task_success = false` filters and `COLLISION_UNEXPECTED` the event condition.

1. Franka / lift under disturbance, 2.10–2.19 s, failed (collision). An unexpected 82 N collision, peak contact force 254.3 N. Channels: third-person video, `bm25f`, `event_phrase`.
2. UR5e / pick-and-place, 0.97–1.07 s, failed (collision). A 46.7 N collision, then a 94.5 N spike and a slip. Channels: both video channels, `event_phrase`.
3. UR5e / lift under disturbance, 1.00–3.00 s, failed (collision). A 117.7 N collision, then several spikes and torque saturation. Channels: both video channels, `event_phrase`.

English queries work the same way. Short phase intervals of about 0.1 seconds containing the moment of collision are found precisely.

**Example 5: "strong disturbance makes the Franka lose its grasp" (English, vague wording)**

The only filter is `robot_model = franka_panda`; the rest is found with the text embedding and full-text search.

1. Franka / lift under disturbance, 5.56–9.22 s, failed (drop). Disturbance 14.4 N, the grasp is lost and the object falls. Channels: `ann_text`, `bm25f`.
2. Franka / lift under disturbance, 1.59–1.86 s, failed (collision). Disturbance 13.4 N, a slip at 0.967 m/s right after grasping. Channels: `ann_text`, `bm25f`.
3. Franka / lift under disturbance, 4.83–11.47 s, failed (drop). Disturbance 14.8 N, the grasp is lost and the object falls. Channels: `ann_text`, `bm25f`.

Even with "strong disturbance", an expression without numbers, episodes with large disturbances of 13 to 15 N that lost the grasp come out on top (the maximum disturbance in this corpus is 15 N).

**Example 6: 「安定して成功したFrankaのピック＆プレース」 ("stable, successful Franka pick-and-place"; with `training_data_mining`)**

The router made the robot model, the task and `task_success = true` filters. The profile's default filter `physics_stability_score ≥ 0.8` is added too, and MMR is applied for diversity.

1. Franka / pick-and-place, 3.33–4.88 s, a 0.05 kg box, friction 1.07. Manipulation phase, no events, success. Channels: `ann_text`.
2. Franka / pick-and-place, 3.09–4.31 s, a 0.14 kg cylinder, friction 0.32. Manipulation phase, no events, success. Channels: `ann_text`.
3. Franka / pick-and-place, 4.44–11.89 s, a 1.23 kg box, friction 1.46. An unexpected collision and a 286 N spike, but the episode ultimately succeeds. Channels: `ann_text`.

The top two are "clean successes" with different object shapes and friction. The third succeeded but contains a collision, which shows that the success flag and the stability score alone cannot guarantee quality at the interval level. As mentioned in Section 5.5, the word 「安定」 ("stable") was not parsed, and the full-text channel found nothing.

**Example 7: 「UR5e 質量0.5kg 摩擦0.8」 ("UR5e, mass 0.5 kg, friction 0.8"; with `sim_config_match`)**

Ranks 1 to 3 are three phases of the same UR5e episode (lift under disturbance, 0.00–1.63 s) with mass 0.47 kg and friction 0.87, all found by `param_only`.

The episode closest to the specified conditions (0.5 kg, 0.8) was found. The response time was 23.9 ms; parameter-only search is very fast.

**Example 8: similarity search using an interval as the example (`GET /v1/similar/{segment_id}`)**

The query can also be **an interval itself** instead of text. Using the UR5e contact interval from Section 3.4 (a 133 N spike followed by a slip) as the example, I searched for similar intervals:

1. The same episode as the example, 1.04–1.15 s. The grasp phase right after. Channels: motion, both video channels, parameters.
2. The same episode as the example, 0.00–2.00 s. The sliding window over the same time range. Channels: both video channels, parameters.
3. **A different episode**, 1.04–1.13 s. A 0.37 kg cylinder, a 115.9 N Z-axis spike, then a slip at 0.341 m/s. Channels: motion, text, parameters.

At rank 3 comes a different episode with nearly the same conditions (0.37 kg, 12.3 N disturbance) where the same pattern (spike, then slip) happened at nearly the same time. This is an example of the motion embedding capturing waveform similarity. Still, most of the top results are nearby intervals of the example's own episode, which makes me want an "exclude the same episode" option.

These examples confirm that conditions of very different natures (filters, event order, meaning, waveforms and parameters) can all be handled from one search box. At the same time, they make concrete what to improve, such as conditions on object shape and duplicates from the same episode.

### 6.5 Latency

End-to-end latency was measured on `bench-medium` with 2,000 episodes and 44,340 segments. The settings match production (top 20 results, DTW cache prewarmed), but the code and models were frozen at the end of Phase 3. LTR reordering was used for `sensor_anomaly_debug` (the Phase 3 model) and `training_data_mining`; the other two were measured on the RRF path. `training_data_mining` is now served with RRF, so its number is for reference. This is one valid measurement, taken after checking the machine's load beforehand.

![Latency against targets](en.imgs/fig-latency.png)

*Figure 8: Search latency per profile (p50 and p95) against the targets (red dashed lines).*

- **`scene_discovery`:** 265 queries / 530 measurements, p50 68.7 ms, p95 155.1 ms (target < 300 ms). Met.
- **`sensor_anomaly_debug` (with DTW):** 289 / 578, p50 68.4 ms, p95 202.4 ms (target < 800 ms). Met.
- **`sim_config_match`:** 215 / 430, p50 23.2 ms, p95 58.0 ms (target < 150 ms). Met.
- **`training_data_mining`:** 224 / 448, p50 62.5 ms, p95 107.2 ms (no target). For reference.
- **DTW rerank (200 or more candidates, warm):** 292 measurements, p95 136.4 ms (target < 250 ms). Met.

Every profile met its latency target with room to spare.

### 6.6 Ranking quality

NDCG@10 per profile in the final Phase 3 evaluation (the `bench-medium` test split):

![Ranking quality per profile](en.imgs/fig-ranking.png)

*Figure 9: NDCG@10 of RRF, the LTR model and the masked twin (Tier 1 test split).*

The differences from RRF (model minus RRF) with 95% cluster-bootstrap confidence intervals are below. The verdicts follow the revised rules (rev1) explained in Section 5.6.

- **`scene_discovery`:** Tier 1 NDCG@10 +0.153 [+0.111, +0.200]; Tier 1 MRR +0.047 [-0.037, +0.128]; Tier 2 NDCG@10 +0.045 [+0.008, +0.083]. Served with RRF (the MRR interval contains 0).
- **`sensor_anomaly_debug`:** Tier 1 NDCG@10 +0.110 [+0.059, +0.160]; Tier 1 MRR +0.125 [+0.046, +0.198]; Tier 2 NDCG@10 +0.000 [-0.052, +0.054]. **Passed and shipped.**
- **`sim_config_match`:** Tier 1 NDCG@10 +0.081 [+0.045, +0.119]; Tier 1 MRR +0.039 [+0.012, +0.073]; Tier 2 NDCG@10 +0.001 [-0.064, +0.066]. Served with RRF (rule relearning detected).
- **`training_data_mining`:** Tier 1 NDCG@10 +0.148 [+0.133, +0.163]; Tier 1 MRR +0.284 [+0.239, +0.331]; Tier 2 NDCG@10 +0.015 [-0.024, +0.060]. Passed and shipped (later rolled back to RRF).

On Tier 1, all four profiles beat RRF. On the independently built Tier 2 labels, however, the differences nearly vanish. And for `sim_config_match`, the masked twin could not beat RRF, which detected rule relearning. The numbers make it plain that "judging on Tier 1 alone overestimates the improvement".

Many of the absolute per-use-case targets were not reached:

- **`scene_discovery` NDCG@10 ≥ 0.80:** 0.493 (the RRF being served). Not met.
- **`sensor_anomaly_debug` MRR ≥ 0.75:** 0.638. Not met.
- **`sensor_anomaly_debug` Recall@50 ≥ 0.90:** 0.303 (theoretical ceiling 0.335). Unreachable on this corpus by construction.
- **`sim_config_match` parameter error ≤ 0.10:** 0.196 (the RRF being served; theoretical floor 0.172). Unreachable on this corpus by construction.
- **`training_data_mining` diversity +20%:** +13.3% (+27.5% on `bench-gate`). The result depended on the corpus.
- **`training_data_mining` 0% corrupted data:** 0 of 1,982. Met (thanks to the quality filter).

The targets were set in the initial specification, before the evaluation method was settled. Unreachable and unmet targets were recorded as "known deviations" in agreement with the user and are kept separate from the gate decisions.

### 6.7 Phase 4, second iteration: a single look

Under the strict rules explained in Section 5.6, the `sensor_anomaly_debug` candidate was judged exactly once on the newly generated `bench-gate2` (600 episodes, 13,330 segments). The judgment took 22 minutes and involved 2,176 gradings by the local LLM (at zero cost).

- **A, compared with RRF (Tier 1), NDCG@10:** +0.074 [+0.045, +0.105] (259 queries)
- **A, compared with RRF (Tier 1), MRR:** +0.092 [+0.039, +0.146] (201 queries)
- **A, no regression (Tier 2), NDCG@10 / MRR:** -0.030 / -0.042 (in neither case is the whole interval below 0)
- **Z, compared with the null models, all four comparisons:** none of the 99 null models reached the candidate

![Result of condition Z](en.imgs/fig-null-z.png)

*Figure 10: The candidate model compared with the best of 99 null rankers.*

The candidate met every condition and was promoted; `sensor_anomaly_debug` serves this model today. The negative control run at the same time (a model trained on shuffled labels) correctly failed. The judgment can be replayed from its records, and I confirmed that a replay reproduces the same digest.

### 6.8 Trying scale-out

Once the local setup worked end to end, I also tried the options for growing the scale. All of them are positioned as "optional extensions":

- **[Vespa](https://vespa.ai/) (search engine):** passed the same contract tests. On 7 of 8 channels, the returned IDs and ranks matched the local implementation exactly. BM25 differed because of how document length is quantized, but the fused top 10 agreed 97.1% on average. LightGBM run inside Vespa matched Python with a maximum difference of 0.0. On a single node, however, it was slower than the local implementation (p50 44 ms → 160 ms).
- **S3-compatible storage ([SeaweedFS](https://github.com/seaweedfs/seaweedfs)):** DTW results matched exactly. Cold reads were about 10 times slower than local (p50 3.0 s), so a cache is essential.
- **[ClickHouse](https://clickhouse.com/) (log mirror):** a backfill of about 9.9 million rows lost nothing. The median was unaffected, but p99 got worse.
- **[Dagster](https://dagster.io/) (job orchestration):** implemented a job that runs each pipeline stage as a subprocess.
- **[MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) (MuJoCo on [JAX](https://github.com/jax-ml/jax)):** on a CPU, it produced the same data format as Pass 1, limited to Franka box scenes. Validation on a GPU was skipped.

I also learned that "putting it on a big platform makes it faster" is not always true. In a comparison at 44,000 segments (an informal measurement while other work was running), the embedded local implementation was both faster and simpler.

---

## 7. How development was run

### 7.1 Phases and gates

Development was split into six phases, each ending with a measurable pass condition (a gate). As a rule, the next phase did not start until the gate passed. By the user's decision, however, Phase 4 started while the G3 latency measurement was still pending, and Phase 5 started while G4 had failed.

![Timeline of phases and gates](en.imgs/diagram-gantt.png)

*Figure: Phases and gates in 2026.*

- **G0:** the environment is set up by `uv sync` alone; type checks, lint and unit tests all pass. Passed (11/28).
- **G1:** generation of 10 or more episodes, monotonic time, video sync, reproducibility, Zarr reads under 10 ms. Passed (11/28).
- **G2:** exact filters, event order, NMS, refusal of mismatched indexes, Japanese and English queries. Passed (11/28).
- **G3:** zero feature skew, quality on Tier 1 and Tier 2, latency of DTW and of each profile. Failed all five looks under the original rules; passed under the revised rules (12/04).
- **G4:** retraining on the logs of simulated users must pass the promotion gate. Failed the first run, passed the second (12/04).
- **G5:** acceptance tests for each extension. Completed except for a few items (12/01).

### 7.2 Parallel development with subagents

Development was carried out with [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview), in parallel, by subagents split by role and model:

- **[Claude Sonnet](https://docs.anthropic.com/en/docs/about-claude/models/overview) (work that needs judgment):** design, ADRs, implementation, code review and evaluation
- **Claude Haiku (mechanical work):** running tests, collecting logs, writing documentation from established facts

A coordinator (the orchestrator) decomposes the work and assigns it so that the paths each agent may write never overlap. An agent's "done" was treated as a claim and accepted only after checking the diff and rerunning the tests. Heavy jobs (loading models, rendering) were serialized by a machine-wide lock that lets only one run at a time, so even on a single laptop they never fought over resources. The environment is managed with [uv](https://docs.astral.sh/uv/), and the quality gates use [ruff](https://docs.astral.sh/ruff/) and [pyright](https://github.com/microsoft/pyright) (strict).

In the end the codebase has about 100,000 lines of source code and about 130,000 lines of test code. The final full test run:

- **Unit tests:** 11,517 passed (4 skipped, 13 expected failures)
- **Simulation smoke tests:** 86 passed
- **Integration tests:** 848 passed
- **Ranking evaluation:** 80 passed (including the 24 of the G3 gate)
- **UI (browser):** 9 passed
- **Type checks (pyright strict), lint and layer dependencies:** 0 errors

---

## 8. Future work

The proof of concept made both "what can be built" and "what is still missing" clear. Here is the future work, from highest priority down.

### 8.1 Validation on real data

All the data this time was synthetic MuJoCo data, with two robots, two tasks and scripted control. Logs from real robots have sensor noise and gaps, calibration drift, and data formats that differ per model. The next step is to bring in real-robot data (for example, public datasets in the LeRobot format) and see how far the canonical representation and the automatic annotation carry over.

### 8.2 Feedback from real users

As Section 5.7 explained, this round of retraining used simulated users and only confirms that "the plumbing works". Collecting clicks and saves from real work and checking whether relevance actually improves is essential for judging the value of LTR.

### 8.3 Label quality

The Tier 2 judge looks only at text and reads the same physical quantities as the Tier 1 rules. Its grading is also lenient: 65.8% of grades were 3 or higher on the 0-to-4 scale. The evaluation needs to become more independent, by combining a multimodal judge that also looks at video keyframes with a small amount of human labels.

### 8.4 Search quality and unmet targets

- **`scene_discovery` NDCG@10:** 0.49 today (target 0.80). Direction: use video captions (VLM) and improve the video embeddings.
- **`sensor_anomaly_debug` MRR:** 0.40 to 0.64 depending on the evaluation set (target 0.75). Direction: better ways of giving waveform queries and better DTW features.
- **Japanese queries:** words missing from the glossary remain. Direction: add a local LLM to the router and grow the glossary.
- **Conditions such as object shape:** "cylinder" does not become a filter, so boxes rank at the top (example 3 in Section 6.4). Direction: make object shape a filterable attribute and parse it in the router.
- **Duplicates from the same episode:** non-overlapping intervals of the same episode take over the top results. Direction: diversify per episode, or add an "exclude the same episode" option.
- **Diversity gains:** +13% to +28% depending on the corpus. Direction: refine the definition of diversity and tune MMR.

### 8.5 Search from devices in the physical world

Toward the world sketched in Section 1.2, where "robots use search themselves", the open problems include:

- **Search at the edge:** using search within a robot's control cycle needs even lower latency and must work with limited compute.
- **Automatic waveform queries:** a robot uses "its own current sensor waveform" directly as a query to retrieve similar past cases. The machinery of subsequence DTW and interval-based similarity search (example 8 in Section 6.4) can be reused as is, but an interface for building the query is needed.
- **Turning results into action:** mechanisms that use past cases found by search for policy learning or for run-time decisions (retrieval-augmented policies).
- **Data permissions and provenance:** since both business systems and devices read and write the data, we need ways to manage who may use which data and what was learned from which data.

### 8.6 Scale

This round worked at the scale of tens of thousands of segments. Beyond a million segments, approximate nearest-neighbor search (such as HNSW) and serving from a distributed search engine (Vespa) become necessary. The Vespa backend has passed the contract tests and the LightGBM parity check, but it is not yet wired into the search service. Large-scale data generation on GPUs (MJX or [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)) is also untested.

---

## 9. Summary

I implemented and validated, end to end on a single laptop, a system for searching robotics data by meaning: from data generation through search, per-use-case ranking and retraining from feedback.

**What worked:**

- Video, 500 Hz telemetry, physics events and conditions are handled by one hybrid search.
- Natural language in Japanese or English retrieves everything from exact numeric conditions to event order and waveform similarity.
- At 2,000 episodes and more than 40,000 segments, every profile answered within about 200 ms at p95 (measured with the Phase 3 stack).
- Generation through evaluation runs reproducibly, with no human annotation of the corpus and zero API cost.

**What I learned:**

- Simple methods (summary-statistics embeddings, exact in-memory vector search, a rule-based router) are strong enough at this scale.
- Per-use-case LTR looks like a big improvement on labels derived from rules. Compared with independently built labels and null models, however, the real improvement is much smaller.
- Recording every change to the evaluation rules, whether relaxed or tightened, and keeping the failed results lets the results be interpreted correctly later.

**What remains:**

- Validation with real data, real users and more independent labels
- An interface for devices in the physical world to use search

When robot and physical-AI data become an everyday part of business, "getting the data you need, in the form you need, right away" should become a foundation as important as the data itself. I hope this proof of concept is useful material for thinking about that foundation.

---

## 10. Source code

The source code of the system described in this article is public on GitHub:

**https://github.com/shibuiwilliam/robotics-semantics-search**

It is licensed under the Apache License 2.0. The robot models come from MuJoCo Menagerie, referenced as a git submodule; follow the license notice of each model in Menagerie.

### What is in the repository

- **`src/robosearch/`:** the system itself, split into the layers `sim/` (data generation), `storage/`, `pipeline/` (annotation), `index/`, `search/`, `ltr/` and `api/` (including the web UI).
- **`configs/`:** simulation conditions, benchmark corpora, search parameters, the English-Japanese glossary and the model settings.
- **`tests/`:** unit tests, simulation smoke tests, search-backend contract tests and ranking evaluation.
- **`docs/`:** measurements (`benchmarks.md`), design decisions (20 ADRs) and the results of each phase.
- **`CLAUDE.md`:** the development specification. It collects the targets, the architecture, the invariants and the gates, and it doubles as the instructions for Claude Code.
- **`.claude/agents/`:** the definitions of the 13 subagents introduced in Section 7.2.
- **`vespa_app/` and `docker-compose.yml`:** for the Phase 5 scale-out (optional).
- **`blog/`:** this article (in Japanese and English).

The generated data and indexes (`data/`) are not in the repository. Seeds and configs are fixed, so you can rebuild the same corpora locally.

### How to run it

It targets macOS on Apple Silicon. No Docker and no API key are needed.

```bash
git clone --recursive https://github.com/shibuiwilliam/robotics-semantics-search.git
cd robotics-semantics-search
brew install libomp ffmpeg
uv sync --extra ml-local
uv run pytest tests            # hermetic tests, no network

# build a 200-episode corpus and search it
uv run robosearch corpus build bench-small     # generation and rendering (about 1 minute)
uv run robosearch annotate --run-id bench-small
uv run robosearch index --run-id bench-small --index-name bench-small
uv run robosearch search "gripper collides with the table" --index-name bench-small
uv run robosearch serve --index-name bench-small   # http://127.0.0.1:8000/ui/
```

The first index build downloads the embedding models from Hugging Face. For detailed steps and the options of each command, see the repository's README and `uv run robosearch --help`.

---

## 11. Appendix: glossary

- **Episode:** one robot trial (a few seconds to a dozen or so). Includes conditions, outcomes, telemetry and video.
- **Segment:** a piece of an episode cut out in time. The unit of search.
- **Canonical channels:** 16 common physical channels that do not depend on the robot model.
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

**Source code of this article**

- RoboSearch (the repository of this article): https://github.com/shibuiwilliam/robotics-semantics-search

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
