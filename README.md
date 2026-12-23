# RoboSearch

English | [日本語](README.ja.md)

**Semantic search over robot simulation data.** RoboSearch generates robot-manipulation episodes with MuJoCo, labels them automatically from the physics, and lets you search them with natural language, physical conditions, event sequences and waveform shapes. Results are ranked differently for each use case: debugging a controller, curating training data, or finding a matching simulation setup.

It runs on a MacBook (Apple Silicon). No GPU, no Docker and no API key are needed.

![Search results for a Japanese event query in the web UI](blog/en.imgs/ui-search-ja-event.png)

*The web UI answering 「力覚スパイク直後に滑った」 ("slipped right after a force spike"): the router picked the `sensor_anomaly_debug` profile and the event condition `FORCE_SPIKE_Z then TANGENTIAL_SLIP`.*

## What you can search for

| You ask | RoboSearch uses |
| :--- | :--- |
| "a UR5e drops a cylinder", 「UR5eが円柱を落とす」 | parameter filters (robot, object shape, outcome) plus text and video embeddings |
| "slipped right after a force spike" | the physics-event sequence (`FORCE_SPIKE_Z` then `TANGENTIAL_SLIP`) |
| "failed shelf placements" with the `qa_failure_triage` preset | a use-case preset: profile, filters and per-episode result cap |
| segments similar to this one, but on the other robot | keep/vary search over variation families |
| this force waveform | three-step time-series search: symbolic tokens, waveform vectors, then exact Subsequence DTW |

Queries can be in English or Japanese.

## How it works

1. **Generate.** MuJoCo simulates scripted Franka Panda and UR5e manipulation with randomized objects, materials, friction, controllers and disturbances. Telemetry is recorded at 500 Hz; a subset of episodes is rendered from a wrist camera and a third-person camera (RGB, depth, segmentation).
2. **Annotate.** Physics events (contact, slip, drop, force spike, ...), phases, waveform tokens and bilingual captions are derived from the simulator's ground truth. No human labeling.
3. **Index.** Each segment gets text, video and motion embeddings plus full-text and filter fields.
4. **Search and rank.** Filters, full text, vectors and time-series matching are fused, then reranked per use case (Learning to Rank with LightGBM).

![The six layers of RoboSearch](blog/en.imgs/diagram-layers.png)

## Quickstart

Requirements: macOS on Apple Silicon, [Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/).

```bash
git clone --recursive https://github.com/shibuiwilliam/robotics-semantics-search.git
cd robotics-semantics-search
brew install libomp ffmpeg
uv sync --extra ml-local
```

Build a small corpus (200 episodes, about a minute), index it and search:

```bash
uv run robosearch corpus build bench-small
uv run robosearch annotate --run-id bench-small
uv run robosearch index --run-id bench-small --index-name bench-small
uv run robosearch search "gripper collides with the table" --index-name bench-small
uv run robosearch serve --index-name bench-small     # web UI at http://127.0.0.1:8000/ui/
```

The first `index` run downloads the two embedding models from Hugging Face. Generated data goes to `./data` (change it with `--data-dir` or `ROBOSEARCH_DATA_DIR`).

Run `uv run robosearch --help` for all commands, and `uv run robosearch <command> --help` for their options.

## Search options

```bash
# choose a ranking profile
uv run robosearch search "oscillation while holding" --index-name bench-small --profile sensor_anomaly_debug

# a use-case preset, and at most one result per episode
uv run robosearch search "failed shelf placements" --index-name <index> --usecase qa_failure_triage --max-per-episode 1

# segments similar to a given one, keeping the robot and task, varying the object
uv run robosearch similar "<segment_id>" --index-name <index> --keep robot_model,task_type --vary object
```

**Ranking profiles**

| Profile | For |
| :--- | :--- |
| `scene_discovery` | finding scenes and failure visuals by text or video |
| `sensor_anomaly_debug` | force spikes, oscillation, slips and instability |
| `training_data_mining` | clean, diverse, successful episodes for imitation learning |
| `sim_config_match` | episodes with the same or similar physical parameters |

**Use-case presets:** `qa_failure_triage`, `controller_debug`, `dataset_curation`, `sim_to_real_match`, `scene_browse` and `device_recall`. Presets need a scenario corpus such as `bench-diverse-tiny`; see [docs/phase6-scenarios.md](docs/phase6-scenarios.md).

In the web UI you can play the matching interval of the video, view the telemetry of a result, and export the results as Parquet, HDF5 or a LeRobot v3.0-style dataset.

![Telemetry viewer](blog/en.imgs/ui-telemetry-viewer.png)

## Dataset

The generated corpora are published on Hugging Face: [cvusk/robotics-semantic-search](https://huggingface.co/datasets/cvusk/robotics-semantic-search) (CC BY 4.0).

- 6 corpora: `bench-small`, `bench-medium`, `bench-gate`, `bench-gate2`, `bench-diverse` and `video-500`.
- 10,100 episodes, 1,460 of them rendered; about 35 GB in total.
- An episode catalog and 218,324 segments as Parquet. The segments carry bilingual captions, physics events, SAX tokens and embedding vectors.
- Raw episodes, one zip per episode: Zarr telemetry, MP4 video, depth and segmentation, the MJCF snapshot and ground truth.

```python
from datasets import load_dataset

segments = load_dataset("cvusk/robotics-semantic-search", "segments", split="train")
```

The MuJoCo Menagerie robot models in the MJCF snapshots keep their own licenses (Apache-2.0, BSD-3-Clause, BSD-2-Clause); the license texts are included in the dataset. Every corpus can also be regenerated from the configs in this repository.

## Status

This is a proof of concept, and development phases 0 to 6 are complete, Phase 7 (embodied reasoning) has its paid runs done through the plan stage while gate G7 is still open (the agent experiment is deferred) and Phase 8 (first iteration) has passed its gate:

- **Phases 0 to 2:** data generation, annotation and hybrid search.
- **Phase 3:** time-series reranking and Learning to Rank.
- **Phase 4:** the feedback loop.
- **Phase 5:** optional scale-out (Vespa, S3, ClickHouse, Dagster, MJX), closed with a reduced scope. Vespa serving is not wired, and MJX has never run on a GPU.
- **Phase 6:** scenario diversity and use-case search.
- **Phase 8:** Code as Search Policies, first iteration (lite, local generator only, not in the API). The counted pilot-scale look is done and gate G8 passed (2026-12-23); the H1 result is labelled supported at pilot scale and is not a confirmed result (the compared systems did not receive the same task inputs; see the guide).

The `sensor_anomaly_debug` profile serves its trained model; the other three profiles use rank fusion (RRF). Measured numbers are in [docs/benchmarks.md](docs/benchmarks.md).

## Learn more

- [DEVELOPMENT.md](DEVELOPMENT.md): the developer guide (setup, tests, architecture, workflow and documentation map).
- [docs/phase6-scenarios.md](docs/phase6-scenarios.md): scenarios, use-case presets and variation search.
- [docs/phase7-embodied-reasoning.md](docs/phase7-embodied-reasoning.md): embodied reasoning with Gemini Robotics ER 2 (in progress; paid runs done through E5c, E5b deferred, gate G7 open).
- [docs/phase8-code-as-search-policies.md](docs/phase8-code-as-search-policies.md): Code as Search Policies (Phase 8, first iteration): what it is, the safety model, how to run it and the pilot-scale results.
- [docs/phase3-ltr.md](docs/phase3-ltr.md) and [docs/phase4-feedback.md](docs/phase4-feedback.md): ranking, the API and the web UI.
- [blog/blog.en.md](blog/blog.en.md): a long article on the design, results and how the project was developed. A Japanese version is [blog/blog.ja.md](blog/blog.ja.md).

## License

The code is under the Apache License 2.0 ([LICENSE](LICENSE)). The dataset is under CC BY 4.0. MuJoCo Menagerie models (a git submodule under `third_party/`) keep their own licenses.
