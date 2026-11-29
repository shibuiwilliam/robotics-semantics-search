# Reference: LeRobotDataset v3.0 on-disk format (for P4-03 export)

Collected 2026-11-29 from the `main` branch of `huggingface/lerobot` and the `lerobot/pusht` metadata (not a pinned commit). Sources:
`src/lerobot/datasets/{utils,dataset_metadata,dataset_writer,io_utils,video_utils,compute_stats,feature_utils}.py`,
`src/lerobot/utils/constants.py`, `src/lerobot/configs/video.py`,
`https://huggingface.co/datasets/lerobot/pusht/raw/main/meta/{info,stats}.json`,
`https://huggingface.co/docs/lerobot/lerobot-dataset-v3`. Items marked UNVERIFIED must be stated as such by the exporter.

## Version and layout

- `CODEBASE_VERSION = "v3.0"`.
- `meta/info.json`, `meta/stats.json` (optional for loading), `meta/tasks.parquet`, `meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet`
- `data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet`
- `videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4`
- `DEFAULT_CHUNK_SIZE = 1000` files per chunk; data file limit 100 MB, video file limit 200 MB. File k is at chunk `k // chunks_size`, file `k % chunks_size` (derived from `update_chunk_file_indices`).

## `meta/info.json` keys

`codebase_version` (str), `fps` (int > 0), `features` (dict), `total_episodes`, `total_frames`, `total_tasks` (int), `chunks_size`, `data_files_size_in_mb`, `video_files_size_in_mb` (int > 0), `data_path`, `video_path` (str or null), `robot_type` (str or null), `splits` (dict, writer sets `{"train": "0:N"}`); `storage_format` and `tools` only when set.

## Features

Each entry is `{"dtype", "shape", "names"}`. Default features always merged in:
`timestamp` float32 (1,), `frame_index`, `episode_index`, `index`, `task_index` int64 (1,).
Video features use `dtype: "video"`, shape `[height, width, channels]`, names `["height","width","channel"]`, and an `info` dict (the writer's current key; the pusht sample uses `video_info`) with `video.height`, `video.width`, `video.codec`, `video.pix_fmt`, `video.fps`, `video.channels`, `has_audio`, `is_depth_map` (field list from a summary of a truncated file: UNVERIFIED).
Parquet mapping: shape (1,) -> scalar; 1-D -> fixed-length list; 2-D..5-D -> Array2D..Array5D; video features are not in parquet.

## Data parquet

All non-video features. `index` is the global frame index. Frame `timestamp = frame_index / fps`, episode-relative. One row group per episode. `data/chunk_index` and `data/file_index` are NOT columns of the data file.

## `meta/episodes` columns

`episode_index` (rows ordered, contiguous from 0), `tasks` (list of str), `length`, `dataset_from_index`, `dataset_to_index` (global frame indices, end exclusive), `meta/episodes/chunk_index`, `meta/episodes/file_index`, `data/chunk_index`, `data/file_index`, per video key `videos/<key>/chunk_index`, `videos/<key>/file_index`, `videos/<key>/from_timestamp`, `videos/<key>/to_timestamp`, and stats columns `stats/<feature>/<stat>` (separator `/` inferred: UNVERIFIED). Arrow types are inferred by the writer (UNVERIFIED).
`from_timestamp` is 0.0 for the first episode of a video file, else the previous episode's `to_timestamp`; `to = from + episode duration`. Absolute video time = `from_timestamp + timestamp`.

## `meta/tasks.parquet`

pandas frame with column `task_index` and index named `task` (str); `task_index` equals the row position. That the index lands as a column named `task` is inferred from pandas behaviour (UNVERIFIED here).

## Stats

Keys `min`, `max`, `mean`, `std`, `count` (shape (1,)), plus quantiles `q01 q10 q50 q90 q99` in the current writer (the pusht sample has no quantiles). Image/video stats are per channel, shape (3,1,1), divided by 255.

## Video encoding defaults

Writer default: `libsvtav1`, `yuv420p`, `g=2`, `crf=30`; `movflags faststart`. This project stores H.264 (`libx264`, CLAUDE.md 4.1); the pusht schema records the codec per feature, so an exporter may keep H.264 and must declare it (reader support for H.264 is UNVERIFIED).

## Not verified

The reader's row-selection code (`lerobot_dataset.py`) was not read; the tail of `video_utils.py` was summarised; parquet binary files of pusht were not read. A conformance check against the real `lerobot` package has not been done (it is not a dependency).
