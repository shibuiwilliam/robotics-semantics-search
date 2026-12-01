# Phase 5: optional scale-out

This guide covers the optional Phase 5 features: a Vespa index backend, an S3-compatible data lake, a ClickHouse mirror of the serving logs, Dagster scheduling of the pipeline stages, and an MJX Pass 1 backend. Sources: ADR-0014 to ADR-0018 (their 2026-12-01 addenda win where they differ from the ADR body), `docker-compose.yml`, `pyproject.toml`, `src/robosearch/cli.py`, `src/robosearch/settings.py`, `src/robosearch/orchestration/`, `scripts/vespa_deploy.py`.

## Status

- Everything here is optional. The default local setup is unchanged: no Docker, no network and no API key are needed, and the default `uv run pytest` still excludes every Phase 5 marker.
- GPU acceptance of the MJX backend (P5-B2) was **dropped** on 2026-12-01 (D-047: no CUDA host). No `gpu` test has ever run.
- Vespa serving is **not wired**. `search` and `serve` read the local index only. The Vespa backend and native scoring are proven by tests only.
- Gate G3 is **not closed** and gate G4 **failed** (D-041). All four ranking profiles serve RRF. Nothing in Phase 5 changes that: D-042 forbids any Phase 5 step from promoting, restoring or re-evaluating a model, and the orchestration stage list excludes those commands.
- P5-EV (Vespa versus local comparison and scale-out runs) was done on 2026-12-01 on a loaded host, so its numbers are not gate-grade; see [Measurements](#measurements). Phase 5 closed on 2026-12-01 without P5-B2.

## Setup

Install the Phase 5 extras together with the local ML extra:

```bash
uv sync --extra ml-local --extra vespa --extra s3 --extra clickhouse --extra orchestration --extra mjx
```

- A plain `uv sync --extra ml-local` removes the Phase 5 extras from the environment. Run the full command above to restore them.
- Never use `--all-extras` on macOS (CLAUDE.md section 6). The `gpu` extra is Linux/CUDA only and is not in the list.
- The commands in this guide use `uv run --no-sync`, as the ADR acceptance commands do, so the synced environment is kept.

Docker is needed only for the three server profiles. Start each profile when you need it, and wait until it is healthy:

```bash
docker compose --profile vespa up -d --wait
docker compose --profile s3 up -d --wait
docker compose --profile clickhouse up -d --wait
```

Stop all three (named volumes are kept):

```bash
docker compose --profile vespa --profile s3 --profile clickhouse down
```

To stop one profile, use the same pattern with a single `--profile` (not verified in this repository).

| Profile | Service | Loopback endpoint | Used by |
| :--- | :--- | :--- | :--- |
| `vespa` | Vespa 8.796.11 | query API `127.0.0.1:8080`, config server `127.0.0.1:19071` | Vespa index |
| `s3` | SeaweedFS 4.53 (replaces MinIO, D-043) | S3 API `127.0.0.1:8333` | S3 lake |
| `clickhouse` | ClickHouse 26.11.5.8 | HTTP `127.0.0.1:8123` | log mirror |

- Every port is published on 127.0.0.1 only. The settings refuse a non-loopback service URL unless `ROBOSEARCH_ALLOW_REMOTE_SERVICES=1` is set. `serve` refuses a non-loopback `--host` unless `--allow-remote` is given, because the API has no authentication.
- The `vespa` profile is healthy once the config server answers. The query API on port 8080 answers only after an application is deployed (see Vespa).
- The development credentials are throw-away and for loopback only. ClickHouse defaults to user `robosearch` and password `robosearch-local`; override them with `ROBOSEARCH_CLICKHOUSE_USER` and `ROBOSEARCH_CLICKHOUSE_PASSWORD`, which compose also reads. SeaweedFS allows anonymous access.
- Outbound reporting is off: SeaweedFS starts with `-master.telemetry=false`, and ClickHouse mounts `docker/clickhouse/disable-reporting.xml` (crash reports off).

## Vespa index backend (ADR-0014)

**Covers.** `index --backend vespa` writes the documents and lexical statistics of an index to the Vespa server. The backend passes the same backend contract suite as the local backend. The local directory `data/index/<name>/` keeps only the lock (`writer.lock`), the manifest (`index_manifest.json`) and a pointer (`vespa_index.json`).

**Use.**

1. Start the `vespa` profile.
2. Deploy an application whose vector layout matches your index. A layout is `T,W,P,C,R` = `text_emb,video_emb_wrist,video_emb_third_person,motion_sensor_emb_canonical,motion_sensor_emb_robot` (0 = absent). ADR-0014 gives `768,768,768,80,0` as the current production layout and `16,8,8,8,8` for the contract suite.

   ```bash
   uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/vespa_deploy.py deploy --layout 768,768,768,80,0
   ```

   Options: `--layout` (repeatable), `--model PATH` (repeatable; an exported LightGBM JSON named `m_<12 hex>.json`), `--allow-schema-removal`, `--timeout SEC` (default 300). Deployed layouts and models are kept (union), and an unchanged application is not sent again. Exit 0: deployed and serving. Exit 1: failed, or the server asks for a restart or re-feed. Exit 2: usage error.

3. Build the index after `annotate`. Use an index name that no local index uses, because the stage ledger is keyed by name:

   ```bash
   uv run --no-sync robosearch index --run-id latest --backend vespa --index-name vespa-dev
   ```

   Options: `--run-id`, `--backend local|vespa`, `--index-name`, `--rebuild` (delete this index and build it again, after a model, revision or embedding-option change), `--json`. `--export-vespa` is refused because it is not implemented.

The endpoints come from `ROBOSEARCH_VESPA_URL` (default `http://127.0.0.1:8080`) and `ROBOSEARCH_VESPA_CONFIG_URL` (default `http://127.0.0.1:19071`). They are never printed or persisted.

**Refuses or fails closed.**

- A deployed application whose schemas, models or query profile differ from this code's rendering: `IndexUnavailableError`, with the deploy command.
- Schema removal without `--allow-schema-removal`: the deploy sends nothing.
- An index directory copied or moved to another path does not own the server data (`IndexNotOwnedError`). Moving it back restores access when the move stayed on one filesystem.
- A second process on the same index location (one process per location).
- A server whose data are gone: `IndexUnavailableError`, with a rebuild. There is never a silent empty index.
- A native model recorded for another lexical scorer is treated as absent, and the RRF order is served.

**Limitations.**

- Lexical statistics are computed on the client from count queries after each write. ANN is an exact linear scan, and event-phrase candidates are transferred to the client. ADR-0014 accepts this at routine local scale; larger corpora need a new ADR.
- A feed is not all-or-nothing: a server error can leave a prefix applied. Re-feeding is idempotent.
- Search is not atomic per document during a replacing put. Within one process the backend's readers-writer lock keeps searches and writes apart, and the one-process-per-location lock makes that sufficient (ADR-0014).
- Terms longer than 1,000 characters would be silently unsearchable on the server. Such documents are counted as failed and never truncated.
- Backlog: B-51 (the owner token hashes the path spelling, so a case, Unicode-normalisation or firmlink variant of the same directory is a non-owner, and `--rebuild` through it orphans server documents), B-52 (`feed` and `delete` do not re-check the meta document after a server wipe), B-53 (test gaps and an ANN candidate cap that is off by one).
- Not detected: documents removed on the server while the meta document survives.
- B-56 (`manifest()` queries the server and runs on every search), B-57 (`param_only` with soft boosts is about 110 ms median against about 3 ms filter-only).
- Not done: the scorer id in query logs and model sidecars (required before any Vespa serving).

## S3-compatible data lake (ADR-0015)

**Covers.** `ROBOSEARCH_LAKE_URI=s3://bucket/prefix` moves the episode artifacts (`model.xml`, `telemetry.zarr`, `ground_truth.json`, the MP4 videos, the depth and segmentation Zarr stores, `annotation.json`) and the catalog (`catalog/*.parquet`) to the S3 server. `pass1`, `pass2` and `annotate` write the lake through `StorageURI`, and `index` reads it. Local operational data (indexes, run manifests, locks, API ledger, serving logs, models, labels, reports) stays under the data directory.

**Use.** Set the variables, then run the stages. The global `--data-dir` option goes before the stage name:

```bash
export ROBOSEARCH_LAKE_URI=s3://robosearch-dev/lake
export ROBOSEARCH_S3_ENDPOINT_URL=http://127.0.0.1:8333
uv run --no-sync robosearch --data-dir ./data-s3 pass1 --config configs/sim/pass1/smoke.yaml
uv run --no-sync robosearch --data-dir ./data-s3 annotate --run-id latest
uv run --no-sync robosearch --data-dir ./data-s3 index --run-id latest --backend local
```

The bucket must already exist, because no code creates buckets. Create it once on the local server (it accepts anonymous requests):

```bash
curl -fsS -X PUT http://127.0.0.1:8333/robosearch-dev
```

Settings:

- `ROBOSEARCH_LAKE_URI`: `s3://bucket/prefix`, or `file://` (the default). Only `file://` and `s3://` are accepted, with no credentials, query or fragment in the URI.
- `ROBOSEARCH_S3_ENDPOINT_URL`: required for `s3://`; loopback unless `ROBOSEARCH_ALLOW_REMOTE_SERVICES=1`.
- `ROBOSEARCH_S3_REGION`: default `us-east-1`.
- `ROBOSEARCH_S3_ACCESS_KEY_ID` and `ROBOSEARCH_S3_SECRET_ACCESS_KEY`: set both or neither. Neither means anonymous access, which is what the development server allows. Secrets come from the environment or the gitignored `.env`, because spawned workers read the environment.

**Refuses.**

- `serve`, `serve --check` and the API refuse an s3 lake as a whole (`serve` exits 2).
- `corpus build`, `corpus fingerprint` and dataset export.
- `gs://` URIs.

**Limitations.**

- A remote catalog write downloads and uploads the whole Parquet file. ADR-0015 accepts this at smoke scale.
- Cold reads are slow: DTW over S3 is outside any latency SLA (see Measurements).
- Two writers publishing the same tree on one remote lake (two data directories, each with its own ledger) can commit a mixed tree (B-46). Give each data directory its own lake.
- A chunk deleted by someone else before a read opens reads as the fill value, and cannot be told apart from a chunk that was never written (ADR-0015 addendum, item 2).
- Authenticated access to a real server is unverified: the development server is anonymous.
- `telemetry_bytes` reports 0 on a remote lake.
- Backlog: B-45 (a VLM caption storage failure is recorded and the episode is committed with the template caption; the VLM pass is off by default), B-50 (a kill during index creation can leave a stale ledger beside an empty index; it fails closed until `--rebuild`), B-53 (an MP4 download over 50 MiB is not version-checked).

## ClickHouse log mirror (ADR-0016)

**Covers.** The local Parquet search and feedback logs remain the source of truth. The mirror copies them into ClickHouse tables with the prefix `rs_`: `rs_search_queries`, `rs_search_features`, `rs_search_impressions`, `rs_search_assignments` and `rs_feedback_events`. Query texts are mirrored; query vectors are not.

**Use.**

```bash
export ROBOSEARCH_CLICKHOUSE_USER=robosearch
export ROBOSEARCH_CLICKHOUSE_PASSWORD=robosearch-local   # development default; must match the server
uv run --no-sync robosearch logs sync
```

- `logs sync` creates the tables, then sends every local partition. It is safe to repeat and only reads the local logs. It exits 1 when a partition could not be delivered.
- Live mirror: with `ROBOSEARCH_LOG_SINK=clickhouse`, `serve` ships each partition as it is published. `uv run --no-sync robosearch serve --check` prints a mirror line and binds no port.
- Optional: `ROBOSEARCH_CLICKHOUSE_URL` (default `http://127.0.0.1:8123`) and `ROBOSEARCH_CLICKHOUSE_DATABASE` (default `robosearch`).
- An unset `ROBOSEARCH_CLICKHOUSE_PASSWORD` is sent as an empty password, so it must be set to match the server.

**Isolation.** A sink failure never breaks serving or the local log. A sink that cannot be built logs one scrubbed warning, and the server starts without it. Table creation runs in the background, so startup does not wait for the server. If an existing table is incompatible, every write fails and no row is sent to any table.

**Refuses.** A non-loopback URL unless `ROBOSEARCH_ALLOW_REMOTE_SERVICES=1`. `logs sync` without `ROBOSEARCH_CLICKHOUSE_USER`.

**Limitations.**

- A dropped or failed partition is invisible in ClickHouse until the next `logs sync`.
- No retention or TTL is configured.
- B-55: with the live mirror on, search tail latency (p99) rose in the measurement below.
- Backlog B-44 (pre-existing): `FeatureLogger.flush()` can return True when the writer thread dies with a `BaseException` during the forced flush, although nothing was written.

## Dagster orchestration (ADR-0017)

**Covers.** `robosearch.orchestration` runs the four pipeline stages in order, each as a `robosearch` CLI subprocess: `pass1`, `pass2`, `annotate`, and `index --backend local`. The run takes the machine-wide heavy-job lock for its whole length. Its stage list cannot contain training, evaluation, promotion, simulation or retraining. The schedule is created stopped.

**Commands.** Run them as `uv run --no-sync python -m robosearch.orchestration <command>`. The config defaults to `configs/orchestration/smoke.yaml`.

```bash
uv run --no-sync python -m robosearch.orchestration run --config configs/orchestration/smoke.yaml --data-dir ./data-orch --json
uv run --no-sync python -m robosearch.orchestration tick --config configs/orchestration/smoke.yaml --data-dir ./data-orch --at 2026-12-02T03:00:00+00:00
uv run --no-sync python -m robosearch.orchestration compare --config configs/orchestration/smoke.yaml --data-dir-a ./data-a --exit-codes-a 0,0,0,0 --data-dir-b ./data-b --exit-codes-b 0,0,0,0
```

- `run` and `tick` take `--config`, `--data-dir` (default `ROBOSEARCH_DATA_DIR` or `./data`), `--workers` and `--json`. `tick` also takes `--at` (ISO 8601 with a UTC offset; default now) and evaluates one schedule tick in-process.
- `compare` takes `--data-dir-a`, `--data-dir-b`, `--exit-codes-a` and `--exit-codes-b` (four comma-separated codes, in the order pass1, pass2, annotate, index; they cannot be read back), plus `--config`, `--workers` and `--json`.
- Exit codes: `run` and `tick` give 0 success, 1 failed, 2 config or usage error. `compare` gives 0 equal, 1 unequal or error, 2 usage or config error (including one data directory or one lake given twice), 3 no equality claim (real models).
- Equality is exact: the same segment ids and counts in both indexes, bit-equal vectors, and identical corpus fingerprints (catalog rows and the sha256 of every episode file, videos included). The acceptance uses mock providers. With real models, `compare` prints per-vector maximum differences and makes no claim (exit 3).
- The config (`configs/orchestration/smoke.yaml`) sets `run_id` (re-running with the same id resumes; completed shards are skipped), the Pass 1 config, 4 episodes and seed 1, `pass2.max_render: 1`, `index.index_name`, `schedule` (cron `0 3 * * *`, UTC) and `heavy_lock_timeout_sec: 3600`.
- Pass 2 renders. On macOS it needs a logged-in GUI session (config header).
- Do not wrap `run` or `tick` in `scripts/heavy_lock.py`. The job takes the lock itself, and a wrapper would wait for its own lock until the timeout.

**Dagster home and telemetry.** `DAGSTER_HOME` is `<data dir>/dagster`. `run` and `tick` create `dagster.yaml` there with telemetry off, nux off and the no-op compute log manager (compute logs store raw output, absolute paths included), and they set `DAGSTER_DISABLE_TELEMETRY=1` for their process. An existing `dagster.yaml` that does not both disable telemetry and select the no-op compute log manager is refused, and it is not edited. Dagster's own tools need the same variables and an existing instance file, so run `run` or `tick` once first:

```bash
DAGSTER_HOME=<data dir>/dagster DAGSTER_DISABLE_TELEMETRY=1 uv run --no-sync dagster dev -m robosearch.orchestration.definitions
```

The command is the one in the `definitions.py` docstring. It has not been run. The job refuses an instance with telemetry enabled or with compute logs stored.

**Schedule and UI: unverified.** The Dagster daemon and the webserver have never been started, so their behaviour, including their network behaviour, is unverified. Starting the stopped schedule needs the daemon, and the repository has no verified procedure for it.

**Refuses and stops.** A failed stage ends the run, and later stages do not run. Stage processes run with `ROBOSEARCH_ALLOW_API=0`. `compare` refuses an s3 lake, because `corpus fingerprint` refuses it.

**Limitations.**

- B-47: annotate's recovered path does not mark its shard done. A run resumed after a kill can compare unequal although its data are fine.
- B-49: a signal between two handler restores can leave handlers on a dead relay; SIGQUIT and signals off the main thread are not relayed; scrubbing can leak the tail of an unquoted path with spaces and misses secrets that live only in `.env`.
- B-50: an orchestrated index killed right after its manifest is created leaves a stale ledger beside an empty index. It fails closed until `--rebuild`.

## MJX Pass 1 backend (ADR-0018)

**Scope.** `physics_backend: mjx` (or `--backend mjx`) runs Pass 1 physics on MJX (JAX). It has been run only on CPU JAX. It covers only `robot_model=franka_panda` with `target_object=box`, float32 (`jax_enable_x64` is refused), one episode at a time, and it writes the same Zarr and catalog contract as the reference backend. Every other scene is refused before anything is simulated: UR5e (either object), the cylinder object, unverified sensor kinds, contact-count and geom-pair caps, non-elliptic cones, `noslip`, flex and plugins. The preflight lists every unsupported scene and refuses the run. No cross-robot claim is made for this backend.

**Use.** Run it under the heavy-job lock, as the config header asks:

```bash
uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync robosearch --data-dir ./data-mjx pass1 --config configs/sim/pass1/mjx_franka_box.yaml
```

Options: `--config`, `--episodes`, `--seed`, `--run-id`, `--backend mujoco|mjx`, and `--max-steps N` (a cap on physics steps per episode, for tests). The config runs 2 episodes inline (`workers: 0`), because each spawned worker would compile its own kernels. The CLI prints the heavy-job notice for every MJX run, whatever its size.

**Cost** (ADR-0018 addendum, item 6; CPU JAX, host under load). About 70 s of kernel compilation per process, then 50 to 70 ms per closed-loop step. One complete 8.4 s episode took 293 s including compilation; this was observed once, and the tree records no command, outcome label or reference comparison for it. ADR-0018's body states that CPU MuJoCo runs well under a second per episode (not restated in the addendum). MJX is therefore a correctness backend here, not a corpus generator.

**Signals.** Contact-dependent signals are not interchangeable with reference data: per-contact velocities, the total normal contact force, and the accelerometer, force, torque and touch sensors agree only at the four fixed states the tests check (D-045; ADR-0018 addendum, item 7). Over the 200-state sweep, the contact-dependent checks are strict xfail with unchanged tolerances.

**Provenance and mixed lakes.** One run has one backend, and MJX episode ids are offset from reference ids. The backend is recorded as `physics_backend` in `controller_params`, in `ground_truth.json` and as a Zarr attribute; reference episodes carry none. One lake can hold both kinds, and nothing outside `sim/` filters on the provenance (B-54). Filter on `physics_backend` before any labels or training data use a lake that holds MJX episodes.

**Limitations.**

- B-48: on a bad value at the very first step, the MJX episode stores a row with NaN, while the reference stores the post-reset row; both are labelled `engine_reset`.
- `time`, `efc_vel`, the wrist rangefinder and the warning counters are computed on the host and listed in the provenance.
- The CUDA acceptance (P5-B2) was dropped (D-047), and the MuJoCo Warp backend is not covered.

## Running the optional tests

Start the profiles that a test needs first. The default `addopts` in `pyproject.toml` exclude these markers, so each command selects its marker with `-m`.

```bash
uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/integration/test_backend_contract.py -m vespa -q
uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/integration/test_vespa_native_parity.py -m vespa -q
uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/integration/test_s3_pipeline.py -m s3 -q -s
uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/integration/test_clickhouse_logs.py -m clickhouse -q
uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/sim_smoke/test_pass1_mjx.py -m mjx -q
```

- `-m vespa` without a path selects every vespa-marked test, including `tests/integration/test_vespa_*.py`. The Vespa tests need the `16,8,8,8,8` layout deployed first (`scripts/vespa_deploy.py deploy --layout 16,8,8,8,8`, ADR-0014).
- The s3 test runs Pass 1, Pass 2 (rendering), annotate and index against the `s3` profile, on a random bucket that it creates and removes.
- The clickhouse test sets the development credentials itself, uses random table prefixes and drops its tables.
- The mjx test skips cleanly without the `mjx` extra. Its module timeout is 900 s, and each test takes minutes (marker description in `pyproject.toml`).
- The orchestration test has no marker. It needs a logged-in GUI session (Pass 2) and sets its own lock file for the orchestrated processes (its docstring):

  ```bash
  uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/integration/test_orchestration.py -q -s
  ```

- The `gpu` marker is not run: there is no CUDA host (P5-B2 dropped, D-047).

## Measurements

Measured on 2026-12-01 on the reference machine under load (not gate-grade); the full tables are in [benchmarks.md](benchmarks.md#phase-5-optional-scale-out-measured-2026-12-01-orchestrator-checked-against-the-raw-json).

- **Vespa, bench-medium:** every non-BM25 leg returned the same ids in the same order as the local backend (SAX scores differ by at most 2.4e-6, the others are bit-equal). BM25F differs by design (mean top-10 overlap 0.94); fused top-10 overlap was 0.97 on average. Warm end-to-end p50 / p95: 160 / 316 ms against 44 / 85 ms locally.
- **Native scoring:** 4 models, 60,000 real feature rows each, maximum difference from Python 0.0.
- **ClickHouse:** 9.9 million rows backfilled in 486 s with matching counts. With the live mirror on, the search p99 rose (206 to 391 ms, and 194 to 432 ms) while no median or p95 effect was established (B-55).
- **S3 (loopback):** reading DTW candidates cold took about 3.0 s (p50) against 0.31 s locally; warm it was equal. Do not expect the DTW latency gate to hold on an S3 lake.
