# ADR-0017: Dagster as an optional scheduler of the CLI stages

- **Status:** accepted
- **Date:** 2026-11-30
- **Owner task:** P5-01 (implemented by P5-E1)

## Context

CLAUDE.md 3.3 and 7: orchestration is the `robosearch` CLI by default, Dagster or Airflow optionally; the user chose Dagster (D-043). Stages are idempotent and resumable and must run one after another (section 2.1). Dagster sends usage data by default. Phase 5 may not promote, restore or evaluate a model.

## Options considered

1. **Dagster assets that call the Python stage functions.** Duplicates the CLI's defaults and error handling, so a scheduled run could diverge from a manual one.
2. **One Dagster job whose ops run the CLI commands as subprocesses (chosen).**

## Decision

Option 2, in a new top-level package `robosearch/orchestration/` (import-linter layer `(orchestration)` above `cli`; it imports only `schemas`, `settings`, `storage` and itself, pinned by `tests/unit/test_layering_contracts.py`; `dagster` is importable only there, contract C10). Nothing imports it.

- Entry point `python -m robosearch.orchestration run|tick|compare` (not a `robosearch` subcommand, because `cli` may not import a layer above it). `definitions.py` exposes `defs` for `dagster dev -m robosearch.orchestration.definitions`.
- Config `configs/orchestration/smoke.yaml`: `run_id`, `pass1: {config, episodes, seed}`, `pass2: {max_render}`, `index: {index_name}`, `schedule: {cron, timezone}`, `heavy_lock_timeout_sec`.
- **Stages, in this order, each `sys.executable -m robosearch.cli --data-dir D --workers W ...`:** `pass1 --config C --episodes N --seed S --run-id R`; `pass2 --run-id R --max-render M`; `annotate --run-id R`; `index --run-id R --backend local --index-name R`. No `train`, `eval`, `promote`, `simulate` or `retrain` command may appear (a test pins the allowed set). The child environment forces `ROBOSEARCH_ALLOW_API=0`. A non-zero exit fails the run with the scrubbed tail of the output; later stages do not run. **[incomplete: Addendum 2026-12-01, items 2, 5]**
- **Never concurrent:** the job is a linear chain with the in-process executor; the runner holds the machine-wide heavy lock (`storage.heavy_lock`) once for the whole run, so a second run waits. **[outdated: Addendum 2026-12-01, item 5]** A test that is itself wrapped in `scripts/heavy_lock.py` must point `ROBOSEARCH_HEAVY_LOCK` of the orchestrated process at a temporary file, otherwise it deadlocks until the timeout.
- **Resume:** re-running a failed or repeated run uses the same `run_id`; every stage skips completed shards. No Dagster-level retry state.
- **Schedule:** one `ScheduleDefinition`, `default_status=STOPPED`; the user starts it (the daemon is not part of the acceptance).
- **DAGSTER_HOME** = `Settings.dagster_home` (`<data_dir>/dagster`).
- **Telemetry off:** before any Dagster instance exists, write `$DAGSTER_HOME/dagster.yaml` containing `telemetry: {enabled: false}` and `nux: {enabled: false}` and set `DAGSTER_HOME` and `DAGSTER_DISABLE_TELEMETRY=1`. An existing file that does not disable telemetry makes the runner refuse to start (it is not edited). **[outdated: Addendum 2026-12-01, item 4]** Running Dagster's own CLI or webserver needs the same two variables (documented in `docs/`). **[outdated: Addendum 2026-12-01, item 10]**

### "A scheduled run reproduces the manual smoke pipeline"

Run A: the four commands above typed manually (subprocesses), data directory A. Run B: `schedule.evaluate_tick(build_schedule_context(scheduled_execution_time=T))` produces exactly one run request, executed with its run config against a persistent instance, data directory B. Same config file, platform and provider config. `compare` (pure, in `orchestration/compare.py`) reports equal iff all of:

1. every stage of both runs exited 0 and every run-manifest shard is done; **[outdated: Addendum 2026-12-01, item 1]**
2. `robosearch corpus fingerprint R` is identical (catalog rows with the lake root normalised, and the sha256 of every episode file, videos included): exact;
3. the same segment ids in both indexes, equal counts, and each fetched `SegmentDocument` equal after normalising the lake root, vectors bit-exact. **[incomplete: Addendum 2026-12-01, items 2, 3]**

No numeric tolerance: the acceptance uses mock embedding providers (`ROBOSEARCH_PROVIDERS_CONFIG_PATH` to a test fixture). With real models the report prints per-vector maximum absolute differences and makes no equality claim. A negative control (another seed in B) must report unequal.

## Consequences

- The orchestrator adds no stage logic, so CLI changes propagate; the argv builder is the single place to update.
- Mirroring logs on a schedule is not part of the job (ADR-0016 CLI covers it).

## Measurements / evidence

`dagster_probe.py` (P5-01 session scratch), dagster 1.13.31, a throw-away `HOME` and `DAGSTER_HOME`, a socket guard on non-loopback hosts, 2026-11-30. Source read: `dagster/_core/telemetry_upload.py` (upload URL `http://telemetry.dagster.io/actions`, skipped when `DAGSTER_DISABLE_TELEMETRY` is set), `dagster/_core/instance/methods/settings_methods.py` (`telemetry.enabled` defaults to true for a persistent instance).

| Mode | `instance.telemetry_enabled` / `nux_enabled` | Schedule tick then in-process run | Telemetry files created | Non-loopback attempts |
| :--- | :--- | :--- | :--- | :--- |
| yaml off + variable | False / False | 1 run request, success | none | none |
| empty yaml | not printed (welcome banner shown) | success | `$DAGSTER_HOME/.telemetry/id.yaml`, `$DAGSTER_HOME/logs/event.log`, `~/.dagster/.telemetry/user_id.yaml` | none during this short run |

UNVERIFIED: network behaviour of the daemon and the webserver UI (not started); `dagster_shared` contains a PyPI version lookup whose callers were not traced.

## Task contract: P5-E1 (wave 2)

Owns `src/robosearch/orchestration/`, `configs/orchestration/`, `cli.py`, `api/`, `tests/unit/orchestration/`, `tests/unit/test_cli*.py`, `tests/unit/api/`, `tests/integration/test_orchestration.py`. Also performs the Phase 5 CLI and server wiring (its dependencies are therefore A2, B1, C1 and D1, not D1 alone):

| Wiring | From |
| :--- | :--- |
| `pass1 --backend mujoco\|mjx` and `--max-steps` (sets `Pass1Config.physics_backend` / `max_steps`; default: the config file) | ADR-0018 |
| `index --backend vespa` (passes `VespaIndexBackendFactory()` to `index_run`; remove the "Phase 5" refusal; `--export-vespa` keeps refusing) | ADR-0014 |
| server composition passes `backend_scorer_id(backend)` to `LTRReranker` (parameter added by A3: integrate after it) | ADR-0014 |
| `logs sync`; shipper in the server when `log_sink=clickhouse` | ADR-0016 |
| `serve` refuses a remote `lake_uri` with a clear message | ADR-0015 **[incomplete: Addendum 2026-12-01, item 7]** |

Acceptance:

1. `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/integration/test_orchestration.py -q` (timeout mark 900 s; `configs/orchestration/smoke.yaml` with 4 episodes and 1 rendered; needs the GUI session for Pass 2): the equality definition above, the negative control, a re-run doing no work, stage order, and telemetry (`telemetry_enabled` False; no `.telemetry` directory and no `logs/event.log` under the instance home or the test `HOME`).
2. `uv run --no-sync pytest tests/unit/orchestration tests/unit/test_cli.py tests/unit/test_layering_contracts.py tests/unit/api -q`; `uv run --no-sync lint-imports`.

## Follow-ups

- [ ] P5-DOC: how to start the schedule and the UI with telemetry off.

## Related

- Tasks: P5-01, P5-E1
- Spec sections: CLAUDE.md 2.1, 3.3, 7, 10.6
- Other ADRs: ADR-0007, ADR-0013

## Addendum 2026-12-01: what the implementation does after review

Derived from the tree after implementation, the review rounds and their fixes. The decision stands; the items below replace or complete the statements marked above. Paths are under `src/robosearch/` unless they start with `tests/` or `docs/`.

1. **Pass 2 shard rule** (`orchestration/evidence.py`). The renderer releases a claim once the catalog says the episode is rendered and never marks the shard done. For Pass 2, `done = min(done shards + released (idle) shards, rendered episodes of the run in the catalog)` and must equal the total; failed, claimed and stale shards never count. The other stages need every shard done. A stage without a run manifest or without any shard is a difference.
2. **Read-only commands.** Besides the four stages the package runs only `corpus fingerprint` and `corpus documents` (`READ_ONLY_COMMANDS`). `robosearch corpus documents RUN [--index-name N]` is new: it prints, as JSON layout 1, every annotated segment of the run fetched from the **local** index (fields and vectors), the index count and the manifest without `created_at` and `segment_count`, with the lake root replaced by `<lake>`; a document URI outside the lake is an error.
3. **`compare`** needs `--exit-codes-a` and `--exit-codes-b` (four each; they cannot be read back). Exit codes: 0 equal; 1 unequal, run failure or error; 2 usage or config error; 3 no equality claim. It refuses (exit 2) one data directory given twice, links and spelling variants included, and two runs over one data lake (local lakes by identity of the directory, remote ones by URI). Equality also requires equal manifest `schema_version`, `feature_spec_hash`, `corpus_name` and `vector_fields`, a non-empty index whose count equals the number of dumped documents, and bit-equal vectors (`-0.0` differs from `0.0`). Vectors count as mock only if every vector field of both manifests has provider `mock`; otherwise differing values are reported without a claim, while missing or differently sized vectors and every other difference still give unequal. A remote lake cannot be compared, because `corpus fingerprint` refuses it.
4. **Compute logs and redaction** (`orchestration/home.py`, `definitions.py`, `scrub.py`). Disabling telemetry is not enough: Dagster's compute logs store raw output with absolute paths. The written `dagster.yaml` also selects `NoOpComputeLogManager`; an existing `dagster.yaml` or `dagster.yml` that does not disable telemetry **and** select it is refused and not edited. The job itself refuses an instance with telemetry on or another compute log manager, also under other launchers. `DAGSTER_REDACT_USER_CODE_ERRORS=1` is set by the home preparation and, if unset, by the job resource. Stage output is scrubbed of secrets and absolute paths before it is echoed or persisted.
5. **Process groups and the lock** (`orchestration/stages.py`). The lock is taken by the job's `pipeline` resource, not by the runner, and its descriptor is inherited by each stage. Each stage leads its own process group, which is emptied before the call returns or raises (5 s grace, SIGTERM, 2 s, SIGKILL, 2 s). A process that left the group but still holds the output pipe (waited for 10 s) fails the stage and stops the chain; so does a group that cannot be emptied. SIGINT, SIGTERM and SIGHUP received on the main thread are forwarded to the group; an interrupted stage has up to 30 s to clean up before SIGKILL, and a second signal shortens that. At teardown the resource only closes its descriptor (`release(unlock=False)`), so a surviving process that holds it keeps the machine lock until it exits.
6. **Health and `serve --check`.** The orchestration adds no health endpoint. The Phase 5 server wiring added the log-mirror block to `/v1/health` and its line to `serve --check` (ADR-0016 addendum, item 3); the exit meaning of `--check` is unchanged.
7. **Remote lake.** `serve` (with or without `--check`) exits 2 before building the app, and `create_app` itself raises `RemoteLakeError` when no `media_roots` are passed, so `uvicorn robosearch.api.app:app` fails too. The messages name no URI.
8. **Wiring as built.** `pass1 --backend` and `--max-steps` add `-<backend>` and `-t<N>` to a derived run id when they differ from the config file. `index --backend vespa` passes the Vespa factory, and `--export-vespa` is refused.
9. **Residual risks.**
   - B-47: annotate's recovered path does not mark its shard done, so a run resumed after a kill can compare unequal although its data are fine.
   - B-49: a signal between two handler restores leaves handlers on the dead relay; SIGQUIT and signals off the main thread are not relayed; scrubbing leaks the tail of an unquoted path with spaces outside known roots and misses secrets that live only in `.env`.
   - A process that leaves the group **and** closes the pipe cannot be detected (`docs/plans/log-phase-5.md`, P5-E1 fix round 1).
10. **Open.** The user documentation for the schedule and UI is not in `docs/` yet (follow-up P5-DOC). The daemon and webserver have still not been exercised.

Evidence: `tests/integration/test_orchestration.py` (scheduled run equal to manual, repeat run writes no lake file, other seed unequal, telemetry off, no absolute path in the Dagster home, no non-loopback connection), `tests/unit/orchestration/`. `docs/plans/log-phase-5.md` (P5-E1, fix round 1) records the orchestration test passing.
