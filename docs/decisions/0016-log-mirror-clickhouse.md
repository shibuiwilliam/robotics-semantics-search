# ADR-0016: ClickHouse as an optional mirror of the local serving logs

- **Status:** accepted
- **Date:** 2026-11-30
- **Owner task:** P5-01 (implemented by P5-D1; wired by P5-E1)

## Context

CLAUDE.md 3.3 and 7 allow ClickHouse for search logs. The local Parquet search log (`ltr/feature_logger.py`) and feedback log (`ltr/feedback_log.py`) are the source of truth (invariant 1) and training reads them. A sink failure must never break serving or lose the local log.

## Options considered

1. **Write to ClickHouse from the logger instead of, or in the same transaction as, Parquet.** Couples serving to a server; rejected.
2. **Mirror published local partitions: a bounded asynchronous live hook plus idempotent backfill (chosen).** The network is only ever behind a queue of file paths, and anything dropped is still on disk.
3. **Periodic backfill only.** Simplest; kept as the recovery path and sufficient alone, but gives no near-real-time view.

## Decision

Option 2. Contracts: `schemas/logsink.py` (`LogKind`, `LogPosition`, `LogEntry`, natural keys, duplicate rules), `ltr/base.py` (`LogSink`, `PartitionListener`, `PartitionShipper`, `ShipperStats`), `LogSinkError`.

### Hooks and delivery

- `FeatureLogger(..., on_partition: PartitionListener | None = None)` and the feedback log's constructor gain the same keyword. It is called after `atomic_write` returned, outside any lock of the writer, wrapped so that every exception is swallowed and counted. `None` (default) leaves behaviour unchanged.
- `ltr/log_sink.py`: `LogShipper(sink, *, max_pending=256, retries, backoff_sec)` (one daemon thread; `submit` is `put_nowait`) **[outdated: Addendum 2026-12-01, item 5]**; `read_partition_entries(kind, path) -> list[LogEntry]` (reuses the existing Arrow readers; the position is the date directory, file name and row index); `backfill(sink, *, search_root, feedback_root, kinds=None, date_from=None, date_to=None) -> BackfillReport` (partitions, rows, failed partition names, skipped partitions such as another `FEATURE_SPEC`). Backfill sends every visible partition; resending is harmless, so it keeps no ledger.
- `ltr/clickhouse_sink.py`: `ClickHouseLogSink(settings_options, *, table_prefix="rs_")` and `ClickHouseLogSink.from_settings(settings)`; the only importer of `clickhouse_connect` (contract C9). Connect lazily; connect timeout 2 s. **[incomplete: Addendum 2026-12-01, items 1, 5, 6]**
- Wiring (P5-E1): the server builds a shipper only when `ROBOSEARCH_LOG_SINK=clickhouse` and passes `shipper.submit`; shutdown order is loggers, then shipper (bounded). `robosearch logs sync` runs `ensure_schema` and `backfill`. A sink that cannot be constructed logs one scrubbed warning and the server starts without it. **[incomplete: Addendum 2026-12-01, items 2, 3, 7]**

### Tables (`<prefix>search_queries`, `search_features`, `search_impressions`, `search_assignments`, `feedback_events`)

Engine `ReplacingMergeTree`, no version column. Every table has `ts DateTime64(6,'UTC')` (from the integer microseconds), `src_dt Date`, `src_file String`, `src_row UInt32`; `ORDER BY (<natural key columns>, ts, src_dt, src_file, src_row)`, so only a re-sent row collapses and every distinct local row is kept.

| Table | Natural key | Further columns |
| :--- | :--- | :--- |
| queries | `query_id` | `ranking_profile`, `model_version Nullable(String)`, `feature_spec_hash`, `query_vectors_ref Nullable(String)`, `record_json` |
| features | `query_id, candidate_id` | `ranking_profile`, `model_version Nullable`, `rank_pre_postprocess UInt32`, `rank_displayed Nullable(UInt32)`, `feature_spec_hash`, `features Map(String, Float64)`, `candidate_json` |
| impressions, assignments | `query_id` | `ranking_profile`, `model_version Nullable`, `record_json` |
| events | `event_id` | `query_id`, `segment_id`, `record_json` |

Reads always use `FINAL`, then resolve duplicates per `LOG_DUPLICATE_RULES` over `(ts, src_dt, src_file, src_row)`. When using `argMax`/`argMin`, wrap values in `tuple(...)`: a bare `argMax` skips NULL and returns an older `rank_displayed`. **[outdated: Addendum 2026-12-01, item 4]** `record_json` is authoritative (features: rebuilt from the columns and re-validated). Query vectors are not mirrored. The mirror holds query texts: the loopback-only default applies.

## Consequences

- A dropped or failed partition is invisible in ClickHouse until the next backfill; `ShipperStats` and the CLI report show it.
- Changing `FEATURE_SPEC` needs no table migration (map column plus hash).
- No retention or TTL is configured.

## Measurements / evidence

`ch_probe.py` (P5-01 session scratch) under the heavy lock, server 26.11.5.8, clickhouse-connect 1.13.0, 2026-11-30.

| Observation | Result |
| :--- | :--- |
| same 2000 rows inserted three times: `count()` / `count() FINAL` | 6000 / 2000 |
| float64 map values incl. denormal, max double, `-0.0`, `nextafter` | bit-exact |
| integer microsecond timestamps, NULLs, JSON text with Japanese | exact |
| `argMax(rank_displayed, ...)` when the latest row is NULL | returns the older 99; `argMax(tuple(...)).1` returns NULL |
| closed port | `OperationalError` after 0.01 s (the driver also logs "Unexpected Http Driver Exception") |
| wrong password | `DatabaseError`; the password is not in the message |

UNVERIFIED: behaviour against a server that accepts the connection and never answers (D1 tests it with a local stub socket). **[outdated: Addendum 2026-12-01, item 8]**

## Task contract: P5-D1 (wave 1)

Owns `ltr/log_sink.py`, `ltr/clickhouse_sink.py`, `ltr/feature_logger.py`, `ltr/feedback_log.py`, `ltr/_logging/`, `ltr/_feedback/`, `tests/unit/ltr/test_log_sink*.py` and the logger and feedback-log tests there, `tests/integration/test_clickhouse_logs.py`. Must not touch `ltr/ranker.py`, `ltr/_export/`, `api/`, `cli.py`.

Acceptance:

1. Round trip (`clickhouse`): write queries, features (including a later row adding `rank_displayed` and one overriding it with NULL), impressions, assignments and events (including a duplicate `event_id`) with the real writers into a temporary directory; deliver live AND backfill twice; for every kind `sink.read` equals what the local readers return (same keys, equal records, floats bit-exact) and `count` equals the number of local keys. Tables use a random prefix and are dropped afterwards. Command: `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/integration/test_clickhouse_logs.py -m clickhouse -q` (the test sets `ROBOSEARCH_CLICKHOUSE_USER` / `_PASSWORD` to the compose development values).
2. Failure isolation (no server needed, in `tests/unit/ltr`): sink on a closed port, sink that raises, sink that hangs, full queue: `log_query`, `log_candidates`, `record_impression`, `record_events`, `flush`, `close` return as without a mirror (hang test bounded by an explicit time limit), local reads are complete, counters show the failure, and a later backfill into a working fake delivers everything.
3. `uv run --no-sync pytest tests/unit/ltr -q` and `uv run --no-sync lint-imports`.

## Follow-ups

- [ ] P5-EV: backfill the existing local logs and compare counts.

## Related

- Tasks: P5-01, P5-D1, P5-E1
- Spec sections: CLAUDE.md 3.2 (step 4), 3.3, 8 (invariants 1, 6, 14)
- Other ADRs: ADR-0013

## Addendum 2026-12-01: what the implementation does after review

Derived from the tree after implementation, the review rounds and their fixes. The decision stands; the items below replace or complete the statements marked above. Paths are under `src/robosearch/` unless they start with `tests/` or `docs/`.

1. **Schema gate on writes** (`ltr/clickhouse_sink.py`). Before its first insert, and again after any failed operation, `write` itself runs the `ensure_schema` check, which creates missing tables and verifies columns, engine and sorting key. While any existing table is incompatible every write fails and no row is sent to any table. A check overtaken by a concurrent failure does not count. A table replaced from outside while no operation fails is noticed only at the next check.
2. **Exit flush** (`ltr/log_sink.py`, `ltr/_logging/notify.py`). `atexit` order follows import order, so the shipper's handler, if any shipper is still open, first flushes the writers that have a listener (a budget of about 5 s in total; each writer waits at most half of what remains per internal wait), then closes each shipper with 2 s, after which queued partitions are counted as failed and the daemon thread is joined for 0.1 s. The writers stay open for their own exit handlers; what a later handler logs is written locally and reaches the mirror only by backfill. Tests bound the exit with a hung mirror and with a stalled local disk (`tests/unit/ltr/test_log_sink_exit.py`).
3. **Health field.** `/v1/health` carries `serving.log_mirror`: `configured`, `active`, `note` (scrubbed reason when off) and the shipper counters `stats`. `robosearch serve --check` prints a mirror line when one is configured.
4. **Duplicate resolution** uses `FINAL ... ORDER BY <key>, <order columns ascending or descending> LIMIT 1 BY <key>` instead of `argMax` / `argMin`; it keeps a NULL `rank_displayed`. `count` is `uniqExact` over the natural key. A read raises rather than returning less when it meets rows of another `FEATURE_SPEC` (restrict `query_ids`) or a row that does not validate.
5. **Options and defaults.** `ClickHouseLogSink(settings_options, *, table_prefix="rs_", allow_remote=False, connect_timeout_sec=2, send_receive_timeout_sec=30, insert_batch_rows=10000)`; the prefix must be an identifier or empty; inserts are synchronous (`async_insert` 0); a row whose date or timestamp the column types cannot hold exactly is refused. `LogShipper` defaults are `max_pending=256`, `retries=2`, `backoff_sec=0.5`; only `LogSinkError` is retried; `submit` appends to a bounded queue under a lock, does no I/O and never raises. `backfill` also takes `batch_rows` (default 5000).
6. **Where data can go.** Client options other than host, port, secure, database, username and password are refused; a non-loopback host needs `allow_remote`. For a loopback host the sink uses its own connection pool that ignores the proxy variables of the environment and follows no redirect. Errors name operation, table, driver exception type and numeric server code, never the server's text.
7. **Server wiring** (`api/serving.py`, `wire_mirror`). Only with `ROBOSEARCH_LOG_SINK=clickhouse`. The tables are prepared in a daemon thread, so startup waits for no server. A caller-injected sink or reranker gets no listener. Shutdown: reranker, feature logger, feedback sink, then the shipper (bounded), then the mirror sink. The feedback sink calls the listener for events on the recording thread after releasing its lock, for other kinds from the writer or closing thread.
8. **Closed and open points.** A server that accepts and never answers is covered (`test_server_that_never_answers_fails_within_the_timeout`, `test_clickhouse_sink_against_a_server_that_never_answers`). Open, pre-existing (B-44): `FeatureLogger.flush()` returns `True` when the writer thread dies with a `BaseException` during the forced flush, although nothing was written.

Evidence: `tests/unit/ltr/test_log_sink*.py`, `tests/unit/ltr/test_clickhouse_sink*.py`, `tests/integration/test_clickhouse_logs.py`. `docs/plans/log-phase-5.md` (P5-D1, fix round 1) records 22 `clickhouse` tests passing.
