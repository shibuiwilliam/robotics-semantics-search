# Handoff: resume here

Back to the hub: [PLAN.md](../../PLAN.md). State as of **2026-12-01**, updated during the second session of that day. The orchestrator rewrites this file at the end of each session; task status lives in the task boards, history in the logs.

## 1. Where the project stands

| Phase | Gate | State |
| :--- | :--- | :--- |
| 0 to 2 | G0, G1, G2 | passed (2026-11-28) |
| 3 | G3 | **not closed**: quality side passes under `adr-0012-rev1`, latency never measured validly |
| 4 | G4 | **FAIL** (D-041): the served models were demoted automatically; a second iteration is open (D-048) |
| 5 | G5 | closed 2026-12-01 without `P5-B2`, which the user dropped (D-047) |

- **Serving:** all four ranking profiles serve RRF.
- **Task board:** run `python3 scripts/plan_status.py`. The work in hand is `P4-13` to `P4-17` in [tasks-phase-4.md](tasks-phase-4.md). `P4-12` is done: read [phase4-iteration-2.md](../phase4-iteration-2.md) first. `P4-13` waits for the user's decisions Q-10 to Q-12 in [risks.md](risks.md).
- **Git:** `main` and `phase-2-annotation-search` are at `1f29c65` (merged by fast-forward on 2026-12-01, pushed). New work is on branch `phase-4-iteration-2` (committed and pushed on the user's request, not merged). CI runs only when started by hand (`workflow_dispatch`).

## 2. Blocked rows

| Rows | Why | What unblocks them |
| :--- | :--- | :--- |
| `P3-14` | not every profile beats RRF on both label tiers; scene and sim serve RRF (ADR-0012) | a later user decision |
| `P4-13` | the user's decisions Q-10 to Q-12 | answers in a session |
| `G3`, `P4-00` | no latency measurement with host load at or below 2.0; **the user said to wait** | the user asks for the run (section 5) |

`G4` is TODO: it depends on `P4-17` and on `G3` (D-039).

## 3. Rules of the second iteration (D-048)

- Gate rules, label rules, leakage masks, `ship.yaml` and SLA numbers change only by the user's decision.
- Develop on bench-medium train and val only (its test split is burned). Stored reports of the closed gate sets may be read for diagnosis, disclosed; no new scoring or look on them.
- The verdict comes from a new registered fresh set. Ask the user before long jobs (CLAUDE.md section 11).
- Restoring a demoted model is the user's action (`robosearch promote rollback --profile <p> --restore-demoted`).

## 4. Resume procedure

1. Read this file and the last lines of [log-phase-5.md](log-phase-5.md); run `python3 scripts/plan_status.py`.
2. Restore the environment. The extras must be installed together: a plain `uv sync --extra ml-local` removes the others.

   ```bash
   brew install libomp ffmpeg
   git submodule update --init third_party/mujoco_menagerie
   uv sync --extra ml-local --extra vespa --extra s3 --extra clickhouse --extra orchestration --extra mjx
   ```

3. Check the tree without any service:

   ```bash
   uv run --no-sync ruff check src tests scripts
   uv run --no-sync ruff format --check src tests scripts
   uv run --no-sync pyright
   uv run --no-sync lint-imports
   uv run --no-sync pytest tests/unit -q
   uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/integration -q
   uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/sim_smoke -q
   uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/ranking_eval -q
   uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/ui -q -m ui
   ```

4. Only when the optional services are needed. Ask the user before `docker compose up` (CLAUDE.md section 11; the approval D-043 was given for the Phase 5 work). Setup details: [phase5-scaleout.md](../phase5-scaleout.md).

   ```bash
   docker compose --profile vespa --profile s3 --profile clickhouse up -d --wait
   uv run --no-sync python scripts/vespa_deploy.py deploy --layout 16,8,8,8,8
   uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/integration -q -m vespa
   uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/integration -q -m s3
   uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/integration/test_clickhouse_logs.py -q -m clickhouse
   uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- uv run --no-sync pytest tests/sim_smoke/test_pass1_mjx.py -q -m mjx
   docker compose --profile vespa --profile s3 --profile clickhouse down
   ```

### Last verified results (2026-12-01, tree of the Phase 5 commit)

| Check | Result |
| :--- | :--- |
| ruff, format, pyright, lint-imports | clean, 785 files, 0 errors, 11 contracts kept |
| unit | 10798 passed, 3 skipped, 13 xfailed (about 11 min) |
| integration | 848 passed, 1 xfailed |
| sim_smoke | 86 passed |
| ranking_eval | 56 passed, 1 skipped (G3 report not set) |
| ui | 9 passed |
| `-m vespa` / `-m s3` / `-m clickhouse` | 391 / 31 / 22 passed |
| `-m mjx` | 42 passed, 1 strict xfail (contact quantities, D-045) |
| `bench-tiny` fingerprint | `4627f797870d8fa31eab8915788babda3ac769e77234aec180aef6b845d94eaa` |

This run covers `1f29c65`; its later edits were documents and `.gitignore` only.

## 5. Closing G3 (only when the user asks)

The script waits up to 6 h for load at or below 1.5, then measures from a frozen code snapshot, so later code changes do not affect what is measured. It is local to this machine (gitignored, with this checkout's absolute path in it).

```bash
caffeinate -dimsu bash data/reports/p3-24/wait_latency.sh
uv run --no-sync robosearch eval verdict --report data/reports/p3-eval/p3-eval-cf330fdf543c/report.json --rule adr-0012-rev1 --write
ROBOSEARCH_G3_REPORT=data/reports/p3-eval/p3-eval-cf330fdf543c/report.json ROBOSEARCH_G3_RULE=adr-0012-rev1 uv run --no-sync pytest tests/ranking_eval/test_ranking_gate.py
```

Details and the approved deviations: [phase3-ltr.md](../phase3-ltr.md).

## 6. State that exists only on this machine

None of this is in git. Do not delete anything under `data/` or any volume without the user's approval.

- `data/` (about 18 GB): corpora, indexes, models, search logs and reports, including the G3 run, the latency script with its snapshot, the P4-12 scripts and raw output in `data/reports/p4-12/` (`iso/`, about 230 MB, is scratch), and the Phase 5 raw measurements in `data/reports/p5/` (`work/`, 1.4 GB, is scratch). `data/reports/p5/report.md` was never written; the numbers are in [benchmarks.md](../benchmarks.md).
- Docker volumes `robosearch_vespa-var` (about 5 GB; holds an empty production schema and the test schema), `robosearch_s3-data` and `robosearch_clickhouse-data`. All project containers are removed; the pulled images remain.
- `.venv` with all extras.
- `third_party/mujoco_menagerie` shows 6 modified files in its working copy (documents, two Python scripts and a notebook). The pinned commit `79a68d4` is unchanged; the changes predate the Phase 5 commit, their origin was not investigated, and they are not committed.

## 7. Known limits to keep in mind

- Phase 5 is narrower than the CLAUDE.md wording (D-044, D-045): MJX covers Franka box scenes only and its contact signals are not interchangeable with reference data; Vespa serving is not wired; the S3 lake excludes export, media streaming and corpus build; the Dagster daemon and webserver were never started.
- One lake can hold reference and MJX episodes and nothing downstream filters them: resolve B-54 before using MJX data for labels or training.
- The live ClickHouse mirror raised search p99 (B-55). Vespa end-to-end search was slower than the local backend. A cold DTW read from S3 was about 10 times slower.
- Parity and backfill checks in P5 read the collected logs under `data/logs/collect`, which likely include test-fold queries; no labels or metrics were read.
- Open findings are in [backlog.md](backlog.md): B-30 to B-43 from Phases 3 and 4, B-44 to B-57 from Phase 5.
