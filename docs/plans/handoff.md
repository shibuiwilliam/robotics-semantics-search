# Handoff: resume here

Back to the hub: [PLAN.md](../../PLAN.md). State as of **2026-12-04 evening**. The orchestrator rewrites this file at the end of each session; task status lives in the task boards, history in the logs.

## 1. Where the project stands

| Phase | Gate | State |
| :--- | :--- | :--- |
| 0 to 2 | G0, G1, G2 | passed (2026-11-28) |
| 3 | G3 | **passed 2026-12-04**: ADR-0012 rev1 quality verdict on `p3-eval-cf330fdf543c` plus one valid latency block under rule `adr-0020-v1` (ADR-0020; D-059 to D-061); gate test 24 passed |
| 4 | G4 | **passed 2026-12-04** in the second iteration (single counted look on `b4584d01a1d85edc`: PASS rev1 plus Z, promoted; negative control refused; final gates green); the first run's FAIL (D-041) stays in the record |
| 5 | G5 | closed 2026-12-01 without `P5-B2`, which the user dropped (D-047) |

- **Serving:** `sensor_anomaly_debug` serves its LTR model (`robosearch-ltr-sensor_anomaly_debug:2ee6fc06719d`, promoted 2026-12-04); `training_data_mining` (RRF only, D-050), `scene_discovery` and `sim_config_match` serve RRF. A running server needs a restart to pick up the pointer.
- **Task board:** run `python3 scripts/plan_status.py`. Every row of Phases 0 to 5 is DONE or DROPPED except as the board shows. Open follow-ups are backlog items B-58 to B-64 (B-64: whether to lift the ADR-0019 D-1 `bench-medium` guards now that G3 is closed — a user decision).
- **Git:** branch `phase-4-iteration-2` (all Phase 4 second-iteration and ADR-0020 work, commit `0806428`) was fast-forward merged into `main` on 2026-12-05 and both are pushed; `phase-2-annotation-search` stays at `1f29c65`. On 2026-12-05 the Japanese blog post (`blog/blog.ja.md` with `blog/ja.imgs/`) was committed to `main` to prepare the repository for public release (the English draft stays gitignored). Commit, push and merge only when the user asks. CI runs only when started by hand (`workflow_dispatch`).

### What happened on 2026-12-04 (details in log-phase-5.md and decisions-2.md)
1. The v2 latency wait (load average <= 1.5) never started in 5 h; stopped.
2. User decisions: D-058 (P4-16/P4-17 before the G3 latency run; ADR-0019 Addendum 2026-12-04), D-059/D-060 (G3 validity rule replaced by ADR-0020 option B), D-061 (threshold 0.40 instead of 0.25 after a calibration probe gave 0.235 to 0.257 at idle).
3. `P4-16`: `bench-gate2` built and indexed, Tier 1 `g2-s5101-c2a8d841d-f4d28aaad-q300`, gate-v2 Tier 2 checked, smoke PASS, eval set `b4584d01a1d85edc` registered.
4. `P4-17`: counted look `p4-gate-a2284f834012` PASS (A: Tier 1 NDCG@10 +0.074 [+0.045, +0.105], MRR +0.092 [+0.039, +0.146]; Tier 2 no harm; Z: all four comparisons pass, 0 of 99 nulls at or above the candidate) and promoted; negative control `p4-gate-6f025607301c` refused; replay reproduced the digest.
5. ADR-0020 implemented by dev-ltr, reviewed (1 major, 2 minor, 5 nits; all fixed in one cycle), manifests regenerated (old ones kept as `*.pre-adr0020*`).
6. G3 evidence run (`data/reports/p3-24/wait_latency_v3.sh evidence`) attached on attempt 1: p95 155 / 202 / 58 ms (scene / anomaly / sim, all met), mining 107 ms reported, DTW warm 136 ms (met). Disclosure: the scene pre-window busy mean 0.376 would have failed the original 0.25.
7. Final full gates green (log `data/reports/p4-iter2/logs/final-gates-2.log`).

### First steps of the next session
1. Phase 6 is COMPLETE (G6 passed 2026-12-05; evidence `data/reports/p6/g6.md`, board `tasks-phase-6.md`, guide `docs/phase6-scenarios.md`). All Phase 6 work is uncommitted on `main`; commit only when the user asks.
2. Follow-ups only on the user's request: backlog B-58 to B-74 (B-64 needs a decision; B-65..B-74 are Phase 6 follow-ups).

## 2. Blocked rows

None.

## 3. Rules of the second iteration (D-048)

- Gate rules, label rules, leakage masks, `ship.yaml` and SLA numbers change only by the user's decision.
- Develop on bench-medium train and val only (its test split is burned). Stored reports of the closed gate sets may be read for diagnosis, disclosed; no new scoring or look on them.
- The verdict comes from a new registered fresh set. Ask the user before long jobs (CLAUDE.md section 11).
- `training_data_mining` is served by the quality filter plus RRF and is outside G4 (D-050). Local jobs up to 2 h and 20 GB are approved, with no API (D-051). One counted look on a new fresh set; a failure is recorded, not re-judged.
- Until G3 is closed, leave `configs/ltr/ship.yaml`, the bench-medium lake and index, the Tier 1 qrels `g2-s42-c251d80c1-fdb0bf2b0-q1000`, Tier 2 `queries/v1` and `qrels/v5` and the evidence run directory unchanged.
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

## 5. Closing G3 (after the development work, D-053)

The inputs are frozen, so the run does not depend on the unfinished development work; any quiet period without other heavy jobs works (for example overnight). The preflight of 2026-12-01 passed: all four profiles ran from the frozen inputs in about 15 min (mostly waiting for the load to settle), nothing was attached and the evidence `report.json` was unchanged (`data/reports/p3-24/preflight_v2.log`). The script waits up to 6 h for load at or below 1.5 and no running pytest of any project, then measures. Code, configs, models and the Tier 1 version are frozen (`g3_snapshot/`, `g3_models/`). Ask the user to stop other work and keep the machine on power; never stop other projects' processes. The older `wait_latency.sh` is kept but does not pin the Tier 1 version or the models.

```bash
bash data/reports/p3-24/wait_latency_v2.sh preflight   # limited smoke run, never attached
caffeinate -dimsu bash data/reports/p3-24/wait_latency_v2.sh evidence
uv run --no-sync robosearch eval verdict --report data/reports/p3-eval/p3-eval-cf330fdf543c/report.json --rule adr-0012-rev1 --write
ROBOSEARCH_G3_REPORT=data/reports/p3-eval/p3-eval-cf330fdf543c/report.json ROBOSEARCH_G3_RULE=adr-0012-rev1 uv run --no-sync pytest tests/ranking_eval/test_ranking_gate.py
```

Details and the approved deviations: [phase3-ltr.md](../phase3-ltr.md).

## 6. State that exists only on this machine

None of this is in git. Do not delete anything under `data/` or any volume without the user's approval.

- `data/` (about 18 GB): corpora, indexes, models, search logs and reports, including the G3 run, the latency script with its snapshot, the P4-12 scripts and raw output in `data/reports/p4-12/` (`iso/`, about 230 MB, is scratch), and the Phase 5 raw measurements in `data/reports/p5/` (`work/`, 1.4 GB, is scratch). `data/reports/p5/report.md` was never written; the numbers are in [benchmarks.md](../benchmarks.md).
- Docker volumes `robosearch_vespa-var` (about 5 GB; holds an empty production schema and the test schema), `robosearch_s3-data` and `robosearch_clickhouse-data`. All project containers are removed; the pulled images remain.
- `data/reports/p3-24/`: `wait_latency_v2.sh`, the frozen snapshot and models (`g3_snapshot/`, `g3_models/` with their `.sha256` files). `data/reports/p3-eval/p3-eval-cf330fdf543c/` is the G3 evidence.
- `.venv` with all extras.
- `third_party/mujoco_menagerie` shows 6 modified files in its working copy (documents, two Python scripts and a notebook). The pinned commit `79a68d4` is unchanged; the changes predate the Phase 5 commit, their origin was not investigated, and they are not committed.

## 7. Known limits to keep in mind

- Phase 5 is narrower than the CLAUDE.md wording (D-044, D-045): MJX covers Franka box scenes only and its contact signals are not interchangeable with reference data; Vespa serving is not wired; the S3 lake excludes export, media streaming and corpus build; the Dagster daemon and webserver were never started.
- One lake can hold reference and MJX episodes and nothing downstream filters them: resolve B-54 before using MJX data for labels or training.
- The live ClickHouse mirror raised search p99 (B-55). Vespa end-to-end search was slower than the local backend. A cold DTW read from S3 was about 10 times slower.
- Parity and backfill checks in P5 read the collected logs under `data/logs/collect`, which likely include test-fold queries; no labels or metrics were read.
- Open findings are in [backlog.md](backlog.md): B-30 to B-43 from Phases 3 and 4, B-44 to B-57 from Phase 5.
