# Handoff: resume here

Back to the hub: [PLAN.md](../../PLAN.md). State as of **2026-12-23** (Phase 8 gate G8 passed; Phase 7 paid runs E5 and the closing wait for the user; sections 3 to 7 below are older and still valid). The orchestrator rewrites this file at the end of each session; task status lives in the task boards, history in the logs.

## 1. Where the project stands

| Phase | Gate | State |
| :--- | :--- | :--- |
| 0 to 2 | G0, G1, G2 | passed (2026-11-28) |
| 3 | G3 | **passed 2026-12-04**: ADR-0012 rev1 quality verdict on `p3-eval-cf330fdf543c` plus one valid latency block under rule `adr-0020-v1` (ADR-0020; D-059 to D-061); gate test 24 passed |
| 4 | G4 | **passed 2026-12-04** in the second iteration (single counted look on `b4584d01a1d85edc`: PASS rev1 plus Z, promoted; negative control refused; final gates green); the first run's FAIL (D-041) stays in the record |
| 5 | G5 | closed 2026-12-01 without `P5-B2`, which the user dropped (D-047) |
| 6 | G6 | **passed 2026-12-05** (lean scope D-063; evidence `data/reports/p6/g6.md`) |
| 7 | G7 | **in progress** (D-071 to D-075): embodied reasoning with Gemini Robotics ER 2; core code rows DONE and reviewed 2026-12-19; paid runs of 2026-12-20/21 done and analysed (ledger $73.99: ER-Sim-Bench base run, audit, judge overlap and pilot, caption and agent pilots), trust policy `P7-A9` accepted 2026-12-21; further paid runs wait for Q-16 approvals |

- **Serving:** `sensor_anomaly_debug` serves its LTR model (`robosearch-ltr-sensor_anomaly_debug:2ee6fc06719d`, promoted 2026-12-04); `training_data_mining` (RRF only, D-050), `scene_discovery` and `sim_config_match` serve RRF. A running server needs a restart to pick up the pointer.
- **Task board:** run `python3 scripts/plan_status.py`. Every row of Phases 0 to 5 is DONE or DROPPED except as the board shows. Open follow-ups are backlog items B-58 to B-64 (B-64: whether to lift the ADR-0019 D-1 `bench-medium` guards now that G3 is closed — a user decision).
- **Git:** branch `phase-4-iteration-2` (all Phase 4 second-iteration and ADR-0020 work, commit `0806428`) was fast-forward merged into `main` on 2026-12-05 and both are pushed; `phase-2-annotation-search` stays at `1f29c65`. On 2026-12-05 the Japanese blog post (`blog/blog.ja.md` with `blog/ja.imgs/`) was committed to `main` to prepare the repository for public release (the English draft stays gitignored). Commit, push and merge only when the user asks. CI runs only when started by hand (`workflow_dispatch`). **Update 2026-12-18:** Phase 6 is committed on `main` (`a24876d`), followed by the README rewrite (`80b008c`); uncommitted on `main`: blog edits and new blog images, `docs/phase6-scenarios.md`, `ENHANCEMENT.md` and the Phase 7 planning edits (CLAUDE.md, `docs/spec/**`, PLAN.md, `docs/plans/**`).

### What happened on 2026-12-04 (details in log-phase-5.md and decisions-2.md)
1. The v2 latency wait (load average <= 1.5) never started in 5 h; stopped.
2. User decisions: D-058 (P4-16/P4-17 before the G3 latency run; ADR-0019 Addendum 2026-12-04), D-059/D-060 (G3 validity rule replaced by ADR-0020 option B), D-061 (threshold 0.40 instead of 0.25 after a calibration probe gave 0.235 to 0.257 at idle).
3. `P4-16`: `bench-gate2` built and indexed, Tier 1 `g2-s5101-c2a8d841d-f4d28aaad-q300`, gate-v2 Tier 2 checked, smoke PASS, eval set `b4584d01a1d85edc` registered.
4. `P4-17`: counted look `p4-gate-a2284f834012` PASS (A: Tier 1 NDCG@10 +0.074 [+0.045, +0.105], MRR +0.092 [+0.039, +0.146]; Tier 2 no harm; Z: all four comparisons pass, 0 of 99 nulls at or above the candidate) and promoted; negative control `p4-gate-6f025607301c` refused; replay reproduced the digest.
5. ADR-0020 implemented by dev-ltr, reviewed (1 major, 2 minor, 5 nits; all fixed in one cycle), manifests regenerated (old ones kept as `*.pre-adr0020*`).
6. G3 evidence run (`data/reports/p3-24/wait_latency_v3.sh evidence`) attached on attempt 1: p95 155 / 202 / 58 ms (scene / anomaly / sim, all met), mining 107 ms reported, DTW warm 136 ms (met). Disclosure: the scene pre-window busy mean 0.376 would have failed the original 0.25.
7. Final full gates green (log `data/reports/p4-iter2/logs/final-gates-2.log`).

### First steps of the next session (rewritten 2026-12-23)
**State in one paragraph.** Phase 7: 66 of 73 rows DONE; open: `P7-E5` (DOING: **E5c plan stage DONE 2026-12-23**, 286 of 400 plans accepted, $4.2565, D-101; **E5b agent experiment DEFERRED by the user, not run** (D-101); `bench-erplan` Pass 1, Pass 2, annotate and index still to build, no API, heavy lock), `P7-E6`, `P7-EV`, `P7-DOC`, `P7-RPT`, gate G7. `P7-K2` is DONE and INCONCLUSIVE (D-097): the Coder text judge is near constant (87 percent grade 3), NDCG@10 overlay minus base +0.0173 [+0.0040, +0.0305] but the judge fails its validity check (QWK 0.07 against ER on 154 shared pairs); report `data/reports/p7/k2/analysis/report.md`; the overlay index `bench-diverse-er` exists (no serving). Phase 8 (lite first iteration): **gate G8 PASSED 2026-12-23 (D-100)**: 11 of 11 checks (`data/reports/p8/g8_accept.py`, output `data/reports/p8/g8/`), all 29 rows are DONE except none open besides the closing review. Results: counted look on `casp-v1` (60 tasks): oracle 60/60, P 44/60, B4 18/60, B1 4/60; H1 +55.6 points [+37.0, +74.4] label SUPPORTED at pilot scale but NOT a confirmed result (P saw the task `params`, counted B4 did not; B4's turn cap bound in 23 of 60 tasks); post-hoc supplement (D-099) B4 with params 26/60, P minus B4 +42.2 [+20.0, +65.2]; H6 no violation. Reports: `data/reports/p8/x5/{report.md,supp/report.md}`, guide `docs/phase8-code-as-search-policies.md`, benchmarks section. **Nothing is committed** (a very large uncommitted tree: Phases 6 doc edits, 7 and 8 code, tests, docs). Final gates of 2026-12-23: ruff, format, pyright 0, lint-imports 16 kept, unit 17,635 passed plus the 4 layering tests fixed afterwards (116 passed), integration 1,006 passed (1 xfailed), sim_smoke 191 passed.

**Money:** ledger sum of usage rows $116.9368 after E5c (D-101), cumulative user ceiling $150 (D-093): $33.06 left; E5b ($25.58 expected, ceiling about $32) would still fit but is deferred and needs the user's go again. Phase 8 used no API.

**Phase 8 model time:** about 125 of the 240 minute cap (D-096), `data/reports/p8/probe/envelope.md`.

**Do first next session (no approval needed):** `python3 scripts/plan_status.py`; (committed and pushed 2026-12-23: b1f592c, 503e5d8, 7d0c65d, 407aa5f; detailed reports written in `docs/reports/phase7-report.ja.md` and `phase8-report.ja.md`); then the Phase 7 free work: `P7-E6` waits for E5; `P7-EV`/`P7-DOC`/`P7-RPT`/G7 wait for E5 and the user's closing review. A scale-up of Phase 8 (backlog B-98) is a user decision; the fix list is in the X5 report (equal inputs for B4, larger B4 turn cap, equal tuning rounds, more templates, a second generator).

**Status after D-101 (2026-12-23): E5c below is DONE and E5b is DEFERRED by the user (needs a new go); the next free work is `corpus build bench-erplan --stage pass1|pass2`, annotate and index.** Original text, approved per run (each needs its fresh dry run printed first, D-093): `P7-E5` E5b: `robosearch er agent dry-run` then `ROBOSEARCH_API_BUDGET_USD=<ledger total + max-usd> uv run python scripts/heavy_lock.py -- uv run robosearch er agent run --allow-api --confirm-estimate 25.5770` (100 pairs; heavy lock; it opens the local index with the writer lock, so nothing else may use the index; stop rule after 12 pairs: invalid-call rate above 30 percent or cost per pair above 1.5 x the estimate: if it trips, ask the user; the prompt set `er-agent-v1` sha256 03ce572f6737... stays unchanged; do not read success rates before the run is complete); then E5c `er plan dry-run` ($4.32 expected) and `er plan run`, then `corpus build bench-erplan --stage pass1|pass2` under the heavy lock (hours), `P7-E6`, `P7-EV`, `P7-DOC`, `P7-RPT`, G7.

**What waits for the user:**
1. **Phase 8 closing review:** ADR-0024 D-15 and D-17 status words (proposed to confirmed; the scorer rules were confirmed in D-098, the architect sets the words), the interpretation of the SUPPORTED label with the input-difference finding, whether to scale up (B-98).
2. **Phase 7 closing review:** accept or amend ADR-0023 addenda A-59 to A-69 (media trust, the K2 Coder judge); the audit decisions B-85 (relabel shelf/stack drops), B-86 to B-88, B-91 (rangefinder ray).
3. **Not approved, not run:** prompt-fix reruns and ER ablations, the rest of visual-v1 (4,050 pairs, about $65), any batch run, a larger or API generator for Phase 8.
4. **Deleting under `data/`:** regenerating the base-run ER-Sim-Bench report with the accepted policy needs the deliberate removal of the old `report.json` and `report.md`; scratch dirs `data/reports/p7/media/analysis/__pycache__`, `data/reports/p8/**/__pycache__`, the dev run dirs `data/runs/casp-p8-*` (kept as the record of the tuning history), the mock label partition `data/labels/tier2/mock__mock__er-v-v1__...` and `data/reports/p8/g8/work/` are harmless.
5. **Digest note (G7-3 and `P7-EV`):** `er bench report` now scores the sample plus the counterfactual hosts and loads the accepted trust policy: regenerated digest `bbf33a2e66b8e8b23a3f7631c1fabe239d46ff92ef45cc781fc31fa6ea1d74aa`; `P7-EV` must extend the G7-8 allow-list of `data/reports/p7/baseline/check_baseline.py` with `casp_gen`, `er_agent`, the raised caps and the four Phase 7 label partitions (the G8 script already carries the same list: reuse it).

**Where things are:** Phase 7 reports `data/reports/p7/{er-bench,calibration,er-audit,judge,media,pilot,k2}/`; Phase 8: spec `docs/spec/phase8-code-as-search-policies.md` (§4.9), ADR-0024 (accepted, D-1..D-18), board `docs/plans/tasks-phase-8.md`, decisions `docs/plans/decisions-3.md` (D-096 to D-100; decisions-2.md is full), logs `docs/plans/log-phase-7-5.md` (newest), tasks and gold `data/reports/p8/{tasks,gold,oracle,probe,x5,g8}/`, frozen pins `data/reports/p8/probe/freeze_pins.json`, runs `data/runs/casp-p8-*` (counted: `casp-p8-v1-{O,B1,P,B4}`; supplementary non-counted `casp-p8-v1-B4-params-dev`).

**Things learned that bite:** background launches (`nohup`, `&`) make a process ignore SIGINT/SIGHUP (run test suites in the foreground of a task); `pgrep -f <script>` waits match the waiting shell itself; DuckDB plus torch in one process segfaults (embedding and the index stack in separate processes); the local index takes an exclusive writer lock (agent runs, `casp` runs, media e2e, K2 retrieval and the API server exclude each other); always `uv run --no-sync`; zsh does not word-split unquoted variables: use bash scripts or arrays for argument lists; `plan_status.py --check` fails a plan file above 32 KB (split it: logs `log-phase-7-N.md`, decisions `decisions-N.md`); `import-linter` prints `BROKEN (N ignored imports)` for a contract with `ignore_imports` (the layering test helper accepts that); the dry-run speed constants of `casp dry-run` overstate real time about 6x.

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
