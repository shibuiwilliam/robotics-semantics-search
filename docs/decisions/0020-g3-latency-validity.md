# ADR-0020: Validity condition of the G3 latency measurement (host CPU before each profile instead of load average)

- **Status:** accepted (2026-12-04, option B by the user's decision D-060; proposed the same day under D-059; amended 2026-12-04 by D-061: `max_host_busy_mean` 0.40). Implemented only after `P4-17` (code freeze of ADR-0019 D-10).
- **Date:** 2026-12-04
- **Owner task:** G3 latency items (decisions D-059, D-060)

## Context

ADR-0009 D3 ("Latency (all profiles)") stamps a latency block `latency_valid: false` when the 1-minute load average at the start of the profile is above 2 (`configs/ltr/eval.yaml` `latency.max_load_avg_start: 2.0`, bounded settle wait `settle_max_wait_sec: 300`). ADR-0012 D-4 kept that rule. The G3 latency items (`<profile>:latency_p95`, `sensor_anomaly_debug:dtw_200`) can close only with a valid block, and no approval can accept an invalid one.

On the reference machine (CLAUDE.md 2.1: M5 Max, 18 cores) that condition is not met in normal use:

- `data/reports/p3-24/evidence_v2.log` has 312 one-minute samples (00:31:34 to 05:42:53). Load: min 2.83, median 12.44, max 101.08. 24 samples are at or below 4, 74 at or below 6, 101 at or below 8, and none at or below 2. The user reports about 11 h of waiting on 2026-12-01 and 2026-12-04 in total.
- At 17:50 on 2026-12-04 the user saw `top` report 85 to 90 % idle CPU while the 1-minute load was 5.5 to 6. On macOS the load average counts runnable threads and some waiting threads, and those come from many mostly idle apps: about 14 other Claude sessions, Chrome, Norton, Docker Desktop and VS Code. The load average therefore does not measure contention.

The rule exists to keep contention (another heavy job, a test run, a build) out of the measurement. This ADR replaces the condition only. **No SLA target changes** (CLAUDE.md 1.3: scene < 300 ms, anomaly < 800 ms, sim < 150 ms, DTW < 250 ms). The protocol of ADR-0009 D3 stays: the timed quantity, the warm-up pass, at least 100 samples, `method="higher"`, the heavy lock, and the rule that a limited run is never evidence.

**Direction of bias.** Contention competes with the measurement for cores, memory bandwidth, caches and power, so it raises latency. A relaxed precondition therefore cannot make a system that misses its target look as if it meets it, but it can make a system that meets its target look as if it misses it.

The one effect that could run the other way is clock ramp-up on an idle core. Background activity can keep clocks up and shorten a first query slightly. The warm-up pass and the back-to-back timed passes absorb this; it is not measured. The margins in the limited preflight are large (below), so this effect cannot change a verdict.

**Disclosure.** This rule is written after latency numbers from invalid runs have been seen:

| Run | Profile | p95 | Load at start |
| :--- | :--- | :--- | :--- |
| `p3-eval-cf330fdf543c` (attached 2026-11-29, invalid) | scene | 172 ms | 14.7 |
| same | anomaly | 178 ms | 9.9 |
| same | sim | 67 ms | 14.4 |
| same | mining | 97 ms | 8.6 |
| preflight 2026-12-01 (`--limit-per-profile 1`) | scene / anomaly / mining / sim | 179 / 231 / 49 / 55 ms | 3.5 to 11 |

The validity test reads host CPU statistics and process presence only, never a latency value, so it cannot be tuned to an outcome. Decision item 6 also stops anyone from re-running a valid run until it passes.

## Options considered

The CPU fractions are "busy cores / logical CPUs" of the host.

| Option | Validity condition | Pros | Cons |
| :--- | :--- | :--- | :--- |
| 0. Status quo (ADR-0009) | load average at the start <= 2.0 | unchanged | met in 0 of 312 samples; does not measure contention |
| A. Foreign CPU, before and during (not chosen) | heavy lock, no `pytest`. Foreign CPU (host minus the measuring process's own CPU), sampled every 1 s: mean <= 0.25 over 60 s before each profile, and mean <= 0.25 with p95 <= 0.50 during the timed passes | also detects contention that starts mid-run, so a `not_met` is unambiguous | a sampler running during the passes, own-CPU accounting, more code and tests |
| **B. Host CPU before each profile (chosen, D-060)** | heavy lock, no `pytest`, whole-host busy mean <= 0.25 over 60 s before each profile; nothing checked during the passes | smaller change; nothing runs beside the timed passes; normal background (0.10 to 0.15 busy, orchestrator `top` sample of 2026-12-04, not a calibration) passes, a heavy job (0.73 to 0.87 busy, measured) fails | contention that starts mid-run is not detected (accepted limitation below) |
| C. Higher load limit (not chosen) | load average at the start <= 8.0 plus heavy lock | config-only change | not calibrated to contention: a 4-core job can stay below 8, and an idle host was at 5.5 to 6; 101 of 312 samples met it |

## Decision

**Option B**, chosen by the user on 2026-12-04 (D-060). It is identified as validity rule **`adr-0020-v1`**. A block from the old rule is **`adr-0009-load`**, and that rule stays implemented. Values live in `configs/ltr/eval.yaml` under `latency` (new keys under `latency.host_cpu`).

1. **Preconditions before each profile.** All three must hold before the profile's warm-up pass:
   - **Heavy lock.** The heavy-lock holder sidecar (`storage.heavy_lock.describe_holder`) names the measuring process's parent (`os.getppid()`, the `scripts/heavy_lock.py` wrapper). It is checked at the start of the run and before each profile.
   - **No test run.** `pgrep -f` finds no process matching `excluded_process_patterns: ["pytest"]`.
   - **Quiet host.** The whole-host CPU busy fraction has a mean `<= max_host_busy_mean: 0.40` [amended 2026-12-04, D-061] over the last `pre_window_sec: 60` seconds, sampled every `sample_interval_sec: 1.0`, with at least `min_sample_coverage: 0.90` of the expected samples (54 of 60).
2. **Whole-host busy, not foreign CPU.** Busy is `(user + system + nice) / (user + system + nice + idle)` ticks over all logical CPUs, per 1 s interval. The user's choice was "マシン全体の CPU 使用率" (whole-host CPU usage). Before a profile the measuring process is idle (models loaded, no query running), so whole-host busy equals foreign busy up to the process's idle threads, and no own-CPU subtraction is needed.

   Sources, with no new dependency:
   - macOS: Mach `host_statistics(HOST_CPU_LOAD_INFO)` through `ctypes` (`/usr/lib/libSystem.dylib`), about 1.8 µs per call (measured below);
   - Linux: `/proc/stat`;
   - anything else, or a failed call: the block is invalid (fail closed).

   `psutil` 7.2.2 is installed only through `imageio[ffmpeg]` and `dagster` and is not used. The sampler runs only during the pre-window and is stopped before the warm-up pass.
3. **Wait.** The run waits for the preconditions, bounded by `settle_max_wait_sec: 1800` per profile. The existing key is raised from 300; its loader bound of 3600 is unchanged. 1800 s is kept because CPU busy reacts within seconds (unlike the load average), so a longer wait helps only when another job is actually running, and a bound keeps the run from hanging behind a long job. If the bound runs out, the profile is measured and recorded, but the block is invalid. The settle poll stays `settle_poll_sec: 5`, which governs the pytest and lock checks.
4. **Nothing is checked during the passes.** The warm-up, timed, identity and cold-DTW passes run with no sampler and no process check.
5. **Recorded, not gated.** For every block:
   - `load_avg_start` and `load_avg_end`;
   - `validity_rule`;
   - `heavy_lock_holder_ok`;
   - `pytest_seen`;
   - a `host_cpu` block: `pre_window` with `mean`, `max`, `n_samples`, `wall_sec`, `wait_sec` and `settled`, plus `n_cpu` and `source`.

   `latency_valid` is `True` iff item 1 held within the wait. The producer computes it with the same pure function the gate uses (`latency_gate.validity_problems`), so the two cannot disagree.
6. **No selection among valid runs.** Validity is decided before any latency value exists, so an invalid run may simply be repeated: it is never attached.

   A **valid** block that is already attached (`met` or `not_met`) is never replaced silently. `eval latency` refuses to replace it unless `--supersede-reason TEXT` is given. In that case the old block is kept as `latency.superseded.<n>.json` in the run directory, and the new block records `supersedes` and the reason. Use this for defects only; the reason goes to the progress log.

   An invalid block may be replaced without a reason. The 2026-11-29 blocks are kept as `latency.replaced.<UTC>.json`.
7. **Rule identification and reproducibility.**
   - A block without `validity_rule` is an `adr-0009-load` block and is judged exactly as today: `latency_valid` and `load_avg_start <= max_load_avg_start`, which stays at 2.0.
   - A block whose rule is not in the committed `accepted_validity_rules: [adr-0009-load, adr-0020-v1]` is invalid.
   - The gate re-checks an `adr-0020-v1` block from its stored fields against the committed values: lock ok, no pytest seen, pre-window mean, sample count and `settled`. It never trusts `latency_valid` alone.
   - `ROBOSEARCH_G3_LATENCY_VALIDITY=adr-0009-load` makes the gate judge any block under the old rule. `load_avg_start` is always recorded, so the old verdict stays computable.
   - New runs stamp `latency.validity_rule: adr-0020-v1`.
   - This is independent of the G3 verdict rule (`g3_rule`, `ROBOSEARCH_G3_RULE=adr-0012-rev1`). No G3 rule id, quality setting or `quality_digest` changes, because `latency` is outside the digest (ADR-0009 D7, point 3).
8. **What remains invalid:**
   - a limited run;
   - a run not under its own heavy lock;
   - a `pytest` process when a profile starts;
   - a pre-window mean above 0.40 [amended 2026-12-04, D-061], too few samples, or no sampler;
   - a wait that ran out;
   - an unknown or unaccepted rule;
   - a block whose provenance does not match the report (unchanged).

**Accepted limitation (stated by the user, D-060).** Contention that starts after a profile's pre-window, during its passes, is not detected. Two consequences follow:
- A `not_met` cannot be told apart from mid-run contention.
- A `met` cannot be produced falsely by contention, because contention only raises latency (Context, apart from the unmeasured clock ramp-up effect).

Under item 6, a `not_met` stays final unless a defect is recorded. Mid-run contention by another job of this project is excluded by the heavy lock.

## Consequences

- G3 latency can close on the reference machine in normal use without stopping other projects. A heavy job, build or test suite running when a profile starts still invalidates the block.
- The `pytest` check matches every `pytest` on the host, including other projects' runs. That is conservative and may lengthen the wait.
- On a smaller Mac the threshold scales, because it is a fraction of `n_cpu`.
- Coupling (CLAUDE.md 9.2): no schema, feature, provider, manifest or index change. ADR-0009 D3 and ADR-0012 D-4 are amended in their validity sentence only.
- The ADR-0019 D-1 byte freeze is lifted for the files below only, by the user's decision D-060. `data/reports/p4-iter2/frozen.sha256.json` and `data/reports/p3-24/g3_snapshot.sha256` are re-snapshotted, and the old manifests are kept.

### Implementation plan (after P4-17; dev-ltr, then orchestrator)

D-1 byte-frozen files to change. Each change goes into the working tree **and** into the matching copy under `data/reports/p3-24/g3_snapshot/`: patch the snapshot's own version, never copy the working-tree file. The latency run executes the snapshot code.

| File | Change |
| :--- | :--- |
| `configs/ltr/eval.yaml` | `latency.validity_rule: adr-0020-v1`, `accepted_validity_rules`, `host_cpu: {sample_interval_sec: 1.0, pre_window_sec: 60, max_host_busy_mean: 0.40 [amended 2026-12-04, D-061], min_sample_coverage: 0.90, excluded_process_patterns: [pytest]}`, `settle_max_wait_sec: 1800`; `max_load_avg_start: 2.0` and every target unchanged; the two copies byte-equal |
| `src/robosearch/ltr/_eval/config.py` | `LatencyConfig.validity_rule`, `accepted_validity_rules`, `host_cpu` model with bounds: fraction in (0, 1], coverage in (0, 1], interval in (0, 5] s, window in [10, 600] s, non-empty pattern list |
| `src/robosearch/ltr/_eval/latency_gate.py` | `VALIDITY_LEGACY`, `VALIDITY_V1`; `validity_problems(block, cfg, *, force_rule=None)` dispatching on the block's rule (item 7) |
| `src/robosearch/ltr/_eval/gate.py` | read `ROBOSEARCH_G3_LATENCY_VALIDITY` from the env mapping (must be an accepted rule), pass it on; docstring |

`tests/ranking_eval/test_ranking_gate.py` stays byte-identical, because it passes its environment to the gate functions.

Not frozen:
- **New module `ltr/_eval/hostcpu.py`.** The tick source (Mach and `/proc/stat`) and pure pre-window statistics over an injected source.
- **`ltr/_eval/latency.py`.**
  - A precondition wait with injected sampler, clock, sleep, process check and lock check. It replaces `wait_for_settle` under `adr-0020-v1`; the load wait stays for `adr-0009-load`.
  - `measure_profile` stamps the fields of item 5.
- **`ltr/_eval/latency_run.py`.**
  - The precondition check before each profile.
  - Supersede and replace handling in `write_latency_outputs` (item 6).
- **`ltr/evaluation.py` and the `eval latency` options in `cli.py`.** Add `--supersede-reason`.
- **New `data/reports/p3-24/wait_latency_v3.sh`** (orchestrator):
  - the same snapshot and model verification as v2, without the load-average loop;
  - preflight, then the evidence run under `heavy_lock.py`;
  - on exit 10 (invalid only, not attached), at most 3 attempts; exit 11 (unfit) and 2 (refused) are never retried [fix cycle 1].

  v2 stays as history.

Tests (unit, hermetic, `tests/unit/ltr/`):
- `test_hostcpu.py`:
  - tick-delta arithmetic;
  - parsing of a `/proc/stat` fixture;
  - an unavailable source gives invalid.
- `test_latency_validity.py`:
  - boundaries: a mean of exactly 0.40 passes and 0.4001 fails [amended 2026-12-04, D-061]; 54 samples pass and 53 fail;
  - the lock holder is not the parent;
  - `pytest` is seen;
  - the wait runs out;
  - a legacy block without `validity_rule` is judged as today;
  - an unknown or unaccepted rule is invalid;
  - the env override forces the legacy rule;
  - changed p95 values never change validity;
  - no sampling happens after the warm-up starts.
- `test_latency_run.py`: replacing a valid block is refused without a reason, and the supersede path keeps the old file.
- `test_eval_config.py`: pins the new keys and that targets and `max_load_avg_start` did not move.
- Existing gate tests: the stored 2026-11-29 blocks stay invalid under both rules.

**How `p3-eval-cf330fdf543c/report.json` gets its latency block.**

1. `wait_latency_v3.sh evidence` runs `python -m robosearch.ltr.evaluation latency --tier1-version g2-s42-c251d80c1-fdb0bf2b0-q1000 --model-root .../g3_models/models --masked-model-root .../g3_models/models-masked --run-id p3-eval-cf330fdf543c --out-dir data/reports/p3-eval/p3-eval-cf330fdf543c` from the snapshot, under the heavy lock.
2. `write_latency_outputs` evaluates `attach_problems` against the committed snapshot `eval.yaml`: provenance plus `adr-0020-v1` validity.
3. If nothing is wrong, it writes `latency.json`, sets `report["latency"]`, runs `validate_report` and atomically rewrites `report.json` and `report.md`. `quality_digest` is unchanged.
4. Then the orchestrator:
   - re-snapshots the frozen-input manifest (the expected diff is `report.json`, `report.md`, `latency.json` and the replaced or superseded files);
   - runs `ROBOSEARCH_G3_REPORT=<abs>/report.json ROBOSEARCH_G3_RULE=adr-0012-rev1 uv run --no-sync pytest tests/ranking_eval/test_ranking_gate.py`. The 5 latency failures should turn into `met` or `not_met`.

## Measurements / evidence

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 1-min load, 312 samples 00:31:34 to 05:42:53 | min 2.83, p10 4.17, median 12.44, p90 32.48, max 101.08; <= 4: 24, <= 6: 74, <= 8: 101, <= 2: 0 | `grep -o "load=[0-9.]*" data/reports/p3-24/evidence_v2.log` + sort/awk | 2026-12-04 |
| 0 | load vs idle (user observation, not re-measured) | load 5.5 to 6 at 85 to 90 % idle | `top` (user) | 2026-12-04 17:50 |
| B | whole-host busy while the P4-16 build holds the heavy lock (`p4-16-build`) | 20 samples at 1 s: 0.73 to 0.87 (13.2 to 15.6 busy cores); `top -l 2`: 12.4 % and 17.7 % idle; load 25.0 to 29.0 | ctypes `host_statistics(HOST_CPU_LOAD_INFO)` probe (scratch script) + `top -l 2 -n 0 -s 1` | 2026-12-04 |
| B | sampler cost | 1.8 ms per 1000 calls (about 1.8 µs per call) | same probe | 2026-12-04 |
| all | dependency check | `psutil` 7.2.2 in `uv.lock`, pulled by `imageio[ffmpeg]` and `dagster`, not a direct dependency | `grep psutil pyproject.toml uv.lock` | 2026-12-04 |
| (context) | limited preflight p95 (not evidence) | scene 179, anomaly 231, mining 49, sim 55 ms at load 3.5 to 11 | `data/reports/p3-24/preflight_v2.log` | 2026-12-01 |

Not measured: whole-host busy of a quiet but normally used host, and the CPU of a single `pytest` run. The first `adr-0020-v1` run records the former in every block, valid or not. If normal-use means sit close to 0.25, the user should re-decide the value **before** any valid block is attached.

## Amendment 2026-12-04 (D-061)

**Probe result.** After the implementation, a 90 s probe measured whole-host CPU busy while nothing of this project was running. The 60 s window means were 0.235 to 0.257, which is at the original limit of 0.25. The main CPU users were Norton, iTerm2, WindowServer, and other projects' headless Chrome and node.

**Re-decision clause.** "Measurements / evidence" asks the user to re-decide the value before any valid block is attached when normal-use means sit close to 0.25. That condition was met, and no valid block had been attached.

**User decision (D-061).** `max_host_busy_mean` is **0.40** (was 0.25, D-060). Everything else of option B is unchanged.

As a result, a block can be valid while other processes use up to about 40 % of the 18 cores. The bias argument is unchanged: contention only slows the measurement, so a `met` stays genuine, while a `not_met` may be due to contention.

A heavy job (0.73 to 0.87 busy, measured) still fails the precondition. The changes this decision forces are listed in D-061: `configs/ltr/eval.yaml` (both copies), the boundary tests and the snapshot manifests, all updated before the evidence run.

**Implementation facts added by review fix cycle 1** (not described in the Decision section above):
- The window settings (`sample_interval_sec`, `pre_window_sec`, `min_sample_coverage`, `max_host_busy_mean`) are stamped into the block's `host_cpu` record. They must equal the committed values.
- Checks on the stored pre-window statistics:
  - `wall_sec >= min_sample_coverage * pre_window_sec`;
  - `54 <= n_samples <= 61`.
- A `--config` override of the `latency` block is refused for attachable runs (non-limited runs).
- Exit codes of `eval latency`: 10 for an invalid measurement, 11 for unfit (provenance), 2 for a refused request.
- The `pytest` process check excludes the run's own ancestors, read from the `ps` process table.

## Result 2026-12-04 (G3 closed)

These are the facts reported by the orchestrator; the architect did not re-run anything.

**The run.** `wait_latency_v3.sh` ran the evidence run under rule `adr-0020-v1` with threshold 0.40. The block was attached to `data/reports/p3-eval/p3-eval-cf330fdf543c/report.json` on **attempt 1**, and all blocks are valid.

| Profile | p95 (target) | Pre-window busy mean | Load at start (recorded only) |
| :--- | :--- | :--- | :--- |
| `scene_discovery` | 155.1 ms (< 300) | 0.376 | 10.8 |
| `sensor_anomaly_debug` | 202.4 ms (< 800); DTW warm p95 136.4 ms (< 250), cold 270.2 ms (reported) | 0.277 | 11.6 |
| `sim_config_match` | 58.0 ms (< 150) | 0.281 | 7.6 |
| `training_data_mining` | 107.2 ms (no target, reported) | 0.212 | 6.1 |

**Verdict.**
- `robosearch eval verdict --rule adr-0012-rev1`: G3 **pass**, decisions unchanged.
- G3 gate test (`tests/ranking_eval/test_ranking_gate.py`): 24 passed.

**Disclosure.** The `scene_discovery` pre-window mean of 0.376 would have **failed** the original threshold of 0.25 (D-060). The profile is valid only because of the D-061 amendment to 0.40, which the user decided before any valid block was attached. Under the old rule `adr-0009-load` every block is invalid (load 6.1 to 11.6 > 2.0).

Every p95 is below its target, and contention can only slow the measurement (bias argument above), so these `met` results are not an artefact of the relaxed precondition.

## Follow-ups

- [ ] After P4-17: dev-ltr implements the plan; the orchestrator patches the snapshot, re-snapshots the manifests, writes `wait_latency_v3.sh` and runs it under the heavy lock.
- [x] Architect: status lines of ADR-0009 (D3 validity sentence amended by ADR-0020) and ADR-0012 (D-4) (2026-12-04).
- [ ] Orchestrator: PLAN.md registry, the G3 row; `docs/benchmarks.md` gets the valid numbers.

## Related

- Tasks: G3 latency items, P4-17 (freeze), P3-24 (latency evidence)
- Decisions: D-058, D-059, D-060, D-061 (`docs/plans/decisions-2.md`)
- Spec sections: CLAUDE.md 1.3 (targets unchanged), 2.1, 8, 10.6, 11
- Other ADRs: amends 0009 D3 (validity sentence only) and 0012 D-4; respects 0019 D-1 and D-10
