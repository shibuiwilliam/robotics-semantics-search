# ADR-0007: macOS render process model (spawned Process-per-shard, glfw default, cgl opt-in)

- **Status:** accepted
- **Date:** 2026-11-28
- **Owner task:** P1-S1

## Context

CLAUDE.md section 2.3 requires Pass 2 rendering on macOS to run in separate `spawn`ed processes with one GLFW context per process on its main thread, and says "never render from a thread, from the FastAPI server, or after `fork`" (invariants 4, 5 and 10 apply: `MUJOCO_GL` is configured, never hardcoded; `mj_forward` before every render; `mujoco.Renderer` only inside `with` in a dedicated worker process). The spec also said that all worker pools are a `ProcessPoolExecutor` with `spawn` (section 2.3 "Parallelism"). Before P1-10 (`sim/pass2_render.py`) is built, the P1-S1 spike measured what actually works on the reference machine (Apple M5 Max, 18 cores, macOS 27, MuJoCo 4.0.1, Python 3.12.9): throughput per worker count, hidden-window behaviour, failure modes and a supported process model. Local-first (section 2) applies: no Docker, no network.

## Options considered

1. **Fork after GL init** (default `multiprocessing` on Linux): rejected. The child crashes with SIGSEGV under glfw and prints the CoreFoundation "forked and you cannot use this functionality safely, MUST exec()" error; under cgl it SIGSEGVs or hangs.
2. **Render from threads** (a thread pool or the API server): rejected. `Renderer` in a non-main thread aborts the process with SIGTRAP (exit 133) under glfw and hangs under cgl. Threads are unsupported either way.
3. **`ProcessPoolExecutor(mp_context=spawn, max_tasks_per_child=K)`** to recycle workers: rejected. On Python 3.12.9 it deadlocks (reproduced with a trivial function, with and without GL), so it cannot bound the per-worker Renderer leak.
4. **Plain `ProcessPoolExecutor(spawn)`, one episode per task, no recycling:** works, but each `Renderer` create/close leaks about 0.3 MB (no render) to 0.55 MB (rendering) on both backends, so 300 episodes in one worker grew RSS by about 166 MB. Unbounded growth over a 20k-episode run is not acceptable. Acceptable for CPU-only Pass 1, which creates no renderer.
5. **`multiprocessing.Process` per shard with `get_context("spawn")`, bounded shards (chosen):** each worker handles at most K episodes, then exits and releases the leak; the parent controls start, deadline, kill and join.
6. **Worker count.** Throughput saturates at about 8 workers (2358 fps at N=8; 2900 fps at N=16, only 1.23x for twice the workers, performance-core bound). More workers cost memory and startup for little gain.
7. **`glfw` versus `cgl` as the macOS default.** `cgl` (MuJoCo's windowless Apple CGL backend) has the same fps, 2x faster startup, about 40% less RSS and creates no window and no LaunchServices registration, but invariant 4 and the spec name `glfw`, and `cgl` is a MuJoCo build option that is untested on Menagerie scenes. glfw stays the default; cgl is an explicit opt-in.
8. **Linux container with osmesa/egl** or **one sequential render process (N=1)** as a fallback: kept as fallbacks only (see Decision 4); the container path is untested.

## Decision

1. **Process model.** Pass 2 rendering uses `multiprocessing.get_context("spawn")` with one `multiprocessing.Process` per shard. The `Renderer` is created and used only on each worker's main thread. Episodes are the shard unit; each episode gets a fresh `MjModel` and a `Renderer` inside `with`. Each worker handles a bounded shard (default at most 40 episodes, config-driven) and then exits, which bounds the Renderer leak. The parent starts at most N workers, collects results from a queue with a deadline, and kills and joins leftovers. Never fork, never threads, never the API server, and never `ProcessPoolExecutor(max_tasks_per_child=...)` (deadlocks on Python 3.12). A plain `ProcessPoolExecutor(spawn)` without `max_tasks_per_child` remains fine for CPU-only Pass 1.
2. **Worker count.** Default render workers = `min(8, physical cores - 2)`, set from config (`ROBOSEARCH_WORKERS` still overrides for agents).
3. **GL backend.** `glfw` remains the macOS default (CLAUDE.md invariant 4 unchanged). `cgl` becomes an explicit macOS opt-in via `MUJOCO_GL=cgl`; `configure_mujoco_gl()` accepts it on darwin only when it is set explicitly and never selects it automatically. `egl` stays rejected on macOS. Implementation is for the P1-10 developer (backlog B-11), who benchmarks both backends on the real Menagerie scenes.
4. **Fallback** if multi-worker rendering proves flaky: one sequential render process (N=1, about 420 all3 fps, about 14 episodes/s at 30 frames per episode), or a Linux container with osmesa/egl (untested).
5. **Depth storage rule.** Background pixels (far plane, about 50) are stored as 0 in the 16-bit mm array. Depth accuracy note: the driver reports "ARB_clip_control unavailable ... depth accuracy will be limited"; the centre-pixel depth was 1.1693 against `mj_ray` 1.1729 (0.3%, about 3.5 mm). Segmentation returns (geom id, objtype) with -1 for background.
6. **Not verified** (see Follow-ups): true SSH or no-GUI-session rendering, Menagerie scenes, the Linux fallback.

## Consequences

- CLAUDE.md section 2.3 "Render workers", "Parallelism" and `MUJOCO_GL` rows and a section 12 row are amended to match. Invariants 4, 5 and 10 keep their numbering and meaning; this ADR refines how invariant 10 is met.
- P1-10 builds a shard runner (parent with deadline, queue, kill/join) rather than a pool executor. The shard size and worker count are config keys, not constants. Spawned workers re-import modules, so the worker entry point is a top-level importable function and must not rely on parent state.
- Each worker pays about 0.3 to 0.7 s startup (N=1: 0.30 s; N=8: 0.52 to 0.67 s), amortized over a shard. Per-episode Renderer create/close costs 0.02 to 0.09 s.
- Under glfw each worker creates an invisible window (VISIBLE=0, "Invisible window", zero bounds, never on screen) and registers with LaunchServices as a Foreground app; a Dock icon may bounce briefly (not visually confirmed). cgl avoids both.
- Measured headroom: about 46 episodes/s at 30 frames per episode on 8 workers (400 episodes in 8.6 s), far above the section 2.4 render budget, so rendering is not the Pass 2 bottleneck; encoding and I/O will be.
- Tests that spawn render workers need a GL context and belong to `tests/sim_smoke` (marker `sim`), not `tests/unit`.

## Measurements / evidence

Reference machine: Apple M5 Max (arm64), 18 cores, macOS 27, MuJoCo 4.0.1, Python 3.12.9. Inline MJCF scene; a frame is `mj_forward` + `update_scene` + RGB + depth + segmentation inside `with Renderer`; "all3" = all three outputs per frame. Measured by the dev-sim agent under the heavy lock and re-measured by the orchestrator (single main-process all3 = 488 fps; 4 workers aggregate 1293 fps). Raw JSON lines come from the script's stdout.

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| main process, glfw, 320x240 | fps RGB / depth / seg / all3 | 849 / 1922 / 1175 / 488 | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py single` | 2026-11-28 |
| main process, glfw, 640x480 | fps RGB / depth / seg / all3 | 1197 / 1471 / 348 / 200 | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py single --size 640x480` | 2026-11-28 |
| main process, cgl, 320x240 | fps | same as glfw | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py single --gl cgl` | 2026-11-28 |
| spawned workers N=1 | all3 fps total; startup; RSS | 420; 0.30 s; 148 MB glfw / 90 MB cgl | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py sweep --workers 1 2 4 8 16` | 2026-11-28 |
| spawned workers N=2 | all3 fps total | 706 | same sweep | 2026-11-28 |
| spawned workers N=4 | all3 fps total (per worker) | 1197 (299); orchestrator re-measure 1293 | same sweep | 2026-11-28 |
| spawned workers N=8 | all3 fps total; startup | 2358; 0.52 to 0.67 s | same sweep | 2026-11-28 |
| spawned workers N=16 | all3 fps total (per worker) | 2900 (183); 1.23x over N=8 | same sweep | 2026-11-28 |
| episode sharding, 8 workers, 30 frames/episode, new model + Renderer per episode | episodes/s; Renderer create/close | about 46; 0.02 to 0.09 s per episode; 400 episodes in 8.6 s | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py procs -n 8 --episodes 400 --shard 40 --frames 30` | 2026-11-28 |
| glfw vs cgl | window / LaunchServices / startup / RSS | glfw: invisible window, Foreground app registration; cgl: none, 2x faster startup, about 40% less RSS, same fps | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py workers -n 1 --gl glfw` and `... workers -n 1 --gl cgl` | 2026-11-28 |
| fork after GL init | outcome | glfw: child SIGSEGV with CoreFoundation "MUST exec()" message; cgl: SIGSEGV or hang | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py fork` | 2026-11-28 |
| Renderer in non-main thread | outcome | glfw: process abort SIGTRAP (exit 133); cgl: hang | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py thread` | 2026-11-28 |
| stripped environment (`env -i`) | outcome | renders; shell session type "Background" (weak evidence that a logged-in GUI session is not strictly required; true SSH untested, sshd was closed) | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py nogui` | 2026-11-28 |
| Renderer create/close leak | RSS growth | about 0.3 MB (no render), about 0.55 MB (rendering), both backends; 300 episodes in one worker about +166 MB | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py pool -n 1 --episodes 300` | 2026-11-28 |
| `ProcessPoolExecutor(spawn, max_tasks_per_child=K)` | outcome | deadlock on Python 3.12.9, reproduced with a trivial function, with and without GL | `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/spikes/render_spike.py pool -n 4 --max-tasks 10` (hard timeout) | 2026-11-28 |
| depth accuracy | centre-pixel depth vs `mj_ray` | 1.1693 vs 1.1729 (0.3%, about 3.5 mm); background = far plane (about 50) | depth check inside the spike `single` mode (see the script) | 2026-11-28 |

Modes, flags and defaults are in the script's argument parser (`render_spike.py <mode> --help`); every rendering mode runs under the heavy lock.

## Follow-ups

- [ ] P1-10: implement the Process-per-shard runner with queue deadline and kill/join; shard size (default at most 40) and worker count (default `min(8, physical cores - 2)`) from config.
- [ ] P1-10 / backlog B-11: `configure_mujoco_gl()` accepts an explicit `MUJOCO_GL=cgl` on darwin only; benchmark glfw and cgl on the real Menagerie scenes (Franka, UR5e) and record in `docs/benchmarks.md`.
- [ ] Verify true SSH or no-GUI-session rendering: run `render_spike.py single` over an `ssh localhost` session once Remote Login is enabled; expected result is unknown.
- [ ] Verify the Linux fallback (osmesa/egl in a container) only if multi-worker macOS rendering proves flaky; untested.
- [ ] Confirm visually whether a glfw worker bounces a Dock icon (not observed directly).
- [ ] Depth store: apply the background-to-0 rule and the 0.3% accuracy note in `storage/` when the 16-bit mm array is written.

## Addendum (RV-1 A-1, 2026-11-28): orphan prevention

Workers call `os.setpgrp()`, so a terminal Ctrl-C and the heavy-lock wrapper no longer reach them. `_pass2/shards.run_shards` therefore (1) installs SIGTERM/SIGHUP/SIGINT handlers on the main thread for the duration of the call (a signal ignored on entry, e.g. `nohup`'s SIGHUP, stays ignored); the handler raises `SystemExit(128 + signum)` (`KeyboardInterrupt` for SIGINT), the `finally` kills and joins every worker group, restores the old handlers, and the process exits non-zero (143 verified with a real render). (2) Each worker starts a parent-death watchdog on a daemon thread: every `PARENT_WATCH_SEC` (0.5 s) it compares `os.getppid()` with the pid of the parent that started it and, when the parent is gone (SIGKILL), kills its own process group (only if it leads that group) and calls `os._exit`. The watchdog thread only monitors and never renders, so "no rendering from threads" is unchanged. Verified by real-subprocess tests (`tests/unit/sim/test_pass2_shards_signals.py`). Not covered: Pass 1 `ProcessPoolExecutor` workers (CPU only, no renderer).

Also: MuJoCo appends GL warnings to `MUJOCO_LOG.TXT` in the current directory and cannot be redirected, so `render_episode` runs its `Renderer` block with the system temp dir as cwd (`_scratch_cwd`); all paths in that module are absolute `file://` URIs.

## Related

- Tasks: P1-S1, P1-10, P1-13 (backlog B-11)
- Spec sections: CLAUDE.md 2.3, 4.2 (Pass 2), 8 (invariants 4, 5, 10), 12
- Other ADRs: none
