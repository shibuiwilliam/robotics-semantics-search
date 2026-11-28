"""Measure controller success / failure-mode rates over randomized episodes (task P1-07a).

Draws ``--episodes`` parameter sets from ``configs/sim/dr/default.yaml`` (scrambled Sobol,
``--seed``), assigns the two task types alternately (50/50), applies the physical parameters to
the compiled descriptor scene at runtime (``tests/unit/sim/controllers/support.py``; the MJCF
builder does this at build time), rolls each episode out with the registered controller and
prints a ``task_type x failure_mode`` table, the overall success rate and seconds per episode.

Batches above ~20 episodes must hold the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py -- \\
        uv run --no-sync python scripts/sim_rates.py --episodes 200 --workers 2

``--check`` exits 1 unless the acceptance bands hold (success in [30%, 80%], slip and drop each
>= 5%, no divergence). ``--determinism`` re-runs the first episodes in a second process pool and
compares trajectory digests (identical ``(params, seed)`` => identical qpos / ctrl).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import numpy as np

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.unit.sim.controllers.support import Scene, physics_from_sampled  # noqa: E402

from robosearch.schemas.episode import FailureMode  # noqa: E402
from robosearch.sim.controllers import (  # noqa: E402
    ControllerParams,
    diverged,
    make_controller,
    rollout,
)
from robosearch.sim.controllers.base import MjData  # noqa: E402
from robosearch.sim.sampler import load_sampler_spec, sample  # noqa: E402

TASKS: Final[tuple[str, ...]] = ("pick_and_place", "lift_and_hold_with_disturbance")
MODES: Final[tuple[str, ...]] = tuple(m.value for m in FailureMode)
SUCCESS_BAND: Final[tuple[float, float]] = (0.30, 0.80)
MIN_FAILURE_SHARE: Final[float] = 0.05

_SCENES: dict[str, Scene] = {}


@dataclass(frozen=True)
class Job:
    index: int
    robot_model: str
    task_type: str
    seed: int
    sampled: dict[str, object]
    gripper_scale: float | None  # None = the descriptor's gripper_force_scale


@dataclass(frozen=True)
class EpisodeResult:
    index: int
    task_type: str
    failure_mode: str
    task_success: bool
    wall_sec: float
    sim_sec: float
    digest: str


def _scene(robot_model: str) -> Scene:
    if robot_model not in _SCENES:
        _SCENES[robot_model] = Scene(robot_model)
    return _SCENES[robot_model]


def run_episode(job: Job) -> EpisodeResult:
    """Roll out one episode (top level so ``spawn`` workers can import it)."""
    index, robot_model, task_type, seed, sampled = (
        job.index,
        job.robot_model,
        job.task_type,
        job.seed,
        job.sampled,
    )
    t_wall = time.perf_counter()
    scene = _scene(robot_model)
    params = ControllerParams.from_sampled(sampled)
    phys = physics_from_sampled(sampled)
    phys.gripper_scale = job.gripper_scale
    scene.apply(params.target_object, phys)
    rng = np.random.default_rng(seed)
    ctrl = make_controller(robot_model, task_type, params)
    qpos: list[np.ndarray] = []
    ctrls: list[np.ndarray] = []

    def keep(_: int, data: MjData) -> None:
        qpos.append(np.array(data.qpos, copy=True))  # copy: data fields are live views
        ctrls.append(np.array(data.ctrl, copy=True))

    n = rollout(scene.model, scene.data, ctrl, rng, ctrl.duration_sec, keep)
    mode = ctrl.outcome().failure_mode.value
    ok = ctrl.outcome().task_success
    if diverged(scene.data, 0.1):
        mode, ok = FailureMode.divergence.value, False
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.stack(qpos)).tobytes())
    h.update(np.ascontiguousarray(np.stack(ctrls)).tobytes())
    return EpisodeResult(
        index=index,
        task_type=task_type,
        failure_mode=mode,
        task_success=ok,
        wall_sec=time.perf_counter() - t_wall,
        sim_sec=n * float(scene.model.opt.timestep),
        digest=h.hexdigest(),
    )


def build_jobs(
    n: int,
    seed: int,
    robot_model: str,
    spec_path: Path,
    gripper_scale: float | None = None,
) -> list[Job]:
    spec = load_sampler_spec(spec_path)
    episodes = sample(spec, n, seed)
    return [
        Job(
            e.index,
            robot_model,
            TASKS[e.index % len(TASKS)],
            e.episode_seed,
            dict(e.params),
            gripper_scale,
        )
        for e in episodes
    ]


def run_batch(jobs: list[Job], workers: int) -> list[EpisodeResult]:
    if workers <= 1:
        return [run_episode(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return list(pool.map(run_episode, jobs, chunksize=4))


def print_table(results: list[EpisodeResult]) -> None:
    counts: Counter[tuple[str, str]] = Counter((r.task_type, r.failure_mode) for r in results)
    width = max(len(t) for t in TASKS)
    header = (
        f"{'task_type':<{width}} " + " ".join(f"{m:>10}" for m in MODES) + f" {'n':>5} {'succ%':>6}"
    )
    print(header)
    for task in (*TASKS, "ALL"):
        row = {
            m: sum(c for (t, mm), c in counts.items() if mm == m and task in (t, "ALL"))
            for m in MODES
        }
        total = sum(row.values())
        pct = 100.0 * row["none"] / total if total else 0.0
        print(
            f"{task:<{width}} "
            + " ".join(f"{row[m]:>10}" for m in MODES)
            + f" {total:>5} {pct:>5.1f}%"
        )
    total = len(results)
    print()
    for m in MODES:
        c = sum(1 for r in results if r.failure_mode == m)
        print(f"  {m:<10} {c:>4}  {100.0 * c / total:5.1f}%")
    wall = np.array([r.wall_sec for r in results])
    print(f"\nepisodes={total}  mean wall s/episode={wall.mean():.2f}  max={wall.max():.2f}")


def check_bands(results: list[EpisodeResult]) -> list[str]:
    total = len(results)
    problems: list[str] = []
    succ = sum(r.task_success for r in results) / total
    if not SUCCESS_BAND[0] <= succ <= SUCCESS_BAND[1]:
        problems.append(f"success {succ:.1%} outside {SUCCESS_BAND}")
    for mode in ("slip", "drop"):
        share = sum(r.failure_mode == mode for r in results) / total
        if share < MIN_FAILURE_SHARE:
            problems.append(f"{mode} {share:.1%} < {MIN_FAILURE_SHARE:.0%}")
    if any(r.failure_mode == "divergence" for r in results):
        problems.append("divergence episodes present")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--robot", default="franka_panda")
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("ROBOSEARCH_WORKERS", "2")),
        help="worker processes (default $ROBOSEARCH_WORKERS or 2)",
    )
    ap.add_argument(
        "--spec", type=Path, default=REPO_ROOT / "configs" / "sim" / "dr" / "default.yaml"
    )
    ap.add_argument(
        "--gripper-scale",
        type=float,
        default=None,
        help="override the gripper actuator gain / bias / forcerange multiplier "
        "(default: the descriptor's gripper_force_scale, as the MJCF builder applies it)",
    )
    ap.add_argument("--out", type=Path, default=None, help="write per-episode JSON lines here")
    ap.add_argument("--check", action="store_true", help="exit 1 unless the rate bands hold")
    ap.add_argument(
        "--determinism",
        type=int,
        default=0,
        metavar="K",
        help="re-run the first K episodes in a second process pool and compare digests",
    )
    args = ap.parse_args(argv)

    jobs = build_jobs(args.episodes, args.seed, args.robot, args.spec, args.gripper_scale)
    t0 = time.perf_counter()
    results = run_batch(jobs, args.workers)
    elapsed = time.perf_counter() - t0
    print_table(results)
    print(
        f"total wall {elapsed:.1f}s with {args.workers} worker(s) "
        f"=> {elapsed / max(1, len(results)):.2f} s/episode (batch)"
    )
    if args.out is not None:
        args.out.write_text(
            "".join(json.dumps(asdict(r)) + "\n" for r in results), encoding="utf-8"
        )

    status = 0
    if args.determinism > 0:
        k = min(args.determinism, len(jobs))
        again = run_batch(jobs[:k], max(1, min(2, args.workers)))
        bad = [a.index for a, b in zip(results[:k], again, strict=True) if a.digest != b.digest]
        print(
            f"determinism: {k - len(bad)}/{k} identical across process pools"
            + (f"; MISMATCH {bad}" if bad else "")
        )
        status |= 1 if bad else 0
    if args.check:
        problems = check_bands(results)
        for p in problems:
            print("BAND VIOLATION:", p)
        status |= 1 if problems else 0
    return status


if __name__ == "__main__":
    raise SystemExit(main())
