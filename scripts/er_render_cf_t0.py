"""Render the missing t = 0 frames of the counterfactual benchmark pairs (task P7-A6 prerequisite).

The counterfactual requests (``erb-cf-v1``) need the stored t = 0 frame of BOTH members of each
pair. Members that Pass 2 did not render have no video; their frame 0 is a step-0 keyframe set
(``episodes/<id>/er_frames/<camera>_<W>x<H>/``) rendered here with the SAME camera and size that
``pipeline.er_bench.LakeT0Frames`` reads (``bench.yaml`` ``keyframes.camera``, 320x240 as in
``cli_er._make_t0``), so the lookup then succeeds.

What is rendered: the member episodes of ``read_counterfactual_pairs`` for which
``LakeT0Frames.t0_frame`` raises ``T0Unavailable`` (so "missing" means exactly what the benchmark
means), deduplicated and sorted. Idempotent and resumable: an episode with a published step-0 set is
not selected, and ``render_keyframes_batch`` skips requests an existing set already covers.

Dry run (lists the episode ids, renders nothing, no GL)::

    uv run --no-sync python scripts/er_render_cf_t0.py --index-name bench-diverse --dry-run

Render (spawned render workers, holds the heavy lock; MUJOCO_GL is chosen by ``sim``)::

    uv run --no-sync python scripts/heavy_lock.py -- \\
        uv run --no-sync python scripts/er_render_cf_t0.py --index-name bench-diverse

Exit code 0 when every member has a frame afterwards, 1 when a member failed (reason printed).
No API, no network.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

if TYPE_CHECKING:
    from robosearch.pipeline.er_bench import BenchConfig
    from robosearch.storage.lake_paths import LakePaths

# The size LakeT0Frames reads a keyframe set at (its ``native_size`` default, used by cli_er).
T0_SIZE: Final[tuple[int, int]] = (320, 240)
MAX_DEFAULT_RENDER_WORKERS: Final[int] = 8


class _Member(Protocol):
    @property
    def episode_id(self) -> str: ...


class _Pair(Protocol):
    @property
    def a(self) -> _Member: ...

    @property
    def b(self) -> _Member: ...


class _T0Source(Protocol):
    def t0_frame(self, episode_id: str) -> object: ...


class _Batch(Protocol):
    @property
    def failures(self) -> Mapping[str, str]: ...


@dataclass(frozen=True, slots=True)
class Selection:
    """Member episodes of the pairs and which of them lack a t = 0 frame."""

    members: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def n_present(self) -> int:
        return len(self.members) - len(self.missing)


def member_episode_ids(pairs: Iterable[_Pair]) -> tuple[str, ...]:
    """Both members of every pair, deduplicated (families share members), sorted."""
    ids: set[str] = set()
    for pair in pairs:
        ids.add(pair.a.episode_id)
        ids.add(pair.b.episode_id)
    return tuple(sorted(ids))


def select_missing(
    pairs: Iterable[_Pair],
    t0_source: _T0Source,
    unavailable: type[BaseException],
) -> Selection:
    """The members whose ``t0_frame`` raises ``unavailable`` (the benchmark's own definition)."""
    members = member_episode_ids(pairs)
    missing: list[str] = []
    for eid in members:
        try:
            t0_source.t0_frame(eid)
        except unavailable:
            missing.append(eid)
    return Selection(members=members, missing=tuple(missing))


def render_missing(
    missing: Sequence[str],
    lake: LakePaths,
    *,
    camera: str,
    size: tuple[int, int],
    max_workers: int,
    render: Callable[..., _Batch] | None = None,
) -> Mapping[str, str]:
    """Render step 0 of each episode in ``missing``; returns ``{episode_id: failure reason}``.

    ``render`` is ``render_keyframes_batch`` (injected by the tests); its ``failures`` are keyed by
    ``<episode>/<camera>_<W>x<H>`` and mapped back to the episode id here.
    """
    if not missing:
        return {}
    from robosearch.sim.er_keyframes import KeyframeRequest, render_keyframes_batch

    fn = render_keyframes_batch if render is None else render
    requests = [
        KeyframeRequest(episode_id=eid, camera=camera, width=size[0], height=size[1], steps=(0,))
        for eid in missing
    ]
    batch = fn(requests, lake, max_workers=max_workers)
    failures = batch.failures
    by_key = {r.key: r.episode_id for r in requests}
    return {by_key.get(k, k): v for k, v in sorted(failures.items())}


def _load_config(index_name: str) -> BenchConfig:
    from robosearch.pipeline.er_bench import DEFAULT_BENCH_CONFIG_PATH, load_bench_config

    config = load_bench_config(DEFAULT_BENCH_CONFIG_PATH)
    if index_name != config.corpus.run_id:
        config = config.model_copy(
            update={"corpus": config.corpus.model_copy(update={"run_id": index_name})}
        )
    return config


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--index-name", default="bench-diverse", help="corpus run id (bench.yaml)")
    parser.add_argument(
        "--dry-run", action="store_true", help="list the members lacking a t=0 frame and exit"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="render workers (default: min(8, ROBOSEARCH_WORKERS or cores - 2))",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    from robosearch.pipeline.er_bench import LakeT0Frames, T0Unavailable, read_counterfactual_pairs
    from robosearch.settings import get_settings
    from robosearch.storage.lake_paths import LakePaths

    settings = get_settings()
    lake = LakePaths(root=settings.lake_root_uri)
    config = _load_config(str(args.index_name))
    camera = config.keyframes.camera
    t0_source = LakeT0Frames(lake, config.keyframes, native_size=T0_SIZE)

    started = time.monotonic()
    pairs = read_counterfactual_pairs(lake, config)
    sel = select_missing(pairs, t0_source, T0Unavailable)
    print(
        f"corpus {config.corpus.run_id}: {len(pairs)} counterfactual pair(s), "
        f"{len(sel.members)} distinct member episode(s), {sel.n_present} with a t=0 frame, "
        f"{len(sel.missing)} without ({camera} {T0_SIZE[0]}x{T0_SIZE[1]})"
    )
    if args.dry_run:
        for eid in sel.missing:
            print(f"  missing: {eid}")
        print("dry run: nothing rendered")
        return 0
    if not sel.missing:
        print("nothing to render")
        return 0

    workers = (
        int(args.workers)
        if args.workers is not None
        else min(MAX_DEFAULT_RENDER_WORKERS, settings.workers)
    )
    failures = render_missing(
        sel.missing, lake, camera=camera, size=T0_SIZE, max_workers=max(1, workers)
    )
    after = select_missing(pairs, t0_source, T0Unavailable)
    for eid, reason in failures.items():
        print(f"  FAILED {eid}: {reason}", file=sys.stderr)
    print(
        f"requested {len(sel.missing)}, rendered/covered {len(sel.missing) - len(failures)}, "
        f"failed {len(failures)}; still without a t=0 frame: {len(after.missing)}; "
        f"workers {max(1, workers)}; {time.monotonic() - started:.1f} s"
    )
    for eid in after.missing:
        if eid not in failures:
            print(f"  STILL MISSING (no failure reported) {eid}", file=sys.stderr)
    return 1 if failures or after.missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
