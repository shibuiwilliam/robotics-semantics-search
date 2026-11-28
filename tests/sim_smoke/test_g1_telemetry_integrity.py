"""G1 bullet 3: `time` strictly monotonic, buffered steps not identical (missing `.copy()`).

CLAUDE.md 4.1 Tier 3 Raw Stream layout and invariants 2 (`data.time` is the sync key) and 3
(`.copy()` every buffered mjData view); section 7 Phase 1 gate: "`time` strictly monotonic;
buffered steps not identical (catches missing `.copy()`)".
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import zarr
from numpy.typing import NDArray

from robosearch.sim.mjcf_builder import load_model
from robosearch.storage.zarr_store import open_telemetry
from tests.sim_smoke._g1_corpus import STEP_ARRAYS, Corpus, local_path
from tests.sim_smoke._g1_corpus import g1_corpus as g1_corpus

pytestmark = pytest.mark.sim


def _episode_arrays(corpus: Corpus, episode_id: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with open_telemetry(corpus.paths.telemetry_zarr(episode_id)) as reader:
        for name in (*STEP_ARRAYS, "time", "canonical_50hz"):
            out[name] = reader.read_array(name)
    return out


def test_time_is_strictly_monotonic_float64(g1_corpus: Corpus) -> None:
    problems: list[str] = []
    for e in g1_corpus.episodes:
        time = _episode_arrays(g1_corpus, e.episode_id)["time"]
        if time.dtype != np.float64:
            problems.append(f"{e.episode_id}: time dtype {time.dtype}")
        if time.ndim != 1 or len(time) < 2:
            problems.append(f"{e.episode_id}: time shape {time.shape}")
            continue
        if not np.isfinite(time).all():
            problems.append(f"{e.episode_id}: non-finite time")
        if not (np.diff(time) > 0.0).all():
            problems.append(f"{e.episode_id}: time not strictly increasing")
        # 500 Hz, timestep 0.002 s (CLAUDE.md 4.2: model.opt.timestep = 0.002)
        if not np.allclose(np.diff(time), 0.002, atol=1e-9):
            problems.append(f"{e.episode_id}: time step is not 0.002 s")
    assert not problems, "\n".join(problems)


def test_array_lengths_are_consistent(g1_corpus: Corpus) -> None:
    problems: list[str] = []
    for e in g1_corpus.episodes:
        a = _episode_arrays(g1_corpus, e.episode_id)
        t_len = len(a["time"])
        for name in STEP_ARRAYS:
            if a[name].shape[0] != t_len:
                problems.append(f"{e.episode_id}: {name} has {a[name].shape[0]} rows, T={t_len}")
            if a[name].dtype != np.float32:
                problems.append(f"{e.episode_id}: {name} dtype {a[name].dtype}")
        if a["canonical"].shape != (t_len, 16):
            problems.append(f"{e.episode_id}: canonical {a['canonical'].shape}")
        if a["contact_summary"].shape != (t_len, 8):
            problems.append(f"{e.episode_id}: contact_summary {a['contact_summary'].shape}")
        if a["canonical_50hz"].shape != (t_len // 10, 16):
            problems.append(
                f"{e.episode_id}: canonical_50hz {a['canonical_50hz'].shape}, "
                f"expected ({t_len // 10}, 16)"
            )
        elif a["canonical_50hz"].dtype != np.float32:
            problems.append(f"{e.episode_id}: canonical_50hz dtype {a['canonical_50hz'].dtype}")
        else:
            # block mean over 10 steps (CLAUDE.md 4.1), tail block dropped
            n = (t_len // 10) * 10
            expect = (
                a["canonical"][:n].astype(np.float64).reshape(-1, 10, 16).mean(axis=1)
            ).astype(np.float32)
            if not np.allclose(a["canonical_50hz"], expect, rtol=1e-4, atol=1e-5):
                err = float(np.max(np.abs(a["canonical_50hz"] - expect)))
                problems.append(f"{e.episode_id}: canonical_50hz != block mean (max err {err})")
    assert not problems, "\n".join(problems)


def test_buffered_steps_are_not_aliased(g1_corpus: Corpus) -> None:
    """A missing ``.copy()`` makes every buffered row a view of the final state."""
    problems: list[str] = []
    for e in g1_corpus.episodes:
        a = _episode_arrays(g1_corpus, e.episode_id)
        t_len = len(a["time"])
        for name in ("qpos", "qvel"):
            x = a[name]
            same_as_next = np.all(x[1:] == x[:-1], axis=1)
            changed = 1.0 - float(same_as_next.mean())
            if changed < 0.5:
                problems.append(f"{e.episode_id}: {name} changes in only {changed:.1%} of steps")
            n_unique = len(np.unique(x[:: max(1, t_len // 500)], axis=0))
            n_sampled = len(x[:: max(1, t_len // 500)])
            if n_unique < 0.5 * n_sampled:
                problems.append(f"{e.episode_id}: {name} has {n_unique}/{n_sampled} unique rows")
            if np.array_equal(x[0], x[-1]):
                problems.append(f"{e.episode_id}: first and last {name} rows identical")
        for name in ("ctrl", "actuator_force", "sensordata", "canonical", "contact_summary"):
            x = cast("NDArray[np.float32]", a[name])
            if x.shape[1] and not np.any(np.ptp(x, axis=0) > 0.0):
                problems.append(f"{e.episode_id}: {name} is constant over the whole episode")
        # the robot moves: joint positions span a non-trivial range
        if float(np.max(np.ptp(cast("NDArray[np.float32]", a["qpos"]), axis=0))) < 1e-3:
            problems.append(f"{e.episode_id}: qpos never moves")
        # quarter-way and three-quarter-way snapshots differ (no shared buffer)
        q1, q3 = a["qpos"][t_len // 4], a["qpos"][3 * t_len // 4]
        if np.array_equal(q1, q3):
            problems.append(f"{e.episode_id}: qpos snapshots at T/4 and 3T/4 are identical")
    assert not problems, "\n".join(problems)


def test_stored_values_are_finite_for_non_diverged_episodes(g1_corpus: Corpus) -> None:
    """No silent NaNs (CLAUDE.md 9.1): canonical and contact summary are always finite."""
    problems: list[str] = []
    for e in g1_corpus.episodes:
        a = _episode_arrays(g1_corpus, e.episode_id)
        for name in ("canonical", "canonical_50hz", "contact_summary"):
            if not np.isfinite(a[name]).all():
                problems.append(f"{e.episode_id}: non-finite values in {name}")
        if e.failure_mode.value != "divergence":
            for name in ("qpos", "qvel", "ctrl", "actuator_force", "sensordata"):
                if not np.isfinite(a[name]).all():
                    problems.append(f"{e.episode_id}: non-finite values in {name}")
    assert not problems, "\n".join(problems)


def test_stored_arrays_match_the_stored_model(g1_corpus: Corpus) -> None:
    """The persisted ``model.xml`` has the dimensions of the persisted telemetry."""
    problems: list[str] = []
    for e in g1_corpus.episodes:
        a = _episode_arrays(g1_corpus, e.episode_id)
        text = local_path(g1_corpus.paths.mjcf(e.episode_id)).read_text(encoding="utf-8")
        model = load_model(text)
        expected = {
            "qpos": model.nq,
            "qvel": model.nv,
            "qacc": model.nv,
            "ctrl": model.nu,
            "actuator_force": model.nu,
            "sensordata": model.nsensordata,
        }
        for name, width in expected.items():
            if a[name].shape[1] != width:
                problems.append(
                    f"{e.episode_id}: {name} has {a[name].shape[1]} cols, model {width}"
                )
        if abs(float(model.opt.timestep) - 0.002) > 1e-12:
            problems.append(f"{e.episode_id}: model timestep {model.opt.timestep}")
    assert not problems, "\n".join(problems)


def test_raw_stream_chunking_matches_the_spec(g1_corpus: Corpus) -> None:
    """CLAUDE.md 4.1: 500 Hz arrays chunk = 1000 steps; `canonical_50hz` chunk = 100 samples."""
    eid = g1_corpus.episodes[0].episode_id
    store = local_path(g1_corpus.paths.telemetry_zarr(eid))
    group = cast("Any", zarr).open_group(str(store), mode="r")
    for name in ("time", "qpos", "qvel", "ctrl", "actuator_force", "sensordata", "canonical"):
        assert int(group[name].chunks[0]) == 1000, f"{name} chunks {group[name].chunks}"
    assert int(group["canonical_50hz"].chunks[0]) == 100
