"""The stored-episode contract of Pass 1, identical for every physics backend (ADR-0018).

:func:`assert_pass1_episode_contract` is the ONE definition applied to both engines: here to the
reference (CPU MuJoCo), and in ``test_pass1_mjx.py`` to MJX.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from robosearch.schemas.episode import EpisodeRecord, platform_token
from robosearch.schemas.physics import (
    PHYSICS_BACKEND_KEY,
    PhysicsProvenance,
    physics_provenance_of,
)
from robosearch.schemas.raw import C_CANON, CONTACT_SUMMARY_COLUMNS
from robosearch.settings import Settings
from robosearch.sim._pass1.config import PASS1_LAYOUT_VERSION
from robosearch.sim.mjcf_builder import load_model
from robosearch.sim.pass1_physics import Pass1Config, run_pass1
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists, read_bytes
from robosearch.storage.zarr_store import block_mean_downsample, open_telemetry

DT: Final[float] = 0.002
STATE_ARRAYS: Final[tuple[str, ...]] = (
    "qpos",
    "qvel",
    "qacc",
    "ctrl",
    "act",
    "actuator_force",
    "sensordata",
)


def assert_pass1_episode_contract(
    paths: LakePaths,
    row: EpisodeRecord,
    *,
    run_id: str,
    n_steps: int,
    provenance: PhysicsProvenance | None,
) -> None:
    """Arrays, dtypes, shapes, the time axis, ``canonical_50hz``, commit marker and catalog row
    of one stored (non-diverged) episode of ``n_steps`` physics steps."""
    rows = n_steps + 1
    # --- catalog row
    assert row.run_id == run_id
    assert row.platform == platform_token()
    assert row.rendered is False and row.policy_checkpoint_uri is None
    assert row.duration_sec == pytest.approx(n_steps * DT, abs=1e-9)
    assert 0.0 <= row.physics_stability_score <= 1.0 and row.total_energy_j >= 0.0
    assert row.task_success == (row.failure_mode.value == "none")
    assert physics_provenance_of(row.controller_params) == provenance
    assert (PHYSICS_BACKEND_KEY in row.controller_params) == (provenance is not None)
    assert row.mjcf_uri == paths.mjcf(row.episode_id)
    text = read_bytes(row.mjcf_uri)
    assert hashlib.sha256(text).hexdigest() == row.mjcf_sha256
    model: Any = load_model(text.decode("utf-8"))

    # --- Zarr store
    widths = {
        "qpos": int(model.nq),
        "qvel": int(model.nv),
        "qacc": int(model.nv),
        "ctrl": int(model.nu),
        "act": int(model.na),
        "actuator_force": int(model.nu),
        "sensordata": int(model.nsensordata),
    }
    with open_telemetry(paths.telemetry_zarr(row.episode_id)) as reader:
        time = reader.time
        assert time.dtype == np.float64 and time.shape == (rows,)
        assert time[0] == 0.0 and bool((np.diff(time) > 0.0).all())
        assert np.allclose(np.diff(time), DT, rtol=0.0, atol=1e-12)
        for name in STATE_ARRAYS:
            array = reader.read_array(name)
            assert array.dtype == np.float32 and array.shape == (rows, widths[name]), name
            assert bool(np.isfinite(array).all()), name
        qpos = reader.read_array("qpos")
        assert len({qpos[i].tobytes() for i in range(rows)}) > rows // 2  # no buffered view
        canonical = reader.read_array("canonical")
        assert canonical.dtype == np.float32 and canonical.shape == (rows, C_CANON)
        assert bool(np.isfinite(canonical).all())
        summary = reader.read_array("contact_summary")
        assert summary.dtype == np.float32
        assert summary.shape == (rows, len(CONTACT_SUMMARY_COLUMNS))
        assert bool(np.isfinite(summary).all())
        small = reader.read_array("canonical_50hz")
        assert small.dtype == np.float32 and small.shape == (rows // 10, C_CANON)
        assert np.array_equal(small, block_mean_downsample(canonical))
        assert not reader.has_array("mocap_pos") or int(model.nmocap) > 0
        attrs = reader.attrs
        assert attrs["run_id"] == run_id and attrs["mjcf_sha256"] == row.mjcf_sha256
        assert attrs.get(PHYSICS_BACKEND_KEY) == (
            None if provenance is None else provenance.to_json()
        )

    # --- commit marker
    marker = paths.ground_truth(row.episode_id)
    assert exists(marker)
    truth = json.loads(read_bytes(marker))
    assert truth["schema"] == "robosearch-ground-truth-v1"
    assert truth["pass1_layout_version"] == PASS1_LAYOUT_VERSION
    assert truth["episode_id"] == row.episode_id and truth["run_id"] == run_id
    assert truth["outcome"]["n_steps"] == n_steps and truth["outcome"]["n_rows"] == rows
    assert truth["outcome"]["diverged"] is False
    assert truth["outcome"]["failure_mode"] == row.failure_mode.value
    assert truth.get(PHYSICS_BACKEND_KEY) == (None if provenance is None else provenance.to_json())
    assert {**truth["episode"], "mjcf_uri": row.mjcf_uri} == row.model_dump(mode="json")


@pytest.mark.sim
def test_reference_episodes_satisfy_the_contract(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")  # pyright: ignore[reportCallIssue]
    config = Pass1Config(
        n_episodes=2,
        run_seed=1,
        dr_spec=Path("configs/sim/dr/mjx_franka_box.yaml"),
        workers=0,
        shard_size=1,
        max_steps=200,
    )
    summary = run_pass1(config, run_id="cpu", settings=settings)
    assert summary.failed_shards == [] and summary.episodes_done == 2
    paths = LakePaths.from_settings(settings)
    rows = Catalog(paths).query_episodes()
    assert len(rows) == 2
    for row in rows:
        assert_pass1_episode_contract(paths, row, run_id="cpu", n_steps=200, provenance=None)
