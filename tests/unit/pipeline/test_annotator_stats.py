"""Sensor statistics and MJCF entities of the annotate stage (``_annotate/stats.py``)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.pipeline._annotate.config import MjcfConfig, StatsConfig
from robosearch.pipeline._annotate.entities import entities_from_xml, object_names
from robosearch.pipeline._annotate.stats import build_signals, segment_sensor_stats
from robosearch.schemas.segment import SensorStats

pytestmark = pytest.mark.unit

CFG = StatsConfig()
DT = 0.002
F64 = NDArray[np.float64]


def _canonical(n: int = 1000) -> F64:
    can = np.zeros((n, 16), dtype=np.float64)
    can[:, 0] = 1.0  # ee_lin_vel_x = 1 m/s
    can[:, 12] = 0.5
    can[:, 14] = 10.0
    can[:, 15] = 3.0
    return can


def _stats(can: F64, sl: slice | None = None, entropy: float = 0.4) -> SensorStats:
    time = np.arange(can.shape[0], dtype=np.float64) * DT
    sig = build_signals(time, can, CFG)
    return segment_sensor_stats(sig, sl if sl is not None else slice(0, can.shape[0]), entropy, CFG)


def test_basic_formulas() -> None:
    can = _canonical()
    can[100:200, 9] = 5.0
    can[150, 9] = 25.0
    can[300:310, 11] = 0.2
    can[400:500, 12] = 1.5  # saturated: >= 1 for 100 of 1000 samples
    s = _stats(can)
    assert s.peak_contact_force_n == pytest.approx(25.0)
    assert s.mean_contact_force_n == pytest.approx((99 * 5.0 + 25.0) / 100)  # positive samples only
    assert s.peak_slip_velocity_mps == pytest.approx(0.2)
    assert s.max_joint_torque_ratio == pytest.approx(1.5)
    assert s.torque_sat_ratio == pytest.approx(0.1)
    assert s.power_mean_w == pytest.approx(10.0)
    assert s.jerk_rms_mps3 == pytest.approx(3.0)
    assert s.segment_entropy == pytest.approx(0.4)
    # rectangle rule with dt = 0 for the first episode sample: 999 steps of 1 m/s * 2 ms
    assert s.ee_path_length_m == pytest.approx(999 * DT)


def test_segment_slice_only_sees_its_samples() -> None:
    can = _canonical()
    can[600:700, 9] = 40.0
    inside = _stats(can, slice(500, 800))
    outside = _stats(can, slice(0, 500))
    assert inside.peak_contact_force_n == 40.0 and outside.peak_contact_force_n == 0.0
    assert outside.mean_contact_force_n == 0.0
    # a segment that does not start at sample 0 counts the step INTO its first sample
    assert inside.ee_path_length_m == pytest.approx(300 * DT)


def test_snr_clean_noisy_flat_and_degenerate() -> None:
    n = 2000
    t = np.arange(n) * DT
    clean = _canonical(n)
    clean[:, 0] = 0.3 + 0.1 * np.sin(2 * np.pi * 0.5 * t)
    noisy = clean.copy()
    noisy[:, 0] += 0.05 * np.random.default_rng(0).standard_normal(n)
    s_clean, s_noisy = _stats(clean).sensor_snr_db, _stats(noisy).sensor_snr_db
    assert CFG.snr_min_db <= s_noisy < s_clean <= CFG.snr_max_db
    assert s_noisy < 25.0 < s_clean
    still = _canonical(n)
    still[:, 0:3] = 0.0
    assert _stats(still).sensor_snr_db == CFG.snr_default_db  # motionless: not computable
    assert _stats(clean, slice(5, 6)).sensor_snr_db == CFG.snr_default_db  # a single sample
    perfect = _stats(_canonical(n)).sensor_snr_db  # constant speed: no residual at all
    assert perfect == CFG.snr_max_db


def test_empty_slice_is_all_zero_and_finite() -> None:
    s = _stats(_canonical(), slice(10, 10), entropy=0.7)
    d = s.model_dump()
    assert d["sensor_snr_db"] == CFG.snr_default_db and d["segment_entropy"] == 0.7
    assert all(v == 0.0 for k, v in d.items() if k not in ("sensor_snr_db", "segment_entropy"))


def test_anomaly_score_is_relative_to_the_episode() -> None:
    can = _canonical(2000)
    can[1000:1010, 9] = 100.0  # a force spike in one place only
    spike, quiet = _stats(can, slice(900, 1100)), _stats(can, slice(0, 200))
    assert spike.anomaly_score > quiet.anomaly_score
    assert 0.0 <= quiet.anomaly_score <= CFG.anomaly_z_clip
    assert spike.anomaly_score < CFG.anomaly_z_clip  # 100 N over a 2000-sample episode: z ~ 14
    tight = StatsConfig(anomaly_z_clip=5.0)
    sig = build_signals(np.arange(2000, dtype=np.float64) * DT, can, tight)
    assert segment_sensor_stats(sig, slice(900, 1100), 0.0, tight).anomaly_score == 5.0  # clipped
    flat = _stats(_canonical(500))  # every channel constant -> std 0 -> contributes nothing
    assert flat.anomaly_score == 0.0


def test_non_finite_input_raises() -> None:
    can = _canonical(100)
    can[3, 9] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _stats(can)
    with pytest.raises(ValueError, match="shape"):
        build_signals(np.arange(10.0), np.zeros((9, 16)), CFG)


# ---------------------------------------------------------------------------------- entities
def test_entities_objects_then_surface() -> None:
    cfg = MjcfConfig()
    xml = (
        '<mujoco><worldbody><body name="robot_base"/><body name="object_cylinder"/>'
        '<geom name="table_top"/><body name="object_cylinder"/><body name="object_box"/>'
        "</worldbody></mujoco>"
    )
    ents = entities_from_xml(xml, cfg)
    assert ents == ("object_cylinder", "object_box", "table_top")
    assert object_names(ents, cfg) == ["object_cylinder", "object_box"]
    assert (
        entities_from_xml('<mujoco><worldbody><geom name="floor"/></worldbody></mujoco>', cfg) == ()
    )
    custom = MjcfConfig(object_body_prefix="item_", surface_names=("floor",))
    assert entities_from_xml(
        '<mujoco><geom name="floor"/><body name="item_a"/></mujoco>', custom
    ) == (
        "item_a",
        "floor",
    )
    with pytest.raises(ValueError, match="malformed"):
        entities_from_xml("<mujoco><body", cfg)
