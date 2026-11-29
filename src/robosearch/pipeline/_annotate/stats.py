"""Segment sensor statistics from the stored 500 Hz ``canonical (T, 16)`` array (CLAUDE.md 4.1).

All formulas are vectorised over the segment's samples (``canonical[slice]``, the sample range
of ``pipeline.segmenter.SegmentSpec.index_slice``); frames and units are those of
``schemas.raw.CANONICAL_CHANNELS`` (world frame, SI). Let ``c = canonical[sl]`` and
``speed = |ee_lin_vel|`` (Euclidean norm of channels 0..2):

``peak_contact_force_n``
    ``max(total_normal_force_n)`` (channel 9).
``mean_contact_force_n``
    mean of the strictly positive ``total_normal_force_n`` samples (the force while in contact);
    ``0.0`` when no sample is positive.
``max_joint_torque_ratio``
    ``max(max_torque_load_ratio)`` (channel 12).
``peak_slip_velocity_mps``
    ``max(max_slip_vel_mps)`` (channel 11).
``ee_path_length_m``
    ``sum(speed * dt)`` with ``dt`` the stored time step (``time[i] - time[i-1]``, ``0`` for the
    first episode sample), i.e. the rectangle-rule path length of the end effector.
``jerk_rms_mps3``
    ``sqrt(mean(ee_jerk_norm_mps3 ** 2))`` (channel 15).
``power_mean_w``
    ``mean(mechanical_power_w)`` (channel 14, already ``sum |tau * qdot| >= 0``).
``torque_sat_ratio``
    fraction of samples with ``max_torque_load_ratio >= 1`` (in ``[0, 1]``).
``sensor_snr_db``
    Signal-to-noise ratio of the end-effector speed: the signal is the speed smoothed by a moving
    average of ``snr_smooth_window_sec`` (``uniform_filter1d``, edge-replicated), the noise the
    residual. ``10 log10(mean(smooth^2) / mean(residual^2))`` clipped to
    ``[snr_min_db, snr_max_db]``. Not computable (fewer than 2 samples, or a signal power below
    ``1e-12``: a motionless end effector) -> ``snr_default_db``; a noiseless signal (residual power
    below ``1e-12`` of the signal power) -> ``snr_max_db``.
``anomaly_score``
    How extreme the segment is within ITS OWN episode: for each of the force, slip, torque-load
    and EE-speed channels, ``z = (max over the segment - episode mean) / episode std`` (a channel
    whose episode std is below ``anomaly_min_sigma`` is constant and contributes ``0``); the score
    is the largest ``z`` clipped to ``[0, anomaly_z_clip]``. An empty segment scores ``0``.

An empty slice yields all-zero statistics (``sensor_snr_db`` = the default). Non-finite input
raises ``ValueError`` (a poisoned rollout must not get plausible statistics).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage  # pyright: ignore[reportMissingTypeStubs]

from robosearch.pipeline._annotate.config import StatsConfig
from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS
from robosearch.schemas.segment import SensorStats

__all__ = ["EpisodeSignals", "build_signals", "segment_sensor_stats"]

F64 = NDArray[np.float64]

_CH: Final = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
_FORCE: Final[int] = _CH["total_normal_force_n"]
_SLIP: Final[int] = _CH["max_slip_vel_mps"]
_TORQUE_MAX: Final[int] = _CH["max_torque_load_ratio"]
_POWER: Final[int] = _CH["mechanical_power_w"]
_JERK: Final[int] = _CH["ee_jerk_norm_mps3"]
_EPS_POWER: Final[float] = 1e-12

_uniform_filter1d = cast("Callable[..., F64]", ndimage.uniform_filter1d)  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class EpisodeSignals:
    """Per-episode arrays and the episode-level moments used by every segment."""

    canonical: F64  # shape: (T, 16)
    speed: F64  # shape: (T,) |ee_lin_vel| in m/s (world)
    dt: F64  # shape: (T,) seconds since the previous sample (0 for the first)
    smooth_samples: int  # moving-average length for sensor_snr_db
    anomaly_mean: F64  # shape: (4,) force, slip, torque load, speed
    anomaly_std: F64  # shape: (4,)

    @property
    def n(self) -> int:
        return int(self.canonical.shape[0])


def _anomaly_matrix(canonical: F64, speed: F64) -> F64:
    return np.stack(
        [canonical[:, _FORCE], canonical[:, _SLIP], canonical[:, _TORQUE_MAX], speed], axis=1
    )


def build_signals(time: F64, canonical: NDArray[Any], cfg: StatsConfig) -> EpisodeSignals:
    """Episode-level preparation (one pass over the 500 Hz arrays)."""
    t = np.asarray(time, dtype=np.float64)
    can = np.asarray(canonical, dtype=np.float64)
    if can.ndim != 2 or can.shape[1] != C_CANON or can.shape[0] != t.shape[0]:
        raise ValueError(
            f"canonical must have shape ({t.shape[0]}, {C_CANON}), got {tuple(can.shape)}"
        )
    if not bool(np.isfinite(can).all()) or not bool(np.isfinite(t).all()):
        raise ValueError("canonical or time contains NaN/inf")
    speed = cast("F64", np.sqrt(np.sum(can[:, 0:3] ** 2, axis=1)))
    dt = np.zeros_like(t)
    if t.shape[0] > 1:
        dt[1:] = np.diff(t)
        step = float(np.median(dt[1:]))
    else:
        step = 0.0
    smooth = max(3, round(cfg.snr_smooth_window_sec / step)) if step > 0.0 else 3
    matrix = _anomaly_matrix(can, speed)
    mean = matrix.mean(axis=0) if matrix.shape[0] else np.zeros(4)
    std = matrix.std(axis=0) if matrix.shape[0] else np.zeros(4)
    return EpisodeSignals(can, speed, dt, int(smooth), mean, std)


def _snr_db(speed: F64, window: int, cfg: StatsConfig) -> float:
    if speed.shape[0] < 2:
        return cfg.snr_default_db
    smooth = _uniform_filter1d(speed, size=window, mode="nearest")
    p_signal = float(np.mean(smooth**2))
    if p_signal < _EPS_POWER:
        return cfg.snr_default_db
    p_noise = float(np.mean((speed - smooth) ** 2))
    if p_noise <= _EPS_POWER * p_signal:
        return cfg.snr_max_db
    db = 10.0 * float(np.log10(p_signal / p_noise))
    return float(min(max(db, cfg.snr_min_db), cfg.snr_max_db))


def segment_sensor_stats(
    sig: EpisodeSignals, sl: slice, entropy: float, cfg: StatsConfig
) -> SensorStats:
    """The ``SensorStats`` of the samples ``sl`` (see the module docstring for each formula)."""
    c = sig.canonical[sl]
    entropy = float(min(max(entropy, 0.0), 1.0))
    if c.shape[0] == 0:
        return SensorStats(
            peak_contact_force_n=0.0,
            mean_contact_force_n=0.0,
            max_joint_torque_ratio=0.0,
            peak_slip_velocity_mps=0.0,
            ee_path_length_m=0.0,
            jerk_rms_mps3=0.0,
            power_mean_w=0.0,
            sensor_snr_db=cfg.snr_default_db,
            anomaly_score=0.0,
            torque_sat_ratio=0.0,
            segment_entropy=entropy,
        )
    force = c[:, _FORCE]
    positive = force[force > 0.0]
    speed = sig.speed[sl]
    matrix = _anomaly_matrix(c, speed)
    peaks = matrix.max(axis=0)
    ok = sig.anomaly_std >= cfg.anomaly_min_sigma
    z = np.where(ok, (peaks - sig.anomaly_mean) / np.where(ok, sig.anomaly_std, 1.0), 0.0)
    anomaly = float(min(max(float(z.max()), 0.0), cfg.anomaly_z_clip))
    return SensorStats(
        peak_contact_force_n=max(float(force.max()), 0.0),
        mean_contact_force_n=float(positive.mean()) if positive.size else 0.0,
        max_joint_torque_ratio=max(float(c[:, _TORQUE_MAX].max()), 0.0),
        peak_slip_velocity_mps=max(float(c[:, _SLIP].max()), 0.0),
        ee_path_length_m=float(np.sum(speed * sig.dt[sl])),
        jerk_rms_mps3=float(np.sqrt(np.mean(c[:, _JERK] ** 2))),
        power_mean_w=max(float(np.mean(c[:, _POWER])), 0.0),
        sensor_snr_db=_snr_db(speed, sig.smooth_samples, cfg),
        anomaly_score=anomaly,
        torque_sat_ratio=float(np.mean(c[:, _TORQUE_MAX] >= 1.0)),
        segment_entropy=entropy,
    )
