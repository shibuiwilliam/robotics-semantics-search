"""Synthetic corpora for the Tier 1 labeler tests (shared by the test_labeler_tier1* modules).

The corpus mimics bench-small's structure: two robots, two object shapes, five failure modes, per
episode a few event-phase segments plus overlapping sliding windows (no own phase label).
Everything is built from an explicit ``np.random.Generator``.
"""

from __future__ import annotations

import numpy as np

from robosearch.ltr._labels.tier1_table import SegmentRow, SegmentTable, table_from_rows

ROBOTS = ("franka_panda", "ur5e_2f85")
SHAPES = ("cylinder", "box")
FAILURES = ("none", "none", "slip", "drop", "collision", "timeout")
_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"

# Event menus per failure mode: (APPROACH, CONTACT, GRASP_LIFT, MANIPULATE/RELEASE tail)
_PHASE_EVENTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "none": ((), ("CONTACT_START",), ("GRASP_ACQUIRED",), ("CONTACT_END",)),
    "slip": (
        (),
        ("CONTACT_START", "FORCE_SPIKE_Z"),
        ("GRASP_ACQUIRED", "TANGENTIAL_SLIP"),
        ("TANGENTIAL_SLIP", "CONTACT_END"),
    ),
    "drop": (
        (),
        ("CONTACT_START",),
        ("GRASP_ACQUIRED", "GRASP_LOSS"),
        ("OBJECT_DROP", "CONTACT_END"),
    ),
    "collision": ((), ("COLLISION_UNEXPECTED",), ("GRASP_ACQUIRED",), ("CONTACT_END",)),
    "timeout": ((), (), (), ()),
}
_PHASES = ("APPROACH", "CONTACT", "GRASP_LIFT", "RELEASE")
_BOUNDS = ((0.0, 1.5), (1.5, 2.0), (2.0, 4.0), (4.0, 9.0))


def ulid(i: int) -> str:
    """A syntactically valid ULID for index ``i`` (distinct, first char '0')."""
    chars: list[str] = []
    n = i
    for _ in range(24):
        chars.append(_B32[n % 32])
        n //= 32
    return "01" + "".join(reversed(chars))


def make_rows(n_episodes: int = 40, seed: int = 7, *, with_stats: bool = False) -> list[SegmentRow]:
    rng = np.random.default_rng(seed)
    rows: list[SegmentRow] = []
    for e in range(n_episodes):
        ep = ulid(e + 1)
        robot = ROBOTS[e % 2]
        shape = SHAPES[(e // 2) % 2]
        fm = FAILURES[(e // 4) % len(FAILURES)]
        success = fm == "none"
        stability = 1.0 if success else float(rng.uniform(0.6, 1.0))
        mass = float(np.exp(rng.uniform(np.log(0.05), np.log(1.5))))
        friction = float(rng.uniform(0.2, 1.5))
        events = _PHASE_EVENTS[fm]
        common = {
            "episode_id": ep,
            "robot_model": robot,
            "task_type": "pick_and_place",
            "ctrl_mode": "position",
            "object_mass_kg": mass,
            "surface_friction": friction,
            "failure_mode": fm,
            "task_success": success,
            "physics_stability_score": stability,
            "object_shape": shape,
        }
        doc: dict[str, float] = {}
        if with_stats:
            doc = {
                "params.task_success": float(success),
                "params.physics_stability_score": stability,
                "sensor_stats.sensor_snr_db": float(rng.normal(30, 5)),
                "sensor_stats.anomaly_score": float(rng.normal(0, 1)),
                "sensor_stats.torque_sat_ratio": float(rng.uniform(0, 0.1)),
                "sensor_stats.segment_entropy": float(rng.uniform(0, 1)),
            }
        for k, (phase, (a, b), toks) in enumerate(zip(_PHASES, _BOUNDS, events, strict=True)):
            rows.append(
                SegmentRow(
                    segment_id=f"{ep}:event_phase:{k:03d}",
                    segment_type="event_phase",
                    start_sec=a,
                    end_sec=b,
                    phase_label=phase,
                    event_tokens=toks,
                    doc_fields=dict(doc),
                    **common,  # pyright: ignore[reportArgumentType]
                )
            )
        for w in range(6):
            a = 0.5 * w
            tok_idx = min(3, int(a // 1.5) + (1 if a >= 1.5 else 0))
            rows.append(
                SegmentRow(
                    segment_id=f"{ep}:sliding_2s:{w:03d}",
                    segment_type="sliding_2s",
                    start_sec=a,
                    end_sec=a + 2.0,
                    phase_label=None,
                    event_tokens=events[tok_idx],
                    doc_fields=dict(doc),
                    **common,  # pyright: ignore[reportArgumentType]
                )
            )
    return rows


def make_table(n_episodes: int = 40, seed: int = 7, *, with_stats: bool = False) -> SegmentTable:
    return table_from_rows(
        make_rows(n_episodes, seed, with_stats=with_stats),
        corpus="synthetic",
        fingerprint="f" * 64,
    )
