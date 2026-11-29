"""Physics events on the real ``bench-small`` lake (read-only; skipped when the lake is absent).

Calibration protocol (P2-02): the thresholds of ``configs/pipeline/physics_events.yaml`` were tuned
on the ``video-500`` corpus; ``bench-small`` (run_id ``bench-small``) is the held-out evaluation
reported here. Run ``pytest -s tests/unit/pipeline/test_physics_events_lake.py`` to print the
per-failure-mode token table.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from robosearch.pipeline.physics_events import detect_episode_events
from robosearch.schemas.events import PhysicsEventType
from robosearch.storage.zarr_store import open_telemetry

LAKE = Path(__file__).resolve().parents[3] / "data" / "lake"
CATALOG = LAKE / "catalog" / "episodes.parquet"
RUN_ID = "bench-small"
FAILURE_MODES = ("none", "slip", "drop", "collision", "timeout")
TOKENS = [t.value for t in PhysicsEventType]

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not CATALOG.is_file(), reason="data/lake is absent (no bench-small corpus)"),
]


@pytest.fixture(scope="module")
def table() -> dict[str, list[dict[str, bool]]]:
    """``failure_mode -> per-episode {token: present}`` over the bench-small episodes."""
    rows = (
        duckdb.connect()
        .execute(
            "select episode_id, failure_mode, task_success from read_parquet(?) where run_id = ?",
            [str(CATALOG), RUN_ID],
        )
        .fetchall()
    )
    if not rows:
        pytest.skip(f"no {RUN_ID} episodes in the catalog")
    out: dict[str, list[dict[str, bool]]] = {mode: [] for mode in FAILURE_MODES}
    out["success"] = []
    for episode_id, mode, success in rows:
        uri = (LAKE / "episodes" / str(episode_id) / "telemetry.zarr").as_uri()
        with open_telemetry(uri) as reader:
            events = detect_episode_events(reader)
        present = {tok: any(e.token.value == tok for e in events) for tok in TOKENS}
        out[str(mode)].append(present)
        if success:
            out["success"].append(present)
    return out


def _rate(episodes: list[dict[str, bool]], token: PhysicsEventType) -> float:
    return sum(ep[token.value] for ep in episodes) / len(episodes)


def test_print_token_table(table: dict[str, list[dict[str, bool]]]) -> None:
    header = f"{'failure_mode':<12}{'n':>5}" + "".join(
        f"{t.replace('FORCE_SPIKE_', 'SPIKE_')[:11]:>13}" for t in TOKENS
    )
    lines = [header]
    for mode in (*FAILURE_MODES, "success"):
        eps = table[mode]
        if eps:
            rates = "".join(f"{sum(e[t] for e in eps) / len(eps):>13.2f}" for t in TOKENS)
            lines.append(f"{mode:<12}{len(eps):>5}{rates}")
    print("\n" + "\n".join(lines))


def test_tangential_slip_separates_slip_failures_from_successes(
    table: dict[str, list[dict[str, bool]]],
) -> None:
    assert _rate(table["slip"], PhysicsEventType.TANGENTIAL_SLIP) >= 0.90
    assert _rate(table["success"], PhysicsEventType.TANGENTIAL_SLIP) < 0.10


def test_drop_and_loss_follow_drop_failures(table: dict[str, list[dict[str, bool]]]) -> None:
    assert _rate(table["drop"], PhysicsEventType.OBJECT_DROP) >= 0.90
    assert _rate(table["drop"], PhysicsEventType.GRASP_LOSS) >= 0.90
    assert _rate(table["success"], PhysicsEventType.OBJECT_DROP) == 0.0
    assert _rate(table["success"], PhysicsEventType.GRASP_LOSS) < 0.05


def test_collision_events_follow_collision_failures(
    table: dict[str, list[dict[str, bool]]],
) -> None:
    assert _rate(table["collision"], PhysicsEventType.COLLISION_UNEXPECTED) >= 0.90
    assert _rate(table["success"], PhysicsEventType.COLLISION_UNEXPECTED) == 0.0


def test_successful_episodes_are_mostly_clean(table: dict[str, list[dict[str, bool]]]) -> None:
    clean_tokens = (
        PhysicsEventType.COLLISION_UNEXPECTED,
        PhysicsEventType.TORQUE_SATURATION,
        PhysicsEventType.OBJECT_DROP,
        PhysicsEventType.JOINT_LIMIT_HIT,
    )
    for token in clean_tokens:
        assert _rate(table["success"], token) < 0.02, token
    # every episode has the gripper touching the object: CONTACT_START / GRASP_ACQUIRED always
    assert _rate(table["success"], PhysicsEventType.CONTACT_START) == 1.0
    assert _rate(table["success"], PhysicsEventType.GRASP_ACQUIRED) >= 0.95


def test_every_phase_window_contains_its_own_trigger_event() -> None:
    """RV-2 B-M1 on real data (read-only): raw float event times vs microsecond phase bounds."""
    import numpy as np

    from robosearch.pipeline.physics_events import events_in_window
    from robosearch.pipeline.segmenter import segment_episode
    from robosearch.schemas.segment import PhaseLabel, SegmentType

    trigger = {
        PhaseLabel.CONTACT: PhysicsEventType.CONTACT_START,
        PhaseLabel.GRASP_LIFT: PhysicsEventType.GRASP_ACQUIRED,
    }
    rows = (
        duckdb.connect()
        .execute("select episode_id from read_parquet(?) where run_id = ?", [str(CATALOG), RUN_ID])
        .fetchall()
    )
    if not rows:
        pytest.skip(f"no {RUN_ID} episodes in the catalog")
    checked = 0
    for (episode_id,) in rows:
        uri = (LAKE / "episodes" / str(episode_id) / "telemetry.zarr").as_uri()
        with open_telemetry(uri) as reader:
            time = np.asarray(reader.time, dtype=np.float64)
            events = detect_episode_events(reader)
        if time.shape[0] < 2:
            continue
        last = float(time[-1])
        for spec in segment_episode(time, events, duration_sec=last):
            want = trigger.get(spec.phase_label) if spec.phase_label is not None else None
            if spec.segment_type is not SegmentType.event_phase or want is None:
                continue
            end = max(spec.end_sec, last) if spec.closed_end else spec.end_sec
            inside = events_in_window(events, spec.start_sec, end, closed_end=spec.closed_end)
            assert want in {e.token for e in inside}, (episode_id, spec.phase_label)
            checked += 1
    assert checked > 0
