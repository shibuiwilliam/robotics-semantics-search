"""Unit tests for the ER annotation audit (``robosearch.pipeline.er_audit``, ADR-0023 D-10).

Everything runs on the ER mock with an injected oracle and on fake frame/label sources; the lake
tests use a tiny fixture lake in ``tmp_path`` (catalog, ``ground_truth.json``, ``annotation.json``).
No network, no model, no MuJoCo, no GL.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

from robosearch.pipeline._er import FailureTimes, load_gt_config
from robosearch.pipeline.er_audit import (
    AUDIT_TASK,
    AuditCandidate,
    AuditConfig,
    AuditEpisodeFacts,
    AuditError,
    AuditEvaluation,
    AuditSelection,
    AuditSourceError,
    EpisodeJudgement,
    LakeAuditSource,
    audit_partition,
    build_temporal_request,
    evaluate_audit,
    judge_episode,
    kf2fps_indices,
    label_time_sec,
    load_audit_config,
    pending_episodes,
    read_candidates,
    run_audit,
    select_audit_episodes,
    write_audit_outputs,
)
from robosearch.providers.base import ERRequest, StructuredResult
from robosearch.providers.mock_er import MockEmbodiedReasoner, NoiseSpec
from robosearch.schemas.er import (
    ERErrorClass,
    ERFrameRef,
    EROutcome,
    ERTemporalAnswer,
)
from robosearch.schemas.errors import ApiNotAllowedError
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.annotation_store import (
    ANNOTATION_LAYOUT_VERSION,
    AnnotationRecord,
    AnnotationStore,
    EpisodePointers,
    SegmentAnnotation,
)
from robosearch.storage.catalog import Catalog
from robosearch.storage.er_store import er_digest, iter_er_records, read_er_record
from robosearch.storage.lake_paths import LakePaths
from tests.unit.schemas._examples import episode_data, segment_data

pytestmark = pytest.mark.unit

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def ulid(n: int) -> str:
    """A valid 26-character episode id for the integer ``n``."""
    digits: list[str] = []
    for _ in range(6):
        digits.append(_B32[n % 32])
        n //= 32
    return "01JDK3M9Q2R7T5V8X1ZB" + "".join(reversed(digits))


# ======================================================================================= candidates
def cand(
    n: int,
    *,
    task: str = "pick_and_place",
    robot: str = "franka_panda",
    shape: str = "box",
    success: bool = True,
    mode: str = "none",
    tokens: Sequence[str] = (),
) -> AuditCandidate:
    return AuditCandidate(
        episode_id=ulid(n),
        run_id="bench-diverse",
        scenario=task,
        task_type=task,
        robot_model=robot,
        target_shape=shape,
        task_success=success,
        failure_mode=mode,
        event_tokens=frozenset(tokens),
    )


def _strata_pool(
    n_s1: int, n_s5: int, n_s2: int, n_s3: int, n_s4: int, n_other: int
) -> list[AuditCandidate]:
    pool: list[AuditCandidate] = []
    k = 0

    def add(count: int, **kw: Any) -> None:
        nonlocal k
        for _ in range(count):
            k += 1
            pool.append(cand(k, **kw))

    add(n_s1, task="stack", success=False, mode="drop", tokens=["OBJECT_DROP"])
    add(n_s5, task="cluttered_pick", success=False, mode="drop")
    add(n_s2, success=True, tokens=["CONTACT_START", "TANGENTIAL_SLIP"])
    add(n_s3, robot="ur5e_2f85", shape="capsule", success=True)
    add(n_s4, task="bin_place", success=False, mode="collision", tokens=["COLLISION_UNEXPECTED"])
    add(n_other, success=True, tokens=["CONTACT_START"])
    return pool


# ======================================================================================== config
def test_default_config_follows_the_adr() -> None:
    cfg = load_audit_config()
    sel = cfg.selection
    assert [(s.id, s.cap) for s in sel.strata] == [
        ("S1", 60),
        ("S5", 80),
        ("S2", 60),
        ("S3", 60),
        ("S4", 80),
    ]
    assert (sel.seed, sel.tag, sel.max_episodes) == (7001, 5, 300)
    assert (sel.control.size, sel.control.min_size) == (60, 40)
    assert cfg.request.prompt_id == "erb-temporal-v1" and cfg.request.rate_hz == 2.0
    assert cfg.partition.prompt_version == "erb-v1" and cfg.partition.resolution == (320, 240)
    # the time gap is the ground-truth config's value, not a second copy
    assert load_gt_config().temporal.max_time_gap_sec == 1.5
    assert len(cfg.digest()) == 64 and cfg.digest() == load_audit_config().digest()


def _variant(tmp_path: Path, mutate: Callable[[dict[str, Any]], object]) -> Path:
    text = (Path(__file__).resolve().parents[3] / "configs/pipeline/er/audit.yaml").read_text(
        "utf-8"
    )
    raw: dict[str, Any] = yaml.safe_load(text)  # pyright: ignore[reportUnknownMemberType]
    mutate(raw)
    out = tmp_path / "audit.yaml"
    out.write_text(json.dumps(raw), encoding="utf-8")  # JSON is YAML
    return out


def test_config_rejects_unknown_keys_and_inconsistent_values(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_audit_config(_variant(tmp_path, lambda r: r["selection"].update(typo=1)))
    with pytest.raises(ValidationError, match="output cap"):
        load_audit_config(
            _variant(tmp_path, lambda r: r["partition"]["caps"].update({"erb-temporal-v1": 999}))
        )
    with pytest.raises(ValidationError, match="unknown answer models"):
        load_audit_config(
            _variant(tmp_path, lambda r: r["partition"]["schema_models"].append("Nope"))
        )
    with pytest.raises(ValidationError, match="unique"):
        load_audit_config(_variant(tmp_path, lambda r: r["selection"]["strata"][1].update(id="S1")))


# ====================================================================================== selection
def test_selection_strata_are_disjoint_and_follow_the_adr_order() -> None:
    pool = [
        # stack drop on a UR5e capsule: S1 wins over S3 (assigned in the ADR order)
        cand(1, task="stack", robot="ur5e_2f85", shape="capsule", success=False, mode="drop"),
        cand(2, robot="ur5e_2f85", shape="capsule"),  # S3
        cand(3, success=True, tokens=["TANGENTIAL_SLIP"]),  # S2
        cand(
            4, task="stack", success=False, mode="collision", tokens=["COLLISION_UNEXPECTED"]
        ),  # S4
        cand(5, success=True, tokens=["CONTACT_START"]),  # control
    ]
    sel = select_audit_episodes(pool)
    got = {e.episode_id: e.stratum for e in sel.episodes}
    assert got == {
        ulid(1): "S1",
        ulid(2): "S3",
        ulid(3): "S2",
        ulid(4): "S4",
        ulid(5): "control",
    }
    assert sel.membership["S3"] == 2  # before disjointness the stack episode is also an S3 member
    assert sel.assigned["S3"] == 1
    assert [e.episode_id for e in sel.episodes] == sorted(got)


@pytest.mark.parametrize(
    ("mode", "tokens", "in_s5"),
    [
        ("drop", [], True),
        ("drop", ["GRASP_LOSS"], True),  # D-10: drop needs OBJECT_DROP
        ("drop", ["OBJECT_DROP"], False),
        ("collision", [], True),
        ("collision", ["COLLISION_UNEXPECTED"], False),
        ("slip", [], True),
        ("slip", ["GRASP_LOSS"], False),
        ("slip", ["TANGENTIAL_SLIP"], False),
        ("timeout", [], False),  # no consistent token exists for a timeout
    ],
)
def test_stratum_s5_is_a_failure_without_a_consistent_event_token(
    mode: str, tokens: list[str], in_s5: bool
) -> None:
    sel = select_audit_episodes(
        [cand(1, task="cluttered_pick", success=False, mode=mode, tokens=tokens)]
    )
    assert (sel.episodes[0].stratum == "S5") is in_s5


def test_a_stratum_above_its_cap_keeps_a_seeded_subset() -> None:
    pool = _strata_pool(100, 0, 0, 0, 0, 5)
    sel = select_audit_episodes(pool)
    chosen = [e.episode_id for e in sel.episodes if e.stratum == "S1"]
    assert len(chosen) == 60 and sel.membership["S1"] == 100 and sel.assigned["S1"] == 100
    assert set(chosen) < {c.episode_id for c in pool}
    assert select_audit_episodes(pool) == sel


def test_measured_adr_membership_fits_without_trimming() -> None:
    sel = select_audit_episodes(_strata_pool(31, 68, 22, 41, 78, 400))
    assert len(sel.episodes) == 31 + 68 + 22 + 41 + 78 + 60 == 300
    assert not any(sel.trimmed.values())


def test_total_above_300_trims_the_control_first_then_the_largest_stratum() -> None:
    sel = select_audit_episodes(_strata_pool(70, 90, 70, 70, 90, 100))
    assert len(sel.episodes) == 300
    assert sel.selected["control"] == 40  # never below min_size
    assert {sid: n for sid, n in sel.selected.items() if sid != "control"} == dict.fromkeys(
        ("S1", "S5", "S2", "S3", "S4"), 52
    )
    assert sel.trimmed == {"S1": 8, "S5": 28, "S2": 8, "S3": 8, "S4": 28, "control": 20}
    caps = {s.id: s.cap for s in load_audit_config().selection.strata}
    assert all(sel.selected[sid] <= cap for sid, cap in caps.items())


def test_a_small_pool_gives_a_small_control() -> None:
    sel = select_audit_episodes([cand(i) for i in range(1, 8)])
    assert sel.selected["control"] == 7 and len(sel.episodes) == 7


def test_selection_is_deterministic_and_independent_of_input_order() -> None:
    pool = _strata_pool(70, 90, 70, 70, 90, 100)
    base = select_audit_episodes(pool)
    shuffled = [pool[int(i)] for i in np.random.default_rng(3).permutation(len(pool))]
    assert select_audit_episodes(shuffled) == base
    assert select_audit_episodes(pool) == base
    other_tag = load_audit_config().model_copy(
        update={
            "selection": load_audit_config().selection.model_copy(update={"tag": 6}),
        }
    )
    assert select_audit_episodes(pool, other_tag).episode_ids != base.episode_ids
    assert base.seed == 7001 and base.tag == 5 and len(base.config_sha256) == 64


def test_selection_uses_no_global_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("global RNG used (invariant 9)")

    for name in ("seed", "rand", "random", "randint", "choice", "permutation", "shuffle", "normal"):
        monkeypatch.setattr(np.random, name, refuse)
    pool = _strata_pool(70, 90, 70, 70, 90, 100)
    assert len(select_audit_episodes(pool).episodes) == 300
    source = (
        Path(__file__).resolve().parents[3] / "src/robosearch/pipeline/er_audit.py"
    ).read_text("utf-8")
    assert "import random" not in source and "np.random.default_rng" in source


def test_duplicate_candidates_are_refused() -> None:
    with pytest.raises(AuditError, match="duplicate"):
        select_audit_episodes([cand(1), cand(1)])


def test_selection_json_is_clean() -> None:
    sel = select_audit_episodes(_strata_pool(3, 3, 3, 3, 3, 10))
    doc = json.dumps(sel.to_json())
    assert "membership_before_disjointness" in doc and "/" not in doc.replace("://", "")


# ===================================================================================== kf2fps
def _stamps(n: int = 121, start: float = 0.0) -> F64:
    """~30 fps with a deliberately irregular axis (``t[i] != i / 30``)."""
    i = np.arange(n, dtype=np.float64)
    return start + i / 30.0 + 1e-4 * np.sin(i)


def test_kf2fps_picks_the_nearest_stored_frames_at_two_fps() -> None:
    ts = _stamps()
    idx = kf2fps_indices(ts, 2.0)
    assert len(idx) == 9  # tau = 0, 0.5, ..., 4.0
    taus = np.arange(9) / 2.0
    brute = [int(np.argmin(np.abs(ts - t))) for t in taus]
    assert list(idx) == brute
    assert bool(np.isin(ts[list(idx)], ts).all())


def test_kf2fps_is_relative_to_the_first_stored_time_and_breaks_ties_low() -> None:
    ts = np.array([0.2, 0.45, 0.95, 1.2], dtype=np.float64)
    # taus: 0.2, 0.7, 1.2; 0.7 is equidistant from 0.45 and 0.95 -> the lowest index (1)
    assert kf2fps_indices(ts, 2.0) == (0, 1, 3)


@pytest.mark.parametrize(
    "bad",
    [np.array([]), np.array([0.0, 0.0, 1.0]), np.array([0.0, float("nan")]), np.zeros((2, 2))],
)
def test_kf2fps_refuses_a_bad_axis(bad: F64) -> None:
    with pytest.raises(AuditError):
        kf2fps_indices(bad, 2.0)


def test_kf2fps_refuses_more_labels_than_two_digits() -> None:
    with pytest.raises(AuditError, match="exceed"):
        kf2fps_indices(_stamps(), 30.0, max_frames=100)


def test_a_single_frame_episode_has_one_labelled_frame() -> None:
    assert kf2fps_indices(np.array([0.0]), 2.0) == (0,)


# ===================================================================================== request
class _Stream:
    def __init__(self, ts: F64, marker: int, size: tuple[int, int] = (240, 320)) -> None:
        self._ts, self._marker, self._size = ts, marker, size

    @property
    def timestamps_sec(self) -> F64:
        return self._ts

    def read_frames(self, indices: Sequence[int]) -> U8:
        return np.full((len(indices), *self._size, 3), self._marker, dtype=np.uint8)


def test_the_temporal_request_carries_labelled_stored_frames() -> None:
    cfg = load_audit_config()
    ts = _stamps()
    stream = _Stream(ts, 7)
    built = build_temporal_request(ulid(1), "bin_place", "cylinder", ts, stream.read_frames, cfg)
    req = built.request
    assert [f.label for f in req.frames] == [f"F{j:02d}" for j in range(9)]
    assert req.frames[0].text == "F00 t=0.000s"
    assert bool(np.isin([f.t_sec for f in req.frames], ts).all())
    assert [r.t_sec for r in built.frames] == [f.t_sec for f in req.frames]
    assert [r.frame_index for r in built.frames] == list(kf2fps_indices(ts, 2.0))
    assert built.item_id == "erb-temporal-v1/all" and built.labels[-1] == "F08"
    assert "places it into the bin" in req.prompt and "cylinder" in req.prompt
    assert "{task_sentence}" not in req.prompt and "{shape}" not in req.prompt
    assert (req.max_output_tokens, req.thinking_level, req.tools) == (2048, "low", ())
    assert req.system_instruction == "Be precise. Reply with ONLY the JSON."
    assert req.frames[3].camera == "third_person_cam"


def test_an_unknown_task_type_takes_the_default_sentence() -> None:
    cfg = load_audit_config()
    ts = _stamps()
    built = build_temporal_request(
        ulid(1), "juggle", "ellipsoid", ts, _Stream(ts, 1).read_frames, cfg
    )
    assert "manipulates the ellipsoid" in built.request.prompt


def test_frames_of_another_size_are_refused_never_resized() -> None:
    cfg = load_audit_config()
    ts = _stamps()
    with pytest.raises(AuditError, match="640x480"):
        build_temporal_request(
            ulid(1), "stack", "box", ts, _Stream(ts, 1, (480, 640)).read_frames, cfg
        )


def test_label_time_maps_only_through_the_frames_that_were_sent() -> None:
    refs = [
        ERFrameRef(label="F00", frame_index=0, t_sec=0.0),
        ERFrameRef(label="F01", frame_index=15, t_sec=0.5003),
    ]
    assert label_time_sec(refs, "F01") == 0.5003
    assert label_time_sec(refs, None) is None
    with pytest.raises(AuditError, match="not one of"):
        label_time_sec(refs, "F02")


# ================================================================================= the rules
GT = load_gt_config()
REFS = tuple(ERFrameRef(label=f"F{j:02d}", frame_index=15 * j, t_sec=0.5 * j) for j in range(9))


def times(
    mode: str, *, detector: float | None = None, monitor: float | None = None
) -> FailureTimes:
    return FailureTimes(
        failure_mode=mode,
        monitor_sec=monitor,
        monitor_key=None if monitor is None else "drop_onset_sec",
        detector_sec=detector,
        detector_token=None if detector is None else PhysicsEventType.OBJECT_DROP,
        detector_gap_candidate=monitor is not None and detector is None,
    )


def facts(
    n: int,
    *,
    task: str = "pick_and_place",
    success: bool = False,
    mode: str = "drop",
    detector: float | None = None,
    monitor: float | None = None,
    shape: str = "box",
    robot: str = "franka_panda",
) -> AuditEpisodeFacts:
    return AuditEpisodeFacts(
        episode_id=ulid(n),
        scenario=task,
        task_type=task,
        robot_model=robot,
        target_shape=shape,
        task_success=success,
        failure_mode="none" if success else mode,
        failure_times=times("none" if success else mode, detector=detector, monitor=monitor),
    )


def answer(
    outcome: EROutcome, *, failure: str | None = None, completion: str | None = None
) -> ERTemporalAnswer:
    return ERTemporalAnswer(completion_frame=completion, failure_frame=failure, outcome=outcome)


def judge(f: AuditEpisodeFacts, a: ERTemporalAnswer, *, gap: bool = True) -> EpisodeJudgement:
    cfg = load_audit_config().disagreement.model_copy(update={"list_gap_candidates": gap})
    return judge_episode(f, a, REFS, stratum="S1", partition_id="p__v__00000000", gt=GT, cfg=cfg)


def test_agreeing_answers_are_not_disagreements() -> None:
    ok_success = judge(facts(1, success=True), answer(EROutcome.success, completion="F06"))
    assert ok_success.rules == () and not ok_success.listed
    ok_drop = judge(facts(2, detector=2.2), answer(EROutcome.object_dropped, failure="F04"))
    assert ok_drop.rules == () and ok_drop.row["time_gap_sec"] == pytest.approx(0.2)
    toppled = judge(facts(3, detector=2.0), answer(EROutcome.object_toppled, failure="F04"))
    assert toppled.rules == ()  # object_toppled maps to drop (gt.yaml)
    for mode in ("timeout", "slip"):  # not_completed agrees with either
        assert judge(facts(4, mode=mode), answer(EROutcome.not_completed)).rules == ()


def test_rule_a_er_success_on_a_failed_episode_and_the_reverse() -> None:
    j = judge(facts(1, detector=2.0), answer(EROutcome.success, completion="F07"))
    assert j.rules == ("a", "b")
    j = judge(facts(2, success=True), answer(EROutcome.object_dropped, failure="F03"))
    assert j.rules == ("a", "b")  # success label "none" does not agree with a drop either
    assert j.row["er_failure_time_sec"] == 1.5 and j.row["detector_time_sec"] is None


def test_rule_b_failure_mode_disagreement_only() -> None:
    j = judge(facts(1, mode="drop", detector=2.0), answer(EROutcome.collision, failure="F04"))
    assert j.rules == ("b",)
    j = judge(
        facts(2, mode="collision", detector=1.0), answer(EROutcome.not_completed, failure="F02")
    )
    assert j.rules == ("b",)


def test_unclear_is_never_a_disagreement() -> None:
    for f in (facts(1, success=True), facts(2, detector=2.0)):
        j = judge(f, answer(EROutcome.unclear))
        assert j.rules == () and j.unclear and not j.listed


def test_rule_b_is_skipped_for_a_failure_mode_without_an_er_outcome() -> None:
    f = facts(1, mode="divergence")
    j = judge(f, answer(EROutcome.not_completed))
    assert j.rules == ()


def test_rule_c_threshold_is_the_gt_config_gap_and_strict() -> None:
    assert GT.temporal.max_time_gap_sec == 1.5
    at_limit = judge(facts(1, detector=0.5), answer(EROutcome.object_dropped, failure="F04"))
    assert at_limit.row["time_gap_sec"] == 1.5 and at_limit.rules == ()
    over = judge(facts(2, detector=0.4), answer(EROutcome.object_dropped, failure="F04"))
    assert over.rules == ("c",) and over.row["reference"] == "detector"
    assert over.row["time_gap_sec"] == pytest.approx(1.6)
    # a larger gap in the config moves the threshold: the number is not hardcoded
    wide = GT.model_copy(
        update={"temporal": GT.temporal.model_copy(update={"max_time_gap_sec": 2.0})}
    )
    j = judge_episode(
        facts(3, detector=0.4),
        answer(EROutcome.object_dropped, failure="F04"),
        REFS,
        stratum="S1",
        partition_id="p__v__00000000",
        gt=wide,
        cfg=load_audit_config().disagreement,
    )
    assert j.rules == ()


def test_rule_c_needs_both_times() -> None:
    no_er_time = judge(facts(1, detector=0.4), answer(EROutcome.object_dropped, failure=None))
    assert no_er_time.rules == ()
    no_physics_time = judge(facts(2, success=True), answer(EROutcome.success, failure="F04"))
    assert no_physics_time.rules == ()


def test_detector_gap_candidate_lists_both_times() -> None:
    j = judge(
        facts(1, mode="slip", detector=None, monitor=2.0),
        answer(EROutcome.not_completed, failure="F04"),
    )
    assert j.gap_candidate and j.rules == ("c_gap",)
    row = j.row
    assert row["detector_time_sec"] is None and row["detector_event"] is None
    assert row["monitor_time_sec"] == 2.0 and row["er_failure_time_sec"] == 2.0
    assert row["reference"] == "monitor" and row["detector_gap_candidate"] is True
    far = judge(facts(2, mode="slip", monitor=2.0), answer(EROutcome.not_completed, failure="F08"))
    assert far.rules == ("c", "c_gap") and far.row["time_gap_sec"] == 2.0
    silent = judge(facts(3, mode="slip", monitor=2.0), answer(EROutcome.not_completed))
    assert silent.rules == () and silent.gap_candidate  # counted, nothing for ER to corroborate
    off = judge(
        facts(4, mode="slip", monitor=2.0),
        answer(EROutcome.not_completed, failure="F04"),
        gap=False,
    )
    assert off.rules == ()


def test_an_answer_naming_an_unsent_label_cannot_be_judged() -> None:
    with pytest.raises(AuditError):
        judge(facts(1), answer(EROutcome.object_dropped, failure="F77"))


def test_row_is_json_and_stable() -> None:
    j = judge(facts(1, detector=0.4), answer(EROutcome.object_dropped, failure="F04"))
    text = json.dumps(j.row, sort_keys=True)
    assert json.loads(text) == dict(j.row)
    assert j.row["max_time_gap_sec"] == 1.5 and j.row["rules"] == ["c"]


# ===================================================================== runner (mock + oracle)
STAMPS = _stamps()


@dataclass(frozen=True)
class Case:
    marker: int
    cand: AuditCandidate
    facts: AuditEpisodeFacts
    er: ERTemporalAnswer
    expected: tuple[str, ...]


def _cases() -> list[Case]:
    def mk(
        n: int,
        er: ERTemporalAnswer,
        expected: tuple[str, ...],
        *,
        task: str = "pick_and_place",
        success: bool = False,
        mode: str = "drop",
        tokens: Sequence[str] = (),
        detector: float | None = None,
        monitor: float | None = None,
    ) -> Case:
        return Case(
            marker=n,
            cand=cand(
                n, task=task, success=success, mode="none" if success else mode, tokens=tokens
            ),
            facts=facts(
                n, task=task, success=success, mode=mode, detector=detector, monitor=monitor
            ),
            er=er,
            expected=expected,
        )

    return [
        mk(
            1,
            answer(EROutcome.object_dropped, failure="F04"),
            (),
            task="stack",
            tokens=["OBJECT_DROP"],
            detector=2.0,
        ),
        mk(
            2,
            answer(EROutcome.success, completion="F06"),
            (),
            success=True,
            tokens=["CONTACT_START"],
        ),
        mk(
            3,
            answer(EROutcome.success, completion="F06"),
            ("a", "b"),
            task="cluttered_pick",
            detector=2.0,
        ),
        mk(4, answer(EROutcome.unclear), (), success=True, tokens=["CONTACT_START"]),
        mk(
            5,
            answer(EROutcome.collision, failure="F06"),
            ("c",),
            task="cluttered_pick",
            mode="collision",
            tokens=["COLLISION_UNEXPECTED"],
            detector=0.5,
        ),
        mk(
            6,
            answer(EROutcome.not_completed, failure="F04"),
            ("c_gap",),
            task="cluttered_pick",
            mode="slip",
            monitor=2.0,
        ),
    ]


class _World:
    """Fake labels, fake frames and an oracle for the cases (frame colour = case marker)."""

    def __init__(
        self, cases: Sequence[Case], answers: Mapping[int, ERTemporalAnswer] | None = None
    ) -> None:
        self.cases = {ulid(c.marker): c for c in cases}
        self.answers = {c.marker: c.er for c in cases} if answers is None else dict(answers)
        self.missing_frames: set[str] = set()
        self.source_errors: set[str] = set()

    # AuditEpisodeSource
    def facts(self, episode_id: str) -> AuditEpisodeFacts:
        if episode_id in self.source_errors:
            raise AuditSourceError("no_ground_truth")
        return self.cases[episode_id].facts

    # KeyframeMedia
    def open_stream(self, episode_id: str, camera: str) -> _Stream | None:
        assert camera == "third_person_cam"
        if episode_id in self.missing_frames:
            return None
        return _Stream(STAMPS, self.cases[episode_id].marker)

    # ERMockOracle
    def oracle(self, request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        assert schema is ERTemporalAnswer
        assert request.frames[0].label == "F00"
        return self.answers[int(request.frames[0].image[0, 0, 0])]

    def reasoner(self, **kw: Any) -> MockEmbodiedReasoner:
        return MockEmbodiedReasoner(self.oracle, task=AUDIT_TASK, **kw)


def _lake(tmp_path: Path, name: str = "lake") -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path / name))


def _selection(cases: Sequence[Case]) -> AuditSelection:
    return select_audit_episodes([c.cand for c in cases])


def test_selection_of_the_scenario_cases_covers_several_strata() -> None:
    sel = _selection(_cases())
    got = {e.episode_id: e.stratum for e in sel.episodes}
    assert got[ulid(1)] == "S1" and got[ulid(3)] == "S5" and got[ulid(5)] == "S4"
    assert got[ulid(6)] == "S5" and got[ulid(2)] == got[ulid(4)] == "control"


def _run_all(
    tmp_path: Path, world: _World, name: str = "lake"
) -> tuple[LakePaths, AuditSelection, str]:
    lake = _lake(tmp_path, name)
    sel = _selection(list(world.cases.values()))
    report = run_audit(lake, world.reasoner(), sel, world, world)
    return lake, sel, report.partition_id


def test_mock_run_stores_one_record_per_episode_and_the_rules_fire(tmp_path: Path) -> None:
    world = _World(_cases())
    lake, sel, pid = _run_all(tmp_path, world)
    assert pid == audit_partition("mock", "mock", "mock", load_audit_config()).partition_id
    ts = STAMPS
    for eid in sel.episode_ids:
        record = read_er_record(lake, eid, pid)
        assert record is not None and record.partition.partition_id == pid
        (item,) = record.items
        assert item.status == "ok" and item.item_id == "erb-temporal-v1/all"
        assert item.frames and bool(np.isin([f.t_sec for f in item.frames], ts).all())
        assert [f.label for f in item.frames] == [f"F{j:02d}" for j in range(9)]
    ev = evaluate_audit(lake, sel, world, pid)
    assert not ev.unevaluated and len(ev.judgements) == 6
    got = {j.episode_id: j.rules for j in ev.judgements}
    assert got == {ulid(c.marker): c.expected for c in world.cases.values()}
    assert [j.episode_id for j in ev.disagreements] == [ulid(3), ulid(5), ulid(6)]
    assert sum(j.unclear for j in ev.judgements) == 1
    assert sum(j.gap_candidate for j in ev.judgements) == 1


def test_a_finished_run_is_not_repeated(tmp_path: Path) -> None:
    world = _World(_cases())
    lake, sel, pid = _run_all(tmp_path, world)
    digest = er_digest(iter_er_records(lake, pid))
    reasoner = world.reasoner()
    again = run_audit(lake, reasoner, sel, world, world)
    assert reasoner.call_count == 0
    assert (again.n_called, again.n_already_done) == (0, 6)
    assert pending_episodes(lake, sel, pid) == ()
    assert er_digest(iter_er_records(lake, pid)) == digest


def test_a_record_of_bench_repeats_does_not_finish_the_audit_episode(tmp_path: Path) -> None:
    """P7-RV2f: audit and bench share a partition and a record file; only the audit item counts."""
    from robosearch.storage.er_store import write_er_record

    world = _World(_cases())
    lake, sel, pid = _run_all(tmp_path, world)
    eid = sel.episode_ids[0]
    record = read_er_record(lake, eid, pid)
    assert record is not None
    (audit_item,) = record.items
    repeats = tuple(
        audit_item.model_copy(update={"item_id": f"{audit_item.item_id}#r{k}"}) for k in (2, 3)
    )
    only_repeats = record.model_copy(update={"items": repeats})
    write_er_record(lake, only_repeats, partition_id=pid, episode_id=eid)
    assert pending_episodes(lake, sel, pid) == (eid,)
    before = evaluate_audit(lake, sel, world, pid)
    assert (eid, "no_item") in before.unevaluated
    reasoner = world.reasoner()
    report = run_audit(lake, reasoner, sel, world, world)
    assert (report.n_called, report.n_already_done) == (1, 5) and reasoner.call_count == 1
    merged = read_er_record(lake, eid, pid)
    assert merged is not None
    assert sorted(i.item_id for i in merged.items) == [
        "erb-temporal-v1/all",
        "erb-temporal-v1/all#r2",
        "erb-temporal-v1/all#r3",
    ]
    assert pending_episodes(lake, sel, pid) == ()
    after = evaluate_audit(lake, sel, world, pid)
    assert not after.unevaluated and len(after.judgements) == 6


class _Killed(BaseException):
    """A process kill: not an ``Exception``, so nothing in the runner can swallow it."""


class _KilledAfter(MockEmbodiedReasoner):
    def __init__(self, oracle: Any, survive: int) -> None:
        super().__init__(oracle, task=AUDIT_TASK)
        self._survive = survive
        self._seen = 0

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        self._seen += 1
        if self._seen > self._survive:
            raise _Killed
        return super().reason_json(
            request, schema, max_retries=max_retries, timeout_sec=timeout_sec
        )


def test_a_killed_run_resumes_without_repeating_finished_episodes(tmp_path: Path) -> None:
    world = _World(_cases())
    clean_lake, sel, pid = _run_all(tmp_path, world, "clean")
    lake = _lake(tmp_path, "killed")
    with pytest.raises(_Killed):
        run_audit(lake, _KilledAfter(world.oracle, 3), sel, world, world)
    first_three = list(sel.episode_ids[:3])
    assert [read_er_record(lake, e, pid) is not None for e in sel.episode_ids] == [True] * 3 + [
        False
    ] * 3
    assert pending_episodes(lake, sel, pid) == sel.episode_ids[3:]
    leftovers = [p for p in (tmp_path / "killed").rglob("*.tmp")]
    assert leftovers == []
    resumed = world.reasoner()
    report = run_audit(lake, resumed, sel, world, world)
    assert resumed.call_count == 3 and report.n_called == 3 and report.n_already_done == 3
    assert er_digest(iter_er_records(lake, pid)) == er_digest(iter_er_records(clean_lake, pid))
    assert first_three == list(sel.episode_ids[:3])


def test_failed_items_are_recorded_and_retried_only_on_request(tmp_path: Path) -> None:
    world = _World(_cases())
    lake = _lake(tmp_path)
    sel = _selection(list(world.cases.values()))
    broken = world.reasoner(noise=NoiseSpec(fail_prob=1.0))
    report = run_audit(lake, broken, sel, world, world)
    pid = report.partition_id
    assert (report.n_called, report.n_failed, report.n_ok) == (6, 6, 0)
    record = read_er_record(lake, sel.episode_ids[0], pid)
    assert record is not None and record.items[0].error_class is ERErrorClass.invalid_output
    ev = evaluate_audit(lake, sel, world, pid)
    assert not ev.judgements and {r for _, r in ev.unevaluated} == {"failed_item:invalid_output"}
    good = world.reasoner()
    assert run_audit(lake, good, sel, world, world).n_called == 0 and good.call_count == 0
    assert pending_episodes(lake, sel, pid, retry_failed=True) == sel.episode_ids
    retry = run_audit(lake, good, sel, world, world, retry_failed=True)
    assert (retry.n_called, retry.n_ok) == (6, 6)
    assert len(evaluate_audit(lake, sel, world, pid).judgements) == 6


def test_an_answer_naming_an_unsent_label_is_a_failed_item(tmp_path: Path) -> None:
    cases = _cases()[:2]
    bad = {
        1: ERTemporalAnswer.model_construct(
            completion_frame=None, failure_frame="F77", outcome=EROutcome.object_dropped
        )
    }
    world = _World(cases, {**{c.marker: c.er for c in cases}, **bad})
    lake = _lake(tmp_path)
    sel = _selection(cases)
    report = run_audit(lake, world.reasoner(), sel, world, world)
    assert (report.n_ok, report.n_failed) == (1, 1)
    record = read_er_record(lake, ulid(1), report.partition_id)
    assert record is not None
    assert (
        record.items[0].status == "failed"
        and record.items[0].error_class is ERErrorClass.invalid_output
    )
    assert record.items[0].response_text is not None and "F77" in record.items[0].response_text


def test_the_reasoner_must_belong_to_the_audit_task(tmp_path: Path) -> None:
    world = _World(_cases())
    other = MockEmbodiedReasoner(world.oracle)  # task er_bench
    with pytest.raises(ValueError, match="er_annotate"):
        run_audit(_lake(tmp_path), other, _selection(_cases()), world, world)


def test_episodes_without_frames_or_labels_are_skipped_and_reported(tmp_path: Path) -> None:
    world = _World(_cases())
    world.missing_frames.add(ulid(1))
    world.source_errors.add(ulid(2))
    lake = _lake(tmp_path)
    sel = _selection(_cases())
    reasoner = world.reasoner()
    report = run_audit(lake, reasoner, sel, world, world)
    assert dict(report.skipped) == {
        ulid(1): "no_rendered_frames",
        ulid(2): "source:no_ground_truth",
    }
    assert reasoner.call_count == 4 and report.n_called == 4
    assert read_er_record(lake, ulid(1), report.partition_id) is None
    ev = evaluate_audit(lake, sel, world, report.partition_id)
    assert dict(ev.unevaluated) == {ulid(1): "no_record", ulid(2): "no_record"}


class _Refusing(MockEmbodiedReasoner):
    def __init__(self, error: Exception) -> None:
        super().__init__(None, task=AUDIT_TASK)
        self._error = error

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        raise self._error


@pytest.mark.parametrize(
    "error", [ApiNotAllowedError("api tier is not allowed"), RuntimeError("bug")]
)
def test_run_stopping_errors_propagate_and_write_nothing(tmp_path: Path, error: Exception) -> None:
    world = _World(_cases())
    lake = _lake(tmp_path)
    sel = _selection(_cases())
    with pytest.raises(type(error)):
        run_audit(lake, _Refusing(error), sel, world, world)
    pid = audit_partition("mock", "mock", "mock", load_audit_config()).partition_id
    assert pending_episodes(lake, sel, pid) == sel.episode_ids


def test_a_pinned_local_revision_enters_the_partition_slug() -> None:
    cfg = load_audit_config()
    pinned = audit_partition(
        "mlx_local", "qwen2-vl-2b", "01af461cdb9574acc09084a0ef94e216e142b085", cfg
    )
    assert pinned.partition_id.startswith("qwen2-vl-2b-r01af461c__erb-v1__")
    assert audit_partition("mlx_local", "m", "mock", cfg).partition_id.startswith("m__erb-v1__")
    other = cfg.model_copy(
        update={"partition": cfg.partition.model_copy(update={"resolution": (640, 480)})}
    )
    assert (
        audit_partition("mock", "mock", None, other).partition_id
        != audit_partition("mock", "mock", None, cfg).partition_id
    )


# ===================================================================================== writer
def _evaluated(tmp_path: Path, name: str) -> tuple[AuditSelection, AuditEvaluation, AuditConfig]:
    world = _World(_cases())
    lake, sel, pid = _run_all(tmp_path, world, name)
    return sel, evaluate_audit(lake, sel, world, pid), load_audit_config()


def test_outputs_are_deterministic_clean_and_carry_their_digests(tmp_path: Path) -> None:
    sel, ev, cfg = _evaluated(tmp_path, "lake-a")
    out_a, out_b = tmp_path / "out-a", tmp_path / "out-b"
    res_a = write_audit_outputs(out_a, sel, ev, cfg)
    res_b = write_audit_outputs(out_b, sel, ev, cfg)
    assert res_a == res_b and res_a.n_disagreements == 3
    names = ["disagreements.jsonl", "selection.json", "summary.json"]
    for name in names:
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()
        assert str(tmp_path).encode() not in (out_a / name).read_bytes()
    assert (
        hashlib.sha256((out_a / "disagreements.jsonl").read_bytes()).hexdigest()
        == res_a.disagreements_sha256
    )
    assert (
        hashlib.sha256((out_a / "selection.json").read_bytes()).hexdigest()
        == res_a.selection_sha256
    )
    assert hashlib.sha256((out_a / "summary.json").read_bytes()).hexdigest() == res_a.summary_sha256
    rows = [
        json.loads(line) for line in (out_a / "disagreements.jsonl").read_text("utf-8").splitlines()
    ]
    assert (
        [r["episode_id"] for r in rows]
        == sorted(r["episode_id"] for r in rows)
        == [ulid(3), ulid(5), ulid(6)]
    )
    assert all(r["rules"] for r in rows) and all(set(r) == set(rows[0]) for r in rows)
    summary = json.loads((out_a / "summary.json").read_text("utf-8"))
    assert summary["selection_sha256"] == res_a.selection_sha256
    assert summary["disagreements_sha256"] == res_a.disagreements_sha256
    assert summary["by_rule"] == {"a": 1, "b": 1, "c": 1, "c_gap": 1}
    assert summary["n_unclear"] == 1 and summary["n_detector_gap_candidates"] == 1
    assert sum(s["disagreements"] for s in summary["by_stratum"].values()) == 3
    assert summary["max_time_gap_sec"] == 1.5 and summary["n_evaluated"] == 6
    assert sorted(p.name for p in out_a.iterdir()) == names


def test_outputs_refuse_a_path_or_a_secret(tmp_path: Path) -> None:
    sel, ev, cfg = _evaluated(tmp_path, "lake-c")
    j = ev.disagreements[0]
    dirty = EpisodeJudgement(
        episode_id=j.episode_id,
        stratum=j.stratum,
        rules=j.rules,
        unclear=False,
        gap_candidate=False,
        row={**j.row, "note": "/Users/someone/data/x"},
    )
    bad = AuditEvaluation(
        partition_id=ev.partition_id,
        max_time_gap_sec=ev.max_time_gap_sec,
        judgements=(dirty,),
        unevaluated=(),
        strata=ev.strata,
    )
    with pytest.raises(AuditError, match="absolute path"):
        write_audit_outputs(tmp_path / "out", sel, bad, cfg)
    assert not (tmp_path / "out").exists()


# ============================================================================== fixture lake
_RUN_ID = "bench-diverse-tiny"


def _segments(eid: str, tokens: str) -> tuple[SegmentAnnotation, ...]:
    out: list[SegmentAnnotation] = []
    for k, tok in enumerate(["", tokens]):
        data = segment_data()
        data.pop("vectors")
        data.pop("uris")
        data.update(
            segment_id=f"{eid}:sliding_2s:{k:03d}",
            episode_id=eid,
            start_sec=0.5 * k,
            end_sec=0.5 * k + 2.0,
            event_sequence_tokens=tok,
        )
        out.append(SegmentAnnotation.model_validate(data))
    return tuple(out)


@dataclass(frozen=True)
class LakeEpisode:
    n: int
    task: str
    robot: str
    shape: str
    success: bool
    mode: str
    tokens: str
    rendered: bool = True
    detector: float | None = None


_LAKE_EPISODES = (
    LakeEpisode(
        1, "stack", "franka_panda", "box", False, "drop", "CONTACT_START OBJECT_DROP", detector=2.0
    ),
    LakeEpisode(
        2, "pick_and_place", "franka_panda", "box", True, "none", "CONTACT_START TANGENTIAL_SLIP"
    ),
    LakeEpisode(3, "pick_and_place", "ur5e_2f85", "capsule", True, "none", "CONTACT_START"),
    LakeEpisode(
        4, "pick_and_place", "franka_panda", "box", True, "none", "CONTACT_START", rendered=False
    ),
    LakeEpisode(5, "pick_and_place", "franka_panda", "sphere", True, "none", "CONTACT_START"),
    LakeEpisode(6, "cluttered_pick", "franka_panda", "cylinder", False, "drop", "CONTACT_START"),
)


def _build_lake(tmp_path: Path) -> LakePaths:
    lake = _lake(tmp_path, "fixture")
    rows: list[dict[str, Any]] = []
    store = AnnotationStore(lake)
    for ep in _LAKE_EPISODES:
        eid = ulid(ep.n)
        data = episode_data()
        data.update(
            episode_id=eid,
            run_id=_RUN_ID,
            robot_model=ep.robot,
            task_type=ep.task,
            task_success=ep.success,
            failure_mode=ep.mode,
            rendered=ep.rendered,
        )
        rows.append(data)
        gt = {
            "episode": {
                "episode_id": eid,
                "task_type": ep.task,
                "robot_model": ep.robot,
                "task_success": ep.success,
                "failure_mode": ep.mode,
            },
            "scenario": {"layout": {"target": {"shape": ep.shape, "slot": "box"}}},
            "outcome": {"metrics": {"drop_onset_sec": 2.0}},
        }
        gt_path = tmp_path / "fixture" / "episodes" / eid / "ground_truth.json"
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt_path.write_text(json.dumps(gt, sort_keys=True), encoding="utf-8")
        store.write(
            AnnotationRecord(
                layout_version=ANNOTATION_LAYOUT_VERSION,
                segment_schema_version=1,
                episode_id=eid,
                run_id=_RUN_ID,
                annotation_config_sha256="d" * 64,
                rendered=ep.rendered,
                duration_sec=4.0,
                pointers=EpisodePointers(video_third_person_camera="third_person_cam"),
                segments=_segments(eid, ep.tokens),
            )
        )
    Catalog(lake).append_episodes(rows)
    return lake


def _lake_hashes(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class _FakeReader:
    def __init__(self, ft: FailureTimes) -> None:
        self._ft = ft
        self.closed = False

    def failure_times(self) -> FailureTimes:
        return self._ft

    def close(self) -> None:
        self.closed = True


def test_candidates_read_the_catalog_ground_truth_and_annotation_tokens(tmp_path: Path) -> None:
    lake = _build_lake(tmp_path)
    scan = read_candidates(lake, _RUN_ID)
    assert not scan.skipped
    assert [c.episode_id for c in scan.candidates] == [
        ulid(n) for n in (1, 2, 3, 5, 6)
    ]  # 4: not rendered
    by_id = {c.episode_id: c for c in scan.candidates}
    c1, c3 = by_id[ulid(1)], by_id[ulid(3)]
    assert (c1.task_type, c1.failure_mode, c1.target_shape) == ("stack", "drop", "box")
    assert c1.event_tokens == {"CONTACT_START", "OBJECT_DROP"} and c1.scenario == "stack"
    assert (c3.robot_model, c3.target_shape, c3.task_success) == ("ur5e_2f85", "capsule", True)
    assert read_candidates(lake, "no-such-run").candidates == ()


def test_missing_label_files_are_skipped_with_a_reason(tmp_path: Path) -> None:
    lake = _build_lake(tmp_path)
    (tmp_path / "fixture" / "episodes" / ulid(2) / "ground_truth.json").unlink()
    (tmp_path / "fixture" / "episodes" / ulid(3) / "annotation.json").unlink()
    (tmp_path / "fixture" / "episodes" / ulid(5) / "ground_truth.json").write_text("{}", "utf-8")
    scan = read_candidates(lake, _RUN_ID)
    assert dict(scan.skipped) == {
        ulid(2): "no_ground_truth",
        ulid(3): "no_annotation",
        ulid(5): "bad_ground_truth",
    }
    assert [c.episode_id for c in scan.candidates] == [ulid(1), ulid(6)]


def test_the_whole_audit_never_touches_labels_or_annotations(tmp_path: Path) -> None:
    lake = _build_lake(tmp_path)
    root = tmp_path / "fixture"
    before = _lake_hashes(root)
    assert any(k.endswith("annotation.json") for k in before) and "catalog" in " ".join(before)

    scan = read_candidates(lake, _RUN_ID)
    sel = select_audit_episodes(scan.candidates)
    got = {e.episode_id: e.stratum for e in sel.episodes}
    assert got[ulid(1)] == "S1" and got[ulid(2)] == "S2" and got[ulid(3)] == "S3"
    assert got[ulid(6)] == "S5" and got[ulid(5)] == "control"

    opened: list[str] = []
    readers: list[_FakeReader] = []
    monitor = {ulid(1): (2.0, 2.0), ulid(6): (None, 2.0)}  # (detector, monitor) per failed episode

    def open_reader(eid: str) -> _FakeReader:
        opened.append(eid)
        detector, mon = monitor[eid]
        reader = _FakeReader(times("drop", detector=detector, monitor=mon))
        readers.append(reader)
        return reader

    source = LakeAuditSource(lake, open_reader=open_reader)
    f1 = source.facts(ulid(1))
    assert (f1.scenario, f1.target_shape, f1.failure_times.detector_sec) == ("stack", "box", 2.0)
    assert source.facts(ulid(3)).failure_times.monitor_sec is None
    assert opened == [ulid(1)]  # a successful episode never opens the ground-truth reader
    assert readers[0].closed

    answers = {
        1: answer(EROutcome.object_dropped, failure="F04"),
        2: answer(EROutcome.success, completion="F05"),
        3: answer(EROutcome.success, completion="F05"),
        5: answer(EROutcome.success, completion="F05"),
        6: answer(EROutcome.object_dropped, failure="F04"),
    }
    world = _World(
        [Case(n, cand(n), facts(n), answers[n], ()) for n in answers],
        {n: a for n, a in answers.items()},
    )
    reasoner = world.reasoner()
    report = run_audit(lake, reasoner, sel, source, world)
    assert report.n_called == 5 and not report.skipped and reasoner.call_count == 5
    ev = evaluate_audit(lake, sel, source, report.partition_id)
    assert not ev.unevaluated
    by_rules = {j.episode_id: j.rules for j in ev.judgements}
    assert by_rules[ulid(6)] == ("c_gap",)  # the detector missed what the monitor saw
    assert by_rules[ulid(1)] == () and by_rules[ulid(2)] == ()
    out = tmp_path / "report"
    write_audit_outputs(out, sel, ev)
    assert (out / "disagreements.jsonl").exists()

    after = _lake_hashes(root)
    new = sorted(set(after) - set(before))
    assert new and all("/er/" in k for k in new)
    assert {k: v for k, v in after.items() if k in before} == before  # every original byte intact
    assert not [k for k in after if k.endswith(".tmp")]


def test_lake_source_reports_unreadable_labels_as_a_reason(tmp_path: Path) -> None:
    lake = _build_lake(tmp_path)
    source = LakeAuditSource(lake)
    (tmp_path / "fixture" / "episodes" / ulid(1) / "ground_truth.json").unlink()
    with pytest.raises(AuditSourceError) as missing:
        source.facts(ulid(1))
    assert missing.value.reason == "no_ground_truth"
    (tmp_path / "fixture" / "episodes" / ulid(2) / "ground_truth.json").write_text("[1]", "utf-8")
    with pytest.raises(AuditSourceError) as broken:
        source.facts(ulid(2))
    assert broken.value.reason == "bad_ground_truth"
