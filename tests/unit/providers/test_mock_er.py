"""ER mock provider (P7-F2): hash-seeded valid answers, oracle injection and seeded noise.

Everything here is hermetic: the mock never opens a socket, never reads a file and never reports
usage (it is free).
"""

from __future__ import annotations

import math
import socket
import threading
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel, JsonValue

from robosearch.providers._agent_checks import PROVIDER_ERROR_PREFIX
from robosearch.providers.base import (
    Captioner,
    CaptionRequest,
    EmbodiedReasoner,
    ERAgentMessage,
    ERAgentReasoner,
    ERAgentRequest,
    ERAgentTurn,
    ERFrame,
    ERRequest,
    ERToolCall,
    ERToolDeclaration,
    ERToolResult,
    Judge,
    JudgeRequest,
    PhysicsFacts,
    Provider,
    StructuredOutputError,
)
from robosearch.providers.factory import build_provider, build_providers
from robosearch.providers.mock import build_mock_provider
from robosearch.providers.mock_er import (
    MockEmbodiedReasoner,
    MockERAgent,
    MockERCaptioner,
    MockERJudge,
    NoiseSpec,
    agent_response_text,
)
from robosearch.schemas.er import (
    AGENT_TOOL_ARG_MODELS,
    ER_ANSWER_MODELS,
    ER_CAPTION_MAX_CHARS,
    MAX_RATIONALE_WORDS,
    ERBox,
    ERBoxList,
    ERCaptionAnswer,
    ERCount,
    ERCounterfactualAnswer,
    ERErrorClass,
    ERJudgeAnswer,
    EROutcome,
    ERPoint,
    ERPointList,
    ERProgress,
    ERProgressAnswer,
    ERTemporalAnswer,
    ERTrajectory,
    ERTrajectoryStep,
    MediaQueryParse,
    RunAttemptArgs,
    gemini_response_schema,
)
from robosearch.schemas.errors import ProviderError
from robosearch.settings import (
    OPTIONAL_TASK_NAMES,
    ProviderTaskConfig,
    Tier,
    load_providers_config,
)

pytestmark = pytest.mark.unit

ER_TASKS = ("er_bench", "er_judge", "er_annotate", "media_query", "er_agent", "er_baseline")


# ----------------------------------------------------------------------------- helpers
def _frames(labels: tuple[str, ...], *, shape: tuple[int, int] = (4, 6)) -> tuple[ERFrame, ...]:
    out: list[ERFrame] = []
    for i, label in enumerate(labels):
        image: NDArray[np.uint8] = np.full((*shape, 3), i % 251, dtype=np.uint8)
        out.append(ERFrame(image=image, t_sec=0.5 * i, camera="third_person_cam", label=label))
    return tuple(out)


def _labels(n: int) -> tuple[str, ...]:
    return tuple(f"F{i:02d}" for i in range(n))


def _req(
    i: int = 0, labels: tuple[str, ...] | None = None, *, repeat: int = 1, prompt: str | None = None
) -> ERRequest:
    chosen = _labels(8) if labels is None else labels
    return ERRequest(
        prompt=prompt if prompt is not None else f"Question number {i}?",
        frames=_frames(chosen),
        max_output_tokens=1024,
        repeat=repeat,
    )


def _ask[T: BaseModel](
    reasoner: MockEmbodiedReasoner, schema: type[T], request: ERRequest | None = None
) -> T:
    return reasoner.reason_json(request or _req(), schema).value


def _within(observed: float, expected: float, n: int, p: float) -> bool:
    """Binomial acceptance: ``observed`` count within 4.5 sigma of ``n * p``."""
    sigma = math.sqrt(n * p * (1.0 - p))
    return abs(observed - n * expected) <= 4.5 * sigma + 1.0


def _point_oracle(
    label: str = "box", n: int = 1
) -> Any:  # a Callable[[ERRequest, type[BaseModel]], BaseModel]
    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return ERPointList(items=tuple(ERPoint(y=500, x=500, label=label) for _ in range(n)))

    return oracle


# ----------------------------------------------------------------------------- identity / protocols
def test_mock_er_roles_and_identity() -> None:
    reasoner = MockEmbodiedReasoner(task="er_bench")
    assert isinstance(reasoner, EmbodiedReasoner) and isinstance(reasoner, Provider)
    info = reasoner.info
    assert (info.provider, info.model, info.tier, info.task) == (
        "mock",
        "mock",
        Tier.MOCK,
        "er_bench",
    )
    judge = MockERJudge()
    assert isinstance(judge, Judge) and isinstance(judge, EmbodiedReasoner)
    assert judge.info.task == "er_judge"
    captioner = MockERCaptioner()
    assert isinstance(captioner, Captioner) and isinstance(captioner, EmbodiedReasoner)
    assert captioner.info.task == "er_annotate"
    with MockEmbodiedReasoner() as ctx:
        assert ctx.info.task == "er_bench"
    reasoner.close()
    reasoner.close()  # idempotent


def test_usage_is_none_and_nothing_touches_the_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the mock must never open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    reasoner = MockEmbodiedReasoner()
    for schema in ER_ANSWER_MODELS.values():
        assert reasoner.reason_json(_req(), schema).usage is None
    judge = MockERJudge()
    assert judge.judge(JudgeRequest(query="q", candidate_caption="c")).usage is None


# ----------------------------------------------------------------------------- no oracle: validity
@pytest.mark.parametrize("name", sorted(ER_ANSWER_MODELS))
def test_every_answer_model_is_valid_and_deterministic(name: str) -> None:
    schema = ER_ANSWER_MODELS[name]
    first = MockEmbodiedReasoner(seed=3)
    second = MockEmbodiedReasoner(seed=3)
    distinct: set[str] = set()
    for i in range(120):
        request = _req(i)
        a = first.reason_json(request, schema).value
        b = second.reason_json(request, schema).value
        assert isinstance(a, schema)
        assert a == b and first.reason_json(request, schema).value == a  # per request, not per call
        # canonical: re-parsing the JSON dump gives the same value (valid enums, ranges, ...)
        dump = a.model_dump(mode="json")
        assert schema.model_validate(dump).model_dump(mode="json") == dump
        distinct.add(a.model_dump_json())
    assert len(distinct) > 1 or name == "ERCounterfactualAnswer"  # varies with the request
    if name == "ERCounterfactualAnswer":
        assert len(distinct) == 2  # both choices occur


def test_seed_and_request_change_the_output() -> None:
    zero, one = MockEmbodiedReasoner(seed=0), MockEmbodiedReasoner(seed=1)
    differing_by_seed = sum(
        _ask(zero, MediaQueryParse, _req(i)) != _ask(one, MediaQueryParse, _req(i))
        for i in range(30)
    )
    assert differing_by_seed >= 25
    base = _req(0)  # the repeat enters the request hash: repeat runs are independent draws
    assert any(
        _ask(zero, ERPointList, base) != _ask(zero, ERPointList, _req(0, repeat=r))
        for r in range(2, 8)
    )
    other_image = ERRequest(
        prompt="Question number 0?",
        frames=_frames(_labels(8), shape=(5, 7)),  # same prompt, different pixels
        max_output_tokens=1024,
    )
    assert any(
        _ask(zero, MediaQueryParse, _req(0)) != _ask(zero, MediaQueryParse, other_image)
        for _ in range(1)
    ) or _ask(zero, ERTrajectory, _req(0)) != _ask(zero, ERTrajectory, other_image)


def test_negative_seed_is_rejected() -> None:
    with pytest.raises(ValueError, match="seed"):
        MockEmbodiedReasoner(seed=-1)


def test_coordinates_are_in_range_and_boxes_are_ordered() -> None:
    reasoner = MockEmbodiedReasoner(seed=11)
    seen_points = seen_boxes = seen_steps = 0
    for i in range(300):
        request = _req(i)
        for p in _ask(reasoner, ERPointList, request).items:
            assert 0 <= p.y <= 1000 and 0 <= p.x <= 1000 and p.label.strip()
            seen_points += 1
        for b in _ask(reasoner, ERBoxList, request).items:
            assert 0 <= b.y <= b.y2 <= 1000 and 0 <= b.x <= b.x2 <= 1000 and b.label.strip()
            seen_boxes += 1
        steps = _ask(reasoner, ERTrajectory, request).steps
        assert [s.step for s in steps] == list(range(len(steps)))
        for s in steps:
            assert 0 <= s.y <= 1000 and 0 <= s.x <= 1000 and s.action.strip()
            seen_steps += 1
        count = _ask(reasoner, ERCount, request)
        assert 0 <= count.count <= 99 and len(count.labels) <= count.count
    assert seen_points > 0 and seen_boxes > 0 and seen_steps > 0


def test_frame_labels_come_only_from_the_request() -> None:
    reasoner = MockEmbodiedReasoner(seed=5)
    for n in (1, 3, 12):
        labels = _labels(n)
        for i in range(60):
            request = _req(i, labels)
            t = _ask(reasoner, ERTemporalAnswer, request)
            for frame in (t.completion_frame, t.failure_frame):
                assert frame is None or frame in labels
            m = _ask(reasoner, MediaQueryParse, request)
            assert m.failure_frame is None or m.failure_frame in labels


def test_two_view_labels_answer_with_the_frame_label_and_no_frames_give_null() -> None:
    reasoner = MockEmbodiedReasoner(seed=2)
    two_view = ("F00T", "F00W", "F01T", "F01W", "F02T", "F02W")
    seen: set[str] = set()
    for i in range(80):
        t = _ask(reasoner, ERTemporalAnswer, _req(i, two_view))
        for frame in (t.completion_frame, t.failure_frame):
            assert frame is None or frame in {"F00", "F01", "F02"}
            if frame is not None:
                seen.add(frame)
    assert seen  # the answers do use the labels that exist
    text_only = ERRequest(prompt="Did it work?", max_output_tokens=512)
    for i in range(40):
        t = reasoner.reason_json(
            ERRequest(prompt=f"Did it work {i}?", max_output_tokens=512), ERTemporalAnswer
        ).value
        assert t.completion_frame is None and t.failure_frame is None
    assert text_only.frames == ()
    keyframes = _req(0, ("K0", "K1", "K2"))  # bench spatial labels are not answer labels
    assert _ask(reasoner, ERTemporalAnswer, keyframes).completion_frame is None


def test_temporal_answers_are_self_consistent_and_use_every_outcome() -> None:
    reasoner = MockEmbodiedReasoner(seed=9)
    outcomes: Counter[EROutcome] = Counter()
    for i in range(400):
        t = _ask(reasoner, ERTemporalAnswer, _req(i))
        outcomes[t.outcome] += 1
        if t.outcome is EROutcome.success:
            assert t.failure_frame is None
        else:
            assert t.completion_frame is None
    assert set(outcomes) == set(EROutcome)


def test_progress_and_judge_and_media_cover_their_vocabularies() -> None:
    reasoner = MockEmbodiedReasoner(seed=4)
    progress = {_ask(reasoner, ERProgressAnswer, _req(i)).progress for i in range(200)}
    assert progress == set(ERProgress)
    grades: set[int] = set()
    for i in range(200):
        j = _ask(reasoner, ERJudgeAnswer, _req(i))
        grades.add(j.grade)
        assert 0 <= j.grade <= 4
        words = j.rationale.split()
        assert 1 <= len(words) <= MAX_RATIONALE_WORDS
    assert grades == {0, 1, 2, 3, 4}
    choices = {_ask(reasoner, ERCounterfactualAnswer, _req(i)).choice for i in range(60)}
    assert choices == {"A", "B"}
    parses = [_ask(reasoner, MediaQueryParse, _req(i)) for i in range(300)]
    assert {p.outcome for p in parses} == {"success", "failure", "unknown"}
    assert all(0.0 <= p.confidence <= 1.0 for p in parses)
    for p in parses:
        if p.outcome == "success":
            assert p.failure_kind in ("none", "unknown")
        if p.failure_frame is not None:
            assert p.outcome == "failure"


def test_unknown_schema_without_defaults_is_a_structured_output_error() -> None:
    class Needs(BaseModel):
        value: int

    class Defaults(BaseModel):
        value: int = 3

    reasoner = MockEmbodiedReasoner()
    with pytest.raises(StructuredOutputError) as err:
        reasoner.reason_json(_req(), Needs)
    assert err.value.attempts == 1
    assert reasoner.reason_json(_req(), Defaults).value == Defaults()


# ----------------------------------------------------------------------------- oracle
def test_oracle_answer_is_returned_unchanged_and_sees_request_and_schema() -> None:
    seen: list[tuple[ERRequest, type[BaseModel]]] = []
    answer = ERTemporalAnswer(completion_frame="F03", failure_frame=None, outcome=EROutcome.success)

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        seen.append((request, schema))
        return answer

    reasoner = MockEmbodiedReasoner(oracle=oracle, seed=77)
    request = _req(5)
    result = reasoner.reason_json(request, ERTemporalAnswer)
    assert result.value == answer and result.usage is None
    assert seen == [(request, ERTemporalAnswer)] and seen[0][0] is request
    # no noise spec: any number of calls return the oracle answer
    assert all(_ask(reasoner, ERTemporalAnswer, _req(i)) == answer for i in range(20))


def test_oracle_output_is_revalidated_against_the_schema() -> None:
    def wrong(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return ERCounterfactualAnswer(choice="A")

    reasoner = MockEmbodiedReasoner(oracle=wrong)
    with pytest.raises(StructuredOutputError) as err:
        reasoner.reason_json(_req(), ERTemporalAnswer)
    assert err.value.attempts == 1
    assert reasoner.reason_json(_req(), ERCounterfactualAnswer).value.choice == "A"


def test_call_counts_are_recorded() -> None:
    reasoner = MockEmbodiedReasoner(oracle=_point_oracle(), noise=NoiseSpec(fail_prob=0.5, seed=1))
    ok = failed = 0
    for i in range(200):
        try:
            reasoner.reason_json(_req(i), ERPointList)
            ok += 1
        except StructuredOutputError:
            failed += 1
    assert reasoner.call_count == 200 and reasoner.failed_count == failed
    assert reasoner.calls_by_schema == {"ERPointList": 200}
    assert ok + failed == 200 and 60 < failed < 140


def test_call_counts_are_thread_safe() -> None:
    reasoner = MockEmbodiedReasoner()

    def work() -> None:
        for i in range(50):
            reasoner.reason_json(_req(i), ERCount)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert reasoner.call_count == 400


# ----------------------------------------------------------------------------- noise
def test_noise_spec_defaults_are_off_and_validated() -> None:
    off = NoiseSpec()
    assert off.is_off
    assert not NoiseSpec(flip_prob=0.1).is_off
    for bad in (
        {"flip_prob": -0.1},
        {"flip_prob": 1.1},
        {"drop_prob": 2.0},
        {"fail_prob": float("nan")},
        {"label_confusion_prob": 1.5},
        {"point_jitter_units": -1},
        {"box_jitter_units": -1},
        {"time_jitter_frames": -1},
        {"seed": -1},
        {"confusion_labels": ()},
        {"frame_interval_sec": 0.0},
        {"unknown_field": 1},
    ):
        with pytest.raises(ValueError):
            NoiseSpec.model_validate(bad)


def test_zero_noise_is_a_pure_passthrough() -> None:
    answer = ERBoxList(items=(ERBox(y=10, x=20, y2=300, x2=400, label="box"),))

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return answer

    reasoner = MockEmbodiedReasoner(oracle=oracle, noise=NoiseSpec())
    assert all(_ask(reasoner, ERBoxList, _req(i)) == answer for i in range(50))


def _noisy_outputs(seed: int, n: int = 60) -> list[str]:
    spec = NoiseSpec(
        point_jitter_units=20,
        drop_prob=0.3,
        label_confusion_prob=0.3,
        flip_prob=0.3,
        seed=seed,
    )
    reasoner = MockEmbodiedReasoner(oracle=_point_oracle(n=6), noise=spec)
    return [_ask(reasoner, ERPointList, _req(i)).model_dump_json() for i in range(n)]


def test_noise_is_reproducible_by_seed_and_changes_with_the_seed() -> None:
    assert _noisy_outputs(7) == _noisy_outputs(7)
    assert _noisy_outputs(7) != _noisy_outputs(8)
    # the same request answers the same way regardless of call order
    spec = NoiseSpec(point_jitter_units=15, drop_prob=0.4, seed=3)
    reasoner = MockEmbodiedReasoner(oracle=_point_oracle(n=8), noise=spec)
    forward = [_ask(reasoner, ERPointList, _req(i)) for i in range(20)]
    backward = [_ask(reasoner, ERPointList, _req(i)) for i in reversed(range(20))][::-1]
    assert forward == backward


def test_flip_probability_converges_and_flips_to_other_members() -> None:
    n, p = 3000, 0.3
    answer = ERTemporalAnswer(completion_frame="F02", failure_frame=None, outcome=EROutcome.success)

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return answer

    reasoner = MockEmbodiedReasoner(oracle=oracle, noise=NoiseSpec(flip_prob=p, seed=21))
    outcomes = Counter(_ask(reasoner, ERTemporalAnswer, _req(i)).outcome for i in range(n))
    flipped = n - outcomes[EROutcome.success]
    assert _within(flipped, p, n, p)
    assert set(outcomes) == set(EROutcome)  # flips reach every other member
    expected_each = n * p / (len(EROutcome) - 1)
    for outcome in EROutcome:
        if outcome is not EROutcome.success:
            assert abs(outcomes[outcome] - expected_each) < 5 * math.sqrt(expected_each)


def test_flip_applies_to_progress_choice_grade_and_media_enums() -> None:
    n, p = 2000, 0.25

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request
        if schema is ERProgressAnswer:
            return ERProgressAnswer(progress=ERProgress.b40_60)
        if schema is ERCounterfactualAnswer:
            return ERCounterfactualAnswer(choice="A")
        if schema is ERJudgeAnswer:
            return ERJudgeAnswer(grade=3, rationale="grasp visible")
        return MediaQueryParse(
            robot_model="franka_panda",
            task_type="stack",
            outcome="success",
            failure_kind="none",
            confidence=0.9,
        )

    reasoner = MockEmbodiedReasoner(oracle=oracle, noise=NoiseSpec(flip_prob=p, seed=5))
    progress = [_ask(reasoner, ERProgressAnswer, _req(i)).progress for i in range(n)]
    assert _within(sum(x is not ERProgress.b40_60 for x in progress), p, n, p)
    choice = [_ask(reasoner, ERCounterfactualAnswer, _req(i)).choice for i in range(n)]
    assert _within(choice.count("B"), p, n, p)
    grade = [_ask(reasoner, ERJudgeAnswer, _req(i)).grade for i in range(n)]
    assert _within(sum(g != 3 for g in grade), p, n, p) and set(grade) <= {0, 1, 2, 3, 4}
    parses = [_ask(reasoner, MediaQueryParse, _req(i)) for i in range(n)]
    assert _within(sum(x.outcome != "success" for x in parses), p, n, p)
    assert _within(sum(x.robot_model != "franka_panda" for x in parses), p, n, p)


def test_drop_probability_removes_list_items_independently() -> None:
    n_req, per, p = 600, 10, 0.25
    reasoner = MockEmbodiedReasoner(
        oracle=_point_oracle(n=per), noise=NoiseSpec(drop_prob=p, seed=2)
    )
    kept = sum(len(_ask(reasoner, ERPointList, _req(i)).items) for i in range(n_req))
    assert _within(n_req * per - kept, p, n_req * per, p)

    def box_oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return ERBoxList(items=tuple(ERBox(y=0, x=0, y2=10, x2=10, label="b") for _ in range(5)))

    boxes = MockEmbodiedReasoner(oracle=box_oracle, noise=NoiseSpec(drop_prob=1.0, seed=2))
    assert _ask(boxes, ERBoxList, _req(0)).items == ()

    def traj_oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return ERTrajectory(
            steps=tuple(ERTrajectoryStep(step=k, y=1, x=2, action="move") for k in range(6))
        )

    traj = MockEmbodiedReasoner(oracle=traj_oracle, noise=NoiseSpec(drop_prob=p, seed=2))
    steps = sum(len(_ask(traj, ERTrajectory, _req(i)).steps) for i in range(400))
    assert _within(400 * 6 - steps, p, 400 * 6, p)


def test_drop_probability_lowers_counts_binomially() -> None:
    n_req, count, p = 500, 8, 0.4

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return ERCount(count=count, labels=("box", "box", "box"))

    reasoner = MockEmbodiedReasoner(oracle=oracle, noise=NoiseSpec(drop_prob=p, seed=4))
    results = [_ask(reasoner, ERCount, _req(i)) for i in range(n_req)]
    assert _within(n_req * count - sum(r.count for r in results), p, n_req * count, p)
    assert all(len(r.labels) <= 3 and r.count <= count for r in results)


def test_label_confusion_replaces_labels_with_the_configured_ones() -> None:
    n, p = 4000, 0.4
    reasoner = MockEmbodiedReasoner(
        oracle=_point_oracle(label="box"),
        noise=NoiseSpec(label_confusion_prob=p, confusion_labels=("sphere", "table"), seed=6),
    )
    labels = [_ask(reasoner, ERPointList, _req(i)).items[0].label for i in range(n)]
    assert set(labels) == {"box", "sphere", "table"}
    assert _within(n - labels.count("box"), p, n, p)
    assert abs(labels.count("sphere") - labels.count("table")) < 5 * math.sqrt(n * p / 2)
    default = MockEmbodiedReasoner(
        oracle=_point_oracle(label="box"), noise=NoiseSpec(label_confusion_prob=1.0)
    )
    confused = _ask(default, ERPointList, _req(0)).items[0].label
    assert confused != "box" and confused.strip()


def test_time_jitter_is_a_uniform_frame_shift_clamped_to_the_request_labels() -> None:
    n, j = 4000, 2
    labels = _labels(20)

    def oracle_at(label: str) -> Any:
        def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
            del request, schema
            return ERTemporalAnswer(
                completion_frame=label, failure_frame=None, outcome=EROutcome.success
            )

        return oracle

    mid = MockEmbodiedReasoner(
        oracle=oracle_at("F10"), noise=NoiseSpec(time_jitter_frames=j, seed=9)
    )
    idx: list[int] = []
    for i in range(n):
        frame = _ask(mid, ERTemporalAnswer, _req(i, labels)).completion_frame
        assert frame is not None and frame in labels
        idx.append(int(frame[1:]))
    counts = Counter(idx)
    assert set(counts) == {8, 9, 10, 11, 12}
    for shift in range(5):
        assert _within(counts[8 + shift], 1 / 5, n, 1 / 5)
    edge = MockEmbodiedReasoner(oracle=oracle_at("F00"), noise=NoiseSpec(time_jitter_frames=j))
    got = {_ask(edge, ERTemporalAnswer, _req(i, labels)).completion_frame for i in range(300)}
    assert got <= {"F00", "F01", "F02"}
    last = MockEmbodiedReasoner(oracle=oracle_at("F19"), noise=NoiseSpec(time_jitter_frames=j))
    got = {_ask(last, ERTemporalAnswer, _req(i, labels)).completion_frame for i in range(300)}
    assert got <= {"F17", "F18", "F19"}
    # an oracle label that the request does not carry is left alone (never invented)
    foreign = MockEmbodiedReasoner(oracle=oracle_at("F90"), noise=NoiseSpec(time_jitter_frames=j))
    assert _ask(foreign, ERTemporalAnswer, _req(0, labels)).completion_frame == "F90"


def test_time_jitter_on_a_moment_shifts_by_frame_intervals_and_stays_non_negative() -> None:
    from robosearch.schemas.er import ERMoment

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return ERMoment(completion_time_seconds=0.25)

    spec = NoiseSpec(time_jitter_frames=3, frame_interval_sec=0.5, seed=1)
    reasoner = MockEmbodiedReasoner(oracle=oracle, noise=spec)
    values = {_ask(reasoner, ERMoment, _req(i)).completion_time_seconds for i in range(400)}
    assert values <= {0.0, 0.25, 0.75, 1.25, 1.75} and len(values) >= 3

    def null_oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request, schema
        return ERMoment(completion_time_seconds=None)

    nulls = MockEmbodiedReasoner(oracle=null_oracle, noise=spec)
    assert _ask(nulls, ERMoment, _req(0)).completion_time_seconds is None


def test_point_and_box_jitter_are_bounded_and_always_valid() -> None:
    j = 7

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request
        if schema is ERBoxList:
            return ERBoxList(items=(ERBox(y=100, x=200, y2=300, x2=400, label="b"),))
        return ERPointList(items=(ERPoint(y=500, x=600, label="p"),))

    spec = NoiseSpec(point_jitter_units=j, box_jitter_units=j, seed=3)
    reasoner = MockEmbodiedReasoner(oracle=oracle, noise=spec)
    dys: list[int] = []
    for i in range(1500):
        p = _ask(reasoner, ERPointList, _req(i)).items[0]
        assert abs(p.y - 500) <= j and abs(p.x - 600) <= j
        dys.append(p.y - 500)
        b = _ask(reasoner, ERBoxList, _req(i)).items[0]
        assert abs(b.y - 100) <= j and abs(b.x - 200) <= j
        assert abs(b.y2 - 300) <= j and abs(b.x2 - 400) <= j
    assert min(dys) == -j and max(dys) == j and abs(sum(dys) / len(dys)) < 0.6
    # at the grid border the jitter is clamped, never out of range or swapped
    corner = MockEmbodiedReasoner(
        oracle=lambda request, schema: ERBoxList(
            items=(ERBox(y=0, x=0, y2=2, x2=1000, label="b"),)
        ),
        noise=NoiseSpec(box_jitter_units=50, seed=0),
    )
    for i in range(400):
        b = _ask(corner, ERBoxList, _req(i)).items[0]
        assert 0 <= b.y <= b.y2 <= 1000 and 0 <= b.x <= b.x2 <= 1000


def test_fail_probability_raises_a_structured_output_error_at_the_configured_rate() -> None:
    n, p = 3000, 0.2
    reasoner = MockEmbodiedReasoner(oracle=_point_oracle(), noise=NoiseSpec(fail_prob=p, seed=12))
    failures = 0
    for i in range(n):
        try:
            reasoner.reason_json(_req(i), ERPointList, max_retries=2)
        except StructuredOutputError as exc:
            failures += 1
            assert exc.attempts == 3 and exc.validation_errors
    assert _within(failures, p, n, p)
    always = MockEmbodiedReasoner(noise=NoiseSpec(fail_prob=1.0))
    with pytest.raises(StructuredOutputError):
        always.reason_json(_req(), ERCount, max_retries=0)
    never = MockEmbodiedReasoner(noise=NoiseSpec(fail_prob=0.0))
    for i in range(50):
        never.reason_json(_req(i), ERCount)


def test_noise_also_perturbs_the_oracle_free_output_without_breaking_validity() -> None:
    spec = NoiseSpec(
        point_jitter_units=30, box_jitter_units=30, drop_prob=0.3, flip_prob=0.3,
        label_confusion_prob=0.3, time_jitter_frames=2, seed=4,
    )  # fmt: skip
    reasoner = MockEmbodiedReasoner(noise=spec, seed=8)
    for name, schema in sorted(ER_ANSWER_MODELS.items()):
        for i in range(60):
            value = _ask(reasoner, schema, _req(i, _labels(10)))
            dump = value.model_dump(mode="json")
            assert schema.model_validate(dump).model_dump(mode="json") == dump, name


# ----------------------------------------------------------------------------- judge / captioner
def test_judge_adapter_grades_and_rationale_are_short_and_deterministic() -> None:
    judge = MockERJudge(seed=2)
    frame: NDArray[np.uint8] = np.full((4, 6, 3), 9, dtype=np.uint8)
    grades: set[int] = set()
    for i in range(80):
        request = JudgeRequest(query=f"red cube on shelf {i}", candidate_caption="a caption")
        verdict = judge.judge(request)
        assert verdict == judge.judge(request) and verdict.usage is None
        assert 0 <= verdict.grade <= 4
        assert 1 <= len(verdict.rationale.split()) <= MAX_RATIONALE_WORDS
        grades.add(verdict.grade)
    assert len(grades) >= 4
    with_frames = JudgeRequest(
        query="cube slips", candidate_caption="c", frames=(frame, frame), prompt="Rubric ..."
    )
    assert 0 <= judge.judge(with_frames, timeout_sec=5.0).grade <= 4


def test_judge_adapter_routes_through_the_oracle_with_labelled_frames() -> None:
    seen: list[ERRequest] = []

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        seen.append(request)
        assert schema is ERJudgeAnswer
        return ERJudgeAnswer(grade=4, rationale="matches every stated requirement")

    judge = MockERJudge(oracle=oracle)
    frame: NDArray[np.uint8] = np.zeros((4, 6, 3), dtype=np.uint8)
    verdict = judge.judge(
        JudgeRequest(query="cube lifted", candidate_caption="c", frames=(frame, frame, frame))
    )
    assert (verdict.grade, verdict.rationale) == (4, "matches every stated requirement")
    assert [f.label for f in seen[0].frames] == ["F00", "F01", "F02"]
    assert "cube lifted" in seen[0].prompt
    assert judge.call_count == 1 and judge.calls_by_schema == {"ERJudgeAnswer": 1}
    # a judge can also be driven through the EmbodiedReasoner surface of the same object
    assert judge.reason_json(_req(), ERJudgeAnswer).value.grade == 4


def test_captioner_adapter_is_deterministic_bilingual_and_free() -> None:
    cap = MockERCaptioner()
    facts = PhysicsFacts(
        robot_model="franka_panda",
        mjcf_entities=("object_box",),
        event_sequence_tokens="CONTACT_START GRASP_ACQUIRED",
        peak_contact_force_n=12.5,
        task_success=True,
    )
    frame: NDArray[np.uint8] = np.zeros((4, 6, 3), dtype=np.uint8)
    en = CaptionRequest(frames=(frame,), timestamps_sec=(0.0,), facts=facts, language="en")
    ja = CaptionRequest(frames=(frame,), timestamps_sec=(0.0,), facts=facts, language="ja")
    first, second = cap.caption(en), cap.caption(en)
    assert first.text == second.text and first.language == "en" and first.usage is None
    assert "franka_panda" in first.text and "object_box" in first.text
    assert cap.caption(ja).language == "ja"
    with pytest.raises(ValueError, match="'en' and 'ja'"):
        cap.caption(
            CaptionRequest(frames=(frame,), timestamps_sec=(0.0,), facts=facts, language="fr")
        )


# ----------------------------------------------------------------------------- dispatch / factory
def _mock_row(**extra: Any) -> ProviderTaskConfig:
    return ProviderTaskConfig(tier=Tier.MOCK, provider="mock", extra=extra)


@pytest.mark.parametrize("task", ER_TASKS)
def test_build_mock_provider_dispatches_every_er_task(task: str) -> None:
    built = build_mock_provider(task, _mock_row())
    assert isinstance(built, EmbodiedReasoner)
    assert built.info.task == task and built.info.tier is Tier.MOCK
    assert built.info.dims is None
    assert isinstance(built, Judge) == (task == "er_judge")
    assert isinstance(built, Captioner) == (task == "er_annotate")
    assert isinstance(built, MockEmbodiedReasoner)
    assert built.reason_json(_req(), ERCount).usage is None
    assert set(ER_TASKS) <= set(OPTIONAL_TASK_NAMES)


def test_build_mock_provider_reads_seed_noise_and_oracle() -> None:
    plain = build_mock_provider("er_bench", _mock_row(seed=5))
    again = build_mock_provider("er_bench", _mock_row(seed=5))
    other = build_mock_provider("er_bench", _mock_row(seed=6))
    assert isinstance(plain, MockEmbodiedReasoner)
    assert isinstance(again, MockEmbodiedReasoner) and isinstance(other, MockEmbodiedReasoner)
    assert _ask(plain, MediaQueryParse) == _ask(again, MediaQueryParse)
    assert any(
        _ask(plain, MediaQueryParse, _req(i)) != _ask(other, MediaQueryParse, _req(i))
        for i in range(20)
    )
    noisy = build_mock_provider("er_bench", _mock_row(noise={"fail_prob": 1.0}))
    assert isinstance(noisy, MockEmbodiedReasoner)
    with pytest.raises(StructuredOutputError):
        noisy.reason_json(_req(), ERCount)
    oracle_built = build_mock_provider("er_bench", _mock_row(), oracle=_point_oracle(label="cup"))
    assert isinstance(oracle_built, MockEmbodiedReasoner)
    assert _ask(oracle_built, ERPointList).items[0].label == "cup"
    with pytest.raises(ValueError, match="oracle"):
        build_mock_provider("judge", _mock_row(), oracle=_point_oracle())
    for bad in ({"seed": True}, {"seed": 1.5}, {"noise": "loud"}, {"noise": {"nope": 1}}):
        with pytest.raises(ValueError):
            build_mock_provider("er_bench", _mock_row(**bad))


def test_existing_mock_tasks_are_unchanged() -> None:
    dims = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=8)
    assert type(build_mock_provider("text_embed", dims)).__name__ == "MockTextEmbedder"
    assert type(build_mock_provider("judge", _mock_row())).__name__ == "MockJudge"
    assert type(build_mock_provider("captioner", _mock_row())).__name__ == "MockCaptioner"
    assert type(build_mock_provider("router_llm", _mock_row())).__name__ == "MockStructuredLLM"
    with pytest.raises(ValueError, match="unknown provider task"):
        build_mock_provider("nonsense", _mock_row())


_CONFIG_WITH_ER = """
text_embed: {tier: mock, provider: mock, dims: 8}
video_embed: {tier: mock, provider: mock, dims: 8}
ts_embed: {tier: mock, provider: mock, dims: 8}
captioner: {tier: mock, provider: mock}
router_llm: {tier: mock, provider: mock}
judge: {tier: mock, provider: mock}
er_bench: {tier: mock, provider: mock, extra: {seed: 1}}
er_judge: {tier: mock, provider: mock}
er_annotate: {tier: mock, provider: mock}
media_query: {tier: mock, provider: mock}
er_agent: {tier: mock, provider: mock}
er_baseline: {tier: mock, provider: mock}
"""


def test_er_tasks_build_through_build_providers_on_a_mock_config(tmp_path: Path) -> None:
    path = tmp_path / "providers.yaml"
    path.write_text(_CONFIG_WITH_ER)
    config = load_providers_config(path)
    built = build_providers(config)
    try:
        assert set(built) == set(config.tasks()) and set(ER_TASKS) <= set(built)
        for task in ER_TASKS:
            provider = built[task]
            assert isinstance(provider, MockEmbodiedReasoner)
            assert provider.info.task == task and provider.info.tier is Tier.MOCK
        assert isinstance(built["er_judge"], MockERJudge)
        assert isinstance(built["er_annotate"], MockERCaptioner)
        assert type(built["judge"]).__name__ == "MockJudge"  # the local 7B row is untouched
        assert type(built["captioner"]).__name__ == "MockCaptioner"
        one = build_provider("er_bench", config.get("er_bench"))
        assert isinstance(one, MockEmbodiedReasoner)
        same = built["er_bench"]
        assert isinstance(same, MockEmbodiedReasoner)
        assert _ask(one, ERCount) == _ask(same, ERCount)
    finally:
        for provider in built.values():
            provider.close()


# ----------------------------------------------------------------------------- caption generator
def test_caption_generator_is_short_valid_deterministic_and_seeded() -> None:
    first, second = MockEmbodiedReasoner(seed=1), MockEmbodiedReasoner(seed=1)
    other = MockEmbodiedReasoner(seed=2)
    seen: set[str] = set()
    sentences: set[int] = set()
    differs = False
    for i in range(150):
        request = _req(i)
        a = first.reason_json(request, ERCaptionAnswer).value
        assert a == second.reason_json(request, ERCaptionAnswer).value  # per request, not per call
        assert a.caption.strip() and len(a.caption) <= ER_CAPTION_MAX_CHARS
        count = a.caption.count(".")
        assert 1 <= count <= 3 and a.caption.endswith(".")
        sentences.add(count)
        seen.add(a.caption)
        differs = differs or a != other.reason_json(request, ERCaptionAnswer).value
    assert sentences == {1, 2, 3} and len(seen) > 20 and differs


def test_caption_oracle_is_injected_like_the_other_generators() -> None:
    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request
        assert schema is ERCaptionAnswer
        return ERCaptionAnswer(caption="The gripper lifts the box.")

    reasoner = MockEmbodiedReasoner(oracle)
    assert _ask(reasoner, ERCaptionAnswer).caption == "The gripper lifts the box."
    too_long = MockEmbodiedReasoner(lambda r, s: ERCaptionAnswer.model_construct(caption="x" * 500))
    with pytest.raises(StructuredOutputError):  # an oracle answer is re-validated
        _ask(too_long, ERCaptionAnswer)


def test_caption_noise_keeps_a_valid_non_blank_caption_and_can_drop_sentences() -> None:
    spec = NoiseSpec(drop_prob=0.9, label_confusion_prob=0.9, seed=3)
    reasoner = MockEmbodiedReasoner(noise=spec, seed=5)
    plain = MockEmbodiedReasoner(seed=5)
    shorter = confused = 0
    for i in range(120):
        noisy = _ask(reasoner, ERCaptionAnswer, _req(i)).caption
        clean = _ask(plain, ERCaptionAnswer, _req(i)).caption
        assert noisy.strip() and len(noisy) <= ER_CAPTION_MAX_CHARS and noisy.endswith(".")
        shorter += noisy.count(".") < clean.count(".")
        confused += "unrelated item" in noisy
    assert shorter > 10 and confused > 10


# ----------------------------------------------------------------------------- agent mock policy
_BOTH = ("search_past_cases", "similar_to_current", "outcome_stats", "get_episode_facts")


def _decls(*names: str) -> tuple[ERToolDeclaration, ...]:
    return tuple(
        ERToolDeclaration(
            name=n,
            description=f"Tool {n}.",
            parameters_schema=gemini_response_schema(AGENT_TOOL_ARG_MODELS[n]),
        )
        for n in names
    )


def _agent_request(
    messages: tuple[ERAgentMessage, ...] | None = None,
    *,
    tools: tuple[str, ...] = ("run_attempt", "finish"),
    prompt: str = "Pick the cylinder.",
) -> ERAgentRequest:
    first = ERAgentMessage(role="user", text=prompt, frames=_frames(("I0",)))
    return ERAgentRequest(
        system_instruction="You control a robot.",
        messages=messages if messages is not None else (first,),
        tools=_decls(*tools),
        max_output_tokens=2048,
    )


def _play(
    agent: MockERAgent,
    *,
    tools: tuple[str, ...],
    prompt: str = "Pick the cylinder.",
    max_turns: int = 14,
    search_text: str = "case_id: case-abc123 outcome slip",
) -> list[ERToolCall]:
    """Run the loop contract by hand: execute each call, answer it, until ``finish``."""
    first = ERAgentMessage(role="user", text=prompt, frames=_frames(("I0",)))
    messages: list[ERAgentMessage] = [first]
    made: list[ERToolCall] = []
    attempts = 0
    for _ in range(max_turns):
        turn = agent.agent_turn(_agent_request(tuple(messages), tools=tools, prompt=prompt))
        assert turn.invalid_reason is None, turn.invalid_reason
        (call,) = turn.tool_calls
        made.append(call)
        messages.append(
            ERAgentMessage(
                role="model",
                text=turn.text,
                tool_calls=turn.tool_calls,
                thought_signature=turn.thought_signature,
            )
        )
        if call.name == "finish":
            return made
        if call.name == "run_attempt":
            result = ERToolResult(call_id=call.call_id, name=call.name, text="Attempt recorded.")
            labels = tuple(f"A{attempts}F{j}" for j in range(4))
            attempts += 1
            messages.append(
                ERAgentMessage(
                    role="tool", tool_results=(result,), text="Frames.", frames=_frames(labels)
                )
            )
        else:
            result = ERToolResult(call_id=call.call_id, name=call.name, text=search_text)
            messages.append(ERAgentMessage(role="tool", tool_results=(result,)))
    raise AssertionError("the policy never finished")


def test_agent_mock_is_a_deterministic_agent_reasoner_and_an_embodied_reasoner() -> None:
    agent = MockERAgent(seed=4)
    assert isinstance(agent, ERAgentReasoner) and isinstance(agent, EmbodiedReasoner)
    assert agent.info.task == "er_agent" and agent.info.tier is Tier.MOCK
    request = _agent_request()
    first, second = agent.agent_turn(request), MockERAgent(seed=4).agent_turn(request)
    assert first == second and first.usage is None
    assert first.request_sha256 == second.request_sha256 and len(first.request_sha256) == 64
    assert first.response_text == agent_response_text(first.text, first.tool_calls)
    assert first.thought_signature and first.served_model_version == "mock"
    assert agent.call_count == 1 and agent.calls_by_schema == {"agent_turn": 1}


def test_agent_mock_arm_without_tools_never_calls_a_search_tool() -> None:
    plan = _play(MockERAgent(seed=1), tools=("run_attempt", "finish"))
    assert [c.name for c in plan] == ["run_attempt", "run_attempt", "finish"]
    assert plan[-1].arguments == {"attempt_index": 1}  # the highest A<k> label that came back


def test_agent_mock_arm_with_tools_searches_first_then_attempts_then_finishes() -> None:
    plan = _play(MockERAgent(seed=1), tools=("run_attempt", "finish", *_BOTH))
    names = [c.name for c in plan]
    assert names == [
        "search_past_cases",
        "similar_to_current",
        "run_attempt",
        "run_attempt",
        "finish",
    ]
    assert plan[1].arguments["reference"] == "case-abc123"  # a closed reference from a result
    for call in plan:  # every call is valid for its argument model
        AGENT_TOOL_ARG_MODELS[call.name].model_validate_json(call.arguments_json)


def test_agent_mock_without_a_case_id_asks_for_statistics_instead() -> None:
    plan = _play(
        MockERAgent(seed=1), tools=("run_attempt", "finish", *_BOTH), search_text="nothing"
    )
    assert [c.name for c in plan][:2] == ["search_past_cases", "outcome_stats"]


def test_agent_mock_knobs_are_in_bounds_and_deterministic_per_seed_arm_and_task() -> None:
    def knobs(seed: int, tools: tuple[str, ...], prompt: str = "Pick it.") -> list[Any]:
        plan = _play(MockERAgent(seed=seed, max_attempts=3), tools=tools, prompt=prompt)
        return [c.arguments for c in plan if c.name == "run_attempt"]

    n_tools, t_tools = ("run_attempt", "finish"), ("run_attempt", "finish", *_BOTH)
    base = knobs(7, n_tools)
    assert len(base) == 3 and base == knobs(7, n_tools)
    assert knobs(8, n_tools) != base  # the seed
    assert knobs(7, t_tools) != base  # the arm
    assert knobs(7, n_tools, "Pick another thing.") != base  # the task
    assert len({tuple(k.values()) for k in base}) == 3  # each attempt draws its own values
    for arguments in base + knobs(7, t_tools):
        RunAttemptArgs.model_validate(arguments)


def test_agent_mock_finishes_when_asked_and_after_repeated_errors() -> None:
    agent = MockERAgent()
    first = _agent_request().messages[0]
    reminder = ERAgentMessage(role="user", text="No attempts left. Call finish.")
    call = ERToolCall(call_id="c0", name="run_attempt", arguments=dict(_knob_args()))
    messages = (
        first,
        ERAgentMessage(role="model", tool_calls=(call,)),
        ERAgentMessage(
            role="tool", tool_results=(ERToolResult(call_id="c0", name="run_attempt", text="no"),)
        ),
        reminder,
    )
    turn = agent.agent_turn(_agent_request(messages))
    assert turn.tool_calls[0].name == "finish" and turn.tool_calls[0].arguments == {
        "attempt_index": None
    }
    # three error results end the episode too
    history: list[ERAgentMessage] = [first]
    for i in range(3):
        c = ERToolCall(call_id=f"e{i}", name="run_attempt", arguments={})
        history.append(ERAgentMessage(role="model", tool_calls=(c,)))
        history.append(
            ERAgentMessage(
                role="tool",
                tool_results=(
                    ERToolResult(call_id=f"e{i}", name="run_attempt", text="bad", is_error=True),
                ),
            )
        )
    assert agent.agent_turn(_agent_request(tuple(history))).tool_calls[0].name == "finish"


def _knob_args() -> dict[str, JsonValue]:
    return {
        "grasp_strength": 0.5,
        "approach_speed_mps": 0.2,
        "lift_speed_mps": 0.1,
        "ik_gain_per_sec": 5.0,
    }


def test_agent_mock_invalid_call_every_makes_a_flagged_failed_turn() -> None:
    agent = MockERAgent(invalid_call_every=1)
    turn = agent.agent_turn(_agent_request())
    assert turn.invalid_reason is not None and "grasp_strength" in turn.invalid_reason
    assert not turn.is_valid and turn.tool_calls[0].name == "run_attempt"
    clean = MockERAgent().agent_turn(_agent_request())
    assert clean.invalid_reason is None and clean.is_valid


def test_agent_mock_provider_error_every_returns_the_failed_turn_the_adapter_returns() -> None:
    plain = MockERAgent().agent_turn(_agent_request())
    for error_class in ERErrorClass:
        turn = MockERAgent(
            provider_error_every=1, provider_error_class=error_class.value
        ).agent_turn(_agent_request())
        assert turn.invalid_reason == f"{PROVIDER_ERROR_PREFIX}{error_class.value}"
        assert PROVIDER_ERROR_PREFIX == "provider_error: "
        assert not turn.is_valid and turn.text == "" and turn.tool_calls == ()
        assert turn.thought_signature is None and turn.response_text == ""
        assert turn.request_sha256 == plain.request_sha256 and turn.usage is None
    default = MockERAgent(provider_error_every=1).agent_turn(_agent_request())
    assert default.invalid_reason == "provider_error: incomplete"
    # every n-th turn only, counted like invalid_call_every (1-based); precedence over it
    every_second = MockERAgent(provider_error_every=2)
    assert every_second.agent_turn(_agent_request()).invalid_reason is None  # turn 1
    both = MockERAgent(provider_error_every=1, invalid_call_every=1)
    assert both.agent_turn(_agent_request()).invalid_reason == "provider_error: incomplete"
    assert MockERAgent().agent_turn(_agent_request()).invalid_reason is None  # off by default


def test_agent_mock_provider_error_options_are_validated_and_parsed_by_both_builders() -> None:
    for kwargs in ({"provider_error_every": -1}, {"provider_error_class": "nonsense"}):
        with pytest.raises(ValueError):
            MockERAgent(**cast("dict[str, Any]", kwargs))
    row = _mock_row(provider_error_every=1, provider_error_class="blocked")
    for built in (build_provider("er_agent", row), build_mock_provider("er_agent", row)):
        assert isinstance(built, MockERAgent)
        assert built.agent_turn(_agent_request()).invalid_reason == "provider_error: blocked"
    for bad in ({"provider_error_every": True}, {"provider_error_class": 3}):
        with pytest.raises(ValueError):
            build_provider("er_agent", _mock_row(**bad))
        with pytest.raises(ValueError):
            build_mock_provider("er_agent", _mock_row(**bad))


def test_agent_mock_without_the_action_tools_makes_no_call() -> None:
    request = ERAgentRequest(
        system_instruction="s",
        messages=(ERAgentMessage(role="user", text="hi"),),
        tools=_decls("outcome_stats"),
        max_output_tokens=64,
    )
    turn = MockERAgent().agent_turn(request)
    assert turn.tool_calls == () and turn.invalid_reason == "the model made no tool call"


def test_agent_mock_strict_signatures_reject_a_history_that_dropped_one() -> None:
    first = _agent_request().messages[0]
    call = ERToolCall(call_id="c0", name="run_attempt", arguments=_knob_args())
    result = ERToolResult(call_id="c0", name="run_attempt", text="ok")

    def history(signature: str | None) -> ERAgentRequest:
        return _agent_request(
            (
                first,
                ERAgentMessage(role="model", tool_calls=(call,), thought_signature=signature),
                ERAgentMessage(role="tool", tool_results=(result,)),
            )
        )

    strict, lenient = MockERAgent(strict_signatures=True), MockERAgent()
    with pytest.raises(ProviderError, match="thought_signature"):
        strict.agent_turn(history(None))
    assert strict.agent_turn(history("mock-sig-0-abc")).tool_calls
    assert lenient.agent_turn(history(None)).tool_calls


def test_agent_mock_rejects_out_of_range_options() -> None:
    for kwargs in (
        {"max_attempts": 0},
        {"max_attempts": 4},
        {"search_calls": 7},
        {"invalid_call_every": -1},
    ):
        with pytest.raises(ValueError):
            MockERAgent(**cast("dict[str, Any]", kwargs))


def test_factory_builds_the_mock_er_agent_and_skips_the_api_row() -> None:
    row = ProviderTaskConfig(
        tier=Tier.MOCK,
        provider="mock",
        extra={"seed": 3, "max_attempts": 3, "search_calls": 0, "invalid_call_every": 2},
    )
    built = build_provider("er_agent", row)
    assert isinstance(built, MockERAgent) and isinstance(built, ERAgentReasoner)
    assert isinstance(built, MockEmbodiedReasoner)  # still an EmbodiedReasoner
    assert built.info.task == "er_agent" and built.info.tier is Tier.MOCK
    plan = _play(
        MockERAgent(seed=3, max_attempts=3, search_calls=0),
        tools=("run_attempt", "finish", *_BOTH),
    )
    assert [c.name for c in plan] == ["run_attempt"] * 3 + ["finish"]
    assert built.agent_turn(_agent_request()).invalid_reason is None  # turn 1: 1 % 2 != 0
    for bad in ({"seed": True}, {"max_attempts": 1.5}, {"strict_signatures": "yes"}, {"noise": 3}):
        with pytest.raises(ValueError):
            build_provider(
                "er_agent", ProviderTaskConfig(tier=Tier.MOCK, provider="mock", extra=bad)
            )
    # other ER tasks still build the plain reasoner, and the api row is still skipped
    other = build_provider("er_bench", ProviderTaskConfig(tier=Tier.MOCK, provider="mock"))
    assert not isinstance(other, ERAgentReasoner)


def test_build_providers_returns_an_agent_reasoner_for_a_mock_er_agent_row(tmp_path: Path) -> None:
    path = tmp_path / "providers.yaml"
    path.write_text(_CONFIG_WITH_ER)
    built = build_providers(load_providers_config(path))
    try:
        assert isinstance(built["er_agent"], ERAgentReasoner)
        assert isinstance(built["er_agent"], MockERAgent)
        assert not isinstance(built["er_bench"], ERAgentReasoner)
    finally:
        for provider in built.values():
            provider.close()
    api_path = tmp_path / "api.yaml"
    api_path.write_text(
        _CONFIG_WITH_ER.replace(
            "er_agent: {tier: mock, provider: mock}",
            "er_agent: {tier: api, provider: gemini_api, model: m, budget_usd: 1.0}",
        )
    )
    assert "er_agent" not in build_providers(load_providers_config(api_path))


def test_build_mock_provider_serves_agent_turn_for_er_agent_only() -> None:
    row = _mock_row(seed=3, max_attempts=3, search_calls=0, invalid_call_every=2)
    built = build_mock_provider("er_agent", row)
    assert isinstance(built, MockERAgent) and isinstance(built, ERAgentReasoner)
    assert isinstance(built, MockEmbodiedReasoner)
    assert built.info.task == "er_agent" and built.info.tier is Tier.MOCK
    via_factory = build_provider("er_agent", row)
    assert isinstance(via_factory, MockERAgent)
    request = _agent_request()
    assert built.agent_turn(request) == via_factory.agent_turn(request)  # same options, same turn
    assert not isinstance(build_mock_provider("er_bench", _mock_row()), ERAgentReasoner)
    for bad in ({"seed": True}, {"max_attempts": 1.5}, {"strict_signatures": "yes"}, {"noise": 3}):
        with pytest.raises(ValueError):
            build_mock_provider("er_agent", _mock_row(**bad))
    with pytest.raises(ValueError):  # an oracle is still accepted (ER task) and a bad cap rejected
        build_mock_provider("er_agent", _mock_row(max_attempts=4))


def test_agent_turn_is_one_class_with_an_optional_invalid_reason() -> None:
    turn = MockERAgent().agent_turn(_agent_request())
    assert type(turn) is ERAgentTurn  # no Checked subclass any more
    assert turn.invalid_reason is None and turn.is_valid
    flagged = MockERAgent(invalid_call_every=1).agent_turn(_agent_request())
    assert type(flagged) is ERAgentTurn and not flagged.is_valid
    plain = ERAgentTurn(
        text="t",
        tool_calls=(),
        thought_signature=None,
        usage=None,
        request_sha256="ab" * 32,
        response_text="t",
    )
    assert plain.invalid_reason is None  # default keeps every old construction valid


def test_agent_checks_module_is_the_neutral_home_of_the_call_check() -> None:
    from robosearch.providers import _agent_checks

    call = ERToolCall(call_id="c1", name="nope", arguments={})
    assert "unknown tool" in (_agent_checks.check_agent_call(call, ["finish"]) or "")
    assert _agent_checks.agent_invalid_reason((), ["finish"]) == "the model made no tool call"
    assert not hasattr(_agent_checks, "CheckedERAgentTurn")
