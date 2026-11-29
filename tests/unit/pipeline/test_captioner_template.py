"""Template captions: vocabulary coverage, formats, bounds, determinism, faithfulness (P2-04)."""

# ruff: noqa: RUF001  (Japanese full-width punctuation is the expected caption text)

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from robosearch.pipeline.captioner_template import (
    DEFAULT_CONFIG_PATH,
    CaptionEvent,
    CaptionFacts,
    CaptionTemplateConfig,
    Language,
    PerLangInt,
    caption_claims,
    caption_pair,
    caption_segment,
    default_caption_templates,
    facts_claims,
    load_caption_templates,
)
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.segment import PhaseLabel, SegmentDocument

REPO_ROOT = Path(__file__).resolve().parents[3]
CFG = default_caption_templates()
LANGS: tuple[Language, Language] = ("en", "ja")
BIG_CFG = CFG.model_copy(update={"max_chars": PerLangInt(en=100_000, ja=100_000), "max_events": 64})


def facts(**kw: Any) -> CaptionFacts:
    kw.setdefault("robot_model", "franka_emika_panda")
    return CaptionFacts(**kw)


def ev(token: PhysicsEventType, t: float | None = None, mag: float | None = None) -> CaptionEvent:
    return CaptionEvent(token=token, t_sec=t, magnitude=mag)


# --------------------------------------------------------------------------------- config
def test_default_config_loads_and_is_complete() -> None:
    assert DEFAULT_CONFIG_PATH == REPO_ROOT / "configs" / "pipeline" / "caption_templates.yaml"
    assert set(CFG.events) == set(PhysicsEventType)
    assert set(CFG.phases) == set(PhaseLabel)
    assert load_caption_templates(DEFAULT_CONFIG_PATH) == CFG


def _raw() -> dict[str, Any]:
    raw: object = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    return cast("dict[str, Any]", raw)


def test_config_rejects_unknown_key_and_missing_event(tmp_path: Path) -> None:
    raw = _raw()
    raw["surprise"] = 1
    with pytest.raises(ValidationError):
        CaptionTemplateConfig.model_validate(raw)
    raw = _raw()
    del raw["events"]["GRASP_LOSS"]
    with pytest.raises(ValidationError, match="GRASP_LOSS"):
        CaptionTemplateConfig.model_validate(raw)
    raw = _raw()
    del raw["events"]["TANGENTIAL_SLIP"]["ja_mag"]
    with pytest.raises(ValidationError, match="set together"):
        CaptionTemplateConfig.model_validate(raw)
    bad = tmp_path / "bad.yaml"
    bad.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_caption_templates(bad)


# ----------------------------------------------------------- vocabulary, both languages
# Independent of the YAML: the words a reader would use for each event.
EVENT_WORDS: dict[PhysicsEventType, tuple[str, str]] = {
    PhysicsEventType.CONTACT_START: (r"contact starts", "接触が始ま"),
    PhysicsEventType.CONTACT_END: (r"contact ends", "接触が終わ"),
    PhysicsEventType.FORCE_SPIKE_X: (r"horizontal \(X\) force spike", "X方向の力覚スパイク"),
    PhysicsEventType.FORCE_SPIKE_Y: (r"horizontal \(Y\) force spike", "Y方向の力覚スパイク"),
    PhysicsEventType.FORCE_SPIKE_Z: (r"vertical \(Z\) force spike", "Z方向の力覚スパイク"),
    PhysicsEventType.TANGENTIAL_SLIP: (r"object slips", r"物体が(?:[\d.]+m/sで)?滑"),
    PhysicsEventType.GRASP_ACQUIRED: (r"grasp is acquired", "把持が成立"),
    PhysicsEventType.GRASP_LOSS: (r"grasp is lost", "把持が外れ"),
    PhysicsEventType.OBJECT_DROP: (r"object is dropped", "物体が落下"),
    PhysicsEventType.COLLISION_UNEXPECTED: (
        r"unexpected collision (?:of [\d.]+ N )?occurs",
        "想定外の衝突が発生",
    ),
    PhysicsEventType.TORQUE_SATURATION: (r"joint torque saturates", "トルクが飽和"),
    PhysicsEventType.JOINT_LIMIT_HIT: (r"joint hits its limit", "関節が可動限界"),
}


@pytest.mark.parametrize("token", list(PhysicsEventType))
@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("mag", [None, 12.34])
def test_every_event_token_is_narrated_exactly(
    token: PhysicsEventType, lang: Language, mag: float | None
) -> None:
    f = facts(events=(ev(token, 1.0, mag),))
    text = caption_segment(f, language=lang)
    words = EVENT_WORDS[token][0 if lang == "en" else 1]
    assert re.search(words, text, re.IGNORECASE), text
    claims = caption_claims(text, lang)
    assert {c for c in claims if c.startswith("event:")} == {f"event:{token.value}"}
    # no other event's words leak in
    for other, pair in EVENT_WORDS.items():
        if other is not token:
            assert not re.search(pair[0 if lang == "en" else 1], text, re.IGNORECASE), (other, text)


@pytest.mark.parametrize("token", list(PhysicsEventType))
def test_no_event_means_no_event_words(token: PhysicsEventType) -> None:
    others = tuple(ev(t) for t in PhysicsEventType if t is not token)
    f = facts(events=others, failure_mode=FailureMode.slip, task_success=False)
    for lang in LANGS:
        text = caption_segment(f, language=lang)
        assert not re.search(EVENT_WORDS[token][0 if lang == "en" else 1], text, re.IGNORECASE), (
            text
        )


@pytest.mark.parametrize("mode", [m for m in FailureMode if m is not FailureMode.none])
@pytest.mark.parametrize("lang", LANGS)
def test_failure_modes_wording_matches_mode(mode: FailureMode, lang: Language) -> None:
    text = caption_segment(facts(task_success=False, failure_mode=mode), language=lang)
    claims = caption_claims(text, lang)
    assert {c for c in claims if c.startswith("outcome:")} == {f"outcome:failure:{mode.value}"}
    assert ("fails" in text) if lang == "en" else ("失敗" in text)
    assert "succeeds" not in text and "成功" not in text


@pytest.mark.parametrize("lang", LANGS)
def test_success_never_uses_failure_wording(lang: Language) -> None:
    f = facts(
        task_success=True,
        failure_mode=FailureMode.none,
        events=(ev(PhysicsEventType.GRASP_ACQUIRED),),
    )
    text = caption_segment(f, language=lang)
    assert "fail" not in text.lower() and "失敗" not in text
    assert caption_claims(text, lang) >= {"outcome:success"}
    with pytest.raises(ValidationError):
        facts(task_success=True, failure_mode=FailureMode.drop)


def test_failure_without_mode_and_unknown_outcome() -> None:
    en = caption_segment(facts(task_success=False), language="en")
    assert en.endswith("The episode fails.")
    assert "outcome:failure:unspecified" in caption_claims(en, "en")
    silent = caption_segment(facts(), language="en")
    assert not any(c.startswith("outcome:") for c in caption_claims(silent, "en"))


def test_spec_style_example_captions() -> None:
    f = facts(
        task_type="pick_and_place",
        phase_label=PhaseLabel.CONTACT,
        mjcf_entities=("franka_emika_panda", "object_box", "table"),
        events=(
            ev(PhysicsEventType.CONTACT_START, 0.4),
            ev(PhysicsEventType.FORCE_SPIKE_Z, 0.9, 46.0),
            ev(PhysicsEventType.TANGENTIAL_SLIP, 1.2, 0.0953),
            ev(PhysicsEventType.OBJECT_DROP, 1.5, 0.12),
        ),
        peak_contact_force_n=46.0583,
        task_success=False,
        failure_mode=FailureMode.drop,
        object_mass_kg=0.8,
    )
    en, ja = caption_pair(f)
    assert en == (
        "Franka Panda pick-and-place of a box (0.8 kg) on the table (contact phase). "
        "Contact starts, then a vertical (Z) force spike of 46 N occurs, then the object slips "
        "at 0.095 m/s, then the object is dropped 0.12 m above its grasp height. "
        "Peak contact force 46.1 N. The episode fails due to an object drop."
    )
    assert ja == (
        "Franka Pandaによるピック＆プレース（0.8kgの箱、テーブル上、接触フェーズ）。"
        "接触が始まり、46NのZ方向の力覚スパイクが発生し、物体が0.095m/sで滑り、"
        "把持位置より0.12m高い位置で物体が落下した。最大接触力46.1N。"
        "エピソードは物体の落下により失敗した。"
    )


# ---------------------------------------------------------------------- formats and guards
def test_number_format_rounding_units_and_zero() -> None:
    f = facts(
        events=(
            ev(PhysicsEventType.FORCE_SPIKE_Z, 1.0, 40.04),
            ev(PhysicsEventType.TANGENTIAL_SLIP, 2.0, 0.0004),  # rounds to 0 m/s -> no number
        ),
        peak_contact_force_n=40.0,
        object_mass_kg=1.0,
    )
    en = caption_segment(f, language="en")
    assert "spike of 40 N occurs" in en  # 40.0 -> "40"
    assert "the object slips," in en or "the object slips." in en
    assert "m/s" not in en and "of an object (1 kg)" in en
    ja = caption_segment(f, language="ja")
    assert "40Nの" in ja and " N" not in ja


def test_zero_none_and_negative_values_are_not_narrated() -> None:
    f = facts(
        events=(
            ev(PhysicsEventType.FORCE_SPIKE_Z, 0.0, 0.0),
            ev(PhysicsEventType.COLLISION_UNEXPECTED, 1.0, -3.0),
        ),
        peak_contact_force_n=0.0,
        mean_contact_force_n=0.0,
        peak_slip_velocity_mps=0.0,
        max_joint_torque_ratio=0.0,
        torque_sat_ratio=0.0,
        ee_path_length_m=0.0,
        disturbance_force_n=0.0,
    )
    for lang in LANGS:
        text = caption_segment(f, language=lang)
        assert not re.search(r"\d", text), text
        assert caption_claims(text, lang) <= facts_claims(f)


def test_stat_thresholds_and_stability_friction() -> None:
    f = facts(
        peak_contact_force_n=3.0,
        mean_contact_force_n=1.3,
        peak_slip_velocity_mps=0.2,
        max_joint_torque_ratio=0.95,
        torque_sat_ratio=0.25,
        ee_path_length_m=1.5,
        physics_stability_score=0.42,
        surface_friction=1.4,
    )
    en = caption_segment(f, language="en")
    for part in (
        "Peak contact force 3 N (mean 1.3 N)",
        "Peak slip speed 0.2 m/s",
        "Joint torque load peaks at 0.95 of the limit",
        "Torque is at its limit for 25% of the segment",
        "End-effector path length 1.5 m",
        "Physics stability is low (0.42)",
        "Surface friction is high (1.4)",
    ):
        assert part in en, (part, en)
    quiet = facts(physics_stability_score=0.99, surface_friction=0.7, max_joint_torque_ratio=0.3)
    text = caption_segment(quiet, language="en")
    assert "stability" not in text and "friction" not in text and "torque" not in text.lower()
    assert (
        "surface friction is low"
        in caption_segment(facts(surface_friction=0.1), language="en").lower()
    )


def test_phases_tasks_and_unknown_vocabulary() -> None:
    for phase in PhaseLabel:
        for lang in LANGS:
            text = caption_segment(facts(phase_label=phase), language=lang)
            assert f"phase:{phase.value}" in caption_claims(text, lang)
    f = facts(robot_model="kuka_iiwa", task_type="stack_blocks")
    assert caption_segment(f, language="en").startswith("kuka_iiwa stack-blocks.")
    assert caption_segment(
        facts(task_type="lift_and_hold_with_disturbance"), language="ja"
    ).startswith("Franka Pandaによる外乱付きリフト＆ホールド")
    assert "UR5e" in caption_segment(facts(robot_model="ur5e_2f85"), language="en")
    assert caption_segment(facts(), language="en").startswith("Franka Panda manipulation.")


def test_entities_objects_surface_and_ignored_names() -> None:
    f = facts(
        mjcf_entities=(
            "franka_emika_panda",
            "object_cylinder",
            "object_box",
            "table",
            "wrist_cam",
            "floor",
        ),
        object_mass_kg=0.15,
    )
    en = caption_segment(f, language="en")
    assert "of an object (0.15 kg; cylinder and box in the scene) on the table" in en
    ja = caption_segment(f, language="ja")
    assert "0.15kgの物体、シーン内の物体は円柱・箱、テーブル上" in ja
    claims = caption_claims(en, "en")
    assert {c for c in claims if c.startswith("entity:")} == {
        "entity:cylinder",
        "entity:box",
        "entity:table",
    }
    only_mass = caption_segment(facts(object_mass_kg=2.5), language="en")
    assert "of an object (2.5 kg)" in only_mass
    no_mass = caption_segment(facts(mjcf_entities=("bottle_01",)), language="en")
    assert "of a bottle" in no_mass and "kg" not in no_mass
    assert (
        caption_segment(facts(mjcf_entities=("wrist_cam", "floor")), language="en")
        == "Franka Panda manipulation. No physics events are detected."
    )


def test_disturbance_below_threshold_is_silent() -> None:
    assert "disturbance" not in caption_segment(facts(disturbance_force_n=0.1), language="en")
    assert "外乱" not in caption_segment(facts(disturbance_force_n=0.1), language="ja")
    assert "under a 5 N disturbance" in caption_segment(
        facts(disturbance_force_n=5.0), language="en"
    )


# ----------------------------------------------------------- events: order, collapse, bound
def test_events_are_time_ordered_and_input_order_is_irrelevant_with_times() -> None:
    a = ev(PhysicsEventType.TANGENTIAL_SLIP, 2.0)
    b = ev(PhysicsEventType.CONTACT_START, 0.5)
    c = ev(PhysicsEventType.FORCE_SPIKE_Z, 1.0)
    assert caption_pair(facts(events=(a, b, c))) == caption_pair(facts(events=(b, c, a)))
    text = caption_segment(facts(events=(a, b, c)), language="en")
    low = text.lower()
    assert low.index("contact starts") < low.index("force spike") < low.index("slips")
    # no times: the given order is kept
    unordered = caption_segment(
        facts(events=(ev(PhysicsEventType.TANGENTIAL_SLIP), ev(PhysicsEventType.CONTACT_START))),
        language="en",
    )
    assert unordered.lower().index("slips") < unordered.lower().index("contact starts")


def test_adjacent_duplicates_collapse_and_keep_the_largest_magnitude() -> None:
    f = facts(
        events=(
            ev(PhysicsEventType.FORCE_SPIKE_Z, 1.0, 30.0),
            ev(PhysicsEventType.FORCE_SPIKE_Z, 1.2, 55.0),
            ev(PhysicsEventType.FORCE_SPIKE_Z, 1.4, 41.0),
        )
    )
    en = caption_segment(f, language="en")
    assert en.count("force spike") == 1 and "55 N" in en and "30 N" not in en


@pytest.mark.parametrize("lang", LANGS)
def test_long_event_list_is_truncated_with_a_count(lang: Language) -> None:
    tokens = [PhysicsEventType.CONTACT_START, PhysicsEventType.TANGENTIAL_SLIP] * 10
    f = facts(events=tuple(ev(t, 0.1 * i) for i, t in enumerate(tokens)))  # 20 clauses
    text = caption_segment(f, language=lang)
    assert len(text) <= CFG.max_chars.get(lang)
    more = 20 - CFG.max_events
    assert (
        (f"and {more} more events follow" in text)
        if lang == "en"
        else (f"さらに{more}件のイベント" in text)
    )
    assert caption_claims(text, lang) <= facts_claims(f)


def test_length_bound_drops_low_priority_sentences_first() -> None:
    f = facts(
        task_type="pick_and_place",
        events=(ev(PhysicsEventType.CONTACT_START), ev(PhysicsEventType.TANGENTIAL_SLIP)),
        peak_contact_force_n=46.0,
        peak_slip_velocity_mps=0.1,
        ee_path_length_m=1.0,
        task_success=False,
        failure_mode=FailureMode.slip,
    )
    full = caption_segment(f, language="en", config=BIG_CFG)
    assert "End-effector path length" in full
    without_path = full.replace(" End-effector path length 1 m.", "")
    tight = CFG.model_copy(update={"max_chars": PerLangInt(en=len(without_path), ja=200)})
    cut = caption_segment(f, language="en", config=tight)
    assert cut == without_path  # path length (lowest priority) went first, nothing else
    tighter = CFG.model_copy(update={"max_chars": PerLangInt(en=95, ja=200)})
    text = caption_segment(f, language="en", config=tighter)
    assert len(text) <= 95 and text.startswith("Franka Panda pick-and-place.")
    assert text.endswith(".")
    tiny = CFG.model_copy(update={"max_chars": PerLangInt(en=20, ja=200)})
    cut_hard = caption_segment(f, language="en", config=tiny)
    assert 0 < len(cut_hard) <= 20


def test_never_empty_single_line_no_control_characters() -> None:
    nasty = facts(robot_model="my\nbot\t\x00 x", task_type="a\r\nb", mjcf_entities=("t\nable",))
    for lang in LANGS:
        text = caption_segment(nasty, language=lang)
        assert text and text == text.strip()
        assert all(ch.isprintable() for ch in text) and "\n" not in text
    assert caption_segment(facts(robot_model=" "), language="en")


def test_language_is_validated() -> None:
    with pytest.raises(ValueError, match="language"):
        caption_segment(facts(), language=cast("Language", "fr"))
    with pytest.raises(ValueError, match="language"):
        caption_claims("x", cast("Language", "fr"))


def test_caption_is_deterministic_and_pure() -> None:
    f = facts(events=(ev(PhysicsEventType.FORCE_SPIKE_Z, 1.0, 46.0),), peak_contact_force_n=46.0)
    snapshot = f.model_dump_json()
    first = caption_pair(f)
    assert all(caption_pair(f) == first for _ in range(3))
    assert f.model_dump_json() == snapshot


# ------------------------------------------------------------------- adapters and fixtures
SEGMENTS = [
    SegmentDocument.model_validate(d)
    for d in json.loads((REPO_ROOT / "tests/fixtures/catalog/segments.json").read_text("utf-8"))
]


def test_fixture_catalog_segments_are_faithful_complete_and_bounded() -> None:
    assert len(SEGMENTS) >= 30
    for seg in SEGMENTS:
        f = CaptionFacts.from_segment(seg)
        allowed = facts_claims(f)
        for lang in LANGS:
            text = caption_segment(f, language=lang)
            assert 0 < len(text) <= CFG.max_chars.get(lang)
            claims = caption_claims(text, lang)
            assert claims <= allowed, (seg.segment_id, claims - allowed, text)
            tokens = {f"event:{t}" for t in seg.event_sequence_tokens.split(" ") if t}
            if "more events" not in text and "件のイベント" not in text:
                assert tokens <= claims, (seg.segment_id, text)
            if seg.params.task_success:
                assert "fail" not in text.lower() and "失敗" not in text
            else:
                assert f"outcome:failure:{seg.params.failure_mode.value}" in claims
        if not seg.event_sequence_tokens:
            assert "No physics events are detected." in caption_segment(f, language="en")


def test_from_segment_with_timed_events_prints_magnitudes() -> None:
    seg = next(s for s in SEGMENTS if "FORCE_SPIKE_Z" in s.event_sequence_tokens)
    timed = [TimedPhysicsEvent(t_sec=1.0, token=PhysicsEventType.FORCE_SPIKE_Z, magnitude=46.0)]
    en = caption_segment(CaptionFacts.from_segment(seg, timed), language="en")
    assert "force spike of 46 N" in en
    assert "force spike occurs" in caption_segment(CaptionFacts.from_segment(seg), language="en")


def test_from_physics_facts_reduced_view() -> None:
    from robosearch.providers.base import PhysicsFacts

    pf = PhysicsFacts(
        robot_model="universal_robots_ur5e",
        mjcf_entities=("box_01", "table"),
        event_sequence_tokens="CONTACT_START GRASP_ACQUIRED",
        peak_contact_force_n=12.0,
        task_success=True,
    )
    f = CaptionFacts.from_physics_facts(pf)
    en = caption_segment(f, language="en")
    assert en.startswith("UR5e manipulation of a box on the table.")
    assert "Contact starts, then the grasp is acquired" in en and en.endswith(
        "The episode succeeds."
    )
    assert caption_claims(en, "en") <= facts_claims(f)


# -------------------------------------------------------------------------- property tests
ROBOTS = ["franka_emika_panda", "franka_panda", "universal_robots_ur5e", "ur5e_2f85", "xarm7"]
TASKS = [None, "pick_and_place", "lift_and_hold_with_disturbance", "stack_blocks"]
ENTITY_NAMES = [
    "box_01",
    "object_cylinder",
    "object_box",
    "table",
    "wrist_cam",
    "floor",
    "bottle_2",
    "sphere",
]
MAG = st.one_of(
    st.none(), st.floats(min_value=-5.0, max_value=1e4, allow_nan=False, allow_infinity=False)
)
OPT_POS = st.one_of(
    st.none(), st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False)
)
OPT_UNIT = st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0, allow_nan=False))


@st.composite
def event_lists(draw: st.DrawFn) -> tuple[CaptionEvent, ...]:
    n = draw(st.integers(0, 30))
    timed = draw(st.booleans())
    out: list[CaptionEvent] = []
    for _ in range(n):
        t = draw(st.floats(0.0, 20.0, allow_nan=False)) if timed else None
        out.append(ev(draw(st.sampled_from(list(PhysicsEventType))), t, draw(MAG)))
    return tuple(out)


@st.composite
def caption_facts(draw: st.DrawFn) -> CaptionFacts:
    success = draw(st.sampled_from([True, False, None]))
    mode = (
        draw(st.sampled_from([None, FailureMode.none]))
        if success is True
        else draw(st.sampled_from([None, *FailureMode]))
    )
    return CaptionFacts(
        robot_model=draw(st.sampled_from(ROBOTS)),
        task_type=draw(st.sampled_from(TASKS)),
        phase_label=draw(st.one_of(st.none(), st.sampled_from(list(PhaseLabel)))),
        mjcf_entities=tuple(draw(st.lists(st.sampled_from(ENTITY_NAMES), max_size=5))),
        events=draw(event_lists()),
        peak_contact_force_n=draw(OPT_POS),
        mean_contact_force_n=draw(OPT_POS),
        peak_slip_velocity_mps=draw(OPT_POS),
        max_joint_torque_ratio=draw(OPT_POS),
        torque_sat_ratio=draw(OPT_UNIT),
        ee_path_length_m=draw(OPT_POS),
        task_success=success,
        failure_mode=mode,
        physics_stability_score=draw(OPT_UNIT),
        object_mass_kg=draw(st.one_of(st.none(), st.floats(1e-3, 50.0, allow_nan=False))),
        surface_friction=draw(OPT_POS),
        disturbance_force_n=draw(OPT_POS),
    )


@settings(max_examples=300, deadline=None)
@given(f=caption_facts(), lang=st.sampled_from(LANGS))
def test_property_faithful_bounded_and_clean(f: CaptionFacts, lang: Language) -> None:
    text = caption_segment(f, language=lang)
    assert text and "\n" not in text and all(ch.isprintable() for ch in text)
    assert len(text) <= CFG.max_chars.get(lang)
    claims = caption_claims(text, lang)
    assert claims <= facts_claims(f), (claims - facts_claims(f), text)
    assert caption_segment(f, language=lang) == text
    # event words only when the facts hold the event
    present = {e.token for e in f.events}
    for token, pair in EVENT_WORDS.items():
        if token not in present:
            assert not re.search(pair[0 if lang == "en" else 1], text, re.IGNORECASE), (token, text)
    if f.task_success is True:
        assert "fail" not in text.lower() and "失敗" not in text
    if f.task_success is True or f.failure_mode in (None, FailureMode.none):
        modes = {
            c for c in claims if c.startswith("outcome:failure:") and not c.endswith("unspecified")
        }
        assert not modes
    if f.failure_mode not in (None, FailureMode.none):
        assert not any(c == "outcome:success" for c in claims)


@settings(max_examples=200, deadline=None)
@given(f=caption_facts(), lang=st.sampled_from(LANGS))
def test_property_unbounded_caption_claims_all_core_facts(f: CaptionFacts, lang: Language) -> None:
    text = caption_segment(f, language=lang, config=BIG_CFG)
    claims = caption_claims(text, lang, config=BIG_CFG)
    required = {f"event:{e.token.value}" for e in f.events}
    required |= {
        c
        for c in facts_claims(f, config=BIG_CFG)
        if c.split(":")[0] in {"robot", "task", "phase", "entity", "outcome"}
    }
    if not f.events:
        required.add("no_events")
    assert required <= claims, (required - claims, text)
    assert "more_events" not in claims


def test_claim_extractor_detects_invented_content() -> None:
    f = facts(events=(ev(PhysicsEventType.CONTACT_START),), task_success=True)
    allowed = facts_claims(f)
    for lang, addition in (
        (
            "en",
            " The object is dropped. The episode fails due to object slip."
            " Peak contact force 99 N.",
        ),
        ("ja", "物体が落下した。エピソードは滑りにより失敗した。最大接触力99N。"),
    ):
        text = caption_segment(f, language=cast("Language", lang)) + addition
        extra = caption_claims(text, cast("Language", lang)) - allowed
        assert {"event:OBJECT_DROP", "outcome:failure:slip", "num:99N"} <= extra, (lang, extra)
