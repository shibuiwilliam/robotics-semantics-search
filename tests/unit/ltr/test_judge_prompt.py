"""Tier 2 judge prompt rendering, ``JudgeInput`` and the validated ``configs/ltr/judge.yaml``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from robosearch.ltr._labels.judge import JudgeConfig, default_config_path, load_judge_config
from robosearch.ltr._labels.judge_prompt import (
    DEFAULT_VARIANT,
    GRADE_ANCHORS,
    PROMPT_VERSION,
    STRICT_ANCHORS,
    VARIANTS,
    JudgeInput,
    PromptOptions,
    PromptVariant,
    is_rendered,
    prompt_version_of,
    render_prompt,
    render_rubric,
    render_segment,
)
from robosearch.schemas import SegmentDocument
from robosearch.schemas.feature_log import query_hash_of

QUERY = "Grasp slip on a metal cylinder"


def test_anchors_define_five_grades() -> None:
    assert [g for g, _ in GRADE_ANCHORS] == [0, 1, 2, 3, 4]
    assert all(len(text) > 20 for _, text in GRADE_ANCHORS)
    rubric = render_rubric()
    for grade, _ in GRADE_ANCHORS:
        assert f"{grade} =" in rubric
    assert "JSON" in rubric
    assert PROMPT_VERSION


def test_render_segment_is_deterministic_and_factual(
    fixture_segments: list[SegmentDocument],
) -> None:
    seg = fixture_segments[0]
    opts = PromptOptions()
    first = render_segment(seg, opts)
    assert first == render_segment(seg, opts)
    assert seg.params.robot_model in first
    assert seg.params.task_type in first
    assert seg.params.failure_mode.value in first
    assert f"{seg.params.object_mass_kg:.3g}" in first
    assert seg.auto_caption_en in first
    if seg.event_sequence_tokens:
        assert seg.event_sequence_tokens in first
    assert "peak contact force" in first
    # Japanese caption only when asked for.
    assert seg.auto_caption_ja not in first
    with_ja = render_segment(seg, PromptOptions(include_caption_ja=True))
    assert seg.auto_caption_ja in with_ja
    assert "\n\n\n" not in first


def test_options_hash_changes_with_every_option() -> None:
    base = PromptOptions()
    hashes = {
        base.options_hash(),
        PromptOptions(include_rubric=False).options_hash(),
        PromptOptions(include_caption_ja=True).options_hash(),
        PromptOptions(include_keyframes=True).options_hash(),
        PromptOptions(include_keyframes=True, max_keyframes=2).options_hash(),
        PromptOptions(variant="v3a").options_hash(),
    }
    assert len(hashes) == 6
    assert base.options_hash() == PromptOptions().options_hash()
    assert len(base.options_hash()) == 8


def test_judge_input_defaults_no_frames_and_rubric_included(
    fixture_segments: list[SegmentDocument],
) -> None:
    seg = fixture_segments[0]
    inp = JudgeInput.from_segment(QUERY, seg, PromptOptions())
    assert inp.query_text == QUERY
    assert inp.query_hash == query_hash_of(QUERY)
    assert inp.segment_id == seg.segment_id
    assert inp.frames == ()
    req = inp.to_request()
    assert req.query == QUERY
    assert req.frames == ()
    assert req.facts is not None and req.facts.robot_model == seg.params.robot_model
    # the clean query and the factual rendering travel as data, the rubric as the prompt override
    assert req.candidate_caption == render_segment(seg, PromptOptions())
    assert "0 =" not in req.candidate_caption and "4 =" not in req.candidate_caption
    assert req.prompt == inp.prompt == render_prompt(QUERY, req.candidate_caption)
    assert req.prompt is not None
    assert QUERY in req.prompt and req.candidate_caption in req.prompt
    for grade, _ in GRADE_ANCHORS:
        assert f"{grade} =" in req.prompt
    assert "JSON" in req.prompt
    no_rubric = JudgeInput.from_segment(QUERY, seg, PromptOptions(include_rubric=False))
    assert no_rubric.to_request().prompt is None  # provider default prompt
    assert "4 =" not in no_rubric.to_request().candidate_caption


def test_prompt_version_is_bumped_and_prompt_is_deterministic() -> None:
    assert DEFAULT_VARIANT == "v2s"  # P3-06f1 A/B outcome: v2 content, short English rationale
    assert PROMPT_VERSION == prompt_version_of(DEFAULT_VARIANT) == "tier2-judge-v2s"
    assert render_prompt("q", "seg") == render_prompt("q", "seg")
    assert render_prompt("q1", "seg") != render_prompt("q2", "seg")


def test_prompt_version_changes_with_the_variant() -> None:
    versions = {prompt_version_of(v) for v in VARIANTS}
    assert len(versions) == len(VARIANTS)  # every variant is its own cache partition
    assert prompt_version_of("v2") == "tier2-judge-v2"  # legacy partitions stay reproducible
    assert {v: prompt_version_of(v) for v in VARIANTS}["v3a"] == "tier2-judge-v3a"
    prompts = {render_prompt("q", "seg", v) for v in VARIANTS}
    assert len(prompts) == len(VARIANTS)  # and every variant is its own text


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_prompt_has_query_segment_anchors_and_rationale_rule(
    variant: PromptVariant, fixture_segments: list[SegmentDocument]
) -> None:
    seg = fixture_segments[0]
    opts = PromptOptions(variant=variant)
    ja_query = "Y軸の力ピーク"
    inp = JudgeInput.from_segment(ja_query, seg, opts)
    prompt = inp.prompt
    assert prompt is not None
    assert prompt == render_prompt(ja_query, inp.candidate_text, variant)
    assert ja_query in prompt and inp.candidate_text in prompt
    for grade in range(5):
        assert f"\n{grade} = " in prompt  # all five anchors
    assert "strict JSON" in prompt and '"grade"' in prompt and '"rationale"' in prompt
    # the judge sees the query and the factual rendering only: no gates, no Tier 1 rule names
    for forbidden in ("intended", "Tier 1", "violated_gates", "scenario family"):
        assert forbidden not in prompt
    if variant == "v2":
        assert "<one sentence>" in prompt  # legacy rationale, kept to reproduce old caches
        return
    # every non-legacy variant: short, English-only rationale, also for a Japanese query
    assert "at most 10 words" in prompt
    assert "English" in prompt and "Japanese" in prompt
    assert "never use Japanese or Chinese characters" in prompt
    assert "10 words" in render_rubric(variant)


@pytest.mark.parametrize("variant", ["v3a", "v3b", "v3c", "v3d", "v3e"])
def test_strict_variants_carry_the_hard_caps_and_strict_anchors(variant: PromptVariant) -> None:
    rubric = render_rubric(variant)
    if variant == "v3e":
        assert "grade is at most 1" in rubric and "it is at most 2" in rubric
    else:
        assert "caps the grade at 1" in rubric and "caps it at 2" in rubric
    assert "grade 4 only when ALL" in rubric
    assert [g for g, _ in STRICT_ANCHORS] == [0, 1, 2, 3, 4]
    assert "robot" in rubric and "object shape" in rubric  # the requirement kinds to extract
    assert ("Worked examples" in rubric) == (variant == "v3b")
    assert ("FIRST" in rubric) == (variant == "v3c")
    assert ("Where the evidence is" in rubric) == (variant in ("v3d", "v3e"))
    assert ("not shown" in rubric) == (variant == "v3e")
    assert ("unverifiable" in rubric.lower()) == (variant != "v3e")


def test_variant_option_selects_the_prompt_and_is_part_of_the_cache_key(
    fixture_segments: list[SegmentDocument],
) -> None:
    seg = fixture_segments[0]
    default = JudgeInput.from_segment(QUERY, seg)
    assert default.prompt == render_prompt(QUERY, default.candidate_text, DEFAULT_VARIANT)
    legacy = JudgeInput.from_segment(QUERY, seg, PromptOptions(variant="v2"))
    strict = JudgeInput.from_segment(QUERY, seg, PromptOptions(variant="v3a"))
    assert legacy.prompt != default.prompt != strict.prompt
    # the segment rendering (the judge's information) is identical for every variant
    assert legacy.candidate_text == default.candidate_text == strict.candidate_text
    assert PromptOptions(variant="v3a").options_hash() != PromptOptions().options_hash()
    with pytest.raises(ValidationError):
        PromptOptions.model_validate({"variant": "v9"})


def test_approx_tokens_counts_the_prompt_override(
    fixture_segments: list[SegmentDocument],
) -> None:
    seg = fixture_segments[0]
    with_rubric = JudgeInput.from_segment(QUERY, seg, PromptOptions())
    without = JudgeInput.from_segment(QUERY, seg, PromptOptions(include_rubric=False))
    assert with_rubric.approx_input_tokens() > without.approx_input_tokens()


def test_keyframes_only_when_option_on_and_rendered_and_source_given(
    fixture_segments: list[SegmentDocument],
) -> None:
    rendered = [s for s in fixture_segments if is_rendered(s)]
    plain = [s for s in fixture_segments if not is_rendered(s)]
    assert rendered and plain
    calls: list[tuple[str, int]] = []

    def source(seg: SegmentDocument, max_frames: int) -> list[np.ndarray]:  # type: ignore[type-arg]
        calls.append((seg.segment_id, max_frames))
        return [np.zeros((8, 8, 3), dtype=np.uint8)]

    on = PromptOptions(include_keyframes=True, max_keyframes=3)
    off = PromptOptions()
    # option off: source never consulted even for a rendered segment
    assert JudgeInput.from_segment(QUERY, rendered[0], off, keyframe_source=source).frames == ()
    assert calls == []
    # option on but unrendered: no frames, source not consulted
    assert JudgeInput.from_segment(QUERY, plain[0], on, keyframe_source=source).frames == ()
    assert calls == []
    # option on, no source: no frames
    assert JudgeInput.from_segment(QUERY, rendered[0], on).frames == ()
    # all conditions: frames through JudgeRequest, capped by max_keyframes
    inp = JudgeInput.from_segment(QUERY, rendered[0], on, keyframe_source=source)
    assert len(inp.frames) == 1
    assert calls == [(rendered[0].segment_id, 3)]
    assert len(inp.to_request().frames) == 1


def test_judge_input_rejects_blank_query(fixture_segments: list[SegmentDocument]) -> None:
    with pytest.raises(ValueError, match="query"):
        JudgeInput.from_segment("   ", fixture_segments[0], PromptOptions())


# ----------------------------------------------------------------------------- config
def test_default_config_file_loads_and_matches_defaults() -> None:
    cfg = load_judge_config()
    assert default_config_path().is_file()
    assert cfg == JudgeConfig()
    assert cfg.max_retries >= 0
    assert cfg.prompt.include_keyframes is False
    assert cfg.prompt.variant == DEFAULT_VARIANT == "v2s"


def test_config_loader_validates(tmp_path: Path) -> None:
    good = tmp_path / "ok.yaml"
    good.write_text("max_retries: 1\nmax_calls: 7\nstrata: {top: 2, mid: 1, hard_negative: 1}\n")
    cfg = load_judge_config(good)
    assert (cfg.max_retries, cfg.max_calls, cfg.strata.top) == (1, 7, 2)
    for bad_text in (
        "max_retries: -1\n",
        "max_calls: 0\n",
        "unknown_key: 1\n",
        "strata: {mid_band: [0.8, 0.2]}\n",
        "prompt: {max_keyframes: 0}\n",
        "prompt: {variant: v9}\n",
        "- a list\n",
    ):
        bad = tmp_path / "bad.yaml"
        bad.write_text(bad_text)
        with pytest.raises((ValueError, ValidationError)):
            load_judge_config(bad)
    with pytest.raises(ValueError, match="cannot read"):
        load_judge_config(tmp_path / "missing.yaml")
