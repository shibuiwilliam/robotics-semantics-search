"""ER Tier 2 judge variants ``er-v`` / ``er-vf`` (ADR-0023 D-1, D-5, D-6, D-8; P7-B1).

Hermetic: a fake keyframe source stands in for the lake video, ``MockERJudge`` (with an oracle and
noise) and a counting ``FakeJudge`` stand in for the model. No network, no API tier, no model.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.ltr._labels.er_judge import (
    ER_PROMPT_VERSIONS,
    ER_SYSTEM_INSTRUCTION,
    ER_VARIANTS,
    RETIRED_PROMPT_VERSIONS,
    ERJudgeConfig,
    ERJudgeError,
    ERJudgeInput,
    ERJudgePair,
    ERJudgeReport,
    ERJudgeRunStoppedError,
    ERPartitionMixedError,
    ERSkip,
    ERVariant,
    combine_qrels,
    er_image_tokens,
    er_judge_identity,
    er_judge_partition,
    load_er_qrels_view,
    open_er_cache,
    prepare_er_input,
    read_skipped,
    render_er_prompt,
    run_er_judge,
    variant_of,
    write_er_qrels_view,
)
from robosearch.ltr._labels.judge import JudgeRunAbortedError
from robosearch.ltr._labels.judge_cache import JudgeIdentity, JudgmentCache, Tier2Qrels
from robosearch.ltr._labels.judge_prompt import GRADE_ANCHORS, PromptOptions, render_segment
from robosearch.pipeline.vlm_captioner import LakeKeyframeMedia
from robosearch.providers.base import ERFrame, Judge, JudgeRequest, JudgeVerdict, ProviderInfo
from robosearch.providers.gemini_robotics import (
    GeminiAuthError,
    GeminiTransientError,
    TokenConfig,
    load_token_config,
    run_must_stop,
)
from robosearch.providers.mock_er import MockERJudge, NoiseSpec
from robosearch.schemas import SegmentDocument
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from robosearch.schemas.feature_log import query_hash_of
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Tier
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.video_io import VideoWriter
from robosearch.storage.zarr_store import (
    EpisodeArrays,
    open_telemetry,
    write_episode,
    write_frame_timestamps,
)
from tests.unit.ltr.test_judge_support import FakeJudge

QUERY = "Franka slips while grasping a metal cylinder"
QUERY_JA = "金属の円柱を掴むときに滑る"
FIXED = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
N_STORED = 600
F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]
GEMINI = ProviderInfo(
    provider="gemini_api",
    model="gemini-robotics-er-2-preview",
    tier=Tier.API,
    task="er_judge",
)


def stored_timestamps(n: int = N_STORED, offset: float = 0.0) -> F64:
    """Persisted-style frame times: close to ``k / 30`` but never exactly on it (invariant 2)."""
    k = np.arange(n, dtype=np.float64)
    return (k / 30.0 + 0.0004 * np.sin(k) + offset).astype(np.float64)


class FakeStream:
    def __init__(self, media: FakeMedia, episode_id: str, ts: F64) -> None:
        self._media = media
        self._episode_id = episode_id
        self._ts = ts

    @property
    def timestamps_sec(self) -> F64:
        return self._ts

    def read_frames(self, indices: Sequence[int]) -> U8:
        self._media.reads.append((self._episode_id, tuple(int(i) for i in indices)))
        if self._episode_id in self._media.broken:
            raise OSError("ffmpeg decode failed (exit 1)")
        h, w = self._media.size
        out = np.zeros((len(indices), h, w, 3), dtype=np.uint8)
        for j, i in enumerate(indices):
            out[j] = i % 251  # pixel value encodes the stored frame index
        return out


class FakeMedia:
    """``KeyframeMedia`` over synthetic episodes; counts opens and decodes."""

    def __init__(
        self,
        *,
        ts: F64 | None = None,
        missing: frozenset[str] = frozenset(),
        broken: frozenset[str] = frozenset(),
        size: tuple[int, int] = (240, 320),
        per_episode: dict[str, F64] | None = None,
    ) -> None:
        self._ts = ts if ts is not None else stored_timestamps()
        self._missing = missing
        self.broken = broken
        self.size = size
        self._per_episode = per_episode or {}
        self.opened: list[tuple[str, str]] = []
        self.reads: list[tuple[str, tuple[int, ...]]] = []

    def open_stream(self, episode_id: str, camera: str) -> FakeStream | None:
        self.opened.append((episode_id, camera))
        if episode_id in self._missing:
            return None
        return FakeStream(self, episode_id, self._per_episode.get(episode_id, self._ts))


class Fixture:
    def __init__(self, segments: list[SegmentDocument]) -> None:
        self.rendered = [s for s in segments if s.uris.video_third_person_uri is not None]
        self.unrendered = [s for s in segments if s.uris.video_third_person_uri is None]


@pytest.fixture
def fx(fixture_segments: list[SegmentDocument]) -> Fixture:
    fixture = Fixture(fixture_segments)
    assert len(fixture.rendered) >= 8 and len(fixture.unrendered) >= 2
    return fixture


def pairs_of(segments: Sequence[SegmentDocument], query: str = QUERY) -> list[ERJudgePair]:
    return [
        ERJudgePair(query_text=query, segment=s, stratum="top", query_id="q1") for s in segments
    ]


def cache_for(
    tmp_path: Path, judge: Judge, variant: str = "er-v", *, prompt_version: str | None = None
) -> JudgmentCache:
    return open_er_cache(
        cast("ERVariant", variant),
        judge.info,
        root=tmp_path / "tier2",
        prompt_version=prompt_version,
    )


def reopen(tmp_path: Path, judge: Judge, variant: str = "er-v") -> JudgmentCache:
    """A fresh cache object over the same partition, as a new process would open it."""
    cache = cache_for(tmp_path, judge, variant)
    cache.refresh()
    return cache


def run(
    pairs: Sequence[ERJudgePair],
    judge: Judge,
    cache: JudgmentCache,
    media: FakeMedia,
    *,
    config: ERJudgeConfig | None = None,
    dry_run: bool = False,
) -> ERJudgeReport:
    return run_er_judge(
        pairs,
        judge,
        cache,
        media=media,
        config=config,
        dry_run=dry_run,
        announce=None,
        clock=lambda: FIXED,
    )


class Loose(BaseModel):
    """An oracle answer that bypasses ``ERJudgeAnswer`` (a model may say anything)."""

    grade: int
    rationale: str


# --------------------------------------------------------------------------- identity / partitions
def test_variants_and_versions() -> None:
    assert ER_VARIANTS == ("er-v", "er-vf")
    assert ER_PROMPT_VERSIONS == {"er-v": "er-v-v1", "er-vf": "er-vf-v2"}
    assert frozenset({"er-vf-v1"}) == RETIRED_PROMPT_VERSIONS
    assert not RETIRED_PROMPT_VERSIONS & set(ER_PROMPT_VERSIONS.values())


def test_er_vf_v1_is_retired_and_refused_everywhere(fx: Fixture, tmp_path: Path) -> None:
    """ADR-0023 A-4: ``er-vf-v1`` was never sent; its name can never open a partition again."""
    judge = FakeJudge()
    with pytest.raises(ERJudgeError, match="retired"):
        er_judge_identity("er-vf", GEMINI, prompt_version="er-vf-v1")
    with pytest.raises(ERJudgeError, match="retired"):
        er_judge_partition("er-vf", GEMINI, prompt_version="er-vf-v1")
    with pytest.raises(ERJudgeError, match="retired"):
        open_er_cache("er-vf", GEMINI, root=tmp_path / "tier2", prompt_version="er-vf-v1")
    with pytest.raises(ERJudgeError, match="retired"):
        variant_of("er-vf-v1")
    assert not (tmp_path / "tier2").exists()  # nothing was created on disk
    # a hand-built partition under the retired name is refused by the runner and the view writer
    handmade = JudgmentCache(
        tmp_path / "tier2",
        JudgeIdentity(
            provider=judge.info.provider,
            model=judge.info.model,
            revision=judge.info.revision,
            prompt_version="er-vf-v1",
            options_hash="deadbeef",
        ),
    )
    with pytest.raises(ERJudgeError, match="retired"):
        run(pairs_of(fx.rendered[:1]), judge, handmade, FakeMedia())
    with pytest.raises(ERJudgeError, match="retired"):
        write_er_qrels_view(handmade, tmp_path / "qrels", "er-vf-set-1")
    assert judge.n_calls == 0
    # the next version of er-vf is still allowed (a later bump)
    assert (
        er_judge_identity("er-vf", GEMINI, prompt_version="er-vf-v3").prompt_version == "er-vf-v3"
    )


def test_er_vf_v2_and_other_versions_never_mix(fx: Fixture, tmp_path: Path) -> None:
    v2 = er_judge_identity("er-vf", GEMINI)
    v3 = er_judge_identity("er-vf", GEMINI, prompt_version="er-vf-v3")
    assert v2.prompt_version == "er-vf-v2"
    assert v2.partition_name() != v3.partition_name()
    assert "er-vf-v2" in er_judge_partition("er-vf", GEMINI).partition_id
    assert er_judge_partition("er-vf", GEMINI).options["caps"] == {"er-vf-v2": 1024}
    judge = FakeJudge()
    pairs = pairs_of(fx.rendered[:2])
    c2 = cache_for(tmp_path, judge, "er-vf")
    c3 = cache_for(tmp_path, judge, "er-vf", prompt_version="er-vf-v3")
    run(pairs, judge, c2, FakeMedia())
    run(pairs, judge, c3, FakeMedia())
    root = tmp_path / "qrels"
    with pytest.raises(ERPartitionMixedError):
        write_er_qrels_view([c2, c3], root, "er-vf-mixed-2")
    with pytest.raises(ERPartitionMixedError):
        combine_qrels(Tier2Qrels.from_cache(c2), Tier2Qrels.from_cache(c3))
    # the manifests of the partition and of its qrels view name er-vf-v2 and never er-vf-v1
    view_dir = write_er_qrels_view(c2, root, "er-vf-set-2")
    for path in (c2.partition_dir / "manifest.json", view_dir / "manifest.json"):
        text = path.read_text()
        assert "er-vf-v2" in text
        assert "er-vf-v1" not in text
        assert "er-vf-v3" not in text
    assert json.loads((view_dir / "manifest.json").read_text())["prompt_version"] == "er-vf-v2"


def test_gemini_identity_and_directory_follow_d5() -> None:
    ident = er_judge_identity("er-v", GEMINI)
    part = er_judge_partition("er-v", GEMINI)
    assert ident.provider == "gemini_api"
    assert ident.model == "gemini-robotics-er-2-preview"
    assert ident.revision is None
    assert ident.prompt_version == "er-v-v1"
    assert ident.options_hash == part.options_sha256[:8]
    name = ident.partition_name()
    assert re.fullmatch(
        r"gemini-robotics-er-2-preview__norev__er-v-v1__[0-9a-f]{8}__[0-9a-f]{10}", name
    )
    # D-5 partition options: thinking low, cap 1024, 320 x 240 third person, store false
    assert part.options["thinking_level"] == "low"
    assert part.options["caps"] == {"er-v-v1": 1024}
    assert part.options["resolution"] == [320, 240]
    assert part.options["views"] == ["third_person_cam"]
    assert part.options["store"] is False
    assert part.partition_id.startswith("gemini-robotics-er-2-preview__er-v-v1__")


def test_variants_are_separate_partitions() -> None:
    a = er_judge_identity("er-v", GEMINI)
    b = er_judge_identity("er-vf", GEMINI)
    assert a.partition_name() != b.partition_name()
    assert a.options_hash != b.options_hash or a.prompt_version != b.prompt_version


def test_options_change_starts_a_new_partition() -> None:
    base = er_judge_identity("er-v", GEMINI)
    assert er_judge_identity("er-v", GEMINI, config=ERJudgeConfig(max_output_tokens=2048)) != base
    assert er_judge_identity("er-v", GEMINI, config=ERJudgeConfig(thinking_level="high")) != base
    assert er_judge_identity("er-v", GEMINI, config=ERJudgeConfig(resolution=(640, 480))) != base
    assert er_judge_identity("er-v", GEMINI, config=ERJudgeConfig(max_calls=5)) == base


def test_prompt_version_bump_starts_a_new_partition(tmp_path: Path, fx: Fixture) -> None:
    judge = FakeJudge()
    media = FakeMedia()
    pairs = pairs_of(fx.rendered[:3])
    c1 = cache_for(tmp_path, judge)
    c2 = cache_for(tmp_path, judge, prompt_version="er-v-v2")
    assert c1.partition_dir != c2.partition_dir
    run(pairs, judge, c1, media)
    assert judge.n_calls == 3
    r2 = run(pairs, judge, c2, media)  # a bumped prompt version never hits the old labels
    assert judge.n_calls == 6
    assert r2.run.n_cached == 0
    assert len(c1.entries()) == 3 and len(c2.entries()) == 3
    assert {j.prompt_version for j in c1.entries().values()} == {"er-v-v1"}
    assert {j.prompt_version for j in c2.entries().values()} == {"er-v-v2"}


def test_prompt_version_override_must_belong_to_the_variant() -> None:
    with pytest.raises(ValueError, match="prompt_version"):
        er_judge_identity("er-v", GEMINI, prompt_version="er-vf-v2")
    with pytest.raises(ValueError, match="prompt_version"):
        er_judge_identity("er-v", GEMINI, prompt_version="er-vf-v1")
    with pytest.raises(ValueError, match="variant"):
        er_judge_identity("v2s", GEMINI)  # type: ignore[arg-type]


def test_runner_refuses_a_non_er_or_foreign_partition(tmp_path: Path, fx: Fixture) -> None:
    judge = FakeJudge()
    seven_b = JudgmentCache(
        tmp_path / "tier2",
        JudgeIdentity(
            provider=judge.info.provider,
            model=judge.info.model,
            revision=judge.info.revision,
            prompt_version="tier2-judge-v2s",
            options_hash="aff82cd2",
        ),
    )
    with pytest.raises(ERJudgeError, match="not an ER judge partition"):
        run(pairs_of(fx.rendered[:1]), judge, seven_b, FakeMedia())
    handmade = JudgmentCache(
        tmp_path / "tier2",
        JudgeIdentity(
            provider=judge.info.provider,
            model=judge.info.model,
            revision=judge.info.revision,
            prompt_version="er-v-v1",
            options_hash="deadbeef",
        ),
    )
    with pytest.raises(ERJudgeError, match="options"):
        run(pairs_of(fx.rendered[:1]), judge, handmade, FakeMedia())
    assert judge.n_calls == 0


# --------------------------------------------------------------------------------- prompts (D-8)
def test_er_v_prompt_has_query_frames_anchors_and_no_facts(fx: Fixture) -> None:
    seg = fx.rendered[0]
    media = FakeMedia()
    prepared = prepare_er_input(pairs_of([seg])[0], "er-v", media)
    assert isinstance(prepared, ERJudgeInput)
    prompt = prepared.prompt
    assert prompt is not None
    assert QUERY in prompt  # the query verbatim
    for grade, text in GRADE_ANCHORS:  # anchors verbatim
        assert f"{grade} = {text}" in prompt
    assert (
        "Judge only from the labelled frames. If the query states a requirement that the "
        "frames cannot confirm, grade at most 3."
    ) in prompt
    assert "at most 10 English words naming the decisive requirement" in prompt
    # no physics fact, no caption (information independent of Tier 1)
    assert seg.auto_caption_en not in prompt
    assert seg.event_sequence_tokens not in prompt
    assert seg.params.robot_model not in prompt
    for marker in (
        "Physics events",
        "Scene entities",
        "Sensor statistics",
        "Caption (",
        "measured",
    ):
        assert marker not in prompt
    for entity in seg.mjcf_entities:
        assert entity not in prompt
    # the request that reaches the judge carries no facts and no caption either
    request = prepared.to_request()
    assert request.facts is None
    assert seg.auto_caption_en not in request.candidate_caption
    assert request.prompt == prompt
    assert len(request.frames) == 6
    assert ER_SYSTEM_INSTRUCTION == "Be precise. Reply with ONLY the JSON."
    assert prepared.system_instruction == ER_SYSTEM_INSTRUCTION


def test_er_vf_prompt_adds_the_v2s_facts_and_the_trust_rule(fx: Fixture) -> None:
    seg = fx.rendered[0]
    prepared = prepare_er_input(pairs_of([seg])[0], "er-vf", FakeMedia())
    assert isinstance(prepared, ERJudgeInput)
    prompt = prepared.prompt
    assert prompt is not None
    facts_text = render_segment(seg, PromptOptions())
    assert facts_text in prompt
    assert seg.event_sequence_tokens in prompt
    assert (
        "The facts are measured ground truth; if the frames and the facts disagree, "
        "trust the facts."
    ) in prompt
    # er-vf-v2 (ADR-0023 A-4): its own cap sentence, not the frames-only one of er-v
    assert (
        "Judge from the labelled frames and the facts of the segment. If the query states a "
        "requirement that neither the frames nor the facts confirm, grade at most 3."
    ) in prompt
    assert "Judge only from the labelled frames" not in prompt
    assert "at most 10 English words naming the decisive requirement" in prompt
    assert QUERY in prompt
    for grade, text in GRADE_ANCHORS:
        assert f"{grade} = {text}" in prompt
    # the facts come before the rubric
    assert prompt.index(facts_text) < prompt.index("0 = irrelevant")
    request = prepared.to_request()
    assert request.facts is not None
    assert request.candidate_caption == facts_text


def test_er_v_and_er_vf_prompts_differ_only_by_the_facts(fx: Fixture) -> None:
    seg = fx.rendered[1]
    media = FakeMedia()
    pv = prepare_er_input(pairs_of([seg])[0], "er-v", media)
    pf = prepare_er_input(pairs_of([seg])[0], "er-vf", media)
    assert isinstance(pv, ERJudgeInput) and isinstance(pf, ERJudgeInput)
    assert pv.prompt is not None and pf.prompt is not None
    assert len(pf.prompt) > len(pv.prompt)
    assert pv.frame_indices == pf.frame_indices


def test_japanese_query_is_verbatim(fx: Fixture) -> None:
    prepared = prepare_er_input(pairs_of([fx.rendered[0]], QUERY_JA)[0], "er-v", FakeMedia())
    assert isinstance(prepared, ERJudgeInput)
    assert prepared.prompt is not None and QUERY_JA in prepared.prompt


def test_render_er_prompt_contract() -> None:
    frames = ["F00 t=0.500s", "F01 t=1.000s"]
    p = render_er_prompt("er-v", QUERY, frames)
    assert "F00 t=0.500s" in p and "F01 t=1.000s" in p
    with pytest.raises(ValueError, match="facts"):
        render_er_prompt("er-v", QUERY, frames, "Segment: x")  # er-v never receives facts
    with pytest.raises(ValueError, match="facts"):
        render_er_prompt("er-vf", QUERY, frames)  # er-vf needs them
    with pytest.raises(ValueError, match="query"):
        render_er_prompt("er-v", "  ", frames)
    assert render_er_prompt("er-v", QUERY, frames) == render_er_prompt("er-v", QUERY, frames)


# er-vf was pinned at 8edf4af582dc2442 for the retired er-vf-v1; the pin was bumped consciously with
# the version (ADR-0023 Addendum 2026-12-19, A-4).
PINNED_PROMPTS = {"er-v": "afc0e92330a3e92e", "er-vf": "a8a9e694fd64ebdb"}
# sha256 of the er-v prompt text (same inputs as the pin test), computed from the file BEFORE the
# A-4 edit: er-v-v1 must stay byte-identical.
ER_V_V1_PROMPT_SHA256 = "afc0e92330a3e92e915119f658c301b74ee1e81b2fa90645482be209aeb55542"


def test_prompt_text_is_pinned() -> None:
    """A change of the prompt text without a version bump (ER rule) fails here."""
    frames = [f"F{j:02d} t={j * 0.5:.3f}s" for j in range(6)]
    got = {
        "er-v": hashlib.sha256(render_er_prompt("er-v", QUERY, frames).encode()).hexdigest()[:16],
        "er-vf": hashlib.sha256(
            render_er_prompt("er-vf", QUERY, frames, "Segment: facts").encode()
        ).hexdigest()[:16],
    }
    assert got == PINNED_PROMPTS


def test_er_v_v1_text_is_byte_identical_to_before_a4() -> None:
    frames = [f"F{j:02d} t={j * 0.5:.3f}s" for j in range(6)]
    text = render_er_prompt("er-v", QUERY, frames)
    assert hashlib.sha256(text.encode()).hexdigest() == ER_V_V1_PROMPT_SHA256
    assert ER_PROMPT_VERSIONS["er-v"] == "er-v-v1"


def test_er_vf_v2_keeps_facts_trust_rule_and_rationale_rule() -> None:
    frames = ["F00 t=0.500s", "F01 t=1.000s"]
    vf = render_er_prompt("er-vf", QUERY, frames, "Segment: facts")
    v = render_er_prompt("er-v", QUERY, frames)
    assert "Facts of the segment:\nSegment: facts" in vf
    assert "if the frames and the facts disagree, trust the facts." in vf
    rationale = "The rationale has at most 10 English words naming the decisive requirement."
    assert rationale in vf and rationale in v
    answer = 'Answer with strict JSON only: {"grade": <integer 0-4>, "rationale": "<at most 10'
    assert answer in vf and vf.rstrip().endswith("}")
    # the only differences to er-v: the facts block, the cap sentence, the trust rule
    vf_lines, v_lines = vf.split("\n"), v.split("\n")
    assert [x for x in v_lines if x not in vf_lines] == [
        "Judge only from the labelled frames. If the query states a requirement that the frames "
        "cannot confirm, grade at most 3."
    ]
    assert [x for x in vf_lines if x not in v_lines] == [
        "Facts of the segment:",
        "Segment: facts",
        "Judge from the labelled frames and the facts of the segment. If the query states a "
        "requirement that neither the frames nor the facts confirm, grade at most 3.",
        "The facts are measured ground truth; if the frames and the facts disagree, "
        "trust the facts.",
    ]


# ---------------------------------------------------------------- frames (D-1, invariant 2)
def test_six_labelled_frames_from_stored_timestamps(fx: Fixture) -> None:
    seg = fx.rendered[0]
    media = FakeMedia()
    prepared = prepare_er_input(pairs_of([seg])[0], "er-v", media)
    assert isinstance(prepared, ERJudgeInput)
    ts = stored_timestamps()
    assert media.opened == [(seg.episode_id, "third_person_cam")]
    assert prepared.frame_labels == tuple(f"F{j:02d}" for j in range(6))
    assert len(prepared.frame_times_sec) == 6 and len(prepared.frame_indices) == 6
    assert list(prepared.frame_times_sec) == sorted(prepared.frame_times_sec)
    assert np.isin(np.asarray(prepared.frame_times_sec), ts).all()  # stored values, exactly
    for i, t in zip(prepared.frame_indices, prepared.frame_times_sec, strict=True):
        assert t == ts[i]
        assert seg.start_sec <= t <= seg.end_sec
    # at least one stored time is not k / fps: the selection never does k / 30 arithmetic
    assert any(
        abs(t - i / 30.0) > 1e-6
        for i, t in zip(prepared.frame_indices, prepared.frame_times_sec, strict=True)
    )
    prompt = prepared.prompt
    assert prompt is not None
    for label, t in zip(prepared.frame_labels, prepared.frame_times_sec, strict=True):
        assert f"{label} t={t:.3f}s" in prompt
    # the decoded pixels are those of the selected stored indices, in order
    assert [int(f[0, 0, 0]) for f in prepared.frames] == [i % 251 for i in prepared.frame_indices]
    assert media.reads == [(seg.episode_id, prepared.frame_indices)]


def test_event_first_selection(fx: Fixture) -> None:
    seg = fx.rendered[0]
    ts = stored_timestamps()
    mid = 0.5 * (seg.start_sec + seg.end_sec)
    events = (seg.start_sec + 0.4, mid)
    pair = ERJudgePair(query_text=QUERY, segment=seg, event_times_sec=events)
    prepared = prepare_er_input(pair, "er-v", FakeMedia())
    assert isinstance(prepared, ERJudgeInput)
    for t_event in events:  # the nearest stored frame of every event is selected
        nearest = int(np.argmin(np.abs(ts - t_event)))
        assert nearest in prepared.frame_indices
    in_window = np.flatnonzero((ts >= seg.start_sec) & (ts <= seg.end_sec))
    assert prepared.frame_indices[0] == int(in_window[0])  # first and last frame of the window
    assert prepared.frame_indices[-1] == int(in_window[-1])
    assert len(set(prepared.frame_indices)) == 6


def test_short_window_returns_all_frames(fx: Fixture) -> None:
    seg = fx.rendered[0]
    ts = stored_timestamps()
    lo = int(np.searchsorted(ts, seg.start_sec))
    sparse = np.concatenate([ts[lo : lo + 4] + 0.0, ts[lo + 4 :] + 100.0])
    media = FakeMedia(ts=np.concatenate([ts[:lo], sparse]))
    prepared = prepare_er_input(pairs_of([seg])[0], "er-v", media)
    assert isinstance(prepared, ERJudgeInput)
    assert len(prepared.frames) == 4  # fewer stored frames than k: all of them, never padded


def test_end_to_end_over_a_real_lake_video(fx: Fixture, tmp_path: Path) -> None:
    """The lake reader (ffmpeg + persisted timestamps) feeds the judge; no fake media."""
    ep = "01KB3W4W0CT3JYJDKZ784Y1FS6"
    rng = np.random.default_rng(0)
    steps = 1500

    def rand(*shape: int) -> NDArray[np.float32]:
        return rng.standard_normal(shape).astype(np.float32)

    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    arrays = EpisodeArrays(
        time=np.arange(steps, dtype=np.float64) * 0.002, qpos=rand(steps, 2), qvel=rand(steps, 2),
        qacc=rand(steps, 2), ctrl=rand(steps, 1), act=rand(steps, 0), actuator_force=rand(steps, 1),
        sensordata=rand(steps, 3), canonical=rand(steps, 16), contact_summary=rand(steps, 8),
    )  # fmt: skip
    tel = str(paths.telemetry_zarr(ep))
    write_episode(tel, arrays, episode_id=ep)
    with open_telemetry(tel) as reader:
        time = np.array(reader.time)
    ts = time[np.round(np.arange(90) / 30.0 / 0.002).astype(np.int64)]  # stored times, not k / fps
    write_frame_timestamps(tel, "third_person_cam", ts, fps=30.0)
    with VideoWriter(str(paths.video(ep, "third_person_cam")), 320, 240, 30.0) as video:
        for k in range(90):
            video.write(np.full((240, 320, 3), (20 + (k * 17) % 200, 30, 40), dtype=np.uint8))
    seg = in_episode(fx.rendered[0], ep)  # window 0.5 s .. 2.5 s
    judge = FakeJudge()
    cache = cache_for(tmp_path, judge)
    pair = ERJudgePair(query_text=QUERY, segment=seg, event_times_sec=(1.07, 1.43))
    report = run_er_judge(
        [pair],
        judge,
        cache,
        media=LakeKeyframeMedia(paths),
        announce=None,
        clock=lambda: FIXED,
    )
    assert report.run.n_judged == 1 and judge.n_calls == 1
    (request,) = judge.requests
    assert len(request.frames) == 6 and request.frames[0].shape == (240, 320, 3)
    prompt = request.prompt or ""
    times = [float(t) for t in re.findall(r"F0\d t=([0-9.]+)s", prompt)]
    assert len(times) == 6 and all(seg.start_sec <= t <= seg.end_sec for t in times)
    assert np.isin(np.round(times, 3), np.round(ts, 3)).all()  # stored values, as printed
    assert any(abs(t - round(t * 30) / 30) > 1e-4 for t in times)  # not on the k / fps grid


# ------------------------------------------------------------------------------- skipped (D-8)
def in_episode(segment: SegmentDocument, episode_id: str) -> SegmentDocument:
    """The segment as if it belonged to another (synthetic) episode of the fake lake."""
    return segment.model_copy(update={"episode_id": episode_id})


def test_skip_reasons(fx: Fixture) -> None:
    base = fx.rendered[0]
    ok, no_stream, no_window, decode_err = (
        in_episode(base, f"01JDK3M9Q2R7T5V8X1ZB4C6D0{c}") for c in "ABCD"
    )
    media = FakeMedia(
        missing=frozenset({no_stream.episode_id}),
        broken=frozenset({decode_err.episode_id}),
        per_episode={no_window.episode_id: stored_timestamps(offset=500.0)},
    )
    assert isinstance(prepare_er_input(pairs_of([ok])[0], "er-v", media), ERJudgeInput)
    unrendered = fx.unrendered[0]
    assert prepare_er_input(pairs_of([unrendered])[0], "er-v", media) == ERSkip(
        key=(query_hash_of(QUERY), unrendered.segment_id), reason="not_rendered"
    )
    cases = [
        (no_stream, "not_rendered"),  # the lake has no third-person video for the episode
        (no_window, "no_frame_in_window"),
        (decode_err, "frame_decode_error"),
    ]
    for seg, reason in cases:
        out = prepare_er_input(pairs_of([seg])[0], "er-v", media)
        assert isinstance(out, ERSkip) and out.reason == reason, (seg.episode_id, out)
    # the stored resolution differs from the partition options (320 x 240): not graded
    out = prepare_er_input(pairs_of([base])[0], "er-v", FakeMedia(size=(480, 640)))
    assert isinstance(out, ERSkip) and out.reason == "frame_decode_error"
    # a dry run reads timestamps only: the same skip reasons that need no pixel are known
    dry = prepare_er_input(pairs_of([no_window])[0], "er-v", media, decode=False)
    assert isinstance(dry, ERSkip) and dry.reason == "no_frame_in_window"
    ok_dry = prepare_er_input(pairs_of([ok])[0], "er-v", media, decode=False)
    assert (
        isinstance(ok_dry, ERJudgeInput) and ok_dry.frames == () and len(ok_dry.frame_labels) == 6
    )


def test_frame_text_equals_er_frame_text(fx: Fixture) -> None:
    prepared = prepare_er_input(pairs_of([fx.rendered[0]])[0], "er-v", FakeMedia())
    assert isinstance(prepared, ERJudgeInput)
    for label, t, image in zip(
        prepared.frame_labels, prepared.frame_times_sec, prepared.frames, strict=True
    ):
        frame = ERFrame(image=image, t_sec=t, camera="third_person_cam", label=label)
        assert frame.text in (prepared.prompt or "")


def test_skipped_candidates_are_recorded_never_graded(fx: Fixture, tmp_path: Path) -> None:
    judge = FakeJudge()
    media = FakeMedia()
    cache = cache_for(tmp_path, judge)
    pairs = pairs_of([*fx.rendered[:3], *fx.unrendered[:2]])
    report = run(pairs, judge, cache, media)
    assert judge.n_calls == 3  # the unrendered candidates are never sent, never graded from text
    assert report.n_skipped == 2
    assert report.skipped == {"not_rendered": 2}
    assert len(cache.entries()) == 3
    rows = read_skipped(cache.partition_dir)
    assert {(r.query_hash, r.segment_id, r.reason) for r in rows} == {
        (query_hash_of(QUERY), s.segment_id, "not_rendered") for s in fx.unrendered[:2]
    }
    raw = (cache.partition_dir / "skipped.jsonl").read_text().splitlines()
    assert all(set(json.loads(line)) == {"query_hash", "segment_id", "reason"} for line in raw)
    judged_ids = {sid for (_, sid) in cache.entries()}
    assert not judged_ids & {s.segment_id for s in fx.unrendered}
    manifest = json.loads((cache.partition_dir / "manifest.json").read_text())
    assert manifest["counts"]["skipped"] == {"not_rendered": 2}
    assert manifest["counts"]["graded"] == 3
    assert manifest["counts"]["skipped_total"] == 2


def test_skipped_log_is_idempotent_and_drops_pairs_that_get_graded(
    fx: Fixture, tmp_path: Path
) -> None:
    judge = FakeJudge()
    cache = cache_for(tmp_path, judge)
    seg = fx.rendered[0]
    pairs = pairs_of([seg, fx.unrendered[0]])
    broken = FakeMedia(broken=frozenset({seg.episode_id}))
    r1 = run(pairs, judge, cache, broken)
    assert r1.skipped == {"frame_decode_error": 1, "not_rendered": 1}
    run(pairs, judge, cache, broken)
    assert len(read_skipped(cache.partition_dir)) == 2  # no duplicates
    # the decode problem is fixed: the pair is graded and leaves the skipped log
    r3 = run(pairs, judge, cache, FakeMedia())
    assert r3.run.n_judged == 1
    assert [(r.segment_id, r.reason) for r in read_skipped(cache.partition_dir)] == [
        (fx.unrendered[0].segment_id, "not_rendered")
    ]


# ----------------------------------------------------------------------------- runner behaviour
def test_resume_never_calls_the_judge_or_decodes_for_cached_pairs(
    fx: Fixture, tmp_path: Path
) -> None:
    judge = FakeJudge()
    media = FakeMedia()
    cache = cache_for(tmp_path, judge)
    pairs = pairs_of(fx.rendered[:5])
    first = run(pairs, judge, cache, media)
    assert first.run.n_judged == 5 and judge.n_calls == 5
    n_reads = len(media.reads)
    again = run(pairs, judge, cache_for(tmp_path, judge), media)
    assert judge.n_calls == 5  # zero new provider calls
    assert len(media.reads) == n_reads  # and zero new decodes
    assert again.run.n_judged == 0 and again.n_cached == 5
    grades = {k: j.grade for k, j in cache.entries().items()}
    assert grades == {k: j.grade for k, j in reopen(tmp_path, judge).entries().items()}


def test_interrupted_run_resumes_with_the_remainder(fx: Fixture, tmp_path: Path) -> None:
    judge = FakeJudge()
    media = FakeMedia()
    cache = cache_for(tmp_path, judge)
    pairs = pairs_of(fx.rendered[:6])
    cut = run(pairs, judge, cache, media, config=ERJudgeConfig(max_calls=2))
    assert cut.run.stopped_reason == "max_calls" and judge.n_calls == 2
    done = run(pairs, judge, cache_for(tmp_path, judge), media)
    assert done.run.stopped_reason == "completed" and judge.n_calls == 6
    assert len(reopen(tmp_path, judge).entries()) == 6


def test_image_tokens_follow_the_provider_token_config() -> None:
    cfg = load_token_config()
    assert er_image_tokens(320, 240) == cfg.image_tokens(height=240, width=320) == 1075
    custom = TokenConfig(small_tokens=500, tile_tokens=500)
    assert er_image_tokens(320, 240, custom) == 500
    # above the small side limit the provider's crop-tile rule applies
    assert er_image_tokens(640, 480, custom) == custom.image_tokens(height=480, width=640)


def test_duplicate_pairs_are_judged_once(fx: Fixture, tmp_path: Path) -> None:
    judge = FakeJudge()
    pairs = pairs_of([fx.rendered[0], fx.rendered[0]])
    run(pairs, judge, cache_for(tmp_path, judge), FakeMedia())
    assert judge.n_calls == 1


def test_dry_run_makes_no_provider_call_and_writes_nothing(fx: Fixture, tmp_path: Path) -> None:
    judge = FakeJudge()
    media = FakeMedia()
    cache = cache_for(tmp_path, judge)
    pairs = pairs_of([*fx.rendered[:4], fx.unrendered[0]])
    report = run(pairs, judge, cache, media, dry_run=True)
    assert judge.n_calls == 0
    assert report.run.stopped_reason == "dry_run"
    est = report.estimate
    assert est is not None
    assert est.n_calls == 4 and est.n_pairs == 4
    # six 320 x 240 images per call at the measured 1075 tokens each (TokenConfig, 2026-12-20)
    assert est.est_input_tokens > 4 * 6 * load_token_config().small_tokens
    assert est.est_input_tokens > 4 * 6 * 1075
    assert est.est_output_tokens > 0
    assert report.n_skipped == 1  # the unrendered candidate is already known to be skipped
    assert not media.reads  # no pixel is decoded
    assert not cache.partition_dir.exists()  # no judgments, no skipped.jsonl, no manifest
    # after a real run the dry run counts only the pairs that still need a call
    run(pairs[:2], judge, cache, media)
    n = judge.n_calls
    again = run(pairs, judge, cache_for(tmp_path, judge), media, dry_run=True)
    assert again.estimate is not None and again.estimate.n_calls == 2
    assert again.n_cached == 2
    assert judge.n_calls == n


def test_failed_pairs_are_recorded_not_graded(fx: Fixture, tmp_path: Path) -> None:
    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        del request, call_no
        raise StructuredOutputError("model said prose", attempts=1)

    judge = FakeJudge(behaviour=behaviour)
    cache = cache_for(tmp_path, judge)
    report = run(pairs_of(fx.rendered[:3]), judge, cache, FakeMedia())
    assert report.run.n_failed == 3 and report.run.n_judged == 0
    assert all(j.status == "failed" and j.grade is None for j in cache.entries().values())
    assert all("invalid_output" in (j.error or "") for j in cache.entries().values())
    qrels = Tier2Qrels.from_cache(cache)
    assert qrels.n_graded == 0 and qrels.n_failed == 3  # never a fabricated grade
    manifest = json.loads((cache.partition_dir / "manifest.json").read_text())
    assert manifest["counts"]["failed"] == {"invalid_output": 3}


def test_provider_error_classes_are_recorded(fx: Fixture, tmp_path: Path) -> None:
    class RateLimited(ProviderError):
        error_class: ClassVar[str] = "rate_limited"

    class Incomplete(ProviderError):  # billed, hit the cap: failed, not a run stop
        error_class: ClassVar[str] = "incomplete"

    errors: list[Exception] = [RateLimited("429"), Incomplete("cap"), GeminiTransientError("503")]

    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        del request
        raise errors[call_no - 1]

    judge = FakeJudge(behaviour=behaviour)
    cache = cache_for(tmp_path, judge)
    run(pairs_of(fx.rendered[:3]), judge, cache, FakeMedia())
    got = sorted(j.error or "" for j in cache.entries().values())
    assert any("rate_limited" in e for e in got)
    assert any("incomplete" in e for e in got)
    assert all(j.grade is None for j in cache.entries().values())
    manifest = json.loads((cache.partition_dir / "manifest.json").read_text())
    assert manifest["counts"]["failed"]["rate_limited"] == 1
    assert manifest["counts"]["failed"]["incomplete"] == 1
    assert manifest["counts"]["failed"]["transient"] == 1


def test_retry_failed_reruns_only_failed_pairs(fx: Fixture, tmp_path: Path) -> None:
    state = {"fail": True}

    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        del call_no
        if state["fail"]:
            raise StructuredOutputError("bad", attempts=1)
        return JudgeVerdict(grade=2, rationale="partly matches")

    judge = FakeJudge(behaviour=behaviour)
    media = FakeMedia()
    cache = cache_for(tmp_path, judge)
    pairs = pairs_of(fx.rendered[:3])
    run(pairs, judge, cache, media)
    assert judge.n_calls == 3
    run(pairs, judge, cache_for(tmp_path, judge), media, config=ERJudgeConfig(retry_failed=False))
    assert judge.n_calls == 3  # failed entries are kept as they are
    state["fail"] = False
    r = run(pairs, judge, cache_for(tmp_path, judge), media)
    assert judge.n_calls == 6 and r.run.n_judged == 3
    assert {j.grade for j in reopen(tmp_path, judge).entries().values()} == {2}


def test_rationale_over_ten_words_is_rejected(fx: Fixture, tmp_path: Path) -> None:
    long = "one two three four five six seven eight nine ten eleven"
    ten = "one two three four five six seven eight nine ten"
    answers = {0: long, 1: ten}

    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        del request
        return JudgeVerdict(grade=3, rationale=answers[call_no - 1])

    judge = FakeJudge(behaviour=behaviour)
    cache = cache_for(tmp_path, judge)
    run(pairs_of(fx.rendered[:2]), judge, cache, FakeMedia())
    by_seg = cache.entries()
    statuses = sorted(j.status for j in by_seg.values())
    assert statuses == ["failed", "ok"]
    failed = next(j for j in by_seg.values() if j.status == "failed")
    assert failed.grade is None and "invalid_output" in (failed.error or "")
    ok = next(j for j in by_seg.values() if j.status == "ok")
    assert ok.rationale == ten


def test_abort_errors_propagate_and_keep_written_judgments(fx: Fixture, tmp_path: Path) -> None:
    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        del request
        if call_no == 3:
            raise BudgetExceededError("cap")
        return JudgeVerdict(grade=1, rationale="ok")

    judge = FakeJudge(behaviour=behaviour)
    cache = cache_for(tmp_path, judge)
    with pytest.raises(BudgetExceededError):
        run(pairs_of(fx.rendered[:5]), judge, cache, FakeMedia())
    assert len(reopen(tmp_path, judge).entries()) == 2
    assert (
        cache.partition_dir / "manifest.json"
    ).is_file()  # the manifest reflects the partial run

    def not_allowed(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        raise ApiNotAllowedError("no")

    judge2 = FakeJudge(behaviour=not_allowed, model="other")
    with pytest.raises(ApiNotAllowedError):
        run(pairs_of(fx.rendered[:2]), judge2, cache_for(tmp_path, judge2), FakeMedia())


def test_run_stopping_provider_errors_abort_instead_of_failing_pairs(
    fx: Fixture, tmp_path: Path
) -> None:
    class AuthError(ProviderError):
        stops_run: ClassVar[bool] = True

    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        raise AuthError("401 restrict the API key in AI Studio")

    judge = FakeJudge(behaviour=behaviour)
    cache = cache_for(tmp_path, judge)
    with pytest.raises(ERJudgeRunStoppedError, match="401"):
        run(pairs_of(fx.rendered[:3]), judge, cache, FakeMedia())
    assert judge.n_calls == 1  # not one failed entry per pair
    assert len(reopen(tmp_path, judge).entries()) == 0


@pytest.mark.parametrize(
    "error",
    [
        ProviderUnavailableError("the API ledger is not usable"),
        ProviderUnavailableError("GEMINI_API_KEY is not set"),
        GeminiAuthError("401"),
        ProviderError("an unclassified failure"),
    ],
    ids=["ledger", "missing-key", "auth", "unclassified"],
)
def test_every_run_must_stop_error_stops_the_run_and_persists_nothing(
    fx: Fixture, tmp_path: Path, error: ProviderError
) -> None:
    """ADR-0023 D-6: the judge stops exactly where bench and audit stop (``run_must_stop``)."""
    assert run_must_stop(error)

    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        raise error

    judge = FakeJudge(behaviour=behaviour)
    cache = cache_for(tmp_path, judge)
    pairs = pairs_of(fx.rendered[:3])
    with pytest.raises(ERJudgeRunStoppedError):
        run(pairs, judge, cache, FakeMedia())
    assert judge.n_calls == 1  # no failed row, no further attempt
    assert len(reopen(tmp_path, judge).entries()) == 0
    manifest = json.loads((cache.partition_dir / "manifest.json").read_text())
    assert manifest["counts"]["failed"] == {}


def test_a_stopped_run_leaves_the_partition_resumable(fx: Fixture, tmp_path: Path) -> None:
    def broken(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        if call_no == 3:
            raise ProviderUnavailableError("the API ledger is not usable")
        return JudgeVerdict(grade=2, rationale="partly matches")

    judge = FakeJudge(behaviour=broken)
    pairs = pairs_of(fx.rendered[:5])
    media = FakeMedia()
    with pytest.raises(ERJudgeRunStoppedError):
        run(pairs, judge, cache_for(tmp_path, judge), media)
    kept = reopen(tmp_path, judge).entries()
    assert len(kept) == 2 and all(j.status == "ok" for j in kept.values())

    def fixed(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        return JudgeVerdict(grade=2, rationale="partly matches")

    judge2 = FakeJudge(behaviour=fixed)
    report = run(pairs, judge2, cache_for(tmp_path, judge2), media)
    assert report.n_cached == 2 and judge2.n_calls == 3 and report.run.n_judged == 3
    assert all(j.status == "ok" for j in reopen(tmp_path, judge2).entries().values())


def test_retry_class_errors_still_fail_the_pair_and_the_consecutive_abort_works(
    fx: Fixture, tmp_path: Path
) -> None:
    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        raise GeminiTransientError("503 after the last attempt")

    assert not run_must_stop(GeminiTransientError("x"))
    judge = FakeJudge(behaviour=behaviour)
    cache = cache_for(tmp_path, judge)
    with pytest.raises(JudgeRunAbortedError) as info:
        run(
            pairs_of(fx.rendered[:5]),
            judge,
            cache,
            FakeMedia(),
            config=ERJudgeConfig(abort_after_consecutive_failures=2),
        )
    assert info.value.report.n_failed == 2 and judge.n_calls == 2
    rows = reopen(tmp_path, judge).entries().values()
    assert len(rows) == 2
    assert all(j.status == "failed" and "transient" in (j.error or "") for j in rows)


def test_judge_receives_the_er_request_without_a_grade_from_text(
    fx: Fixture, tmp_path: Path
) -> None:
    seen: list[JudgeRequest] = []

    def behaviour(request: JudgeRequest, call_no: int) -> JudgeVerdict:
        seen.append(request)
        return JudgeVerdict(grade=call_no % 5, rationale="requirement matches")

    judge = FakeJudge(behaviour=behaviour)
    run(pairs_of(fx.rendered[:2]), judge, cache_for(tmp_path, judge, "er-vf"), FakeMedia())
    assert all(len(r.frames) == 6 and r.prompt for r in seen)
    assert all(r.frames[0].shape == (240, 320, 3) for r in seen)


# --------------------------------------------------------------------- MockERJudge: oracle / noise
def test_mock_er_judge_end_to_end_with_oracle(fx: Fixture, tmp_path: Path) -> None:
    def oracle(request: object, schema: type[BaseModel]) -> BaseModel:
        return Loose(grade=3, rationale="gripper slip visible")

    judge = MockERJudge(oracle)
    cache = cache_for(tmp_path, judge)
    report = run(pairs_of(fx.rendered[:5]), judge, cache, FakeMedia())
    assert judge.call_count == 5 and report.run.n_judged == 5
    qrels = Tier2Qrels.from_cache(cache)
    assert set(qrels.grades.values()) == {3}
    # the mock builds its own ER request from the frames the runner passed (six labelled frames)
    assert judge.calls_by_schema == {"ERJudgeAnswer": 5}


def test_mock_er_judge_noise_and_invalid_answers(fx: Fixture, tmp_path: Path) -> None:
    def oracle(request: object, schema: type[BaseModel]) -> BaseModel:
        return Loose(grade=2, rationale="partly matches")

    clean = MockERJudge(oracle)
    noisy = MockERJudge(oracle, noise=NoiseSpec(flip_prob=1.0, seed=3))
    pairs = pairs_of(fx.rendered[:6])
    c_clean = cache_for(tmp_path / "a", clean)
    c_noisy = cache_for(tmp_path / "b", noisy)
    run(pairs, clean, c_clean, FakeMedia())
    run(pairs, noisy, c_noisy, FakeMedia())
    assert {j.grade for j in c_clean.entries().values()} == {2}
    assert all(j.grade != 2 for j in c_noisy.entries().values())  # flip replaces by another grade
    failing = MockERJudge(oracle, noise=NoiseSpec(fail_prob=1.0))
    c_fail = cache_for(tmp_path / "c", failing)
    r = run(
        pairs,
        failing,
        c_fail,
        FakeMedia(),
        config=ERJudgeConfig(abort_after_consecutive_failures=99),
    )
    assert r.run.n_failed == 6 and r.run.n_judged == 0
    assert all(j.grade is None for j in c_fail.entries().values())
    long = MockERJudge(lambda r, s: Loose(grade=1, rationale=" ".join(["w"] * 11)))
    c_long = cache_for(tmp_path / "d", long)
    run(pairs[:2], long, c_long, FakeMedia())
    assert all(j.status == "failed" for j in c_long.entries().values())


# ------------------------------------------------------------------------------ manifest / qrels
def test_partition_manifest_has_hashes_identity_and_is_deterministic(
    fx: Fixture, tmp_path: Path
) -> None:
    judge = FakeJudge()
    cache = cache_for(tmp_path, judge)
    pairs = pairs_of([*fx.rendered[:3], fx.unrendered[0]])
    run(pairs, judge, cache, FakeMedia())
    path = cache.partition_dir / "manifest.json"
    first = path.read_bytes()
    manifest = json.loads(first)
    assert manifest["partition_id"] == cache.identity.partition_name()
    assert manifest["variant"] == "er-v"
    assert manifest["identity"]["prompt_version"] == "er-v-v1"
    assert manifest["er_partition"]["partition_id"].split("__")[1] == "er-v-v1"
    for name in ("judgments.jsonl", "skipped.jsonl"):
        assert (
            manifest["files"][name]
            == hashlib.sha256((cache.partition_dir / name).read_bytes()).hexdigest()
        )
    run(pairs, judge, cache_for(tmp_path, judge), FakeMedia())  # no new work
    assert path.read_bytes() == first  # byte-identical: no timestamp, no path
    assert str(tmp_path) not in first.decode()


def build_two_partitions(
    fx: Fixture, tmp_path: Path
) -> tuple[JudgmentCache, JudgmentCache, list[ERJudgePair]]:
    judge = FakeJudge()
    pairs = pairs_of(fx.rendered[:4])
    a = cache_for(tmp_path, judge, "er-v")
    b = cache_for(tmp_path, judge, "er-vf")
    run(pairs, judge, a, FakeMedia())
    run(pairs, judge, b, FakeMedia())
    return a, b, pairs


def test_partitions_never_mix_on_disk(fx: Fixture, tmp_path: Path) -> None:
    a, b, _ = build_two_partitions(fx, tmp_path)
    assert a.partition_dir != b.partition_dir
    assert {j.prompt_version for j in a.entries().values()} == {"er-v-v1"}
    assert {j.prompt_version for j in b.entries().values()} == {"er-vf-v2"}
    with pytest.raises(ValueError, match="does not belong"):
        a.append(list(b.entries().values()))  # the cache itself refuses foreign judgments


def test_qrels_view_over_one_partition(fx: Fixture, tmp_path: Path) -> None:
    a, _, pairs = build_two_partitions(fx, tmp_path)
    root = tmp_path / "qrels"
    view_dir = write_er_qrels_view(a, root, "er-v-overlap-4")
    assert view_dir == root / "er-v-overlap-4"
    manifest = json.loads((view_dir / "manifest.json").read_text())
    assert manifest["partition_id"] == a.identity.partition_name()
    assert (
        manifest["files"]["qrels.jsonl"]
        == hashlib.sha256((view_dir / "qrels.jsonl").read_bytes()).hexdigest()
    )
    assert manifest["identity"]["prompt_version"] == "er-v-v1"
    assert manifest["n_graded"] == 4
    view = load_er_qrels_view(view_dir)
    assert view.qrels.grades == Tier2Qrels.from_cache(a).grades
    assert view.qrels.identity == a.identity
    assert [p.name for p in view_dir.iterdir() if p.name.startswith(".")] == []
    # read-only: a view is never rewritten
    with pytest.raises(ERJudgeError, match="exists"):
        write_er_qrels_view(a, root, "er-v-overlap-4")
    # restricted to a pair set
    sub = write_er_qrels_view(
        a,
        root,
        "er-v-subset-2",
        pairs=[(query_hash_of(QUERY), p.segment.segment_id) for p in pairs[:2]],
    )
    assert load_er_qrels_view(sub).qrels.n_graded == 2


def test_qrels_view_refuses_mixed_partitions(fx: Fixture, tmp_path: Path) -> None:
    a, b, _ = build_two_partitions(fx, tmp_path)
    root = tmp_path / "qrels"
    with pytest.raises(ERPartitionMixedError):
        write_er_qrels_view([a, b], root, "er-v-mixed-8")
    assert not (root / "er-v-mixed-8").exists()
    qa, qb = Tier2Qrels.from_cache(a), Tier2Qrels.from_cache(b)
    with pytest.raises(ERPartitionMixedError):
        combine_qrels(qa, qb)
    assert combine_qrels(qa, qa).grades == qa.grades


def test_qrels_view_refuses_foreign_names_and_partitions(fx: Fixture, tmp_path: Path) -> None:
    a, _, _ = build_two_partitions(fx, tmp_path)
    root = tmp_path / "qrels"
    for name in ("v3", "v6", "er-x-set-1", "../er-v-set-1", "er-vf-set-4"):
        with pytest.raises(ERJudgeError):
            write_er_qrels_view(a, root, name)  # existing views are never touched; variant matches
    seven_b = JudgmentCache(
        tmp_path / "tier2",
        JudgeIdentity(
            provider="mlx_local",
            model="m",
            revision="r",
            prompt_version="tier2-judge-v2s",
            options_hash="aff82cd2",
        ),
    )
    with pytest.raises(ERJudgeError, match="not an ER judge partition"):
        write_er_qrels_view(seven_b, root, "er-v-set-1")


def test_tampered_view_is_refused(fx: Fixture, tmp_path: Path) -> None:
    a, b, _ = build_two_partitions(fx, tmp_path)
    root = tmp_path / "qrels"
    view_dir = write_er_qrels_view(a, root, "er-v-set-4")
    other = write_er_qrels_view(b, root, "er-vf-set-4")
    # a qrels file of another partition under this manifest: mixed partitions
    (view_dir / "qrels.jsonl").write_bytes((other / "qrels.jsonl").read_bytes())
    manifest = json.loads((view_dir / "manifest.json").read_text())
    manifest["files"]["qrels.jsonl"] = hashlib.sha256(
        (view_dir / "qrels.jsonl").read_bytes()
    ).hexdigest()
    (view_dir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ERPartitionMixedError):
        load_er_qrels_view(view_dir)
    # a changed file without a new manifest hash
    other_dir = write_er_qrels_view(a, root, "er-v-set-5")
    with (other_dir / "qrels.jsonl").open("ab") as fh:
        fh.write(b"\n")
    with pytest.raises(ERJudgeError, match="sha256"):
        load_er_qrels_view(other_dir)


def test_existing_tier2_views_are_untouched(fx: Fixture, tmp_path: Path) -> None:
    root = tmp_path / "qrels"
    v3 = root / "v3"
    v3.mkdir(parents=True)
    (v3 / "qrels.jsonl").write_text("seven-b\n")
    before = (v3 / "qrels.jsonl").read_bytes()
    a, _, _ = build_two_partitions(fx, tmp_path)
    write_er_qrels_view(a, root, "er-v-set-4")
    assert (v3 / "qrels.jsonl").read_bytes() == before
    assert sorted(p.name for p in root.iterdir()) == ["er-v-set-4", "v3"]
