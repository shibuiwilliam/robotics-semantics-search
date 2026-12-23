"""ER-Sim-Bench request builders (ADR-0023 D-1, A-1, A-3): frame rules, requests, counterfactuals.

Everything runs on fake episodes (irregular stored time, tiny arrays, no lake, no MuJoCo, no
provider). The guard test at the end compares ``prompts.yaml`` and ``bench.yaml`` with the audit
configuration, because the audit shares the bench partition only when they are equal.
"""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import ValidationError

from robosearch.pipeline._er.requests import (
    PROMPT_IDS,
    BenchEpisode,
    BenchRequest,
    CounterfactualPair,
    EpisodeRequestBuilder,
    Family,
    FamilyRow,
    KeyframeConfig,
    PromptSet,
    RequestError,
    RequestOptions,
    T0Frame,
    build_counterfactual_request,
    choose_counterfactual_pairs,
    families_from_rows,
    kf2fps_indices,
    load_prompt_set,
    nearest_indices,
    progress_cut_counts,
    spatial_indices,
)
from robosearch.pipeline.er_audit import build_temporal_request, load_audit_config
from robosearch.pipeline.er_audit import kf2fps_indices as audit_kf2fps_indices
from robosearch.pipeline.er_bench import (
    bench_partition,
    load_bench_config,
    request_options,
)
from robosearch.providers.base import ProviderInfo
from robosearch.schemas.er import ER_ANSWER_MODELS, ERFrameRef
from robosearch.settings import Tier

pytestmark = pytest.mark.unit

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]
REPO = Path(__file__).resolve().parents[3]
ATOL = 1e-9


# ===================================================================================== fakes
def stored_axis(n: int = 300, *, seed: int = 5, dt: float = 1 / 30) -> F64:
    """Irregular, strictly increasing stored times from 0 (``t[i] != i * dt``)."""
    rng = np.random.default_rng(seed)
    steps = dt * rng.uniform(0.97, 1.03, size=n - 1)
    return np.concatenate([[0.0], np.cumsum(steps)])


@dataclass
class FakeEpisode:
    """A :class:`BenchEpisode` over synthetic arrays; every decoded frame is tagged by index."""

    episode_id: str = "01KB3W4W0KHD0FKY7GT3Q1EV48"
    task_type: str = "bin_place"
    target_shape: str = "cylinder"
    contact_start_sec: float | None = 2.0
    earliest_event_sec: float | None = 2.0
    ts: F64 | None = None
    wrist_ts: F64 | None = None
    visible: int = 3
    contact: bool = True
    video: bytes = b"mp4-bytes"
    closed: bool = False

    def __post_init__(self) -> None:
        if self.ts is None:
            self.ts = stored_axis()

    def timestamps_sec(self, camera: str) -> F64 | None:
        return self.wrist_ts if camera == "wrist_cam" else self.ts

    def read_frames(self, camera: str, indices: Sequence[int], size: tuple[int, int]) -> U8:
        width, height = size
        out = np.zeros((len(indices), height, width, 3), dtype=np.uint8)
        for k, i in enumerate(indices):
            out[k, 0, 0, 0] = i % 251
            out[k, 0, 0, 1] = 7 if camera == "wrist_cam" else 3
        return out

    def visible_object_count(self, index: int) -> int:
        return self.visible

    def contact_in_image(self, index: int) -> bool:
        return self.contact

    def read_video(self, camera: str) -> bytes:
        return self.video

    def close(self) -> None:
        self.closed = True


def _as_protocol(ep: FakeEpisode) -> BenchEpisode:
    return ep  # type checks the structural conformance (pyright)


@pytest.fixture(scope="module")
def prompts() -> PromptSet:
    return load_prompt_set()


@pytest.fixture(scope="module")
def keyframes() -> KeyframeConfig:
    return load_bench_config().keyframes


def options(**kw: Any) -> RequestOptions:
    base: dict[str, Any] = {
        "thinking_level": "low",
        "cap_set": "low",
        "resolution": (320, 240),
        "views": ("third_person_cam",),
        "tools": (),
    }
    base.update(kw)
    return RequestOptions(**base)


def build(
    ep: FakeEpisode,
    prompts: PromptSet,
    keyframes: KeyframeConfig,
    opts: RequestOptions | None = None,
    *,
    only: Callable[[str], bool] | None = None,
    repeats: Sequence[int] = (1,),
) -> list[BenchRequest]:
    return EpisodeRequestBuilder(
        _as_protocol(ep),
        prompts,
        keyframes,
        opts or options(),
        atol_sec=ATOL,
        only=only,
        repeats=repeats,
    ).build()


# ============================================================================== the prompt set
def test_prompt_set_follows_the_adr_caps_and_models(prompts: PromptSet) -> None:
    assert prompts.prompt_version == "erb-v1"
    assert set(prompts.prompts) == set(PROMPT_IDS)
    low = prompts.caps("low")
    assert low == {
        "erb-point-named-v1": 1024,
        "erb-contact-v1": 1024,
        "erb-progress-v1": 1024,
        "erb-mp4-v1": 1024,
        "erb-cf-v1": 1024,
        "erb-point-all-v1": 2048,
        "erb-boxes-v1": 2048,
        "erb-count-v1": 2048,
        "erb-temporal-v1": 2048,
        "erb-traj-v1": 3072,
    }
    assert set(prompts.caps("high").values()) == {8192}
    for pid in PROMPT_IDS:
        assert prompts.answer_schema(pid) is ER_ANSWER_MODELS[prompts.spec(pid).answer_model]
    # every item kind of the scorer is a prompt id of the set (the scorer reads scoring.yaml)
    scoring = yaml.safe_load((REPO / "configs/pipeline/er/scoring.yaml").read_text("utf-8"))
    assert set(scoring["items"]) == set(PROMPT_IDS)
    assert len(prompts.digest()) == 64 and prompts.digest() == load_prompt_set().digest()


def test_prompt_set_rejects_unknown_keys_and_missing_prompts(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO / "configs/pipeline/er/prompts.yaml").read_text("utf-8"))
    bad = dict(raw, typo=1)
    (tmp_path / "a.yaml").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_prompt_set(tmp_path / "a.yaml")
    short = dict(raw, prompts={k: v for k, v in raw["prompts"].items() if k != "erb-cf-v1"})
    (tmp_path / "b.yaml").write_text(json.dumps(short), encoding="utf-8")
    with pytest.raises(ValidationError, match="prompts must be exactly"):
        load_prompt_set(tmp_path / "b.yaml")
    low = json.loads(json.dumps(raw))
    low["prompts"]["erb-cf-v1"]["cap_high"] = 10
    (tmp_path / "c.yaml").write_text(json.dumps(low), encoding="utf-8")
    with pytest.raises(ValidationError, match="cap_high"):
        load_prompt_set(tmp_path / "c.yaml")


# ================================================================================ frame rules
@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_kf2fps_indices_equal_the_audit_implementation(seed: int) -> None:
    ts = stored_axis(250 + 17 * seed, seed=seed)
    assert kf2fps_indices(ts, 2.0) == audit_kf2fps_indices(ts, 2.0)


def test_audit_kf2fps_translates_the_shared_error_type() -> None:
    """The audit has no copy of the rule: it wraps the shared one and raises AuditError."""
    from robosearch.pipeline.er_audit import AuditError

    with pytest.raises(AuditError, match="strictly increasing"):
        audit_kf2fps_indices(np.array([0.0, 0.5, 0.5]), 2.0)
    with pytest.raises(AuditError, match="exceed"):
        audit_kf2fps_indices(np.arange(0.0, 60.0, 0.1), 2.0, max_frames=50)


def test_kf2fps_uses_stored_values_ties_to_the_lowest_and_rejects_bad_axes() -> None:
    ts = np.array([0.0, 0.25, 0.75, 1.0, 1.5])  # tau = 0, 0.5, 1.0, 1.5: 0.5 is a tie of 0.25/0.75
    idx = kf2fps_indices(ts, 2.0)
    assert idx == (0, 1, 3, 4)  # the tie goes to the lowest index
    assert bool(np.isin(ts[list(idx)], ts).all())
    with pytest.raises(RequestError, match="strictly increasing"):
        kf2fps_indices(np.array([0.0, 0.5, 0.5]), 2.0)
    with pytest.raises(RequestError, match="non-empty"):
        kf2fps_indices(np.array([]), 2.0)
    with pytest.raises(RequestError, match="exceed"):
        kf2fps_indices(np.arange(0.0, 60.0, 0.1), 2.0, max_frames=50)
    with pytest.raises(RequestError, match="rate_hz"):
        kf2fps_indices(ts, 0.0)


def test_nearest_indices_is_vectorised_and_clamps() -> None:
    ts = np.array([0.0, 1.0, 2.0])
    assert nearest_indices(ts, np.array([-5.0, 0.4, 0.6, 9.0])) == (0, 0, 1, 2)


def test_progress_cuts_match_the_adr_formula() -> None:
    assert progress_cut_counts(21) == (7, 14, 21)  # ceil(c * J / 3)
    assert progress_cut_counts(20) == (7, 14, 20)
    assert progress_cut_counts(1) == (1, 1, 1)
    with pytest.raises(RequestError):
        progress_cut_counts(0)


# --------------------------------------------------------------------------- K0 / K1 / K2 (A-1)
def test_k1_is_the_first_frame_at_or_after_the_contact_start_not_the_nearest() -> None:
    ts = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    sf = spatial_indices(ts, contact_start_sec=1.9, earliest_event_sec=1.9, atol_sec=ATOL)
    assert (sf.k0, sf.k1, sf.k2) == (0, 2, 4)  # nearest would be index 2 as well ...
    sf = spatial_indices(ts, contact_start_sec=1.1, earliest_event_sec=1.1, atol_sec=ATOL)
    assert sf.k1 == 2  # ... but here the nearest frame (index 1, 1.0 s) is BEFORE the touch
    assert nearest_indices(ts, np.array([1.1]))[0] == 1
    assert float(ts[sf.k1]) >= 1.1 - ATOL and sf.k1_source == "contact_start"


def test_k1_exact_event_time_and_tolerance_and_stored_value() -> None:
    ts = stored_axis()
    t_cs = float(ts[40])
    sf = spatial_indices(ts, contact_start_sec=t_cs, earliest_event_sec=0.0, atol_sec=ATOL)
    assert sf.k1 == 40  # an event exactly on a frame picks that frame
    sf = spatial_indices(ts, contact_start_sec=t_cs + 5e-10, earliest_event_sec=None, atol_sec=ATOL)
    assert sf.k1 == 40  # inside the tolerance
    sf = spatial_indices(ts, contact_start_sec=t_cs + 1e-6, earliest_event_sec=None, atol_sec=ATOL)
    assert sf.k1 == 41
    for t in (0.0, 1.234, 5.5, float(ts[-1])):
        k1 = spatial_indices(ts, contact_start_sec=t, earliest_event_sec=None, atol_sec=ATOL).k1
        assert float(ts[k1]) >= t - ATOL
        assert bool(np.isin(ts[k1], ts))


def test_k1_fallback_a_earliest_event_of_any_type() -> None:
    ts = np.array([0.0, 1.0, 2.0, 3.0])
    sf = spatial_indices(ts, contact_start_sec=None, earliest_event_sec=1.5, atol_sec=ATOL)
    assert sf.k1 == 2 and sf.k1_source == "earliest_event"


def test_k1_fallback_b_event_after_the_last_frame_is_the_last_frame() -> None:
    ts = np.array([0.0, 1.0, 2.0, 3.0])
    sf = spatial_indices(ts, contact_start_sec=9.0, earliest_event_sec=9.0, atol_sec=ATOL)
    assert sf.k1 == 3 == sf.k2 and sf.k1_source == "after_last_frame"  # K1 may equal K2


def test_k1_fallback_c_no_event_is_the_frame_nearest_to_the_middle() -> None:
    ts = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])  # middle 2.5: a tie of 2.0 and 3.0 -> lowest
    sf = spatial_indices(ts, contact_start_sec=None, earliest_event_sec=None, atol_sec=ATOL)
    assert sf.k1 == 2 and sf.k1_source == "mid_episode"
    one = spatial_indices(np.array([0.5]), contact_start_sec=None, earliest_event_sec=None)
    assert (one.k0, one.k1, one.k2) == (0, 0, 0)
    with pytest.raises(RequestError):
        spatial_indices(ts, contact_start_sec=float("nan"), earliest_event_sec=None)


# ============================================================================ episode requests
def test_the_ten_unconditional_requests_and_the_documented_order(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    ep = FakeEpisode(task_type="pick_and_place", visible=1, contact=False)
    items = [b.item_id for b in build(ep, prompts, keyframes)]
    assert items == [
        "erb-temporal-v1/all",  # first: a partial record holds what the audit shares
        "erb-point-named-v1/K0",
        "erb-point-named-v1/K1",
        "erb-point-named-v1/K2",
        "erb-point-all-v1/K1",
        "erb-boxes-v1/K1",
        "erb-progress-v1/c1",
        "erb-progress-v1/c2",
        "erb-progress-v1/c3",
        "erb-mp4-v1/all",
    ]


def test_conditional_requests_follow_the_adr_rules(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    def ids(**kw: Any) -> list[str]:
        return [b.item_id for b in build(FakeEpisode(**kw), prompts, keyframes)]

    full = ids(task_type="bin_place", visible=2, contact=True)
    assert full[-3:] == ["erb-traj-v1/K0", "erb-count-v1/K0", "erb-contact-v1/K1"]
    assert len(full) == 13
    assert "erb-traj-v1/K0" not in ids(task_type="pick_and_place", visible=2, contact=True)
    assert "erb-traj-v1/K0" not in ids(task_type="push_slide")
    for task in ("bin_place", "shelf_place", "stack", "cluttered_pick"):
        assert "erb-traj-v1/K0" in ids(task_type=task)
    assert "erb-count-v1/K0" in ids(visible=2) and "erb-count-v1/K0" not in ids(visible=1)
    assert "erb-contact-v1/K1" in ids(contact=True) and "erb-contact-v1/K1" not in ids(
        contact=False
    )


def test_request_count_per_episode_matches_the_adr(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    """10 unconditional + trajectory (342 of 600) + count (172 of 600) + contact (571 of 600)."""
    n = 600
    traj, count, contact = 342, 172, 571
    rng = np.random.default_rng(11)
    is_traj = np.zeros(n, dtype=bool)
    is_traj[rng.permutation(n)[:traj]] = True
    is_count = np.zeros(n, dtype=bool)
    is_count[rng.permutation(n)[:count]] = True
    is_contact = np.zeros(n, dtype=bool)
    is_contact[rng.permutation(n)[:contact]] = True
    ts = stored_axis(60)  # few frames: the builder is the thing under test, not the axis
    total = 0
    for k in range(n):
        ep = FakeEpisode(
            task_type="bin_place" if is_traj[k] else "pick_and_place",
            visible=2 if is_count[k] else 1,
            contact=bool(is_contact[k]),
            ts=ts,
            contact_start_sec=1.0,
            earliest_event_sec=1.0,
        )
        items = build(ep, prompts, keyframes)
        assert len(items) == 10 + int(is_traj[k]) + int(is_count[k]) + int(is_contact[k])
        total += len(items)
    per_episode = total / n
    assert math.isclose(per_episode, 10 + 342 / 600 + 172 / 600 + 571 / 600, abs_tol=1e-9)
    assert 11.7 < per_episode < 11.9  # ADR: about 11.8 (11.81 after A-1)
    assert round(per_episode * 200) in range(2350, 2375)  # about 2,360 calls for 200 episodes


def test_frame_conventions_for_the_scorer(prompts: PromptSet, keyframes: KeyframeConfig) -> None:
    ep = FakeEpisode()
    ts = np.asarray(ep.ts)
    by = {b.item_id: b for b in build(ep, prompts, keyframes)}
    sf = spatial_indices(ts, contact_start_sec=2.0, earliest_event_sec=2.0, atol_sec=ATOL)
    # every spatial item has exactly one frame in frames[0], whose time is a stored value
    for item_id, index in (
        ("erb-point-named-v1/K0", sf.k0),
        ("erb-point-named-v1/K1", sf.k1),
        ("erb-point-named-v1/K2", sf.k2),
        ("erb-point-all-v1/K1", sf.k1),
        ("erb-boxes-v1/K1", sf.k1),
        ("erb-traj-v1/K0", sf.k0),
        ("erb-count-v1/K0", sf.k0),
        ("erb-contact-v1/K1", sf.k1),
    ):
        b = by[item_id]
        assert len(b.frames) == 1 and len(b.request.frames) == 1
        assert b.frames[0].frame_index == index and b.frames[0].t_sec == float(ts[index])
        assert b.request.frames[0].t_sec == float(ts[index])
        assert b.request.frames[0].label == b.frames[0].label == item_id.split("/")[1]
    assert float(ts[sf.k1]) >= 2.0 - ATOL  # the touch moment
    # the temporal item lists all kf2fps frames labelled F<nn>, in time order, stored values only
    temporal = by["erb-temporal-v1/all"]
    kf = kf2fps_indices(ts, 2.0)
    assert [f.label for f in temporal.frames] == [f"F{j:02d}" for j in range(len(kf))]
    assert [f.frame_index for f in temporal.frames] == list(kf)
    assert bool(np.isin([f.t_sec for f in temporal.frames], ts).all())
    assert temporal.answer_labels == tuple(f"F{j:02d}" for j in range(len(kf)))
    assert temporal.check_labels and temporal.request.frames[3].text.startswith("F03 t=")
    # a progress item's last frame is its cut; the last cut sends every frame
    counts = progress_cut_counts(len(kf), 3)
    for c, count in enumerate(counts, start=1):
        b = by[f"erb-progress-v1/c{c}"]
        assert len(b.frames) == count
        assert b.frames[-1].label == f"F{count - 1:02d}" and b.frames[-1].t_sec == float(
            ts[kf[count - 1]]
        )
        assert b.frames[0].label == "F00"
    assert [f.label for f in by["erb-progress-v1/c3"].frames] == [f.label for f in temporal.frames]
    # the MP4 item carries the stored video bytes and no frame
    mp4 = by["erb-mp4-v1/all"]
    assert mp4.request.video == ep.video and mp4.frames == () and mp4.request.frames == ()


def test_partial_cut_lengths_for_a_short_episode(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    ep = FakeEpisode(ts=np.linspace(0.0, 1.0, 31))  # J = 3 labelled frames (0, 0.5, 1.0 s)
    by = {b.item_id: len(b.frames) for b in build(ep, prompts, keyframes)}
    assert [by[f"erb-progress-v1/c{c}"] for c in (1, 2, 3)] == [1, 2, 3]


def test_requests_carry_caps_prompts_thinking_and_the_system_instruction(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    ep = FakeEpisode(task_type="bin_place", target_shape="capsule")
    caps = prompts.caps("low")
    for b in build(ep, prompts, keyframes):
        r = b.request
        assert r.max_output_tokens == caps[b.prompt_id] and r.thinking_level == "low"
        assert r.system_instruction == prompts.system_instruction and r.tools == ()
        assert r.repeat == 1 and b.schema is prompts.answer_schema(b.prompt_id)
        for placeholder in ("{shape}", "{goal}", "{task_sentence}", "{a_text}", "{b_text}"):
            assert placeholder not in r.prompt
    by = {b.item_id: b for b in build(ep, prompts, keyframes)}
    assert "capsule" in by["erb-point-named-v1/K0"].request.prompt
    assert "place it into the bin" in by["erb-traj-v1/K0"].request.prompt
    assert "capsule" in by["erb-temporal-v1/all"].request.prompt
    high = build(ep, prompts, keyframes, options(thinking_level="high", cap_set="high"))
    assert {b.request.max_output_tokens for b in high} == {8192}
    assert {b.request.thinking_level for b in high} == {"high"}
    tooled = build(
        ep, prompts, keyframes, options(tools=("code_execution",)), only=lambda i: "named" in i
    )
    assert {b.request.tools for b in tooled} == {("code_execution",)}


def test_item_filter_decodes_lazily_and_repeats_add_suffixed_items(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    calls: list[tuple[str, int]] = []

    class Counting(FakeEpisode):
        def read_frames(self, camera: str, indices: Sequence[int], size: tuple[int, int]) -> U8:
            calls.append((camera, len(indices)))
            return super().read_frames(camera, indices, size)

    ep = Counting()
    wanted = {"erb-point-all-v1/K1", "erb-temporal-v1/all"}
    items = build(ep, prompts, keyframes, only=lambda i: i in wanted, repeats=(2, 3))
    assert [b.item_id for b in items] == [
        "erb-temporal-v1/all#r2",
        "erb-temporal-v1/all#r3",
        "erb-point-all-v1/K1#r2",
        "erb-point-all-v1/K1#r3",
    ]
    assert [b.request.repeat for b in items] == [2, 3, 2, 3]
    assert len(calls) == 2  # the temporal frames once, K1 once; nothing else was decoded
    with pytest.raises(ValueError, match="1-based"):
        build(ep, prompts, keyframes, repeats=(0,))


def test_two_view_requests_interleave_third_person_and_wrist_frames(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    wrist = stored_axis(280, seed=9, dt=1 / 30.5)
    ep = FakeEpisode(wrist_ts=wrist)
    opts = options(views=("third_person_cam", "wrist_cam"))
    (b,) = build(ep, prompts, keyframes, opts, only=lambda i: i == "erb-temporal-v1/all")
    labels = [f.label for f in b.frames]
    n = len(labels) // 2
    assert labels[:4] == ["F00T", "F00W", "F01T", "F01W"] and len(labels) == 2 * n
    assert b.answer_labels == tuple(f"F{j:02d}" for j in range(n))  # answers use F<nn>
    assert [f.camera for f in b.request.frames[:2]] == ["third_person_cam", "wrist_cam"]
    assert "ending in T" in b.request.prompt
    wrist_times = [f.t_sec for f in b.frames if f.label.endswith("W")]
    assert bool(np.isin(wrist_times, wrist).all())
    with pytest.raises(RequestError, match="no_wrist_frames"):
        build(FakeEpisode(), prompts, keyframes, opts, only=lambda i: "temporal" in i)
    with pytest.raises(ValueError, match="views"):
        EpisodeRequestBuilder(
            _as_protocol(ep), prompts, keyframes, options(views=("wrist_cam",)), atol_sec=ATOL
        )


def test_errors_are_stable_codes(prompts: PromptSet, keyframes: KeyframeConfig) -> None:
    class NoVideo(FakeEpisode):
        def timestamps_sec(self, camera: str) -> F64 | None:
            return None

    with pytest.raises(RequestError, match="no_rendered_frames"):
        build(NoVideo(), prompts, keyframes)

    class Fixed(FakeEpisode):  # a reader that ignores the requested size: the stored size differs
        def read_frames(self, camera: str, indices: Sequence[int], size: tuple[int, int]) -> U8:
            return np.zeros((len(indices), 100, 100, 3), dtype=np.uint8)

    with pytest.raises(RequestError, match="frame_size_mismatch"):
        build(Fixed(), prompts, keyframes, only=lambda i: i == "erb-point-all-v1/K1")


# ========================================================================== counterfactuals
def fam(
    fid: str,
    axis: str,
    members: Sequence[tuple[int, bool, float | str]],
    task: str = "pick_and_place",
) -> Family:
    rows = [
        FamilyRow(f"01KB3W4W0KHD0FKY7GT3Q1{fid[-2:]}{m:02d}", fid, axis, m, ok, task, "box", v)
        for m, ok, v in members
    ]
    (family,) = families_from_rows(rows)
    return family


def test_pair_uses_the_widest_member_gap_and_ties_go_to_the_lowest_index() -> None:
    f = fam(
        "vf-00",
        "surface_friction",
        [(0, True, 1.5), (1, False, 0.3), (2, True, 0.9), (3, False, 0.2)],
    )
    (pair,) = choose_counterfactual_pairs(
        [f],
        axes=["surface_friction"],
        max_pairs_per_axis=20,
        prior={},
        rng=np.random.default_rng(1),
    )
    members = sorted({pair.a.member, pair.b.member})
    assert members == [0, 3]  # success 0 vs failure 3: gap 3 beats 1, 2 and 1
    tie = fam("vf-01", "surface_friction", [(0, True, 1.0), (1, False, 0.5), (2, True, 1.2)])
    (p2,) = choose_counterfactual_pairs(
        [tie],
        axes=["surface_friction"],
        max_pairs_per_axis=20,
        prior={},
        rng=np.random.default_rng(1),
    )
    assert sorted({p2.a.member, p2.b.member}) == [0, 1]  # gaps 1 and 1: the lowest indices


def test_families_without_a_different_outcome_and_other_axes_are_not_paired() -> None:
    same = fam("vf-00", "surface_friction", [(0, True, 1.0), (1, True, 0.5)])
    twin = fam("vf-01", "robot_model", [(0, True, "franka_panda"), (1, False, "ur5e_2f85")])
    ok = fam("vf-02", "object_mass_kg", [(0, True, 0.1), (1, False, 0.9)])
    pairs = choose_counterfactual_pairs(
        [same, twin, ok],
        axes=["surface_friction", "object_mass_kg"],
        max_pairs_per_axis=20,
        prior={},
        rng=np.random.default_rng(2),
    )
    assert [p.family_id for p in pairs] == ["vf-02"]


def test_pairs_are_capped_per_axis_seeded_and_independent_of_input_order() -> None:
    families = [
        fam(f"vf-{i:02d}", "target_object", [(0, True, "box"), (1, False, "capsule")])
        for i in range(30)
    ]

    def choose(items: Sequence[Family], seed: int = 7) -> tuple[CounterfactualPair, ...]:
        return choose_counterfactual_pairs(
            items,
            axes=["target_object"],
            max_pairs_per_axis=20,
            prior={},
            rng=np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(3,)))
            if seed == 7
            else np.random.default_rng(seed),
        )

    a = choose(families)
    assert len(a) == 20 and len({p.family_id for p in a}) == 20
    assert [p.family_id for p in a] == sorted(p.family_id for p in a)
    assert choose(list(reversed(families))) == a  # input order does not matter
    assert choose(families, seed=8) != a  # a different seed draws differently
    # the failing attempt is shown as A or B with a seeded coin: both occur
    assert {p.failing_choice for p in a} == {"A", "B"}
    for p in a:
        failing = p.a if p.failing_choice == "A" else p.b
        assert not failing.task_success


def test_prior_letter_names_the_member_that_the_monotone_prior_says_fails() -> None:
    friction = [
        fam(f"vf-0{i}", "surface_friction", [(0, True, 1.4), (1, False, 0.3)]) for i in range(8)
    ]
    mass = [fam(f"vf-1{i}", "object_mass_kg", [(0, True, 0.1), (1, False, 0.8)]) for i in range(8)]
    pairs = choose_counterfactual_pairs(
        [*friction, *mass],
        axes=["surface_friction", "object_mass_kg"],
        max_pairs_per_axis=20,
        prior={"surface_friction": "lower_value_fails", "object_mass_kg": "higher_value_fails"},
        rng=np.random.default_rng(3),
    )
    for p in pairs:
        # in these data the lower-friction / higher-mass member fails, so prior == truth
        assert p.prior_choice == p.failing_choice
    shape = fam("vf-20", "target_object", [(0, True, "box"), (1, False, "capsule")])
    (p,) = choose_counterfactual_pairs(
        [shape],
        axes=["target_object"],
        max_pairs_per_axis=5,
        prior={"surface_friction": "lower_value_fails"},
        rng=np.random.default_rng(3),
    )
    assert p.prior_choice is None
    with pytest.raises(ValueError, match="unknown prior"):
        choose_counterfactual_pairs(
            friction[:1],
            axes=["surface_friction"],
            max_pairs_per_axis=5,
            prior={"surface_friction": "sideways"},
            rng=np.random.default_rng(3),
        )


def test_counterfactual_request_has_two_labelled_frames_and_both_axis_values(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    f = fam("vf-00", "surface_friction", [(0, True, 1.5), (1, False, 0.2)], task="bin_place")
    (pair,) = choose_counterfactual_pairs(
        [f], axes=["surface_friction"], max_pairs_per_axis=5, prior={}, rng=np.random.default_rng(1)
    )
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    br = build_counterfactual_request(
        pair, T0Frame(img, 0.0, 0), T0Frame(img + 1, 0.0, 0), prompts, options(), keyframes
    )
    assert br.item_id == "erb-cf-v1/vf-00" and br.prompt_id == "erb-cf-v1"
    assert [f.label for f in br.request.frames] == ["A", "B"]
    assert [r.label for r in br.frames] == ["A", "B"]
    assert (
        "surface friction 1.5" in br.request.prompt and "surface friction 0.2" in br.request.prompt
    )
    assert "places it into the bin" in br.request.prompt
    assert br.request.max_output_tokens == 1024
    assert pair.host_episode_id == min(pair.a.episode_id, pair.b.episode_id)


def test_inconsistent_family_rows_are_refused() -> None:
    rows = [
        FamilyRow(
            "01KB3W4W0KHD0FKY7GT3Q1AA01", "vf-0", "surface_friction", 0, True, "stack", "box", 1.0
        ),
        FamilyRow(
            "01KB3W4W0KHD0FKY7GT3Q1AA02", "vf-0", "object_mass_kg", 1, False, "stack", "box", 1.0
        ),
    ]
    with pytest.raises(RequestError, match="inconsistent_family"):
        families_from_rows(rows)


# ============================================ the audit shares the bench partition (guard test)
def test_audit_and_bench_share_the_temporal_request(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    """The audit (audit.yaml) and the bench (prompts.yaml, bench.yaml) must send the same
    ``erb-temporal-v1/all`` request, or they live in different partitions and nothing is shared."""
    audit = load_audit_config()
    req, part = audit.request, audit.partition
    spec = prompts.spec("erb-temporal-v1")
    assert req.prompt_template.strip() == spec.template.strip()
    assert req.system_instruction == prompts.system_instruction
    assert dict(req.task_sentences) == dict(prompts.task_sentences)
    assert req.default_sentence == prompts.default_sentence
    assert req.item_id == f"erb-temporal-v1/{spec.tag}"
    assert req.max_output_tokens == spec.cap_low == part.caps["erb-temporal-v1"]
    assert req.thinking_level == part.thinking_level == load_bench_config().partition.thinking_level
    assert req.rate_hz == keyframes.rate_hz and req.max_frames == keyframes.max_frames
    assert req.camera == keyframes.camera
    bench = load_bench_config().partition
    assert tuple(part.resolution) == bench.resolution
    assert tuple(part.views) == bench.views and tuple(part.tools) == bench.tools
    assert dict(part.caps) == prompts.caps("low")
    assert part.prompt_version == prompts.prompt_version
    assert sorted(part.schema_models) == list(prompts.schema_model_names())
    # and the two builders produce the same logical request for the same episode
    ep = FakeEpisode(task_type="stack", target_shape="box")
    ts = np.asarray(ep.ts)
    built = build_temporal_request(
        ep.episode_id,
        ep.task_type,
        ep.target_shape,
        ts,
        lambda idx: ep.read_frames("third_person_cam", idx, (320, 240)),
        audit,
    )
    (mine,) = build(ep, prompts, keyframes, only=lambda i: i == "erb-temporal-v1/all")
    a, m = built.request, mine.request
    assert (a.prompt, a.system_instruction, a.max_output_tokens, a.thinking_level) == (
        m.prompt,
        m.system_instruction,
        m.max_output_tokens,
        m.thinking_level,
    )
    assert [(f.text, f.image_sha256, f.camera) for f in a.frames] == [
        (f.text, f.image_sha256, f.camera) for f in m.frames
    ]
    assert built.item_id == mine.item_id
    assert built.frames == mine.frames
    assert all(isinstance(f, ERFrameRef) for f in mine.frames)


def _partitions() -> tuple[str, str]:
    info = ProviderInfo(
        provider="mock", model="mock", revision="mock", tier=Tier.MOCK, task="er_bench"
    )
    prompts = load_prompt_set()
    cfg = load_bench_config()
    bench_id = bench_partition(info, prompts, cfg, request_options(cfg.partition)).partition_id
    from robosearch.pipeline.er_audit import audit_partition

    return bench_id, audit_partition(
        info.provider, info.model, info.revision, load_audit_config()
    ).partition_id


def test_the_bench_keyframe_rule_carries_the_k1_rule() -> None:
    cfg = load_bench_config()
    assert cfg.keyframes.rule_id == "kf2fps-v1+k1=first_at_or_after_contact_start"
    assert cfg.keyframes.rule == load_audit_config().partition.keyframe_rule.split("+")[0]


def test_audit_and_bench_have_one_partition_id() -> None:
    bench_id, audit_id = _partitions()
    assert bench_id == audit_id


# ================================================================================= layering
def test_requests_module_has_no_forbidden_imports() -> None:
    path = REPO / "src/robosearch/pipeline/_er/requests.py"
    tree = ast.parse(path.read_text("utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    forbidden = ("robosearch.search", "robosearch.api", "robosearch.ltr", "mujoco", "google")
    assert not [m for m in imported if m.startswith(forbidden)]
    assert not [m for m in imported if "api_guard" in m or m.startswith("robosearch.sim")]


def test_no_global_random_state_is_used_by_the_builders(
    prompts: PromptSet, keyframes: KeyframeConfig
) -> None:
    state = np.random.get_state()[1].copy()  # noqa: NPY002 - the test inspects the global state
    build(FakeEpisode(), prompts, keyframes)
    f = fam("vf-00", "target_object", [(0, True, "box"), (1, False, "capsule")])
    choose_counterfactual_pairs(
        [f], axes=["target_object"], max_pairs_per_axis=5, prior={}, rng=np.random.default_rng(1)
    )
    assert bool((np.random.get_state()[1] == state).all())  # noqa: NPY002
