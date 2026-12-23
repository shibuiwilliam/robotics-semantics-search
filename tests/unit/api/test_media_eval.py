"""The media-evaluation harness (ADR-0023 D-11, task P7-D3a): sample, partition, request, parse run,
end-to-end pass and report, on the synthetic world of ``media_eval_support``. Hermetic: the ER mock,
a numpy decoder, a fake index; no network, no key, no model, no ffmpeg."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from robosearch.api.media_eval import (
    CURRENT_POLICY,
    MEDIA_ITEM_ID,
    SAMPLE_DIMENSIONS,
    EpisodeTruth,
    MediaEvalConfig,
    MediaEvalError,
    MediaSample,
    all_tier_policy,
    build_media_request,
    draw_media_sample,
    filter_matches,
    media_dry_run,
    media_partition,
    pending_media_episodes,
    pick_frame_index,
    policies_of,
    run_end_to_end,
    run_media_parse,
    stored_parse,
)
from robosearch.api.media_eval_report import (
    FIELDS,
    ItemOutcome,
    ReportInputs,
    build_report,
    item_outcome,
    render_markdown,
    report_bytes,
    report_digest,
    score_parse,
)
from robosearch.pipeline.er_bench import PriceQuote, RunDir
from robosearch.providers.base import ProviderInfo
from robosearch.providers.mock_er import MockEmbodiedReasoner
from robosearch.schemas import MediaQueryParse, RangeFilter
from robosearch.schemas.er import ERRecord
from robosearch.schemas.errors import StructuredOutputError
from robosearch.search.media_query import (
    MediaInput,
    MediaQueryService,
    default_media_config,
)
from robosearch.settings import Tier
from robosearch.storage.er_store import er_digest, read_er_record
from tests.unit.api.media_eval_support import (
    MediaWorld,
    RecordingMock,
    Tracker,
    config,
    decoder,
    draw,
    environment,
    lake_of,
    oracle_mock,
)
from tests.unit.pipeline.test_er_audit import ulid
from tests.unit.search.test_media_query import FakeDecoder

pytestmark = pytest.mark.unit

MEDIA = default_media_config()
API_INFO = ProviderInfo(
    provider="gemini_api", model="gemini-robotics-er-2-preview", tier=Tier.API, task="media_query"
)


@pytest.fixture
def world() -> MediaWorld:
    return MediaWorld()


# ================================================================================ the sample
def test_the_sample_is_seeded_reproducible_and_balanced(world: MediaWorld) -> None:
    a = draw(world, 12)
    b = draw(world, 12)
    assert a.episode_ids == b.episode_ids and a.digest() == b.digest()
    assert list(a.episode_ids) == sorted(a.episode_ids) and len(set(a.episode_ids)) == 12
    assert (a.seed, a.tag, a.pool_size, a.n) == (7001, 13, 48, 12)
    for dim, counts in a.counts().items():  # equal allocation of every dimension
        assert max(counts.values()) - min(counts.values()) <= 1, (dim, counts)
        assert sum(counts.values()) == 12
    assert set(a.counts()) == set(SAMPLE_DIMENSIONS)
    other = draw(world, 12, tag=14)
    assert other.episode_ids != a.episode_ids  # the seed tag is part of the identity
    assert other.digest() != a.digest()
    assert a.to_json()["tag"] == 13  # recorded in the sample file


def test_the_pool_order_does_not_change_the_sample(world: MediaWorld) -> None:
    shuffled = list(reversed(world.candidates))
    again = draw_media_sample(shuffled, corpus="bench-diverse", n=12)
    assert again.episode_ids == draw(world, 12).episode_ids


def test_a_sample_bigger_than_the_pool_or_empty_is_refused(world: MediaWorld) -> None:
    with pytest.raises(MediaEvalError, match="more than the 48"):
        draw(world, 49)
    with pytest.raises(MediaEvalError):
        draw(world, 0)


def test_the_whole_pool_is_a_valid_sample(world: MediaWorld) -> None:
    assert len(draw(world, 48).episode_ids) == 48


# =============================================================================== the partition
def test_the_partition_changes_with_the_provider_the_prompt_and_the_frame_rule() -> None:
    mock = media_partition("mock", "mock", "mock")
    api = media_partition("gemini_api", "gemini-robotics-er-2-preview", None)
    assert mock.partition_id.startswith("mock__media-parse-v1__")
    assert api.partition_id.startswith("gemini-robotics-er-2-preview__media-parse-v1__")
    assert mock.partition_id != api.partition_id
    other_frame = media_partition(
        "gemini_api",
        "gemini-robotics-er-2-preview",
        None,
        config=MediaEvalConfig(frame_fraction=0.25),
    )
    assert other_frame.partition_id != api.partition_id
    edited = MEDIA.model_copy(
        update={
            "parse": MEDIA.parse.model_copy(update={"prompt_image": MEDIA.parse.prompt_image + " "})
        }
    )
    assert media_partition("gemini_api", "gemini-robotics-er-2-preview", None, edited) != api
    assert api.options["views"] == ["third_person_cam"] and api.options["store"] is False
    assert "prompt=" in str(api.options["keyframe_rule"])


def test_the_keyframe_is_found_through_the_stored_timestamps() -> None:
    ts = np.array([0.0, 0.1, 0.4, 0.5, 1.0])
    assert pick_frame_index(ts, 0.5) == 3  # target 0.5 s: the stored 0.5, not index 2
    assert pick_frame_index(ts, 0.0) == 0 and pick_frame_index(ts, 1.0) == 4
    assert pick_frame_index(np.array([0.0, 1.0]), 0.5) == 0  # a tie takes the lowest index
    with pytest.raises(MediaEvalError):
        pick_frame_index(np.array([]), 0.5)
    with pytest.raises(ValueError):
        MediaEvalConfig(frame_fraction=1.5)


# ============================================================================== the request
def test_the_request_is_the_one_the_media_service_sends_and_holds_no_truth(
    world: MediaWorld, tmp_path: Path
) -> None:
    """The requests of the evaluation equal the request ``MediaQueryService`` builds for the same
    upload, and no stored time, id or parameter of the source episode is in them."""
    sample, tracker = draw(world, 12), Tracker()
    reasoner = oracle_mock(world, tracker)
    run_media_parse(
        lake_of(tmp_path), reasoner, sample, world, decoder=decoder(), on_episode=tracker
    )
    assert len(reasoner.requests) == 12
    sent = {e: r for e, r in zip(sample.episode_ids, reasoner.requests, strict=True)}
    for eid, request in sent.items():
        truth = world.truth(eid)
        assert request.prompt == MEDIA.parse.prompt_image
        assert request.system_instruction == MEDIA.parse.system_instruction
        assert (request.max_output_tokens, request.thinking_level) == (
            MEDIA.parse.max_output_tokens,
            MEDIA.parse.thinking_level,
        )
        assert request.tools == () and request.video is None and request.repeat == 1
        (frame,) = request.frames
        assert (frame.label, frame.t_sec, frame.camera) == ("F00", 0.0, "upload")
        text = " ".join(
            (request.prompt, request.system_instruction or "", frame.text, frame.camera)
        )
        for secret in (eid, truth.entities, truth.failure_mode, truth.scenario):
            for token in {secret} if isinstance(secret, str) else secret:
                if token in ("table_top",):
                    continue
                if token in MEDIA.parse.prompt_image:
                    continue  # vocabulary words of the closed schema are in the prompt anyway
                assert token not in text
        assert "bench-diverse" not in text and "0.5" not in frame.text  # no stored time either
    assert len({(r.prompt, r.system_instruction) for r in reasoner.requests}) == 1  # constant text
    # the same request as the service builds for the same bytes
    kf = world.keyframe(sample.episode_ids[0])
    assert kf is not None
    service_requests = RecordingMock(None, task="media_query")
    env, _ = environment(world)
    assert env.image_embedder is not None
    MediaQueryService(MEDIA, decoder=FakeDecoder()).search_media(
        MediaInput(image=kf.png),
        parser=service_requests,
        image_embedder=env.image_embedder,
        orchestrator=env.orchestrator,
    )
    (theirs,) = service_requests.requests
    pixels = FakeDecoder().decode_image(kf.png, long_side_px=MEDIA.limits.long_side_px)
    ours = build_media_request(MEDIA, pixels)
    assert (theirs.prompt, theirs.system_instruction) == (ours.prompt, ours.system_instruction)
    assert (theirs.max_output_tokens, theirs.thinking_level) == (
        ours.max_output_tokens,
        ours.thinking_level,
    )
    assert [(f.label, f.t_sec, f.camera, f.image_sha256) for f in theirs.frames] == [
        (f.label, f.t_sec, f.camera, f.image_sha256) for f in ours.frames
    ]
    assert ours.frames[0].image_sha256 == sent[sample.episode_ids[0]].frames[0].image_sha256


# ============================================================================== the dry run
def test_the_dry_run_arithmetic_and_the_pending_count(world: MediaWorld, tmp_path: Path) -> None:
    sample = draw(world, 12)
    lake = lake_of(tmp_path)
    pid = media_partition(API_INFO.provider, API_INFO.model, None).partition_id
    pending = pending_media_episodes(lake, sample, pid)
    assert pending == sample.episode_ids
    price = PriceQuote(model=API_INFO.model, input_usd_per_mtok=2.0, output_usd_per_mtok=10.0,
                       batch_factor=0.5, digest8="abcd1234")  # fmt: skip

    def lookup(provider: str, model: str) -> PriceQuote | None:
        return price if (provider, model) == (API_INFO.provider, API_INFO.model) else None

    s = media_dry_run(sample, pid, API_INFO, pending, lookup, expected_output_tokens=300)
    per_call = s.input_tokens // 12
    assert s.input_tokens == per_call * 12 and per_call > 1000  # one 320 x 240 frame + the text
    assert (s.n_requests, s.n_to_call, s.n_recorded) == (12, 12, 0)
    assert s.output_tokens_expected == 12 * 300
    assert s.output_tokens_ceiling == 12 * MEDIA.parse.max_output_tokens
    exp = s.input_tokens * 2.0 / 1e6 + s.output_tokens_expected * 10.0 / 1e6
    ceil = s.input_tokens * 2.0 / 1e6 + s.output_tokens_ceiling * 10.0 / 1e6
    assert s.cost_expected_usd == pytest.approx(exp) and s.cost_ceiling_usd == pytest.approx(ceil)
    assert s.cost_expected_batch_usd == pytest.approx(exp * 0.5) and s.exit_code == 0
    assert s.cost_ceiling_usd is not None and s.requires_user_confirmation == (
        s.cost_ceiling_usd > 1.0
    )
    # fewer to call: the recorded ones are not counted again
    half = media_dry_run(sample, pid, API_INFO, pending[:6], lookup)
    assert (half.n_to_call, half.n_recorded) == (6, 6)
    assert half.input_tokens == per_call * 6
    # a missing price entry is exit 3, not a number
    unpriced = media_dry_run(sample, pid, API_INFO, pending, lambda p, m: None)
    assert unpriced.exit_code == 3 and unpriced.cost_expected_usd is None
    # a mock tier needs no price
    free = media_dry_run(
        sample, pid, MockEmbodiedReasoner(task="media_query").info, pending, lambda p, m: None
    )
    assert (
        free.exit_code == 0 and free.price_needed is False and not free.requires_user_confirmation
    )


# ================================================================================= parse run
def parse_world(
    world: MediaWorld, tmp_path: Path, *, n: int = 12, blind: bool = False
) -> tuple[Any, MediaSample, str, RunDir, RecordingMock]:
    sample, tracker = draw(world, n), Tracker()
    reasoner = RecordingMock(None, task="media_query") if blind else oracle_mock(world, tracker)
    lake = lake_of(tmp_path)
    run_dir = RunDir(tmp_path / "run")
    report = run_media_parse(
        lake, reasoner, sample, world, decoder=decoder(), run_dir=run_dir, on_episode=tracker
    )
    return lake, sample, report.partition_id, run_dir, reasoner


def inputs_of(
    world: MediaWorld,
    lake: Any,
    sample: MediaSample,
    pid: str,
    run_dir: RunDir,
    *,
    e2e: dict[tuple[str, str, str], Any] | None = None,
    embedding: str | None = None,
) -> ReportInputs:
    records = {e: read_er_record(lake, e, pid) for e in sample.episode_ids}
    present = [r for r in records.values() if r is not None]
    seconds = {
        str(ev["episode_id"]): float(ev["parse_sec"])
        for ev in run_dir.events()
        if ev.get("event") == "media_item"
    }
    return ReportInputs(
        corpus="bench-diverse",
        partition=present[0].partition,
        records_sha256=er_digest(present),
        sample=sample,
        config=config(),
        media=MEDIA,
        truths={e: world.truth(e) for e in sample.episode_ids},
        outcomes={e: item_outcome(e, records[e], MEDIA_ITEM_ID) for e in sample.episode_ids},
        parse_seconds=seconds,
        e2e=e2e or {},
        e2e_embedding=embedding,
        policies=policies_of(None),
        current_policy_note={"loaded": False},
    )


def test_the_oracle_gives_full_marks_on_every_field(world: MediaWorld, tmp_path: Path) -> None:
    lake, sample, pid, run_dir, mock = parse_world(world, tmp_path)
    assert mock.call_count == 12 and pid.startswith("mock__media-parse-v1__")
    report = build_report(inputs_of(world, lake, sample, pid, run_dir))
    fields = cast("dict[str, Any]", report["fields"])
    assert set(fields) == set(FIELDS)
    for name, section in fields.items():
        cell = section["overall"]
        assert (cell["n"], cell["k"], cell["accuracy"]) == (12, 12, 1.0), name
        for dim in SAMPLE_DIMENSIONS:  # every stratum value is full marks too
            assert all(c["accuracy"] == 1.0 for c in section["strata"][dim].values()), (name, dim)
    mapper = cast("dict[str, Any]", report["mapper"])
    assert mapper["all_hard"]["source_survives_hard_filters"]["rate"] == 1.0
    assert mapper["all_hard"]["items_with_hard_filter"] == 12
    assert mapper[CURRENT_POLICY]["items_with_hard_filter"] == 0  # audit-only: nothing filters
    assert mapper[CURRENT_POLICY]["items_with_soft_boost"] == 0
    assert mapper["all_soft"]["items_with_hard_filter"] == 0
    assert mapper["all_soft"]["items_with_soft_boost"] > 0
    fb = cast("dict[str, Any]", report["fallbacks"])
    assert (fb["n_parsed"], fb["n_failed"], fb["safe_plan_items"]) == (12, 0, 0)
    assert cast("list[Any]", report["failed_items"]) == []
    cal = cast("dict[str, Any]", report["calibration"])
    assert cal["bins"][9]["items"] == 12 and cal["bins"][9]["accuracy"] == 1.0


def test_a_blind_mock_scores_near_chance_and_the_failures_are_listed(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, run_dir, _ = parse_world(world, tmp_path, n=24, blind=True)
    report = build_report(inputs_of(world, lake, sample, pid, run_dir))
    fields = cast("dict[str, Any]", report["fields"])
    accuracy = {k: v["overall"]["accuracy"] for k, v in fields.items() if v["overall"]["n"]}
    scored = [accuracy[f] for f in ("robot_model", "task_type", "shape", "outcome", "failure_kind")]
    assert sum(scored) / len(scored) < 0.6  # nowhere near the oracle's 1.0
    assert accuracy["robot_model"] < 0.8 and accuracy["task_type"] < 0.8
    fb = cast("dict[str, Any]", report["fallbacks"])
    failed = cast("list[dict[str, Any]]", report["failed_items"])
    assert fb["n_failed"] == len(failed) and fb["n_parsed"] + fb["n_failed"] == 24
    assert fb["n_failed"] > 0  # the blind mock names F00 as the failure frame of an image
    assert all(f["reason"] == "failure_frame_on_image" for f in failed)
    assert fb["parse_failure_classes"] == {"failure_frame_on_image": fb["n_failed"]}
    assert fb["safe_plan_items"] == fb["n_failed"]
    # the failed items still count for the failure_frame field (the label is the compliance check)
    ff = fields["failure_frame"]["overall"]
    assert ff["n"] == 24 and ff["k"] == 24 - fb["n_failed"]


def test_the_report_is_deterministic_and_the_markdown_matches(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, run_dir, _ = parse_world(world, tmp_path)
    one = build_report(inputs_of(world, lake, sample, pid, run_dir))
    two = build_report(inputs_of(world, lake, sample, pid, run_dir))
    assert report_bytes(one) == report_bytes(two)
    assert report_digest(report_bytes(one)) == hashlib.sha256(report_bytes(two)).hexdigest()
    assert report_bytes(one).endswith(b"}\n")
    assert render_markdown(one) == render_markdown(two)
    text = report_bytes(one).decode("utf-8") + render_markdown(one)
    assert str(tmp_path) not in text and "file://" not in text and "/Users/" not in text


def test_the_run_resumes_and_a_finished_episode_is_never_asked_twice(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, _, _ = parse_world(world, tmp_path)
    before = er_digest([r for e in sample.episode_ids if (r := read_er_record(lake, e, pid))])
    tracker = Tracker()
    again = oracle_mock(world, tracker)
    report = run_media_parse(lake, again, sample, world, decoder=decoder(), on_episode=tracker)
    assert (report.n_already_done, report.n_called, again.call_count) == (12, 0, 0)
    after = er_digest([r for e in sample.episode_ids if (r := read_er_record(lake, e, pid))])
    assert after == before  # byte-identical records


def test_a_killed_run_resumes_at_the_first_episode_without_a_record(
    world: MediaWorld, tmp_path: Path
) -> None:
    sample, tracker = draw(world, 12), Tracker()
    lake = lake_of(tmp_path)

    class Dies(RecordingMock):
        def reason_json(self, request: Any, schema: Any, **kw: Any) -> Any:
            if self.call_count >= 5:
                raise KeyboardInterrupt  # not an Exception: nothing may record it
            return super().reason_json(request, schema, **kw)

    oracle = oracle_mock(world, tracker)  # only for its oracle
    dying = Dies(oracle._oracle, task="media_query")  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(KeyboardInterrupt):
        run_media_parse(lake, dying, sample, world, decoder=decoder(), on_episode=tracker)
    pid = media_partition("mock", "mock", "mock").partition_id
    assert len(pending_media_episodes(lake, sample, pid)) == 12 - 5
    fresh = oracle_mock(world, tracker)
    report = run_media_parse(lake, fresh, sample, world, decoder=decoder(), on_episode=tracker)
    assert (report.n_already_done, report.n_called) == (5, 7) and fresh.call_count == 7


def test_a_failed_request_is_recorded_with_its_class_and_retried_on_demand(
    world: MediaWorld, tmp_path: Path
) -> None:
    sample, tracker = draw(world, 6), Tracker()
    lake = lake_of(tmp_path)

    class Flaky(RecordingMock):
        fail = True

        def reason_json(self, request: Any, schema: Any, **kw: Any) -> Any:
            if self.fail and tracker.episode_id == sample.episode_ids[2]:
                raise StructuredOutputError("bad", attempts=3, validation_errors=["x"])
            return super().reason_json(request, schema, **kw)

    flaky = Flaky(oracle_mock(world, tracker)._oracle, task="media_query")  # pyright: ignore[reportPrivateUsage]
    report = run_media_parse(lake, flaky, sample, world, decoder=decoder(), on_episode=tracker)
    assert (report.n_ok, report.n_failed, report.n_called) == (5, 1, 6)
    pid = report.partition_id
    record = read_er_record(lake, sample.episode_ids[2], pid)
    assert record is not None
    (item,) = record.items
    assert item.status == "failed" and item.error_class is not None
    assert item.error_class.value == "invalid_output" and item.answer is None
    assert item.item_id == MEDIA_ITEM_ID and item.frames[0].label == "F00"
    assert pending_media_episodes(lake, sample, pid) == ()  # a failed item is finished...
    assert pending_media_episodes(lake, sample, pid, retry_failed=True) == (sample.episode_ids[2],)
    flaky.fail = False
    done = run_media_parse(
        lake, flaky, sample, world, decoder=decoder(), on_episode=tracker, retry_failed=True
    )
    assert (done.n_called, done.n_ok) == (1, 1)
    healed = read_er_record(lake, sample.episode_ids[2], pid)
    assert healed is not None and healed.items[0].status == "ok"


def test_an_episode_without_frames_or_with_another_size_is_skipped_and_nothing_is_written(
    world: MediaWorld, tmp_path: Path
) -> None:
    sample, tracker = draw(world, 6), Tracker()
    world.missing.add(sample.episode_ids[0])
    lake = lake_of(tmp_path)
    mock = oracle_mock(world, tracker)
    report = run_media_parse(lake, mock, sample, world, decoder=decoder(), on_episode=tracker)
    assert report.skipped == ((sample.episode_ids[0], "no_rendered_frames"),)
    assert read_er_record(lake, sample.episode_ids[0], report.partition_id) is None
    small = MediaEvalConfig(resolution=(16, 12))  # the stored frames say 320 x 240
    other = run_media_parse(
        lake_of(tmp_path / "x"), oracle_mock(world, tracker), sample, world,
        config=small, decoder=decoder(), on_episode=tracker,
    )  # fmt: skip
    assert {r for _, r in other.skipped} == {"frame_size_mismatch", "no_rendered_frames"}
    assert other.n_called == 0


def test_the_run_refuses_a_reasoner_of_another_task(world: MediaWorld, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="media_query"):
        run_media_parse(
            lake_of(tmp_path), MockEmbodiedReasoner(task="er_bench"), draw(world, 4), world,
            decoder=decoder(),
        )  # fmt: skip


def test_the_lake_record_carries_the_provenance_and_no_time_or_path(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, _, _ = parse_world(world, tmp_path)
    record = read_er_record(lake, sample.episode_ids[0], pid)
    assert isinstance(record, ERRecord)
    assert record.partition.prompt_version == "media-parse-v1"
    assert len(record.partition.options_sha256) == 64
    (item,) = record.items
    assert len(item.request_sha256) == 64 and item.response_sha256 is not None
    assert item.frames[0].frame_index == 5 and item.frames[0].t_sec == 0.5
    text = record.canonical_bytes().decode("utf-8")
    assert str(tmp_path) not in text
    parse, status = stored_parse(lake, sample.episode_ids[0], pid)
    assert status == "ok" and isinstance(parse, MediaQueryParse)
    assert stored_parse(lake, ulid(999), pid) == (None, "missing")


# ============================================================================== end to end
def events_by(run_dir: RunDir) -> dict[tuple[str, str, str], Any]:
    return {
        (str(e["episode_id"]), str(e["policy"]), str(e["variant"])): e
        for e in run_dir.events()
        if e.get("event") == "media_e2e"
    }


def test_the_end_to_end_pass_replays_the_stored_parse_under_each_policy(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, run_dir, _ = parse_world(world, tmp_path)
    env, orch = environment(world)
    report = run_end_to_end(
        lake, sample, pid, world, env, policies_of(None), run_dir, decoder=decoder()
    )
    assert (report.embedding, report.n_run, report.n_done_before, report.n_errors) == (
        "live", 12, 0, 0,
    )  # fmt: skip
    events = [e for e in run_dir.events() if e.get("event") == "media_e2e"]
    assert len(events) == 12 * 3 * 3  # policies x variants (plain, loo, loo_family)
    by = events_by(run_dir)
    for eid in sample.episode_ids:
        truth = world.truth(eid)
        hard = cast("list[dict[str, Any]]", by[(eid, "all_hard", "plain")]["top"])
        assert hard and all(r["scenario"] == truth.scenario for r in hard)
        assert all(r["robot_model"] == truth.robot_model for r in hard)
        assert all(r["task_success"] == truth.task_success for r in hard)
        assert all(truth.target_shape in r["shapes"] for r in hard)
        assert by[(eid, "current", "plain")]["decode_ms"] is not None
    # a second pass finds everything done (resumable) and searches nothing
    n_plans = len(orch.plans)
    again = run_end_to_end(
        lake, sample, pid, world, env, policies_of(None), run_dir, decoder=decoder()
    )
    assert (again.n_run, again.n_done_before) == (0, 12) and len(orch.plans) == n_plans
    report_json = build_report(
        inputs_of(world, lake, sample, pid, run_dir, e2e=by, embedding="live")
    )
    e2e = cast("dict[str, Any]", report_json["end_to_end"])["policies"]
    plain = e2e["all_hard"]["variants"]["plain"]
    assert plain["hit_source"]["rate"] == 1.0  # the sanity check: the source is not excluded
    assert plain["hit_class"]["rate"] == 1.0 and plain["class_precision_at_k"] == 1.0
    assert e2e[CURRENT_POLICY]["variants"]["plain"]["n"] == 12
    lat = cast("dict[str, Any]", report_json["latency"])
    assert lat["parse_sec"]["n"] == 12 and lat["total_sec"]["n"] == 12


def test_without_image_embedding_an_audit_only_plan_has_no_leg(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, run_dir, _ = parse_world(world, tmp_path)
    env, _ = environment(world, embed=False)
    report = run_end_to_end(
        lake, sample, pid, world, env, policies_of(None), run_dir, decoder=decoder()
    )
    assert report.embedding == "none"
    by = events_by(run_dir)
    assert all(by[(e, CURRENT_POLICY, "plain")]["top"] == [] for e in sample.episode_ids)
    assert all(by[(e, "all_hard", "plain")]["top"] for e in sample.episode_ids)
    assert {str(e["embedding"]) for e in by.values()} == {"none"}


def test_an_episode_without_a_parse_takes_the_safe_plan_whatever_the_policy(
    world: MediaWorld, tmp_path: Path
) -> None:
    sample, tracker = draw(world, 6), Tracker()
    lake, run_dir = lake_of(tmp_path), RunDir(tmp_path / "run")

    class OneBad(RecordingMock):
        def reason_json(self, request: Any, schema: Any, **kw: Any) -> Any:
            if tracker.episode_id == sample.episode_ids[0]:
                raise StructuredOutputError("bad", attempts=3, validation_errors=["x"])
            return super().reason_json(request, schema, **kw)

    mock = OneBad(oracle_mock(world, tracker)._oracle, task="media_query")  # pyright: ignore[reportPrivateUsage]
    pid = run_media_parse(
        lake, mock, sample, world, decoder=decoder(), run_dir=run_dir, on_episode=tracker
    ).partition_id
    env, orch = environment(world)
    run_end_to_end(lake, sample, pid, world, env, policies_of(None), run_dir, decoder=decoder())
    events = events_by(run_dir)
    bad = sample.episode_ids[0]
    tops = [events[(bad, p, "plain")]["top"] for p in ("current", "all_soft", "all_hard")]
    assert tops[0] == tops[1] == tops[2]  # the safe plan, identical for every policy
    assert all(not p.hard_filters for p in orch.plans[:1])  # and it filters nothing


# ================================================================================ the policies
def test_the_hypothetical_policies_validate_and_grant_exactly_their_tier() -> None:
    hard, soft = all_tier_policy("hard_filter"), all_tier_policy("soft_boost")
    for cap in ("media_parse.shape", "media_parse.outcome", "media_parse.visible_events"):
        assert hard.uses_for(cap)[0].value == "hard_filter"
        assert soft.uses_for(cap)[0].value == "soft_boost"
    assert hard.uses_for("point_named")[0].value == "audit_only"  # nothing else is granted
    with pytest.raises(ValueError):
        all_tier_policy("pseudo_label")


def test_a_low_confidence_parse_is_capped_even_under_the_hard_policy(world: MediaWorld) -> None:
    truth = world.truth(world.candidates[0].episode_id)
    parse = MediaQueryParse.model_validate(
        {
            "robot_model": truth.robot_model,
            "task_type": truth.scenario,
            "outcome": "success",
            "failure_kind": "none",
            "confidence": 0.3,
        }
    )
    from robosearch.search.media_query import plan_from_media_parse

    plan = plan_from_media_parse(parse, all_tier_policy("hard_filter"), config=MEDIA)
    assert plan.plan.hard_filters == () and len(plan.plan.soft_boosts) == 3


def test_filter_matching_follows_the_index_semantics(world: MediaWorld) -> None:
    truth = next(t for t in world.truths.values() if "stack_base_1" in t.entities)
    assert filter_matches(
        RangeFilter.model_validate({"field": "mjcf_entities", "eq": "stack_base_1"}), truth
    )
    assert filter_matches(
        RangeFilter.model_validate({"field": "mjcf_entities", "in": ["bin", "stack_base_1"]}), truth
    )
    assert not filter_matches(
        RangeFilter.model_validate({"field": "mjcf_entities", "eq": "bin"}), truth
    )
    assert filter_matches(
        RangeFilter.model_validate({"field": "params.task_type", "eq": "stack"}), truth
    )
    assert not filter_matches(
        RangeFilter.model_validate({"field": "params.task_success", "eq": not truth.task_success}),
        truth,
    )
    with pytest.raises(ValueError):
        filter_matches(
            RangeFilter.model_validate({"field": "params.object_mass_kg", "gte": 0.1}), truth
        )


# ================================================================================== the scoring
def test_each_field_follows_its_definition(world: MediaWorld) -> None:
    truth = next(
        t for t in world.truths.values() if t.scenario == "bin_place" and not t.task_success
    )
    base: dict[str, Any] = {
        "robot_model": truth.robot_model, "task_type": truth.scenario,
        "objects": [{"shape": truth.target_shape}], "environment_parts": ["bin"],
        "outcome": "failure", "failure_kind": truth.failure_mode,
        "visible_events": ["CONTACT_START"], "confidence": 0.9,
    }  # fmt: skip
    ok = score_parse(MediaQueryParse.model_validate(base), truth, MEDIA)
    assert all(s.correct and s.answered for s in ok.values())

    def one(**change: Any) -> dict[str, Any]:
        return {n: (s.answered, s.correct) for n, s in score_parse(
            MediaQueryParse.model_validate({**base, **change}), truth, MEDIA).items()}  # fmt: skip

    assert one(robot_model="other")["robot_model"] == (False, False)
    assert one(robot_model=None)["robot_model"] == (False, False)
    other_robot = "ur5e_2f85" if truth.robot_model == "franka_panda" else "franka_panda"
    assert one(robot_model=other_robot)["robot_model"] == (True, False)
    assert one(task_type="stack")["task_type"] == (True, False)
    assert one(objects=[{"shape": "other"}])["shape"] == (False, False)
    extra = "sphere" if truth.target_shape != "sphere" else "box"
    assert one(objects=[{"shape": truth.target_shape}, {"shape": extra}])["shape"] == (True, True)
    assert one(objects=[{"shape": truth.target_shape}, {"shape": extra}])["shape_exact"] == (
        True,
        False,
    )
    assert one(environment_parts=[])["environment_part"] == (True, False)
    assert one(environment_parts=["bin", "shelf"])["environment_part"] == (True, False)
    assert one(outcome="success")["outcome"] == (True, False)
    assert one(outcome="unknown")["outcome"] == (False, False)
    assert one(failure_kind="unknown")["failure_kind"] == (False, False)
    assert one(failure_kind="none")["failure_kind"] == (True, False)
    assert one(visible_events=[])["visible_events"] == (False, False)
    assert one(visible_events=["TANGENTIAL_SLIP"])["visible_events"] == (True, False)
    assert one(failure_frame="F00")["failure_frame"] == (True, False)


def test_item_outcome_reads_ok_failed_and_missing_records(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, _, _ = parse_world(world, tmp_path, n=24, blind=True)
    seen = {"ok": 0, "failed": 0}
    for eid in sample.episode_ids:
        out = item_outcome(eid, read_er_record(lake, eid, pid), MEDIA_ITEM_ID)
        assert isinstance(out, ItemOutcome)
        seen[out.status] += 1
        if out.status == "failed":
            assert out.reason == "failure_frame_on_image" and out.raw_parse is not None
    assert seen["ok"] > 0 and seen["failed"] > 0
    assert item_outcome("e", None, MEDIA_ITEM_ID).status == "missing"


def test_a_small_stratum_is_flagged_insufficient(world: MediaWorld, tmp_path: Path) -> None:
    lake, sample, pid, run_dir, _ = parse_world(world, tmp_path)
    report = build_report(inputs_of(world, lake, sample, pid, run_dir))
    cell = cast("dict[str, Any]", report["fields"])["outcome"]["strata"]["scenario"]["stack"]
    assert cell["insufficient"] is True and cell["n"] < 20
    assert cast("dict[str, Any]", report["fields"])["outcome"]["overall"]["insufficient"] is True
    assert (cell["wilson_lower"], cell["wilson_upper"]) != (1.0, 1.0)  # an interval, not a point


def test_the_sample_digest_covers_the_strata(world: MediaWorld) -> None:
    sample = draw(world, 12)
    other = MediaSample(
        corpus=sample.corpus, n=sample.n, seed=sample.seed, tag=sample.tag,
        pool_size=sample.pool_size, episode_ids=sample.episode_ids,
        strata={e: {**v, "scenario": "x"} for e, v in sample.strata.items()},
    )  # fmt: skip
    assert other.digest() != sample.digest()
    assert all(isinstance(world.truth(e), EpisodeTruth) for e in sample.episode_ids)


# ========================================================================== leave-one-out
def run_loo(world: MediaWorld, tmp_path: Path) -> tuple[Any, ...]:
    lake, sample, pid, run_dir, _ = parse_world(world, tmp_path)
    env, orch = environment(world)
    run_end_to_end(
        lake, sample, pid, world, env, policies_of(None), run_dir, decoder=decoder(),
        families=world.families,
    )  # fmt: skip
    return lake, sample, pid, run_dir, orch


def test_the_source_and_its_family_are_excluded_before_the_top_k_not_trimmed_after(
    world: MediaWorld, tmp_path: Path
) -> None:
    _, sample, _, run_dir, orch = run_loo(world, tmp_path)
    by = events_by(run_dir)
    for eid in sample.episode_ids:
        family = world.families[eid]
        for policy in ("current", "all_soft", "all_hard"):
            plain, loo = by[(eid, policy, "plain")], by[(eid, policy, "loo")]
            fam = by[(eid, policy, "loo_family")]
            assert (plain["n_excluded"], loo["n_excluded"], fam["n_excluded"]) == (0, 1, 2)
            assert eid not in {r["episode_id"] for r in loo["top"]}
            assert not family & {r["episode_id"] for r in fam["top"]}
    first = sample.episode_ids[0]
    sibling = next(iter(world.families[first] - {first}))
    hard = {v: by[(first, "all_hard", v)]["top"] for v in ("plain", "loo", "loo_family")}
    # the variants differ where they must: the source is back under plain; the sibling (same
    # class, in the family) is a candidate under loo and not under loo_family
    assert {r["episode_id"] for r in hard["plain"]} == {first, sibling}
    assert {r["episode_id"] for r in hard["loo"]} == {sibling}
    assert hard["loo_family"] == []
    given = [f is not None for f in orch.filters]  # through the orchestrator's candidate_filter
    assert any(given) and not all(given)


def test_the_exclusion_leaves_a_full_top_k_of_the_rest(world: MediaWorld) -> None:
    from types import SimpleNamespace

    from robosearch.api.media_eval import (
        _ExcludingOrchestrator,  # pyright: ignore[reportPrivateUsage]
    )

    first = sorted(world.truths)[0]
    inner = environment(world)[1]
    plan = SimpleNamespace(hard_filters=(), vector_queries=(object(),), lexical_query=None)
    wrapped = _ExcludingOrchestrator(cast(Any, inner), frozenset({first}))
    got = [c.segment.episode_id for c in wrapped.search(None, plan=plan, top_k=10).candidates]
    assert first not in got and len(got) == 10  # a real top-10 of the rest, not a trimmed 9
    assert got == sorted(world.truths)[1:11]
    with pytest.raises(ValueError, match="candidate filter"):
        wrapped.search(None, plan=plan, candidate_filter=cast(Any, bool))
    assert wrapped.world is world  # everything else is the inner orchestrator's


def test_an_episode_without_a_family_has_loo_family_equal_to_loo(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, run_dir, _ = parse_world(world, tmp_path)
    env, _ = environment(world)
    run_end_to_end(lake, sample, pid, world, env, policies_of(None), run_dir, decoder=decoder())
    by = events_by(run_dir)
    for eid in sample.episode_ids:
        assert by[(eid, "all_hard", "loo_family")]["top"] == by[(eid, "all_hard", "loo")]["top"]
        assert by[(eid, "all_hard", "loo_family")]["n_excluded"] == 1


def test_the_report_states_the_headline_and_the_sanity_check_separately(
    world: MediaWorld, tmp_path: Path
) -> None:
    lake, sample, pid, run_dir, _ = run_loo(world, tmp_path)
    inputs = inputs_of(world, lake, sample, pid, run_dir, e2e=events_by(run_dir), embedding="live")
    report = build_report(inputs)
    e2e = cast("dict[str, Any]", report["end_to_end"])
    assert "leave-one-out class precision" in e2e["headline"]
    assert "variants.plain.hit_source" in e2e["sanity"]
    hard = e2e["policies"]["all_hard"]["variants"]
    assert hard["plain"]["hit_source"]["rate"] == 1.0  # sanity: near 1.0 when not excluded
    assert "hit_source" not in hard["loo"] and "hit_source" not in hard["loo_family"]
    assert hard["loo"]["role"].startswith("headline") and hard["plain"]["role"].startswith("sanity")
    assert hard["loo"]["hit_class"]["rate"] == 1.0 and hard["loo"]["class_precision_at_k"] == 1.0
    assert hard["loo_family"]["no_results"] == 12
    assert hard["loo_family"]["n_with_family_excluded"] == 12
    md = render_markdown(report)
    assert "Headline: leave-one-out class precision@10" in md
    assert "Sanity check only" in md and md.index("Headline") < md.index("Sanity check only")
    assert report_bytes(report) == report_bytes(build_report(inputs))
    lat = cast("dict[str, Any]", report["latency"])
    assert lat["total_sec"]["n"] == 12  # the latency is read from the plain variant
