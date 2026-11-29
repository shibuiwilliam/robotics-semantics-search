"""Tier 2 judge runner with fake ``Judge`` providers: cache, resume, budget, retries, estimates."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._labels.judge import (
    JudgeConfig,
    JudgeItem,
    JudgeRunAbortedError,
    JudgeRunner,
    JudgeRunNotConfirmedError,
    StrataConfig,
    open_cache,
    plan_to_items,
    sample_pairs,
)
from robosearch.ltr._labels.judge_cache import JudgmentCache, Tier2Qrels
from robosearch.ltr._labels.judge_prompt import (
    PROMPT_VERSION,
    VARIANTS,
    JudgeInput,
    PromptOptions,
    prompt_version_of,
)
from robosearch.providers.api_guard import ModelPrice, PriceTable
from robosearch.providers.base import JudgeRequest, JudgeVerdict
from robosearch.providers.mock import MockJudge
from robosearch.schemas import SegmentDocument
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from robosearch.settings import Tier
from tests.unit.ltr.test_judge_support import FakeJudge, grade_of_text

QUERY = "Grasp slip on a metal cylinder"
FIXED = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


def make_items(
    segments: list[SegmentDocument],
    n: int,
    *,
    query: str = QUERY,
    options: PromptOptions | None = None,
) -> list[JudgeItem]:
    opts = options or PromptOptions()
    return [
        JudgeItem(JudgeInput.from_segment(query, segments[i], opts), stratum="top")
        for i in range(n)
    ]


def make_runner(
    root: Path,
    judge: FakeJudge | MockJudge,
    *,
    prices: PriceTable | None = None,
    prompt_version: str | None = None,
    **cfg: object,
) -> JudgeRunner:
    config = JudgeConfig.model_validate(cfg)
    if prompt_version is None:
        cache = open_cache(judge.info, config, root=root)
    else:
        cache = open_cache(judge.info, config, root=root, prompt_version=prompt_version)
    return JudgeRunner(
        judge, cache, config, prices=prices, announce=lambda _msg: None, clock=lambda: FIXED
    )


def invalid(grade: object) -> JudgeVerdict:
    return JudgeVerdict.model_construct(grade=grade, rationale="x", usage=None)


# ----------------------------------------------------------------------------- cache + resume
def test_cache_hit_costs_zero_provider_calls(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 6)
    j1 = FakeJudge()
    r1 = make_runner(tmp_path, j1).run(items)
    assert j1.n_calls == 6 and r1.n_judged == 6 and r1.n_cached == 0
    assert r1.stopped_reason == "completed"

    j2 = FakeJudge()
    r2 = make_runner(tmp_path, j2).run(items)
    assert j2.n_calls == 0
    assert r2.n_cached == 6 and r2.n_judged == 0 and r2.n_calls == 0


def test_partial_cache_and_resume_give_identical_results(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 8)
    stop = FakeJudge()
    first = make_runner(tmp_path / "resumed", stop, max_calls=3).run(items)
    assert first.stopped_reason == "max_calls"
    assert (first.n_judged, first.n_not_attempted, stop.n_calls) == (3, 5, 3)

    rest = FakeJudge()
    second = make_runner(tmp_path / "resumed", rest).run(items)
    assert rest.n_calls == 5 and second.n_cached == 3 and second.n_judged == 5

    whole = FakeJudge()
    make_runner(tmp_path / "whole", whole).run(items)
    a = Tier2Qrels.from_cache(open_cache(stop.info, JudgeConfig(), root=tmp_path / "resumed"))
    b = Tier2Qrels.from_cache(open_cache(whole.info, JudgeConfig(), root=tmp_path / "whole"))
    assert dict(a.items()) == dict(b.items()) and a.n_graded == 8
    for item in items:
        assert a.grade(item.input.query_hash, item.input.segment_id) == grade_of_text(
            item.input.to_request().candidate_caption
        )


def test_rerun_after_complete_run_is_identical_and_free(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 5)
    judge = FakeJudge()
    runner = make_runner(tmp_path, judge)
    runner.run(items)
    before = dict(Tier2Qrels.from_cache(runner.cache).items())
    runner.run(items)
    after = dict(Tier2Qrels.from_cache(runner.cache).items())
    assert before == after and judge.n_calls == 5
    assert len(runner.cache.path.read_text().splitlines()) == 5  # nothing re-appended


def test_duplicate_pairs_in_one_run_are_judged_once(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 3)
    judge = FakeJudge()
    report = make_runner(tmp_path, judge).run(items + items)
    assert judge.n_calls == 3 and report.n_requested == 3


def test_partition_isolation_model_revision_prompt_and_options(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 4)
    make_runner(tmp_path, FakeJudge()).run(items)

    cases: list[tuple[str, FakeJudge, FakeJudge, dict[str, Any], PromptOptions]] = [
        ("revision", FakeJudge(revision="r2"), FakeJudge(revision="r2"), {}, PromptOptions()),
        ("model", FakeJudge(model="other"), FakeJudge(model="other"), {}, PromptOptions()),
        (
            "options",
            FakeJudge(),
            FakeJudge(),
            {"prompt": {"include_caption_ja": True}},
            PromptOptions(include_caption_ja=True),
        ),
        (
            "variant",
            FakeJudge(),
            FakeJudge(),
            {"prompt": {"variant": "v3a"}},
            PromptOptions(variant="v3a"),
        ),
    ]
    for label, judge, again, kwargs, opts in cases:
        run_items = make_items(fixture_segments, 4, options=opts)
        report = make_runner(tmp_path, judge, **kwargs).run(run_items)
        assert judge.n_calls == 4, f"{label}: a changed partition must not hit the old cache"
        assert report.n_cached == 0
        make_runner(tmp_path, again, **kwargs).run(run_items)  # same partition again: free
        assert again.n_calls == 0, label
    # a bumped prompt version is its own partition too
    bumped = FakeJudge()
    make_runner(tmp_path, bumped, prompt_version="tier2-judge-v999").run(items)
    assert bumped.n_calls == 4
    bumped_again = FakeJudge()
    make_runner(tmp_path, bumped_again, prompt_version="tier2-judge-v999").run(items)
    assert bumped_again.n_calls == 0
    # the original partition is untouched
    probe = FakeJudge()
    make_runner(tmp_path, probe).run(items)
    assert probe.n_calls == 0


def test_judgments_record_identity_stratum_and_rationale(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 2)
    runner = make_runner(tmp_path, FakeJudge(revision="rev-9"))
    runner.run(items)
    got = runner.cache.get(items[0].input.query_hash, items[0].input.segment_id)
    assert got is not None
    assert got.status == "ok" and got.stratum == "top" and got.rationale == "fake rationale"
    assert got.judge_model == "fake-judge" and got.judge_revision == "rev-9"
    assert got.prompt_version == runner.cache.identity.prompt_version == PROMPT_VERSION
    assert got.timestamp == FIXED and got.attempts == 1


def test_cache_prompt_version_follows_the_configured_variant(tmp_path: Path) -> None:
    judge = FakeJudge()
    for variant in VARIANTS:
        cache = open_cache(
            judge.info, JudgeConfig.model_validate({"prompt": {"variant": variant}}), root=tmp_path
        )
        assert cache.identity.prompt_version == prompt_version_of(variant)
    # an explicit prompt_version still wins (used by the partition-isolation tests)
    explicit = open_cache(judge.info, JudgeConfig(), root=tmp_path, prompt_version="pv-explicit")
    assert explicit.identity.prompt_version == "pv-explicit"


def test_request_sent_to_the_judge(tmp_path: Path, fixture_segments: list[SegmentDocument]) -> None:
    judge = FakeJudge()
    make_runner(tmp_path, judge).run(make_items(fixture_segments, 1))
    req: JudgeRequest = judge.requests[0]
    assert req.query == QUERY and req.frames == () and req.facts is not None
    assert "4 =" not in req.candidate_caption  # the caption is the factual rendering only
    assert fixture_segments[0].auto_caption_en in req.candidate_caption
    assert req.prompt is not None and "4 =" in req.prompt and QUERY in req.prompt
    assert req.candidate_caption in req.prompt


def test_mock_judge_end_to_end(tmp_path: Path, fixture_segments: list[SegmentDocument]) -> None:
    mock = MockJudge()
    items = make_items(fixture_segments, 10)
    runner = make_runner(tmp_path, mock)
    report = runner.run(items)
    assert report.n_judged == 10 and report.n_failed == 0
    qrels = Tier2Qrels.from_cache(runner.cache)
    assert all(0 <= g <= 4 for _, g in qrels.items())
    again = make_runner(tmp_path, MockJudge()).run(items)
    assert again.n_cached == 10 and again.n_calls == 0


def test_plan_to_items_records_strata(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    by_id = {s.segment_id: s for s in fixture_segments}
    ranked = [(s.segment_id, 1.0 - 0.01 * i) for i, s in enumerate(fixture_segments)]
    plan = sample_pairs(
        {"q1": ranked},
        StrataConfig(top=3, mid=2, hard_negative=2),
        seed=4,
        is_hard_negative=lambda _q, sid: by_id[sid].params.task_success is False,
    )
    items = plan_to_items(plan, {"q1": QUERY}, by_id.__getitem__, PromptOptions())
    assert [i.stratum for i in items] == [p.stratum for p in plan.pairs]
    assert all(i.query_id == "q1" for i in items)
    runner = make_runner(tmp_path, FakeJudge())
    runner.run(items)
    for item, pair in zip(items, plan.pairs, strict=True):
        got = runner.cache.get(item.input.query_hash, pair.segment_id)
        assert got is not None and got.stratum == pair.stratum and got.query_id == "q1"


# ----------------------------------------------------------------------------- budget / limits
def test_budget_error_aborts_cleanly_and_leaves_a_valid_cache(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    def behaviour(req: JudgeRequest, n: int) -> JudgeVerdict:
        if n == 4:
            raise BudgetExceededError("budget exhausted: $5.00 cap")
        return JudgeVerdict(grade=grade_of_text(req.candidate_caption), rationale="ok")

    items = make_items(fixture_segments, 6)
    judge = FakeJudge(behaviour=behaviour)
    runner = make_runner(tmp_path, judge)
    with pytest.raises(BudgetExceededError, match="budget exhausted") as info:
        runner.run(items)
    notes = "\n".join(getattr(info.value, "__notes__", []))
    assert "judge run aborted" in notes and "3 judged" in notes
    rep = runner.last_report
    assert rep is not None and rep.stopped_reason == "budget_exceeded"
    assert rep.n_judged == 3 and rep.n_failed == 0 and "budget exhausted" in (rep.error or "")
    assert judge.n_calls == 4, "budget errors are never retried"

    fresh = JudgmentCache(tmp_path, runner.cache.identity)
    scan = fresh.refresh()
    assert scan.n_valid == 3 and scan.n_corrupt == 0 and not scan.torn_tail
    assert fresh.get(items[3].input.query_hash, items[3].input.segment_id) is None

    healthy = FakeJudge()
    resumed = make_runner(tmp_path, healthy).run(items)
    assert healthy.n_calls == 3 and resumed.n_cached == 3 and resumed.stopped_reason == "completed"


def test_api_not_allowed_aborts_without_retry(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    def behaviour(_req: JudgeRequest, _n: int) -> JudgeVerdict:
        raise ApiNotAllowedError("ROBOSEARCH_ALLOW_API is not set")

    judge = FakeJudge(behaviour=behaviour)
    runner = make_runner(tmp_path, judge, max_retries=5)
    with pytest.raises(ApiNotAllowedError, match="ROBOSEARCH_ALLOW_API"):
        runner.run(make_items(fixture_segments, 3))
    assert judge.n_calls == 1
    assert runner.last_report is not None
    assert runner.last_report.stopped_reason == "api_not_allowed"
    assert runner.last_report.n_failed == 0


def test_max_calls_stops_cleanly_and_counts_retries(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 5)
    exact = FakeJudge()
    done = make_runner(tmp_path / "a", exact, max_calls=5).run(items)
    assert done.stopped_reason == "completed" and exact.n_calls == 5

    short = FakeJudge()
    stopped = make_runner(tmp_path / "b", short, max_calls=4).run(items)
    assert stopped.stopped_reason == "max_calls" and short.n_calls == 4
    assert stopped.n_judged == 4 and stopped.n_not_attempted == 1

    # retries count against max_calls and an unresolved pair is NOT recorded as failed
    bad = FakeJudge(behaviour=lambda _r, _n: invalid(9))
    runner = make_runner(tmp_path / "c", bad, max_calls=2, max_retries=2)
    rep = runner.run(items)
    assert bad.n_calls == 2 and rep.stopped_reason == "max_calls"
    assert rep.n_failed == 0 and rep.n_judged == 0
    assert not runner.cache.path.exists()


# ----------------------------------------------------------------------------- dry run
def test_dry_run_estimate_after_cache_and_without_calls(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 6)
    make_runner(tmp_path, FakeJudge()).run(items[:2])  # 2 cached
    judge = FakeJudge()
    messages: list[str] = []
    config = JudgeConfig(est_output_tokens_per_call=50)
    runner = JudgeRunner(
        judge, open_cache(judge.info, config, root=tmp_path), config, announce=messages.append
    )
    rep = runner.run(items, dry_run=True)
    est = rep.estimate
    assert est is not None and judge.n_calls == 0 and rep.n_calls == 0
    assert est.n_pairs == 6 and est.n_cached == 2 and est.n_calls == 4
    assert est.est_output_tokens == 4 * 50
    assert est.est_input_tokens == sum(it.input.approx_input_tokens() for it in items[2:])
    assert est.est_input_tokens > 0
    assert est.est_cost_usd == 0.0  # mock tier never spends
    assert est.as_dict().keys() >= {
        "n_calls",
        "est_input_tokens",
        "est_output_tokens",
        "est_cost_usd",
    }
    assert messages and "4 call" in messages[0]
    assert rep.stopped_reason == "dry_run"
    assert len(runner.cache.path.read_text().splitlines()) == 2  # nothing written


def test_public_estimate_applies_the_cache(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 5)
    runner = make_runner(tmp_path, FakeJudge())
    runner.run(items[:3])
    est = make_runner(tmp_path, FakeJudge()).estimate(items + items[:1])
    assert (est.n_pairs, est.n_cached, est.n_calls) == (5, 3, 2)
    assert est.est_output_tokens == 2 * JudgeConfig().est_output_tokens_per_call
    assert est.est_input_tokens == sum(it.input.approx_input_tokens() for it in items[3:])


def test_estimate_cost_unknown_price_is_none_and_priced_is_computed(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 4)
    api = FakeJudge(model="m-api", tier=Tier.API, provider="gemini_api")
    unknown = make_runner(tmp_path / "u", api, prices=PriceTable(models={})).estimate(items)
    assert unknown.est_cost_usd is None and unknown.n_calls == 4
    assert unknown.requires_confirmation is True  # unknown cost must be confirmed by a human
    assert "unknown" in unknown.summary()

    table = PriceTable(
        models={"gemini_api/m-api": ModelPrice(input_usd_per_mtok=2.0, output_usd_per_mtok=10.0)}
    )
    priced = make_runner(tmp_path / "p", api, prices=table).estimate(items)
    expected = (priced.est_input_tokens * 2.0 + priced.est_output_tokens * 10.0) / 1_000_000
    assert priced.est_cost_usd == pytest.approx(expected)
    assert priced.requires_confirmation is False
    assert math.isfinite(priced.est_cost_usd or math.nan)


def test_estimate_requires_confirmation_above_one_thousand_calls(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    api = FakeJudge(model="m-api", tier=Tier.API, provider="gemini_api")
    table = PriceTable(
        models={"gemini_api/m-api": ModelPrice(input_usd_per_mtok=0.0, output_usd_per_mtok=0.0)}
    )
    runner = make_runner(tmp_path, api, prices=table)
    seg = fixture_segments[0]
    many = [
        JudgeItem(JudgeInput.from_segment(f"query number {i}", seg, PromptOptions()))
        for i in range(1001)
    ]
    assert runner.estimate(many).requires_confirmation is True
    assert runner.estimate(many[:1000]).requires_confirmation is False


def test_api_tier_run_needs_explicit_confirmation_when_cost_unknown(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 2)
    api = FakeJudge(model="m-api", tier=Tier.API, provider="gemini_api")
    runner = make_runner(tmp_path, api, prices=PriceTable(models={}))
    with pytest.raises(JudgeRunNotConfirmedError, match="confirm"):
        runner.run(items)
    assert api.n_calls == 0
    report = runner.run(items, confirmed=True)
    assert api.n_calls == 2 and report.n_judged == 2


# ----------------------------------------------------------------------------- bad outputs
@pytest.mark.parametrize("bad_grade", [5, 9, -1, True, 2.0, "3", None])
def test_out_of_range_or_mistyped_grades_fail_never_clamped(
    tmp_path: Path, fixture_segments: list[SegmentDocument], bad_grade: object
) -> None:
    judge = FakeJudge(behaviour=lambda _r, _n: invalid(bad_grade))
    runner = make_runner(tmp_path, judge, max_retries=2)
    rep = runner.run(make_items(fixture_segments, 1))
    assert judge.n_calls == 3  # first attempt + max_retries
    assert rep.n_failed == 1 and rep.n_judged == 0
    item = make_items(fixture_segments, 1)[0].input
    got = runner.cache.get(item.query_hash, item.segment_id)
    assert got is not None and got.status == "failed" and got.grade is None
    assert got.attempts == 3 and got.error
    assert Tier2Qrels.from_cache(runner.cache).n_graded == 0


@pytest.mark.parametrize("max_retries", [0, 1, 2, 4])
def test_retry_loop_makes_exactly_max_retries_plus_one_attempts(
    tmp_path: Path, fixture_segments: list[SegmentDocument], max_retries: int
) -> None:
    def behaviour(_r: JudgeRequest, _n: int) -> JudgeVerdict:
        raise StructuredOutputError("not json", attempts=3, last_raw_output="oops")

    judge = FakeJudge(behaviour=behaviour)
    rep = make_runner(tmp_path, judge, max_retries=max_retries).run(make_items(fixture_segments, 1))
    assert judge.n_calls == max_retries + 1
    assert rep.n_failed == 1 and rep.n_calls == max_retries + 1


def test_recovery_within_the_retry_budget_records_ok_with_attempts(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    def behaviour(req: JudgeRequest, n: int) -> JudgeVerdict:
        if n <= 2:
            raise StructuredOutputError("bad", attempts=1)
        return JudgeVerdict(grade=3, rationale="third time lucky")

    judge = FakeJudge(behaviour=behaviour)
    runner = make_runner(tmp_path, judge, max_retries=2)
    rep = runner.run(make_items(fixture_segments, 1))
    item = make_items(fixture_segments, 1)[0].input
    got = runner.cache.get(item.query_hash, item.segment_id)
    assert got is not None and got.status == "ok" and got.grade == 3 and got.attempts == 3
    assert rep.n_judged == 1 and rep.n_failed == 0

    one_short = FakeJudge(behaviour=behaviour)
    rep2 = make_runner(tmp_path / "x", one_short, max_retries=1).run(
        make_items(fixture_segments, 1)
    )
    assert rep2.n_failed == 1 and one_short.n_calls == 2


def test_failed_pairs_are_retried_on_resume_unless_disabled(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    items = make_items(fixture_segments, 3)
    broken = FakeJudge(behaviour=lambda _r, _n: invalid(11))
    make_runner(tmp_path, broken, max_retries=0).run(items)
    assert broken.n_calls == 3

    skip = FakeJudge()
    rep = make_runner(tmp_path, skip, max_retries=0, retry_failed=False).run(items)
    assert skip.n_calls == 0 and rep.n_cached == 3

    healthy = FakeJudge()
    rep2 = make_runner(tmp_path, healthy, max_retries=0).run(items)
    assert healthy.n_calls == 3 and rep2.n_judged == 3
    qrels = Tier2Qrels.from_cache(open_cache(healthy.info, JudgeConfig(), root=tmp_path))
    assert qrels.n_graded == 3 and qrels.n_failed == 0


def test_consecutive_provider_failures_abort_the_run(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    def behaviour(_r: JudgeRequest, _n: int) -> JudgeVerdict:
        raise ProviderUnavailableError("model weights absent")

    judge = FakeJudge(behaviour=behaviour)
    runner = make_runner(tmp_path, judge, max_retries=0, abort_after_consecutive_failures=3)
    with pytest.raises(JudgeRunAbortedError, match="consecutive") as info:
        runner.run(make_items(fixture_segments, 8))
    assert info.value.report.n_failed == 3 and judge.n_calls == 3
    assert runner.last_report is info.value.report
    assert runner.last_report is not None
    assert runner.last_report.stopped_reason == "consecutive_failures"


def test_success_resets_the_consecutive_failure_counter(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    def behaviour(req: JudgeRequest, n: int) -> JudgeVerdict:
        if n % 3 != 0:
            raise ProviderUnavailableError("flaky")
        return JudgeVerdict(grade=1, rationale="fine")

    judge = FakeJudge(behaviour=behaviour)
    rep = make_runner(tmp_path, judge, max_retries=0, abort_after_consecutive_failures=3).run(
        make_items(fixture_segments, 9)
    )
    assert rep.stopped_reason == "completed" and rep.n_judged == 3 and rep.n_failed == 6


def test_unexpected_exceptions_propagate_with_a_report_and_a_valid_cache(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    def behaviour(req: JudgeRequest, n: int) -> JudgeVerdict:
        if n == 3:
            raise RuntimeError("bug in the harness")
        return JudgeVerdict(grade=2, rationale="r")

    runner = make_runner(tmp_path, FakeJudge(behaviour=behaviour))
    with pytest.raises(RuntimeError, match="bug in the harness"):
        runner.run(make_items(fixture_segments, 5))
    assert runner.last_report is not None and runner.last_report.n_judged == 2
    assert runner.last_report.stopped_reason == "error"
    assert JudgmentCache(tmp_path, runner.cache.identity).refresh().n_valid == 2


def test_rationale_is_stored_stripped_and_bounded(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    long_text = "  " + "z" * 5000 + "  "
    judge = FakeJudge(behaviour=lambda _r, _n: JudgeVerdict(grade=1, rationale=long_text))
    runner = make_runner(tmp_path, judge)
    runner.run(make_items(fixture_segments, 1))
    item = make_items(fixture_segments, 1)[0].input
    got = runner.cache.get(item.query_hash, item.segment_id)
    assert got is not None and got.rationale == "z" * len(got.rationale)
    assert 0 < len(got.rationale) <= 1000
