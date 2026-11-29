"""Tier 3 labels and training-set builder (ADR-0008 D-2 to D-6) through the labeler facade."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr.feature_logger import FeatureLogger, iter_training_frames, read_query_log
from robosearch.ltr.labeler import (
    Propensity,
    Tier3Build,
    Tier3Inputs,
    build_tier3_set,
    feedback_grades,
)
from robosearch.schemas.feedback import (
    EntryPoint,
    FeedbackAction,
    FeedbackEvent,
    ImpressionItem,
    ImpressionRecord,
)
from robosearch.schemas.ltr import RankingProfile, feature_names
from tests.unit.ltr.test_feature_logger_support import make_world
from tests.unit.ltr.test_tier3_support import (
    CORPUS,
    CUTOFF,
    PROFILE,
    T0,
    LoggedQuery,
    click_world,
    concat,
    episode_in,
    event,
    logged_query,
    segment,
    tier3_config,
)

GAIN = (0, 1, 3, 15, 63)
A = FeedbackAction
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "phase4"
E = [episode_in("train", i) for i in range(10)]
S = [segment(e) for e in E]


def _build(inputs: Tier3Inputs, **kwargs: Any) -> Tier3Build:
    options: dict[str, Any] = {
        "training_corpus": CORPUS,
        "cutoff": CUTOFF,
        "label_gain": GAIN,
        "gate_corpora": (),  # no gate set is registered in these synthetic logs
        "gate_episode_ids": (),
    }
    cfg = kwargs.pop("cfg", None) or tier3_config()
    profile = kwargs.pop("profile", PROFILE)
    options.update(kwargs)
    return build_tier3_set(inputs, profile, cfg, **options)


def _rows(build: Tier3Build) -> dict[str, tuple[int, int]]:
    """``{episode: (grade, rrf position)}`` of a build with one row per candidate episode."""
    ts = build.training_set
    assert ts is not None and ts.rank_pre is not None
    return {
        str(e): (int(g), int(r)) for e, g, r in zip(ts.episode_ids, ts.y, ts.rank_pre, strict=True)
    }


def _one(events: list[FeedbackEvent], query: LoggedQuery | None = None) -> Tier3Inputs:
    return concat([query or logged_query("q1", S[:5], not_shown=S[5:7])], events)


# ------------------------------------------------------------------------------------- grades
def test_grade_map_and_maximum_over_events() -> None:
    events = [
        event("q1", S[0], A.play, 2.0),  # exactly the threshold counts
        event("q1", S[1], A.play, 1.999),  # shorter play: no action
        event("q1", S[2], A.play, 3.0),
        event("q1", S[2], A.bookmark),  # max(1, 2), never 3
        event("q1", S[3], A.export),
        event("q1", S[3], A.bookmark),
        event("q1", S[3], A.play, 30.0),  # max(4, 2, 1), never the sum
    ]
    build = _build(_one(events))
    rows = _rows(build)
    assert {e: rows[e][0] for e in E[:5]} == {E[0]: 1, E[1]: 0, E[2]: 2, E[3]: 4, E[4]: 0}
    assert build.grade_counts == {0: 2, 1: 1, 2: 1, 4: 1}


def test_never_shown_candidates_are_excluded_not_negatives() -> None:
    build = _build(_one([event("q1", S[0], A.play)]))
    assert set(_rows(build)) == set(E[:5])  # E[5], E[6] were logged but never displayed
    assert build.n_rows == 5


def test_replayed_events_do_not_change_a_label_and_are_counted() -> None:
    play = event("q1", S[0], A.play, 0.5, event_id="a" * 32)
    conflicting = event(
        "q1", S[0], A.export, at=T0 + timedelta(hours=1), event_id="a" * 32
    )  # the same id later: the first one wins
    other = event("q1", S[1], A.bookmark)
    build = _build(_one([conflicting, play, other, other]))
    assert _rows(build)[E[0]][0] == 0
    assert _rows(build)[E[1]][0] == 2
    assert build.exclusions.events_duplicate == 2


def test_orphan_and_not_displayed_events_are_counted() -> None:
    events = [
        event("q1", S[0], A.play),
        event("q1", S[5], A.export),  # logged candidate, never displayed
        event("nobody", S[0], A.export),
    ]
    build = _build(_one(events))
    assert build.exclusions.events_not_displayed == 1
    assert build.exclusions.events_without_impression == 1
    assert set(_rows(build)) == set(E[:5])


def test_grades_of_the_contract_fixtures() -> None:
    events = [
        FeedbackEvent.model_validate_json(line)
        for line in (FIXTURES / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    cfg = tier3_config()
    grades = feedback_grades(events, cfg.grades, cfg.min_play_sec)
    seg_a = "01JDK3M9Q2R7T5V8X1ZB4C6D0A:sliding_2s:0001"
    seg_b = "01JDK3M9Q2R7T5V8X1ZB4C6D0B:event_phase:0003"
    seg_c = "01JDK3M9Q2R7T5V8X1ZB4C6D0C:sliding_6s:0000"
    assert grades[("fixture-query-0001", seg_b)] == 1  # play 3.5 s
    assert grades[("fixture-query-0001", seg_a)] == 4  # export
    assert grades[("760f6e682144fb8dacd8112c2a2c45d0", seg_a)] == 0  # play 1.25 s
    assert grades[("760f6e682144fb8dacd8112c2a2c45d0", seg_b)] == 2  # bookmark
    assert grades[("84f4c9927a9778d39ce6c4e8ad4616ee", seg_c)] == 2  # max(play 2.0, bookmark)
    impressions = [
        ImpressionRecord.model_validate_json(line)
        for line in (FIXTURES / "impressions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert impressions  # without frames every one of the profile's is unjoinable, and counted
    build = _build(
        Tier3Inputs(impressions=impressions, events=events, queries=[], frames=[]),
        training_corpus="fixture",
    )
    mine = {i.query_id for i in impressions if i.ranking_profile is PROFILE}
    assert build.exclusions.queries_without_query_record == len(mine) > 0
    assert build.status == "insufficient_feedback" and build.training_set is None


def test_queries_without_a_pair_are_not_used() -> None:
    queries = [
        logged_query("none", S[:4]),
        logged_query("all", S[:3]),
        logged_query("ok", S[:3]),
    ]
    events = [event("all", s, A.bookmark) for s in S[:3]] + [event("ok", S[1], A.play)]
    build = _build(concat(queries, events))
    assert build.query_ids == ("ok",)
    assert build.n_queries == 1
    assert build.exclusions.queries_without_pair == 2


# --------------------------------------------------------------------------- ranks and weights
def test_weights_use_the_displayed_rank_and_are_clipped() -> None:
    shown = [segment(episode_in("train", i)) for i in range(14)]
    queries = [logged_query("deep", shown), logged_query("top", S[:3])]
    events = [event("deep", shown[13], A.play), event("top", S[0], A.play)]
    s1 = tier3_config(weighting={"scheme": "S1"})
    build = _build(concat(queries, events), cfg=s1)
    ts = build.training_set
    assert ts is not None and ts.weights is not None and build.weights is not None
    positive = {
        str(q): float(w) for q, w, g in zip(ts.query_ids, ts.weights, ts.y, strict=True) if g > 0
    }
    # rank 14 clips to 10, rank 1 weighs 1; mean positive weight 1 after self-normalisation
    assert positive == pytest.approx({"deep": 10 / 5.5, "top": 1 / 5.5})
    assert build.weights.n_clipped_positives == 1
    assert build.weights.max_ips_weight == 10.0
    np.testing.assert_array_equal(ts.weights[ts.y == 0], 1.0)


def test_rank_pre_is_the_rrf_position_and_model_ranks_are_never_read() -> None:
    rrf = [0.1, 0.5, 0.3, 0.9, 0.2]
    events = [event("q1", S[2], A.play)]

    def build(model_rank: list[int]) -> Tier3Build:
        query = logged_query("q1", S[:4], not_shown=S[4:5], rrf=rrf, model_rank=model_rank)
        return _build(concat([query], events))

    first = build([1, 2, 3, 4, 5])
    rows = _rows(first)
    # RRF order over ALL logged candidates: S3 (0.9) 1, S1 2, S2 3, S4 (never shown) 4, S0 5
    assert {e: rows[e][1] for e in E[:4]} == {E[3]: 1, E[1]: 2, E[2]: 3, E[0]: 5}
    ts = first.training_set
    assert ts is not None
    assert list(ts.episode_ids) == [E[3], E[1], E[2], E[0]]  # training order: RRF
    permuted = build([5, 3, 1, 2, 4])
    assert permuted.training_set is not None
    assert permuted.training_set.fingerprint() == ts.fingerprint()


def test_features_are_exactly_the_logged_ones() -> None:
    query = logged_query("q1", S[:4])
    build = _build(concat([query], [event("q1", S[0], A.play)]))
    ts = build.training_set
    assert ts is not None
    assert ts.feature_names == feature_names()
    logged = dict(zip(query.frame.candidate_ids, query.frame.features, strict=True))
    for episode, row in zip(ts.episode_ids, ts.X, strict=True):
        np.testing.assert_array_equal(row, logged[segment(str(episode))])


@pytest.mark.parametrize("scheme", ["S0", "S1", "S2", "S3"])
def test_scheme_shapes_through_the_builder(scheme: str) -> None:
    queries = [logged_query("q1", S[:5]), logged_query("q2", S[2:6])]
    events = [event("q1", S[0], A.play), event("q1", S[1], A.export), event("q2", S[4], A.play)]
    build = _build(concat(queries, events), cfg=tier3_config(weighting={"scheme": scheme}))
    ts = build.training_set
    assert ts is not None and build.scheme == scheme
    assert build.n_queries == 2 and build.n_rows == 9  # before any S3 splitting
    assert set(ts.splits) == {"train"}
    if scheme == "S3":
        assert list(ts.query_order()) == ["q1#0", "q1#1", "q2#0"]
        assert list(ts.group_sizes()) == [4, 4, 4]  # one positive + the grade-0 rows
        assert all(int((g > 0).sum()) == 1 for g in ts.by_query(ts.y).values())
    else:
        assert list(ts.query_order()) == ["q1", "q2"]
        assert list(ts.group_sizes()) == [5, 4]


# ---------------------------------------------------------------------------------- exclusions
def test_rank_mismatch_excludes_the_query() -> None:
    good = logged_query("good", S[:4])
    bad = logged_query("bad", S[:4])
    swapped = bad.frame.rank_displayed.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    ghost = logged_query("ghost", S[:3], not_shown=S[3:4])
    claimed = ghost.frame.rank_displayed.copy()
    claimed[3] = 4  # the feature log says displayed, the impression does not
    queries = [
        good,
        replace(bad, frame=replace(bad.frame, rank_displayed=swapped)),
        replace(ghost, frame=replace(ghost.frame, rank_displayed=claimed)),
    ]
    events = [event(q, S[0], A.play) for q in ("good", "bad", "ghost")]
    build = _build(concat(queries, events))
    assert build.query_ids == ("good",)
    assert build.exclusions.queries_rank_mismatch == 2


def test_a_null_logged_rank_takes_the_impression_rank() -> None:
    query = logged_query("q1", S[:4])
    unset = np.zeros_like(query.frame.rank_displayed)  # finalize never ran
    build = _build(
        concat(
            [replace(query, frame=replace(query.frame, rank_displayed=unset))],
            [event("q1", S[3], A.play)],
        )
    )
    ts = build.training_set
    assert ts is not None and build.weights is not None
    assert build.weights.max_ips_weight == 4.0  # displayed rank 4


def test_unjoinable_queries_are_counted() -> None:
    queries = [logged_query(q, S[:3]) for q in ("ok", "norec", "noframe", "partial", "profile")]
    events = [event(q.impression.query_id, S[0], A.play) for q in queries]
    inputs = concat(queries, events)
    partial = queries[3].frame
    keep = np.arange(2)
    other = logged_query("profile", S[:3], profile=RankingProfile.scene_discovery)
    frames = [
        queries[0].frame,
        queries[1].frame,
        replace(
            partial,
            candidate_ids=partial.candidate_ids[:2],
            features=partial.features[keep],
            rank_pre_postprocess=partial.rank_pre_postprocess[keep],
            rank_displayed=partial.rank_displayed[keep],
            weights=partial.weights[keep],
        ),
        queries[4].frame,
    ]
    records = [queries[0].record, queries[2].record, queries[3].record, other.record]
    build = _build(replace(inputs, frames=frames, queries=records))
    assert build.query_ids == ("ok",)
    assert build.exclusions.queries_without_query_record == 1
    assert build.exclusions.queries_missing_features == 2
    assert build.exclusions.queries_profile_mismatch == 1


def test_bad_episode_ids_exclude_the_query() -> None:
    wrong = logged_query("wrong", S[:3])
    items = (
        wrong.impression.items[0].model_copy(update={"episode_id": E[9]}),
        *wrong.impression.items[1:],
    )
    wrong = replace(wrong, impression=wrong.impression.model_copy(update={"items": items}))
    example = logged_query("example", S[:3], example="not-a-segment-id")
    queries = [wrong, example]
    events = [event(q.impression.query_id, S[0], A.play) for q in queries]
    build = _build(concat(queries, events))
    assert build.exclusions.queries_bad_episode_id == 2 and build.n_queries == 0


def test_other_profile_corpus_and_gate_impressions_are_excluded() -> None:
    queries = [
        logged_query("ok", S[:3]),
        logged_query("other-corpus", S[:3], corpus="elsewhere"),
        logged_query("gate", S[:3], corpus="gate-v1"),
        logged_query("scene", S[:3], profile=RankingProfile.scene_discovery),
    ]
    events = [event(q.impression.query_id, S[0], A.play) for q in queries]
    build = _build(concat(queries, events), gate_corpora={"gate-v1"})
    assert build.query_ids == ("ok",)
    assert build.exclusions.impressions_other_corpus == 1
    assert build.exclusions.impressions_gate_corpus == 1
    assert build.exclusions.events_without_impression == 0
    scene = _build(concat(queries, events), profile=RankingProfile.scene_discovery)
    assert scene.query_ids == ("scene",)


def test_training_on_a_gate_corpus_is_refused() -> None:
    with pytest.raises(ValueError, match="gate corpus"):
        _build(_one([]), gate_corpora={CORPUS})


def test_candidates_of_seed_example_gate_and_held_out_episodes_are_dropped() -> None:
    val, test = segment(episode_in("val", 0)), segment(episode_in("test", 0))
    shown = [S[0], S[1], S[2], S[3], val, test, S[4]]
    query = logged_query("q1", shown, example=segment(E[1], 7))
    events = [event("q1", s, A.export) for s in (S[1], S[2], S[3], val, test)]
    events.append(event("q1", S[0], A.play))
    build = _build(concat([query], events, seeds={"q1": E[2]}), gate_episode_ids={E[3]})
    assert set(_rows(build)) == {E[0], E[4]}
    ex = build.exclusions
    assert (ex.items_example_episode, ex.items_seed_episode) == (1, 1)
    assert (ex.items_gate_episode, ex.items_heldout_fold) == (1, 2)
    ts = build.training_set
    assert ts is not None and ts.seed_episode_ids is not None
    assert set(ts.seed_episode_ids) == {E[2]}  # the simulator's seed
    assert set(build.episode_ids) == {E[0], E[1], E[2], E[4]}  # lineage: candidates + context
    # the remaining ranks are the DISPLAYED ones (never renumbered): positives at rank 1 only
    assert build.weights is not None and build.weights.max_ips_weight == 1.0


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("role", ["example", "seed"])
def test_queries_derived_from_held_out_episodes_are_never_trained_on(split: Any, role: str) -> None:
    held_out = episode_in(split, 1)
    example = segment(held_out) if role == "example" else None
    query = logged_query("q1", S[:3], example=example)
    seeds = {"q1": held_out} if role == "seed" else {}
    build = _build(concat([query], [event("q1", S[0], A.play)], seeds=seeds))
    assert build.n_queries == 0
    assert build.exclusions.queries_heldout_seed == 1


def test_gate_seed_query_is_excluded() -> None:
    query = logged_query("q1", S[:3], example=segment(E[8]))
    build = _build(concat([query], [event("q1", S[0], A.play)]), gate_episode_ids={E[8]})
    assert build.exclusions.queries_gate_seed == 1 and build.n_queries == 0


def test_cutoff_ignores_later_records() -> None:
    cutoff = T0 + timedelta(hours=1)
    early = logged_query("early", S[:3])
    late = logged_query("late", S[:3], at=cutoff + timedelta(seconds=1))
    rewrite = early.impression.model_copy(
        update={"timestamp": cutoff + timedelta(hours=1), "corpus_name": "elsewhere"}
    )
    events = [
        event("early", S[1], A.play),
        event("early", S[2], A.export, at=cutoff + timedelta(seconds=1)),
        event("early", S[0], A.bookmark, at=cutoff),  # at the cutoff still counts
    ]
    inputs = concat([early, late], events)
    inputs = replace(inputs, impressions=[*inputs.impressions, rewrite])
    build = _build(inputs, cutoff=cutoff)
    rows = _rows(build)
    assert {e: rows[e][0] for e in E[:3]} == {E[0]: 2, E[1]: 1, E[2]: 0}
    assert build.exclusions.events_after_cutoff == 1
    assert build.exclusions.impressions_after_cutoff == 2
    with pytest.raises(ValueError, match="timezone"):
        _build(inputs, cutoff=cutoff.replace(tzinfo=None))


def test_duplicate_impressions_keep_the_last() -> None:
    query = logged_query("q1", S[:3])
    stale = query.impression.model_copy(
        update={"timestamp": T0 - timedelta(seconds=5), "corpus_name": "elsewhere"}
    )
    inputs = concat([query], [event("q1", S[0], A.play)])
    build = _build(replace(inputs, impressions=[query.impression, stale]))
    assert build.n_queries == 1
    assert build.exclusions.impressions_duplicate == 1


def test_duplicate_frames_are_a_contract_error() -> None:
    inputs = _one([event("q1", S[0], A.play)])
    with pytest.raises(ValueError, match="twice"):
        _build(replace(inputs, frames=[*inputs.frames, *inputs.frames]))


# ------------------------------------------------------------------------- eta, status, report
def test_eta_default_is_assumed_and_a_fitted_one_is_recorded() -> None:
    inputs = _one([event("q1", S[4], A.play)])
    default = _build(inputs)
    assert (default.propensity.eta, default.propensity.source) == (1.0, "assumed")
    fitted = _build(inputs, propensity=Propensity(0.5, "fitted"))
    assert fitted.weights is not None
    assert fitted.weights.max_ips_weight == pytest.approx(5**0.5)
    assert fitted.to_json()["eta_source"] == "fitted"
    for bad in (-0.1, 3.1, float("nan")):
        with pytest.raises(ValueError, match="eta"):
            _build(inputs, propensity=Propensity(bad, "fitted"))


def test_insufficient_feedback_below_the_minimum() -> None:
    inputs, _ = click_world(40)
    ok = _build(inputs, cfg=tier3_config(min_queries=10))
    assert ok.status == "ok"
    short = _build(inputs, cfg=tier3_config(min_queries=ok.n_queries + 1))
    assert short.status == "insufficient_feedback"
    assert short.training_set is None and short.weights is None
    assert short.n_queries == ok.n_queries
    exact = _build(inputs, cfg=tier3_config(min_queries=ok.n_queries))
    assert exact.status == "ok"
    # the repository default is 200
    assert _build(inputs, cfg=tier3_config(min_queries=200)).status == "insufficient_feedback"


def test_report_is_json_and_counts_add_up() -> None:
    inputs, _ = click_world(60)
    build = _build(inputs)
    report = json.loads(json.dumps(build.to_json(), allow_nan=False))
    assert report["status"] == "ok" and report["eta"] == 1.0
    assert report["n_queries"] + report["exclusions"]["queries_without_pair"] == 60
    assert sum(report["grade_counts"].values()) == report["n_rows"] == 8 * report["n_queries"]
    assert set(report["weights"]) >= {"clipped_share", "max_weight", "ess", "max_ips_weight"}
    assert report["dataset_fingerprint"] == build.training_set.fingerprint()  # type: ignore[union-attr]
    assert len(build.query_hashes) == build.n_queries


def test_labels_match_the_simulated_actions_and_weights_are_bounded() -> None:
    inputs, truth = click_world(150, seed=3)
    build = _build(inputs)
    ts = build.training_set
    assert ts is not None and ts.weights is not None and build.weights is not None
    grades = feedback_grades(inputs.events, tier3_config().grades, 2.0)
    for qid, episode, label in zip(ts.query_ids, ts.episode_ids, ts.y, strict=True):
        key = next(k for k in truth if k[0] == qid and k[1].startswith(str(episode)))
        assert label == grades.get(key, 0)
        assert label != 3
        if label == 4:
            assert truth[key] >= 3  # only grade 3 or 4 items are ever exported
    assert build.weights.max_ips_weight <= 10.0
    # the mean query mass is 1 after self-normalisation (S2)
    masses = [w[0] for w in ts.by_query(ts.weights).values()]
    assert np.mean(masses) == pytest.approx(1.0)


def test_builds_from_the_real_search_log_writer_and_reader(tmp_path: Path) -> None:
    """Frames and query records written by ``FeatureLogger`` (model mode: the logged
    ``rank_pre_postprocess`` is not the RRF order) and read back feed the builder as they are."""
    world = make_world(6)
    ids = [segment(E[i]) for i in range(6)]
    logs = [
        log.model_copy(
            update={
                "candidate_id": sid,
                "candidate": log.candidate.model_copy(update={"segment_id": sid}),
            }
        )
        for sid, log in zip(ids, world.logs, strict=True)
    ]
    profile = world.record.ranking_profile
    shown = [log for log in logs if log.rank_displayed is not None]  # 4 of 6 were displayed
    with FeatureLogger(tmp_path) as logger:
        assert logger.log_query(world.record, world.vectors)
        assert logger.log_candidates(logs)
    impression = ImpressionRecord(
        query_id=world.record.query_id,
        timestamp=T0,
        entry_point=EntryPoint.search,
        ranking_profile=profile,
        model_version="model-v1",
        corpus_name=CORPUS,
        items=tuple(
            ImpressionItem(
                segment_id=log.candidate_id,
                episode_id=log.candidate_id.split(":")[0],
                rank=log.rank_displayed or 0,
            )
            for log in shown
        ),
    )
    inputs = Tier3Inputs(
        impressions=[impression],
        events=[event(world.record.query_id, shown[-1].candidate_id, A.export)],
        queries=read_query_log(tmp_path),
        frames=list(iter_training_frames(tmp_path, profile=profile.value)),
    )
    build = _build(inputs, profile=profile)
    ts = build.training_set
    assert ts is not None and ts.rank_pre is not None
    assert build.n_rows == len(shown) == 4
    assert sorted(ts.y.tolist()) == [0, 0, 0, 4]
    by_id = {log.candidate_id: log for log in logs}
    rrf_order = sorted(by_id, key=lambda s: (-by_id[s].candidate.rrf_score, s))
    for episode, rank_pre, row in zip(ts.episode_ids, ts.rank_pre, ts.X, strict=True):
        sid = segment(str(episode))
        assert rank_pre == rrf_order.index(sid) + 1
        np.testing.assert_array_equal(row, [by_id[sid].features[n] for n in feature_names()])
    assert build.weights is not None and build.weights.max_ips_weight == 4.0


def test_deterministic_under_input_order() -> None:
    inputs, _ = click_world(80, seed=5)
    first = _build(inputs)
    rng = np.random.default_rng(11)

    def shuffled(values: Any) -> list[Any]:
        return [values[i] for i in rng.permutation(len(values))]

    again = _build(
        Tier3Inputs(
            impressions=shuffled(inputs.impressions),
            events=shuffled(inputs.events),
            queries=shuffled(inputs.queries),
            frames=shuffled(inputs.frames),
        )
    )
    assert first.training_set is not None and again.training_set is not None
    assert first.training_set.fingerprint() == again.training_set.fingerprint()
    assert first.to_json() == again.to_json()
    assert first.query_ids == again.query_ids


def test_gate_data_must_be_passed_explicitly() -> None:
    """ADR-0008 A1.8: an omitted gate set must not pass silently."""
    parameters = inspect.signature(build_tier3_set).parameters
    for name in ("gate_corpora", "gate_episode_ids"):
        assert parameters[name].default is inspect.Parameter.empty
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
