"""``criteria`` (S1 to S3), ``augment-adopt`` and ``breakdown`` over planted scorers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from robosearch.ltr._dev.fold import ranker_values, run_fold
from robosearch.ltr._dev.guards import DevInputError
from robosearch.ltr._dev.ledger import LEDGER_FILE, DevLedger
from robosearch.ltr._dev.models import (
    CandidateScorers,
    RandomScorer,
    _s2,  # pyright: ignore[reportPrivateUsage]
    augment_adopt,
    breakdown,
    criteria,
    null_pass_share,
)
from robosearch.ltr._dev.report import make_report
from robosearch.ltr._dev.variants import VARIANTS
from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._eval.runner import ScorerLike
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._nulls.spec import NullSpec
from robosearch.schemas import CandidatePayload, RankingProfile
from robosearch.search.ranker import QueryContext
from tests.unit.ltr.test_dev_support import (
    EN_TEXTS,
    JA_TEXTS,
    FakeProvider,
    GradeScorer,
    make_qrels,
    queries_for,
)

pytestmark = pytest.mark.unit
CFG = load_eval_config()
SA = RankingProfile.sensor_anomaly_debug
SPEC = NullSpec(n_shuffled=3, n_random=3)
N = 120
INPUTS = {
    "tier1_version": "g2-s42-c251d80c1-fdb0bf2b0-q1000-aug0123abcd",
    "index_name": "bench-medium-i2",
}
Grades = Mapping[str, Mapping[str, int]]
MIXED = [(JA_TEXTS[0], "ja"), (EN_TEXTS[0], "en"), (JA_TEXTS[1], "ja"), (EN_TEXTS[1], "en")]


class ReversedScorer:
    """Ranks the relevant segments LAST (a planted harm); optionally only for some queries."""

    def __init__(self, grades: Grades, only: set[str] | None = None) -> None:
        self._g, self._only = grades, only
        self.profile = SA

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        sign = -1.0 if self._only is None or ctx.query_id in self._only else 1.0
        g = self._g[ctx.query_id]
        return {c.segment_id: sign * float(g.get(c.segment_id, 0)) for c in candidates}

    def close(self) -> None:
        return None


def _world(n_base: int = 12, n_desc: int = 6) -> tuple[list[LabeledQuery], Grades, Qrels, set[str]]:
    base, g1 = queries_for("val", per_profile=n_base, profiles=[SA], kind="text", texts=MIXED)
    desc, g2 = queries_for(
        "val",
        per_profile=n_desc,
        profiles=[SA],
        kind="description",
        texts=[(JA_TEXTS[2], "ja"), (EN_TEXTS[0], "en")],
        first_ordinal=500,
    )
    grades = {**g1, **g2}
    queries = [*base, *desc]
    return queries, grades, make_qrels(queries, grades), {q.query_id for q in desc}


def _cands(
    grades: Grades,
    *,
    model: ScorerLike | None = None,
    masked: ScorerLike | Literal["same"] | None = "same",
    shuffled: int = 3,
) -> CandidateScorers:
    scorer = model or GradeScorer(grades, lambda q: q)
    masked_scorer = GradeScorer(grades, lambda q: q) if masked == "same" else masked
    return CandidateScorers(
        model=scorer,
        masked=masked_scorer,
        shuffled=[RandomScorer(900 + k) for k in range(shuffled)],
        identity={"model_sha256": "m" * 64, "masked_sha256": "t" * 64},
    )


def _criteria(
    provider: FakeProvider,
    qrels: Qrels,
    cands: CandidateScorers,
    ledger: DevLedger,
    **kw: Any,
) -> dict[str, Any]:
    return criteria(
        provider,
        qrels=qrels,
        cfg=CFG,
        profile=SA,
        cand=cands,
        inputs=INPUTS,
        ledger=ledger,
        null_spec=SPEC,
        n_boot=N,
        **kw,
    )


# ------------------------------------------------------------------------------------ criteria
def test_a_planted_signal_meets_s1_s2_and_s3(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    body = _criteria(FakeProvider({}), qrels, _cands(grades), DevLedger(tmp_path))
    assert body["s1"]["status"] == "pass"
    assert body["s2"]["status"] == "pass" and body["s2"]["degenerate"] is False
    assert len(body["s2"]["z"]["comparisons"]) == 4
    assert body["s3"]["status"] == "pass"
    assert body["s4"]["status"] == "not_checked_by_this_tool"
    assert body["verdict"] == {"S1": "pass", "S2": "pass", "S3": "pass", "all_met": True}
    assert body["n_queries"] == {"base": 12, "description": 6}
    assert body["fold"] == "val"


def test_a_noise_candidate_fails_s1_and_the_null_condition(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    noise = RandomScorer(4242)
    body = _criteria(
        FakeProvider({}),
        qrels,
        _cands(grades, model=noise, masked=RandomScorer(7)),
        DevLedger(tmp_path),
    )
    assert body["s1"]["status"] == "fail"
    assert body["s2"]["status"] == "fail"
    assert body["verdict"]["all_met"] is False


def test_s3_fails_when_the_candidate_harms_the_description_queries(tmp_path: Path) -> None:
    _, grades, qrels, desc_ids = _world()
    harm = ReversedScorer(grades, only=desc_ids)
    cands = _cands(grades, model=harm)
    # base queries: ReversedScorer keeps the sign positive there, i.e. it is the perfect scorer
    body = _criteria(FakeProvider({}), qrels, cands, DevLedger(tmp_path))
    assert body["s1"]["status"] == "pass"
    assert body["s3"]["status"] == "fail"
    assert body["verdict"]["all_met"] is False


def test_without_a_masked_twin_s1_is_not_evaluable(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    cands = CandidateScorers(
        model=GradeScorer(grades, lambda q: q),
        masked=None,
        shuffled=[RandomScorer(900 + k) for k in range(3)],
        identity={},
    )
    body = _criteria(FakeProvider({}), qrels, cands, DevLedger(tmp_path))
    assert body["s1"]["status"] == "not_evaluable"
    assert body["verdict"]["all_met"] is False


def test_the_ledger_entry_precedes_scoring_and_every_run_is_counted(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    ledger = DevLedger(tmp_path)
    seen: list[int] = []
    provider = FakeProvider(
        {}, on_stack=lambda: seen.append(len((tmp_path / LEDGER_FILE).read_text().splitlines()))
    )
    _criteria(provider, qrels, _cands(grades), ledger)
    assert seen == [1]
    recs = [json.loads(x) for x in (tmp_path / LEDGER_FILE).read_text().splitlines()]
    assert recs[0]["kind"] == "criteria" and recs[0]["details"]["index_name"] == "bench-medium-i2"
    assert recs[0]["details"]["candidate"] == {"model_sha256": "m" * 64, "masked_sha256": "t" * 64}
    _criteria(FakeProvider({}), qrels, _cands(grades), ledger)  # a rerun is allowed and counted
    assert ledger.val_evaluations() == 2


def test_a_wrong_number_of_null_members_is_refused_before_the_ledger(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    with pytest.raises(DevInputError, match="shuffled"):
        _criteria(FakeProvider({}), qrels, _cands(grades, shuffled=2), DevLedger(tmp_path))
    assert not (tmp_path / LEDGER_FILE).exists()


def test_the_default_null_size_is_the_adr_size_of_99(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    with pytest.raises(DevInputError, match="99"):
        criteria(
            FakeProvider({}), qrels=qrels, cfg=CFG, profile=SA, cand=_cands(grades),
            inputs=INPUTS, ledger=DevLedger(tmp_path), n_boot=N,
        )  # fmt: skip


def test_a_profile_outside_g4_is_refused(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    with pytest.raises(DevInputError, match="training_data_mining"):
        criteria(
            FakeProvider({}), qrels=qrels, cfg=CFG, profile=RankingProfile.training_data_mining,
            cand=_cands(grades), inputs=INPUTS, ledger=DevLedger(tmp_path), null_spec=SPEC,
        )  # fmt: skip


def test_the_breakdown_is_by_language_and_kind_and_report_is_deterministic(
    tmp_path: Path,
) -> None:
    _, grades, qrels, _ = _world()
    a = _criteria(FakeProvider({}), qrels, _cands(grades), DevLedger(tmp_path / "a"))
    b = _criteria(FakeProvider({}), qrels, _cands(grades), DevLedger(tmp_path / "b"))
    assert a == b
    assert (
        make_report("criteria", a, ledger=None)["digest"]
        == make_report("criteria", b, ledger=None)["digest"]
    )
    assert set(a["breakdown"]["by_lang"]) == {"ja", "en"}
    assert set(a["breakdown"]["by_kind"]) == {"text", "description"}
    ja = a["breakdown"]["by_lang"]["ja"]
    assert ja["ndcg@10"]["delta_vs_rrf"]["model"] > 0 and ja["n"] > 0
    assert ja["mrr"]["means"]["rrf"] is not None
    assert a["inputs"]["index_manifest_sha256"] == "b" * 64
    assert len(a["inputs"]["query_ids_sha256"]) == 64
    json.dumps(a)


# --------------------------------------------- RV-5 F2 finding 5: degenerate ensemble, counts
class RrfScorer:
    """Returns exactly the RRF order (a degenerate null member)."""

    profile = SA

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        return {c.segment_id: float(c.rrf_score) for c in candidates}

    def close(self) -> None:
        return None


def test_a_degenerate_ensemble_is_not_evaluable_even_when_z_fails(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    cands = CandidateScorers(
        model=ReversedScorer(grades),  # worse than RRF and than noise: Z fails
        masked=GradeScorer(grades, lambda q: q),
        shuffled=[RrfScorer() for _ in range(3)],
        identity={},
    )
    body = _criteria(FakeProvider({}), qrels, cands, DevLedger(tmp_path))
    assert body["s2"]["degenerate"] is True
    assert body["s2"]["z"]["status"] == "fail"
    assert body["s2"]["status"] == "not_evaluable"  # as the gate's nullz.compute_z
    assert body["verdict"]["S2"] == "not_evaluable"


def _val_run(qrels: Qrels, scorers: Mapping[str, ScorerLike]) -> tuple[Any, Any, list[str]]:
    queries = sorted(
        (q for q in qrels.queries if q.split == "val" and q.profile is SA),
        key=lambda q: q.query_id,
    )
    base_ids = sorted(q.query_id for q in queries if q.kind != "description")
    run = run_fold(
        FakeProvider({}).stack_for(VARIANTS["C0"]), qrels=qrels, queries=queries, fold="val",
        cfg=CFG, scorers=scorers, scorer_profile=SA,
    )  # fmt: skip
    return run, ranker_values(run, CFG), base_ids


@pytest.mark.parametrize("n_given_random", [3, 5])
def test_the_member_count_is_checked_per_family_when_the_family_sizes_differ(
    n_given_random: int,
) -> None:
    _, grades, qrels, _ = _world()
    spec = NullSpec(n_shuffled=3, n_random=4)
    shuffled = [f"s-{k:03d}" for k in range(3)]
    randoms = [f"r-{k:03d}" for k in range(n_given_random)]  # not the spec's 4
    scorers: dict[str, ScorerLike] = {"model": GradeScorer(grades, lambda q: q)}
    scorers |= {n: RandomScorer(900 + k) for k, n in enumerate(shuffled)}
    scorers |= {n: RandomScorer(30000 + k) for k, n in enumerate(randoms)}
    run, values, base_ids = _val_run(qrels, scorers)
    out = _s2(run, values, base_ids, SA, spec, shuffled, randoms, N)
    assert out["status"] == "not_evaluable"
    by_family = {c["family"]: c for c in out["z"]["comparisons"]}
    assert by_family["random"]["status"] == "not_evaluable"
    assert "expected 4" in by_family["random"]["reason"]
    assert by_family["shuffled"]["status"] == "pass"  # the shuffled family has its 3


def test_unequal_family_sizes_of_the_right_counts_evaluate(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    body = criteria(
        FakeProvider({}), qrels=qrels, cfg=CFG, profile=SA, cand=_cands(grades), inputs=INPUTS,
        ledger=DevLedger(tmp_path), null_spec=NullSpec(n_shuffled=3, n_random=4), n_boot=N,
    )  # fmt: skip
    assert body["s2"]["status"] == "pass"
    members = {c["family"]: c["n_members"] for c in body["s2"]["z"]["comparisons"]}
    assert members == {"shuffled": 3, "random": 4}


# ---------------------------------------------------- RV-5 F2 finding 6: null-pass-share
def _share(
    provider: FakeProvider, qrels: Qrels, cands: CandidateScorers, ledger: DevLedger, **kw: Any
) -> dict[str, Any]:
    return null_pass_share(
        provider, qrels=qrels, cfg=CFG, profile=SA, cand=cands, inputs=INPUTS, ledger=ledger,
        null_spec=SPEC, n_boot=N, **kw,
    )  # fmt: skip


def test_null_pass_share_counts_the_members_meeting_t1_strict(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    cands = CandidateScorers(
        model=GradeScorer(grades, lambda q: q),
        shuffled=[GradeScorer(grades, lambda q: q), RrfScorer(), ReversedScorer(grades)],
        identity={"model_sha256": "m" * 64},
    )
    ledger = DevLedger(tmp_path)
    body = _share(FakeProvider({}), qrels, cands, ledger)
    assert body["kind"] == "null-pass-share" and body["fold"] == "val"
    assert body["decides"] == "nothing"
    assert body["n_members"] == 3 and body["n_passing"] == 1
    assert body["share"] == pytest.approx(1 / 3)
    members = body["members"]
    assert [m["name"] for m in members] == ["s-000", "s-001", "s-002"]
    assert [m["t1_strict"] for m in members] == [True, False, False]
    for m in members:
        assert set(m["deltas"]) == {"ndcg@10", "mrr"}
    assert members[1]["deltas"]["mrr"]["mean"] == pytest.approx(0.0)  # = RRF
    assert members[2]["deltas"]["ndcg@10"]["mean"] < 0
    assert body["n_queries"] == {"base": 12, "description": 6}
    assert ledger.summary()["by_kind"] == {"null-pass-share": 1}


def test_null_pass_share_scores_like_criteria_on_the_same_queries(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    perfect = GradeScorer(grades, lambda q: q)
    crit = _criteria(FakeProvider({}), qrels, _cands(grades), DevLedger(tmp_path / "c"))
    cands = CandidateScorers(model=perfect, shuffled=[perfect, RrfScorer(), RrfScorer()])
    share = _share(FakeProvider({}), qrels, cands, DevLedger(tmp_path / "s"))
    # member 0 is the criteria candidate: the same deltas against RRF, the same bootstrap
    assert share["members"][0]["deltas"] == crit["s1"]["candidate"]
    assert share["inputs"]["query_ids_sha256"] == crit["inputs"]["query_ids_sha256"]


def test_null_pass_share_refuses_like_the_other_commands(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    with pytest.raises(DevInputError, match="shuffled"):
        _share(FakeProvider({}), qrels, _cands(grades, shuffled=2), DevLedger(tmp_path))
    assert not (tmp_path / LEDGER_FILE).exists()
    with pytest.raises(DevInputError, match="training_data_mining"):
        null_pass_share(
            FakeProvider({}), qrels=qrels, cfg=CFG, profile=RankingProfile.training_data_mining,
            cand=_cands(grades), inputs=INPUTS, ledger=DevLedger(tmp_path), null_spec=SPEC,
        )  # fmt: skip
    assert not (tmp_path / LEDGER_FILE).exists()


# --------------------------------------------------------------------------- augment-adopt
def _adopt(
    provider: FakeProvider,
    qrels: Qrels,
    ledger: DevLedger,
    *,
    aug: ScorerLike,
    aug_masked: ScorerLike | None,
    without: ScorerLike,
) -> dict[str, Any]:
    return augment_adopt(
        provider,
        qrels=qrels,
        cfg=CFG,
        profile=SA,
        aug_model=aug,
        aug_masked=aug_masked,
        without_model=without,
        inputs=INPUTS,
        ledger=ledger,
        n_boot=N,
    )


def test_augmentation_is_adopted_when_it_helps_description_queries_and_meets_s1(
    tmp_path: Path,
) -> None:
    _, grades, qrels, desc_ids = _world()
    good = GradeScorer(grades, lambda q: q)
    weak = ReversedScorer(grades, only=desc_ids)  # without augmentation: bad on descriptions
    ledger = DevLedger(tmp_path)
    body = _adopt(FakeProvider({}), qrels, ledger, aug=good, aug_masked=good, without=weak)
    assert body["adoption"]["adopted"] is True
    assert body["description"]["ndcg@10"]["ci95"][0] > 0
    assert body["s1"]["status"] == "pass"
    assert body["verdict"] == "adopt"
    assert ledger.val_evaluations() == 1


def test_no_adoption_when_the_two_models_do_not_differ(tmp_path: Path) -> None:
    _, grades, qrels, _ = _world()
    same_a, same_b = GradeScorer(grades, lambda q: q), GradeScorer(grades, lambda q: q)
    body = _adopt(
        FakeProvider({}), qrels, DevLedger(tmp_path), aug=same_a, aug_masked=same_a, without=same_b
    )
    assert body["adoption"]["adopted"] is False and body["verdict"] == "no_augmentation"
    assert body["description"]["ndcg@10"]["ci95"][0] == 0.0  # bound 0 is not > 0


def test_no_adoption_when_the_augmented_candidate_fails_s1(tmp_path: Path) -> None:
    _, grades, qrels, desc_ids = _world()
    good = GradeScorer(grades, lambda q: q)
    weak = ReversedScorer(grades, only=desc_ids)
    twin_bad = ReversedScorer(grades)  # a masked twin worse than RRF: S1 fails
    body = _adopt(
        FakeProvider({}), qrels, DevLedger(tmp_path), aug=good, aug_masked=twin_bad, without=weak
    )
    assert body["adoption"]["adopted"] is False
    assert body["s1"]["status"] == "fail"
    assert any("S1" in r for r in body["adoption"]["reasons"])


def test_adoption_uses_the_d6_seed_stream(tmp_path: Path) -> None:
    _, grades, qrels, desc_ids = _world()
    good = GradeScorer(grades, lambda q: q)
    weak = ReversedScorer(grades, only=desc_ids)
    body = _adopt(
        FakeProvider({}), qrels, DevLedger(tmp_path), aug=good, aug_masked=good, without=weak
    )
    assert body["settings"]["seed_prefix_description"] == 4 and body["settings"]["n_boot"] == N


# -------------------------------------------------------------------------------- breakdown
def test_breakdown_on_train_writes_no_ledger_entry(tmp_path: Path) -> None:
    train_q, g = queries_for("train", per_profile=4, texts=MIXED)
    qrels = make_qrels(train_q, g)
    body = breakdown(
        FakeProvider({}),
        qrels=qrels,
        cfg=CFG,
        fold="train",
        candidate=None,
        candidate_profile=None,
        inputs=INPUTS,
        ledger=DevLedger(tmp_path),
    )
    assert not (tmp_path / LEDGER_FILE).exists()
    assert set(body["by_profile"]) == {p.value for p in RankingProfile}
    assert set(body["by_profile"]["scene_discovery"]["by_lang"]) == {"ja", "en"}
    assert body["fold"] == "train"


def test_breakdown_on_val_is_a_counted_ledger_evaluation(tmp_path: Path) -> None:
    val_q, g = queries_for("val", per_profile=4, texts=MIXED)
    qrels = make_qrels(val_q, g)
    ledger = DevLedger(tmp_path)
    seen: list[int] = []
    provider = FakeProvider(
        {}, on_stack=lambda: seen.append(len((tmp_path / LEDGER_FILE).read_text().splitlines()))
    )
    breakdown(
        provider, qrels=qrels, cfg=CFG, fold="val", candidate=None, candidate_profile=None,
        inputs=INPUTS, ledger=ledger,
    )  # fmt: skip
    assert seen == [1] and ledger.val_evaluations() == 1
    with pytest.raises(DevInputError, match="limit"):
        breakdown(
            FakeProvider({}), qrels=qrels, cfg=CFG, fold="val", candidate=None,
            candidate_profile=None, inputs=INPUTS, ledger=ledger, limit_per_profile=2,
        )  # fmt: skip
    assert ledger.val_evaluations() == 1


def test_breakdown_refuses_the_test_fold(tmp_path: Path) -> None:
    with pytest.raises(DevInputError, match="test"):
        breakdown(
            FakeProvider({}), qrels=make_qrels([], {}), cfg=CFG, fold="test", candidate=None,
            candidate_profile=None, inputs=INPUTS, ledger=DevLedger(tmp_path),
        )  # fmt: skip
    assert not (tmp_path / LEDGER_FILE).exists()
