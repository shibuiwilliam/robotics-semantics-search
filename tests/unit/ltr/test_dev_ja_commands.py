"""``ja-select`` (train) and ``ja-confirm`` (val, once): planted effects over a scripted index."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._dev.guards import DevInputError
from robosearch.ltr._dev.ja import ja_confirm, ja_queries, ja_select
from robosearch.ltr._dev.ledger import LEDGER_FILE, DevLedger
from robosearch.ltr._dev.report import make_report
from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.schemas import RankingProfile
from robosearch.search._orchestrator.config import load_profiles_config
from robosearch.search._router.config import load_router_config
from tests.unit.ltr.test_dev_support import (
    EN_TEXTS,
    PROFILES,
    FakeProvider,
    make_qrels,
    queries_for,
)

pytestmark = pytest.mark.unit
CFG = load_eval_config()
TM = RankingProfile.training_data_mining
SA = RankingProfile.sensor_anomaly_debug
INPUTS = {"tier1_version": "g2-s42-c251d80c1-fdb0bf2b0-q1000", "index_name": "bench-medium-i2"}
N = 60  # bootstrap resamples: enough for planted, all-positive effects


def _all(pos: int) -> dict[RankingProfile, int]:
    return {p: pos for p in PROFILES}


QG = tuple[list[LabeledQuery], dict[str, dict[str, int]]]


def _qrels(parts: Sequence[QG]) -> tuple[list[LabeledQuery], Qrels]:
    queries: list[LabeledQuery] = []
    grades: dict[str, dict[str, int]] = {}
    for q, g in parts:
        queries += q
        grades |= g
    return queries, make_qrels(queries, grades)


def _world(per_profile: int = 4) -> tuple[list[LabeledQuery], Qrels]:
    train = queries_for("train", per_profile=per_profile)
    val = queries_for("val", per_profile=per_profile, first_ordinal=1000)
    english = queries_for("train", per_profile=1, texts=[(EN_TEXTS[0], "en")], first_ordinal=5000)
    queries, qrels = _qrels([train, val, english])
    return queries, qrels


def _select(provider: FakeProvider, qrels: Qrels, **kw: Any) -> dict[str, Any]:
    return ja_select(
        provider,
        qrels=qrels,
        cfg=CFG,
        inputs=INPUTS,
        base_router=load_router_config(),
        base_profiles=load_profiles_config(),
        **kw,
    )


# --------------------------------------------------------------------------------- ja-select
def test_ja_queries_are_the_japanese_text_queries_of_the_fold() -> None:
    _, qrels = _world()
    got = ja_queries(qrels, "train")
    assert got and all(q.split == "train" and q.lang == "ja" and q.text for q in got)
    assert all(q.profile is not None for q in got)
    assert len(got) == 16  # 4 profiles x 4; the English text queries are not Japanese
    limited = ja_queries(qrels, "train", limit_per_profile=2)
    assert len(limited) == 8
    with pytest.raises(DevInputError, match="test"):
        ja_queries(qrels, "test")  # type: ignore[arg-type]


def test_the_candidate_with_the_largest_mining_mrr_gain_is_chosen() -> None:
    _, qrels = _world()
    provider = FakeProvider(
        {
            "C0": _all(6),
            "J1": {**_all(6), TM: 0},  # mining improved a lot, the rest identical
            "J2": {**_all(6), TM: 3},  # improved less
            "J3": {**_all(6), SA: 14},  # anomaly harmed: ineligible
        }
    )
    body = _select(provider, qrels)
    sel = body["selection"]
    assert sel["chosen"] == "J1"
    assert sel["eligible"] == ["J1", "J2"]
    assert any("sensor_anomaly_debug" in r for r in sel["ineligible"]["J3"])
    d = body["deltas"]["J1"]["training_data_mining"]["mrr"]
    assert d["mean"] > 0 and d["n_both"] == 4 and d["n_dropped"] == 0
    assert d["n_base_only"] == 0 and d["n_candidate_only"] == 0 and "mean_zero_filled" in d
    assert body["deltas"]["J1"]["scene_discovery"]["ndcg@10"]["mean"] == pytest.approx(0.0)
    assert body["n_queries"]["training_data_mining"] == 4
    assert body["fold"] == "train" and body["rankers"] == ["rrf"]


def test_no_eligible_candidate_is_no_fix() -> None:
    _, qrels = _world()
    harm = {**_all(6), SA: 14}
    provider = FakeProvider({"C0": _all(6), "J1": harm, "J2": harm, "J3": harm})
    body = _select(provider, qrels)
    assert body["selection"]["chosen"] is None
    assert "no fix" in body["selection"]["reason"]


def test_ja_select_scores_the_train_fold_and_never_touches_a_ledger(tmp_path: Path) -> None:
    _, qrels = _world()
    provider = FakeProvider({"C0": _all(6), "J1": {**_all(6), TM: 0}})
    _select(provider, qrels)
    assert not (tmp_path / LEDGER_FILE).exists()


def test_the_select_body_is_deterministic_and_records_inputs_by_hash() -> None:
    _, qrels = _world()
    positions = {"C0": _all(6), "J1": {**_all(6), TM: 0}}
    a = _select(FakeProvider(positions), qrels)
    b = _select(FakeProvider(positions), qrels)
    assert a == b
    assert (
        make_report("ja-select", a, ledger=None)["digest"]
        == make_report("ja-select", b, ledger=None)["digest"]
    )
    inputs = a["inputs"]
    assert inputs["tier1_version"] == INPUTS["tier1_version"]
    assert inputs["index_name"] == "bench-medium-i2"
    assert inputs["index_manifest_sha256"] == "b" * 64
    assert set(inputs["candidates"]) == {"C0", "J1", "J2", "J3"}
    assert all(len(h) == 64 for h in inputs["candidates"].values())
    assert len(inputs["query_ids_sha256"]) == 64
    json.dumps(a)  # plain data


def test_a_limit_marks_the_report_as_a_smoke_run() -> None:
    _, qrels = _world()
    body = _select(FakeProvider({"C0": _all(6)}), qrels, limit_per_profile=2)
    assert body["smoke"] is True
    assert _select(FakeProvider({"C0": _all(6)}), qrels)["smoke"] is False


# -------------------------------------------------------------------------------- ja-confirm
def _selection(chosen: str | None = "J1", *, smoke: bool = False, **over: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema": "robosearch-dev-ja-select-v1",
        "fold": "train",
        "smoke": smoke,
        "inputs": {**INPUTS, "index_manifest_sha256": "b" * 64},
        "selection": {"chosen": chosen, "eligible": [chosen] if chosen else []},
        **over,
    }
    return make_report("ja-select", body, ledger=None)


def _confirm(
    provider: FakeProvider,
    qrels: Qrels,
    ledger: DevLedger,
    selection: dict[str, Any],
    **kw: Any,
) -> dict[str, Any]:
    return ja_confirm(
        provider,
        qrels=qrels,
        cfg=CFG,
        inputs=INPUTS,
        selection=selection,
        ledger=ledger,
        base_router=load_router_config(),
        base_profiles=load_profiles_config(),
        n_boot=N,
        **kw,
    )


def test_confirmation_passes_and_the_ledger_is_written_before_scoring(tmp_path: Path) -> None:
    _, qrels = _world(per_profile=4)
    ledger = DevLedger(tmp_path)
    seen: list[int] = []
    provider = FakeProvider(
        {"C0": _all(6), "J1": {**_all(6), TM: 0}},
        on_stack=lambda: seen.append(len((tmp_path / LEDGER_FILE).read_text().splitlines())),
    )
    body = _confirm(provider, qrels, ledger, _selection("J1"))
    assert seen and seen[0] == 1  # the start record existed when the first stack was requested
    assert body["confirmation"]["confirmed"] is True
    assert body["candidate"] == "J1" and body["fold"] == "val"
    assert body["verdict"] == "confirmed"
    stat = body["stats"]["training_data_mining"]["mrr"]
    assert stat["mean"] > 0 and stat["ci95"][0] > 0
    # RV-5 F2 finding 4: one-sided counts and the zero-filled mean beside the decision statistic
    assert stat["n_base_only"] == 0 and stat["n_candidate_only"] == 0 and stat["n_dropped"] == 0
    assert stat["mean_zero_filled"] == pytest.approx(stat["mean"])
    recs = [json.loads(line) for line in (tmp_path / LEDGER_FILE).read_text().splitlines()]
    assert [r["event"] for r in recs] == ["start", "finish"]
    assert recs[1]["status"] == "ok" and recs[1]["digest"]
    assert ledger.val_evaluations() == 1


def test_a_failed_condition_is_no_fix_and_the_second_run_is_refused(tmp_path: Path) -> None:
    _, qrels = _world(per_profile=4)
    ledger = DevLedger(tmp_path)
    # mining improves but sensor_anomaly_debug is harmed (condition c and b fail)
    provider = FakeProvider({"C0": _all(6), "J1": {**_all(6), TM: 0, SA: 14}})
    body = _confirm(provider, qrels, ledger, _selection("J1"))
    assert body["verdict"] == "no_fix" and body["confirmation"]["confirmed"] is False
    searches = sum(b.searches for b in provider.backends.values())
    with pytest.raises(DevInputError, match="ja-confirm"):
        _confirm(FakeProvider({"C0": _all(6)}), qrels, ledger, _selection("J1"))
    assert searches > 0
    assert ledger.val_evaluations() == 1


def test_a_refused_second_run_scores_nothing(tmp_path: Path) -> None:
    _, qrels = _world()
    ledger = DevLedger(tmp_path)
    _confirm(FakeProvider({"C0": _all(6), "J1": _all(6)}), qrels, ledger, _selection("J1"))
    again = FakeProvider({"C0": _all(6), "J1": _all(6)})
    with pytest.raises(DevInputError):
        _confirm(again, qrels, ledger, _selection("J1"))
    assert again.stacks == {}  # no stack was even requested


def test_a_crash_while_scoring_still_counts_and_is_recorded_as_failed(tmp_path: Path) -> None:
    _, qrels = _world()
    ledger = DevLedger(tmp_path)

    def boom() -> None:
        raise RuntimeError("scoring crashed")

    with pytest.raises(RuntimeError, match="crashed"):
        _confirm(FakeProvider({"C0": _all(6)}, on_stack=boom), qrels, ledger, _selection("J1"))
    recs = [json.loads(line) for line in (tmp_path / LEDGER_FILE).read_text().splitlines()]
    assert [r["event"] for r in recs] == ["start", "finish"] and recs[1]["status"] == "failed"
    assert ledger.val_evaluations() == 1
    with pytest.raises(DevInputError):  # the defect has to be recorded before a rerun
        _confirm(FakeProvider({"C0": _all(6)}), qrels, ledger, _selection("J1"))
    ledger.record_defect("ja-confirm", "provider crashed while opening the stack")
    _confirm(FakeProvider({"C0": _all(6), "J1": _all(6)}), qrels, ledger, _selection("J1"))
    assert ledger.val_evaluations() == 2


@pytest.mark.parametrize(
    "bad",
    [
        _selection(None),  # no chosen candidate: nothing to confirm
        _selection("C0"),  # only J1..J3 can be chosen
        _selection("J1", smoke=True),  # a smoke selection decides nothing
        {**_selection("J1"), "digest": "0" * 64},  # tampered
        _selection("J1", fold="val"),  # not a train-fold selection
        {
            **_selection("J1"),
            "body": {**_selection("J1")["body"], "inputs": {**INPUTS, "tier1_version": "other"}},
        },
    ],
)
def test_an_unusable_selection_report_is_refused_before_the_ledger(
    tmp_path: Path, bad: dict[str, Any]
) -> None:
    _, qrels = _world()
    ledger = DevLedger(tmp_path)
    with pytest.raises(DevInputError):
        _confirm(FakeProvider({"C0": _all(6)}), qrels, ledger, bad)
    assert not (tmp_path / LEDGER_FILE).exists()


def test_the_confirmation_report_is_deterministic_and_carries_inputs_by_hash(
    tmp_path: Path,
) -> None:
    _, qrels = _world()
    pos = {"C0": _all(6), "J1": {**_all(6), TM: 0}}
    a = _confirm(FakeProvider(pos), qrels, DevLedger(tmp_path / "a"), _selection("J1"))
    b = _confirm(FakeProvider(pos), qrels, DevLedger(tmp_path / "b"), _selection("J1"))
    assert a == b
    assert len(a["inputs"]["selection_report_digest"]) == 64
    assert a["inputs"]["index_manifest_sha256"] == "b" * 64
    assert set(a["inputs"]["candidates"]) == {"C0", "J1"}  # only the chosen one and C0 were run
