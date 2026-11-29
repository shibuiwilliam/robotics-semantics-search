"""The harness in gate-set mode (ADR-0013 D-8): the whole corpus is held out, only the seed episode
is removed, explicit models are scored; and the wiring of :class:`HarnessGateEvaluator`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._eval.metrics import episode_of
from robosearch.ltr._eval.runner import run_evaluation
from robosearch.ltr._eval.split import SplitError
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._promotion import evaluator as evaluator_module
from robosearch.ltr._promotion.errors import GateSetError
from robosearch.ltr._promotion.evaluator import EvaluationRequest, HarnessGateEvaluator
from robosearch.schemas import RankingProfile, query_hash_of
from robosearch.settings import Settings
from tests.integration.contract_support import episode_id_of

from .test_eval_runner import (
    SEED_EP,
    GradeScorer,
    _setup,  # pyright: ignore[reportPrivateUsage]
    _split_of_id,  # pyright: ignore[reportPrivateUsage]
)
from .test_eval_support import spans

pytestmark = pytest.mark.unit

CFG = load_eval_config()
SCENE = RankingProfile.scene_discovery


def test_corpus_mode_holds_out_every_episode_but_the_seed() -> None:
    _, stack, split_qrels, query, grades = _setup()
    qrels = replace(split_qrels, pool_scope="corpus")
    other_split = query.model_copy(update={"split": "train"})  # any split is evaluated
    run = run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[other_split],
        tier2_queries=[],
        tier2_judged={},
        scorers={"candidate": {SCENE: GradeScorer(grades)}, "served": {SCENE: GradeScorer({})}},
        held_out="corpus",
    )
    (record,) = run.records
    seed = episode_id_of(SEED_EP)
    assert seed not in {episode_of(s) for s in record.pool_ids}
    assert {_split_of_id(s) for s in record.pool_ids} - {"test"}, "other folds are held out too"
    assert set(record.lists) == {"rrf", "rrf_nms_only", "candidate", "served"}
    assert record.relevant_episodes == frozenset(
        episode_of(s) for s, g in qrels.positives_of(query.query_id).items() if g >= 3
    ) - {seed}
    assert record.n_before_filter > len(record.pool_ids)  # only the seed episode was removed


def test_the_default_mode_is_unchanged_and_corpus_mode_refuses_split_qrels() -> None:
    _, stack, split_qrels, query, _ = _setup()
    kwargs: dict[str, Any] = {
        "cfg": CFG,
        "tier1_queries": [query],
        "tier2_queries": [],
        "tier2_judged": {},
        "scorers": {},
    }
    run = run_evaluation(stack, qrels=split_qrels, **kwargs)  # type: ignore[arg-type]
    assert all(_split_of_id(s) == "test" for s in run.records[0].pool_ids)
    with pytest.raises(SplitError, match="corpus-scoped"):
        run_evaluation(stack, qrels=split_qrels, held_out="corpus", **kwargs)  # type: ignore[arg-type]
    corpus = replace(split_qrels, pool_scope="corpus")
    with pytest.raises(SplitError):
        run_evaluation(
            stack,  # type: ignore[arg-type]
            qrels=corpus,
            held_out="corpus",
            split="val",
            **kwargs,
        )
    kwargs["tier1_queries"] = [query.model_copy(update={"split": "train"})]
    with pytest.raises(SplitError, match="not of the test split"):
        run_evaluation(stack, qrels=split_qrels, **kwargs)  # type: ignore[arg-type]


class _Stack:
    """The fake stack with what the evaluator reads besides the runner's needs."""

    def __init__(self, inner: Any, sha: str) -> None:
        self._inner = inner
        self.index_manifest_sha256 = sha
        self.closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def close(self) -> None:
        self.closed = True


def _wire(monkeypatch: pytest.MonkeyPatch, stack_sha: str) -> tuple[Any, ...]:
    _, inner, split_qrels, _, grades = _setup()
    qrels = replace(split_qrels, pool_scope="corpus")
    stack = _Stack(inner, stack_sha)
    text = "franka grasp"
    tier2 = [
        Tier2Query("sd-en-00", "en", SCENE.value, text, query_hash_of(text), {}),
        Tier2Query("sa-en-00", "en", "sensor_anomaly_debug", "x", query_hash_of("x"), {}),
    ]
    seen: dict[str, Any] = {}

    def open_stack(settings: object, collect: Any, **kw: Any) -> Any:
        seen["collect"] = collect
        seen["episodes"] = kw["episode_ids"]
        return stack

    def returns(value: object) -> Callable[..., object]:
        def fake(*args: object, **kwargs: object) -> object:
            return value

        return fake

    def scorer(model: object) -> object:
        return _Closing(grades)

    here = "robosearch.ltr."
    patches: dict[str, object] = {
        here + "_eval.data.load_tier1_dir": returns(
            SimpleNamespace(qrels=qrels, manifest_sha256="1" * 64)
        ),
        here + "_labels.tier1_table.load_corpus_table": returns(
            SimpleNamespace(fingerprint="fp", episodes=("e1",))
        ),
        here + "_eval.data.ground_truth_from_table": returns("ground truth"),
        here + "_eval.stack.open_eval_stack": open_stack,
        here + "_eval.runner.ModelScorer": scorer,
    }
    for target, value in patches.items():
        monkeypatch.setattr(target, value)
    monkeypatch.setattr(evaluator_module, "load_gate_tier2", returns(tier2))
    record = SimpleNamespace(
        corpus_name="gate-1",
        index_name="gate-index",
        tier1_version="v",
        eval_set_id="0" * 16,
        identity=SimpleNamespace(
            tier1_manifest_sha256="1" * 64,
            corpus_fingerprint="fp",
            index_manifest_sha256="2" * 64,
            tier2_queries_sha256="3" * 64,
        ),
    )
    return stack, record, seen


class _Closing(GradeScorer):
    def close(self) -> None:
        return None


def test_the_harness_evaluator_runs_the_stack_over_the_gate_corpus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stack, record, seen = _wire(monkeypatch, "2" * 64)
    evaluator = HarnessGateEvaluator(Settings(data_dir=tmp_path / "data"), CFG)
    got = evaluator.evaluate(
        EvaluationRequest(
            SCENE,
            record,  # type: ignore[arg-type]
            {"candidate": object(), "served": object()},  # type: ignore[dict-item]
            tmp_path / "run",
        )
    )
    assert stack.closed and (seen["collect"].corpus, seen["collect"].index_name) == (
        "gate-1",
        "gate-index",
    )
    assert seen["episodes"] == ("e1",)
    assert [r.tier for r in got.records] == [1, 2]  # only this profile's queries
    assert all(set(r.lists) >= {"rrf", "candidate", "served"} for r in got.records)
    assert got.records[1].judged == {}  # grades are attached by the gate, after judging
    assert (tmp_path / "run" / "query_vectors.npz").is_file()
    assert got.info["index_manifest_sha256"] == "2" * 64 and got.spans == spans()
    assert set(got.queries) == {"sd-en-00", "sa-en-00"}


def test_the_harness_evaluator_refuses_a_changed_index(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stack, record, _ = _wire(monkeypatch, "9" * 64)
    evaluator = HarnessGateEvaluator(Settings(data_dir=tmp_path / "data"), CFG)
    with pytest.raises(GateSetError, match="index changed"):
        evaluator.evaluate(
            EvaluationRequest(SCENE, record, {}, tmp_path / "run")  # type: ignore[arg-type]
        )
    assert stack.closed
