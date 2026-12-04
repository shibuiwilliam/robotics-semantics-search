"""``gate_data smoke-runtime``: the gate's stack on non-gate data, touching nothing of the gate.

Hermetic: mock-tier providers and judge over a tiny local index. It shows the order of the steps,
the refusals and that no gate file is read or written; it cannot show a native crash.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import robosearch.ltr.gate_data as gate_data
from robosearch.ltr._labels.judge import load_judge_config, open_cache
from robosearch.ltr._labels.queries import LabeledQuery, QueryIntent
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.errors import PromotionRefusedError
from robosearch.ltr._promotion.gate_data_config import GateDataConfig, load_gate_data_config
from robosearch.ltr._promotion.judging import GradeStore
from robosearch.ltr._promotion.ledger import Ledger
from robosearch.ltr._promotion.smoke import SmokeResult, run_smoke_runtime
from robosearch.ltr.exporter import export_model_dir
from robosearch.ltr.labeler import Qrels, write_tier1_qrels
from robosearch.providers.mock import MockJudge
from robosearch.settings import Settings

from .test_promotion_support import ANOMALY, trained
from .test_simulation_support import CORPUS, build_index

pytestmark = pytest.mark.unit

V1 = "labels/tier2/queries/v1/queries.yaml"


@dataclass(frozen=True)
class Smoke:
    settings: Settings
    config: GateDataConfig
    rules: PromotionConfig


def _qrels(settings: Settings) -> None:
    """A Tier 1 version of the smoke corpus with two val text queries."""
    import numpy as np

    episode = "01000000000000000000000001"
    queries = tuple(
        sorted(
            (
                LabeledQuery.build(
                    profile=ANOMALY,
                    kind="text",
                    intent=QueryIntent(failure_mode="drop"),
                    seed_episode_id=episode,
                    seed_segment_id=f"{episode}:sliding_2s:0000",
                    split="val",
                    fold=3,
                    ordinal=i,
                    lang="en",
                    text=f"the gripper dropped the object {i}",
                )
                for i in range(2)
            ),
            key=lambda q: q.query_id,
        )
    )
    empty = np.asarray([], dtype="<U64")
    qrels = Qrels(
        corpus=CORPUS,
        fingerprint="f" * 64,
        seed=42,
        config_sha256="c" * 64,
        n_folds=5,
        fold_seed=0,
        pool_scope="split",
        exclude_seed_episode=True,
        n_episodes=1,
        n_segments=1,
        episodes_per_split={},
        queries=queries,
        query_ids=empty,
        segment_ids=empty,
        episode_ids=empty,
        grades=np.asarray([], dtype=np.int8),
        stats={},
    )
    write_tier1_qrels(qrels, str(settings.labels_dir / "tier1"), version="smoke-v")


@pytest.fixture
def smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Smoke:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    settings = build_index(tmp_path)
    export_model_dir(trained(ANOMALY, "weak", False), root=settings.models_dir)
    _qrels(settings)
    path = settings.data_dir / V1
    path.parent.mkdir(parents=True)
    lines = ["version: 1", "queries:"]
    for i, text in enumerate(("object slipped from the gripper", "force spike then slip", "drop")):
        lines += [
            f"- id: sa-en-{i:02d}",
            "  lang: en",
            f"  profile: {ANOMALY.value}",
            f"  text: {text}",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    partition = open_cache(
        MockJudge(task="judge").info, load_judge_config(), root=tmp_path / "unused"
    ).identity.partition_name()
    base = load_promotion_config()
    rules = base.model_copy(
        update={
            "gate_set": base.gate_set.model_copy(
                update={
                    "burned_corpora": (CORPUS,),
                    "tier2_v1_queries": V1,
                    "tier2_v1_queries_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "judge_partition_id": partition,
                }
            )
        }
    )
    committed = load_gate_data_config()
    config = committed.model_copy(
        update={
            "smoke": committed.smoke.model_copy(update={"corpus": CORPUS, "index_name": "default"})
        }
    )
    return Smoke(settings, config, rules)


def _files(settings: Settings) -> dict[str, str]:
    """Every file of the data directory outside the index (whose writer lock is taken)."""
    root = settings.data_dir
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).parts[0] != "index"
    }


def _no_episodes(settings: Settings, corpus: str) -> tuple[str, ...]:
    return ()  # the synthetic corpus has no telemetry to prewarm


def _run(smoke: Smoke, progress: list[str], **kw: Any) -> SmokeResult:
    kw.setdefault("load_episodes", _no_episodes)
    kw.setdefault("promotion", smoke.rules)
    return run_smoke_runtime(smoke.settings, smoke.config, progress=progress.append, **kw)


def test_the_stack_scores_and_judges_without_touching_the_gate(
    smoke: Smoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> Any:
        raise AssertionError("the smoke test must not touch the gate")

    for target, name in ((Ledger, "_bytes"), (GradeStore, "read"), (GradeStore, "merge")):
        monkeypatch.setattr(target, name, forbidden)
    before = _files(smoke.settings)
    progress: list[str] = []

    result = _run(smoke, progress)

    assert result.ok, (result.problems, result.steps)
    assert result.counts["models"] == 1
    assert result.counts["queries"] == 4  # 2 Tier 1 (val) + 2 Tier 2 of the one profile
    assert result.counts["candidates scored"] > 0
    assert result.counts["judged pairs"] == 2
    order = [
        "load the published LightGBM models",
        "read the Tier 1 queries",
        "load the episodes",
        "open the search stack",
        "search the Tier 1 and Tier 2 queries",
        "close the search stack",
        "load the local judge",
        "score with LightGBM again",
    ]
    assert len(result.steps) == len(order)
    assert all(got.startswith(want) for got, want in zip(result.steps, order, strict=True))
    assert set(result.steps) <= set(progress)  # every step is announced before it runs
    # nothing was written: no ledger, gate set, report, judge cache or log
    assert _files(smoke.settings) == before
    assert str(smoke.settings.data_dir) not in "\n".join((*result.lines(), *progress))
    assert result.lines()[0] == "smoke-runtime: PASS"


def _not_burned(smoke: Smoke, monkeypatch: pytest.MonkeyPatch) -> Smoke:
    rules = smoke.rules.model_copy(
        update={
            "gate_set": smoke.rules.gate_set.model_copy(
                update={"burned_corpora": ("bench-medium",)}
            )
        }
    )
    return Smoke(smoke.settings, smoke.config, rules)


def _no_omp(smoke: Smoke, monkeypatch: pytest.MonkeyPatch) -> Smoke:
    monkeypatch.delenv("OMP_NUM_THREADS")
    return smoke


def _other_index(smoke: Smoke, monkeypatch: pytest.MonkeyPatch) -> Smoke:
    rules = smoke.rules.model_copy(
        update={
            "gate_set": smoke.rules.gate_set.model_copy(update={"burned_corpora": ("elsewhere",)})
        }
    )
    config = smoke.config.model_copy(
        update={"smoke": smoke.config.smoke.model_copy(update={"corpus": "elsewhere"})}
    )
    return Smoke(smoke.settings, config, rules)


def _other_queries(smoke: Smoke, monkeypatch: pytest.MonkeyPatch) -> Smoke:
    path = smoke.settings.data_dir / V1
    path.write_bytes(path.read_bytes() + b"\n")
    return smoke


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        (_not_burned, "not a burned corpus"),
        (_no_omp, "OMP_NUM_THREADS=1"),
        (_other_index, "holds corpus"),
        (_other_queries, "pinned sha256"),
    ],
    ids=["gate-capable-corpus", "omp", "index", "queries"],
)
def test_inputs_that_could_belong_to_a_gate_set_are_refused_before_anything_loads(
    smoke: Smoke, monkeypatch: pytest.MonkeyPatch, change: Any, needle: str
) -> None:
    changed = change(smoke, monkeypatch)
    progress: list[str] = []
    with pytest.raises(PromotionRefusedError, match=needle):
        _run(changed, progress)
    assert progress == []


def test_failures_are_problems_that_name_the_step(smoke: Smoke) -> None:
    def broken(settings: Settings, corpus: str) -> tuple[str, ...]:
        raise RuntimeError(f"cannot read {settings.data_dir}")

    result = _run(smoke, [], load_episodes=broken)
    assert not result.ok
    assert result.problems == (
        "failed with RuntimeError during: load the episodes of the smoke corpus",
    )
    # a judge that is not the registered partition is found before a counted look
    other = smoke.rules.model_copy(
        update={"gate_set": smoke.rules.gate_set.model_copy(update={"judge_partition_id": "other"})}
    )
    result = _run(smoke, [], promotion=other)
    assert not result.ok and "JudgingIncompleteError" in result.problems[0]
    assert "load the local judge" in result.problems[0]
    for directory in (smoke.settings.models_dir / ANOMALY.value).iterdir():
        directory.rename(directory.with_name("gone"))
    result = _run(smoke, [])
    assert result.problems == ("no published model under models/ to score with",)
    assert result.lines()[0] == "smoke-runtime: FAIL"


@pytest.mark.parametrize(("problems", "code"), [((), 0), (("boom",), 1)])
def test_the_command_exits_with_the_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    problems: tuple[str, ...],
    code: int,
) -> None:
    def fake(settings: Settings, config: GateDataConfig) -> SmokeResult:
        assert config.smoke.corpus == "bench-medium"
        assert config.smoke.index_name == "bench-medium-i2"  # the clone, never the frozen index
        return SmokeResult(("one",), problems, {"queries": 1})

    monkeypatch.setattr(gate_data, "run_smoke_runtime", fake)
    settings = Settings(data_dir=tmp_path / "data")
    assert gate_data.main(["smoke-runtime"], settings=settings) == code
    assert "smoke-runtime:" in capsys.readouterr().out


def test_the_command_refuses_without_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    settings = Settings(data_dir=tmp_path / "data")
    assert gate_data.main(["smoke-runtime"], settings=settings) == 1
    err = capsys.readouterr().err
    # ADR-0019 D-1: the smoke test opens the clone; the frozen index name is never used
    assert "no index named 'bench-medium-i2'" in err and str(tmp_path) not in err
    assert "named 'bench-medium'" not in err
    assert not (tmp_path / "data" / "reports").exists()
