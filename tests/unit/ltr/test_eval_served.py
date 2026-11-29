"""The evaluation and latency harnesses resolve the SERVED model through the pointer resolver
(ADR-0013 D-6): never "the latest export"; a demoted profile is timed on the RRF path."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, ClassVar

import pytest

from robosearch.ltr._eval import data, latency_run
from robosearch.ltr._eval.latency_gate import FALLBACK_RERANKER_LABEL, NO_MODEL_RERANKER_LABEL
from robosearch.ltr._promotion.pointer import (
    Demotion,
    Evidence,
    build_pointer,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr.evaluation import main
from robosearch.schemas import RankingProfile

from .test_eval_rev1_report import _rev1_report  # pyright: ignore[reportPrivateUsage]
from .test_latency_run import (
    Host,
    _fake_harness,  # pyright: ignore[reportPrivateUsage]
    _run,  # pyright: ignore[reportPrivateUsage]
)
from .test_promotion_support import ANOMALY, MINING, SCENE, GateWorld

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _resolve(world: GateWorld, **kw: Any) -> Any:
    return data.resolve_models(
        list(RankingProfile), world.paths.models, None, selection="served", ship=world.ship, **kw
    )


def _write(world: GateWorld, pointer: Any) -> None:
    before = read_pointer(world.paths.models, pointer.profile)
    with promotion_lock(world.paths, timeout_sec=1) as lock:
        write_pointer(lock, pointer, expected_digest=before.digest)


def test_served_selection_takes_the_pointed_model_and_its_pointed_twin(world: GateWorld) -> None:
    pointer = world.bootstrap("weak")
    newer = world.candidate("strong")
    world.block_of(  # a newer export under models/ and models-masked/ that nothing points at
        ANOMALY,
        newer,
        Evidence(
            kind="adr-0012-evidence",
            run_id="r",
            report_sha256="1" * 64,
            eval_set_id=None,
            look_no=None,
            fresh=False,
            rrf_verdict="PASS",
        ),
    )
    got = _resolve(world)[ANOMALY]
    assert got.info["sha256"] == pointer.model_sha256
    assert got.info["masked_sha256"] == pointer.masked_model_sha256
    assert got.model is not None and got.masked is not None
    assert (got.skip_code, got.promoted_fallback) == (None, False)
    latest = data.resolve_models([ANOMALY], world.paths.models, world.paths.masked)[ANOMALY]
    assert latest.info["sha256"] != pointer.model_sha256  # the old behaviour, opt-in only


def test_profiles_served_by_rrf_have_no_model(world: GateWorld) -> None:
    world.candidate("strong", root=world.paths.models, masked_root=world.paths.masked)
    got = _resolve(world)
    assert all(r.model is None and r.info["sha256"] is None for r in got.values())
    assert {p: r.skip_code for p, r in got.items()}[ANOMALY] == "not_promoted"
    assert got[SCENE].skip_code == "rrf_fallback"
    none = data.resolve_models([ANOMALY], None, None, selection="served", ship=world.ship)
    assert none[ANOMALY].model is None


def test_a_promoted_fallback_profile_is_marked(world: GateWorld) -> None:
    assert (
        world.promote(
            world.candidate("strong", profile=SCENE), world.register(1), profile=SCENE
        ).action
        == "promotion"
    )
    got = _resolve(world)[SCENE]
    assert got.model is not None and got.promoted_fallback


def test_the_test_split_never_evaluates_the_latest_export(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="val-split diagnostic"):
        main(["run", "--model-selection", "latest", "--data-dir", str(tmp_path)])


class _Capture:
    built: ClassVar[list[dict[RankingProfile, Any]]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        type(self).built.append(dict(kwargs["models"]))

    def close(self) -> None:
        return None


def test_a_demoted_profile_is_timed_on_the_rrf_path(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world.bootstrap("weak")
    world.bootstrap("weak", profile=MINING)
    pointer = world.pointer()
    assert pointer.version is not None and pointer.model_sha256 is not None
    demotion = Demotion(
        role="served",
        version=pointer.version,
        model_sha256=pointer.model_sha256,
        rrf_verdict="FAIL",
        reasons=("x",),
        eval_set_id="1" * 16,
        run_id="p4-gate-x",
        report_sha256="2" * 64,
        look_no=1,
    )
    _write(world, build_pointer(ANOMALY, "demotion", served=None, demotions=(demotion,)))
    real = latency_run.resolve_models
    _fake_harness(monkeypatch, world.paths.models.parent, _rev1_report())
    monkeypatch.setattr(latency_run, "resolve_models", real)
    monkeypatch.setattr("robosearch.ltr.ranker.LTRReranker", _Capture)
    _Capture.built.clear()
    out = tmp_path / "latency"
    original = latency_run.run_latency

    def with_root(args: argparse.Namespace, **kw: Any) -> int:
        args.model_root = str(world.paths.models)
        return original(args, **kw)

    monkeypatch.setattr(latency_run, "run_latency", with_root)
    assert _run(out, Host([0.5])) == 0
    (models,) = _Capture.built
    assert set(models) == {MINING}  # anomaly is demoted: no model reaches the reranker
    import json

    blocks = json.loads((out / "latency.json").read_text())
    assert blocks[ANOMALY.value]["reranker"] == NO_MODEL_RERANKER_LABEL
    assert blocks[ANOMALY.value]["served_model_sha256"] is None
    assert blocks[MINING.value]["served_model_sha256"] == world.pointer(MINING).model_sha256
    assert blocks[SCENE.value]["reranker"] == FALLBACK_RERANKER_LABEL
