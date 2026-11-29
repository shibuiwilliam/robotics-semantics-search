"""``robosearch-eval-report-v1``: schema validation, digest, rendering and atomic output."""

from __future__ import annotations

import copy
import importlib
import io
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._eval.quality import build_profile_quality
from robosearch.ltr._eval.report import (
    ReportSchemaError,
    build_report,
    lists_digest,
    lists_parquet_bytes,
    quality_digest,
    render_markdown,
    validate_report,
    write_lists_parquet,
)
from robosearch.ltr.evaluation import rederive_decisions

from .test_eval_planted import good, planted_records
from .test_eval_support import cfg, sid, spans

pytestmark = pytest.mark.unit
CFG = cfg()


def make_report(model: Any = good) -> dict[str, Any]:
    recs, gt = planted_records("scene_discovery", model=model, masked=model)
    pq = build_profile_quality(
        profile="scene_discovery",
        records=recs,
        dropped=[],
        cfg=CFG,
        spans=spans(),
        gt=gt,
        tier2=None,
        mask_empty=False,
        div_random=None,
    )
    return build_report(
        run_id="p3-eval-x",
        generated_at="2026-01-01T00:00:00+00:00",
        host={"chip": "c", "os": "o", "load_avg_start": 0.0, "load_avg_end": 0.0},
        inputs={
            "tier1": {
                "version": "v",
                "manifest_sha256": "x",
                "config_sha256": "y",
                "n_test_queries_by_profile": {"scene_discovery": 80},
            },
            "tier2": {"queries_sha256": "q", "qrels_files": {}, "judge_partition_id": "p"},
            "index": {"name": "i", "manifest_sha256": "m", "corpus_fingerprint": "c"},
            "configs": {},
            "models": {},
            "query_vectors_sha256": "v",
        },
        settings=CFG.settings_block(0.8),
        profiles={"scene_discovery": pq},
        lists_digests={"scene_discovery": "d"},
    )


def test_a_built_report_validates_and_has_the_adr_top_level() -> None:
    report = make_report()
    validate_report(report)
    assert set(report) == {
        "schema",
        "adr",
        "run_id",
        "generated_at",
        "host",
        "inputs",
        "settings",
        "quality",
        "decisions",
        "latency",
        "quality_digest",
    }
    assert report["schema"] == "robosearch-eval-report-v1" and report["adr"] == "0009"
    q = report["quality"]["scene_discovery"]
    assert {"n", "tier1", "tier2", "targets", "dropped_queries"} <= set(q)
    assert set(q["n"]) >= {
        "tier1_test",
        "tier1_defined_ndcg",
        "tier2",
        "tier2_defined",
        "empty_pool",
        "clipped",
    }
    assert {"rrf", "model", "masked", "delta"} <= set(q["tier1"])
    assert {"rrf", "model", "delta", "coverage", "by_lang", "judge_precheck"} <= set(q["tier2"])
    assert set(report["decisions"]["scene_discovery"]) == {
        "t1_strict",
        "t2_positive",
        "t2_strong",
        "rule_relearning",
        "verdict",
        "reasons",
    }
    assert isinstance(report["decisions"]["g3"], str)


def test_the_report_is_strict_json_without_nan() -> None:
    text = canonical_json(make_report())
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["quality_digest"]


def test_the_digest_is_over_quality_and_decisions_only() -> None:
    report = make_report()
    assert report["quality_digest"] == quality_digest(report["quality"], report["decisions"])
    other = copy.deepcopy(report)
    other["latency"] = {"scene_discovery": {"p95": 5}}
    other["generated_at"] = "2030-01-01T00:00:00+00:00"
    other["host"]["load_avg_start"] = 99.0
    validate_report(other)  # outside the digest


MUTATIONS: list[Callable[[dict[str, Any]], object]] = [
    lambda r: r.pop("quality_digest"),
    lambda r: r.__setitem__("schema", "robosearch-eval-report-v0"),
    lambda r: r.__setitem__("adr", "0008"),
    lambda r: r["settings"].pop("tau"),
    lambda r: r["host"].pop("chip"),
    lambda r: r["inputs"]["tier1"].pop("manifest_sha256"),
    lambda r: r["quality"]["scene_discovery"]["n"].pop("clipped"),
    lambda r: r["quality"]["scene_discovery"]["tier1"].pop("delta"),
    lambda r: r["quality"]["scene_discovery"].pop("targets"),
    lambda r: r["decisions"]["scene_discovery"].__setitem__("verdict", "MAYBE"),
    lambda r: r["decisions"].pop("g3"),
    lambda r: r["decisions"].__setitem__("sim_config_match", r["decisions"]["scene_discovery"]),
]


@pytest.mark.parametrize("mutate", MUTATIONS)
def test_structural_violations_are_rejected(mutate: Callable[[dict[str, Any]], object]) -> None:
    report = make_report()
    mutate(report)
    with pytest.raises(ReportSchemaError):
        validate_report(report)


def test_a_tampered_number_breaks_the_digest() -> None:
    report = make_report()
    report["quality"]["scene_discovery"]["tier1"]["model"]["ndcg@10"] = 0.999
    with pytest.raises(ReportSchemaError, match="quality_digest"):
        validate_report(report)


def test_markdown_is_rendered_from_the_report_alone() -> None:
    report = make_report()
    md = render_markdown(report)
    assert "scene_discovery" in md and "NDCG@10" in md
    assert report["quality_digest"] in md
    assert "PASS" in md
    assert render_markdown(report) == md  # pure


def test_verdicts_can_be_rederived_from_a_stored_report() -> None:
    for model in (good,):
        report = make_report(model)
        again = rederive_decisions(report)
        assert again == report["decisions"]
    # a doctored (but self-consistent) evidence block changes the verdict
    report = make_report()
    report["quality"]["scene_discovery"]["tier1"]["delta"]["ndcg@10"]["ci95"] = [-0.1, 0.2]
    assert rederive_decisions(report)["scene_discovery"]["verdict"] == "FAIL"


def test_atomic_write_replaces_without_leaving_a_temp_file(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "report.json"
    atomic_write_bytes(target, b"one")
    atomic_write_bytes(target, b"two")
    assert target.read_bytes() == b"two"
    assert [p.name for p in target.parent.iterdir()] == ["report.json"]


def test_atomic_write_failure_keeps_the_old_file_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "report.json"
    atomic_write_bytes(target, b"old")

    def boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_bytes(target, b"new")
    monkeypatch.undo()
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]


def test_lists_parquet_has_the_adr_columns_and_a_stable_digest(tmp_path: Path) -> None:
    rows = [
        (1, "q1", "rrf", 1, sid(1), 0.5, 3),
        (1, "q1", "rrf", 2, sid(2), 0.25, None),
        (2, "q2", "model", 1, sid(3), 1.5, 0),
    ]
    path = tmp_path / "lists.parquet"
    write_lists_parquet(path, rows)
    pq = importlib.import_module("pyarrow.parquet")
    table = pq.read_table(io.BytesIO(path.read_bytes()))
    assert table.column_names == [
        "tier",
        "query_id",
        "ranker",
        "rank",
        "segment_id",
        "score",
        "grade",
    ]
    assert table.num_rows == 3
    assert table.column("grade").to_pylist() == [3, None, 0]
    assert lists_parquet_bytes(rows) == lists_parquet_bytes(rows)
    assert lists_digest(rows) == lists_digest(list(rows))
    assert lists_digest(rows) != lists_digest(rows[::-1])
    assert lists_digest(rows) != lists_digest([(*rows[0][:5], 0.5000001, 3), *rows[1:]])
