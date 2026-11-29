"""The ranking-evaluation harness on the REAL bench-medium index, lake and Tier 1 / Tier 2 labels.

A pilot (2 Tier 1 test and 2 Tier 2 queries per profile) runs through the real stack (router,
three query-side embedders on cpu, the 44k-segment index, the DTW hook) twice into two fresh
directories (so the query vectors are embedded twice): the reports must validate against
``robosearch-eval-report-v1`` and their ``quality_digest`` must be bit-identical (ADR-0009 D7.3).
When exported models exist, one more pilot scores them (the F2 path: torch and LightGBM in one
process) and checks that the model rows appear. Needs the weights of the query-side embedders and
opens ``data/index/bench-medium`` with its EXCLUSIVE writer lock, so it is a ``models`` test and
runs only under the heavy lock, with ``OMP_NUM_THREADS=1``::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 --label p3-12-eval-test -- \\
        env ROBOSEARCH_WORKERS=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \\
        uv run --no-sync pytest -m "models and integration" -s tests/integration/test_eval_real.py

Nothing under ``data/`` is written (``--out-dir`` points into ``tmp_path``). Skipped only when the
index, the lake, the Tier 1 qrels or the Tier 2 files are absent.
"""

from __future__ import annotations

import importlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval.report import validate_report
from robosearch.ltr.evaluation import main
from robosearch.schemas import RankingProfile

DATA = Path(__file__).resolve().parents[2] / "data"
INDEX = DATA / "index" / "bench-medium"
TIER1 = DATA / "labels" / "tier1" / "bench-medium"
TIER2 = DATA / "labels" / "tier2" / "qrels" / "v1" / "manifest.json"
MODELS = DATA / "models"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.models,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(
        not (INDEX / "index_manifest.json").is_file()
        or not (DATA / "lake" / "episodes").is_dir()
        or not any(TIER1.glob("*/manifest.json"))
        or not TIER2.is_file(),
        reason="data/index/bench-medium, the lake or the Tier 1 / Tier 2 labels are absent",
    ),
]


def _run(out: Path, *extra: str) -> dict[str, Any]:
    code = main(
        [
            "run",
            "--limit-per-profile",
            "2",
            "--data-dir",
            str(DATA),
            "--out-dir",
            str(out),
            "--model-root",
            str(out / "no-models"),
            *extra,
        ]
    )
    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    return report


def test_two_pilot_runs_give_a_bit_identical_quality_digest(tmp_path: Path) -> None:
    a = _run(tmp_path / "a", "--fresh-vectors")
    b = _run(tmp_path / "b", "--fresh-vectors")
    assert a["quality_digest"] == b["quality_digest"]
    assert a["inputs"]["query_vectors_sha256"] == b["inputs"]["query_vectors_sha256"]
    for name in (p.value for p in RankingProfile):
        assert a["quality"][name]["determinism"] == b["quality"][name]["determinism"]
        assert a["quality"][name]["tier1"]["model"] is None  # no model root: not_run
        assert a["quality"][name]["n"]["tier1_test"] == 2
    assert a["decisions"]["g3"] == "not_evaluable"
    pq = importlib.import_module("pyarrow.parquet")
    table = pq.read_table(io.BytesIO((tmp_path / "a" / "lists.parquet").read_bytes()))
    assert table.num_rows > 0
    assert set(table.column("ranker").to_pylist()) == {"rrf", "rrf_nms_only"}
    # the displayed lists are cut at 50 and the replay run reproduces them
    ranks = table.column("rank").to_pylist()
    assert max(ranks) <= 50


def test_the_replay_of_stored_vectors_reproduces_the_digest(tmp_path: Path) -> None:
    out = tmp_path / "r"
    first = _run(out)
    second = _run(out)  # same directory: the stored query vectors are replayed
    assert first["quality_digest"] == second["quality_digest"]


@pytest.mark.skipif(
    not any(MODELS.glob("*/*/manifest.json")), reason="no exported model under data/models"
)
def test_exported_models_are_scored_through_the_real_ltr_reranker(tmp_path: Path) -> None:
    out = tmp_path / "m"
    code = main(
        [
            "run",
            "--limit-per-profile",
            "2",
            "--data-dir",
            str(DATA),
            "--out-dir",
            str(out),
            "--model-root",
            str(MODELS),
        ]
    )
    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    for name in (p.value for p in RankingProfile):
        model_row = report["quality"][name]["tier1"]["model"]
        if report["inputs"]["models"][name]["sha256"] is None:
            assert model_row is None
        else:
            assert model_row is not None and model_row["ndcg@10"] is not None
            assert report["inputs"]["models"][name]["feature_spec_hash"]


def test_a_val_pilot_reads_the_validation_fold_without_tier2_or_a_verdict(tmp_path: Path) -> None:
    """``--split val`` (D-030): Tier 1 validation queries, no Tier 2 file read, no verdict."""
    val = _run(tmp_path / "val", "--split", "val")
    assert val["split"] == "val"
    assert val["decisions"]["g3"] == "not_applicable_val_split"
    assert val["inputs"]["tier2"]["queries_sha256"] is None
    for name in (p.value for p in RankingProfile):
        n = val["quality"][name]["n"]
        assert n["tier1_test"] == 2 and n["tier2"] == 0
        assert val["decisions"][name]["verdict"] == "not_applicable_val_split"
        assert val["quality"][name]["tier1"]["rrf"] is not None
    test = _run(tmp_path / "test")
    assert "split" not in test
    assert val["run_id"].startswith("p3-eval-val-") and val["run_id"] != test["run_id"]
    # the val queries are not the test queries
    assert (
        val["inputs"]["tier1"]["test_query_ids_sha256"]
        != test["inputs"]["tier1"]["test_query_ids_sha256"]
    )


def test_a_scratch_profiles_file_is_recorded_by_hash_and_changes_the_run_id(
    tmp_path: Path,
) -> None:
    import yaml

    from robosearch.search._orchestrator.config import default_profiles_path

    doc = yaml.safe_load(default_profiles_path().read_text(encoding="utf-8"))
    doc["profiles"]["training_data_mining"] = {
        **(doc["profiles"]["training_data_mining"] or {}),
        "mmr_lambda": 0.9,
    }
    scratch = tmp_path / "scratch_profiles.yaml"
    scratch.write_text(yaml.safe_dump(doc), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    base = _run(tmp_path / "base")
    over = _run(tmp_path / "over", "--profiles-config", str(scratch))
    assert over["inputs"]["profiles"]["override"] is True
    assert over["inputs"]["profiles"]["overridden_keys"] == [
        "profiles.training_data_mining.mmr_lambda"
    ]
    assert base["inputs"]["profiles"]["override"] is False
    assert over["run_id"] != base["run_id"]
    assert str(tmp_path) not in json.dumps(over)
