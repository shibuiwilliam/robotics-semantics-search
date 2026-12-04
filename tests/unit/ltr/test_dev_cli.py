"""CLI-level refusals and the seams of ``python -m robosearch.ltr.dev_eval``.

The refusals must happen BEFORE a settings object, a qrels directory or a stack is touched: the
seams are replaced by functions that fail the test if they are reached.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robosearch.ltr import dev_eval
from robosearch.ltr._dev.data import PinnedQrels
from robosearch.ltr._dev.guards import DevInputError, check_no_protected_path
from robosearch.ltr._dev.ledger import LEDGER_FILE, DevLedger
from robosearch.ltr._dev.report import make_report
from tests.unit.ltr.test_dev_support import FakeProvider, make_qrels, queries_for

pytestmark = pytest.mark.unit
BASE = "g2-s42-c251d80c1-fdb0bf2b0-q1000"
AUG = f"{BASE}-aug0123abcd"


@pytest.fixture(autouse=True)
def _no_real_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("a refusal must happen before any real I/O")

    monkeypatch.setattr(dev_eval, "_open_provider", boom)
    monkeypatch.setattr(dev_eval, "_load_qrels", boom)


def _run(*argv: str) -> int:
    return dev_eval.main(list(argv))


def test_the_original_index_name_is_refused_before_anything_opens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run("ja-select", "--tier1-version", BASE, "--index-name", "bench-medium") == 2
    assert "writer lock" in capsys.readouterr().err


@pytest.mark.parametrize("index", ["bench-gate", "bench-gate2", "bench-small", "bench-medium-i2/"])
def test_gate_and_foreign_indices_are_refused(index: str) -> None:
    assert _run("criteria", "--tier1-version", BASE, "--index-name", index, "--candidate", "x") == 2


@pytest.mark.parametrize(
    ("version", "index", "extra"),
    [
        ("latest", "bench-medium-i2", []),
        (BASE, "bench-medium", []),
        (BASE, "bench-gate2", []),
        (BASE, "bench-medium-i2", ["--corpus", "bench-gate2"]),
        (BASE, "bench-medium-i2", ["--profile", "training_data_mining"]),
        (BASE, "bench-medium-i2", ["--report-dir", "data/reports/p4-iter2/../p4-gate/x"]),
    ],
)
def test_null_pass_share_has_the_refusals_of_the_other_commands(
    version: str, index: str, extra: list[str]
) -> None:
    argv = ["null-pass-share", "--tier1-version", version, "--index-name", index]
    assert _run(*argv, "--candidate", "x", *extra) == 2


@pytest.mark.parametrize("version", ["latest", "newest", "g2-s42", "../x"])
def test_unpinned_versions_are_refused(version: str) -> None:
    assert _run("ja-select", "--tier1-version", version, "--index-name", "bench-medium-i2") == 2


def test_a_missing_version_is_an_argparse_error() -> None:
    with pytest.raises(SystemExit) as exc:
        _run("ja-select", "--index-name", "bench-medium-i2")
    assert exc.value.code == 2


@pytest.mark.parametrize("corpus", ["bench-gate", "bench-gate2", "bench-small"])
def test_gate_corpora_are_refused(corpus: str) -> None:
    code = _run(
        "ja-select",
        "--tier1-version",
        BASE,
        "--index-name",
        "bench-medium-i2",
        "--corpus",
        corpus,
    )
    assert code == 2


def test_the_test_split_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    code = _run(
        "breakdown", "--fold", "test", "--tier1-version", BASE, "--index-name", "bench-medium-i2"
    )
    assert code == 2 and "test" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--labels-root", "data/labels/tier2"),
        ("--report-dir", "data/reports/p4-gate/x"),
        ("--report-dir", "data/reports/p3-eval/p3-eval-cf330fdf543c"),
    ],
)
def test_tier2_and_evidence_paths_are_refused(flag: str, value: str) -> None:
    code = _run(
        "ja-select", "--tier1-version", BASE, "--index-name", "bench-medium-i2", flag, value
    )
    assert code == 2


def test_ja_commands_need_a_base_version_and_adopt_needs_an_augmented_one() -> None:
    common = ["--index-name", "bench-medium-i2"]
    assert _run("ja-select", "--tier1-version", AUG, *common) == 2
    assert _run("ja-confirm", "--tier1-version", AUG, *common, "--selection-report", "r.json") == 2
    adopt = ["augment-adopt", "--tier1-version", BASE, *common]
    adopt += ["--aug-candidate", "a", "--without-candidate", "b"]
    assert _run(*adopt) == 2


def test_a_candidate_directory_under_tier2_is_refused() -> None:
    with pytest.raises(DevInputError):
        check_no_protected_path(Path("data/labels/tier2/x"))


# ------------------------------------------------ RV-5 F2 findings 1 and 2 at the CLI level
def _settings_at(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    def settings_of(_: str | None) -> Any:
        return SimpleNamespace(data_dir=data_dir)

    monkeypatch.setattr(dev_eval, "_settings", settings_of)


def _adopt_argv(report_dir: Path) -> list[str]:
    return [
        "augment-adopt", "--tier1-version", AUG, "--index-name", "bench-medium-i2",
        "--aug-candidate", "a", "--without-candidate", "b", "--report-dir", str(report_dir),
    ]  # fmt: skip


@pytest.mark.parametrize("command", ["ja-select", "ledger", "record-defect"])
def test_a_report_dir_that_traverses_into_the_frozen_evidence_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "reports" / "p3-eval" / "p3-eval-cf330fdf543c").mkdir(parents=True)
    (data_dir / "reports" / "p4-iter2").mkdir(parents=True)
    _settings_at(monkeypatch, data_dir)
    sneaky = data_dir / "reports" / "p4-iter2" / ".." / "p3-eval" / "p3-eval-cf330fdf543c"
    argv = {
        "ja-select": ["--tier1-version", BASE, "--index-name", "bench-medium-i2"],
        "ledger": [],
        "record-defect": ["--kind", "criteria", "--note", "x"],
    }[command]
    assert _run(command, *argv, "--report-dir", str(sneaky)) == 2
    assert sorted(p.name for p in (data_dir / "reports" / "p3-eval").rglob("*")) == [
        "p3-eval-cf330fdf543c"
    ]


def test_the_logs_of_a_data_dir_not_named_data_are_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "scratch-store"
    (data_dir / "logs").mkdir(parents=True)
    _settings_at(monkeypatch, data_dir)
    argv = ["ja-select", "--tier1-version", BASE, "--index-name", "bench-medium-i2"]
    assert _run(*argv, "--report-dir", str(data_dir / "logs" / "x")) == 2
    assert _run(*argv, "--labels-root", str(data_dir / "logs")) == 2
    assert not (data_dir / "logs" / "x").exists()


# ------------------------------------------------- RV-5 F4: case-insensitive volumes (APFS)
@pytest.mark.parametrize(
    "variant",
    [
        ("reports", "P3-EVAL", "p3-eval-cf330fdf543c"),
        ("REPORTS", "P4-Gate", "x"),
        ("LOGS",),
        ("labels", "Tier2", "x"),
    ],
)
def test_breakdown_refuses_a_case_variant_of_the_frozen_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variant: tuple[str, ...]
) -> None:
    """``breakdown --fold train --report-dir <data>/reports/P3-EVAL/...`` would otherwise write
    into the frozen G3 evidence on a case-insensitive volume (ADR-0019 D-1)."""
    data_dir = tmp_path / "data"
    evidence = data_dir / "reports" / "p3-eval" / "p3-eval-cf330fdf543c"
    evidence.mkdir(parents=True)
    for root in ("reports/p4-gate", "logs", "labels/tier2"):
        (data_dir / root).mkdir(parents=True)
    _settings_at(monkeypatch, data_dir)
    before = sorted(str(p.relative_to(data_dir)) for p in data_dir.rglob("*"))
    argv = ["breakdown", "--fold", "train", "--tier1-version", BASE]
    argv += ["--index-name", "bench-medium-i2", "--report-dir", str(data_dir.joinpath(*variant))]
    assert _run(*argv) == 2
    assert sorted(str(p.relative_to(data_dir)) for p in data_dir.rglob("*")) == before


def test_breakdown_refuses_the_relative_case_variant_named_in_the_finding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # the relative path must never reach the repository's data/
    evidence = tmp_path / "data" / "reports" / "p3-eval" / "p3-eval-cf330fdf543c"
    evidence.mkdir(parents=True)
    _settings_at(monkeypatch, tmp_path / "data")
    argv = ["breakdown", "--fold", "train", "--tier1-version", BASE]
    argv += ["--index-name", "bench-medium-i2"]
    code = _run(*argv, "--report-dir", "data/reports/P3-EVAL/p3-eval-cf330fdf543c")
    assert code == 2 and "protected path" in capsys.readouterr().err
    assert list(evidence.iterdir()) == []


def test_a_fresh_report_dir_cannot_reset_the_val_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    active = DevLedger(data_dir / "reports" / "p4-iter2")
    active.finish(active.begin("augment-adopt", {}), status="ok", digest="a" * 64)
    active.finish(active.begin("criteria", {}), status="ok", digest="b" * 64)
    _settings_at(monkeypatch, data_dir)
    for fresh in (data_dir / "reports" / "p4-iter2-rerun", tmp_path / "outside"):
        assert _run(*_adopt_argv(fresh)) == 2  # before qrels, candidates or the provider
        assert "cannot be reset" in capsys.readouterr().err
        code = _run("record-defect", "--report-dir", str(fresh), "--kind", "augment-adopt",
                    "--note", "x")  # fmt: skip
        assert code == 2
        assert not fresh.exists()
    # the active ledger itself refuses the once-only adoption a second time (before any I/O)
    assert _run(*_adopt_argv(data_dir / "reports" / "p4-iter2")) == 2
    assert "augment-adopt" in capsys.readouterr().err
    assert active.val_evaluations() == 2


# ---------------------------------------------------------------------------------- seams
def _wire(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: FakeProvider) -> None:
    train, g1 = queries_for("train", per_profile=3)
    val, g2 = queries_for("val", per_profile=3, first_ordinal=1000)
    qrels = make_qrels([*train, *val], {**g1, **g2})

    def load_qrels(args: argparse.Namespace, settings: Any) -> PinnedQrels:
        return PinnedQrels(qrels, args.tier1_version, "a" * 64)

    def open_provider(args: argparse.Namespace, settings: Any) -> FakeProvider:
        return provider

    def settings_of(data_dir: str | None) -> Any:
        return SimpleNamespace(data_dir=tmp_path)

    monkeypatch.setattr(dev_eval, "_load_qrels", load_qrels)
    monkeypatch.setattr(dev_eval, "_open_provider", open_provider)
    monkeypatch.setattr(dev_eval, "_settings", settings_of)


def test_ja_select_writes_a_deterministic_report_and_no_ledger(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire(monkeypatch, tmp_path, FakeProvider({}))
    out = tmp_path / "reports"
    argv = [
        "ja-select",
        "--tier1-version",
        BASE,
        "--index-name",
        "bench-medium-i2",
        "--report-dir",
        str(out),
    ]
    assert _run(*argv) == 0
    first = sorted(p.name for p in out.glob("ja-select-*.json"))
    assert len(first) == 1
    assert not (out / LEDGER_FILE).exists()
    assert "not applicable" in capsys.readouterr().out  # train: no val count
    _wire(monkeypatch, tmp_path, FakeProvider({}))
    assert _run(*argv) == 0
    assert sorted(p.name for p in out.glob("ja-select-*.json")) == first  # same digest, same file
    report = json.loads((out / first[0]).read_text())
    assert report["body"]["inputs"]["tier1_manifest_sha256"] == "a" * 64


def test_ja_confirm_then_the_ledger_command_show_the_val_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pos: dict[str, dict[Any, int]] = {"C0": {}, "J1": {}}
    _wire(monkeypatch, tmp_path, FakeProvider(pos))
    out = tmp_path / "reports"
    common = ["--tier1-version", BASE, "--index-name", "bench-medium-i2", "--report-dir", str(out)]
    assert _run("ja-select", *common) == 0
    sel = next(out.glob("ja-select-*.json"))
    # nothing is eligible with identical positions (no positive mining delta): force a chosen J1
    doc = json.loads(sel.read_text())
    doc["body"]["selection"]["chosen"] = "J1"
    forged = make_report("ja-select", doc["body"], ledger=None)
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(forged))
    capsys.readouterr()
    _wire(monkeypatch, tmp_path, FakeProvider(pos))
    assert _run("ja-confirm", *common, "--selection-report", str(path)) == 0
    assert "val evaluations so far: 1" in capsys.readouterr().out
    _wire(monkeypatch, tmp_path, FakeProvider(pos))
    assert _run("ja-confirm", *common, "--selection-report", str(path)) == 2  # once
    capsys.readouterr()
    assert _run("ledger", "--report-dir", str(out)) == 0
    assert json.loads(capsys.readouterr().out)["val_evaluations"] == 1
    assert DevLedger(out).summary()["val_evaluations"] == 1
    assert (
        _run("record-defect", "--report-dir", str(out), "--kind", "ja-confirm", "--note", "x") == 0
    )
    assert DevLedger(out).summary()["defects"] == 1


def test_null_pass_share_runs_through_the_cli_and_is_a_counted_val_evaluation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from robosearch.ltr._dev.models import CandidateScorers, RandomScorer

    _wire(monkeypatch, tmp_path, FakeProvider({}))
    seen: dict[str, Any] = {}

    def load_candidate(directory: str, masked: str | None, null_dir: str | None, *a: Any,
                       **k: Any) -> tuple[CandidateScorers, list[Any]]:  # fmt: skip
        seen.update(masked=masked, with_nulls=k.get("with_nulls"))
        members = [RandomScorer(20000 + i) for i in range(99)]
        return CandidateScorers(RandomScorer(1), None, members, {"model_sha256": "m" * 64}), []

    monkeypatch.setattr(dev_eval, "_load_candidate", load_candidate)
    out = tmp_path / "reports" / "p4-iter2"
    argv = ["null-pass-share", "--tier1-version", AUG, "--index-name", "bench-medium-i2",
            "--candidate", "c", "--report-dir", str(out)]  # fmt: skip
    assert _run(*argv) == 0
    assert seen == {"masked": None, "with_nulls": True}
    (path,) = out.glob("null-pass-share-*.json")
    report = json.loads(path.read_text())
    assert report["body"]["decides"] == "nothing" and report["body"]["n_members"] == 99
    assert DevLedger(out).summary()["by_kind"] == {"null-pass-share": 1}
    assert "val evaluations so far: 1" in capsys.readouterr().out
