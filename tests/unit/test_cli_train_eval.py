"""Tests for ``robosearch train`` and ``robosearch eval run|verdict|latency`` (PLAN.md P3-15).

``train`` runs for real (LightGBM, tiny synthetic frames written with ``TrainingSet.save`` into the
hermetic tmp data dir, a tiny trainer config, the MLflow file store under the same tmp dir).
``eval`` delegates to ``robosearch.ltr.evaluation.main``, replaced here by a fake module that is
installed through a meta-path finder, so the test sees ``OMP_NUM_THREADS`` at the moment the
harness is IMPORTED (the real harness needs the index, embedders and an hour; the real runs were
done by hand, see the task report).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
import types
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.cli import EvalSplit, VerdictRule, app
from robosearch.schemas.ltr import RankingProfile
from robosearch.settings import Settings, get_settings
from tests.unit.ltr.test_trainer_support import make_config, make_training_set

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

runner = CliRunner()
CORPUS = "bench-medium"
SENSOR = RankingProfile.sensor_anomaly_debug.value  # non-empty ablation mask
SCENE = RankingProfile.scene_discovery.value  # empty ablation mask


@pytest.fixture
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    """The ``train`` / ``eval`` commands pin OMP_NUM_THREADS in ``os.environ``: undo it."""
    before = dict(os.environ)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k != "PYTEST_CURRENT_TEST"]:
            del os.environ[key]
        os.environ.update(before)


# =================================================================================== train
@pytest.fixture
def settings() -> Settings:
    return get_settings()


def write_frames(
    settings: Settings,
    version: str,
    profiles: Sequence[str] = (SENSOR, SCENE),
    *,
    mtime: int | None = None,
) -> Path:
    """A tiny frames version (one Parquet per profile + a manifest) under the tmp data dir."""
    directory = settings.labels_dir / "frames" / CORPUS / version
    directory.mkdir(parents=True, exist_ok=True)
    ts = make_training_set(
        seed=5, queries={"train": 16, "val": 6, "test": 6}, candidates=10, noise=0.2
    )
    for name in profiles:
        ts.save(directory / f"{name}.parquet")
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"version": version}), encoding="utf-8")
    if mtime is not None:
        os.utime(manifest, ns=(mtime, mtime))
    return directory


@pytest.fixture
def trainer_config(tmp_path: Path) -> Path:
    cfg = make_config(num_boost_round=8, early_stopping_rounds=4)
    path = tmp_path / "trainer.yaml"
    # JSON is valid YAML
    path.write_text(json.dumps(cfg.model_dump(mode="json")), encoding="utf-8")
    return path


def train_json(*argv: str) -> dict[str, Any]:
    result = runner.invoke(app, ["train", *argv, "--json"])
    assert result.exit_code == 0, result.output
    body: dict[str, Any] = json.loads(result.stdout)
    return body


def test_train_without_frames_refuses_with_one_line_listing_the_versions(
    settings: Settings, trainer_config: Path, tmp_path: Path
) -> None:
    write_frames(settings, "v-old", profiles=(SCENE,), mtime=1_000_000_000)
    write_frames(settings, "v-new", profiles=(SCENE,), mtime=2_000_000_000)
    result = runner.invoke(
        app, ["train", "--profile", SENSOR, "--config", str(trainer_config), "--no-export"]
    )
    assert result.exit_code == 1
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: no training frames for profile")
    assert "available versions: v-new, v-old" in lines[0]  # newest first
    assert str(tmp_path) not in result.output
    assert result.stdout == ""


def test_train_with_no_frames_at_all_says_none(trainer_config: Path) -> None:
    result = runner.invoke(
        app, ["train", "--profile", SCENE, "--config", str(trainer_config), "--no-export"]
    )
    assert result.exit_code == 1
    assert "available versions: none" in result.stderr


def test_train_unknown_explicit_version_is_refused(
    settings: Settings, trainer_config: Path
) -> None:
    write_frames(settings, "v1")
    result = runner.invoke(
        app,
        ["train", "--profile", SENSOR, "--frames-version", "v2", "--config", str(trainer_config)],
    )
    assert result.exit_code == 1
    assert "version 'v2'" in result.stderr and "available versions: v1" in result.stderr


def test_train_defaults_to_the_newest_version_and_honours_an_explicit_one(
    settings: Settings, trainer_config: Path
) -> None:
    write_frames(settings, "v-new", mtime=2_000_000_000)
    write_frames(settings, "v-old", mtime=1_000_000_000)
    args = ["--profile", SCENE, "--config", str(trainer_config), "--no-export"]
    assert train_json(*args)["profiles"][SCENE]["frames_version"] == "v-new"
    explicit = train_json(*args, "--frames-version", "v-old")
    assert explicit["profiles"][SCENE]["frames_version"] == "v-old"


def test_train_newest_version_must_hold_the_profile(
    settings: Settings, trainer_config: Path
) -> None:
    write_frames(settings, "v-old", profiles=(SENSOR,), mtime=1_000_000_000)
    write_frames(settings, "v-new", profiles=(SCENE,), mtime=2_000_000_000)
    body = train_json("--profile", SENSOR, "--config", str(trainer_config), "--no-export")
    assert body["profiles"][SENSOR]["frames_version"] == "v-old"


def test_test_metrics_are_hidden_by_default(settings: Settings, trainer_config: Path) -> None:
    write_frames(settings, "v1")
    args = ["--profile", SCENE, "--config", str(trainer_config), "--no-export"]
    body = train_json(*args)
    assert set(body["profiles"][SCENE]["metrics"]) == {"val"}
    assert body["report_test"] is False
    assert "test" not in json.dumps(body["profiles"][SCENE]["metrics"])

    text = runner.invoke(app, ["train", *args])
    assert text.exit_code == 0, text.output
    assert "val metrics" in text.stdout
    assert "test metrics withheld" in text.stdout
    assert "test metrics\n" not in text.stdout and "test metrics" not in text.stderr


def test_test_metrics_are_shown_with_report_test(settings: Settings, trainer_config: Path) -> None:
    write_frames(settings, "v1")
    args = ["--profile", SCENE, "--config", str(trainer_config), "--no-export", "--report-test"]
    body = train_json(*args)
    metrics = body["profiles"][SCENE]["metrics"]
    assert set(metrics) == {"val", "test"}
    assert {"ndcg@10", "mrr", "recall@10"} <= set(metrics["test"]["full"])
    assert metrics["test"]["rrf"]["ndcg@10"] != metrics["test"]["full"]["ndcg@10"]

    text = runner.invoke(app, ["train", *args])
    assert "  test metrics\n" in text.stdout and "withheld" not in text.stdout


def test_masked_twin_is_skipped_on_an_empty_mask(
    settings: Settings, trainer_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No profile has an empty ablation mask any more (RV-3 fix A): force one for this path.
    def no_mask(_profile: object) -> frozenset[str]:
        return frozenset()

    monkeypatch.setattr("robosearch.ltr._labels.leakage.ablation_feature_mask", no_mask)
    write_frames(settings, "v1")
    body = train_json("--profile", SCENE, "--config", str(trainer_config))
    entry = body["profiles"][SCENE]
    assert entry["ablation_mask"] == []
    assert "empty ablation mask" in entry["masked_twin"]
    assert entry["metrics"]["val"]["masked"] is None
    assert set(entry["exports"]) == {"full"}
    assert not (settings.data_dir / "models-masked").exists()

    text = runner.invoke(
        app, ["train", "--profile", SCENE, "--config", str(trainer_config), "--no-export"]
    )
    assert "note: masked twin skipped: empty ablation mask" in text.stdout


def test_masked_twin_is_trained_and_exported_separately(
    settings: Settings, trainer_config: Path
) -> None:
    write_frames(settings, "v1")
    entry = train_json("--profile", SENSOR, "--config", str(trainer_config))["profiles"][SENSOR]
    assert entry["masked_twin"] == "trained" and entry["ablation_mask"]
    assert entry["metrics"]["val"]["masked"]["ndcg@10"] >= 0.0
    assert set(entry["exports"]) == {"full", "masked"}
    full, masked = entry["exports"]["full"], entry["exports"]["masked"]
    assert full["path"].startswith(f"data/models/{SENSOR}/")
    assert masked["path"].startswith(f"data/models-masked/{SENSOR}/")
    assert full["path"].endswith(full["version"]) and masked["path"].endswith(masked["version"])
    for exported in (full, masked):
        directory = settings.data_dir.parent / exported["path"]
        assert (directory / "model.txt").is_file() and (directory / "manifest.json").is_file()
        assert exported["mlflow_run_id"]
    # the masked artifact really dropped the ablation features
    side = json.loads(
        (settings.data_dir.parent / masked["path"] / "model.json").read_text(encoding="utf-8")
    )
    assert side["mask"] == entry["ablation_mask"]


def test_no_masked_trains_the_full_model_only(settings: Settings, trainer_config: Path) -> None:
    write_frames(settings, "v1")
    body = train_json("--profile", SENSOR, "--config", str(trainer_config), "--no-masked")
    entry = body["profiles"][SENSOR]
    assert "--no-masked" in entry["masked_twin"]
    assert set(entry["exports"]) == {"full"}
    assert not (settings.data_dir / "models-masked").exists()


def test_no_export_writes_no_model_and_no_mlflow_run(
    settings: Settings, trainer_config: Path
) -> None:
    write_frames(settings, "v1")
    body = train_json("--profile", SENSOR, "--config", str(trainer_config), "--no-export")
    assert body["export"] is False and body["profiles"][SENSOR]["exports"] == {}
    assert not settings.models_dir.exists() or not any(settings.models_dir.iterdir())
    assert not (settings.data_dir / "models-masked").exists()
    assert not settings.mlflow_dir.exists() or not any(settings.mlflow_dir.iterdir())


def test_export_registers_the_mlflow_run_in_the_local_store(
    settings: Settings, trainer_config: Path
) -> None:
    from robosearch.ltr.trainer import find_runs, load_trainer_config

    write_frames(settings, "v1")
    entry = train_json("--profile", SCENE, "--config", str(trainer_config))["profiles"][SCENE]
    runs = find_runs(load_trainer_config(trainer_config), RankingProfile(SCENE))
    ids = {r.run_id for r in runs}
    assert ids == {
        entry["exports"]["full"]["mlflow_run_id"],
        entry["exports"]["masked"]["mlflow_run_id"],
    }
    assert {r.tags["robosearch.variant"] for r in runs} == {"full", "masked"}


def test_train_all_trains_the_four_profiles(settings: Settings, trainer_config: Path) -> None:
    write_frames(settings, "v1", profiles=tuple(p.value for p in RankingProfile))
    body = train_json(
        "--profile", "all", "--config", str(trainer_config), "--no-export", "--no-masked"
    )
    assert list(body["profiles"]) == [p.value for p in RankingProfile]


def test_train_text_output_has_the_table_and_the_export_paths(
    settings: Settings, trainer_config: Path
) -> None:
    write_frames(settings, "v1")
    result = runner.invoke(app, ["train", "--profile", SENSOR, "--config", str(trainer_config)])
    assert result.exit_code == 0, result.output
    out = result.stdout
    assert f"profile {SENSOR}: frames v1" in out and "ndcg@10" in out
    assert "rrf" in out and "full" in out and "masked" in out
    assert f"exported full: data/models/{SENSOR}/" in out
    assert f"exported masked: data/models-masked/{SENSOR}/" in out
    assert str(settings.data_dir) not in result.output  # relative paths only


@pytest.mark.parametrize("profile", ["nonsense", "", "all,scene_discovery"])
def test_train_rejects_an_unknown_profile_as_a_usage_error(profile: str) -> None:
    result = runner.invoke(app, ["train", "--profile", profile])
    assert result.exit_code == 2
    assert "invalid value for --profile" in result.stderr


def test_train_requires_a_profile_and_accepts_any_case(
    settings: Settings, trainer_config: Path
) -> None:
    assert runner.invoke(app, ["train"]).exit_code == 2
    write_frames(settings, "v1")
    body = train_json(
        "--profile", "Scene_Discovery", "--config", str(trainer_config), "--no-export"
    )
    assert list(body["profiles"]) == [SCENE]


@pytest.mark.parametrize(
    "extra", [["--frames-version", "../x"], ["--corpus", "a/b"], ["--frames-version", ""]]
)
def test_train_unsafe_names_are_usage_errors(extra: list[str]) -> None:
    assert runner.invoke(app, ["train", "--profile", SCENE, *extra]).exit_code == 2


def test_train_unreadable_frames_fail_with_a_scrubbed_one_liner(
    settings: Settings, trainer_config: Path, tmp_path: Path
) -> None:
    directory = write_frames(settings, "v1")
    (directory / f"{SCENE}.parquet").write_bytes(b"not a parquet file")
    result = runner.invoke(
        app, ["train", "--profile", SCENE, "--config", str(trainer_config), "--no-export"]
    )
    assert result.exit_code == 1
    assert result.stderr.startswith("error:") and len(result.stderr.strip().splitlines()) == 1
    assert str(tmp_path) not in result.output


def test_train_missing_config_is_an_error_without_the_absolute_path(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["train", "--profile", SCENE, "--config", str(tmp_path / "nope.yaml")]
    )
    assert result.exit_code == 1
    assert str(tmp_path) not in result.output


def test_train_pins_omp_threads_silently(
    settings: Settings, trainer_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_frames(settings, "v1")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    result = runner.invoke(
        app, ["train", "--profile", SCENE, "--config", str(trainer_config), "--no-export"]
    )
    assert result.exit_code == 0 and os.environ["OMP_NUM_THREADS"] == "1"
    monkeypatch.setenv("OMP_NUM_THREADS", "6")  # the operator's value is kept and not nagged about
    result = runner.invoke(
        app, ["train", "--profile", SCENE, "--config", str(trainer_config), "--no-export"]
    )
    assert result.exit_code == 0 and os.environ["OMP_NUM_THREADS"] == "6"
    assert "OMP" not in result.stderr


def test_train_help_documents_the_options() -> None:
    out = runner.invoke(app, ["train", "--help"]).stdout
    for option in (
        "--profile",
        "--frames-version",
        "--corpus",
        "--masked",
        "--no-masked",
        "--export",
        "--no-export",
        "--config",
        "--report-test",
        "--json",
    ):
        assert option in out


# ===================================================================================== eval
FAKE_NAME = "robosearch.ltr.evaluation"


class FakeHarness:
    """What the CLI observed: argv per ``main`` call and ``OMP_NUM_THREADS`` at import time."""

    def __init__(self) -> None:
        self.argv: list[list[str]] = []
        self.omp_at_import: list[str | None] = []
        self.main: Callable[[Sequence[str]], int] = lambda argv: 0
        self.rederive: Callable[[dict[str, Any]], dict[str, Any]] = lambda report: {}
        self.rules: list[str | None] = []  # the ``rule`` argument of every ``rederive_decisions``


class _Loader(importlib.abc.Loader):
    def __init__(self, fake: FakeHarness) -> None:
        self._fake = fake

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        fake = self._fake

        def main(argv: Sequence[str] | None = None) -> int:
            fake.argv.append(list(argv or []))
            return fake.main(list(argv or []))

        module.main = main  # type: ignore[attr-defined]

        def rederive_decisions(report: dict[str, Any], rule: str | None = None) -> dict[str, Any]:
            fake.rules.append(rule)
            return fake.rederive(report)

        module.rederive_decisions = rederive_decisions  # type: ignore[attr-defined]


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, fake: FakeHarness) -> None:
        self._fake = fake

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != FAKE_NAME:
            return None
        self._fake.omp_at_import.append(os.environ.get("OMP_NUM_THREADS"))
        return importlib.util.spec_from_loader(fullname, _Loader(self._fake))


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHarness]:
    """Replace ``robosearch.ltr.evaluation`` by a fake imported through a recording finder (the
    real module, if it was imported before, is put back afterwards)."""
    import robosearch.ltr as ltr_package

    fake = FakeHarness()
    original_module = sys.modules.pop(FAKE_NAME, None)
    original_attr = getattr(ltr_package, "evaluation", None)
    monkeypatch.setattr(sys, "meta_path", [_Finder(fake), *sys.meta_path])
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    try:
        yield fake
    finally:
        sys.modules.pop(FAKE_NAME, None)
        if original_module is not None:
            sys.modules[FAKE_NAME] = original_module
        if original_attr is not None:
            ltr_package.evaluation = original_attr  # type: ignore[attr-defined]
        elif hasattr(ltr_package, "evaluation"):
            del ltr_package.evaluation  # type: ignore[attr-defined]


def test_eval_pins_omp_threads_before_the_harness_is_imported(harness: FakeHarness) -> None:
    result = runner.invoke(app, ["eval", "run"])
    assert result.exit_code == 0, result.output
    assert harness.omp_at_import == ["1"]  # already pinned when the harness (torch+lightgbm) loads
    assert "OMP_NUM_THREADS" not in result.stderr


@pytest.mark.parametrize(
    "argv", [["eval", "run"], ["eval", "latency"], ["eval", "verdict", "--report", "r.json"]]
)
def test_every_eval_command_pins_before_importing(harness: FakeHarness, argv: list[str]) -> None:
    assert runner.invoke(app, argv).exit_code == 0
    assert harness.omp_at_import == ["1"]


def test_eval_keeps_a_larger_value_and_warns(
    harness: FakeHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    result = runner.invoke(app, ["eval", "run"])
    assert result.exit_code == 0
    assert harness.omp_at_import == ["8"]  # never overridden
    assert "warning: OMP_NUM_THREADS='8'" in result.stderr


def test_eval_run_passes_every_option_to_the_harness(harness: FakeHarness) -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            "run",
            "--config",
            "e.yaml",
            "--model-root",
            "m",
            "--masked-model-root",
            "mm",
            "--tier1-version",
            "v1",
            "--limit-per-profile",
            "3",
            "--run-id",
            "rid-1",
            "--out-dir",
            "o",
            "--profiles-config",
            "p.yaml",
            "--split",
            "val",
            "--no-tier2",
            "--fresh-vectors",
        ],
    )
    assert result.exit_code == 0, result.output
    assert harness.argv == [
        [
            "--config",
            "e.yaml",
            "run",
            "--model-root",
            "m",
            "--masked-model-root",
            "mm",
            "--tier1-version",
            "v1",
            "--limit-per-profile",
            "3",
            "--run-id",
            "rid-1",
            "--out-dir",
            "o",
            "--profiles-config",
            "p.yaml",
            "--split",
            "val",
            "--no-tier2",
            "--fresh-vectors",
        ]
    ]


def test_eval_defaults_add_nothing(harness: FakeHarness) -> None:
    assert runner.invoke(app, ["eval", "run"]).exit_code == 0
    assert runner.invoke(app, ["eval", "run", "--split", "test"]).exit_code == 0
    assert harness.argv == [["run"], ["run"]]  # the harness' own defaults (and its run id) apply


def test_eval_latency_and_verdict_argv(harness: FakeHarness) -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            "latency",
            "--model-root",
            "m",
            "--limit-per-profile",
            "2",
            "--out-dir",
            "o",
        ],
    )
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ["eval", "verdict", "--report", "r.json"]).exit_code == 0
    assert harness.argv == [
        ["latency", "--model-root", "m", "--limit-per-profile", "2", "--out-dir", "o"],
        ["verdict", "--report", "r.json"],
    ]


def test_a_completed_run_exits_zero_whatever_the_verdict(harness: FakeHarness) -> None:
    def main(argv: Sequence[str]) -> int:
        print("scene_discovery | 100 | 0.5")
        print("G3: fail")
        return 0

    harness.main = main
    result = runner.invoke(app, ["eval", "run"])
    assert result.exit_code == 0, result.output
    assert "G3: fail" in result.stdout
    assert result.stderr == ""


def test_a_nonzero_harness_status_is_a_runtime_failure(harness: FakeHarness) -> None:
    harness.main = lambda argv: 3
    result = runner.invoke(app, ["eval", "run"])
    assert result.exit_code == 1
    assert result.stderr.strip() == "error: eval run finished with status 3"


def test_system_exit_with_a_message_is_scrubbed_and_exits_one(
    harness: FakeHarness, tmp_path: Path
) -> None:
    def main(argv: Sequence[str]) -> int:
        raise SystemExit(f"the annotated corpus changed: {tmp_path}/lake/x")

    harness.main = main
    result = runner.invoke(app, ["eval", "run"])
    assert result.exit_code == 1
    assert result.stderr.startswith("error: the annotated corpus changed")
    assert str(tmp_path) not in result.output and "<path>" in result.stderr


def test_system_exit_two_is_a_usage_error_and_other_codes_are_failures(
    harness: FakeHarness,
) -> None:
    def usage(argv: Sequence[str]) -> int:
        raise SystemExit(2)

    def other(argv: Sequence[str]) -> int:
        raise SystemExit(5)

    harness.main = usage
    assert runner.invoke(app, ["eval", "run"]).exit_code == 2
    harness.main = other
    assert runner.invoke(app, ["eval", "run"]).exit_code == 1


def test_a_harness_exception_goes_through_the_guard(harness: FakeHarness, tmp_path: Path) -> None:
    def main(argv: Sequence[str]) -> int:
        raise FileNotFoundError(f"no Tier 1 qrels at {tmp_path}/labels")

    harness.main = main
    result = runner.invoke(app, ["eval", "run"])
    assert result.exit_code == 1
    assert result.stderr.startswith("error: FileNotFoundError:")
    assert str(tmp_path) not in result.output


def test_harness_stdout_is_scrubbed_line_by_line(harness: FakeHarness, tmp_path: Path) -> None:
    def main(argv: Sequence[str]) -> int:
        print(f"wrote {tmp_path}/reports/p3-eval/x in 1.0s")
        print("quality_digest abc123")
        sys.stdout.write("partial line without newline")
        return 0

    harness.main = main
    result = runner.invoke(app, ["eval", "run"])
    assert result.exit_code == 0
    assert str(tmp_path) not in result.stdout
    assert "wrote <path> in 1.0s" in result.stdout
    assert "quality_digest abc123" in result.stdout
    assert result.stdout.rstrip().endswith("partial line without newline")


def make_report(directory: Path) -> None:
    directory.mkdir(parents=True)
    report = {
        "run_id": "p3-eval-abc",
        "split": "test",
        "quality_digest": "d" * 16,
        "decisions": {
            "g3": "not_met",
            "scene_discovery": {"verdict": "pass"},
            "sensor_anomaly_debug": {"verdict": "fail"},
        },
    }
    (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")


def test_eval_run_json_is_the_only_stdout(harness: FakeHarness, settings: Settings) -> None:
    out = settings.reports_dir / "p3-eval" / "p3-eval-abc"
    make_report(out)

    def main(argv: Sequence[str]) -> int:
        print("[25/100] tier1 scene_discovery t1-1")
        print(f"wrote {out} in 2.0s")
        print("G3: not_met")
        return 0

    harness.main = main
    result = runner.invoke(app, ["eval", "run", "--json"])
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)  # nothing but the JSON document on stdout
    assert body["command"] == "run" and body["exit_code"] == 0
    assert body["g3"] == "not_met" and body["run_id"] == "p3-eval-abc"
    assert body["split"] == "test" and body["quality_digest"] == "d" * 16
    assert body["verdicts"] == {"scene_discovery": "pass", "sensor_anomaly_debug": "fail"}
    assert body["report_dir"] == "data/reports/p3-eval/p3-eval-abc"
    assert "G3: not_met" in body["output"]
    assert not any(line.startswith("[25/100]") for line in body["output"])
    assert str(settings.data_dir) not in result.stdout


def test_eval_run_json_without_a_report_still_reports_the_output(harness: FakeHarness) -> None:
    harness.main = lambda argv: print("run_id x") or 0
    body = json.loads(runner.invoke(app, ["eval", "run", "--json"]).stdout)
    assert body["output"] == ["run_id x"] and "g3" not in body


def test_eval_verdict_prints_through_and_exits_zero_on_a_failing_verdict(
    harness: FakeHarness,
) -> None:
    def main(argv: Sequence[str]) -> int:
        print("G3: fail")
        print("stored decisions equal the re-derived ones: True")
        return 0

    harness.main = main
    result = runner.invoke(app, ["eval", "verdict", "--report", "r.json"])
    assert result.exit_code == 0 and "G3: fail" in result.stdout


def test_eval_verdict_mismatch_exits_one(harness: FakeHarness) -> None:
    harness.main = lambda argv: 1
    result = runner.invoke(app, ["eval", "verdict", "--report", "r.json"])
    assert result.exit_code == 1
    assert "differ from the re-derived ones" in result.stderr


def test_eval_verdict_json(harness: FakeHarness, tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"decisions": {}}), encoding="utf-8")
    harness.rederive = lambda rep: {"g3": "met", "scene_discovery": {"verdict": "pass"}}
    result = runner.invoke(app, ["eval", "verdict", "--report", str(report), "--json"])
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body["g3"] == "met" and body["verdicts"] == {"scene_discovery": "pass"}
    assert body["stored_equals_rederived"] is True


def test_eval_verdict_passes_rule_and_write_to_the_harness(harness: FakeHarness) -> None:
    both = runner.invoke(
        app,
        ["eval", "verdict", "--report", "r.json", "--rule", "adr-0012-rev1", "--write"],
    )
    assert both.exit_code == 0, both.output
    only_rule = runner.invoke(app, ["eval", "verdict", "--report", "r.json", "--rule", "adr-0009"])
    assert only_rule.exit_code == 0, only_rule.output
    only_write = runner.invoke(app, ["eval", "verdict", "--report", "r.json", "--write"])
    assert only_write.exit_code == 0, only_write.output
    assert harness.argv == [
        ["verdict", "--report", "r.json", "--rule", "adr-0012-rev1", "--write"],
        ["verdict", "--report", "r.json", "--rule", "adr-0009"],
        ["verdict", "--report", "r.json", "--write"],
    ]


def test_eval_verdict_has_no_config_option(harness: FakeHarness) -> None:
    """The harness derives verdicts from the report and the ship config only: an eval.yaml
    override would be silently ignored, so it is not accepted (``run`` / ``latency`` keep it)."""
    result = runner.invoke(app, ["eval", "verdict", "--report", "r.json", "--config", "e.yaml"])
    assert result.exit_code == 2, result.output
    assert harness.argv == []
    for command in ("run", "latency"):
        assert runner.invoke(app, ["eval", command, "--config", "e.yaml"]).exit_code == 0
    assert harness.argv == [["--config", "e.yaml", "run"], ["--config", "e.yaml", "latency"]]


def test_eval_verdict_rejects_an_unknown_rule(harness: FakeHarness) -> None:
    result = runner.invoke(app, ["eval", "verdict", "--report", "r.json", "--rule", "adr-0001"])
    assert result.exit_code == 2
    assert harness.argv == []  # nothing reached the harness


def test_eval_verdict_help_documents_rule_and_write() -> None:
    text = runner.invoke(app, ["eval", "verdict", "--help"]).stdout
    for needle in ("--rule", "adr-0012-rev1", "adr-0009", "--write", "verdict.<rule>.json"):
        assert needle in text


def test_a_different_rule_is_data_and_exits_zero(harness: FakeHarness) -> None:
    """The harness returns 0 when only the derived rule differs from the stored one (D-7.4)."""
    harness.main = lambda argv: 0
    result = runner.invoke(
        app, ["eval", "verdict", "--report", "r.json", "--rule", "adr-0012-rev1"]
    )
    assert result.exit_code == 0


def test_eval_verdict_mismatch_under_the_stored_rule_exits_one_with_a_rule(
    harness: FakeHarness,
) -> None:
    harness.main = lambda argv: 1
    result = runner.invoke(app, ["eval", "verdict", "--report", "r.json", "--rule", "adr-0009"])
    assert result.exit_code == 1


def test_eval_verdict_json_rederives_under_the_given_rule(
    harness: FakeHarness, tmp_path: Path
) -> None:
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"decisions": {}}), encoding="utf-8")
    harness.rederive = lambda rep: {
        "g3": "pass",
        "scene_discovery": {"verdict": "rrf_fallback"},
        "sensor_anomaly_debug": {"verdict": "PASS"},
    }
    result = runner.invoke(
        app, ["eval", "verdict", "--report", str(report), "--rule", "adr-0012-rev1", "--json"]
    )
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert harness.rules == ["adr-0012-rev1"]
    assert body["verdicts"] == {"scene_discovery": "rrf_fallback", "sensor_anomaly_debug": "PASS"}
    assert body["stored_equals_rederived"] is True
    default = runner.invoke(app, ["eval", "verdict", "--report", str(report), "--json"])
    assert default.exit_code == 0 and harness.rules == ["adr-0012-rev1", None]


def test_eval_latency_json(harness: FakeHarness) -> None:
    harness.main = lambda argv: print("scene_discovery: p95 12 ms (met)") or 0
    body = json.loads(runner.invoke(app, ["eval", "latency", "--json"]).stdout)
    assert body["command"] == "latency"
    assert body["output"] == ["scene_discovery: p95 12 ms (met)"]


@pytest.mark.parametrize(
    "argv",
    [
        ["eval", "run", "--split", "nonsense"],
        ["eval", "run", "--limit-per-profile", "0"],
        ["eval", "latency", "--limit-per-profile", "0"],
        ["eval", "run", "--run-id", "../escape"],
        ["eval", "latency", "--run-id", "a/b"],
        ["eval", "run", "--no-such-option"],
        ["eval", "verdict"],
        ["eval", "no-such-command"],
    ],
)
def test_eval_usage_errors_exit_two(harness: FakeHarness, argv: list[str]) -> None:
    assert runner.invoke(app, argv).exit_code == 2
    assert harness.argv == []  # nothing reached the harness


def test_eval_help_lists_the_commands_and_options() -> None:
    assert runner.invoke(app, ["--help"]).exit_code == 0
    group = runner.invoke(app, ["eval", "--help"]).stdout
    for command in ("run", "verdict", "latency"):
        assert command in group
    run_help = runner.invoke(app, ["eval", "run", "--help"]).stdout
    for option in (
        "--model-root",
        "--masked-model-root",
        "--tier1-version",
        "--split",
        "--profiles-config",
        "--no-tier2",
        "--fresh-vectors",
        "--limit-per-profile",
        "--run-id",
        "--out-dir",
        "--json",
    ):
        assert option in run_help


def test_eval_verdict_rule_choices_follow_the_harness() -> None:
    from robosearch.ltr._eval.verdict import RULES

    assert {r.value for r in VerdictRule} == set(RULES)


def test_eval_split_choices_follow_the_harness() -> None:
    from robosearch.ltr._eval.split import SPLITS

    assert {s.value for s in EvalSplit} == set(SPLITS)


def _harness_help(command: str) -> str:
    """The real harness' ``<command> --help`` text (the harness module is imported, not run)."""
    import contextlib
    import io

    from robosearch.ltr import evaluation

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit) as exit_info:
        evaluation.main([command, "--help"])
    assert exit_info.value.code == 0
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("command", "options"),
    [
        (
            "run",
            [
                "--model-root",
                "--masked-model-root",
                "--tier1-version",
                "--limit-per-profile",
                "--run-id",
                "--out-dir",
                "--no-tier2",
                "--fresh-vectors",
                "--split",
                "--profiles-config",
            ],
        ),
        (
            "latency",
            [
                "--model-root",
                "--masked-model-root",
                "--tier1-version",
                "--limit-per-profile",
                "--run-id",
                "--out-dir",
            ],
        ),
        ("verdict", ["--report", "--rule", "--write"]),
    ],
)
def test_every_cli_option_is_accepted_by_the_real_harness_parser(
    command: str, options: list[str]
) -> None:
    help_text = _harness_help(command)
    for option in options:
        assert option in help_text, f"{command}: the harness no longer has {option}"


# ============================================================================= import hygiene
@pytest.mark.parametrize(
    "argv", [["train", "--help"], ["eval", "--help"], ["eval", "run", "--help"]]
)
def test_help_of_the_phase3_commands_loads_neither_torch_nor_lightgbm(argv: list[str]) -> None:
    code = (
        "import sys\n"
        "import robosearch.cli\n"
        "from typer.testing import CliRunner\n"
        f"assert CliRunner().invoke(robosearch.cli.app, {argv!r}).exit_code == 0\n"
        "print([m for m in ('torch', 'lightgbm', 'mlflow') if m in sys.modules])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "[]"
