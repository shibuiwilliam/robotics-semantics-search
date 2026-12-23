"""Staged corpus builds (ADR-0023 A-22): ``build_corpus_stage``, ``corpus build --stage``.

An ER-planned corpus (``pass1.er_plan``) is not built end to end: only the slots with an accepted
plan record become episodes. These tests use a 4-slot ER-plan corpus whose plan records are written
with ``write_er_plan_record`` (mock plans from the true scene), a REAL inline Pass 1 (60 physics
steps per episode) and a fake Pass 2 that renders by the real selection rule. Pass 0 frames need a
GL context, so ``pass0_done`` is replaced here (the real Pass 0 is covered by
``tests/sim_smoke/test_er_planned.py`` and ``tests/sim_smoke/test_corpus_stages.py``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import pytest

from robosearch.schemas.er import ERPlanRejectReason
from robosearch.settings import Settings
from robosearch.sim import corpus
from robosearch.sim._pass1.er_plan import ERPlanError
from robosearch.sim.corpus import (
    DEFAULT_ER_PLAN_TARGET_ACCEPTED,
    CorpusError,
    CorpusMismatchError,
    CorpusStage,
    build_corpus,
    build_corpus_stage,
    corpus_manifest_path,
    load_corpus_config,
)
from robosearch.sim.pass1_physics import Pass1Config, Pass1Summary
from robosearch.sim.pass1_physics import run_pass1 as real_run_pass1
from robosearch.sim.pass2_render import Pass2Config, Pass2Summary
from robosearch.sim.pass2_select import select_for_render
from robosearch.storage.catalog import Catalog
from robosearch.storage.er_store import write_er_plan_record
from robosearch.storage.lake_paths import LakePaths
from tests.unit.sim._er_plan_support import (
    PARTITION,
    plan_record,
    slot_jobs,
    true_plan,
)

pytestmark = pytest.mark.unit

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
N_SLOTS: Final[int] = 4
OTHER_PARTITION: Final[str] = "gemini-robotics-er-2-preview__er-plan-v1__aaaaaaaa"


def _pass1_section(*, er_plan: bool, n: int = N_SLOTS) -> dict[str, Any]:
    section: dict[str, Any] = {
        "robot_models": ["franka_panda", "ur5e_2f85"],
        "scenario_mix": [
            {"spec": "configs/sim/er_plan/scenarios/bin_place.yaml", "n_episodes": n},
        ],
        "n_episodes": n,
        "run_seed": 7101,
        "workers": 0,
        "max_steps": 60,
        "shard_size": 2,
        "catalog_batch_size": 4,
    }
    if er_plan:
        section["er_plan"] = {}
    return section


def _write_corpus(
    tmp_path: Path,
    name: str = "bench-erplan-test",
    *,
    er_plan: bool = True,
    selection: dict[str, Any] | None = None,
) -> Path:
    data: dict[str, Any] = {
        "name": name,
        "description": "unit-test ER-planned corpus",
        "pass1": _pass1_section(er_plan=er_plan),
        "pass2": {
            "selection": selection
            or {
                "render_fraction": 0.5,
                "min_clean_fraction": 0.0,
                "stability_threshold": 0.9,
                "seed": 0,
            },
            "render": {
                "fps": 30.0,
                "width": 320,
                "height": 240,
                "cameras": ["wrist_cam", "third_person_cam"],
                "shard_episodes": 40,
            },
        },
    }
    path = tmp_path / f"{name}.yaml"
    path.write_text(json.dumps(data), encoding="utf-8")  # JSON is YAML
    return path


def _settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", workers=1)  # pyright: ignore[reportCallIssue]


def _pass1_config() -> Pass1Config:
    return Pass1Config.model_validate(_pass1_section(er_plan=True))


def _plan_slots(
    settings: Settings,
    accepted: list[int],
    rejected: list[int],
    *,
    partition: str = PARTITION,
) -> None:
    """Mock plan records (the true scene's positions) for the given slots of the test corpus."""
    config = _pass1_config()
    jobs = slot_jobs(config)
    paths = LakePaths.from_settings(settings)
    for i in accepted:
        write_er_plan_record(
            paths,
            plan_record(jobs[i], true_plan(jobs[i], config, dx=0.01), partition_id=partition),
        )
    for i in rejected:
        write_er_plan_record(
            paths,
            plan_record(
                jobs[i],
                None,
                partition_id=partition,
                reject_reason=ERPlanRejectReason.ik_unreachable,
            ),
        )


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class Spy:
    """Counts the stage calls; Pass 1 is the real one, Pass 2 a fake following the real rule."""

    def __init__(self) -> None:
        self.pass1: list[Pass1Summary] = []
        self.pass2_calls = 0

    def run_pass1(self, config: Pass1Config, **kwargs: Any) -> Pass1Summary:
        summary = real_run_pass1(config, **kwargs)
        self.pass1.append(summary)
        return summary

    def run_pass2(
        self, config: Pass2Config, *, run_id: str, settings: Settings | None = None, **_: Any
    ) -> Pass2Summary:
        assert settings is not None
        self.pass2_calls += 1
        catalog = Catalog(LakePaths.from_settings(settings))
        rows = catalog.query_episodes(run_id=run_id)
        chosen = set(select_for_render(rows, config.selection).episode_ids)
        todo = [r for r in rows if r.episode_id in chosen and not r.rendered]
        catalog.append_episodes([r.model_copy(update={"rendered": True}) for r in todo])
        return Pass2Summary(
            run_id=run_id,
            selected=len(todo),
            rendered=tuple(r.episode_id for r in todo),
            skipped_rendered=len(chosen) - len(todo),
            skipped_diverged=0,
            skipped_missing=0,
            skipped_not_claimable=0,
            failed={},
            unprocessed=(),
            shard_reports=(),
            workers=1,
            n_shards=1,
            frames=0,
            wall_sec=0.5,
            mp4_bytes=0,
            depth_bytes=0,
            seg_bytes=0,
            max_ts_error_sec=0.0,
        )


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Spy:
    s = Spy()
    monkeypatch.setattr(corpus, "run_pass1", s.run_pass1)
    monkeypatch.setattr(corpus, "run_pass2", s.run_pass2)
    return s


@pytest.fixture
def pass0_present(monkeypatch: pytest.MonkeyPatch) -> None:
    def present(*_args: object, **_kwargs: object) -> bool:
        return True

    monkeypatch.setattr(corpus, "pass0_done", present)


def _stage1(
    path: Path,
    settings: Settings,
    *,
    target: int | None = None,
    say: Callable[[str], None] | None = None,
) -> corpus.CorpusStageReport:
    return build_corpus_stage(
        path, stage="pass1", settings=settings, target_accepted=target, progress=say
    )


# ------------------------------------------------------------------------------- refusals
def test_the_default_build_of_an_er_planned_corpus_refuses_and_names_the_stages(
    tmp_path: Path, spy: Spy
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    with pytest.raises(CorpusError, match=r"--stage pass1.*--stage pass2.*--stage all"):
        build_corpus(path, settings=settings)
    assert spy.pass1 == [] and spy.pass2_calls == 0
    assert not corpus_manifest_path("bench-erplan-test", settings).exists()
    assert not settings.runs_dir.exists()


def test_the_real_bench_erplan_file_is_refused_by_the_default_build(tmp_path: Path) -> None:
    cfg = load_corpus_config("bench-erplan")
    assert cfg.pass1.er_plan is not None and cfg.pass1.n_episodes == 400
    with pytest.raises(CorpusError, match="built in stages"):
        build_corpus("bench-erplan", settings=_settings(tmp_path))


def test_pass1_without_plan_records_refuses_before_anything_runs(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    with pytest.raises(CorpusError, match=r"plan stage .* incomplete \(0 accepted, 0 rejected, 4 "):
        _stage1(path, settings)
    assert spy.pass1 == []
    assert not settings.runs_dir.exists()  # no run manifest, nothing written


def test_pass1_refuses_a_skipped_slot_in_the_middle(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 2], rejected=[3])  # slot 1: neither a plan nor a rejection
    with pytest.raises(CorpusError, match=r"slots \[1\] have neither a plan record nor a recorded"):
        _stage1(path, settings, target=1)
    assert spy.pass1 == []


def test_pass1_refuses_a_missing_tail_below_the_target_and_accepts_it_at_the_target(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 1], rejected=[])  # slots 2 and 3 not visited yet
    with pytest.raises(CorpusError, match=r"stops at 3 accepted plans"):
        _stage1(path, settings, target=3)
    assert spy.pass1 == []
    report = _stage1(path, settings, target=2)  # the plan stage stopped at its target of 2
    assert (report.n_planned, report.n_unvisited, report.n_rejected) == (2, 2, 0)
    assert report.n_executed == 2 and report.n_no_plan == 2


def test_the_default_target_is_the_plan_stage_default() -> None:
    assert DEFAULT_ER_PLAN_TARGET_ACCEPTED == 300


def test_pass1_refuses_an_accepted_slot_without_a_fresh_pass0_frame(
    tmp_path: Path, spy: Spy
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 1, 2], rejected=[3])  # no Pass 0 output exists
    with pytest.raises(CorpusError, match=r"3 accepted slot\(s\) .* no fresh Pass 0 frame"):
        _stage1(path, settings)
    assert spy.pass1 == []


def test_two_plan_partitions_of_a_slot_are_refused(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0], rejected=[])
    _plan_slots(settings, accepted=[0], rejected=[], partition=OTHER_PARTITION)
    with pytest.raises(ERPlanError, match="partitions"):
        _stage1(path, settings)
    assert spy.pass1 == []


def test_an_invalid_stage_and_target_are_rejected(tmp_path: Path) -> None:
    path = _write_corpus(tmp_path)
    with pytest.raises(ValueError):
        build_corpus_stage(path, stage="pass3", settings=_settings(tmp_path))
    with pytest.raises(ValueError, match="target_accepted"):
        build_corpus_stage(path, stage="pass1", settings=_settings(tmp_path), target_accepted=0)


# ------------------------------------------------------------------------- stage pass1
def test_pass1_runs_the_accepted_slots_and_reports_the_rest_as_no_plan(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 2], rejected=[1])  # slot 3 not visited (target 2)
    messages: list[str] = []
    report = _stage1(path, settings, target=2, say=messages.append)

    assert report.stage is CorpusStage.pass1 and report.er_planned
    assert report.n_candidate_slots == 4
    assert (report.n_planned, report.n_rejected, report.n_unvisited) == (2, 1, 1)
    assert report.n_executed == 2 and report.n_no_plan == 2
    assert report.rejected_by_reason == {"ik_unreachable": 1}
    assert report.planned_by_scenario == {"bin_place": 2}
    assert report.n_rendered is None and report.report is None  # Pass 2 has not run
    assert any("2 planned, 1 rejected, 1 without a plan record" in m for m in messages)
    assert spy.pass2_calls == 0 and not corpus_manifest_path("bench-erplan-test", settings).exists()

    cfg = load_corpus_config(path)
    assert report.config_sha256 == cfg.config_sha256()  # identity from the corpus file
    jobs = slot_jobs(cfg.pass1)
    rows = Catalog(LakePaths.from_settings(settings)).query_episodes(run_id="bench-erplan-test")
    assert sorted(r.episode_id for r in rows) == sorted(jobs[i].episode_id for i in (0, 2))
    assert {r.controller_id for r in rows} == {"er_planned"}
    summary = spy.pass1[0]
    assert summary.run_id == "bench-erplan-test" and summary.episodes_done == 2


def test_pass1_resumes_and_repeats_no_finished_work(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 2], rejected=[1])
    first = _stage1(path, settings, target=2)
    before = _tree_digest(settings.data_dir)
    again = _stage1(path, settings, target=2)
    assert again.model_copy(update={"pass1_wall_sec": 0.0}) == first.model_copy(
        update={"pass1_wall_sec": 0.0}
    )
    assert spy.pass1[1].episodes_run == 0 and spy.pass1[1].episodes_recovered == 0
    assert _tree_digest(settings.data_dir) == before  # no byte changed


def test_pass1_after_a_late_plan_refuses_instead_of_silently_missing_it(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0], rejected=[1, 2, 3])
    assert _stage1(path, settings).n_executed == 1
    # slot 2 is re-planned afterwards (a new accepted record replaces the rejection)
    _plan_slots(settings, accepted=[2], rejected=[])
    with pytest.raises(CorpusError, match="shards stay done"):
        _stage1(path, settings)


# ------------------------------------------------------------------- stage pass2 and all
def test_pass2_needs_pass1_first(tmp_path: Path, spy: Spy) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 2], rejected=[1, 3])
    with pytest.raises(CorpusError, match=r"0 episodes in the catalog, 2 expected"):
        build_corpus_stage(path, stage="pass2", settings=settings)
    assert spy.pass2_calls == 0


def test_pass2_renders_the_episodes_that_exist_and_writes_the_manifest(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)  # render_fraction 0.5
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 2], rejected=[1, 3])
    _stage1(path, settings)
    report = build_corpus_stage(path, stage="pass2", settings=settings)

    assert spy.pass2_calls == 1 and spy.pass1[0].episodes_run == 2
    # 0.5 of the 2 episodes that exist (not of the 4 slots): 1 rendered
    assert report.n_executed == 2 and report.n_rendered == 1
    assert report.report is not None and report.report.n_episodes == 2
    assert report.report.n_rendered == 1
    assert report.report.config_sha256 == report.config_sha256
    manifest = corpus_manifest_path("bench-erplan-test", settings)
    assert manifest.is_file()
    assert report.pass1_wall_sec == 0.0 and report.pass2_wall_sec == pytest.approx(0.5)


def test_all_builds_both_and_a_second_call_touches_nothing(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    path = _write_corpus(tmp_path)
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 1, 3], rejected=[2])
    first = build_corpus_stage(path, stage="all", settings=settings, target_accepted=3)
    assert (first.n_candidate_slots, first.n_planned, first.n_executed, first.n_no_plan) == (
        4,
        3,
        3,
        1,
    )
    assert first.report is not None and first.report.n_episodes == 3
    assert first.n_rendered == 2  # floor(0.5 * 3 + 0.5)
    before = _tree_digest(settings.data_dir)
    messages: list[str] = []
    again = build_corpus_stage(
        path, stage="all", settings=settings, target_accepted=3, progress=messages.append
    )
    assert again.report == first.report and again.n_executed == 3
    assert any("already built" in m for m in messages)
    assert len(spy.pass1) == 1 and spy.pass2_calls == 1  # no stage ran again
    assert _tree_digest(settings.data_dir) == before


def test_a_changed_config_is_refused_like_for_every_other_corpus(
    tmp_path: Path, spy: Spy, pass0_present: None
) -> None:
    settings = _settings(tmp_path)
    _plan_slots(settings, accepted=[0, 2], rejected=[1, 3])
    build_corpus_stage(_write_corpus(tmp_path), stage="all", settings=settings)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    changed = _write_corpus(
        other_dir,
        selection={
            "render_fraction": 1.0,
            "min_clean_fraction": 0.0,
            "stability_threshold": 0.9,
            "seed": 0,
        },
    )
    with pytest.raises(CorpusMismatchError):
        build_corpus_stage(changed, stage="pass2", settings=settings)


# ------------------------------------------------------- corpora without er_plan (e.g. the ref)
def test_the_stages_also_work_for_a_scripted_physics_only_corpus(tmp_path: Path, spy: Spy) -> None:
    """``bench-erplan-ref`` shape: same slots, scripted controller, ``render_count: 0``."""
    path = _write_corpus(
        tmp_path,
        "bench-erplan-ref-test",
        er_plan=False,
        selection={
            "render_count": 0,
            "min_clean_fraction": 0.0,
            "stability_threshold": 0.9,
            "seed": 0,
        },
    )
    settings = _settings(tmp_path)
    one = build_corpus_stage(path, stage="pass1", settings=settings)
    assert not one.er_planned and one.n_planned == one.n_executed == N_SLOTS
    assert one.n_no_plan == 0 and one.n_unvisited == 0 and one.report is None
    full = build_corpus_stage(path, stage="all", settings=settings)  # Pass 1 resumes: nothing to do
    assert spy.pass1[-1].episodes_run == 0
    assert full.report is not None and full.n_rendered == 0 and full.n_executed == N_SLOTS
    assert {r.controller_id for r in _rows(settings, "bench-erplan-ref-test")} != {"er_planned"}


def _rows(settings: Settings, run_id: str) -> list[Any]:
    return Catalog(LakePaths.from_settings(settings)).query_episodes(run_id=run_id)


def test_a_plain_corpus_still_builds_end_to_end_with_build_corpus(tmp_path: Path, spy: Spy) -> None:
    path = _write_corpus(
        tmp_path,
        "bench-plain-test",
        er_plan=False,
        selection={
            "render_count": 0,
            "min_clean_fraction": 0.0,
            "stability_threshold": 0.9,
            "seed": 0,
        },
    )
    settings = _settings(tmp_path)
    report = build_corpus(path, settings=settings)
    staged = build_corpus_stage(path, stage="all", settings=settings)
    assert staged.report == report  # the staged `all` of a plain corpus is the same build
    assert len(spy.pass1) == 1  # the second call found the manifest and ran nothing


def test_the_ref_and_the_erplan_corpus_share_slots_and_differ_by_er_plan_only() -> None:
    erplan = load_corpus_config("bench-erplan")
    ref = load_corpus_config("bench-erplan-ref")
    assert erplan.pass1.er_plan is not None and ref.pass1.er_plan is None
    assert ref.pass2.selection.render_count == 0
    a = [(j.index, j.seed, dict(j.params)) for j in slot_jobs(erplan.pass1)]
    b = [(j.index, j.seed, dict(j.params)) for j in slot_jobs(ref.pass1)]
    assert a == b  # the same sampled slots; only the episode ids (epoch) differ


# ------------------------------------------------------------- visiting order (A-30) and gaps
def _scan_of(recorded: set[int], rejected: set[int] | None = None) -> corpus._PlanScan:  # pyright: ignore[reportPrivateUsage]
    rejected = rejected or set()
    cfg = load_corpus_config("bench-erplan")
    jobs = tuple(slot_jobs(cfg.pass1))
    return corpus._PlanScan(  # pyright: ignore[reportPrivateUsage]
        jobs=jobs,
        accepted=tuple(sorted(recorded - rejected)),
        rejected=tuple(sorted(rejected)),
        missing=tuple(i for i in range(len(jobs)) if i not in recorded),
        rejected_by_reason={},
        orders=corpus._visit_orders(cfg, len(jobs)),  # pyright: ignore[reportPrivateUsage]
    )


def test_the_visit_orders_of_bench_erplan_are_the_round_robin_and_the_slot_order() -> None:
    cfg = load_corpus_config("bench-erplan")
    round_robin, by_index = corpus._visit_orders(cfg, 400)  # pyright: ignore[reportPrivateUsage]
    assert round_robin[:6] == (0, 100, 200, 300, 1, 101)
    assert sorted(round_robin) == list(range(400)) and by_index == tuple(range(400))


def test_a_round_robin_prefix_is_a_clean_stop_and_a_skipped_slot_is_a_gap() -> None:
    clean = _scan_of({0, 100, 200, 300, 1})  # visited in round robin order: slot 1 is the 5th
    assert clean.gaps == () and clean.n_unvisited == 395
    assert _scan_of(set(range(0, 12))).gaps == ()  # slot order prefix is accepted too
    skipped = _scan_of({0, 100, 300, 1})  # 200 was skipped but 300 and 1 were visited after it
    assert skipped.gaps == (200,) and skipped.n_unvisited == 395
    assert _scan_of(set()).gaps == () and _scan_of(set()).n_unvisited == 400


def test_accepted_by_scenario_counts_the_task_types() -> None:
    scan = _scan_of({0, 100, 200, 300, 1}, rejected={100})
    assert scan.accepted_by_scenario() == {"bin_place": 2, "cluttered_pick": 1, "stack": 1}
