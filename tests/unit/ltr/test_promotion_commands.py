"""``promote init | rollback | share | status`` (D-7, D-11, D-13.7)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval.fsio import canonical_json
from robosearch.ltr._export.lineage import LINEAGE_FILE
from robosearch.ltr._export.publish import publish_model_dir
from robosearch.ltr._promotion.commands import (
    init_pointers,
    looks_summary,
    promotion_status,
    rollback,
    set_share,
    status_lines,
)
from robosearch.ltr._promotion.decision import previous_of
from robosearch.ltr._promotion.errors import (
    JudgingIncompleteError,
    LedgerUnreadableError,
    PointerConflictError,
    PointerError,
    PromotionRefusedError,
    PromotionUsageError,
)
from robosearch.ltr._promotion.gate_sets import registered_gate_data
from robosearch.ltr._promotion.ledger import (
    Ledger,
    LedgerModel,
    LookEndBody,
    LookStartBody,
    VerdictEntry,
    VerdictOfRecord,
)
from robosearch.ltr._promotion.pointer import (
    Demotion,
    Evidence,
    ModelBlock,
    build_pointer,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr._promotion.resolve import read_serving_status, resolve_serving
from robosearch.ltr._promotion.run import replay_run
from robosearch.ltr.exporter import load_manifest
from robosearch.ltr.ship import ShipConfig, default_ship_config_path

from .test_eval_rev1_report import _legacy_report  # pyright: ignore[reportPrivateUsage]
from .test_promotion_support import ANOMALY, MINING, SCENE, GateWorld, Kind

pytestmark = pytest.mark.unit
SHIPPED = (ANOMALY, MINING)


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


# ------------------------------------------------------------------------------------ init
def _export_unpointed(world: GateWorld, profile: Any, kind: Kind, seed: int) -> dict[str, Any]:
    """Publish a model and twin into the served roots without a pointer or lineage."""
    version = world.candidate(kind, profile=profile, seed=seed)
    source = world.paths.candidates / profile.value / version
    manifest = publish_model_dir(source, world.paths.models)
    lineage = json.loads((source / LINEAGE_FILE).read_text())
    twin_sha = lineage["masked_model_sha256"]
    twin = next(
        d
        for d in (world.paths.candidates_masked / profile.value).iterdir()
        if d.name.endswith(twin_sha[:12])
    )
    publish_model_dir(twin, world.paths.masked)
    for root in (world.paths.models, world.paths.masked):
        for path in (root / profile.value).glob(f"*/{LINEAGE_FILE}"):
            path.unlink()
    return {"sha256": manifest.model_sha256, "masked_sha256": twin_sha, "version": version}


def _evidence(world: GateWorld) -> tuple[ShipConfig, dict[Any, dict[str, Any]]]:
    """A planted evidence report (a perfect model: PASS on the shipped profiles) and a ship
    config that names it."""
    exported = {p: _export_unpointed(world, p, "strong", 1) for p in SHIPPED}
    report = _legacy_report()
    ship = world.ship.model_copy(update={"evidence_quality_digest": report["quality_digest"]})
    report["run_id"] = ship.evidence_run
    for profile, info in exported.items():
        report["inputs"]["models"][profile.value].update(info)
    path = world.data / "reports" / "p3-eval" / ship.evidence_run / "report.json"
    path.parent.mkdir(parents=True)
    path.write_text(canonical_json(report), encoding="utf-8")
    return ship, exported


def test_init_bootstraps_the_models_of_the_evidence_report(world: GateWorld) -> None:
    ship, exported = _evidence(world)
    for profile in SHIPPED:  # a newer export that must not be picked
        _export_unpointed(world, profile, "weak", 7)
    ship_bytes = default_ship_config_path().read_bytes()

    # the ADR-0013 rule with the ADR-0019 scope switched off (mining skipped: test_promotion_scope)
    outcome = init_pointers(world.settings, ship=ship, config=world.config, rrf_only=frozenset())

    assert set(outcome.changed) == set(SHIPPED) and outcome.recorded
    assert any("restart" in line for line in outcome.lines())
    for profile in SHIPPED:
        pointer = world.pointer(profile)
        assert (pointer.action, pointer.version) == ("bootstrap", exported[profile]["version"])
        evidence = pointer.evidence
        assert evidence is not None
        assert (evidence.kind, evidence.fresh, evidence.run_id) == (
            "adr-0012-evidence",
            False,
            ship.evidence_run,
        )
        assert pointer.masked_model_sha256 == exported[profile]["masked_sha256"]
    assert not world.paths.pointer(SCENE).exists()
    assert world.kinds() == ["bootstrap", "bootstrap"]
    loaded = resolve_serving(world.paths.models, ship=ship, rrf_only=frozenset())
    assert set(loaded.served_models()) == set(SHIPPED)
    assert set(resolve_serving(world.paths.models, ship=ship).served_models()) == {ANOMALY}
    # a second init changes nothing
    again = init_pointers(world.settings, ship=ship, config=world.config, rrf_only=frozenset())
    assert again.changed == () and world.kinds() == ["bootstrap", "bootstrap"]
    assert default_ship_config_path().read_bytes() == ship_bytes


def _drop_report(world: GateWorld, ship: ShipConfig) -> None:
    (world.data / "reports" / "p3-eval" / ship.evidence_run / "report.json").unlink()


def _drop_model(world: GateWorld, ship: ShipConfig) -> None:
    root = world.paths.models / MINING.value
    for directory in root.iterdir():
        directory.rename(root / f".{directory.name}")


def _drop_twin(world: GateWorld, ship: ShipConfig) -> None:
    root = world.paths.masked / MINING.value
    for directory in root.iterdir():
        directory.rename(root / f".{directory.name}")


def _junk_ledger(world: GateWorld, ship: ShipConfig) -> None:
    world.paths.ledger.parent.mkdir(parents=True, exist_ok=True)
    world.paths.ledger.write_bytes(b"junk\n")


def _failed_record(world: GateWorld, ship: ShipConfig) -> None:
    ref = next((world.paths.models / MINING.value).iterdir())
    _record(world, MINING, load_manifest(ref).model_sha256, "FAIL")


@pytest.mark.parametrize(
    ("damage", "needle"),
    [
        (_drop_report, "absent or invalid"),
        (_drop_model, "no verified model"),
        (_drop_twin, "masked twin"),
        (_junk_ledger, "unreadable"),
        (_failed_record, "FAIL or CONDITIONAL"),
    ],
)
def test_init_refuses_everything_if_anything_is_wrong(
    world: GateWorld, damage: Any, needle: str
) -> None:
    ship, _ = _evidence(world)
    damage(world, ship)
    with pytest.raises(PromotionRefusedError, match=needle):
        init_pointers(world.settings, ship=ship, config=world.config, rrf_only=frozenset())
    assert not any(world.paths.pointer(p).exists() for p in SHIPPED)


def test_init_refuses_a_report_that_is_not_the_evidence_or_did_not_pass(
    world: GateWorld,
) -> None:
    ship, _ = _evidence(world)
    other = ship.model_copy(update={"evidence_quality_digest": "0" * 64})
    with pytest.raises(PromotionRefusedError, match="quality_digest"):
        init_pointers(world.settings, ship=other, config=world.config)


# --------------------------------------------------------------------- rollback and share
def _record(world: GateWorld, profile: Any, sha: str, verdict: str, run: str = "run-x") -> None:
    ledger = Ledger(world.paths.ledger)
    model = LedgerModel(role="served", version="v", model_sha256=sha, masked_model_sha256=None)
    set_id = "5" * 16
    ledger.append(
        LookStartBody(
            profile=profile,
            eval_set_id=set_id,
            run_id=run,
            look_no=1,
            look_key=run,
            rules_sha256="r",
            candidate=model,
            served=(),
            pointer_sha256_before=None,
            ab_share_bp=10_000,
        )
    )
    ledger.append(
        LookEndBody(
            profile=profile,
            eval_set_id=set_id,
            run_id=run,
            look_no=1,
            look_key=run,
            report_sha256="a" * 64,
            quality_digest="q",
            qrels_sha256="s",
            candidate_decision="refuse",
            action="none",
            verdicts=(
                VerdictEntry(
                    role="served",
                    version="v",
                    model_sha256=sha,
                    computed=verdict,  # type: ignore[arg-type]
                    effective=verdict,  # type: ignore[arg-type]
                    from_record=False,
                    reasons=(),
                ),
            ),
            verdicts_of_record=(
                VerdictOfRecord(model_sha256=sha, verdict=verdict),  # type: ignore[arg-type]
            ),
            demotions=(),
            closes_set=verdict != "PASS",
            pointer_sha256_before=None,
            pointer_sha256_after=None,
            reasons=(),
        )
    )


def _demoted(world: GateWorld) -> str:
    """Bootstrap a bad model and let the gate demote it; returns its version."""
    before = world.bootstrap("bad")
    assert world.promote(world.candidate("noise"), world.register(1)).exit_code == 3
    assert before.version is not None
    return before.version


def test_restoring_a_demoted_model_needs_the_flag(world: GateWorld) -> None:
    version = _demoted(world)
    demoted = world.pointer_bytes()
    with pytest.raises(PromotionRefusedError, match="--restore-demoted"):
        rollback(world.settings, ANOMALY, config=world.config)
    assert world.pointer_bytes() == demoted

    outcome = rollback(
        world.settings,
        ANOMALY,
        restore_demoted=True,
        tagger=world.tagger,
        config=world.config,
    )

    pointer = world.pointer()
    assert (pointer.action, pointer.version) == ("rollback", version)
    assert pointer.previous is None and pointer.demotions == ()
    assert pointer.override is not None
    (restored,) = pointer.override.restored
    assert restored.rrf_verdict == "FAIL" and restored.model_sha256 == pointer.model_sha256
    assert world.kinds()[-1] == "rollback" and outcome.recorded
    assert world.tagger.calls[-1][1] == {"robosearch.stage": "restored"}
    assert any("FAILED on fresh data" in n for n in outcome.notices)
    loaded = resolve_serving(world.paths.models, ship=world.ship)
    assert loaded.profiles[ANOMALY].served.version == version
    status = read_serving_status(loaded, ledger_path=world.paths.ledger)[ANOMALY]
    assert status.served.fresh_status == "restored_failed"
    # previous was cleared: a second rollback has nothing to do; --to-rrf takes it out again
    with pytest.raises(PromotionRefusedError, match="no previous"):
        rollback(world.settings, ANOMALY, config=world.config)
    rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)
    assert world.pointer().version is None and world.pointer().override is None


def test_a_restored_model_is_demoted_again_only_on_another_fresh_set(world: GateWorld) -> None:
    _demoted(world)
    rollback(world.settings, ANOMALY, restore_demoted=True, config=world.config)
    closed = world.promote(
        world.candidate("noise", seed=2), next(iter(world.ledger().registrations()))
    )
    assert closed.kind == "rejected" and any("closed" in r for r in closed.reasons)
    assert world.pointer().version is not None
    again = world.promote(world.candidate("noise", seed=2), world.register(2))
    assert again.exit_code == 3, again.reasons
    assert world.pointer().version is None and world.pointer().override is None


def test_rollback_after_a_promotion_restores_the_previous_state(world: GateWorld) -> None:
    before = world.bootstrap("weak")
    assert world.promote(world.candidate("strong"), world.register(1)).exit_code == 0
    outcome = rollback(world.settings, ANOMALY, config=world.config)
    pointer = world.pointer()
    assert (pointer.version, pointer.evidence, pointer.previous) == (
        before.version,
        before.evidence,
        None,
    )
    assert pointer.override is None and outcome.restart_required


def test_rollback_to_rrf_works_with_an_unreadable_ledger_or_pointer(world: GateWorld) -> None:
    world.bootstrap("weak")
    world.paths.ledger.parent.mkdir(parents=True, exist_ok=True)
    world.paths.ledger.write_bytes(b"junk\n")
    with pytest.raises(PromotionRefusedError, match="unreadable"):
        rollback(world.settings, ANOMALY, config=world.config)
    outcome = rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)
    assert not outcome.recorded and any("NOT be recorded" in n for n in outcome.notices)
    assert world.pointer().version is None
    assert world.paths.ledger.read_bytes() == b"junk\n"
    with pytest.raises(PromotionRefusedError, match="nothing to do"):
        rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)
    world.paths.pointer(ANOMALY).write_bytes(b"junk")
    rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)
    assert world.pointer().version is None


def test_rollback_refusals(world: GateWorld) -> None:
    with pytest.raises(PromotionRefusedError, match="nothing to do"):
        rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)
    with pytest.raises(PromotionRefusedError, match="no readable pointer"):
        rollback(world.settings, ANOMALY, config=world.config)
    world.bootstrap("weak")
    with pytest.raises(PromotionRefusedError, match="no previous"):
        rollback(world.settings, ANOMALY, config=world.config)
    with pytest.raises(PromotionUsageError):
        rollback(world.settings, ANOMALY, to_rrf=True, restore_demoted=True, config=world.config)


def _share(world: GateWorld, bp: int, profile: Any = ANOMALY) -> Any:
    return set_share(world.settings, profile, bp, ship=world.ship, config=world.config)


def test_share_starts_changes_and_ends_an_experiment(world: GateWorld) -> None:
    before = world.bootstrap("weak")
    assert world.promote(world.candidate("strong"), world.register(1)).exit_code == 0
    promoted = world.pointer()
    _share(world, 2000)
    pointer = world.pointer()
    experiment = pointer.experiment
    assert experiment is not None and pointer.action == "share"
    assert (experiment.control_version, experiment.treatment_share_bp) == (before.version, 2000)
    assert pointer.previous == promoted.previous  # rollback still undoes the promotion
    first_id = experiment.experiment_id
    _share(world, 7000)
    changed = world.pointer().experiment
    assert changed is not None and changed.control_version == before.version
    assert changed.experiment_id != first_id
    _share(world, 10_000)
    assert world.pointer().experiment is None and world.pointer().version == promoted.version
    with pytest.raises(PromotionRefusedError, match="no experiment"):
        _share(world, 10_000)
    assert world.kinds().count("share") == 3
    rollback(world.settings, ANOMALY, config=world.config)
    assert world.pointer().version == before.version


def test_a_failing_model_never_receives_traffic_through_share(world: GateWorld) -> None:
    before = world.bootstrap("weak")
    assert world.promote(world.candidate("strong"), world.register(1)).exit_code == 0
    assert before.model_sha256 is not None
    _record(world, ANOMALY, before.model_sha256, "CONDITIONAL")
    outcome = _share(world, 5000)
    experiment = world.pointer().experiment
    assert experiment is not None and experiment.control_version is None
    assert any("cannot be the control" in n for n in outcome.notices)
    sha = world.pointer().model_sha256
    assert sha is not None
    _record(world, ANOMALY, sha, "FAIL", run="run-y")
    with pytest.raises(PromotionRefusedError, match="cannot receive traffic"):
        _share(world, 3000)


def test_share_refusals(world: GateWorld) -> None:
    for bad in (0, 10_001):
        with pytest.raises(PromotionUsageError):
            _share(world, bad)
    with pytest.raises(PromotionRefusedError, match="no readable pointer"):
        _share(world, 5000)
    demoted = _demoted(world)
    assert demoted
    with pytest.raises(PromotionRefusedError, match="both arms would be RRF"):
        _share(world, 5000)


# ----------------------------------------------------------------------------------- status
def test_status_and_looks_are_printable_and_hold_no_path(world: GateWorld) -> None:
    _demoted(world)
    loaded, statuses = promotion_status(world.settings, ship=world.ship)
    text = "\n".join(status_lines(statuses))
    assert "sensor_anomaly_debug: serves RRF (demoted" in text and "warning" in text
    assert "last gate run" in text and str(world.data) not in text
    assert loaded.profiles[ANOMALY].served.model is None
    (look,) = looks_summary(world.settings)
    assert look.profile is ANOMALY and look.complete and look.closes_set
    assert (look.candidate_decision, look.action) == ("refuse", "demotion")
    assert ("served", world.pointer().demotions[0].version, "FAIL") in look.verdicts


# ----------------------------------------------------------------------------- lost ledger
def _lost_after_a_promotion(world: GateWorld) -> None:
    """Only the pointer still shows that there was a ledger."""
    world.bootstrap("weak")
    assert world.promote(world.candidate("strong"), world.register(1)).exit_code == 0
    shutil.rmtree(world.paths.sets_dir)
    world.paths.ledger.unlink()


def _lost_after_a_registration(world: GateWorld) -> None:
    """Only ``sets/`` still shows it."""
    world.bootstrap("weak")
    world.register(1)
    world.paths.ledger.unlink()


def _emptied_after_a_promotion(world: GateWorld) -> None:
    _lost_after_a_promotion(world)
    world.paths.ledger.write_bytes(b"")


def _unreadable_pointer_and_no_ledger(world: GateWorld) -> None:
    world.bootstrap("weak")
    world.paths.pointer(ANOMALY).write_bytes(b"junk")


@pytest.mark.parametrize(
    "lose",
    [
        _lost_after_a_promotion,
        _lost_after_a_registration,
        _emptied_after_a_promotion,
        _unreadable_pointer_and_no_ledger,
    ],
    ids=["pointer-trace", "sets-trace", "emptied", "unreadable-pointer"],
)
def test_a_lost_ledger_fails_closed_everywhere(world: GateWorld, lose: Any) -> None:
    lose(world)
    pointer = world.pointer_bytes()
    ledger = world.paths.ledger
    before = ledger.read_bytes() if ledger.exists() else None
    candidate = world.candidate("noise")
    world.evaluator.calls.clear()

    out = world.promote(candidate, "0" * 16)
    assert (out.kind, out.exit_code, out.run_id) == ("rejected", 4, None), out.reasons
    assert any("although" in r for r in out.reasons), out.reasons
    assert world.evaluator.calls == []
    replay = replay_run(world.settings, "p4-gate-x", dependencies=world.deps())
    assert replay.exit_code == 4 and any("although" in r for r in replay.reasons)
    with pytest.raises(PromotionRefusedError, match="although"):
        rollback(world.settings, ANOMALY, restore_demoted=True, config=world.config)
    with pytest.raises(PromotionRefusedError, match="although"):
        _share(world, 5000)
    with pytest.raises(PromotionRefusedError, match="although"):
        init_pointers(world.settings, ship=world.ship, config=world.config)
    with pytest.raises(LedgerUnreadableError):
        registered_gate_data(world.paths)
    with pytest.raises(LedgerUnreadableError):
        looks_summary(world.settings)
    with pytest.raises(LedgerUnreadableError):
        world.register(2)
    _, statuses = promotion_status(world.settings, ship=world.ship)
    assert statuses[ANOMALY].ledger == "unreadable"
    assert world.pointer_bytes() == pointer
    assert (ledger.read_bytes() if ledger.exists() else None) == before  # nothing recreated it

    out_of_service = rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)
    assert not out_of_service.recorded and world.pointer().version is None
    assert (ledger.read_bytes() if ledger.exists() else None) == before


def test_a_fresh_data_directory_needs_no_ledger(world: GateWorld) -> None:
    world.bootstrap("weak")  # a bootstrap pointer refers to no gate run
    assert not world.paths.ledger.exists()
    assert Ledger.of(world.paths).read().records == ()
    rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)
    assert world.kinds() == ["rollback"]


def test_a_target_the_pointer_lists_as_demoted_needs_the_flag(world: GateWorld) -> None:
    """The ledger (restored from an older copy, say) holds no verdict; the pointer's own
    demotion entry is enough."""
    before = world.bootstrap("weak")
    block = before.block()
    assert block is not None
    set_id = world.register(1)
    entry = Demotion(
        role="served",
        version=block.version,
        model_sha256=block.model_sha256,
        rrf_verdict="CONDITIONAL",
        reasons=("planted",),
        eval_set_id=set_id,
        run_id="p4-gate-planted",
        report_sha256="d" * 64,
        look_no=1,
    )
    demoted = build_pointer(
        ANOMALY, "demotion", served=None, demotions=(entry,), previous=previous_of(before)
    )
    with promotion_lock(world.paths, timeout_sec=5) as lock:
        write_pointer(
            lock, demoted, expected_digest=read_pointer(world.paths.models, ANOMALY).digest
        )
    assert world.ledger().latest_verdict_of_record(ANOMALY, block.model_sha256) is None
    bytes_before = world.pointer_bytes()
    with pytest.raises(PromotionRefusedError, match="--restore-demoted"):
        rollback(world.settings, ANOMALY, config=world.config)
    assert world.pointer_bytes() == bytes_before

    rollback(
        world.settings,
        ANOMALY,
        restore_demoted=True,
        tagger=world.tagger,
        config=world.config,
    )
    pointer = world.pointer()
    assert pointer.version == block.version and pointer.override is not None
    (restored,) = pointer.override.restored
    assert (restored.model_sha256, restored.rrf_verdict, restored.eval_set_id, restored.run_id) == (
        block.model_sha256,
        "CONDITIONAL",
        set_id,
        "p4-gate-planted",
    )
    assert world.tagger.calls[-1] == (block.model_sha256, {"robosearch.stage": "restored"})


# ------------------------------------------------------------------------- incomplete look
def _incomplete_look(world: GateWorld) -> tuple[str, str]:
    """A promoted model and then a look that never finishes; returns ``(set, candidate)``."""
    world.bootstrap("weak")
    assert world.promote(world.candidate("strong"), world.register(1)).exit_code == 0
    eval_set = world.register(2)
    candidate = world.candidate("noise")
    world.judge.fail = JudgingIncompleteError("stopped")
    assert world.promote(candidate, eval_set).kind == "incomplete"
    return eval_set, candidate


@pytest.mark.parametrize("command", ["rollback", "to-rrf", "share"])
def test_commands_that_change_what_is_served_warn_while_a_look_is_incomplete(
    world: GateWorld, caplog: pytest.LogCaptureFixture, command: str
) -> None:
    eval_set, candidate = _incomplete_look(world)
    with caplog.at_level("WARNING", logger="robosearch.ltr.promotion"):
        if command == "share":
            outcome = _share(world, 5000)
        else:
            outcome = rollback(
                world.settings, ANOMALY, to_rrf=command == "to-rrf", config=world.config
            )
    (warning,) = [n for n in outcome.notices if n.startswith("WARNING:")]
    for needle in ("INCOMPLETE", "STRANDED", eval_set, candidate, "look key"):
        assert needle in warning
    assert warning in outcome.lines() and warning in caplog.text
    assert outcome.changed == (ANOMALY,)  # ADR-0013 allows no refusal: it is carried out
    # what the warning says: the look cannot be resumed with the changed models
    world.judge.fail = None
    again = world.promote(candidate, eval_set)
    assert again.kind == "rejected" and any("incomplete" in r for r in again.reasons)


def test_no_warning_without_an_incomplete_look(world: GateWorld) -> None:
    world.bootstrap("weak")
    assert world.promote(world.candidate("strong"), world.register(1)).exit_code == 0
    for outcome in (_share(world, 5000), rollback(world.settings, ANOMALY, config=world.config)):
        assert not [n for n in outcome.notices if n.startswith("WARNING:")]


# ----------------------------------------------------------------------- unreadable pointer
def _no_permission(path: Path) -> None:
    path.chmod(0)


def _a_directory(path: Path) -> None:
    path.unlink()
    path.mkdir()
    (path / "kept.txt").write_text("kept", encoding="utf-8")


def _a_dangling_link(path: Path) -> None:
    path.unlink()
    path.symlink_to(path.with_name("nowhere"))


@pytest.mark.parametrize(
    "damage",
    [_no_permission, _a_directory, _a_dangling_link],
    ids=["no-permission", "directory", "dangling-link"],
)
def test_rollback_to_rrf_replaces_a_pointer_that_cannot_be_read(
    world: GateWorld, damage: Any
) -> None:
    if damage is _no_permission and os.geteuid() == 0:
        pytest.skip("root reads every file")
    world.bootstrap("weak")
    world.register(1)  # a readable ledger
    path = world.paths.pointer(ANOMALY)
    damage(path)
    read = read_pointer(world.paths.models, ANOMALY)
    assert (read.status, read.digest) == ("invalid", None)
    with pytest.raises(PromotionRefusedError, match="only --to-rrf"):
        rollback(world.settings, ANOMALY, config=world.config)
    # only a pointer that serves nothing may take its place
    with promotion_lock(world.paths, timeout_sec=5) as lock:
        model = ModelBlock(
            "20261129T000000000000Z-0123456789ab",
            "a" * 64,
            "b" * 64,
            None,
            Evidence(
                kind="adr-0012-evidence",
                run_id="p3-eval-test",
                report_sha256="b" * 64,
                eval_set_id=None,
                look_no=None,
                fresh=False,
                rrf_verdict="PASS",
            ),
        )
        with pytest.raises(PointerError, match="serves no model"):
            write_pointer(
                lock,
                build_pointer(ANOMALY, "bootstrap", served=model),
                expected_digest=None,
                replace_unreadable=True,
            )
        empty = build_pointer(ANOMALY, "rollback", served=None)
        with pytest.raises(PointerConflictError):  # without the flag it is still refused
            write_pointer(lock, empty, expected_digest=None)

    outcome = rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)

    assert outcome.changed == (ANOMALY,) and outcome.recorded
    assert world.pointer().version is None and not path.is_symlink()
    if damage is _a_directory:  # renamed aside, never removed
        (aside,) = path.parent.glob(".PROMOTED.json.unreadable-*")
        assert (aside / "kept.txt").read_text(encoding="utf-8") == "kept"
