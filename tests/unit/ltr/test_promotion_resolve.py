"""What serving loads, row by row of D-7, and what health reports (D-14)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from robosearch.ltr._promotion.decision import experiment_of
from robosearch.ltr._promotion.pointer import (
    Demotion,
    Evidence,
    Override,
    Pointer,
    RestoredModel,
    build_pointer,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr._promotion.resolve import (
    evidence_qualifies,
    read_serving_status,
    resolve_serving,
)
from robosearch.ltr.ranker import LTRReranker, model_version_of
from robosearch.schemas import RankingProfile

from .test_promotion_support import ANOMALY, MINING, SCENE, GateWorld

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _write(world: GateWorld, pointer: Pointer) -> None:
    before = read_pointer(world.paths.models, pointer.profile)
    with promotion_lock(world.paths, timeout_sec=1) as lock:
        write_pointer(lock, pointer, expected_digest=before.digest)


def _evidence(fresh: bool) -> Evidence:
    return Evidence(
        kind="promotion-gate" if fresh else "adr-0012-evidence",
        run_id="p4-gate-x" if fresh else "p3-eval-x",
        report_sha256="1" * 64,
        eval_set_id="2" * 16 if fresh else None,
        look_no=1 if fresh else None,
        fresh=fresh,
        rrf_verdict="PASS",
    )


def _arm(world: GateWorld, profile: RankingProfile = ANOMALY) -> tuple[object, str | None]:
    arm = resolve_serving(world.paths.models, ship=world.ship).profiles[profile].served
    return arm.model, arm.skip_code


def test_without_pointers_everything_serves_rrf(world: GateWorld) -> None:
    loaded = resolve_serving(world.paths.models, ship=world.ship)
    codes = {p.value: r.served.skip_code for p, r in loaded.profiles.items()}
    assert codes == {
        "scene_discovery": "rrf_fallback",
        "sensor_anomaly_debug": "not_promoted",
        # ADR-0019 D-2 changes this row: mining leaves the model line, whatever the pointer says
        "training_data_mining": "rrf_only",
        "sim_config_match": "rrf_fallback",
    }
    assert loaded.served_models() == {} and loaded.control_models() == {}
    assert all(r.pointer_status == "absent" for r in loaded.profiles.values())


def test_a_candidate_or_newer_export_is_never_served(world: GateWorld) -> None:
    pointer = world.bootstrap("weak")
    newer = world.candidate("strong")
    world.block_of(ANOMALY, newer, _evidence(True))  # published under models/, not pointed at
    arm = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY].served
    assert arm.version == pointer.version and arm.model is not None
    assert arm.model_version == model_version_of(arm.model)
    assert arm.model_version == LTRReranker({ANOMALY: arm.model}).model_version(ANOMALY)


def test_row1_no_ship_config_wins_over_everything(world: GateWorld) -> None:
    world.bootstrap("weak")
    world.paths.pointer(SCENE).parent.mkdir(parents=True, exist_ok=True)
    world.paths.pointer(SCENE).write_bytes(b"junk")
    loaded = resolve_serving(world.paths.models, ship=None, ship_error="ship.yaml is invalid")
    # ADR-0019 D-2: mining is rrf_only even when the ship config is unusable
    codes = {p: r.served.skip_code for p, r in loaded.profiles.items()}
    assert codes.pop(MINING) == "rrf_only" and set(codes.values()) == {"ship_config"}
    assert loaded.served_models() == {} and loaded.ship_error == "ship.yaml is invalid"
    assert "ship.yaml is invalid" in (loaded.profiles[ANOMALY].served.reason or "")


def _remove_version(world: GateWorld, version: str) -> None:
    directory = world.paths.models / ANOMALY.value / version
    directory.rename(directory.with_name(".hidden"))


def _alter_model(world: GateWorld, version: str) -> None:
    path = world.paths.models / ANOMALY.value / version / "model.txt"
    path.write_bytes(path.read_bytes() + b"\n")


def _alter_pointer(world: GateWorld, version: str) -> None:
    path = world.paths.pointer(ANOMALY)
    path.write_bytes(path.read_bytes().replace(b"bootstrap", b"promotion"))


def _stale_spec(world: GateWorld, version: str) -> None:
    import json

    from robosearch.ltr.exporter import ModelManifest

    path = world.paths.models / ANOMALY.value / version / "manifest.json"
    body = json.loads(path.read_text())
    body.pop("manifest_sha256")
    body["feature_spec_hash"] = "0" * 64
    path.write_text(ModelManifest.sealed(**body).to_json())


@pytest.mark.parametrize("damage", [_remove_version, _alter_model, _alter_pointer, _stale_spec])
def test_row2_anything_wrong_with_the_pointer_or_its_model_serves_rrf(
    world: GateWorld, damage: Callable[[GateWorld, str], None]
) -> None:
    pointer = world.bootstrap("weak")
    assert pointer.version is not None
    world.block_of(ANOMALY, world.candidate("strong"), _evidence(True))  # a tempting "latest"
    damage(world, pointer.version)
    loaded = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY]
    assert (loaded.served.model, loaded.served.skip_code) == (None, "pointer_invalid")
    assert loaded.pointer_status == "invalid"
    assert str(world.data) not in (loaded.served.reason or "")


def test_row2_a_broken_control_invalidates_the_whole_profile(world: GateWorld) -> None:
    control = world.bootstrap("weak").block()
    treatment = world.block_of(ANOMALY, world.candidate("strong"), _evidence(True))
    assert control is not None
    _write(
        world,
        build_pointer(
            ANOMALY,
            "promotion",
            served=treatment,
            experiment=experiment_of(ANOMALY, treatment, control, 2000),
        ),
    )
    ok = resolve_serving(world.paths.models, ship=world.ship)
    assert set(ok.control_models()) == {ANOMALY} and ok.experiments()[ANOMALY]
    _alter_model(world, control.version)
    broken = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY]
    assert broken.served.skip_code == "pointer_invalid" and broken.experiment is None


def _demotion(role: str, version: str) -> Demotion:
    return Demotion(
        role=role,  # type: ignore[arg-type]
        version=version,
        model_sha256="3" * 64,
        rrf_verdict="FAIL",
        reasons=("Tier 1",),
        eval_set_id="2" * 16,
        run_id="p4-gate-x",
        report_sha256="1" * 64,
        look_no=1,
    )


VERSION = "20261129T000000000000Z-333333333333"


def test_row3_to_5_demoted_rrf_fallback_and_not_promoted(world: GateWorld) -> None:
    for profile in (ANOMALY, SCENE):
        _write(
            world,
            build_pointer(
                profile, "demotion", served=None, demotions=(_demotion("served", VERSION),)
            ),
        )
    # demoted comes before rrf_fallback
    assert _arm(world) == (None, "demoted")
    assert _arm(world, SCENE) == (None, "demoted")
    # a "replaced" entry is not a demotion
    _write(
        world,
        build_pointer(
            ANOMALY, "promotion", served=None, demotions=(_demotion("replaced", VERSION),)
        ),
    )
    assert _arm(world) == (None, "not_promoted")
    for profile, code in ((ANOMALY, "not_promoted"), (SCENE, "rrf_fallback")):
        _write(world, build_pointer(profile, "rollback", served=None))
        assert _arm(world, profile) == (None, code)


def test_row4_a_fallback_profile_needs_fresh_promotion_gate_evidence(world: GateWorld) -> None:
    version = world.candidate("strong", profile=SCENE)
    for fresh, kind in ((False, "bootstrap"), (True, "promotion")):
        block = world.block_of(SCENE, version, _evidence(fresh))
        _write(world, build_pointer(SCENE, kind, served=block))  # type: ignore[arg-type]
        model, code = _arm(world, SCENE)
        assert (model is not None, code) == ((True, None) if fresh else (False, "rrf_fallback"))
    stale = _evidence(True).model_copy(update={"fresh": False})
    assert not evidence_qualifies(stale) and not evidence_qualifies(None)
    assert evidence_qualifies(_evidence(True)) and not evidence_qualifies(_evidence(False))
    # a shipped profile serves bootstrap evidence
    world.bootstrap("weak")
    assert _arm(world)[1] is None


def test_the_ledger_is_never_an_input_of_what_is_served(world: GateWorld) -> None:
    pointer = world.bootstrap("weak")
    world.paths.ledger.parent.mkdir(parents=True, exist_ok=True)
    world.paths.ledger.write_bytes(b"junk\n")
    loaded = resolve_serving(world.paths.models, ship=world.ship)
    assert loaded.profiles[ANOMALY].served.version == pointer.version
    status = read_serving_status(loaded, ledger_path=world.paths.ledger)[ANOMALY]
    assert (status.ledger, status.served.fresh_status, status.served.unverified_reason) == (
        "unreadable",
        "unverified",
        "ledger_unreadable",
    )
    assert any("ledger_unreadable" in w for w in status.warnings())


def test_status_never_evaluated_restored_and_restart(world: GateWorld) -> None:
    pointer = world.bootstrap("weak")
    block = pointer.block()
    assert block is not None
    loaded = resolve_serving(world.paths.models, ship=world.ship)
    status = read_serving_status(loaded, ledger_path=world.paths.ledger)[ANOMALY]
    assert (status.served.fresh_status, status.served.unverified_reason) == (
        "unverified",
        "never_evaluated",
    )
    assert (status.pointer, status.restart_required, status.demotion, status.last_gate) == (
        "ok",
        False,
        None,
        None,
    )
    restored = RestoredModel(
        model_sha256=block.model_sha256, rrf_verdict="FAIL", eval_set_id="2" * 16, run_id="r"
    )
    _write(
        world,
        build_pointer(
            ANOMALY,
            "rollback",
            served=block,
            override=Override(kind="restored_failed_model", restored=(restored,)),
        ),
    )
    status = read_serving_status(loaded, ledger_path=world.paths.ledger)[ANOMALY]
    assert status.restart_required and status.override == (restored,)
    assert status.served.fresh_status == "restored_failed"
    assert any("FAILED on fresh data was restored" in w for w in status.warnings())
    world.paths.pointer(ANOMALY).unlink()
    gone = read_serving_status(loaded, ledger_path=world.paths.ledger)[ANOMALY]
    assert gone.pointer == "absent" and gone.restart_required
    scene = read_serving_status(loaded, ledger_path=world.paths.ledger)[SCENE]
    assert not scene.restart_required and scene.served.fresh_status is None


# ------------------------------------------------- the training exclusion (ADR-0019 D-7)
R1 = ("has_robot_emb", "has_video_emb")


def _serve_with_exclusion(world: GateWorld) -> str:
    """Point ``served`` at a model trained with exclusion R1 (its lineage is published with it)."""
    block = world.block_of(ANOMALY, world.candidate("strong", exclusion=R1), _evidence(True))
    _write(world, build_pointer(ANOMALY, "promotion", served=block))
    return block.version


def test_a_model_whose_lineage_records_its_mask_as_the_exclusion_is_served(
    world: GateWorld,
) -> None:
    version = _serve_with_exclusion(world)
    arm = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY].served
    assert arm.model is not None and arm.version == version and arm.skip_code is None
    assert arm.model.mask == R1


def _drop_lineage(world: GateWorld, version: str) -> None:
    (world.paths.models / ANOMALY.value / version / "lineage.json").unlink()


def _garble_lineage(world: GateWorld, version: str) -> None:
    path = world.paths.models / ANOMALY.value / version / "lineage.json"
    path.write_text(path.read_text().replace('"alpha": ', '"alpha": 1'), encoding="utf-8")


@pytest.mark.parametrize("damage", [_drop_lineage, _garble_lineage])
def test_a_mask_that_is_not_the_lineage_exclusion_makes_the_pointer_invalid(
    world: GateWorld, damage: Callable[[GateWorld, str], None]
) -> None:
    """D-7 lists the serving resolver among the loaders that require full mask = lineage
    exclusion: without a lineage the exclusion is empty, so a masked model cannot be served; an
    altered lineage verifies nothing."""
    version = _serve_with_exclusion(world)
    damage(world, version)
    loaded = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY]
    assert (loaded.served.model, loaded.served.skip_code) == (None, "pointer_invalid")
    assert loaded.pointer_status == "invalid"
    assert "training exclusion" in (loaded.served.reason or "") or "lineage" in (
        loaded.served.reason or ""
    )
    assert str(world.data) not in (loaded.served.reason or "")
