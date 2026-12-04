"""G4 scope (ADR-0019 D-2): ``training_data_mining`` serves RRF whatever else says, and the commands
that would give it a model refuse and write NOTHING.

The library functions take the set as ``rrf_only=`` (default ``schemas.RRF_ONLY_PROFILES``); the
CLI offers no override. The world's ``promote`` helper passes an empty set so the N5 tests of the
corrupted-segments rule keep running; here the library default is used.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._promotion.commands import (
    init_pointers,
    promotion_status,
    rollback,
    set_share,
    status_lines,
)
from robosearch.ltr._promotion.decision import demotion_pointer, promotion_pointer
from robosearch.ltr._promotion.errors import PromotionUsageError
from robosearch.ltr._promotion.pointer import (
    Demotion,
    Evidence,
    Override,
    RestoredModel,
    build_pointer,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr._promotion.resolve import (
    RRF_ONLY_REASON,
    read_serving_status,
    resolve_profile,
    resolve_serving,
)
from robosearch.ltr._promotion.run import PromoteRequest, replay_run, run_promotion
from robosearch.schemas import RRF_ONLY_PROFILES, RankingProfile

from .test_promotion_commands import _evidence  # pyright: ignore[reportPrivateUsage]
from .test_promotion_support import ANOMALY, MINING, SCENE, GateWorld

pytestmark = pytest.mark.unit

VERSION = "20261129T000000000000Z-0123456789ab"
NOW = datetime(2026, 12, 2, tzinfo=UTC)


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _files(world: GateWorld) -> dict[str, bytes]:
    return {
        str(p.relative_to(world.data)): p.read_bytes() for p in world.data.rglob("*") if p.is_file()
    }


def _write(world: GateWorld, pointer: Any) -> None:
    before = read_pointer(world.paths.models, pointer.profile)
    with promotion_lock(world.paths, timeout_sec=5) as lock:
        write_pointer(lock, pointer, expected_digest=before.digest)


def _evidence_block(world: GateWorld, profile: RankingProfile = MINING, seed: int = 1) -> Any:
    version = world.candidate("strong", profile=profile, seed=seed, nulls=False)
    return world.block_of(
        profile,
        version,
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


def test_the_constants_name_mining_only() -> None:
    assert frozenset({MINING}) == RRF_ONLY_PROFILES


# -------------------------------------------------------------------------- serving
def test_mining_serves_rrf_with_a_model_pointer_and_says_why(world: GateWorld) -> None:
    pointer = world.bootstrap("weak", profile=MINING)
    assert pointer.version is not None

    default = resolve_serving(world.paths.models, ship=world.ship).profiles[MINING]
    assert default.served.model is None and default.experiment is None
    assert default.served.skip_code == "rrf_only" and default.served.reason == RRF_ONLY_REASON
    assert RRF_ONLY_REASON == "ADR-0019: default quality filter plus RRF"
    assert default.pointer_status == "ok"
    # the old rule (no scope) would serve the model: the pointer is not what decides
    old = resolve_profile(world.paths.models, MINING, ship=world.ship, rrf_only=frozenset())
    assert old.served.model is not None and old.served.skip_code is None


def test_a_restored_pointer_does_not_bring_the_mining_model_back(world: GateWorld) -> None:
    block = _evidence_block(world)
    restored = RestoredModel(
        model_sha256=block.model_sha256, rrf_verdict="FAIL", eval_set_id="2" * 16, run_id="r"
    )
    _write(
        world,
        build_pointer(
            MINING,
            "rollback",
            served=block,
            override=Override(kind="restored_failed_model", restored=(restored,)),
        ),
    )
    arm = resolve_serving(world.paths.models, ship=world.ship).profiles[MINING].served
    assert arm.model is None and arm.skip_code == "rrf_only"
    status = read_serving_status(
        resolve_serving(world.paths.models, ship=world.ship), ledger_path=world.paths.ledger
    )[MINING]
    assert status.served.fresh_status is None and status.served.unverified_reason is None
    assert status.override == (restored,)  # the record is still shown


def test_an_unreadable_ship_config_or_pointer_still_says_rrf_only(world: GateWorld) -> None:
    world.bootstrap("weak", profile=MINING)
    loaded = resolve_serving(world.paths.models, ship=None, ship_error="ship.yaml is invalid")
    assert loaded.profiles[MINING].served.skip_code == "rrf_only"
    assert loaded.profiles[ANOMALY].served.skip_code == "ship_config"
    world.paths.pointer(MINING).write_bytes(b"junk")
    broken = resolve_serving(world.paths.models, ship=world.ship).profiles[MINING]
    assert broken.served.skip_code == "rrf_only" and broken.pointer_status == "invalid"


def test_a_missing_model_file_does_not_matter_for_mining(world: GateWorld) -> None:
    pointer = world.bootstrap("weak", profile=MINING)
    directory = world.paths.models / MINING.value / str(pointer.version)
    directory.rename(directory.with_name(".hidden"))
    arm = resolve_serving(world.paths.models, ship=world.ship).profiles[MINING].served
    assert arm.skip_code == "rrf_only"  # not pointer_invalid: nothing is loaded


def test_status_still_shows_the_recorded_demotion(world: GateWorld) -> None:
    block = _evidence_block(world)
    before = world.pointer(MINING) if world.paths.pointer(MINING).exists() else None
    served = promotion_pointer(
        MINING, before, block, share_bp=10_000, control=None, replaced=(), written_at=NOW
    )
    _write(world, served)
    demotion = Demotion(
        role="served",
        version=block.version,
        model_sha256=block.model_sha256,
        rrf_verdict="FAIL",
        reasons=("planted",),
        eval_set_id="3" * 16,
        run_id="p4-gate-x",
        report_sha256="c" * 64,
        look_no=1,
    )
    _write(
        world,
        demotion_pointer(served, {"served": demotion}, still_restored=(), written_at=NOW),
    )

    loaded, statuses = promotion_status(world.settings, ship=world.ship)

    status = statuses[MINING]
    assert status.demotion is not None and status.demotion.verdict == "FAIL"
    assert status.served.skip_code == "rrf_only" and status.served.fresh_status is None
    lines = "\n".join(status_lines(statuses))
    assert "rrf_only" in lines and "demoted to RRF" in lines and RRF_ONLY_REASON in lines
    assert loaded.profiles[MINING].served.model is None


# ------------------------------------------------------------------------ commands
def _request(version: str, eval_set: str, *, negative: bool = False) -> PromoteRequest:
    return PromoteRequest(MINING, version, eval_set, 10_000, negative)


@pytest.mark.parametrize("negative", [False, True])
def test_promote_run_refuses_mining_and_writes_nothing(world: GateWorld, negative: bool) -> None:
    world.bootstrap("weak", profile=MINING)
    eval_set = world.register(1)
    version = world.candidate("strong", profile=MINING)
    before = _files(world)

    with pytest.raises(PromotionUsageError, match="RRF only"):
        run_promotion(
            world.settings,
            _request(version, eval_set, negative=negative),
            dependencies=world.deps(),
        )

    assert _files(world) == before  # no ledger entry, no pointer, no report
    assert world.evaluator.calls == []


def test_promote_run_with_an_explicit_empty_set_keeps_the_old_rule(world: GateWorld) -> None:
    world.bootstrap("weak", profile=MINING)
    eval_set = world.register(1)
    out = world.promote(world.candidate("strong", profile=MINING), eval_set, profile=MINING)
    assert out.kind == "completed" and out.candidate_decision == "promote", out.reasons


def test_share_refuses_mining_and_writes_nothing(world: GateWorld) -> None:
    world.bootstrap("weak", profile=MINING)
    before = _files(world)
    with pytest.raises(PromotionUsageError, match="RRF only"):
        set_share(world.settings, MINING, 5_000, ship=world.ship, config=world.config)
    assert _files(world) == before


@pytest.mark.parametrize("restore_demoted", [False, True])
def test_a_rollback_that_could_restore_a_model_is_refused_for_mining(
    world: GateWorld, restore_demoted: bool
) -> None:
    old = _evidence_block(world, seed=1)
    first = build_pointer(MINING, "bootstrap", served=old)
    _write(world, first)
    new = _evidence_block(world, seed=2)
    _write(
        world,
        promotion_pointer(
            MINING, first, new, share_bp=10_000, control=None, replaced=(), written_at=NOW
        ),
    )
    before = _files(world)

    with pytest.raises(PromotionUsageError, match="RRF only"):
        rollback(
            world.settings,
            MINING,
            restore_demoted=restore_demoted,
            config=world.config,
        )

    assert _files(world) == before
    # the same rollback of a profile that keeps its models is untouched by the scope
    assert rollback(world.settings, MINING, restore_demoted=restore_demoted, config=world.config,
                    rrf_only=frozenset()).changed == (MINING,)  # fmt: skip


def test_rollback_to_rrf_is_still_allowed_for_mining(world: GateWorld) -> None:
    world.bootstrap("weak", profile=MINING)
    out = rollback(world.settings, MINING, to_rrf=True, config=world.config)
    assert out.changed == (MINING,) and out.recorded
    assert world.pointer(MINING).version is None
    assert "rollback" in world.kinds()


def test_replay_and_status_are_unchanged_for_mining(world: GateWorld) -> None:
    world.bootstrap("weak", profile=MINING)
    eval_set = world.register(1)
    out = world.promote(world.candidate("strong", profile=MINING), eval_set, profile=MINING)
    assert out.candidate_decision == "promote"

    replay = replay_run(world.settings, str(out.run_id), dependencies=world.deps())

    assert replay.digest_match is True, replay.reasons
    _, statuses = promotion_status(world.settings, ship=world.ship)
    assert statuses[MINING].served.skip_code == "rrf_only"


def test_init_skips_mining_with_a_notice(world: GateWorld) -> None:
    ship, exported = _evidence(world)
    assert MINING in exported

    outcome = init_pointers(world.settings, ship=ship, config=world.config)

    assert outcome.changed == (ANOMALY,) and outcome.recorded
    assert any("training_data_mining: skipped" in n and "ADR-0019" in n for n in outcome.notices), (
        outcome.notices
    )
    assert not world.paths.pointer(MINING).exists() and not world.paths.pointer(SCENE).exists()
    assert world.kinds() == ["bootstrap"]
