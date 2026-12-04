"""The committed trainer config at the gate (ADR-0019 D-7; RV-5 fix cycle 1).

* ``GateDependencies.committed_trainer`` supplies the COMMITTED ``trainer.yaml`` (default: the
  repository file); the planted world injects the config its fixture models were trained with;
* before ``look_start`` a candidate is rejected (no look used) unless BOTH its training exclusion
  and the trainer config hash of its lineage (``config_sha256s["ltr/trainer.yaml"]``) are the
  committed config's; a negative control of the same retrain is held to the same check;
* the detail text of condition Z quotes the interval bound the run was decided with, so a replay
  under a stricter ``promotion.yaml`` reproduces the stored digest.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._promotion.ledger import LookEndBody, RunRejectedBody
from robosearch.ltr._promotion.report import read_report
from robosearch.ltr._promotion.run import GateDependencies, replay_run
from robosearch.ltr._training.config import config_sha256, load_trainer_config
from robosearch.ltr.trainer import TrainerConfig

from .test_promotion_support import ANOMALY, GateWorld, trainer_config

pytestmark = pytest.mark.unit

R1 = ("has_robot_emb", "has_video_emb")
Z_NAMES = ("Z.shuffled.ndcg@10", "Z.shuffled.mrr", "Z.random.ndcg@10", "Z.random.mrr")


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _rejected_without_a_look(world: GateWorld, eval_set: str, out: Any, needle: str) -> None:
    assert out.kind == "rejected" and any(needle in r for r in out.reasons), out.reasons
    view = world.ledger()
    assert view.looks(eval_set, ANOMALY) == ()
    assert isinstance(view.records[-1].body, RunRejectedBody)  # recorded: no look was used


# ------------------------------------------------------------------ the dependency
def test_the_committed_trainer_config_is_a_dependency_that_defaults_to_the_file() -> None:
    field = next(f for f in fields(GateDependencies) if f.name == "committed_trainer")
    loader = field.default
    assert callable(loader)
    loaded = loader()
    assert isinstance(loaded, TrainerConfig)
    assert config_sha256(loaded) == config_sha256(load_trainer_config())


def test_the_planted_world_commits_the_config_its_fixtures_were_trained_with(
    world: GateWorld,
) -> None:
    assert config_sha256(world.deps().committed_trainer()) == config_sha256(trainer_config())


# ------------------------------------------------------------------ the hash check
def test_a_candidate_of_another_trainer_config_is_rejected_before_the_look(
    world: GateWorld,
) -> None:
    """Same (empty) exclusion, another trainer config: the exclusion check alone would pass."""
    world.bootstrap("weak")
    eval_set = world.register(1)
    world.trainer = trainer_config().model_copy(update={"seed": 6})
    assert world.trainer.exclusion_for(ANOMALY) == ()

    out = world.promote(world.candidate("strong"), eval_set)

    _rejected_without_a_look(world, eval_set, out, "trainer config hash")
    assert world.evaluator.calls == []


def test_the_hash_is_checked_also_when_the_exclusion_matches(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    world.trainer = trainer_config(ANOMALY, R1).model_copy(update={"seed": 6})

    out = world.promote(world.candidate("strong", exclusion=R1), eval_set)

    _rejected_without_a_look(world, eval_set, out, "trainer config hash")
    assert not any("training exclusion" in r for r in out.reasons), out.reasons


def test_an_unreadable_committed_trainer_config_rejects_the_run(world: GateWorld) -> None:
    from robosearch.ltr._training.config import TrainerConfigError

    world.bootstrap("weak")
    eval_set = world.register(1)

    def broken() -> Any:
        raise TrainerConfigError("trainer.yaml is invalid")

    out = world.promote(world.candidate("strong"), eval_set, committed_trainer=broken)

    _rejected_without_a_look(world, eval_set, out, "committed trainer.yaml cannot be read")


def test_a_negative_control_of_another_trainer_config_is_rejected(world: GateWorld) -> None:
    world.bootstrap("bad")
    eval_set = world.register(1)
    first = world.promote(world.candidate("weak"), eval_set)
    assert first.candidate_decision == "promote", first.reasons
    control = world.candidate("strong", negative=True, seed=5)
    n_calls = len(world.evaluator.calls)
    world.trainer = trainer_config().model_copy(update={"seed": 6})

    out = world.promote(control, eval_set, negative=True)

    assert out.kind == "rejected", out.reasons
    assert any("trainer config hash" in r for r in out.reasons), out.reasons
    assert len(world.evaluator.calls) == n_calls  # nothing was evaluated
    assert isinstance(world.ledger().records[-1].body, RunRejectedBody)


def test_a_candidate_of_the_committed_config_reaches_condition_z(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)

    out = world.promote(world.candidate("strong"), eval_set)

    assert (out.candidate_decision, out.action) == ("promote", "promotion"), out.reasons
    assert set(Z_NAMES) <= {cid for cid, ok, _ in out.conditions if ok}


# ------------------------------------------------------------ the Z detail on replay
def test_a_replay_under_a_raised_interval_bound_reproduces_the_stored_digest(
    world: GateWorld,
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    out = world.promote(world.candidate("strong"), eval_set)
    assert out.candidate_decision == "promote", out.reasons
    end = world.ledger().end_of_run(str(out.run_id))
    assert isinstance(end, LookEndBody)
    report = read_report(world.paths.run_dir(str(out.run_id)), end.report_sha256)
    stored = {c["id"]: c["detail"] for c in report["conditions"]}
    assert all("need > 0.0" in stored[name] for name in Z_NAMES), stored
    raised = world.config.null_models.model_copy(update={"ci_lower_bound_gt": 5.0})
    world.config = world.config.model_copy(update={"null_models": raised})  # not the stored rule

    replay = replay_run(world.settings, str(out.run_id), dependencies=world.deps())

    assert replay.digest_match is True, replay.reasons
    details = {cid: detail for cid, _, detail in replay.conditions}
    assert all(details[name] == stored[name] for name in Z_NAMES)
