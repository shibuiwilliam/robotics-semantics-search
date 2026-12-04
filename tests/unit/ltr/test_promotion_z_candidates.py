"""Candidate artifact rules of ADR-0019 D-7 and D-3 at the gate.

* a full model's mask is its lineage's training exclusion, a twin's is that exclusion UNION the
  leakage ablation mask, and both lineages name the same exclusion;
* a look rejects a candidate whose exclusion differs from the COMMITTED ``trainer.yaml``;
* a candidate without a verified null ensemble is rejected BEFORE ``look_start`` (no look is
  used, the rejection is recorded, nothing is evaluated), a negative control needs none.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._promotion.artifacts import (
    check_committed_exclusion,
    expected_twin_mask,
    load_candidate,
)
from robosearch.ltr._promotion.errors import CandidateError
from robosearch.ltr._promotion.ledger import RunRejectedBody

from .test_promotion_support import ANOMALY, GateWorld, trainer_config

pytestmark = pytest.mark.unit

R1 = ("has_robot_emb", "has_video_emb")  # ADR-0019 D-7 candidate R1


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _commit_exclusion(world: GateWorld, exclusion: tuple[str, ...]) -> None:
    """The committed ``trainer.yaml`` of this world carries ``exclusion`` for the anomaly profile
    (injected through ``GateDependencies.committed_trainer``; the planted config otherwise)."""
    world.trainer = trainer_config(ANOMALY, exclusion)


def _rejected_without_a_look(world: GateWorld, eval_set: str, out: Any, needle: str) -> None:
    assert out.kind == "rejected" and any(needle in r for r in out.reasons), out.reasons
    view = world.ledger()
    assert view.looks(eval_set, ANOMALY) == () and world.evaluator.calls == []
    assert isinstance(view.records[-1].body, RunRejectedBody)  # recorded: no look was used


# -------------------------------------------------------------------------- the masks
def test_an_exclusion_candidate_loads_with_exclusion_masks(world: GateWorld) -> None:
    version = world.candidate("strong", exclusion=R1)

    candidate = load_candidate(world.paths, ANOMALY, version)

    assert frozenset(candidate.full.manifest.mask) == set(R1)
    assert candidate.lineage.training_exclusion == R1
    assert candidate.masked is not None
    assert frozenset(candidate.masked.manifest.mask) == expected_twin_mask(ANOMALY, R1)
    assert frozenset(candidate.masked.manifest.mask) == set(R1) | ablation_feature_mask(ANOMALY)


def test_a_candidate_without_an_exclusion_still_has_an_empty_full_mask(world: GateWorld) -> None:
    candidate = load_candidate(world.paths, ANOMALY, world.candidate("strong"))
    assert candidate.full.manifest.mask == () and candidate.lineage.training_exclusion == ()
    assert candidate.masked is not None
    assert frozenset(candidate.masked.manifest.mask) == ablation_feature_mask(ANOMALY)


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"lineage": {"training_exclusion": ["has_video_emb"]}}, "not a full model"),  # no mask
        ({"exclusion": R1, "lineage": {"training_exclusion": []}}, "not a full model"),
        ({"exclusion": R1, "lineage": {"training_exclusion": ["has_video_emb"]}}, "full model"),
    ],
)
def test_a_full_mask_that_is_not_the_lineage_exclusion_is_refused(
    world: GateWorld, over: dict[str, Any], needle: str
) -> None:
    version = world.candidate("strong", **over)
    with pytest.raises(CandidateError, match=needle):
        load_candidate(world.paths, ANOMALY, version)


@pytest.mark.parametrize(
    "twin_mask",
    [
        pytest.param((), id="exclusion-only-twin"),  # lost the leakage ablation mask
        pytest.param(tuple(sorted(ablation_feature_mask(ANOMALY) | {"anomaly_score"})), id="extra"),
    ],
)
def test_a_twin_whose_mask_is_not_exclusion_union_ablation_is_refused(
    world: GateWorld, twin_mask: tuple[str, ...]
) -> None:
    version = world.candidate("strong", exclusion=R1, twin_mask=twin_mask)
    with pytest.raises(CandidateError, match="masked twin"):
        load_candidate(world.paths, ANOMALY, version)


def test_a_twin_of_another_exclusion_is_refused(world: GateWorld) -> None:
    """The twin's lineage names the same exclusion as the full model's, or it is no ablation of it
    (the seal is valid: only the recorded exclusion differs)."""
    version = world.candidate("strong", exclusion=R1, twin_lineage={"training_exclusion": []})
    with pytest.raises(CandidateError, match="masked twin"):
        load_candidate(world.paths, ANOMALY, version)


# ---------------------------------------------------- the committed trainer.yaml
def test_the_exclusion_must_equal_the_committed_trainer_yaml(world: GateWorld) -> None:
    candidate = load_candidate(world.paths, ANOMALY, world.candidate("strong", exclusion=R1))
    check_committed_exclusion(candidate, R1)
    check_committed_exclusion(candidate, reversed(R1))  # order does not matter
    for committed in ((), ("has_video_emb",), (*R1, "anomaly_score")):
        with pytest.raises(CandidateError, match=r"committed trainer\.yaml"):
            check_committed_exclusion(candidate, committed)


def test_a_look_rejects_an_exclusion_that_differs_from_the_committed_file(
    world: GateWorld,
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong", exclusion=R1)  # the committed file has none

    out = world.promote(candidate, eval_set)

    _rejected_without_a_look(world, eval_set, out, "committed trainer.yaml")


def test_a_candidate_trained_without_the_committed_exclusion_is_rejected(
    world: GateWorld,
) -> None:
    _commit_exclusion(world, R1)
    world.bootstrap("weak")
    eval_set = world.register(1)

    out = world.promote(world.candidate("strong"), eval_set)  # trained with no exclusion

    _rejected_without_a_look(world, eval_set, out, "committed trainer.yaml")


def test_a_candidate_with_the_committed_exclusion_runs_and_tags_it(
    world: GateWorld,
) -> None:
    _commit_exclusion(world, R1)
    world.bootstrap("weak")
    eval_set = world.register(1)
    out = world.promote(world.candidate("strong", exclusion=R1), eval_set)

    assert (out.candidate_decision, out.action) == ("promote", "promotion"), out.reasons
    assert world.tagger.exclusions and world.tagger.exclusions[0] == R1  # MLflow lookup mask
    request = world.evaluator.calls[-1]
    assert frozenset(request.models["candidate"].mask) == set(R1)
    assert frozenset(request.models["candidate_masked"].mask) == (
        set(R1) | ablation_feature_mask(ANOMALY)
    )
    assert all(frozenset(m.mask) == set(R1) for n, m in request.models.items() if "null_s" in n)
    served = world.pointer()
    assert served.version is not None  # the pointer names it; it verifies and is served
    from robosearch.ltr._promotion.resolve import resolve_serving

    arm = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY].served
    assert arm.model is not None and arm.version == served.version


# ------------------------------------------------------- the ensemble is required
def _no_ensemble(world: GateWorld, version: str) -> str:
    return world.candidate("strong", nulls=False)


def _ensemble_removed(world: GateWorld, version: str) -> str:
    shutil.rmtree(world.paths.candidates_null / ANOMALY.value / version)
    return version


def _nulls_json_altered(world: GateWorld, version: str) -> str:
    path = world.paths.candidates_null / ANOMALY.value / version / "nulls.json"
    path.write_bytes(path.read_bytes().replace(b'"alpha"', b'"alpha_"'))
    return version


def _training_set_removed(world: GateWorld, version: str) -> str:
    (world.paths.candidates_null / ANOMALY.value / version / "training_set.parquet").unlink()
    return version


def _another_candidates_ensemble(world: GateWorld, version: str) -> str:
    """A candidate whose lineage names the ensemble of ANOTHER candidate of the same kind."""
    other = world.candidate("strong", seed=3)
    target = world.paths.candidates_null / ANOMALY.value / version
    shutil.rmtree(target)
    shutil.copytree(world.paths.candidates_null / ANOMALY.value / other, target)
    return version


@pytest.mark.parametrize(
    ("damage", "needle"),
    [
        (_no_ensemble, "no null ensemble"),
        (_ensemble_removed, "directory is missing"),
        (_nulls_json_altered, "altered"),
        (_training_set_removed, "member|training set"),
        (_another_candidates_ensemble, "altered|another candidate|differs"),
    ],
)
def test_a_candidate_without_a_verified_ensemble_is_rejected_before_the_look(
    world: GateWorld, damage: Callable[[GateWorld, str], str], needle: str
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    version = damage(world, world.candidate("strong"))

    out = world.promote(version, eval_set)

    assert out.kind == "rejected" and any("ensemble" in r for r in out.reasons), out.reasons
    assert any(__import__("re").search(needle, r) for r in out.reasons), out.reasons
    _rejected_without_a_look(world, eval_set, out, "ensemble")


def test_the_budget_is_not_spent_by_a_rejected_ensemble(world: GateWorld) -> None:
    """The rejection uses no look: the same set still accepts a good candidate afterwards."""
    world.bootstrap("weak")
    eval_set = world.register(1)
    bad = world.promote(world.candidate("strong", nulls=False), eval_set)
    assert bad.kind == "rejected"
    good = world.promote(world.candidate("strong", seed=2), eval_set)
    assert good.look_no == 1 and good.candidate_decision == "promote", good.reasons
