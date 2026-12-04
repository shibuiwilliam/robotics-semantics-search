"""``resolve_models`` with a training exclusion (ADR-0019 D-7).

A full model's mask is its lineage's training exclusion, so "has a non-empty mask" no longer means
"is a masked twin": the lineage's variant decides. The twin's mask is that exclusion UNION the
leakage ablation mask. Models without a lineage (every older one) keep the old behaviour, which
``test_eval_models.py`` pins.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.ltr._eval.data import resolve_models
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._promotion.pointer import Evidence, build_pointer, promotion_lock, write_pointer

from .test_promotion_support import ANOMALY, GateWorld

pytestmark = pytest.mark.unit

R1 = ("has_robot_emb", "has_video_emb")


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def test_the_latest_full_model_with_an_exclusion_is_not_taken_for_a_twin(world: GateWorld) -> None:
    world.candidate("strong", exclusion=R1)
    got = resolve_models(
        [ANOMALY], world.paths.candidates, world.paths.candidates_masked, selection="latest"
    )[ANOMALY]
    assert got.model is not None and got.masked is not None
    assert frozenset(got.model.mask) == set(R1)
    assert frozenset(got.masked.mask) == set(R1) | ablation_feature_mask(ANOMALY)
    assert got.info["dataset_fingerprint"] == got.model.dataset_fingerprint


def test_a_root_holding_only_the_exclusion_model_has_no_twin(world: GateWorld) -> None:
    world.candidate("strong", exclusion=R1)
    got = resolve_models([ANOMALY], world.paths.candidates, None, selection="latest")[ANOMALY]
    assert got.model is not None and got.masked is None  # not "the same model twice"


def test_models_without_an_exclusion_are_unchanged(world: GateWorld) -> None:
    world.candidate("strong")
    got = resolve_models(
        [ANOMALY], world.paths.candidates, world.paths.candidates_masked, selection="latest"
    )[ANOMALY]
    assert got.model is not None and got.model.mask == ()
    assert got.masked is not None and frozenset(got.masked.mask) == ablation_feature_mask(ANOMALY)


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        # the twin lost the ablation mask: exclusion only
        ({"exclusion": R1, "twin_mask": ()}, "masked model of sensor_anomaly_debug"),
        # the twin has an extra masked feature
        (
            {
                "exclusion": R1,
                "twin_mask": (*sorted(ablation_feature_mask(ANOMALY)), "anomaly_score"),
            },
            "masked model of sensor_anomaly_debug",
        ),
        # the full model has a mask its lineage does not call an exclusion
        ({"exclusion": R1, "lineage": {"training_exclusion": []}}, "full model of"),
    ],
)
def test_masks_that_are_not_exclusion_and_ablation_are_refused(
    world: GateWorld, over: dict[str, object], needle: str
) -> None:
    world.candidate("strong", **over)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=needle):
        resolve_models(
            [ANOMALY], world.paths.candidates, world.paths.candidates_masked, selection="latest"
        )


def test_a_twin_whose_lineage_names_another_exclusion_is_refused(world: GateWorld) -> None:
    world.candidate("strong", exclusion=R1, twin_lineage={"training_exclusion": []})
    with pytest.raises(ValueError, match="another training exclusion"):
        resolve_models(
            [ANOMALY], world.paths.candidates, world.paths.candidates_masked, selection="latest"
        )


def test_the_served_selection_accepts_an_exclusion_model_and_its_twin(world: GateWorld) -> None:
    version = world.candidate("strong", exclusion=R1)
    block = world.block_of(
        ANOMALY,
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
    with promotion_lock(world.paths, timeout_sec=5) as lock:
        write_pointer(lock, build_pointer(ANOMALY, "bootstrap", served=block), expected_digest=None)

    got = resolve_models([ANOMALY], world.paths.models, None, selection="served", ship=world.ship)

    served = got[ANOMALY]
    assert served.model is not None and served.masked is not None
    assert frozenset(served.model.mask) == set(R1)
    assert frozenset(served.masked.mask) == set(R1) | ablation_feature_mask(ANOMALY)
