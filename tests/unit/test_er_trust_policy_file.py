"""The committed ER trust policy ``configs/pipeline/er/trust_policy.yaml`` (ADR-0023 P7-A9).

The file is generated from ``report.json`` counts (A-6) and is *proposed* until the user accepts
the P7-A9 addendum. These tests pin what the file may and may not say:

* it validates as a :class:`TrustPolicy` and every Wilson bound and allowed use is re-derived from
  ``n`` and ``successes`` (not read back from the file);
* the grants are exactly the pinned list, with the tier counts of the addendum;
* nothing is more permissive than the mechanical tier, or than the evaluator's proposal, of
  ``data/reports/p7/calibration/trust_proposal.csv`` (skipped when ``data/`` is absent: it is
  git-ignored, so a fresh checkout has no calibration reports);
* the identity pin (model, partition, report digest) matches the stored report when present.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Final, cast

import pytest
import yaml

from robosearch.schemas.er import (
    TRUST_CAPABILITIES,
    TrustPolicy,
    TrustThresholds,
    TrustUse,
    default_trust_tier,
    trust_tier,
    wilson_lower,
)

REPO: Final = Path(__file__).resolve().parents[2]
POLICY_PATH: Final = REPO / "configs" / "pipeline" / "er" / "trust_policy.yaml"
PARTITION_ID: Final = "gemini-robotics-er-2-preview__erb-v1__acd6c44b"
REPORT_DIGEST: Final = "b150bc299f6260849eb4cbd7309b532c7dd0dbd438480c0c68e135f008a4baf6"
OPTIONS_SHA256: Final = "acd6c44bbac80c3a407de8b130af0aabfc61962b6a2ec2d3a292a16490d17663"
REPORT_PATH: Final = REPO / "data" / "reports" / "p7" / "er-bench" / PARTITION_ID / "report.json"
PROPOSAL_CSV: Final = REPO / "data" / "reports" / "p7" / "calibration" / "trust_proposal.csv"

# (capability, dimension, value) -> best use: the complete list of grants of the policy (A-52).
EXPECTED_GRANTS: Final[dict[tuple[str, str, str], TrustUse]] = {
    ("point_named", "scenario", "lift_and_hold_with_disturbance"): TrustUse.soft_boost,
    ("point_named", "scenario", "pick_and_place"): TrustUse.pseudo_label,
    ("point_named", "scenario", "push_slide"): TrustUse.soft_boost,
    ("point_named", "scenario", "shelf_place"): TrustUse.pseudo_label,
    ("point_named", "shape", "capsule"): TrustUse.pseudo_label,
    ("point_named", "shape", "cylinder"): TrustUse.soft_boost,
    ("point_named", "shape", "ellipsoid"): TrustUse.soft_boost,
    ("point_named", "shape", "sphere"): TrustUse.soft_boost,
    ("point_named", "robot", "franka_panda"): TrustUse.soft_boost,
    ("point_named", "robot", "ur5e_2f85"): TrustUse.soft_boost,
    ("point_all", "scenario", "push_slide"): TrustUse.soft_boost,
    ("point_all", "shape", "box"): TrustUse.soft_boost,
}
# Cells the mechanical rule would grant that the policy withholds (A-51 R3, R6): absent, not listed.
WITHHELD_CELLS: Final = (("point_all", "robot", "ur5e_2f85"), ("point_all", "shape", "sphere"))
GRANTING_DIMENSIONS: Final = frozenset({"scenario", "shape", "robot"})  # rule R4


def _best(uses: tuple[TrustUse, ...]) -> TrustUse:
    return max(uses, key=lambda use: use.rank)


@pytest.fixture(scope="module")
def raw_policy() -> dict[str, Any]:
    loaded = cast("object", yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8")))  # pyright: ignore[reportUnknownMemberType]
    assert isinstance(loaded, dict)
    return cast("dict[str, Any]", loaded)


@pytest.fixture(scope="module")
def policy(raw_policy: dict[str, Any]) -> TrustPolicy:
    return TrustPolicy.model_validate(raw_policy)


def _effective(
    policy: TrustPolicy, capability: str, dimension: str, value: str
) -> tuple[TrustUse, ...]:
    if dimension == "default":
        return policy.uses_for(capability)
    return policy.uses_for(capability, dimension=dimension, value=value)


def test_trust_policy_file_validates_and_pins_identity(policy: TrustPolicy) -> None:
    assert policy.version >= 1
    assert policy.model == "gemini-robotics-er-2-preview"
    assert policy.partitions == (PARTITION_ID,)
    assert policy.thresholds == TrustThresholds()  # D-9 values, unchanged
    assert set(policy.capabilities) == {"point_named", "point_all"}
    assert set(policy.capabilities) <= set(TRUST_CAPABILITIES)


def test_trust_policy_file_values_are_recomputed_from_counts(policy: TrustPolicy) -> None:
    thr = policy.thresholds
    for name, cap in policy.capabilities.items():
        for s in cap.strata:
            assert s.dimension in GRANTING_DIMENSIONS, (name, s.dimension)
            assert s.n >= 1
            assert abs(s.wilson_lower - wilson_lower(s.successes, s.n)) <= 5e-5
            expected = trust_tier(wilson_lower(s.successes, s.n), s.n, thr)
            assert set(s.allowed_uses) == set(expected.allowed_uses())
        d = cap.default
        assert abs(d.wilson_lower - wilson_lower(d.successes, d.n)) <= 5e-5
        tier = default_trust_tier(d.n, d.successes, cap.strata, thr)
        assert set(d.allowed_uses) == set(tier.allowed_uses())
        # No capability earns a stratum-agnostic grant (A-54).
        assert d.allowed_uses == (TrustUse.audit_only,)


def test_trust_policy_file_grants_are_the_pinned_list(policy: TrustPolicy) -> None:
    granted: dict[tuple[str, str, str], TrustUse] = {}
    for name, cap in policy.capabilities.items():
        for s in cap.strata:
            best = _best(s.allowed_uses)
            if best is not TrustUse.audit_only:
                granted[(name, s.dimension, s.value)] = best
    assert granted == EXPECTED_GRANTS
    counts = Counter(granted.values())
    assert counts == Counter({TrustUse.soft_boost: 9, TrustUse.pseudo_label: 3})
    assert TrustUse.hard_filter not in counts  # R3: no hard filter anywhere


def test_trust_policy_withheld_and_unlisted_cells_are_audit_only(policy: TrustPolicy) -> None:
    audit = (TrustUse.audit_only,)
    for capability, dimension, value in WITHHELD_CELLS:
        listed = {(s.dimension, s.value) for s in policy.capabilities[capability].strata}
        assert (dimension, value) not in listed
        assert policy.uses_for(capability, dimension=dimension, value=value) == audit
    # An unlisted capability, a non-granting dimension, an unknown value and the default row.
    assert policy.uses_for("outcome_binary") == audit
    assert policy.uses_for("progress", dimension="scenario", value="stack") == audit
    assert policy.uses_for("media_parse.shape") == audit
    assert policy.uses_for("point_named", dimension="material", value="metal") == audit
    assert policy.uses_for("point_named", dimension="outcome", value="success") == audit
    assert policy.uses_for("point_named", dimension="scenario", value="no_such_scenario") == audit
    assert policy.uses_for("point_named") == audit
    assert not policy.allows(
        TrustUse.hard_filter, "point_all", dimension="robot", value="ur5e_2f85"
    )
    with pytest.raises(ValueError, match="unknown capability"):
        policy.uses_for("not_a_capability")


def test_trust_policy_fail_closed_default_is_not_more_permissive() -> None:
    closed = TrustPolicy.fail_closed()
    assert closed.uses_for("point_named", dimension="robot", value="ur5e_2f85") == (
        TrustUse.audit_only,
    )


def test_trust_policy_is_not_more_permissive_than_the_calibration_proposal(
    policy: TrustPolicy,
) -> None:
    if not PROPOSAL_CSV.is_file():
        pytest.skip("data/reports/p7/calibration/trust_proposal.csv is absent (git-ignored data/)")
    with PROPOSAL_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 412
    mechanical = Counter(r["tier_report"] for r in rows)
    assert mechanical == Counter(
        {"audit_only": 387, "soft_boost": 19, "pseudo_label": 5, "hard_filter": 1}
    )
    effective: Counter[str] = Counter()
    for r in rows:
        cap, dim, value = r["capability"], r["dimension"], r["value"]
        best = _best(_effective(policy, cap, dim, value))
        effective[best.value] += 1
        assert best.rank <= TrustUse(r["tier_report"]).rank, (cap, dim, value, "mechanical")
        assert best.rank <= TrustUse(r["tier_proposed"]).rank, (cap, dim, value, "proposal")
    assert effective == Counter({"audit_only": 400, "soft_boost": 9, "pseudo_label": 3})
    # Every listed cell carries the counts of the proposal table (same report).
    by_key = {(r["capability"], r["dimension"], r["value"]): r for r in rows}
    for name, cap in policy.capabilities.items():
        for s in cap.strata:
            row = by_key[(name, s.dimension, s.value)]
            assert (s.n, s.successes) == (int(row["n"]), int(row["successes"]))
        row = by_key[(name, "default", "")]
        assert (cap.default.n, cap.default.successes) == (int(row["n"]), int(row["successes"]))


def test_trust_policy_matches_the_stored_report_identity(policy: TrustPolicy) -> None:
    if not REPORT_PATH.is_file():
        pytest.skip("the stored ER-Sim-Bench report is absent (git-ignored data/)")
    raw = REPORT_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == REPORT_DIGEST
    report = cast("dict[str, Any]", json.loads(raw))
    part = cast("dict[str, Any]", report["partition"])
    assert part["partition_id"] == PARTITION_ID == policy.partitions[0]
    assert part["model"] == policy.model
    assert part["prompt_version"] == "erb-v1"
    assert part["options_sha256"] == OPTIONS_SHA256
    assert PARTITION_ID.endswith(OPTIONS_SHA256[:8])
    cells = cast("dict[str, Any]", report["trust"]["capabilities"])
    for name, cap in policy.capabilities.items():
        assert cap.metric == cells[name]["metric"]
        measured = cells[name]
        assert (cap.default.n, cap.default.successes) == (
            measured["default"]["n"],
            measured["default"]["successes"],
        )
        by_cell = {(s["dimension"], s["value"]): s for s in measured["strata"]}
        for s in cap.strata:
            m = by_cell[(s.dimension, s.value)]
            assert (s.n, s.successes) == (m["n"], m["successes"])
