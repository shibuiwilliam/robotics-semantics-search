"""Tier 1 label rules: scalar spec, vectorised implementation, edge cases, leak guards."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import robosearch.ltr._labels.queries as queries_mod
import robosearch.ltr._labels.tier1_config as config_mod
import robosearch.ltr._labels.tier1_qrels as qrels_mod
import robosearch.ltr._labels.tier1_rules as rules_mod
import robosearch.ltr._labels.tier1_splits as splits_mod
import robosearch.ltr._labels.tier1_table as table_mod
from robosearch.ltr._labels.queries import (
    LabeledQuery,
    QueryIntent,
    generate_queries,
)
from robosearch.ltr._labels.tier1_config import Tier1Config, load_tier1_config
from robosearch.ltr._labels.tier1_rules import (
    RULE_SIGNALS,
    is_subsequence,
    label,
    label_vector,
    levenshtein,
)
from robosearch.ltr._labels.tier1_table import SegmentFacts
from robosearch.schemas.ltr import FEATURE_SPEC, RankingProfile
from tests.unit.ltr.test_labeler_tier1_corpus import make_table, ulid

P = RankingProfile
CFG: Tier1Config = load_tier1_config()
SEED_EP = "01000000000000000000000001"
OTHER_EP = "01000000000000000000000002"


def facts(**kw: Any) -> SegmentFacts:
    base: dict[str, Any] = {
        "episode_id": OTHER_EP,
        "robot_model": "franka_panda",
        "task_type": "pick_and_place",
        "ctrl_mode": "position",
        "object_mass_kg": 0.5,
        "surface_friction": 0.8,
        "failure_mode": "none",
        "task_success": True,
        "physics_stability_score": 1.0,
        "object_shape": "cylinder",
        "phase": "GRASP_LIFT",
        "event_tokens": (),
    }
    base.update(kw)
    return SegmentFacts(**base)


def mkq(profile: RankingProfile, **intent: Any) -> LabeledQuery:
    return LabeledQuery.build(
        profile=profile,
        kind="test",
        intent=QueryIntent(**intent),
        seed_episode_id=SEED_EP,
        seed_segment_id=f"{SEED_EP}:event_phase:000",
        split="train",
        fold=0,
        ordinal=0,
    )


# --------------------------------------------------------------------------- helper functions
def test_levenshtein_and_subsequence() -> None:
    assert levenshtein(("a", "b"), ("a", "b")) == 0
    assert levenshtein((), ("a", "b")) == 2
    assert levenshtein(("a", "b", "c"), ("a", "c")) == 1
    assert levenshtein(("a", "b"), ("b", "a")) == 2
    assert is_subsequence(("a", "c"), ("a", "b", "c"))
    assert not is_subsequence(("c", "a"), ("a", "b", "c"))
    assert is_subsequence((), ("a",))
    assert not is_subsequence(("a",), ())


# ---------------------------------------------------------------------------- scene_discovery
class TestSceneRule:
    def q(self, **kw: Any) -> LabeledQuery:
        base: dict[str, Any] = {"failure_mode": "slip"}
        base.update(kw)
        return mkq(P.scene_discovery, **base)

    def test_outcome_mismatch_is_zero(self) -> None:
        assert label(self.q(), facts(failure_mode="drop", task_success=False), CFG) == 0

    def test_missing_outcome_is_zero(self) -> None:
        assert label(self.q(), facts(failure_mode=None, task_success=None), CFG) == 0

    def test_scene_mismatch_is_one(self) -> None:
        f = facts(failure_mode="slip", task_success=False, robot_model="ur5e_2f85")
        assert label(self.q(robot_model="franka_panda"), f, CFG) == 1
        f2 = facts(failure_mode="slip", task_success=False, object_shape="box")
        assert label(self.q(object_shape="cylinder"), f2, CFG) == 1

    def test_unmentioned_scene_facts_do_not_restrict(self) -> None:
        f = facts(failure_mode="slip", task_success=False, robot_model="ur5e_2f85")
        assert label(self.q(), f, CFG) == 2

    def test_alignment_ladder(self) -> None:
        f = facts(
            failure_mode="slip",
            task_success=False,
            phase="CONTACT",
            event_tokens=("CONTACT_START", "TANGENTIAL_SLIP"),
        )
        q_both = self.q(phase_label="CONTACT", event_tokens=("CONTACT_START", "TANGENTIAL_SLIP"))
        assert label(q_both, f, CFG) == 4
        q_phase_only_ok = self.q(phase_label="CONTACT")
        assert label(q_phase_only_ok, f, CFG) == 4
        q_half = self.q(phase_label="APPROACH", event_tokens=("TANGENTIAL_SLIP",))
        assert label(q_half, f, CFG) == 3
        q_none = self.q(phase_label="APPROACH", event_tokens=("OBJECT_DROP",))
        assert label(q_none, f, CFG) == 2

    def test_events_need_order(self) -> None:
        f = facts(
            failure_mode="slip",
            task_success=False,
            event_tokens=("GRASP_ACQUIRED", "TANGENTIAL_SLIP"),
        )
        assert label(self.q(event_tokens=("GRASP_ACQUIRED", "TANGENTIAL_SLIP")), f, CFG) == 4
        assert label(self.q(event_tokens=("TANGENTIAL_SLIP", "GRASP_ACQUIRED")), f, CFG) == 2

    def test_no_events_segment(self) -> None:
        f = facts(failure_mode="slip", task_success=False, phase=None, event_tokens=())
        assert label(self.q(event_tokens=("TANGENTIAL_SLIP",)), f, CFG) == 2

    def test_seed_episode_excluded(self) -> None:
        f = facts(episode_id=SEED_EP, failure_mode="slip", task_success=False)
        assert label(self.q(), f, CFG) == 0


# --------------------------------------------------------------------------- sensor_anomaly
class TestAnomalyRule:
    def q(self, tokens: tuple[str, ...], fm: str | None = "slip") -> LabeledQuery:
        return mkq(P.sensor_anomaly_debug, failure_mode=fm, event_tokens=tokens)

    def f(self, tokens: tuple[str, ...], fm: str | None = "slip") -> SegmentFacts:
        return facts(failure_mode=fm, task_success=fm == "none", event_tokens=tokens)

    def test_bands(self) -> None:
        sig = ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "GRASP_LOSS", "OBJECT_DROP")
        q = self.q(sig)
        assert label(q, self.f(sig), CFG) == 4
        assert label(q, self.f(sig[:3]), CFG) == 3  # lev 1 / 4 -> s = 0.75
        assert label(q, self.f(sig[:2]), CFG) == 2  # lev 2 / 4 -> s = 0.5
        assert label(q, self.f(sig[:1]), CFG) == 1  # lev 3 / 4 -> s = 0.25
        assert label(q, self.f(("CONTACT_END",)), CFG) == 0  # lev 4 / 4 -> s = 0

    def test_failure_mode_is_a_gate(self) -> None:
        sig = ("TANGENTIAL_SLIP",)
        assert label(self.q(sig), self.f(sig, fm="drop"), CFG) == 0
        assert label(self.q(sig), self.f(sig, fm=None), CFG) == 0

    def test_empty_segment_sequence_is_zero(self) -> None:
        assert label(self.q(("TANGENTIAL_SLIP",)), self.f(()), CFG) == 0

    def test_empty_signature_is_zero(self) -> None:
        assert label(self.q(()), self.f(("TANGENTIAL_SLIP",)), CFG) == 0

    def test_band_edges_follow_config(self) -> None:
        cfg = CFG.model_copy(
            update={
                "rules": CFG.rules.model_copy(
                    update={
                        "sensor_anomaly_debug": CFG.rules.sensor_anomaly_debug.model_copy(
                            update={"grade2_min_sim": 0.2, "grade3_min_sim": 0.3}
                        )
                    }
                )
            }
        )
        sig = ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "GRASP_LOSS", "OBJECT_DROP")
        assert label(self.q(sig), self.f(sig[:1]), cfg) == 2  # s = 0.25 >= 0.2 but < 0.3
        assert label(self.q(sig), self.f(sig[:1]), CFG) == 1


# ------------------------------------------------------------------------- training_data_mining
class TestMiningRule:
    def q(self, **kw: Any) -> LabeledQuery:
        return mkq(P.training_data_mining, **kw)

    def test_corrupted_and_failed_are_zero(self) -> None:
        assert label(self.q(), facts(failure_mode="divergence", task_success=False), CFG) == 0
        assert label(self.q(), facts(physics_stability_score=0.5), CFG) == 0
        assert label(self.q(), facts(failure_mode="slip", task_success=False), CFG) == 0

    def test_missing_outcome_is_zero(self) -> None:
        assert label(self.q(), facts(task_success=None, failure_mode=None), CFG) == 0
        assert label(self.q(), facts(physics_stability_score=None), CFG) == 0

    def test_family_mismatch_is_one(self) -> None:
        assert label(self.q(robot_model="ur5e_2f85"), facts(), CFG) == 1

    def test_grade_by_phase(self) -> None:
        q = self.q(robot_model="franka_panda")
        assert label(q, facts(phase="GRASP_LIFT"), CFG) == 4
        assert label(q, facts(phase="MANIPULATE"), CFG) == 4
        assert label(q, facts(phase="CONTACT"), CFG) == 3
        assert label(q, facts(phase="RELEASE"), CFG) == 3
        assert label(q, facts(phase="APPROACH"), CFG) == 2
        assert label(q, facts(phase=None), CFG) == 2

    def test_stability_and_anomaly_caps(self) -> None:
        q = self.q()
        assert label(q, facts(phase="GRASP_LIFT", physics_stability_score=0.9), CFG) == 3
        assert label(q, facts(phase="GRASP_LIFT", event_tokens=("TANGENTIAL_SLIP",)), CFG) == 2
        assert label(q, facts(phase="GRASP_LIFT", event_tokens=("GRASP_ACQUIRED",)), CFG) == 4

    def test_stability_threshold_edges(self) -> None:
        q = self.q()
        assert label(q, facts(physics_stability_score=0.8), CFG) >= 2  # == threshold is not corrupt
        assert label(q, facts(physics_stability_score=0.7999), CFG) == 0


# ---------------------------------------------------------------------------- sim_config_match
class TestSimRule:
    def q(self, **kw: Any) -> LabeledQuery:
        base: dict[str, Any] = {"robot_model": "franka_panda", "object_mass_kg": 0.5}
        base.update(kw)
        return mkq(P.sim_config_match, **base)

    def test_categorical_gates(self) -> None:
        assert label(self.q(), facts(robot_model="ur5e_2f85", object_mass_kg=0.5), CFG) == 0
        assert label(self.q(task_type="pick_and_place"), facts(task_type="other"), CFG) == 0
        assert label(self.q(ctrl_mode="position"), facts(ctrl_mode="torque"), CFG) == 0
        assert label(self.q(), facts(robot_model=None), CFG) == 0

    def test_mass_bands(self) -> None:
        rng = 3.4011973816621555
        for dist, grade in ((0.0, 4), (0.049, 4), (0.09, 3), (0.19, 2), (0.34, 1), (0.36, 0)):
            m = 0.5 * float(np.exp(dist * rng))
            assert label(self.q(), facts(object_mass_kg=m), CFG) == grade, dist

    def test_friction_uses_absolute_distance_and_max_rule(self) -> None:
        q = self.q(surface_friction=0.8)
        assert label(q, facts(object_mass_kg=0.5, surface_friction=0.8), CFG) == 4
        # friction 0.12 off = 0.092 normalised -> grade 3 even though the mass is exact
        assert label(q, facts(object_mass_kg=0.5, surface_friction=0.92), CFG) == 3

    def test_missing_or_invalid_numeric_is_zero(self) -> None:
        assert label(self.q(), facts(object_mass_kg=None), CFG) == 0
        assert label(self.q(), facts(object_mass_kg=0.0), CFG) == 0
        assert label(self.q(), facts(object_mass_kg=float("nan")), CFG) == 0

    def test_outcome_is_not_read(self) -> None:
        a = label(self.q(), facts(failure_mode="drop", task_success=False), CFG)
        b = label(self.q(), facts(failure_mode=None, task_success=None), CFG)
        assert a == b == 4


# ------------------------------------------------------------- declared signals == read signals
class _Spy:
    def __init__(self, inner: SegmentFacts, log: set[str]) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_log", log)

    def __getattr__(self, name: str) -> object:
        self._log.add(name)  # type: ignore[attr-defined]
        return getattr(self._inner, name)  # type: ignore[attr-defined]


def test_rule_signals_declaration_is_exact() -> None:
    """The signals each profile's rule reads equal ``RULE_SIGNALS`` (so the leakage report is
    about what the rules really read, not about what the docs claim)."""
    table = make_table(30)
    qs = generate_queries(table, CFG, seed=11, per_profile={p: 25 for p in P})
    for profile in P:
        seen: set[str] = set()
        for q in (x for x in qs if x.profile is profile):
            for i in range(0, table.n_segments, 7):
                label(q, _Spy(table.facts(i), seen), CFG)  # type: ignore[arg-type]
        assert seen == set(RULE_SIGNALS[profile]), (profile, seen ^ set(RULE_SIGNALS[profile]))


# ------------------------------------------------------- vectorised == scalar (the spec)
def test_vectorised_labels_equal_scalar_spec() -> None:
    table = make_table(60, seed=3)
    qs = generate_queries(table, CFG, seed=5, per_profile={p: 30 for p in P})
    assert len(qs) == 120
    for q in qs:
        vec = label_vector(q, table, CFG)
        assert vec.dtype == np.int8 and vec.shape == (table.n_segments,)
        scalar = np.array([label(q, table.facts(i), CFG) for i in range(table.n_segments)])
        np.testing.assert_array_equal(vec, scalar)
    # the ladders are reachable on this corpus: zeros and graded positives both occur
    for p in P:
        grades = np.concatenate([label_vector(q, table, CFG) for q in qs if q.profile is p])
        assert grades.min() == 0 and grades.max() >= 2, p


def test_vector_and_scalar_agree_exactly_on_a_band_boundary() -> None:
    """With band4 = 0 a segment whose parameters equal the target has d == 0 == band4: the
    ``<=`` comparison (not ``<``) must hold in the vectorised path as well."""
    table = make_table(20)
    i = 5
    f = table.facts(i)
    cfg = CFG.model_copy(
        update={
            "rules": CFG.rules.model_copy(
                update={
                    "sim_config_match": CFG.rules.sim_config_match.model_copy(update={"band4": 0.0})
                }
            )
        }
    )
    q = LabeledQuery.build(
        profile=P.sim_config_match,
        kind="test",
        intent=QueryIntent(
            robot_model=f.robot_model,
            object_mass_kg=f.object_mass_kg,
            surface_friction=f.surface_friction,
        ),
        seed_episode_id=ulid(9999),  # not an episode of the table
        seed_segment_id=f"{ulid(9999)}:event_phase:000",
        split="train",
        fold=0,
        ordinal=0,
    )
    vec = label_vector(q, table, cfg)
    assert label(q, f, cfg) == 4 and int(vec[i]) == 4
    scalar = np.array([label(q, table.facts(k), cfg) for k in range(table.n_segments)])
    np.testing.assert_array_equal(vec, scalar)


def test_vector_unknown_vocabulary_never_matches_missing() -> None:
    """A query value that is not in the table vocabulary must not equal a missing (-1) code."""
    table = make_table(10)
    q = mkq(P.scene_discovery, failure_mode="martian")
    assert int(label_vector(q, table, CFG).max()) == 0
    q2 = mkq(P.sim_config_match, robot_model="martian", object_mass_kg=0.5)
    assert int(label_vector(q2, table, CFG).max()) == 0


# ------------------------------------------------------------------------------- source guards
RULE_MODULES = (rules_mod, queries_mod, table_mod, qrels_mod, splits_mod, config_mod)
FEATURE_NAMES = {f.name for f in FEATURE_SPEC}
# The ONE overlap between a ground-truth field and a feature name: the stability score is both an
# episode outcome (read by the training_data_mining rule) and the item-quality feature of the same
# name. It is the declared direct exposure of that profile (leakage report), not an accident.
ALLOWED_FEATURE_NAMED_FIELDS = {"physics_stability_score"}
FORBIDDEN_IMPORTS = (
    "robosearch.ltr.features",
    "robosearch.ltr._features",
    "robosearch.search",
    "robosearch.api",
)


def _source_tree(mod: Any) -> ast.Module:
    return ast.parse(Path(inspect.getsourcefile(mod) or "").read_text(encoding="utf-8"))


@pytest.mark.parametrize("mod", RULE_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_label_modules_do_not_import_features_or_search(mod: Any) -> None:
    for node in ast.walk(_source_tree(mod)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        for n in names:
            assert not n.startswith(FORBIDDEN_IMPORTS), f"{mod.__name__} imports {n}"
        if isinstance(node, ast.ImportFrom) and node.module == "robosearch.schemas.ltr":
            imported = {a.name for a in node.names}
            assert imported <= {"RankingProfile", "PARAM_TARGET_FEATURES"}, imported


@pytest.mark.parametrize("mod", RULE_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_label_modules_do_not_reference_feature_names(mod: Any) -> None:
    hits: set[str] = set()
    for node in ast.walk(_source_tree(mod)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            hits |= {w for w in node.value.replace(".", " ").split() if w in FEATURE_NAMES}
        elif isinstance(node, ast.Name | ast.Attribute | ast.arg | ast.keyword):
            ident = getattr(node, "id", None) or getattr(node, "attr", None)
            ident = ident or getattr(node, "arg", None)
            if isinstance(ident, str) and ident in FEATURE_NAMES:
                hits.add(ident)
    assert hits <= ALLOWED_FEATURE_NAMED_FIELDS, f"{mod.__name__} references features {hits}"


def test_rule_modules_read_no_document_feature_columns() -> None:
    """``doc_fields`` (the item-static columns kept for the leakage diagnostics) are never read
    by the rules or the query generator."""
    for mod in (rules_mod, queries_mod):
        src = inspect.getsource(mod)
        assert "doc_fields" not in src and "sensor_stats" not in src, mod.__name__


def test_signal_names_are_declared_facts_fields() -> None:
    declared = {f for fs in RULE_SIGNALS.values() for f in fs}
    assert declared <= set(SegmentFacts.__slots__)
    assert "rendered" not in declared  # unrendered segments are labelled like rendered ones


def test_unrendered_and_rendered_are_labelled_identically() -> None:
    """Facts have no video/render information, so labels cannot depend on it."""
    assert "rendered" not in SegmentFacts.__slots__
    assert not any("video" in s or "render" in s for s in SegmentFacts.__slots__)
