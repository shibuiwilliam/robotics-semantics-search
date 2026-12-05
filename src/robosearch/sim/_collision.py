"""The one definition of "unexpected collision" shared by outcomes and the contact summary.

Both :class:`robosearch.sim.controllers.outcomes.OutcomeMonitor` (``failure_mode == collision``)
and :class:`robosearch.sim.canonical.CanonicalRecorder` (``contact_summary`` column 7
``unexpected_collision_flag``) classify contacts through this module, so the label and the flag can
never disagree about *which* contacts count.

Geom classes (resolved once per scene by :func:`classify_geoms`):

* ``ARM``    - geoms of the robot kinematic tree that are neither hand nor finger (links, base);
* ``HAND``   - geoms of the ``hand_body`` subtree that are not fingers (palm, flange);
* ``FINGER`` - geoms of the subtrees of the bodies carrying ``descriptor.gripper_joints``;
* ``TARGET`` / ``OTHER_OBJECT`` - the manipulated object and the remaining listed objects; also
  ``OTHER_OBJECT``: the subtrees of the bodies named in ``other_object_bodies`` (the scenario
  environment parts ``bin``, ``shelf_board``, ``obstacle_<n>``, ``distractor_<n>``,
  ``stack_base_<n>``; ADR-0021 D-2), so arm, hand and finger contacts with them are unexpected
  while target contacts with them are not;
* ``TABLE`` / ``FLOOR`` - ``descriptor.table_geom`` / ``descriptor.floor_geom``.

Policy. A contact is *unexpected* when its pair is one of

* ``ARM`` or ``HAND`` against ``TARGET``, ``OTHER_OBJECT``, ``TABLE`` or ``FLOOR``;
* ``FINGER`` against ``TABLE``, ``FLOOR`` or ``OTHER_OBJECT`` (fingers may touch the target);
* ``ARM`` against ``ARM`` unless the two bodies are parent / child of each other (self-collision;
  MuJoCo drops parent/child pairs by default, an explicit ``<contact><pair>`` re-enables them and
  is tolerated here);
* ``FINGER`` against ``TARGET`` while the contact normal points mostly along world z
  (``|n_z| > top_normal_z``): a finger pressing the object from above, not pinching it.

An unexpected contact *counts* when its normal force exceeds ``CollisionPolicy.force_n``
(``collision_force_n`` of the controller config). The per-step quantity
:func:`unexpected_contact_force` returns that normal force for unexpected pairs and 0 otherwise.

The episode label adds duration / peak criteria on top: cumulative ``collision_duration_sec`` of
counting monitor samples (every ``monitor_period_sec``), or one sample above
``collision_peak_force_n``. :func:`collision_flags` turns the per-step maximum unexpected force of
a whole episode into the ``unexpected_collision_flag`` column with the *necessary* condition of
that label at physics-step resolution: a step is flagged when its force exceeds ``force_n`` and the
episode could have produced ``ceil(duration / period)`` counting monitor samples from its runs of
such steps, or has a step above the peak force.
Hence (i) an episode labelled ``collision`` always has the flag raised over its collision
interval (every counting monitor sample is a counting physics step, and the label's criteria imply
the gate), and (ii) isolated millisecond blips that can never become a label (too short to yield
enough monitor samples, below the peak force) are not flagged. The converse of (i) is not exact:
the gate is slightly weaker than the label (physics resolution vs. the sub-sampled monitor, and a
label may lose to an earlier slip / drop / timeout onset), so a flagged episode need not carry
the ``collision`` label.

Frames: contact normals in ``world`` axes; forces in N. Pure NumPy / numba plus MuJoCo model name
lookups at construction (``model`` is typed ``Any``); no mujoco import here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, Final, cast

import numba
import numpy as np
from numpy.typing import NDArray

from robosearch.sim.robot_descriptor import RobotDescriptor

__all__ = [
    "CLS_ARM",
    "CLS_FINGER",
    "CLS_FLOOR",
    "CLS_HAND",
    "CLS_OTHER",
    "CLS_OTHER_OBJECT",
    "CLS_TABLE",
    "CLS_TARGET",
    "DEFAULT_COLLISION_POLICY",
    "N_CLASSES",
    "CollisionPolicy",
    "GeomClassification",
    "classify_geoms",
    "collision_flags",
    "unexpected_contact_force",
    "unexpected_pair_table",
]

CLS_OTHER: Final[int] = 0
CLS_ARM: Final[int] = 1
CLS_HAND: Final[int] = 2
CLS_FINGER: Final[int] = 3
CLS_TARGET: Final[int] = 4
CLS_OTHER_OBJECT: Final[int] = 5
CLS_TABLE: Final[int] = 6
CLS_FLOOR: Final[int] = 7
N_CLASSES: Final[int] = 8

_njit = cast("Callable[..., Callable[..., Any]]", numba.njit)  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class CollisionPolicy:
    """Thresholds of the shared classifier (from ``OutcomeThresholds``)."""

    force_n: float  # an unexpected contact counts above this normal force
    top_normal_z: float  # |n_z| above this = a finger pressing the target from above
    duration_sec: float  # cumulative counting time that makes a collision label
    peak_force_n: float  # a single counting sample above this makes a collision label
    monitor_period_sec: float  # sub-sampling period of the label's observations

    @classmethod
    def from_thresholds(cls, thr: Any) -> CollisionPolicy:
        """Build from an ``OutcomeThresholds`` (duck-typed to keep this module config-free)."""
        return cls(
            force_n=float(thr.collision_force_n),
            top_normal_z=float(thr.top_contact_normal_z),
            duration_sec=float(thr.collision_duration_sec),
            peak_force_n=float(thr.collision_peak_force_n),
            monitor_period_sec=float(thr.monitor_period_sec),
        )


DEFAULT_COLLISION_POLICY: Final[CollisionPolicy] = CollisionPolicy(
    force_n=5.0,
    top_normal_z=0.7,
    duration_sec=0.05,
    peak_force_n=40.0,
    monitor_period_sec=0.01,
)
"""Fallback for embodiments without a registered controller config (matches the shipped YAMLs)."""


@dataclass(frozen=True)
class GeomClassification:
    """Per-scene lookup tables for :func:`unexpected_contact_force`."""

    geom_class: NDArray[np.int64]  # shape: (ngeom,)
    geom_body: NDArray[np.int64]  # shape: (ngeom,)
    adjacent: NDArray[np.bool_]  # shape: (nbody, nbody), parent/child bodies
    unexpected: NDArray[np.bool_]  # shape: (N_CLASSES, N_CLASSES), symmetric


def unexpected_pair_table() -> NDArray[np.bool_]:
    """Symmetric ``(N_CLASSES, N_CLASSES)`` table of the class pairs that are always unexpected.

    ``ARM`` vs ``ARM`` is set here; the parent/child exemption and the finger-on-top rule are
    applied per contact in :func:`unexpected_contact_force`.
    """
    bad = np.zeros((N_CLASSES, N_CLASSES), dtype=np.bool_)
    for a in (CLS_ARM, CLS_HAND):
        for b in (CLS_TARGET, CLS_OTHER_OBJECT, CLS_TABLE, CLS_FLOOR):
            bad[a, b] = bad[b, a] = True
    for b in (CLS_TABLE, CLS_FLOOR, CLS_OTHER_OBJECT):
        bad[CLS_FINGER, b] = bad[b, CLS_FINGER] = True
    bad[CLS_ARM, CLS_ARM] = True
    return bad


@_njit(cache=True, nogil=True)
def unexpected_contact_force(
    class_a: int,
    class_b: int,
    body_a: int,
    body_b: int,
    normal_force_n: float,
    normal_z: float,
    unexpected: Any,
    adjacent: Any,
    top_normal_z: float,
) -> float:
    """Normal force (N) of a contact if its pair is unexpected (module docs), else ``0.0``."""
    if class_a == CLS_ARM and class_b == CLS_ARM and adjacent[body_a, body_b]:
        return 0.0
    if unexpected[class_a, class_b]:
        return normal_force_n
    finger_target = (class_a == CLS_FINGER and class_b == CLS_TARGET) or (
        class_a == CLS_TARGET and class_b == CLS_FINGER
    )
    if finger_target and abs(normal_z) > top_normal_z:
        return normal_force_n
    return 0.0


def collision_flags(
    max_unexpected_force_n: NDArray[np.floating[Any]],
    policy: CollisionPolicy,
    timestep_sec: float,
) -> NDArray[np.bool_]:
    """Per-step ``unexpected_collision_flag`` of one episode (see the module docs for the gate).

    ``max_unexpected_force_n`` holds, per physics step, the largest :func:`unexpected_contact_force`
    over the active contacts (``0`` without one; NaN never counts). The monitor looks at every
    ``stride = round(monitor_period / timestep)``-th step, so a run of ``L`` consecutive counting
    steps yields at most ``ceil(L / stride)`` counting samples; the gate needs the sum over runs to
    reach ``ceil(duration / monitor_period)`` (or a step above the peak force).
    """
    if not timestep_sec > 0.0:
        raise ValueError(f"timestep_sec must be > 0, got {timestep_sec!r}")
    force = np.asarray(max_unexpected_force_n, dtype=np.float64)
    above = force > policy.force_n
    needed = max(1, math.ceil(policy.duration_sec / policy.monitor_period_sec - 1e-9))
    stride = max(1, round(policy.monitor_period_sec / timestep_sec))
    padded = np.concatenate(([0], above.astype(np.int8), [0]))
    edges = np.diff(padded)
    run_len = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    max_samples = int(np.sum(-(-run_len // stride)))
    peak = bool(force.size) and bool(np.nanmax(force, initial=0.0) > policy.peak_force_n)
    if max_samples >= needed or peak:
        return above
    return np.zeros_like(above)


def _descendants(parent: NDArray[np.intp], roots: set[int]) -> set[int]:
    out: set[int] = set()
    for b in range(parent.shape[0]):
        node = b
        while node != 0:
            if node in roots:
                out.add(b)
                break
            node = int(parent[node])
    return out


def _mark_other_objects(
    model: Any,
    desc: RobotDescriptor,
    cls: NDArray[np.int64],
    parent: NDArray[np.intp],
    body_of: NDArray[np.int64],
    robot_root: int,
    names: Collection[str],
) -> None:
    """Set the geoms of the subtrees of ``names`` to ``OTHER_OBJECT`` (validated, in place)."""
    reserved: set[int] = set()
    for spec in desc.objects.values():
        try:
            reserved.add(int(model.body(spec.body).id))
        except KeyError:
            continue
    for geom_name in (desc.table_geom, desc.floor_geom):
        reserved.add(int(model.geom_bodyid[int(model.geom(geom_name).id)]))
    rootid = np.asarray(model.body_rootid, dtype=np.int64)
    for name in names:
        try:
            body = int(model.body(name).id)
        except KeyError:
            raise ValueError(f"other_object_bodies: no body {name!r} in the model") from None
        if body == 0 or body in reserved or int(rootid[body]) == robot_root:
            raise ValueError(f"other_object_bodies: {name!r} is the world, robot, object or table")
        for b in _descendants(parent, {body}):
            cls[body_of == b] = CLS_OTHER_OBJECT


def classify_geoms(
    model: Any,
    desc: RobotDescriptor,
    target_object: str | None = None,
    *,
    other_object_bodies: Collection[str] = (),
) -> GeomClassification:
    """Classify every geom of ``model`` (see module docs).

    ``target_object`` is a key of ``desc.objects``; ``None`` treats every listed object as the
    target. Objects whose body is not in the compiled model (the builder removes the inactive
    one) are skipped. ``other_object_bodies`` names further bodies whose subtree geoms are
    ``OTHER_OBJECT`` (scenario environment parts, ``ScenarioLayout.part_bodies``); they must exist
    in the model and must not be a listed object, the robot or the table / floor body. The default
    ``()`` is the legacy classification, unchanged.

    Raises:
        KeyError: ``target_object`` is not in ``desc.objects``.
        ValueError / KeyError: a descriptor name is missing from the model; an
            ``other_object_bodies`` entry is missing or names a robot / object / table body.
    """
    if target_object is not None and target_object not in desc.objects:
        raise KeyError(f"target_object {target_object!r} not in descriptor objects")
    nbody = int(model.nbody)
    parent = np.asarray(model.body_parentid, dtype=np.intp)
    base = int(model.body(desc.base_body).id)
    robot_root = int(model.body_rootid[base])
    finger_roots = {int(model.jnt_bodyid[int(model.joint(j).id)]) for j in desc.gripper_joints}
    fingers = _descendants(parent, finger_roots)
    hand = _descendants(parent, {int(model.body(desc.hand_body).id)}) - fingers
    body_of = np.asarray(model.geom_bodyid, dtype=np.int64)
    rootid = np.asarray(model.body_rootid, dtype=np.int64)

    cls = np.full(int(model.ngeom), CLS_OTHER, dtype=np.int64)
    for g in range(int(model.ngeom)):
        b = int(body_of[g])
        if b in fingers:
            cls[g] = CLS_FINGER
        elif b in hand:
            cls[g] = CLS_HAND
        elif int(rootid[b]) == robot_root:
            cls[g] = CLS_ARM
    for key, spec in desc.objects.items():
        is_target = target_object is None or key == target_object
        value = CLS_TARGET if is_target else CLS_OTHER_OBJECT
        try:
            obj_body = int(model.body(spec.body).id)
        except KeyError:
            continue
        for b in _descendants(parent, {obj_body}):
            cls[body_of == b] = value
    if other_object_bodies:
        _mark_other_objects(model, desc, cls, parent, body_of, robot_root, other_object_bodies)
    for name, value in ((desc.table_geom, CLS_TABLE), (desc.floor_geom, CLS_FLOOR)):
        cls[int(model.geom(name).id)] = value

    adjacent = np.zeros((nbody, nbody), dtype=np.bool_)
    for b in range(1, nbody):
        adjacent[b, parent[b]] = True
        adjacent[parent[b], b] = True
    return GeomClassification(
        geom_class=cls,
        geom_body=body_of,
        adjacent=adjacent,
        unexpected=unexpected_pair_table(),
    )
