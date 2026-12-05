"""Deterministic, self-describing MJCF for one episode (CLAUDE.md 4.2 Pass 1 steps 1-2).

L2 (``sim``): ``(robot_model, SceneParams, camera config)`` -> :class:`BuiltScene`, the exact MJCF
text that is stored as ``model.xml`` in the lake (and replayed by Pass 2) with its identity:

* ``mjcf_sha256``: sha256 of the CANONICAL text (sorted attributes, shortest-round-trip floats,
  no comments, mesh paths written as ``{{MENAGERIE_ROOT}}/...``), independent of cwd, checkout
  location, ``PYTHONHASHSEED`` and process.
* ``asset_manifest_sha256``: sha256 over the sorted ``(relative path, file sha256)`` list of every
  file in the descriptor's ``asset_dirs`` (see :func:`compute_asset_manifest_sha256`).
* ``menagerie_commit``: from the robot descriptor, cross-checked against the real submodule HEAD
  (read from ``.git`` without network; :class:`MenagerieCommitMismatch` on a difference).

The text is built from the repo scene files by flattening (``_mjcf.flatten``: includes and
``<attach>`` resolved, nothing relative left), then applying the parameters (``_mjcf.apply``; the
module docstring there lists exactly which elements change) and injecting cameras, touch sites
and sensors (``_mjcf.sensors``). Nothing is mutated on a compiled model and nothing is written to
disk. ``disturbance_force_n`` is deliberately absent: it is a runtime force of the controller.

Scenario scenes (ADR-0021 D-3): ``build_scene(..., layout=ScenarioLayout)`` builds the Phase 6
scene of a planned layout (:func:`plan_layout`; target ``object_<shape>`` of five shapes, bin,
shelf, obstacles, distractors, stack bases; all inline primitives, so the asset manifest is
unchanged). ``layout=None`` (the default) is the legacy code path and produces byte-identical
text (pinned by ``tests/unit/sim/test_builder_legacy_pins.py``). :func:`scenario_descriptor` gives
the descriptor whose ``objects`` names the layout's target, for controllers and recorders.

:func:`load_model` compiles a stored text again (placeholder resolved against a checkout at the
pinned commit); MuJoCo is imported lazily through ``robosearch.sim.import_mujoco``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Final

from pydantic import BaseModel, ConfigDict

from robosearch.schemas.episode import GitCommit, Sha256Hex

from ._mjcf.apply import (
    FALLBACK_JOINT_DAMPING_NM_S_PER_RAD,
    OBJECT_CONTACT_PRIORITY,
    VELOCITY_CTRL_LIMIT_RADPS,
    AppliedParams,
    apply_params,
)
from ._mjcf.flatten import flatten_scene
from ._mjcf.identity import (
    MenagerieCommitError,
    MenagerieCommitMismatch,
    check_menagerie_commit,
    compute_asset_manifest_sha256,
    read_menagerie_head,
)
from ._mjcf.introspect import introspect_base
from ._mjcf.lighting import LIGHTING_PRESETS, LightingPreset
from ._mjcf.loading import compile_xml
from ._mjcf.params import (
    CAMERA_NAMES,
    RUNTIME_PARAM_KEYS,
    CameraConfig,
    SceneParams,
)
from ._mjcf.scenario_parts import (
    LEGACY_SHAPES,
    LayoutError,
    PartPlacement,
    ScenarioLayout,
    TargetPlacement,
    plan_layout,
    scenario_descriptor,
)
from ._mjcf.sensors import (
    SENSOR_DIMS,
    CameraEntry,
    SensorSlice,
    inject_cameras,
    inject_sensors,
    inject_touch_sites,
)
from ._mjcf.xmlutil import PLACEHOLDER, to_canonical_xml
from .robot_descriptor import (
    RobotDescriptor,
    list_robot_models,
    load_robot_descriptor,
)

__all__ = [
    "CAMERA_NAMES",
    "FALLBACK_JOINT_DAMPING_NM_S_PER_RAD",
    "LIGHTING_PRESETS",
    "MENAGERIE_ROOT_PLACEHOLDER",
    "OBJECT_CONTACT_PRIORITY",
    "RUNTIME_PARAM_KEYS",
    "SENSOR_DIMS",
    "VELOCITY_CTRL_LIMIT_RADPS",
    "AppliedParams",
    "BuiltScene",
    "CameraConfig",
    "CameraEntry",
    "LayoutError",
    "LightingPreset",
    "MenagerieCommitError",
    "MenagerieCommitMismatch",
    "PartPlacement",
    "ScenarioLayout",
    "SceneParams",
    "SensorSlice",
    "TargetPlacement",
    "build_scene",
    "compute_asset_manifest_sha256",
    "load_model",
    "plan_layout",
    "read_menagerie_head",
    "scenario_descriptor",
]

MENAGERIE_ROOT_PLACEHOLDER: Final[str] = PLACEHOLDER
DEFAULT_MENAGERIE_ROOT: Final[str] = "third_party/mujoco_menagerie"
_ROBOT_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class BuiltScene(BaseModel):
    """The built episode scene and its identity (see the module docstring)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    robot_model: str
    xml_text: str  # EXACT text stored as model.xml; contains the {{MENAGERIE_ROOT}} placeholder
    mjcf_sha256: Sha256Hex
    asset_manifest_sha256: Sha256Hex
    menagerie_commit: GitCommit
    sensor_layout: tuple[SensorSlice, ...]  # in sensordata order, one entry per sensor
    nsensordata: int
    camera_names: tuple[str, ...]
    cameras: tuple[CameraEntry, ...]
    applied: AppliedParams

    def sensor_slice(self, name: str) -> slice:
        """``data.sensordata[built.sensor_slice(name)]`` for the named sensor."""
        for s in self.sensor_layout:
            if s.name == name:
                return slice(s.adr, s.adr + s.dim)
        raise KeyError(f"no sensor named {name!r}")


def _descriptor(robot_model: str) -> RobotDescriptor:
    if not _ROBOT_NAME_RE.match(robot_model):
        raise ValueError(f"unknown robot_model {robot_model!r}; known: {list_robot_models()}")
    try:
        return load_robot_descriptor(robot_model)
    except FileNotFoundError:
        raise ValueError(
            f"unknown robot_model {robot_model!r}; known: {list_robot_models()}"
        ) from None


def _asset_dirs_in_checkout(desc: RobotDescriptor) -> tuple[str, ...]:
    base = PurePosixPath(desc.menagerie_root)
    return tuple(PurePosixPath(d).relative_to(base).as_posix() for d in desc.asset_dirs)


def _check_assets_are_covered(xml_text: str, asset_dirs: tuple[str, ...]) -> None:
    """Every file the XML references must live in a directory the manifest hashes."""
    prefixes = tuple(f"{PLACEHOLDER}/{d}/" for d in asset_dirs)
    for ref in re.findall(r'file="([^"]*)"', xml_text):
        if not ref.startswith(prefixes):
            raise ValueError(f"asset {ref!r} is outside the descriptor asset_dirs {asset_dirs}")


def build_scene(
    robot_model: str,
    params: SceneParams | None = None,
    *,
    cameras: Mapping[str, CameraConfig] | None = None,
    menagerie_root: Path | None = None,
    observed_menagerie_commit: str | None = None,
    layout: ScenarioLayout | None = None,
) -> BuiltScene:
    """Build the MJCF and identity of one episode.

    Args:
        robot_model: ``Episode.robot_model`` with a descriptor in ``configs/sim/robots``.
        params: scenario parameters (default: the nominal scene). Use
            :meth:`SceneParams.from_sampled` to pick them from a sampler row.
        cameras: per-camera size/fovy; keys must be in ``CAMERA_NAMES``; missing cameras use
            ``CameraConfig()`` (320x240, fovy 45).
        menagerie_root: checkout to read assets from (default: the descriptor's). Relocated
            copies (tests) produce the same ``mjcf_sha256`` and, for identical content, the same
            ``asset_manifest_sha256``.
        observed_menagerie_commit: HEAD to assume instead of reading ``menagerie_root/.git``
            (tests; the caller vouches for it).
        layout: scenario scene (ADR-0021 D-3; ``params.object_shape`` must equal
            ``layout.target.shape``). ``None`` builds the legacy scene, byte-identical to the
            pre-Phase-6 builder; it accepts only the template shapes ``box`` and ``cylinder``.

    Raises:
        ValueError: unknown ``robot_model`` / camera, invalid parameters, a shape without a
            template body and no layout, a layout whose target differs from ``object_shape``.
        MenagerieCommitMismatch: checkout HEAD is not the descriptor's pinned commit.
        MenagerieCommitError: HEAD cannot be determined and was not provided.
    """
    desc = _descriptor(robot_model)
    scene_params = SceneParams() if params is None else params
    if layout is None and scene_params.object_shape not in LEGACY_SHAPES:
        raise ValueError(
            f"object_shape {scene_params.object_shape!r} has no template body; "
            "it needs a scenario layout (layout=plan_layout(...))"
        )
    if layout is not None and layout.target.shape != scene_params.object_shape:
        raise ValueError(
            f"object_shape {scene_params.object_shape!r} != layout target {layout.target.shape!r}"
        )
    camera_cfg = dict(cameras or {})
    unknown = sorted(set(camera_cfg) - set(CAMERA_NAMES))
    if unknown:
        raise ValueError(f"unknown camera(s) {unknown}; the builder injects {list(CAMERA_NAMES)}")

    real_root = desc.resolve(desc.menagerie_root)
    root = real_root if menagerie_root is None else menagerie_root
    check_menagerie_commit(desc.menagerie_commit, root, observed_menagerie_commit)

    tree = flatten_scene(desc.resolve(desc.scene_file), real_root, read_root=root)
    info = introspect_base(desc, to_canonical_xml(tree), root)

    touch = inject_touch_sites(tree, desc.robot_model)
    camera_entries = inject_cameras(tree, desc, camera_cfg)
    applied = apply_params(
        tree,
        desc,
        scene_params,
        info,
        [camera_cfg.get(n, CameraConfig()) for n in CAMERA_NAMES],
        layout,
    )
    sensors = inject_sensors(tree, desc, touch, applied.object_body)

    xml_text = to_canonical_xml(tree)
    asset_dirs = _asset_dirs_in_checkout(desc)
    _check_assets_are_covered(xml_text, asset_dirs)
    nsensordata = sensors[-1].adr + sensors[-1].dim
    return BuiltScene(
        robot_model=desc.robot_model,
        xml_text=xml_text,
        mjcf_sha256=hashlib.sha256(xml_text.encode("utf-8")).hexdigest(),
        asset_manifest_sha256=compute_asset_manifest_sha256(asset_dirs, root),
        menagerie_commit=desc.menagerie_commit,
        sensor_layout=sensors,
        nsensordata=nsensordata,
        camera_names=tuple(e.name for e in camera_entries),
        cameras=camera_entries,
        applied=applied,
    )


def load_model(
    built: BuiltScene | str,
    menagerie_root: Path | None = None,
    *,
    observed_menagerie_commit: str | None = None,
) -> Any:
    """Compile a built scene or a stored ``model.xml`` text into a ``mujoco.MjModel``.

    The ``{{MENAGERIE_ROOT}}`` placeholder is resolved against ``menagerie_root`` (default: the
    repository's pinned submodule). For a :class:`BuiltScene` the checkout is first verified
    against its ``menagerie_commit`` (``observed_menagerie_commit`` as in :func:`build_scene`);
    a bare text carries no commit, so the caller is responsible for the checkout.
    """
    if isinstance(built, BuiltScene):
        desc = _descriptor(built.robot_model)
        root = desc.resolve(desc.menagerie_root) if menagerie_root is None else menagerie_root
        check_menagerie_commit(built.menagerie_commit, root, observed_menagerie_commit)
        return compile_xml(built.xml_text, root)
    if menagerie_root is None:
        from .robot_descriptor import repo_root

        root = repo_root() / DEFAULT_MENAGERIE_ROOT
    else:
        root = menagerie_root
    return compile_xml(built, root)
