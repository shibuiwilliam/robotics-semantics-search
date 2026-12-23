"""``Pass1Config``: the YAML-loadable, frozen description of one Pass 1 corpus (CLAUDE.md 4.2).

L2 (``sim``): pydantic, yaml, numpy-free. Nothing here imports ``mujoco`` (and ``jax`` is only
reached through :func:`robosearch.sim.pass1_mjx.engine_identity` for an MJX run).

Identity vs. execution knobs. ``identity()`` is the JSON mapping hashed into the run manifest
(``config_sha256``): everything that changes *what* is generated -- DR spec content, robot and
task lists, seed, shard layout, timestep, cameras, id epoch. ``workers``,
``catalog_batch_size`` and the claim TTL only change *how* it is generated, so a run can be
resumed with a different worker count.

Physics backend (ADR-0018). ``physics_backend`` and ``max_steps`` change what is generated, but
they enter ``identity()`` only when they differ from the defaults, so runs created before they
existed keep their identity and resume. A non-reference identity also names the engine versions,
device and precision, and its episode ids are offset
(:attr:`Pass1Config.effective_episode_epoch_ms`) so that it never derives a reference id.

The effective sampler spec is the DR YAML with ``robot_model`` / ``task_type`` replaced by an
equal-probability categorical over ``robot_models`` / ``task_types`` when those are given (a
constant ``task_type`` becoming categorical adds one Sobol dimension and shifts later ones;
the mapping is a pure function of the config so corpora stay reproducible).

Scenario corpora (ADR-0021 D-6). ``scenario_mix`` and ``families`` are optional and absent for
every legacy config, whose identity stays byte-identical. When ``scenario_mix`` is set, the DR
spec must be the default, ``task_types`` must be unset, ``n_episodes`` must equal the total of the
mix entries and family members, and ``identity()`` additionally names the mix (path, spec sha256,
count), the families (with their spec sha256) and ``scenario_library_sha256``. The episodes are
planned by :func:`robosearch.sim.scenario.plan_scenario_episodes`.

ER-planned corpora (ADR-0023 A-22). ``er_plan`` is optional and absent for every other config,
whose identity stays byte-identical. When set, Pass 1 runs the ``er_planned`` controller: each
slot reads its accepted plan record from the lake (``episodes/<id>/er/<partition>.plan.json``) and
a slot without an accepted plan produces no episode (it is skipped, not an error). It requires a
scenario corpus; ``identity()`` then names the partition (``None`` = the one plan partition found).
"""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
from typing import Any, Final

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    field_validator,
    model_validator,
)

from robosearch.schemas.er import PARTITION_ID_PATTERN
from robosearch.schemas.physics import MJX_EPISODE_EPOCH_OFFSET_MS, PhysicsBackend
from robosearch.sim._mjcf.identity import compute_asset_manifest_sha256
from robosearch.sim._mjcf.params import CameraConfig
from robosearch.sim.controllers.config import CONTROLLER_CONFIG_DIR
from robosearch.sim.episode_ids import DEFAULT_EPISODE_EPOCH_MS
from robosearch.sim.robot_descriptor import DESCRIPTOR_DIR, load_robot_descriptor, repo_root
from robosearch.sim.sampler import CategoricalParam, SamplerSpec, load_sampler_spec
from robosearch.sim.scenario import (
    FamilyEntry,
    ScenarioMixEntry,
    TwinFamily,
    load_scenario_context,
    scenario_library_sha256,
)

__all__ = [
    "DEFAULT_DR_SPEC",
    "PASS1_LAYOUT_VERSION",
    "ERPlanSource",
    "Pass1Config",
    "controller_configs_sha256",
    "load_pass1_config",
]

DEFAULT_DR_SPEC: Final[Path] = Path("configs/sim/dr/default.yaml")

_MAX_SHARD_SIZE: Final[int] = 256

PASS1_LAYOUT_VERSION: Final[int] = 3
"""Stored-array layout of a Pass 1 episode. Part of the run identity and of every episode's
``ground_truth.json`` commit marker, so episodes written under another layout are re-simulated.

* 1: row ``k`` = state after physics step ``k + 1`` (first stored time ``dt``).
* 2: row 0 = the initial state (``time[0] == 0.0``), row ``k`` = state after step ``k``;
  ``T = n_steps + 1``.
* 3: same arrays as 2; the run identity additionally hashes the controller configs, the robot
  descriptors, the scene / robot XML and the asset manifest of the selected robots, and
  ``ground_truth.json`` records ``controller.config_sha256`` (RV-1 B-3), so a run created under
  version 2 is never resumed after one of those inputs changed.
"""

_MEMO: dict[tuple[str, int, int], str] = {}
"""``(path, size, mtime_ns) -> sha256`` of small input files; process-local, never persisted."""


def _file_sha256(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    cached = _MEMO.get(key)
    if cached is None:
        cached = _MEMO[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return cached


def controller_configs_sha256() -> str:
    """sha256 over the sorted ``(file name, file sha256)`` list of ``configs/sim/controllers``.

    All controller YAMLs are hashed (not only the ones the selected robots use): the registry
    maps ``(robot, task)`` to a file privately, and over-invalidating on an unrelated controller
    file is safe where under-invalidating is not.
    """
    lines = "".join(
        f"{_file_sha256(p)}  {p.name}\n" for p in sorted(CONTROLLER_CONFIG_DIR.glob("*.yaml"))
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _robot_digests(robot_model: str) -> dict[str, JsonValue]:
    """Digests of everything the builder reads for ``robot_model`` (descriptor, XML, assets)."""
    desc = load_robot_descriptor(robot_model, DESCRIPTOR_DIR)
    root = desc.resolve(desc.menagerie_root)
    base = PurePosixPath(desc.menagerie_root)
    asset_dirs = [PurePosixPath(d).relative_to(base).as_posix() for d in desc.asset_dirs]
    return {
        "descriptor_sha256": _file_sha256(DESCRIPTOR_DIR / f"{robot_model}.yaml"),
        "scene_sha256": _file_sha256(desc.resolve(desc.scene_file)),
        "robot_xml_sha256": _file_sha256(desc.resolve(desc.robot_file)),
        "asset_manifest_sha256": compute_asset_manifest_sha256(asset_dirs, root),
    }


class ERPlanSource(BaseModel):
    """Where an ER-planned corpus reads its plans from: the lake's ``.plan.json`` records.

    ``partition_id`` names the ER partition (``<model-slug>__<prompt_version>__<options_hash8>``)
    whose plan record each slot uses; ``None`` accepts the one plan partition an episode has and
    refuses an episode with several (partitions never mix, invariant 15).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    partition_id: str | None = Field(default=None, pattern=PARTITION_ID_PATTERN)


class Pass1Config(BaseModel):
    """One Pass 1 corpus: ``n_episodes`` Sobol-sampled episodes from ``run_seed``.

    ``workers=None`` uses ``Settings.workers`` (``ROBOSEARCH_WORKERS``, default physical cores
    minus 2); ``workers=0`` runs shards inline in the calling process (tests, debugging, tiny
    corpora); ``workers>=1`` uses that many ``spawn``ed processes. Relative ``dr_spec`` paths
    are resolved against the repository root.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = ""
    robot_models: tuple[str, ...] | None = None
    task_types: tuple[str, ...] | None = None
    dr_spec: Path = DEFAULT_DR_SPEC
    n_episodes: int = Field(default=20, ge=1, le=10_000_000)
    run_seed: int = Field(default=0, ge=0, le=2**63 - 1)
    timestep_sec: FiniteFloat = Field(default=0.002, gt=0.0, le=0.05)
    max_penetration_m: FiniteFloat = Field(default=0.1, gt=0.0, le=10.0)
    workers: int | None = Field(default=None, ge=0, le=512)
    shard_size: int = Field(default=2, ge=1, le=_MAX_SHARD_SIZE)
    catalog_batch_size: int = Field(default=16, ge=1, le=100_000)
    cameras: dict[str, CameraConfig] = Field(default_factory=lambda: {})
    episode_epoch_ms: int = Field(default=DEFAULT_EPISODE_EPOCH_MS, ge=0, lt=2**47)
    claim_ttl_sec: FiniteFloat = Field(default=600.0, gt=0.0)
    max_attempts: int = Field(default=3, ge=1, le=100)
    physics_backend: PhysicsBackend = PhysicsBackend.mujoco
    max_steps: int | None = Field(default=None, ge=1)
    """Cap on physics steps per episode (tests); a truncated episode keeps the labels the outcome
    monitor gives it. ``None`` runs the controller's whole program."""
    scenario_mix: tuple[ScenarioMixEntry, ...] | None = None
    """Scenario corpus (ADR-0021 D-6): independent Sobol samples per scenario spec."""
    families: tuple[FamilyEntry, ...] | None = None
    """Variation families (twins, sweeps); requires ``scenario_mix``."""
    er_plan: ERPlanSource | None = None
    """ER-planned corpus (ADR-0023 A-22): plans come from the lake; requires ``scenario_mix``."""

    @field_validator("robot_models", "task_types")
    @classmethod
    def _non_empty_unique(cls, v: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if v is not None and (len(v) == 0 or len(set(v)) != len(v) or any(not s for s in v)):
            raise ValueError("must be a non-empty list of unique, non-empty names")
        return v

    @model_validator(mode="after")
    def _check_scenarios(self) -> Pass1Config:
        """Structural D-6 rules (the spec files are checked by ``load_scenario_context``)."""
        if self.er_plan is not None and self.scenario_mix is None:
            raise ValueError("er_plan requires scenario_mix (ADR-0023 A-22)")
        if self.scenario_mix is None:
            if self.families is not None:
                raise ValueError("families require scenario_mix (it may be an empty list)")
            return self
        if self.physics_backend is PhysicsBackend.mjx:
            # ADR-0021 D-2: scenario corpora use the reference backend (MJX contact signals are
            # not interchangeable, D-045); refuse instead of relying on MjxEngine.unsupported.
            raise ValueError("scenario_mix requires physics_backend mujoco (ADR-0021 D-2)")
        if self.task_types is not None:
            raise ValueError("task_types must be unset when scenario_mix is set")
        if self.dr_spec_path().resolve() != (repo_root() / DEFAULT_DR_SPEC).resolve():
            raise ValueError(f"dr_spec must be the default {DEFAULT_DR_SPEC} with scenario_mix")
        total = sum(m.n_episodes for m in self.scenario_mix)
        for family in self.families or ():
            if isinstance(family, TwinFamily):
                if self.robot_models is None:
                    return self  # member count comes from the spec: checked at planning
                if len(self.robot_models) < 2:
                    raise ValueError("a twin family needs at least two robot_models")
                total += family.n_bases * len(self.robot_models)
            else:
                total += family.n_bases * len(family.values)
        if total != self.n_episodes:
            raise ValueError(
                f"n_episodes={self.n_episodes} but scenario_mix + families total {total}"
            )
        return self

    @property
    def is_scenario_corpus(self) -> bool:
        """True iff the corpus is generated through the scenario layer (``scenario_mix`` set)."""
        return self.scenario_mix is not None

    # ------------------------------------------------------------------------ resolution
    @property
    def effective_episode_epoch_ms(self) -> int:
        """The ULID timestamp base of this config's episode ids (offset for the MJX backend)."""
        if self.physics_backend is PhysicsBackend.mjx:
            return self.episode_epoch_ms + MJX_EPISODE_EPOCH_OFFSET_MS
        return self.episode_epoch_ms

    def dr_spec_path(self) -> Path:
        """Absolute path of the DR spec (repo-root relative paths are anchored there)."""
        return self.dr_spec if self.dr_spec.is_absolute() else repo_root() / self.dr_spec

    def sampler_spec(self) -> SamplerSpec:
        """The DR spec with ``robot_models`` / ``task_types`` applied (see the module docs)."""
        spec = load_sampler_spec(self.dr_spec_path())
        params: dict[str, Any] = dict(spec.params)
        if self.robot_models is not None:
            params["robot_model"] = CategoricalParam(kind="categorical", choices=self.robot_models)
        if self.task_types is not None:
            params["task_type"] = CategoricalParam(kind="categorical", choices=self.task_types)
        for required in ("robot_model", "task_type"):
            if required not in params:
                raise ValueError(
                    f"the DR spec defines no {required!r}: declare it there or set "
                    f"{'robot_models' if required == 'robot_model' else 'task_types'}"
                )
        return SamplerSpec(description=spec.description, params=params)

    def selected_robot_models(self) -> tuple[str, ...]:
        """Robot models the corpus can contain (the sampler's ``robot_model`` choices; for a
        scenario corpus ``robot_models``, or the union over its scenario specs)."""
        if self.scenario_mix is not None:
            if self.robot_models is not None:
                return tuple(sorted(self.robot_models))
            ctx = load_scenario_context(self)
            robots: set[str] = set()
            for spec in ctx.specs.values():
                robots.update(_robot_choices(spec.sampler))
            return tuple(sorted(robots))
        return _robot_choices(self.sampler_spec())

    def _scenario_identity(self) -> dict[str, JsonValue]:
        """The D-6 identity entries of a scenario corpus (validates every spec first)."""
        assert self.scenario_mix is not None
        ctx = load_scenario_context(self)
        mix: list[JsonValue] = []
        for entry, task_type in zip(self.scenario_mix, ctx.mix_task_types, strict=True):
            spec = ctx.specs[task_type]
            mix.append(
                {"spec": spec.path, "spec_sha256": spec.sha256, "n_episodes": entry.n_episodes}
            )
        families: list[JsonValue] = []
        for family in self.families or ():
            dumped: dict[str, JsonValue] = dict(family.model_dump(mode="json"))
            dumped["spec"] = ctx.specs[family.scenario].path
            dumped["spec_sha256"] = ctx.specs[family.scenario].sha256
            families.append(dumped)
        return {
            "scenario_mix": mix,
            "families": families,
            "scenario_library_sha256": scenario_library_sha256(),
        }

    def identity(self) -> dict[str, JsonValue]:
        """JSON hashed into the run manifest (what is generated, not how).

        Besides the configured knobs it carries the sha256 of every file that shapes an episode
        but lives outside this config: the DR spec, the controller configs, and per selected
        robot its descriptor, scene / robot XML and asset manifest (RV-1 B-3). The physics
        backend (with its engine versions, device and precision) and the step cap appear only
        when they differ from the defaults; naming them for an MJX run imports ``jax``.
        """
        digest = hashlib.sha256(self.dr_spec_path().read_bytes()).hexdigest()
        robots: dict[str, JsonValue] = {r: _robot_digests(r) for r in self.selected_robot_models()}
        raw: dict[str, JsonValue] = {
            "stage": "pass1",
            "pass1_layout_version": PASS1_LAYOUT_VERSION,
            "robot_models": None if self.robot_models is None else list(self.robot_models),
            "task_types": None if self.task_types is None else list(self.task_types),
            "dr_spec_sha256": digest,
            "n_episodes": self.n_episodes,
            "run_seed": self.run_seed,
            "timestep_sec": self.timestep_sec,
            "max_penetration_m": self.max_penetration_m,
            "shard_size": self.shard_size,
            "cameras": {k: v.model_dump(mode="json") for k, v in sorted(self.cameras.items())},
            "episode_epoch_ms": self.episode_epoch_ms,
            "input_digests": {
                "controller_configs_sha256": controller_configs_sha256(),
                "robots": robots,
            },
        }
        if self.physics_backend is not PhysicsBackend.mujoco:
            # imported here so that a reference run never loads the MJX stack
            from robosearch.sim import pass1_mjx

            raw["physics_backend"] = self.physics_backend.value
            raw["physics_engine"] = dict(pass1_mjx.engine_identity())
        if self.max_steps is not None:
            raw["max_steps"] = self.max_steps
        if self.scenario_mix is not None:
            raw.update(self._scenario_identity())
        if self.er_plan is not None:
            raw["er_plan"] = {"partition_id": self.er_plan.partition_id}
        return raw


def _robot_choices(spec: SamplerSpec) -> tuple[str, ...]:
    param = spec.params.get("robot_model")
    if isinstance(param, CategoricalParam):
        return tuple(sorted(param.choices))
    value = getattr(param, "value", None)
    if isinstance(value, str):
        return (value,)
    raise ValueError("the spec's robot_model must be categorical or a string constant")


def load_pass1_config(path: Path) -> Pass1Config:
    """Parse and validate a Pass 1 YAML file (see ``configs/sim/pass1/``).

    ``ValueError`` (incl. ``pydantic.ValidationError``) for a non-mapping document or an
    unknown / invalid field; ``FileNotFoundError`` if absent.
    """
    data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: top level must be a mapping, got {type(data).__name__}")
    return Pass1Config.model_validate(data)
