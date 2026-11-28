"""Seeded quasi-Monte-Carlo domain randomization (CLAUDE.md 4.2 Pass 1 step 1, invariant 9).

L2 (``sim``): imports numpy, scipy, pydantic and yaml only; no mujoco, no global RNG state.

A :class:`SamplerSpec` (loadable from YAML, see ``configs/sim/dr/default.yaml``) declares named
parameters of four kinds::

    params:
      object_mass_kg:   {kind: continuous, low: 0.05, high: 1.5, scale: log}   # SI units in names
      n_waypoints:      {kind: integer, low: 3, high: 6}                       # inclusive bounds
      robot_model:      {kind: categorical, choices: [franka_panda, ur5e]}     # equal bins
      task_type:        {kind: constant, value: pick_and_place}                # uses no dimension

``sample(spec, n, seed, method)`` maps one scrambled Sobol / Latin-hypercube point per episode
onto those parameters (dimension order = declaration order of the non-constant parameters).

Seeding. The root seed (an ``int`` or an explicit ``np.random.Generator``, from which one value
is drawn) feeds ``np.random.SeedSequence``; two independent children drive (a) the QMC scramble
and (b) the per-episode child seeds. Consequences:

* Same ``(spec, n, seed, method)`` => identical output on every call.
* ``episode_seed`` of episode ``i`` depends only on ``(seed, i)``, never on ``n`` or ``method``.
* Sobol is prefix-stable: ``sample(spec, k, ...) == sample(spec, n, ...)[:k]`` for ``k <= n``
  (the next power of two of points is drawn internally and truncated, so scipy never emits its
  balance warning). Latin-hypercube is **not** prefix-stable (n strata depend on n); use Sobol
  when a corpus may grow.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Hashable
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Protocol

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)
from yaml.nodes import MappingNode

__all__ = [
    "CategoricalParam",
    "ConstantParam",
    "ContinuousParam",
    "IntegerParam",
    "ParamValue",
    "SampledEpisode",
    "SamplerMethod",
    "SamplerSpec",
    "load_sampler_spec",
    "sample",
    "sample_unit_cube",
]

type SamplerMethod = Literal["sobol", "lhs"]
type ParamValue = float | int | str
type SeedLike = int | np.random.Generator

_SEED_BITS: Final[int] = 63
"""Episode seeds fit ``EpisodeRecord.random_seed`` (``0 <= seed <= 2**63 - 1``)."""

_PARAM_NAME: Final[str] = r"^[a-z][a-z0-9_]{0,63}$"
_BELOW_ONE: Final[float] = float(np.nextafter(1.0, 0.0))

_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]


# --------------------------------------------------------------------------------- spec models
class ContinuousParam(BaseModel):
    """Real parameter on ``[low, high]`` (linear, or log-uniform when ``scale == "log"``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["continuous"]
    low: FiniteFloat
    high: FiniteFloat
    scale: Literal["linear", "log"] = "linear"

    @model_validator(mode="after")
    def _check_bounds(self) -> ContinuousParam:
        if not self.low < self.high:
            raise ValueError(f"require low < high, got low={self.low} high={self.high}")
        if self.scale == "log" and self.low <= 0.0:
            raise ValueError(f"log scale needs low > 0, got low={self.low}")
        return self


class IntegerParam(BaseModel):
    """Integer parameter uniform over ``low..high`` inclusive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["integer"]
    low: StrictInt
    high: StrictInt

    @model_validator(mode="after")
    def _check_bounds(self) -> IntegerParam:
        if not self.low < self.high:
            raise ValueError(f"require low < high, got low={self.low} high={self.high}")
        return self


class CategoricalParam(BaseModel):
    """Categorical parameter; every choice owns an equal-probability bin of the unit interval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["categorical"]
    choices: tuple[_NonEmptyStr, ...] = Field(min_length=1)

    @field_validator("choices")
    @classmethod
    def _unique(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(v)) != len(v):
            raise ValueError(f"choices must be unique, got {v}")
        return v


class ConstantParam(BaseModel):
    """A fixed value copied into every sample (consumes no QMC dimension)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["constant"]
    value: FiniteFloat | StrictInt | _NonEmptyStr


type ParamSpec = Annotated[
    ContinuousParam | IntegerParam | CategoricalParam | ConstantParam,
    Field(discriminator="kind"),
]
_ParamName = Annotated[str, StringConstraints(pattern=_PARAM_NAME)]


class SamplerSpec(BaseModel):
    """Ordered, validated set of named parameters to randomize."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = ""
    params: dict[_ParamName, ParamSpec]

    @field_validator("params")
    @classmethod
    def _non_empty(cls, v: dict[str, ParamSpec]) -> dict[str, ParamSpec]:
        if not v:
            raise ValueError("params must declare at least one parameter")
        return v

    @property
    def dimensions(self) -> int:
        """Number of QMC dimensions (all parameters except constants)."""
        return sum(1 for p in self.params.values() if not isinstance(p, ConstantParam))


class SampledEpisode(BaseModel):
    """One sampled episode: parameter values plus its independent child seed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    episode_seed: int = Field(ge=0, lt=2**_SEED_BITS)
    params: dict[str, ParamValue]


# ------------------------------------------------------------------------------------- YAML IO
class _StrictLoader(yaml.SafeLoader):
    """``SafeLoader`` that rejects duplicate mapping keys (YAML silently keeps the last one)."""

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)  # type: ignore[no-untyped-call]
            if key in seen:
                raise ValueError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_sampler_spec(path: Path) -> SamplerSpec:
    """Parse and validate a sampler YAML file.

    Raises ``FileNotFoundError`` if absent; ``ValueError`` (incl. ``pydantic.ValidationError``)
    for duplicate keys, a non-mapping document, or any invalid bound.
    """
    text = path.read_text(encoding="utf-8")
    data: object = yaml.load(text, Loader=_StrictLoader)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: top level must be a mapping, got {type(data).__name__}")
    return SamplerSpec.model_validate(data)


# --------------------------------------------------------------------------------- QMC engine
class _SobolEngine(Protocol):
    def random_base2(self, m: int) -> NDArray[np.float64]: ...


class _LhsEngine(Protocol):
    def random(self, n: int) -> NDArray[np.float64]: ...


def _sobol_engine(d: int, rng: np.random.Generator) -> _SobolEngine:
    """Scrambled Sobol engine (scipy ships no type stubs: one untyped call site, via importlib)."""
    qmc: Any = importlib.import_module("scipy.stats.qmc")
    return qmc.Sobol(d, scramble=True, rng=rng)


def _lhs_engine(d: int, rng: np.random.Generator) -> _LhsEngine:
    qmc: Any = importlib.import_module("scipy.stats.qmc")
    return qmc.LatinHypercube(d, scramble=True, rng=rng)


def _root_sequence(seed: SeedLike) -> np.random.SeedSequence:
    if isinstance(seed, np.random.Generator):
        entropy = int(seed.integers(0, 2**_SEED_BITS))
    elif isinstance(seed, bool) or not isinstance(seed, int):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"seed must be an int or np.random.Generator, got {type(seed).__name__}")
    elif seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    else:
        entropy = seed
    return np.random.SeedSequence(entropy)


def _children(
    root: np.random.SeedSequence,
) -> tuple[np.random.SeedSequence, np.random.SeedSequence]:
    """Independent (scramble, episode-seed) sequences; pure function of ``root``'s entropy."""
    base = np.random.SeedSequence(root.entropy, spawn_key=root.spawn_key)
    scramble, episodes = base.spawn(2)
    return scramble, episodes


def _check_method(method: str) -> None:
    if method not in ("sobol", "lhs"):
        raise ValueError(f"method must be 'sobol' or 'lhs', got {method!r}")


def _unit_cube(
    d: int, n: int, scramble_seq: np.random.SeedSequence, method: SamplerMethod
) -> NDArray[np.float64]:
    """``(n, d)`` points in ``[0, 1)``."""  # shape: (n, d)
    if n == 0 or d == 0:
        return np.zeros((n, d), dtype=np.float64)
    rng = np.random.default_rng(scramble_seq)
    if method == "sobol":
        m = max(0, math.ceil(math.log2(n)))
        engine = _sobol_engine(d, rng)
        pts = np.asarray(engine.random_base2(m), dtype=np.float64)[:n]
    else:
        pts = np.asarray(_lhs_engine(d, rng).random(n), dtype=np.float64)
    return np.clip(pts, 0.0, _BELOW_ONE)


def sample_unit_cube(
    d: int, n: int, seed: SeedLike, method: SamplerMethod = "sobol"
) -> NDArray[np.float64]:
    """Scrambled QMC points ``(n, d)`` in ``[0, 1)`` with the module's seeding rules."""
    _check_method(method)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if d < 0:
        raise ValueError(f"d must be >= 0, got {d}")
    scramble_seq, _ = _children(_root_sequence(seed))
    return _unit_cube(d, n, scramble_seq, method)


def _episode_seeds(episodes_seq: np.random.SeedSequence, n: int) -> list[int]:
    seeds: list[int] = []
    for i in range(n):
        child = np.random.SeedSequence(episodes_seq.entropy, spawn_key=(*episodes_seq.spawn_key, i))
        word = int(child.generate_state(1, dtype=np.uint64)[0])
        seeds.append(word >> (64 - _SEED_BITS))
    return seeds


def _decode(
    param: ContinuousParam | IntegerParam | CategoricalParam, u: NDArray[np.float64]
) -> list[ParamValue]:
    """Map unit-interval coordinates ``u`` (shape ``(n,)``) onto one parameter's values."""
    if isinstance(param, ContinuousParam):
        if param.scale == "log":
            lo, hi = math.log(param.low), math.log(param.high)
            vals = np.exp(lo + u * (hi - lo))
        else:
            vals = param.low + u * (param.high - param.low)
        vals = np.clip(vals, param.low, param.high)
        return [float(v) for v in vals]
    if isinstance(param, IntegerParam):
        width = param.high - param.low + 1
        idx = np.minimum(np.floor(u * width).astype(np.int64), width - 1)
        return [int(param.low + i) for i in idx]
    k = len(param.choices)
    bins = np.minimum(np.floor(u * k).astype(np.int64), k - 1)
    return [param.choices[int(b)] for b in bins]


def sample(
    spec: SamplerSpec, n: int, seed: SeedLike, method: SamplerMethod = "sobol"
) -> list[SampledEpisode]:
    """Draw ``n`` deterministic parameter sets (see the module docstring for guarantees)."""
    _check_method(method)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    scramble_seq, episodes_seq = _children(_root_sequence(seed))
    unit = _unit_cube(spec.dimensions, n, scramble_seq, method)

    columns: dict[str, list[ParamValue]] = {}
    dim = 0
    for name, param in spec.params.items():
        if isinstance(param, ConstantParam):
            columns[name] = [param.value] * n
        else:
            columns[name] = _decode(param, unit[:, dim])
            dim += 1

    seeds = _episode_seeds(episodes_seq, n)
    return [
        SampledEpisode(
            index=i,
            episode_seed=seeds[i],
            params={name: col[i] for name, col in columns.items()},
        )
        for i in range(n)
    ]
