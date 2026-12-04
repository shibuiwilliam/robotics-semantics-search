"""Typed, validated loader of ``configs/ltr/eval.yaml`` and the spans read from their sources.

The values of ``eval.yaml`` are FROZEN by ADR-0009 (``tests/unit/ltr/test_eval_config.py`` pins
them). Quantities with another single source are NOT copied into it:

* ``corrupt_stability_below`` and the PE spans come from ``configs/ltr/labels.yaml``
  (``rules.training_data_mining`` / ``rules.sim_config_match``),
* the numeric diversity spans come from ``configs/sim/dr/default.yaml`` (the domain-randomisation
  bounds), which is also where the Tier 1 sim rule got its constants from,
* the held-out fold comes from ``configs/ltr/labels.yaml`` (``splits``).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError, model_validator

from robosearch.ltr._labels.tier1_config import Tier1Config

__all__ = [
    "VALIDITY_RULE_NAMES",
    "BootstrapConfig",
    "DiversityConfig",
    "EvalConfig",
    "EvalConfigError",
    "HostCpuConfig",
    "InputsConfig",
    "LatencyConfig",
    "Spans",
    "T2NoHarmConfig",
    "TargetsConfig",
    "Tier2Inputs",
    "ValidityRule",
    "default_eval_config_path",
    "eval_config_sha256",
    "load_eval_config",
    "load_spans",
    "repo_root",
    "resolve_collect_config",
]

EVAL_FILE: Final[str] = "eval.yaml"
COLLECT_FILE: Final[str] = "collect.yaml"
DR_DEFAULT_FILE: Final[str] = "default.yaml"
PosFloat = Annotated[FiniteFloat, Field(gt=0.0)]
Prob = Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]


class EvalConfigError(ValueError):
    """``eval.yaml`` (or a span source) is invalid; messages carry no filesystem paths."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BootstrapConfig(_Frozen):
    B: int = Field(ge=100)
    seed_prefix: int = Field(ge=0)
    ci: Prob


class DiversityConfig(_Frozen):
    list_k: int = Field(ge=2)
    random_pairs: int = Field(ge=1)
    random_seed: int = Field(ge=0)
    gain_target: FiniteFloat


class TargetsConfig(_Frozen):
    scene_discovery_ndcg10: FiniteFloat
    sensor_anomaly_recall50: FiniteFloat
    sensor_anomaly_mrr: FiniteFloat
    training_data_mining_div_gain: FiniteFloat
    training_data_mining_corrupted: Annotated[FiniteFloat, Field(ge=0.0)]
    latency_p95_ms: dict[str, PosFloat | None]
    dtw_p95_ms: PosFloat


VALIDITY_RULE_NAMES: Final[tuple[str, ...]] = ("adr-0009-load", "adr-0020-v1")
"""Every latency validity rule the code implements (``latency_gate.VALIDITY_*``)."""
ValidityRule = Literal["adr-0009-load", "adr-0020-v1"]


class HostCpuConfig(_Frozen):
    """The quiet-host precondition of validity rule ``adr-0020-v1`` (ADR-0020 decision items 1-2).

    Whole-host CPU busy fraction ``(user + system + nice) / (user + system + nice + idle)`` over all
    logical CPUs, sampled every ``sample_interval_sec``; its mean over the last ``pre_window_sec``
    before a profile must be ``<= max_host_busy_mean`` with at least ``min_sample_coverage`` of the
    expected samples; no process may match ``excluded_process_patterns`` (``pgrep -f``).
    """

    sample_interval_sec: Annotated[FiniteFloat, Field(gt=0.0, le=5.0)]
    pre_window_sec: Annotated[FiniteFloat, Field(ge=10.0, le=600.0)]
    max_host_busy_mean: Annotated[FiniteFloat, Field(gt=0.0, le=1.0)]
    min_sample_coverage: Annotated[FiniteFloat, Field(gt=0.0, le=1.0)]
    excluded_process_patterns: tuple[Annotated[str, Field(min_length=1)], ...] = Field(min_length=1)

    def expected_samples(self) -> int:
        """Samples a fully observed pre-window holds (60 for 60 s at 1 s)."""
        return max(1, round(self.pre_window_sec / self.sample_interval_sec))

    def min_samples(self) -> int:
        """The fewest samples a valid pre-window may hold (54 of 60 at coverage 0.90)."""
        return max(1, math.ceil(self.min_sample_coverage * self.expected_samples() - 1e-9))


class LatencyConfig(_Frozen):
    min_samples: int = Field(ge=1)
    min_passes: int = Field(ge=1)
    production_top_k: int = Field(ge=1)
    percentile_method: Literal["higher", "lower", "linear", "nearest", "midpoint"]
    max_load_avg_start: PosFloat  # the limit of the adr-0009-load rule
    dtw_min_candidates: int = Field(ge=1)
    # the validity rule NEW runs stamp, and the rules a stored block may carry (ADR-0020 item 7)
    validity_rule: ValidityRule
    accepted_validity_rules: tuple[ValidityRule, ...] = Field(min_length=1)
    host_cpu: HostCpuConfig
    # the bounded wait for the preconditions of the rule in force before each profile (0 = no
    # wait); a wait that runs out leaves the block invalid
    settle_max_wait_sec: Annotated[FiniteFloat, Field(ge=0.0, le=3600.0)]
    settle_poll_sec: PosFloat

    @model_validator(mode="after")
    def _rule_is_accepted(self) -> LatencyConfig:
        if self.validity_rule not in self.accepted_validity_rules:
            raise ValueError(
                f"latency.validity_rule {self.validity_rule!r} is not in accepted_validity_rules"
            )
        if len(set(self.accepted_validity_rules)) != len(self.accepted_validity_rules):
            raise ValueError("latency.accepted_validity_rules lists a rule twice")
        return self


class T2NoHarmConfig(_Frozen):
    """The Tier 2 harm guard of ADR-0012 D-2: every Tier 2 CI upper bound must be ``>=`` this."""

    ci_upper_min: FiniteFloat


class Tier2Inputs(_Frozen):
    queries_dir: str = Field(min_length=1)
    qrels_dir: str = Field(min_length=1)
    queries_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class InputsConfig(_Frozen):
    # OPTIONAL. None = the repository's configs/ltr/collect.yaml. A relative name is looked up
    # beside the eval config first, then in the repository's configs/ltr/; an absolute path is
    # used as is.
    collect_config: str | None = Field(default=None, min_length=1)
    tier1_version: str | None
    tier2: Tier2Inputs
    models_root: str | None
    out_root: str = Field(min_length=1)


class EvalConfig(_Frozen):
    """Every knob of the harness (see ``configs/ltr/eval.yaml``)."""

    version: Literal[1]
    adr: Literal["0009"]
    g3_rule: Literal["adr-0009", "adr-0012-rev1"]
    t2_no_harm: T2NoHarmConfig
    relevance_threshold: int = Field(ge=1, le=4)
    mrr_diagnostic_threshold: int = Field(ge=1, le=4)
    ndcg_k: int = Field(ge=1)
    recall_k: int = Field(ge=1)
    top_k_eval: int = Field(ge=1)
    ndcg_clip_tolerance: Annotated[FiniteFloat, Field(ge=0.0)]
    tau: PosFloat
    min_queries: int = Field(ge=1)
    min_coverage: Prob
    max_empty_pool_share: Prob
    bootstrap: BootstrapConfig
    diversity: DiversityConfig
    targets: TargetsConfig
    latency: LatencyConfig
    inputs: InputsConfig

    def settings_block(self, corrupt_stability_below: float) -> dict[str, Any]:
        """The ``settings`` section of ``report.json`` (ADR-0009 D7.5).

        Under the ``adr-0012-rev1`` rule it also records the harm-guard margin
        (``t2_no_harm_ci_upper_min``), which ``eval verdict`` reads back to re-derive the verdicts.
        """
        block: dict[str, Any] = {
            "relevance_threshold": self.relevance_threshold,
            "ndcg_k": self.ndcg_k,
            "recall_k": self.recall_k,
            "top_k_eval": self.top_k_eval,
            "bootstrap": {
                "B": self.bootstrap.B,
                "seed_prefix": self.bootstrap.seed_prefix,
                "ci": self.bootstrap.ci,
            },
            "tau": self.tau,
            "corrupt_stability_below": corrupt_stability_below,
            "min_queries": self.min_queries,
            "min_coverage": self.min_coverage,
            "max_empty_pool_share": self.max_empty_pool_share,
        }
        if self.g3_rule == "adr-0012-rev1":
            block["t2_no_harm_ci_upper_min"] = self.t2_no_harm.ci_upper_min
        return block


def default_eval_config_path() -> Path:
    """``configs/ltr/eval.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / EVAL_FILE
        if candidate.is_file():
            return candidate
    raise EvalConfigError(f"configs/ltr/{EVAL_FILE} not found above this module")


def repo_root() -> Path:
    """The repository root, found from this module (never from the location of a config file)."""
    return default_eval_config_path().parents[2]


def resolve_collect_config(cfg: EvalConfig, eval_config_path: Path | None = None) -> Path:
    """The ``collect.yaml`` the harness uses (``inputs.collect_config``; see ``InputsConfig``).

    Independent of where the eval config lives: the default and the fallback are the repository's
    ``configs/ltr``; a scratch config may sit anywhere.
    """
    default_dir = repo_root() / "configs" / "ltr"
    name = cfg.inputs.collect_config
    if name is None:
        return default_dir / COLLECT_FILE
    given = Path(name)
    if given.is_absolute():
        return given
    if eval_config_path is not None:
        beside = eval_config_path.resolve().parent / given
        if beside.is_file():
            return beside
    return default_dir / given


def load_eval_config(path: Path | str | None = None) -> EvalConfig:
    """Parse and validate the harness configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_eval_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise EvalConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return EvalConfig.model_validate(raw)
    except ValidationError as exc:
        raise EvalConfigError(f"{target.name} is invalid: {exc}") from exc


def eval_config_sha256(cfg: EvalConfig) -> str:
    blob = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------- spans
@dataclass(frozen=True, slots=True)
class Spans:
    """Numeric normalisation spans and the corruption threshold (read from their sources).

    ``mass_log_range`` = ln(1.5 / 0.05), ``friction_range`` = 1.3 (PE and diversity),
    ``disturbance_range`` = 15 N (diversity only).
    """

    mass_log_range: float
    friction_range: float
    disturbance_range: float
    corrupt_stability_below: float
    rel_mass_tol_factor: float  # exp(tau * mass_log_range): the mass factor of the tolerance


def _dr_default_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "sim" / "dr" / DR_DEFAULT_FILE
        if candidate.is_file():
            return candidate
    raise EvalConfigError("configs/sim/dr/default.yaml not found above this module")


def _bounds(params: dict[str, Any], name: str) -> tuple[float, float]:
    entry = params.get(name)
    if not isinstance(entry, dict):
        raise EvalConfigError(f"configs/sim/dr/default.yaml has no entry {name!r}")
    spec = cast("dict[str, Any]", entry)
    try:
        return float(spec["low"]), float(spec["high"])
    except (KeyError, TypeError, ValueError) as exc:
        raise EvalConfigError(
            f"configs/sim/dr/default.yaml: {name!r} has no numeric bounds"
        ) from exc


def load_spans(tier1: Tier1Config, tau: float, dr_path: Path | str | None = None) -> Spans:
    """Spans of the corpus rules: PE spans and the threshold from ``tier1`` (labels.yaml), the
    diversity spans from the DR bounds (``configs/sim/dr/default.yaml``)."""
    target = Path(dr_path) if dr_path is not None else _dr_default_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise EvalConfigError(f"cannot read {target.name}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(cast("dict[str, Any]", raw).get("params"), dict):
        raise EvalConfigError("configs/sim/dr/default.yaml has no 'params' mapping")
    params = cast("dict[str, Any]", cast("dict[str, Any]", raw)["params"])
    m_lo, m_hi = _bounds(params, "object_mass_kg")
    f_lo, f_hi = _bounds(params, "surface_friction")
    d_lo, d_hi = _bounds(params, "disturbance_force_n")
    sim = tier1.rules.sim_config_match
    dr_mass = math.log(m_hi / m_lo)
    dr_friction = f_hi - f_lo
    if not (
        math.isclose(dr_mass, sim.mass_log_range, rel_tol=1e-9)
        and math.isclose(dr_friction, sim.friction_range, rel_tol=1e-9)
    ):
        raise EvalConfigError(
            "the DR bounds of configs/sim/dr/default.yaml disagree with the Tier 1 sim rule spans "
            "of labels.yaml (ADR-0009 D3 says they are the same constants)"
        )
    return Spans(
        mass_log_range=sim.mass_log_range,
        friction_range=sim.friction_range,
        disturbance_range=d_hi - d_lo,
        corrupt_stability_below=tier1.rules.training_data_mining.corrupt_stability_below,
        rel_mass_tol_factor=math.exp(tau * sim.mass_log_range),
    )
