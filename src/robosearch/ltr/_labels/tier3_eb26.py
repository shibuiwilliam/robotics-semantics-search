"""Experiment E-B26 (ADR-0008 D-7): which IPS weighting works under LightGBM lambdarank?

Hermetic and synthetic (no lake, no index, no model weights; single LightGBM thread). The
generator, the variants, the metric and the accept criterion are the ones fixed in the ADR before
the experiment ran; the weighting itself is ``tier3_weights.apply_weighting``, the code the Tier 3
builder uses.

Per seed ``s``: ``rng = np.random.default_rng([8, s])``, drawn in the order train queries, click
uniforms, val queries, test queries, so conditions that differ only in ``eta`` share all draws.
The logging ranker sorts the 30 candidates by ``x4`` and shows the top 10 (ranks 1..10). Inside a
training group the displayed rows keep their candidate index order (neither the display order nor
the grade decides LightGBM's tie order). ``Oracle`` trains on exactly the rows of the click-usable
queries with the true grades and no weights.

Order of computation (the ADR's pre-registration): Oracle and S0 of the main condition first; S1
to S3 only if ``mean(Oracle - S0) >= 0.02``; the sensitivity conditions last (reported, never
deciding).

Run: ``OMP_NUM_THREADS=1 uv run --no-sync python -m robosearch.ltr._labels.tier3_eb26
--out data/reports/p4-eb26``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal

import lightgbm as lgb
import numpy as np
from numpy.typing import ArrayLike, NDArray

from robosearch.ltr._labels.tier3_clicks import ClickModel, action_grades, simulate_actions
from robosearch.ltr._labels.tier3_config import (
    SCHEMES,
    Scheme,
    Tier3Config,
    config_sha256,
    load_tier3_config,
)
from robosearch.ltr._labels.tier3_weights import apply_weighting
from robosearch.ltr._training.config import TrainerConfig, load_trainer_config
from robosearch.ltr._training.config import config_sha256 as trainer_config_sha256
from robosearch.ltr._training.dataset import TrainingSet
from robosearch.ltr._training.metrics import ndcg_at_k
from robosearch.ltr._training.model import train_profile
from robosearch.schemas.ltr import RankingProfile, feature_names

__all__ = [
    "CONDITIONS",
    "MAIN",
    "Condition",
    "Decision",
    "DeltaStat",
    "EB26Spec",
    "SeedData",
    "decide",
    "experiment_trainer_config",
    "make_seed_data",
    "paired_delta",
    "run_eb26",
    "train_variant",
]

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

REPORT_SCHEMA: Final[str] = "robosearch-eb26-v1"
PROFILE: Final[RankingProfile] = RankingProfile.scene_discovery
GRADE_P: Final[tuple[float, ...]] = (0.55, 0.20, 0.12, 0.08, 0.05)
N_COLUMNS: Final[int] = 6
LOGGING_COLUMN: Final[int] = 3  # x4: the weak signal the logging ranker sorts by
METRIC_K: Final[int] = 10
INFORMATIVE_MIN: Final[float] = 0.02
VALID_MIN: Final[float] = 0.005
BOOTSTRAP_B: Final[int] = 10_000
BOOTSTRAP_SEED: Final[tuple[int, int]] = (8, 26)
VARIANTS: Final[tuple[str, ...]] = ("Oracle", *SCHEMES)


@dataclass(frozen=True, slots=True)
class EB26Spec:
    """Sizes of the experiment (defaults: the ADR's; smaller values only for tests)."""

    n_seeds: int = 20
    n_candidates: int = 30
    n_display: int = 10
    n_train: int = 2000
    n_val: int = 500
    n_test: int = 2000


@dataclass(frozen=True, slots=True)
class Condition:
    name: str
    eta_true: float
    eta_assumed: float


MAIN: Final[Condition] = Condition("main", 1.0, 1.0)
CONDITIONS: Final[tuple[Condition, ...]] = (
    MAIN,
    Condition("eta_true_0.5", 0.5, 0.5),
    Condition("eta_true_1.5", 1.5, 1.5),
    Condition("assumed_eta_minus_0.5", 1.0, 0.5),
    Condition("assumed_eta_plus_0.5", 1.0, 1.5),
)


@dataclass(frozen=True, slots=True, eq=False)
class _Queries:
    grades: I64  # shape: (n, C), true grades
    x: F64  # shape: (n, C, 6)


@dataclass(frozen=True, slots=True, eq=False)
class SeedData:
    """One seed: the usable click-labelled sessions (displayed rows) plus val and test queries."""

    seed: int
    n_sessions: int
    x_shown: F64  # shape: (u, D, 6), usable sessions, rows in candidate index order
    ranks: I64  # shape: (u, D), displayed rank of every row
    true_grades: I64  # shape: (u, D)
    click_grades: I64  # shape: (u, D)
    val: _Queries
    test: _Queries

    @property
    def n_usable(self) -> int:
        return int(self.click_grades.shape[0])


def _draw_queries(rng: np.random.Generator, n: int, c: int) -> _Queries:
    grades = rng.choice(len(GRADE_P), size=(n, c), p=GRADE_P).astype(np.int64)
    z = rng.standard_normal((n, c, N_COLUMNS))
    r = grades.astype(np.float64) / 4.0
    x = np.stack(
        (
            r + 0.35 * z[..., 0],
            r + 0.50 * z[..., 1],
            z[..., 2],
            0.3 * r + 0.50 * z[..., 3],
            z[..., 4],
            z[..., 5],
        ),
        axis=-1,
    )
    return _Queries(grades=grades, x=x)


def make_seed_data(seed: int, spec: EB26Spec, eta_true: float, cfg: Tier3Config) -> SeedData:
    """The data of one seed under ``eta_true`` (D-9 clicks, D-3 labels)."""
    rng = np.random.default_rng([8, seed])
    train = _draw_queries(rng, spec.n_train, spec.n_candidates)
    shown = np.argsort(-train.x[..., LOGGING_COLUMN], axis=1, kind="stable")[:, : spec.n_display]
    # rows of a group in candidate index order; `ranks` keeps each row's displayed position
    by_index = np.argsort(shown, axis=1, kind="stable")
    candidates = np.take_along_axis(shown, by_index, axis=1)
    ranks = (by_index + 1).astype(np.int64)
    true_grades = np.take_along_axis(train.grades, candidates, axis=1)
    x_shown = np.take_along_axis(train.x, candidates[..., None], axis=1)
    actions = simulate_actions(true_grades, ranks, rng, ClickModel(eta_true=eta_true))
    clicks = action_grades(actions, cfg.grades)
    usable = clicks.max(axis=1) != clicks.min(axis=1)
    val = _draw_queries(rng, spec.n_val, spec.n_candidates)
    test = _draw_queries(rng, spec.n_test, spec.n_candidates)
    return SeedData(
        seed=seed,
        n_sessions=spec.n_train,
        x_shown=x_shown[usable],
        ranks=ranks[usable],
        true_grades=true_grades[usable],
        click_grades=clicks[usable],
        val=val,
        test=test,
    )


def _full_matrix(columns: F64) -> F64:
    """``(m, 6)`` experiment columns in the first six FEATURE_SPEC columns, all others 0."""
    out = np.zeros((columns.shape[0], len(feature_names())), dtype=np.float64)
    out[:, :N_COLUMNS] = columns
    return out


def _training_set(
    data: SeedData, variant: str, eta_assumed: float, floor: float, label_gain: Sequence[int]
) -> tuple[TrainingSet, dict[str, Any] | None]:
    u, d = data.click_grades.shape
    x = data.x_shown.reshape(u * d, N_COLUMNS)
    summary: dict[str, Any] | None = None
    if variant == "Oracle":
        rows = np.arange(u * d, dtype=np.int64)
        labels = data.true_grades.reshape(-1)
        weights = np.ones(rows.size, dtype=np.float64)
        subgroup = np.full(rows.size, -1, dtype=np.int64)
        query = np.repeat(np.arange(u, dtype=np.int64), d)
    else:
        weighted = apply_weighting(
            np.full(u, d, dtype=np.int64),
            data.click_grades.reshape(-1),
            data.ranks.reshape(-1),
            scheme=_scheme_of(variant),
            eta=eta_assumed,
            floor=floor,
            label_gain=label_gain,
        )
        rows, weights = weighted.rows, weighted.weight
        subgroup, query = weighted.subgroup, weighted.query
        labels = data.click_grades.reshape(-1)[rows]
        summary = weighted.summary.to_json()
    n_val, c = data.val.grades.shape
    train_q = [
        f"tr{q}" if s < 0 else f"tr{q}#{s}"
        for q, s in zip(query.tolist(), subgroup.tolist(), strict=True)
    ]
    val_q = [f"va{q}" for q in range(n_val) for _ in range(c)]
    train_e = [f"tr{r // d}c{r % d}" for r in rows.tolist()]
    val_e = [f"va{q}c{k}" for q in range(n_val) for k in range(c)]
    ts = TrainingSet(
        X=_full_matrix(np.concatenate((x[rows], data.val.x.reshape(n_val * c, N_COLUMNS)))),
        y=np.concatenate((labels, data.val.grades.reshape(-1))),
        query_ids=np.asarray(train_q + val_q, dtype=np.str_),
        episode_ids=np.asarray(train_e + val_e, dtype=np.str_),
        splits=np.asarray(["train"] * rows.size + ["val"] * (n_val * c), dtype=np.str_),
        weights=np.concatenate((weights, np.ones(n_val * c))),
    )
    return ts, summary


def _scheme_of(variant: str) -> Scheme:
    for scheme in SCHEMES:
        if scheme == variant:
            return scheme
    raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")


def experiment_trainer_config(base: TrainerConfig | None = None) -> TrainerConfig:
    """``configs/ltr/trainer.yaml`` with ``search.max_configs: 1`` and ``num_threads: 1``."""
    cfg = base or load_trainer_config()
    return cfg.model_copy(
        update={"num_threads": 1, "search": cfg.search.model_copy(update={"max_configs": 1})}
    )


def train_variant(
    data: SeedData,
    variant: str,
    *,
    eta_assumed: float,
    trainer_cfg: TrainerConfig,
    floor: float,
) -> dict[str, Any]:
    """Train one variant on one seed; test NDCG@10 (gain ``2^g - 1``) on the true grades."""
    ts, summary = _training_set(data, variant, eta_assumed, floor, trainer_cfg.label_gain)
    model = train_profile(ts, PROFILE, trainer_cfg)
    n_test, c = data.test.grades.shape
    scores = model.predict(_full_matrix(data.test.x.reshape(n_test * c, N_COLUMNS)))
    by_query = scores.reshape(n_test, c)
    grades = {f"{q:05d}": data.test.grades[q] for q in range(n_test)}
    ndcg = ndcg_at_k(
        grades, {f"{q:05d}": by_query[q] for q in range(n_test)}, METRIC_K, "exponential"
    )
    train_mask = ts.split_mask("train")
    return {
        "test_ndcg@10": ndcg,
        "val_ndcg@10": model.metrics["val"]["ndcg@10"],
        "best_iteration": model.best_iteration,
        "train_rows": int(train_mask.sum()),
        "train_groups": ts.n_queries("train"),
        "weights": summary,
    }


# ------------------------------------------------------------------------------------ decision
@dataclass(frozen=True, slots=True)
class DeltaStat:
    """Paired per-seed differences with their 95 % percentile bootstrap interval."""

    mean: float
    ci_low: float
    ci_high: float


def paired_delta(a: ArrayLike, b: ArrayLike) -> DeltaStat:
    """``a - b`` per seed; B = 10,000 resamples of the deltas, ``default_rng([8, 26])``."""
    deltas = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if deltas.ndim != 1 or deltas.size < 1:
        raise ValueError("need one value per seed for both variants")
    rng = np.random.default_rng(list(BOOTSTRAP_SEED))
    index = rng.integers(0, deltas.size, size=(BOOTSTRAP_B, deltas.size))
    low, high = np.percentile(deltas[index].mean(axis=1), (2.5, 97.5))
    return DeltaStat(float(deltas.mean()), float(low), float(high))


@dataclass(frozen=True, slots=True)
class Decision:
    """The ADR-0008 D-7 accept criterion applied to per-seed test NDCG@10 values."""

    status: Literal["chosen", "no_valid_scheme", "not_informative"]
    choice: str | None
    oracle_minus_s0: DeltaStat
    vs_s0: Mapping[str, DeltaStat]
    valid: Mapping[str, bool]
    vs_s2: Mapping[str, DeltaStat]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def decide(ndcg: Mapping[str, Sequence[float]]) -> Decision:
    """Apply the accept criterion to ``{variant: per-seed values}`` (Oracle, S0..S3)."""
    oracle = paired_delta(ndcg["Oracle"], ndcg["S0"])
    schemes = ("S1", "S2", "S3")
    if not oracle.mean >= INFORMATIVE_MIN:
        return Decision("not_informative", None, oracle, {}, {}, {})
    vs_s0 = {s: paired_delta(ndcg[s], ndcg["S0"]) for s in schemes}
    valid = {s: d.mean >= VALID_MIN and d.ci_low > 0.0 for s, d in vs_s0.items()}
    vs_s2 = {t: paired_delta(ndcg[t], ndcg["S2"]) for t in ("S1", "S3")}
    mean = {s: float(np.mean(ndcg[s])) for s in schemes}
    choice: str | None
    if valid["S2"]:
        better = [t for t in ("S1", "S3") if valid[t] and vs_s2[t].ci_low > 0.0]
        choice = max(better, key=lambda t: mean[t]) if better else "S2"
    else:
        others = [s for s in schemes if valid[s]]
        choice = max(others, key=lambda s: mean[s]) if others else None
    status = "chosen" if choice is not None else "no_valid_scheme"
    return Decision(status, choice, oracle, vs_s0, valid, vs_s2)


# ------------------------------------------------------------------------------------- driver
def _run_condition(
    condition: Condition,
    variants: Sequence[str],
    spec: EB26Spec,
    cfg: Tier3Config,
    trainer_cfg: TrainerConfig,
    log: Callable[[str], None],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seed in range(spec.n_seeds):
        data = make_seed_data(seed, spec, condition.eta_true, cfg)
        entry: dict[str, Any] = {
            "seed": seed,
            "n_sessions": data.n_sessions,
            "n_usable": data.n_usable,
            "variants": {},
        }
        for variant in variants:
            entry["variants"][variant] = train_variant(
                data,
                variant,
                eta_assumed=condition.eta_assumed,
                trainer_cfg=trainer_cfg,
                floor=cfg.propensity.floor,
            )
        log(
            f"{condition.name} seed {seed:2d} usable {data.n_usable} "
            + " ".join(f"{v}={entry['variants'][v]['test_ndcg@10']:.4f}" for v in variants)
        )
        out.append(entry)
    return out


def _values(seeds: Sequence[Mapping[str, Any]], variant: str) -> list[float]:
    return [float(s["variants"][variant]["test_ndcg@10"]) for s in seeds]


def _summary(seeds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ndcg = {v: _values(seeds, v) for v in VARIANTS}
    return {
        "mean_test_ndcg@10": {v: float(np.mean(ndcg[v])) for v in VARIANTS},
        "criterion": decide(ndcg).to_json(),
    }


def run_eb26(
    spec: EB26Spec | None = None,
    *,
    conditions: Sequence[Condition] = CONDITIONS,
    tier3_cfg: Tier3Config | None = None,
    trainer_cfg: TrainerConfig | None = None,
    log: Callable[[str], None] = lambda _: None,
    stage1_sink: Callable[[dict[str, Any]], None] = lambda _: None,
) -> dict[str, Any]:
    """Run the experiment; ``conditions[0]`` is the deciding one and must be :data:`MAIN`.

    Returns the raw per-seed numbers, the summaries and ``decision``. If the main condition is
    not informative, S1 to S3 and the sensitivity conditions are not computed.
    """
    spec = spec or EB26Spec()
    cfg = tier3_cfg or load_tier3_config()
    trainer = experiment_trainer_config(trainer_cfg)
    if not conditions or conditions[0] != MAIN:
        raise ValueError("the first condition must be the main one")

    base = _run_condition(MAIN, ("Oracle", "S0"), spec, cfg, trainer, log)
    oracle = paired_delta(_values(base, "Oracle"), _values(base, "S0"))
    stage1 = {
        "stage": 1,
        "oracle_minus_s0": asdict(oracle),
        "informative": oracle.mean >= INFORMATIVE_MIN,
        "seeds": base,
    }
    stage1_sink(stage1)
    result: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "spec": asdict(spec),
        "profile": PROFILE.value,
        "floor": cfg.propensity.floor,
        "tier3_config_sha256_at_run": config_sha256(cfg),
        "trainer_config_sha256": trainer_config_sha256(trainer),
        "label_gain": list(trainer.label_gain),
        "conditions": {},
    }
    if not stage1["informative"]:
        result["decision"] = decide(
            {"Oracle": _values(base, "Oracle"), "S0": _values(base, "S0")}
        ).to_json()
        result["stage1"] = stage1
        return result

    ipw = _run_condition(MAIN, ("S1", "S2", "S3"), spec, cfg, trainer, log)
    main_seeds = _merge(base, ipw)
    result["conditions"][MAIN.name] = {
        **asdict(MAIN),
        **_summary(main_seeds),
        "seeds": main_seeds,
    }
    result["decision"] = result["conditions"][MAIN.name]["criterion"]
    for condition in conditions[1:]:
        if condition.eta_true == MAIN.eta_true:  # same data: Oracle and S0 do not use eta
            extra = _run_condition(condition, ("S1", "S2", "S3"), spec, cfg, trainer, log)
            seeds = _merge(base, extra)
        else:
            seeds = _run_condition(condition, VARIANTS, spec, cfg, trainer, log)
        result["conditions"][condition.name] = {
            **asdict(condition),
            **_summary(seeds),
            "seeds": seeds,
        }
    return result


def _merge(
    first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a, b in zip(first, second, strict=True):
        if a["seed"] != b["seed"] or a["n_usable"] != b["n_usable"]:
            raise RuntimeError("seed data of two stages differ: the generator is not deterministic")
        out.append({**a, "variants": {**a["variants"], **b["variants"]}})
    return out


def _dump(path: Path, payload: Mapping[str, Any]) -> str:
    blob = (json.dumps(payload, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_bytes(blob)
    os.replace(tmp, path)
    return hashlib.sha256(blob).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E-B26 (ADR-0008 D-7)")
    parser.add_argument("--out", required=True, type=Path, help="report directory (created)")
    args = parser.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(line: str) -> None:
        print(f"[{time.time() - started:7.1f}s] {line}", flush=True)

    def write_stage1(stage1: dict[str, Any]) -> None:
        log(f"stage1.json sha256 {_dump(out / 'stage1.json', stage1)}")

    result = run_eb26(log=log, stage1_sink=write_stage1)
    result["environment"] = {
        "python": platform.python_version(),
        "platform": f"{sys.platform}-{platform.machine()}",
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "num_threads": 1,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "wall_sec": round(time.time() - started, 1),
    }
    digest = _dump(out / "results.json", result)
    log(f"results.json sha256 {digest}")
    print(json.dumps(result["decision"], sort_keys=True, indent=1), flush=True)
    for name, condition in result["conditions"].items():
        print(name, json.dumps(condition["mean_test_ndcg@10"], sort_keys=True), flush=True)
    return 0 if result["decision"]["status"] == "chosen" else 3


if __name__ == "__main__":
    raise SystemExit(main())
