"""LightGBM LambdaMART training of one ranking profile, the model artifact and evaluation.

Determinism (CLAUDE.md invariant 9): every LightGBM seed derives from ``cfg.seed``, and
``deterministic=True`` + ``force_row_wise=True`` are always set. With a FIXED ``num_threads`` two
runs on the same data and config give the same model text and the same metrics; the thread count
is part of the artifact sidecar, because histogram summation order (and so the last bits of the
leaf values) can depend on it. ``time_budget_sec`` (wall clock) is the one non-reproducible knob
and is reported as ``stopped_by_budget``.

Split safety: ``train_profile`` calls :func:`assert_no_episode_leak` first, fits only on the
``train`` rows, early-stops and selects among the config-search candidates on the ``val`` rows
and only REPORTS ``test`` metrics (the test rows never reach LightGBM).

Artifact: ``model.txt`` (LightGBM text model, truncated at the best iteration) + ``model.json``
(sidecar: profile, feature names/order, ``feature_spec_hash``, objective, trainer config and its
hash, dataset fingerprint, seed, threads, metrics, mask). Serving parity (online features -> this
model's scores equal the offline ones within 1e-6) is checked by P3-09, not here.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._labels.tier1_splits import SPLITS, Split
from robosearch.ltr._training.config import (
    LGBMParams,
    TrainerConfig,
    config_payload,
    config_sha256,
    resolve_num_threads,
)
from robosearch.ltr._training.dataset import (
    TrainingSet,
    TrainingSetError,
    assert_no_episode_leak,
)
from robosearch.ltr._training.metrics import evaluate_baseline, evaluate_scores
from robosearch.schemas.ltr import RankingProfile, feature_names, feature_spec_hash

__all__ = [
    "AblationResult",
    "ModelArtifactError",
    "TrainedModel",
    "evaluate",
    "train_profile",
    "train_with_ablation",
]

SIDECAR_SCHEMA: Final[str] = "robosearch-ltr-model-v1"
MODEL_FILE: Final[str] = "model.txt"
SIDECAR_FILE: Final[str] = "model.json"
F64 = NDArray[np.float64]
_SEED_MOD: Final[int] = 2**31 - 1


class ModelArtifactError(ValueError):
    """The model artifact is missing, malformed or built against another FEATURE_SPEC."""


@dataclass(frozen=True, eq=False)
class TrainedModel:
    """A fitted per-profile ranker plus everything needed to audit and reload it."""

    booster: lgb.Booster
    profile: RankingProfile
    feature_names: tuple[str, ...]
    used_features: tuple[str, ...]
    mask: tuple[str, ...]
    config: TrainerConfig
    config_sha256: str
    dataset_fingerprint: str
    spec_hash: str
    seed: int
    num_threads: int
    best_iteration: int
    metrics: dict[str, dict[str, float]]
    baseline_metrics: dict[str, dict[str, float]]
    search_results: tuple[dict[str, Any], ...] = ()
    chosen_params: Mapping[str, Any] | None = None
    stopped_by_budget: bool = False

    def predict(self, X: F64, *, num_threads: int | None = None) -> F64:
        """Scores (higher = better) of rows in FEATURE_SPEC column order; shape ``(n,)``."""
        x = np.asarray(X, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError(f"X must have shape (n, {len(self.feature_names)}), got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("X has non-finite values")
        cols = [self.feature_names.index(f) for f in self.used_features]
        out = self.booster.predict(  # pyright: ignore[reportUnknownMemberType]
            x[:, cols], num_threads=num_threads or self.num_threads
        )
        return np.asarray(out, dtype=np.float64)

    def model_text(self) -> str:
        """The LightGBM text model (identical text <=> identical model)."""
        return self.booster.model_to_string()

    def feature_importance(self) -> dict[str, float]:
        """Total split gain per used feature."""
        gain = self.booster.feature_importance(importance_type="gain")  # pyright: ignore[reportUnknownMemberType]
        return {f: float(g) for f, g in zip(self.used_features, gain, strict=True)}

    def sidecar(self) -> dict[str, Any]:
        """JSON-able description of the model (no absolute paths, no secrets)."""
        return {
            "schema": SIDECAR_SCHEMA,
            "profile": self.profile.value,
            "feature_names": list(self.feature_names),
            "used_features": list(self.used_features),
            "mask": list(self.mask),
            "feature_spec_hash": self.spec_hash,
            "objective": self.config.objective,
            "trainer_config": config_payload(self.config),  # no mlflow store path
            "trainer_config_sha256": self.config_sha256,
            "dataset_fingerprint": self.dataset_fingerprint,
            "seed": self.seed,
            "num_threads": self.num_threads,
            "best_iteration": self.best_iteration,
            "chosen_params": dict(self.chosen_params or {}),
            "search_results": list(self.search_results),
            "stopped_by_budget": self.stopped_by_budget,
            "metrics": self.metrics,
            "baseline_metrics": self.baseline_metrics,
            "lightgbm_version": lgb.__version__,
        }

    def save(self, directory: Path | str) -> Path:
        """Write ``model.txt`` + ``model.json`` into ``directory`` (created) and return it."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / MODEL_FILE).write_text(self.model_text(), encoding="utf-8")
        (out / SIDECAR_FILE).write_text(
            json.dumps(self.sidecar(), sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return out

    @classmethod
    def load(cls, directory: Path | str) -> TrainedModel:
        """Reload an artifact; refuses one built against another FEATURE_SPEC."""
        src = Path(directory)
        try:
            side = json.loads((src / SIDECAR_FILE).read_text(encoding="utf-8"))
            text = (src / MODEL_FILE).read_text(encoding="utf-8")
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelArtifactError(f"cannot read model artifact: {exc}") from exc
        if not isinstance(side, dict) or side.get("schema") != SIDECAR_SCHEMA:  # pyright: ignore[reportUnknownMemberType]
            raise ModelArtifactError("unknown model sidecar schema")
        data: dict[str, Any] = side  # pyright: ignore[reportUnknownVariableType]
        if data.get("feature_spec_hash") != feature_spec_hash():
            raise ModelArtifactError("model was trained against another FEATURE_SPEC; retrain it")
        if tuple(data.get("feature_names", ())) != feature_names():
            raise ModelArtifactError("model feature names/order differ from FEATURE_SPEC")
        cfg = TrainerConfig.model_validate(data["trainer_config"])
        if config_sha256(cfg) != data["trainer_config_sha256"]:
            raise ModelArtifactError("trainer config hash mismatch: the sidecar was altered")
        return cls(
            booster=lgb.Booster(model_str=text),
            profile=RankingProfile(data["profile"]),
            feature_names=tuple(data["feature_names"]),
            used_features=tuple(data["used_features"]),
            mask=tuple(data["mask"]),
            config=cfg,
            config_sha256=data["trainer_config_sha256"],
            dataset_fingerprint=data["dataset_fingerprint"],
            spec_hash=data["feature_spec_hash"],
            seed=int(data["seed"]),
            num_threads=int(data["num_threads"]),
            best_iteration=int(data["best_iteration"]),
            metrics=data["metrics"],
            baseline_metrics=data["baseline_metrics"],
            search_results=tuple(data.get("search_results", ())),
            chosen_params=data.get("chosen_params"),
            stopped_by_budget=bool(data.get("stopped_by_budget", False)),
        )


def evaluate(model: TrainedModel, ts: TrainingSet, split: Split) -> dict[str, float]:
    """Metrics of ``model`` on one split of ``ts`` (keys as ``evaluate_scores``)."""
    if ts.spec_hash != model.spec_hash:
        raise ValueError("training set and model were built against different FEATURE_SPECs")
    return evaluate_scores(ts, model.predict(ts.X), split, model.config)


# ------------------------------------------------------------------------------------ training
class _ValStopper:
    """Early stopping on val NDCG@k that always reports the best iteration.

    Raises ``EarlyStopException`` (a) when the metric did not improve for ``patience`` rounds,
    (b) when the wall-clock deadline passed, (c) on the last round, so ``best_iteration`` is the
    argmax of the val metric in every case (LightGBM's own callback reports the last iteration
    when it never trips).
    """

    order = 30
    before_iteration = False

    def __init__(self, metric: str, patience: int, deadline: float | None) -> None:
        self.metric = metric
        self.patience = patience
        self.deadline = deadline
        self.best = -np.inf
        self.best_iter = 0
        self.best_list: list[Any] = []
        self.budget_hit = False

    def __call__(self, env: lgb.callback.CallbackEnv) -> None:
        results = env.evaluation_result_list or []
        for entry in results:
            if entry[0] == "valid" and entry[1] == self.metric:
                value = float(entry[2])
                if value > self.best:
                    self.best, self.best_iter, self.best_list = value, env.iteration, list(results)
                break
        else:
            raise RuntimeError(f"validation metric {self.metric!r} was not evaluated")
        if env.iteration - self.best_iter >= self.patience:
            raise lgb.callback.EarlyStopException(self.best_iter, self.best_list)
        if self.deadline is not None and time.monotonic() > self.deadline:
            self.budget_hit = True
            raise lgb.callback.EarlyStopException(self.best_iter, self.best_list)
        if env.iteration == env.end_iteration - 1:
            raise lgb.callback.EarlyStopException(self.best_iter, self.best_list)


def _candidate_params(cfg: TrainerConfig) -> list[LGBMParams]:
    """Base params (index 0) + seeded distinct draws from ``cfg.search.space`` (order fixed)."""
    base = cfg.params
    out = [base]
    n_extra = cfg.search.max_configs - 1
    if n_extra <= 0:
        return out
    keys = sorted(cfg.search.space)
    combos = list(itertools.product(*(cfg.search.space[k] for k in keys)))
    candidates = [
        merged
        for combo in combos
        if (
            merged := LGBMParams.model_validate(
                {**base.model_dump(), **dict(zip(keys, combo, strict=True))}
            )
        )
        != base
    ]
    # dedupe preserving order
    unique: list[LGBMParams] = []
    for c in candidates:
        if c not in unique:
            unique.append(c)
    rng = np.random.default_rng(cfg.search.seed)
    picks = rng.choice(len(unique), size=min(n_extra, len(unique)), replace=False)
    return out + [unique[int(i)] for i in picks]


def _lgb_params(
    cfg: TrainerConfig, hp: LGBMParams, num_threads: int, monotone: list[int] | None
) -> dict[str, Any]:
    seed = cfg.seed
    p: dict[str, Any] = {
        "objective": cfg.objective,
        "metric": "ndcg",
        "eval_at": list(cfg.eval_at),
        "verbosity": -1,
        "num_threads": num_threads,
        "deterministic": True,
        "force_row_wise": True,
        "seed": seed,
        "bagging_seed": (seed + 1) % _SEED_MOD,
        "feature_fraction_seed": (seed + 2) % _SEED_MOD,
        "data_random_seed": (seed + 3) % _SEED_MOD,
        "extra_seed": (seed + 4) % _SEED_MOD,
        "objective_seed": (seed + 5) % _SEED_MOD,
        "drop_seed": (seed + 6) % _SEED_MOD,
        "feature_pre_filter": False,
        "learning_rate": hp.learning_rate,
        "num_leaves": hp.num_leaves,
        "min_data_in_leaf": hp.min_data_in_leaf,
        "min_sum_hessian_in_leaf": hp.min_sum_hessian_in_leaf,
        "feature_fraction": hp.feature_fraction,
        "bagging_fraction": hp.bagging_fraction,
        "bagging_freq": hp.bagging_freq,
        "lambda_l1": hp.lambda_l1,
        "lambda_l2": hp.lambda_l2,
        "min_gain_to_split": hp.min_gain_to_split,
        "max_bin": hp.max_bin,
        "max_depth": hp.max_depth,
    }
    if cfg.objective == "lambdarank":
        p["label_gain"] = list(cfg.label_gain)
        p["lambdarank_truncation_level"] = hp.lambdarank_truncation_level
        p["lambdarank_norm"] = hp.lambdarank_norm
    if monotone is not None:
        p["monotone_constraints"] = monotone
        p["monotone_constraints_method"] = "basic"
    return p


def _validate_mask(mask: Iterable[str]) -> tuple[str, ...]:
    names = set(feature_names())
    given = sorted(set(mask))
    unknown = [m for m in given if m not in names]
    if unknown:
        raise ValueError(f"feature_mask names unknown features: {unknown}")
    if len(given) >= len(names):
        raise ValueError("feature_mask removes every feature")
    return tuple(given)


def train_profile(
    ts: TrainingSet,
    profile: RankingProfile,
    cfg: TrainerConfig,
    *,
    feature_mask: Iterable[str] = (),
) -> TrainedModel:
    """Fit the LambdaMART model of ``profile`` on the ``train`` rows of ``ts``.

    ``feature_mask`` lists features set aside (columns dropped before fitting; ``predict`` still
    takes the full FEATURE_SPEC matrix): the leakage-ablation run of the label-leakage guard
    (CLAUDE.md 4.6). The profile's training exclusion (``cfg.feature_exclusions``, ADR-0019 D-7)
    is always added, so the model's ``mask`` is the union of both; the full model's mask is
    therefore the exclusion and the twin's is exclusion plus ablation. Raises
    :class:`SplitLeakError` if the split is not leak-free and :class:`TrainingSetError` if train or
    val has no rows.
    """
    started = time.monotonic()
    assert_no_episode_leak(ts)
    mask = _validate_mask((*feature_mask, *cfg.exclusion_for(profile)))
    used = tuple(f for f in feature_names() if f not in mask)
    cols = [feature_names().index(f) for f in used]
    tr, va = ts.select(ts.split_mask("train")), ts.select(ts.split_mask("val"))
    if tr.n_rows == 0:
        raise TrainingSetError("train split is empty")
    if va.n_rows == 0:
        raise TrainingSetError("val split is empty: early stopping and config search need it")
    num_threads = resolve_num_threads(cfg)
    constraints = cfg.monotone_constraints.get(profile.value, {})
    monotone = (
        [constraints.get(f, 0) for f in used] if any(f in constraints for f in used) else None
    )
    metric = f"ndcg@{cfg.early_stopping_at}"
    deadline = None if cfg.time_budget_sec is None else started + cfg.time_budget_sec

    best: tuple[float, int, lgb.Booster, LGBMParams, int, bool] | None = None
    results: list[dict[str, Any]] = []
    budget_hit = False
    for idx, hp in enumerate(_candidate_params(cfg)):
        if idx > 0 and deadline is not None and time.monotonic() > deadline:
            budget_hit = True
            break
        params = _lgb_params(cfg, hp, num_threads, monotone)
        train_set = lgb.Dataset(
            tr.X[:, cols],
            label=tr.y,
            weight=tr.weights,
            group=tr.group_sizes(),
            feature_name=list(used),
            params={"max_bin": hp.max_bin, "feature_pre_filter": False, "verbosity": -1},
            free_raw_data=False,
        )
        val_set = lgb.Dataset(
            va.X[:, cols],
            label=va.y,
            weight=va.weights,
            group=va.group_sizes(),
            feature_name=list(used),
            reference=train_set,
            free_raw_data=False,
        )
        stopper = _ValStopper(metric, cfg.early_stopping_rounds, deadline)
        booster = lgb.train(  # pyright: ignore[reportUnknownMemberType]
            params,
            train_set,
            num_boost_round=cfg.num_boost_round,
            valid_sets=[val_set],
            valid_names=["valid"],
            callbacks=[stopper],
        )
        best_iter = int(stopper.best_iter) + 1
        budget_hit = budget_hit or stopper.budget_hit
        results.append(
            {
                "index": idx,
                "params": hp.model_dump(),
                f"val_{metric}": float(stopper.best),
                "best_iteration": best_iter,
            }
        )
        if best is None or stopper.best > best[0]:
            best = (float(stopper.best), best_iter, booster, hp, idx, stopper.budget_hit)
        if budget_hit:
            break
    assert best is not None
    _, best_iter, booster, hp, _, _ = best
    text = booster.model_to_string(num_iteration=best_iter)  # pyright: ignore[reportUnknownMemberType]
    final = lgb.Booster(model_str=text)

    split_metrics: dict[str, dict[str, float]] = {}
    base_metrics: dict[str, dict[str, float]] = {}
    model = TrainedModel(
        booster=final,
        profile=profile,
        feature_names=feature_names(),
        used_features=used,
        mask=mask,
        config=cfg,
        config_sha256=config_sha256(cfg),
        dataset_fingerprint=ts.fingerprint(),
        spec_hash=feature_spec_hash(),
        seed=cfg.seed,
        num_threads=num_threads,
        best_iteration=best_iter,
        metrics=split_metrics,
        baseline_metrics=base_metrics,
        search_results=tuple(results),
        chosen_params=hp.model_dump(),
        stopped_by_budget=budget_hit,
    )
    scores = model.predict(ts.X)
    for sp in SPLITS:
        if ts.n_queries(sp):
            split_metrics[sp] = evaluate_scores(ts, scores, sp, cfg)
            base_metrics[sp] = evaluate_baseline(ts, sp, cfg)
    return model


@dataclass(frozen=True, eq=False)
class AblationResult:
    """The ``full`` model and the ``masked`` one (leakage-ablation features set aside)."""

    profile: RankingProfile
    mask: tuple[str, ...]
    full: TrainedModel
    masked: TrainedModel

    def test_ndcg_drop(self, split: Split = "test") -> float:
        """``full - masked`` NDCG@k (k = ``early_stopping_at``); a large drop = rule relearnt."""
        key = f"ndcg@{self.full.config.early_stopping_at}"
        return self.full.metrics[split][key] - self.masked.metrics[split][key]


def train_with_ablation(
    ts: TrainingSet,
    profile: RankingProfile,
    cfg: TrainerConfig,
    mask: Iterable[str] | None = None,
) -> AblationResult:
    """Train ``profile`` twice, with all features and with ``mask`` set aside.

    ``mask`` defaults to the label-leakage report's ablation mask of the profile
    (``ablation_feature_mask``); an empty mask means the report found no direct leak and the
    ``masked`` model is the ``full`` one. ``AblationResult.mask`` is the ablation mask itself;
    a training exclusion of ``cfg`` is applied to both models by :func:`train_profile` (the
    twin's own mask is then exclusion union ablation).
    """
    chosen = tuple(sorted(ablation_feature_mask(profile))) if mask is None else tuple(mask)
    full = train_profile(ts, profile, cfg)
    masked = train_profile(ts, profile, cfg, feature_mask=chosen) if chosen else full
    return AblationResult(profile=profile, mask=_validate_mask(chosen), full=full, masked=masked)
