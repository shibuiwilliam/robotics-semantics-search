"""Public facade of the per-profile LightGBM LambdaMART trainer (CLAUDE.md 4.6, task P3-07).

L5 (``ltr``). One import point for the CLI, the ranking-eval harness and the retraining loop:

* :class:`TrainingSet` (+ ``from_frame`` / ``save`` / ``load``), :func:`assert_no_episode_leak`,
  :func:`group_kfold`: validated, leak-checked training data built from LOGGED features only;
* :func:`train_profile` / :func:`train_with_ablation`: deterministic LambdaMART per ranking
  profile with early stopping on the val split, a small seeded config search and the
  leakage-ablation (``full`` vs ``masked``) pair;
* :func:`ndcg_at_k`, :func:`mrr`, :func:`recall_at_k`, :func:`evaluate`,
  :func:`evaluate_baseline`, :func:`format_comparison`: model-vs-RRF reporting (the full
  multi-metric harness is owned by the evaluator, ADR-0009);
* :func:`log_run`, :func:`find_runs`, :func:`load_model`: local MLflow store;
* :class:`TrainedModel` ``save`` / ``load``: LightGBM text model + JSON sidecar.

Hyper-parameters, seeds, thresholds and budgets live in ``configs/ltr/trainer.yaml``.
"""

from __future__ import annotations

from robosearch.ltr._training.config import (
    LGBMParams,
    MlflowConfig,
    SearchConfig,
    TrainerConfig,
    TrainerConfigError,
    config_sha256,
    default_trainer_config_path,
    load_trainer_config,
    resolve_num_threads,
)
from robosearch.ltr._training.dataset import (
    SplitLeakError,
    TrainingSet,
    TrainingSetError,
    assert_no_episode_leak,
    group_kfold,
)
from robosearch.ltr._training.metrics import (
    baseline_scores,
    evaluate_baseline,
    evaluate_scores,
    format_comparison,
    mrr,
    ndcg_at_k,
    ndcg_query,
    rank_order,
    recall_at_k,
)
from robosearch.ltr._training.model import (
    AblationResult,
    ModelArtifactError,
    TrainedModel,
    evaluate,
    train_profile,
    train_with_ablation,
)
from robosearch.ltr._training.tracking import (
    RunSummary,
    experiment_name,
    find_runs,
    load_model,
    log_run,
    model_name,
)

__all__ = [
    "AblationResult",
    "LGBMParams",
    "MlflowConfig",
    "ModelArtifactError",
    "RunSummary",
    "SearchConfig",
    "SplitLeakError",
    "TrainedModel",
    "TrainerConfig",
    "TrainerConfigError",
    "TrainingSet",
    "TrainingSetError",
    "assert_no_episode_leak",
    "baseline_scores",
    "config_sha256",
    "default_trainer_config_path",
    "evaluate",
    "evaluate_baseline",
    "evaluate_scores",
    "experiment_name",
    "find_runs",
    "format_comparison",
    "group_kfold",
    "load_model",
    "load_trainer_config",
    "log_run",
    "model_name",
    "mrr",
    "ndcg_at_k",
    "ndcg_query",
    "rank_order",
    "recall_at_k",
    "resolve_num_threads",
    "train_profile",
    "train_with_ablation",
]
