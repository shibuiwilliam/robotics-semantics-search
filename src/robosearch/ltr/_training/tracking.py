"""Local MLflow tracking of LTR training runs (no server; imports mlflow lazily).

``log_run`` writes, into the store named by ``cfg.mlflow.tracking_uri`` (default
``file://<data_dir>/mlruns`` via ``Settings.mlflow_dir``; ``sqlite:///...`` also works):

* params: profile, objective, seed, threads, budgets, LightGBM hyper-parameters, the
  ``feature_spec_hash``, the dataset fingerprint, the trainer-config hash and the leakage mask;
* metrics: ``<split>_<metric>`` for the model and ``rrf_<split>_<metric>`` for the RRF baseline
  (``@`` becomes ``_at_`` because MLflow rejects it);
* the artifact directory ``model/`` (``model.txt`` + ``model.json``);
* tags ``robosearch.model_name = robosearch-ltr-<profile>`` and ``robosearch.stage`` (the version
  "stage" lives in tags only; no registry server features are needed).

:func:`tag_run_of_model` finds the run of a model (tag ``robosearch.model_sha256``, else profile,
dataset fingerprint and an empty leakage mask) and sets tags on it: the promotion gate mirrors its
decisions there (ADR-0013 D-8.5, D-13.5). The tags are a mirror, never an authority.

No absolute path is ever written into params or tags (:func:`_check_no_paths` fails the call).
MLflow >= 3.7 refuses the legacy file store unless ``MLFLOW_ALLOW_FILE_STORE=true``; the opt-in is
set for the duration of one call and restored afterwards (``sqlite:`` needs no opt-in).
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from robosearch.ltr._training.config import TrainerConfig
from robosearch.ltr._training.dataset import TrainingSet
from robosearch.ltr._training.model import TrainedModel
from robosearch.schemas.ltr import RankingProfile

__all__ = [
    "MODEL_SHA_TAG",
    "RunSummary",
    "experiment_name",
    "find_runs",
    "load_model",
    "log_run",
    "model_name",
    "tag_run_of_model",
]

MODEL_SHA_TAG: Final[str] = "robosearch.model_sha256"

_ENV: Final[str] = "MLFLOW_ALLOW_FILE_STORE"
_MODEL_DIR: Final[str] = "model"
_DRIVE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:[\\/]")


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    params: dict[str, str]
    metrics: dict[str, float]
    tags: dict[str, str]


def model_name(profile: RankingProfile | str) -> str:
    """``robosearch-ltr-<profile>`` (registered-model name recorded as a tag)."""
    return f"robosearch-ltr-{RankingProfile(profile).value}"


def experiment_name(cfg: TrainerConfig, profile: RankingProfile | str) -> str:
    return f"{cfg.mlflow.experiment_prefix}-{RankingProfile(profile).value}"


def _resolve_uri(cfg: TrainerConfig, tracking_uri: str | None) -> str:
    uri = tracking_uri or cfg.mlflow.tracking_uri
    if uri is None:
        from robosearch.settings import get_settings

        uri = get_settings().mlflow_dir.as_uri()
    if uri.split(":", 1)[0].lower() in {"http", "https", "databricks"}:
        raise ValueError("only local file:/sqlite: MLflow stores are supported (no server)")
    return uri


def _is_file_store(uri: str) -> bool:
    scheme = uri.split(":", 1)[0].lower() if ":" in uri else ""
    return scheme in ("", "file") or len(scheme) == 1  # plain path / drive letter


@contextlib.contextmanager
def _file_store_opt_in(uri: str) -> Generator[None]:
    if not _is_file_store(uri) or os.environ.get(_ENV) is not None:
        yield
        return
    os.environ[_ENV] = "true"
    try:
        yield
    finally:
        os.environ.pop(_ENV, None)


def _artifact_root(uri: str, name: str) -> str | None:
    """Explicit artifact location for sqlite stores (the default would be ``./mlartifacts``)."""
    if not uri.lower().startswith("sqlite:"):
        return None
    db = uri.split("sqlite:///", 1)[-1]
    return (Path(db).parent / "artifacts" / name).resolve().as_uri()


def _client(uri: str) -> Any:
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=uri)


def _experiment_id(client: Any, uri: str, name: str) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return str(exp.experiment_id)
    return str(client.create_experiment(name, artifact_location=_artifact_root(uri, name)))


def _check_no_paths(kv: Mapping[str, str]) -> None:
    for key, value in kv.items():
        if value.startswith(("/", "~", "file:", "sqlite:")) or _DRIVE.match(value):
            raise ValueError(f"refusing to log a path-like value for {key!r}")


def _metric_key(split: str, name: str, prefix: str = "") -> str:
    return f"{prefix}{split}_{name}".replace("@", "_at_")


def log_run(
    model: TrainedModel,
    ts: TrainingSet,
    *,
    tracking_uri: str | None = None,
    run_name: str | None = None,
    extra_tags: Mapping[str, str] | None = None,
) -> str:
    """Log ``model`` (trained on ``ts``) to the local MLflow store and return the run id."""
    if ts.fingerprint() != model.dataset_fingerprint:
        raise ValueError("training set is not the one the model was trained on (fingerprint)")
    cfg = model.config
    uri = _resolve_uri(cfg, tracking_uri)
    params: dict[str, str] = {
        "profile": model.profile.value,
        "objective": cfg.objective,
        "seed": str(model.seed),
        "num_threads": str(model.num_threads),
        "num_boost_round": str(cfg.num_boost_round),
        "early_stopping_rounds": str(cfg.early_stopping_rounds),
        "best_iteration": str(model.best_iteration),
        "feature_spec_hash": model.spec_hash,
        "dataset_fingerprint": model.dataset_fingerprint,
        "trainer_config_sha256": model.config_sha256,
        "leakage_mask": ",".join(model.mask) or "none",  # every feature the model never saw
        "training_exclusion": ",".join(cfg.exclusion_for(model.profile)) or "none",
        "n_used_features": str(len(model.used_features)),
        "n_rows": str(ts.n_rows),
        "stopped_by_budget": str(model.stopped_by_budget),
    }
    params.update({f"lgbm.{k}": str(v) for k, v in (model.chosen_params or {}).items()})
    tags = {
        "robosearch.model_name": model_name(model.profile),
        "robosearch.stage": cfg.mlflow.stage,
        "robosearch.profile": model.profile.value,
        "robosearch.feature_spec_hash": model.spec_hash,
        **(extra_tags or {}),
    }
    if run_name:
        tags["mlflow.runName"] = run_name
    _check_no_paths(params)
    _check_no_paths(tags)

    from mlflow.entities import Metric, Param, RunTag

    now_ms = int(time.time() * 1000)
    metrics: list[Any] = []
    for split, vals in model.metrics.items():
        metrics += [Metric(_metric_key(split, k), v, now_ms, 0) for k, v in vals.items()]
    for split, vals in model.baseline_metrics.items():
        metrics += [Metric(_metric_key(split, k, "rrf_"), v, now_ms, 0) for k, v in vals.items()]
    search_key = f"val_ndcg@{cfg.early_stopping_at}"
    for entry in model.search_results:  # one point per searched config (step = config index)
        value = float(entry[search_key])
        metrics.append(
            Metric(_metric_key("search", search_key), value, now_ms, int(entry["index"]))
        )

    with _file_store_opt_in(uri):
        client = _client(uri)
        exp_id = _experiment_id(client, uri, experiment_name(cfg, model.profile))
        run = client.create_run(exp_id, tags=tags)
        run_id = str(run.info.run_id)
        try:
            client.log_batch(
                run_id,
                metrics=metrics,
                params=[Param(k, v) for k, v in params.items()],
                tags=[RunTag(k, v) for k, v in tags.items()],
            )
            with tempfile.TemporaryDirectory(prefix="robosearch-ltr-") as tmp:
                model.save(Path(tmp) / _MODEL_DIR)
                client.log_artifacts(run_id, str(Path(tmp) / _MODEL_DIR), artifact_path=_MODEL_DIR)
        except BaseException:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id, status="FINISHED")
    return run_id


def find_runs(
    cfg: TrainerConfig,
    profile: RankingProfile | str,
    *,
    tracking_uri: str | None = None,
    max_results: int = 50,
) -> list[RunSummary]:
    """Runs of one profile's experiment, newest first (empty when the experiment is absent)."""
    uri = _resolve_uri(cfg, tracking_uri)
    with _file_store_opt_in(uri):
        client = _client(uri)
        exp = client.get_experiment_by_name(experiment_name(cfg, profile))
        if exp is None:
            return []
        runs = client.search_runs(
            [exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=max_results
        )
        return [
            RunSummary(
                run_id=str(r.info.run_id),
                params=dict(r.data.params),
                metrics={k: float(v) for k, v in r.data.metrics.items()},
                tags=dict(r.data.tags),
            )
            for r in runs
        ]


def load_model(
    run_id: str, cfg: TrainerConfig | None = None, *, tracking_uri: str | None = None
) -> TrainedModel:
    """Download the ``model/`` artifact of a run and rebuild the :class:`TrainedModel`."""
    uri = _resolve_uri(cfg or TrainerConfig(), tracking_uri)
    with _file_store_opt_in(uri), tempfile.TemporaryDirectory(prefix="robosearch-ltr-") as tmp:
        client = _client(uri)
        local = client.download_artifacts(run_id, _MODEL_DIR, dst_path=tmp)
        return TrainedModel.load(local)


def tag_run_of_model(
    cfg: TrainerConfig,
    profile: RankingProfile | str,
    *,
    model_sha256: str,
    dataset_fingerprint: str | None,
    tags: Mapping[str, str],
    tracking_uri: str | None = None,
    training_exclusion: Sequence[str] = (),
) -> str:
    """Set ``tags`` on the ONE run of a model; returns ``tagged:<run id>``, ``not_found`` or
    ``ambiguous``.

    The run is found by the ``robosearch.model_sha256`` tag, else by the dataset fingerprint with
    the mask of a FULL model in the profile's experiment: empty, or ``training_exclusion`` (the
    features ``trainer.yaml`` removes, ADR-0019 D-7) when the candidate's lineage names one.
    Nothing is tagged unless exactly one run matches. Store errors propagate (the caller reports
    them).
    """
    if not re.fullmatch(r"[0-9a-f]{64}", model_sha256):
        raise ValueError("model_sha256 must be 64 hex characters")
    if dataset_fingerprint is not None and not re.fullmatch(r"[0-9a-f]+", dataset_fingerprint):
        raise ValueError("dataset_fingerprint must be hex")
    checked = dict(tags)
    _check_no_paths(checked)
    full_mask = ",".join(sorted(training_exclusion)) or "none"
    if not re.fullmatch(r"[a-z0-9_,]+", full_mask):
        raise ValueError("training_exclusion must hold feature names")
    uri = _resolve_uri(cfg, tracking_uri)
    with _file_store_opt_in(uri):
        client = _client(uri)
        exp = client.get_experiment_by_name(experiment_name(cfg, profile))
        if exp is None:
            return "not_found"

        def search(query: str) -> list[Any]:
            return list(
                client.search_runs([exp.experiment_id], filter_string=query, max_results=10)
            )

        runs = search(f"tags.`{MODEL_SHA_TAG}` = '{model_sha256}'")
        if not runs and dataset_fingerprint is not None:
            runs = search(
                f"params.dataset_fingerprint = '{dataset_fingerprint}' "
                f"and params.leakage_mask = '{full_mask}'"
            )
        if not runs:
            return "not_found"
        if len(runs) > 1:
            return "ambiguous"
        run_id = str(runs[0].info.run_id)
        for key, value in sorted(checked.items()):
            client.set_tag(run_id, key, value)
    return f"tagged:{run_id}"
