"""Read-only inputs of a harness run: Tier 1 qrels directory, ground truth, models, hashes, host.

Everything here only READS (qrels, catalog, annotations, model directories, configs); the harness
writes nowhere but ``data/reports/p3-eval/<run-id>/`` (see ``evaluation.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from robosearch.ltr._collect.tier1 import Tier1Dir
from robosearch.ltr._eval.groundtruth import GroundTruth, GroundTruthIndex
from robosearch.ltr._export.lineage import Lineage, LineageError, read_lineage
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._labels.tier1_qrels import MANIFEST_FILE, read_tier1_qrels
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.ltr.exporter import list_models, load_manifest, load_model_dir
from robosearch.ltr.ship import ShipConfig, ShipConfigError, load_ship_config
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths

__all__ = [
    "ModelSelection",
    "ResolvedModel",
    "check_training_leak",
    "config_hashes",
    "ground_truth_from_table",
    "held_out_segments",
    "host_info",
    "load_tier1_dir",
    "resolve_models",
    "resolve_settings",
    "sha256_of_file",
]


def resolve_settings(data_dir: str | None) -> Settings:
    """The process settings, or ``Settings(data_dir=...)`` when a data directory is given
    (``--data-dir``; the worker count still comes from ``ROBOSEARCH_WORKERS``)."""
    from robosearch.settings import Settings, get_settings

    base = get_settings()
    if data_dir is None:
        return base
    return Settings(data_dir=Path(data_dir), workers=base.workers)


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------- tier 1
def load_tier1_dir(root: Path, corpus: str, version: str | None) -> Tier1Dir:
    """The qrels directory ``root/<corpus>/<version>``; ``version=None`` = the newest by manifest
    mtime (ties by name). Verifies every file hash (``read_tier1_qrels``)."""
    base = root / corpus
    manifests = sorted(base.glob(f"*/{MANIFEST_FILE}")) if base.is_dir() else []
    if version is not None:
        location = base / version
        if not (location / MANIFEST_FILE).is_file():
            raise FileNotFoundError(f"no Tier 1 qrels version {version!r} for corpus {corpus!r}")
    else:
        if not manifests:
            raise FileNotFoundError(f"no Tier 1 qrels for corpus {corpus!r}")
        newest = max(manifests, key=lambda p: (p.stat().st_mtime_ns, p.parent.name))
        location = newest.parent
    blob = (location / MANIFEST_FILE).read_bytes()
    return Tier1Dir(
        qrels=read_tier1_qrels(str(location)),
        version=location.name,
        location=location,
        manifest=cast("dict[str, Any]", json.loads(blob)),
        manifest_sha256=hashlib.sha256(blob).hexdigest(),
        created=False,
    )


# ---------------------------------------------------------------------------- ground truth
def ground_truth_from_table(lake: LakePaths, table: SegmentTable) -> GroundTruthIndex:
    """Per-segment ground truth: episode parameters / outcomes from the catalog (lighting preset
    included), object shape and dominant phase from the Tier 1 segment table."""
    episodes = {e.episode_id: e for e in Catalog(lake).query_episodes(run_id=table.corpus)}
    rows: dict[str, GroundTruth] = {}
    for i in range(table.n_segments):
        facts = table.facts(i)
        ep = episodes.get(facts.episode_id)
        if ep is None:
            raise KeyError(f"episode {facts.episode_id} of the table is not in the catalog")
        sid = str(table.segment_ids[i])
        rows[sid] = GroundTruth(
            segment_id=sid,
            episode_id=facts.episode_id,
            robot_model=ep.robot_model,
            task_type=ep.task_type,
            ctrl_mode=str(getattr(ep.ctrl_mode, "value", ep.ctrl_mode)),
            lighting_preset=ep.lighting_preset,
            object_shape=facts.object_shape,
            phase=facts.phase,
            object_mass_kg=ep.object_mass_kg,
            surface_friction=ep.surface_friction,
            disturbance_force_n=ep.disturbance_force_n,
            gravity_mps2=ep.gravity_mps2,
            failure_mode=str(getattr(ep.failure_mode, "value", ep.failure_mode)),
            physics_stability_score=ep.physics_stability_score,
            task_success=ep.task_success,
        )
    return GroundTruthIndex(rows)


def held_out_segments(
    gt: GroundTruthIndex, n_folds: int, fold_seed: int, split: str = "test"
) -> list[GroundTruth]:
    """Ground truth of every segment of the episodes of ``split`` (default: the ``test`` fold)."""
    cache: dict[str, bool] = {}
    out: list[GroundTruth] = []
    for sid in gt.ids():
        row = gt.get(sid)
        hit = cache.get(row.episode_id)
        if hit is None:
            hit = episode_split(row.episode_id, n_folds, fold_seed) == split
            cache[row.episode_id] = hit
        if hit:
            out.append(row)
    return out


# ------------------------------------------------------------------------------------ models
ModelSelection = Literal["latest", "served"]
"""``served``: what the promoted pointers serve (ADR-0013 D-6, the resolver serving uses).
``latest``: the newest export (val-split diagnostics only; never a test verdict, never the gate)."""


@dataclass(frozen=True, slots=True, eq=False)
class ResolvedModel:
    """The full and masked model of one profile (either may be absent) and their identities.

    ``skip_code``: why the served selection holds no model (the serving skip code);
    ``promoted_fallback``: a ``rrf_fallback`` profile whose pointer serves a model (D-7).
    """

    profile: RankingProfile
    model: TrainedModel | None
    masked: TrainedModel | None
    info: dict[str, Any]
    skip_code: str | None = None
    promoted_fallback: bool = False


def _lineage_of(directory: Path) -> Lineage | None:
    """The lineage of a model directory (``None``: none, or unreadable: treated as absent)."""
    try:
        return read_lineage(directory)
    except (LineageError, OSError, ValueError):
        return None


def _exclusion_of(directory: Path) -> frozenset[str]:
    """The training exclusion the lineage of ``directory`` records (ADR-0019 D-7; empty when
    absent: every older model)."""
    lineage = _lineage_of(directory)
    return frozenset() if lineage is None else frozenset(lineage.training_exclusion)


def _is_masked(directory: Path, profile: RankingProfile) -> bool:
    """Whether ``directory`` is a masked twin. A full model's mask is its training exclusion, so
    "a non-empty mask" no longer means masked: the lineage's variant decides and, without a
    lineage, a mask that contains the whole (non-empty) ablation mask."""
    lineage = _lineage_of(directory)
    if lineage is not None:
        return lineage.variant == "masked"
    ablation = ablation_feature_mask(profile)
    return bool(ablation) and ablation <= frozenset(load_manifest(directory).mask)


def _latest(root: Path | None, profile: RankingProfile, *, masked: bool) -> Path | None:
    if root is None or not root.is_dir():
        return None
    refs = [r for r in list_models(root) if r.profile == profile.value]
    pick = [r for r in refs if _is_masked(r.path, profile) is masked]
    return max(pick, key=lambda r: r.version).path if pick else None


def _require_same_training(profile: RankingProfile, full: Any, masked: Any) -> None:
    """The ablation twin must come from the same data and trainer config as the full model.

    Otherwise ``rule_relearning`` would compare models that differ in more than the mask (the
    training exclusion is part of the config hash, so a twin trained without the full model's
    exclusion fails here too).
    """
    for field_name in ("dataset_fingerprint", "trainer_config_sha256"):
        a, b = getattr(full, field_name), getattr(masked, field_name)
        if a != b:
            raise ValueError(
                f"the latest full and masked models of {profile.value} differ in {field_name} "
                f"({str(a)[:12]!r} vs {str(b)[:12]!r}): they were not trained on the same data "
                "and trainer config, so the masked twin is not an ablation of the full model; "
                "retrain the twin (or the model) from the same frames and config"
            )


def _served_dirs(
    profiles: Sequence[RankingProfile],
    model_root: Path | None,
    masked_root: Path | None,
    ship: ShipConfig | None,
) -> dict[RankingProfile, tuple[Path | None, Path | None, str | None, bool]]:
    """``{profile: (model dir, masked dir, skip code, promoted fallback)}`` of what is SERVED.

    The served arm of the pointer resolution; if that is RRF, an experiment's control model (the
    incumbent of D-8). The masked twin is located by the pointer's masked hash under
    ``masked_root`` (default: the ``models-masked`` sibling of ``model_root``).
    """
    from robosearch.ltr._export.publish import find_versions_by_sha
    from robosearch.ltr._promotion.paths import masked_root_of
    from robosearch.ltr._promotion.resolve import resolve_profile

    if model_root is None:
        return {p: (None, None, "not_promoted", False) for p in profiles}
    error: str | None = None
    if ship is None:
        try:
            ship = load_ship_config()
        except ShipConfigError as exc:
            error = str(exc)
    twins = masked_root if masked_root is not None else masked_root_of(model_root)
    out: dict[RankingProfile, tuple[Path | None, Path | None, str | None, bool]] = {}
    for profile in profiles:
        # ADR-0019 D-2: "the evaluation harness is unchanged": it resolves what the pointer and
        # the ship config serve, WITHOUT the rrf_only scope of serving (so the G3 latency run
        # still times the mining model the ship config names)
        resolved = resolve_profile(
            model_root, profile, ship=ship, ship_error=error, rrf_only=frozenset()
        )
        arm = resolved.served
        if arm.model is None and resolved.experiment is not None:
            control = resolved.experiment.control
            arm = control if control.model is not None else arm
        if arm.model is None or arm.version is None:
            out[profile] = (None, None, arm.skip_code, False)
            continue
        masked: Path | None = None
        if arm.masked_model_sha256 is not None:
            found = find_versions_by_sha(twins, profile, arm.masked_model_sha256)
            masked = found[-1].path if found else None
        fallback = ship is not None and profile.value not in ship.shipped
        out[profile] = (model_root / profile.value / arm.version, masked, None, fallback)
    return out


def resolve_models(
    profiles: Sequence[RankingProfile],
    model_root: Path | None,
    masked_root: Path | None,
    *,
    selection: ModelSelection = "latest",
    ship: ShipConfig | None = None,
) -> dict[RankingProfile, ResolvedModel]:
    """The full (empty mask) and masked (non-empty mask) model of each profile.

    ``selection="served"`` (what ``eval run`` on the test split and ``eval latency`` use) takes
    the models the promoted pointers under ``model_root`` serve, under ``ship`` (default: the
    repository's ship config; unusable means nothing is served); a profile served by RRF has no
    model. ``selection="latest"`` takes the newest exports; there ``masked_root`` defaults to
    ``model_root``. A full model's mask must be its lineage's training exclusion (ADR-0019
    D-7; empty without a lineage) and a masked model's mask that exclusion UNION
    ``ablation_feature_mask(profile)``, else the model is refused, and so is a pair whose
    ``dataset_fingerprint`` or ``trainer_config_sha256`` differ (checked only when both exist: a
    missing twin stays ``not_run``). Missing models are ``None`` (the model rows are
    ``not_run``); an invalid / stale artifact raises.
    """
    out: dict[RankingProfile, ResolvedModel] = {}
    served = (
        _served_dirs(profiles, model_root, masked_root, ship) if selection == "served" else None
    )
    for profile in profiles:
        skip_code: str | None = None
        promoted_fallback = False
        if served is not None:
            full_dir, mask_dir, skip_code, promoted_fallback = served[profile]
        else:
            full_dir = _latest(model_root, profile, masked=False)
            mask_dir = _latest(
                masked_root if masked_root is not None else model_root, profile, masked=True
            )
        model = load_model_dir(full_dir) if full_dir is not None else None
        masked = load_model_dir(mask_dir) if mask_dir is not None else None
        exclusion: frozenset[str] = (
            _exclusion_of(full_dir) if full_dir is not None else frozenset[str]()
        )
        if full_dir is None and mask_dir is not None:
            exclusion = _exclusion_of(mask_dir)
        if model is not None and frozenset(model.mask) != exclusion:
            raise ValueError(
                f"full model of {profile.value}: mask {sorted(model.mask)} differs from the "
                f"training exclusion of its lineage {sorted(exclusion)}"
            )
        expected = exclusion | ablation_feature_mask(profile)
        if masked is not None and frozenset(masked.mask) != expected:
            raise ValueError(
                f"masked model of {profile.value}: mask {sorted(masked.mask)} differs from "
                f"training exclusion union ablation_feature_mask {sorted(expected)}"
            )
        if masked is not None and mask_dir is not None and _exclusion_of(mask_dir) != exclusion:
            raise ValueError(
                f"masked model of {profile.value}: its lineage records another training "
                "exclusion than the full model's"
            )
        info: dict[str, Any] = {
            "sha256": None,
            "feature_spec_hash": None,
            "trainer_config_sha256": None,
            "masked_sha256": None,
            "dataset_fingerprint": None,
        }
        if full_dir is not None and mask_dir is not None:
            _require_same_training(profile, load_manifest(full_dir), load_manifest(mask_dir))
        if full_dir is not None:
            man = load_manifest(full_dir)
            info |= {
                "sha256": man.model_sha256,
                "feature_spec_hash": man.feature_spec_hash,
                "trainer_config_sha256": man.trainer_config_sha256,
                "dataset_fingerprint": man.dataset_fingerprint,
            }
        if mask_dir is not None:
            info["masked_sha256"] = load_manifest(mask_dir).model_sha256
        out[profile] = ResolvedModel(profile, model, masked, info, skip_code, promoted_fallback)
    return out


def check_training_leak(
    eval_query_ids: Sequence[str],
    eval_episodes: set[str],
    train_query_ids: Sequence[str],
    train_episode_ids: Sequence[str],
) -> list[str]:
    """ADR-0009 D1.9: problems when an evaluated query id or an episode of an evaluated candidate
    appears among the training rows (empty list = no leak)."""
    problems: list[str] = []
    q = sorted(set(eval_query_ids) & set(train_query_ids))
    if q:
        problems.append(f"{len(q)} evaluated query ids are training queries, e.g. {q[0]}")
    e = sorted(eval_episodes & set(train_episode_ids))
    if e:
        problems.append(f"{len(e)} evaluated candidate episodes are training episodes, e.g. {e[0]}")
    return problems


# ------------------------------------------------------------------------------ hashes, host
def config_hashes(repo_root: Path) -> dict[str, str]:
    """sha256 of every ``configs/{search,ltr}/*.yaml`` (keys like ``search/profiles.yaml``)."""
    out: dict[str, str] = {}
    for sub in ("search", "ltr"):
        for path in sorted((repo_root / "configs" / sub).glob("*.yaml")):
            out[f"{sub}/{path.name}"] = sha256_of_file(path)
    return out


def host_info() -> dict[str, Any]:
    """Chip, OS and the load average (the latter is outside the quality digest)."""
    chip = platform.processor() or platform.machine()
    try:
        got = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        chip = got or chip
    except (OSError, subprocess.SubprocessError):
        pass
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    return {
        "chip": chip,
        "os": platform.platform(),
        "load_avg_start": load[0],
        "load_avg_end": load[0],
        "cpu_count": os.cpu_count(),
    }


def mapping_sha(obj: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
