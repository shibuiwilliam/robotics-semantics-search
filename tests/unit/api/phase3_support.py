"""Builders of the Phase 3 API wiring tests (no tests here).

* a tiny REAL ``LocalIndexBackend`` index (mock-tier embedders) under a tmp data dir, so the default
  wiring (``create_app(settings)``) is exercised end to end;
* REAL exported LTR models (a tiny LightGBM per profile, the repository exporter) under
  ``<data_dir>/models``: the integrity / staleness checks are the production ones;
* REAL promoted pointers over them (``ltr``'s pointer writer under its promotion lock): serving
  loads what a pointer names, never the latest export (ADR-0013 D-7);
* a recording ``FakeDtw`` standing in for ``search.dtw_reranker.DtwReranker`` (no Zarr reads).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr._promotion.pointer import (
    Demotion,
    Evidence,
    Experiment,
    ModelBlock,
    Override,
    Pointer,
    Previous,
    build_pointer,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr.exporter import export_model_dir, load_manifest
from robosearch.ltr.promotion import PromotionPaths
from robosearch.ltr.trainer import TrainedModel, train_profile
from robosearch.schemas import (
    CandidatePayload,
    IndexManifest,
    RankingProfile,
    TsMatch,
    experiment_id_of,
    uri_from_local_path,
)
from robosearch.search.ranker import QueryContext
from robosearch.settings import Settings
from tests.integration.contract_support import base_manifest, make_doc, replace_vector_field
from tests.unit.ltr.test_trainer_support import make_config, make_training_set

PROVIDERS_YAML = """\
text_embed: {tier: mock, provider: mock, dims: 16}
video_embed: {tier: mock, provider: mock, dims: 8}
ts_embed: {tier: mock, provider: mock, dims: 8}
captioner: {tier: mock, provider: mock}
router_llm: {tier: mock, provider: mock}
judge: {tier: mock, provider: mock}
"""

SENSOR = RankingProfile.sensor_anomaly_debug
SCENE = RankingProfile.scene_discovery  # an rrf_fallback profile of configs/ltr/ship.yaml
TRAINING = RankingProfile.training_data_mining  # shipped, like SENSOR (ADR-0012)
T0 = datetime(2026, 11, 28, 12, 0, 0, 123456, tzinfo=UTC)
N_DOCS = 4


def mock_manifest() -> IndexManifest:
    manifest = base_manifest()
    for vf in manifest.vector_fields:
        manifest = replace_vector_field(manifest, vf.field, model="mock", revision="mock")
    return manifest


def make_settings(tmp_path: Path, *, n_docs: int = N_DOCS) -> Settings:
    """``n_docs`` segments (one episode each) in ``<tmp>/data/index/default``, lock released."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    providers = tmp_path / "providers.yaml"
    providers.write_text(PROVIDERS_YAML, encoding="utf-8")
    data = tmp_path / "data"
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(data / "index" / "default"), mock_manifest(), create=True
    )
    report = backend.feed([make_doc(i, episode=i) for i in range(n_docs)])
    assert report.n_failed == 0, report.errors
    backend.close()
    return Settings(data_dir=data, providers_config_path=providers)


_TRAINED: dict[RankingProfile, TrainedModel] = {}
_SECOND: dict[RankingProfile, TrainedModel] = {}


def trained_model(profile: RankingProfile) -> TrainedModel:
    """A tiny LightGBM for ``profile`` (cached per process: training dominates the cost)."""
    if profile not in _TRAINED:
        _TRAINED[profile] = train_profile(
            make_training_set(seed=0), profile, make_config(num_boost_round=8)
        )
    return _TRAINED[profile]


def second_model(profile: RankingProfile) -> TrainedModel:
    """Another tiny model of ``profile`` (a different hash and model version)."""
    if profile not in _SECOND:
        _SECOND[profile] = train_profile(
            make_training_set(seed=1), profile, make_config(num_boost_round=12)
        )
    return _SECOND[profile]


def export(
    settings: Settings,
    profile: RankingProfile,
    *,
    when: datetime = T0,
    model: TrainedModel | None = None,
) -> Path:
    """Export a tiny model of ``profile`` into the settings' models dir; returns its directory.
    An export alone changes nothing that is served: see :func:`promote`."""
    chosen = model if model is not None else trained_model(profile)
    manifest = export_model_dir(chosen, root=settings.models_dir, created_at=when)
    return settings.models_dir / profile.value / manifest.version


RUN_ID = "p4-gate-test"
EVAL_SET = "c" * 16


def bootstrap_evidence() -> Evidence:
    return Evidence(
        kind="adr-0012-evidence",
        run_id="p3-eval-test",
        report_sha256="a" * 64,
        eval_set_id=None,
        look_no=None,
        fresh=False,
        rrf_verdict="PASS",
    )


def gate_evidence() -> Evidence:
    """Fresh promotion-gate evidence: what a fallback profile needs to serve a model."""
    return Evidence(
        kind="promotion-gate",
        run_id=RUN_ID,
        report_sha256="b" * 64,
        eval_set_id=EVAL_SET,
        look_no=1,
        fresh=True,
        rrf_verdict="PASS",
    )


def model_block(directory: Path, evidence: Evidence | None = None) -> ModelBlock:
    manifest = load_manifest(directory)
    return ModelBlock(
        manifest.version,
        manifest.model_sha256,
        manifest.manifest_sha256,
        None,
        evidence if evidence is not None else bootstrap_evidence(),
    )


def experiment_of(
    profile: RankingProfile,
    treatment: ModelBlock | None,
    control: ModelBlock | None,
    share_bp: int,
) -> Experiment:
    versions = (
        None if control is None else control.version,
        None if treatment is None else treatment.version,
    )
    return Experiment(
        experiment_id=experiment_id_of(profile, versions[0], versions[1], share_bp),
        control_version=versions[0],
        control_model_sha256=None if control is None else control.model_sha256,
        control_manifest_sha256=None if control is None else control.manifest_sha256,
        control_masked_model_sha256=None,
        control_evidence=None if control is None else control.evidence,
        treatment_share_bp=share_bp,
    )


def previous_of(block: ModelBlock | None) -> Previous:
    return Previous(
        version=None if block is None else block.version,
        model_sha256=None if block is None else block.model_sha256,
        manifest_sha256=None if block is None else block.manifest_sha256,
        masked_model_sha256=None,
        evidence=None if block is None else block.evidence,
        experiment=None,
    )


def write(settings: Settings, pointer: Pointer) -> Pointer:
    """Publish ``pointer`` with the production writer, over whatever is on disk."""
    paths = PromotionPaths.from_settings(settings)
    with promotion_lock(paths, timeout_sec=5.0) as lock:
        current = read_pointer(paths.models, pointer.profile)
        write_pointer(lock, pointer, expected_digest=current.digest)
    return pointer


def point(
    settings: Settings,
    profile: RankingProfile,
    served: ModelBlock | None,
    *,
    experiment: Experiment | None = None,
    demotions: tuple[Demotion, ...] = (),
    override: Override | None = None,
    previous: Previous | None = None,
) -> Pointer:
    return write(
        settings,
        build_pointer(
            profile,
            "demotion" if demotions else "bootstrap",
            served=served,
            experiment=experiment,
            demotions=demotions,
            override=override,
            previous=previous,
            written_at=T0,
        ),
    )


def promote(
    settings: Settings,
    profile: RankingProfile,
    *,
    when: datetime = T0,
    model: TrainedModel | None = None,
    evidence: Evidence | None = None,
) -> Path:
    """Export a model AND point the profile at it (bootstrap evidence unless given): what makes a
    server load it. Returns the model directory."""
    directory = export(settings, profile, when=when, model=model)
    point(settings, profile, model_block(directory, evidence))
    return directory


def start_experiment(
    settings: Settings, profile: RankingProfile, *, share_bp: int, control: bool = True
) -> tuple[ModelBlock, ModelBlock | None, Experiment]:
    """Treatment = :func:`second_model`, control = :func:`trained_model` (or RRF)."""
    old = model_block(export(settings, profile)) if control else None
    new = model_block(
        export(settings, profile, when=T0.replace(second=30), model=second_model(profile)),
        gate_evidence(),
    )
    experiment = experiment_of(profile, new, old, share_bp)
    point(settings, profile, new, experiment=experiment, previous=previous_of(old))
    return new, old, experiment


def demotion(block: ModelBlock, role: str = "served") -> Demotion:
    return Demotion.model_validate(
        {
            "role": role,
            "version": block.version,
            "model_sha256": block.model_sha256,
            "rrf_verdict": "FAIL",
            "reasons": ("not T1_strict",),
            "eval_set_id": EVAL_SET,
            "run_id": RUN_ID,
            "report_sha256": "d" * 64,
            "look_no": 1,
        }
    )


class FakeDtw:
    """A recording DTW hook: ``prewarm`` / ``clear_cache`` / the attach call. Never reads Zarr."""

    def __init__(self, *, fail: bool = False, block: threading.Event | None = None) -> None:
        self.fail = fail
        self.block = block
        self.prewarm_calls: list[tuple[str, ...]] = []
        self.clears = 0
        self.attach_calls = 0
        self.cached: set[str] = set()
        self.workers_asked: list[int | None] = []
        self.lock = threading.Lock()

    def prewarm(self, uris: Iterable[str]) -> int:
        batch = tuple(uris)
        if not batch:  # the health probe: the current cache size
            return len(self.cached)
        with self.lock:
            self.prewarm_calls.append(batch)
        if self.block is not None:
            self.block.wait(30.0)
        if self.fail:
            raise OSError("cannot read /Users/someone/private/lake/episodes/x/telemetry.zarr")
        self.cached.update(batch)
        return len(self.cached)

    def clear_cache(self) -> None:
        self.clears += 1
        self.cached.clear()

    def __call__(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> Mapping[str, TsMatch | None]:
        self.attach_calls += 1
        return {c.segment_id: None for c in candidates}

    @property
    def prewarmed(self) -> set[str]:
        return {u for batch in self.prewarm_calls for u in batch}


def install_dtw(monkeypatch: pytest.MonkeyPatch, fake: FakeDtw) -> None:
    """Make the default wiring's ``make_dtw_attach`` return ``fake`` (records the workers asked)."""

    def make(config: object = None, *, workers: int | None = None) -> FakeDtw:
        del config
        fake.workers_asked.append(workers)
        return fake

    monkeypatch.setattr("robosearch.api.serving.make_dtw_attach", make)
