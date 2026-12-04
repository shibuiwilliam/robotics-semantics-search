"""A planted promotion-gate world under ``tmp_path`` (no tests live here).

Real small LightGBM models are exported (with lineage) into the candidate roots or published as
bootstrap incumbents; the gate runs through ``run_promotion`` with a planted evaluator and judge:

* every candidate segment has a hidden grade; the feature ``cos_text_caption`` follows it closely,
  ``bm25_caption`` loosely, and the RRF order is almost random;
* a model's *kind* says what it learned: ``strong`` reads the close signal, ``weak`` the loose one,
  ``bad`` prefers LOW grades, ``noise`` learned from a column unrelated to the grade, ``relearn``
  reads a column of the anomaly ablation mask (so its masked twin ranks exactly like RRF);
* the evaluator ranks the planted pools with ``model.predict``, so decisions follow from the
  models, deterministically (a resume or replay sees the same lists);
* ADR-0019: every candidate that is not a negative control carries a REAL label-shuffled null
  ensemble (built by ``build_null_ensemble`` on the planted training set and published beside the
  candidate exactly as ``retrain`` does). The world uses ``n_null`` members per family (default 3,
  set on the world's own config by ``model_copy``, which bypasses the loader's ``>= 99`` bound) so
  that the many gate tests stay fast; the Z tests of ``test_promotion_z*.py`` use 99. The world's
  config also keeps the ADR-0013 look budget of 3 (the committed value is 1; pinned separately).
"""

from __future__ import annotations

import hashlib
import os
import signal
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._eval.groundtruth import GroundTruth, GroundTruthIndex
from robosearch.ltr._eval.scoring import QueryRecord, RankedList
from robosearch.ltr._export.lineage import LINEAGE_FILE, Lineage
from robosearch.ltr._export.publish import publish_model_dir
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr._nulls import (
    NullEnsemble,
    NullSpec,
    build_null_ensemble,
    publish_null_ensemble,
    random_scores,
)
from robosearch.ltr._promotion.artifacts import TRAINER_KEY, dtw_config_sha256
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.evaluator import EvaluationRequest, GateRecords
from robosearch.ltr._promotion.gate_sets import (
    GateSetRecord,
    GateSetRequest,
    Tier1Info,
    load_gate_tier2,
    register_gate_set,
)
from robosearch.ltr._promotion.judging import StageBPair
from robosearch.ltr._promotion.ledger import Ledger, LedgerView
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr._promotion.pointer import (
    Evidence,
    ModelBlock,
    Pointer,
    build_pointer,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.ltr._promotion.run import (
    GateDependencies,
    PromoteOutcome,
    PromoteRequest,
    run_promotion,
)
from robosearch.ltr._training.config import config_sha256 as trainer_sha256
from robosearch.ltr.exporter import ModelManifest, export_model_dir
from robosearch.ltr.ship import ShipConfig, load_ship_config
from robosearch.ltr.trainer import (
    LGBMParams,
    SearchConfig,
    TrainedModel,
    TrainerConfig,
    TrainingSet,
    train_profile,
)
from robosearch.schemas import RankingProfile
from robosearch.schemas.ltr import feature_names
from robosearch.settings import Settings

from .test_eval_support import gt, plain_display, spans

ANOMALY: Final[RankingProfile] = RankingProfile.sensor_anomaly_debug
MINING: Final[RankingProfile] = RankingProfile.training_data_mining
SCENE: Final[RankingProfile] = RankingProfile.scene_discovery
Kind = Literal["strong", "weak", "bad", "noise", "relearn"]
_KINDS: Final[tuple[str, ...]] = ("strong", "weak", "bad", "noise", "relearn")

_NAMES: Final[tuple[str, ...]] = feature_names()
CLOSE: Final[int] = _NAMES.index("cos_text_caption")
LOOSE: Final[int] = _NAMES.index("bm25_caption")
UNRELATED: Final[int] = _NAMES.index("bm25_entities")
RULE: Final[int] = _NAMES.index("event_jaccard")  # in the anomaly ablation mask
RRF: Final[int] = _NAMES.index("rrf_rank_score")
GRADE_P: Final[tuple[float, ...]] = (0.45, 0.15, 0.15, 0.13, 0.12)
POOL: Final[int] = 20
_KIND_CYCLE: Final[tuple[str, ...]] = ("event", "waveform", "event_waveform", "description")
JUDGE_PARTITION: Final[str] = load_promotion_config().gate_set.judge_partition_id
ABBR: Final[Mapping[str, str]] = {
    "scene_discovery": "sd",
    "sensor_anomaly_debug": "sa",
    "training_data_mining": "tm",
    "sim_config_match": "sm",
}
BURNED: Final[str] = "bench-medium"
BURNED_GATE: Final[str] = "bench-gate"  # the closed first gate set; burned since ADR-0019 D-10


def ulid(n: int) -> str:
    return f"01JDK3M9Q2R7T5V8X1ZB4C{n:04d}"


def seg(episode: int, n: int = 0) -> str:
    return f"{ulid(episode)}:sliding_2s:{n:04d}"


def trainer_config(
    profile: RankingProfile = ANOMALY, exclusion: tuple[str, ...] = ()
) -> TrainerConfig:
    """The planted trainer config; ``exclusion`` is the profile's training exclusion (D-7)."""
    return TrainerConfig(
        feature_exclusions={profile.value: tuple(sorted(exclusion))} if exclusion else {},
        seed=5,
        num_threads=1,
        num_boost_round=25,
        early_stopping_rounds=25,
        label_gain=(0, 1, 3, 15, 63),
        params=LGBMParams(num_leaves=7, min_data_in_leaf=20, learning_rate=0.15),
        search=SearchConfig(max_configs=1),
    )


def planted_features(grades: NDArray[np.int64], rng: np.random.Generator) -> NDArray[np.float64]:
    x = np.zeros((grades.size, len(_NAMES)), np.float64)
    x[:, CLOSE] = grades / 4.0 + 0.03 * rng.normal(size=grades.size)
    x[:, LOOSE] = grades / 4.0 + 0.45 * rng.normal(size=grades.size)
    x[:, UNRELATED] = rng.normal(size=grades.size)
    x[:, RULE] = grades / 4.0 + 0.03 * rng.normal(size=grades.size)
    x[:, RRF] = 0.02 * grades + rng.uniform(size=grades.size)
    return x


@cache
def planted_training_set(profile: RankingProfile, kind: Kind, seed: int = 0) -> TrainingSet:
    """The planted mixed training set of one ``(kind, seed)`` (the full model, the masked twin and
    the null ensemble of that kind are all trained from it)."""
    rng = np.random.default_rng([seed, _KINDS.index(kind)])
    columns = {"strong": CLOSE, "weak": LOOSE, "bad": CLOSE, "noise": UNRELATED, "relearn": RULE}
    column = columns[kind]
    xs: list[NDArray[np.float64]] = []
    cols: dict[str, list[Any]] = {k: [] for k in ("y", "q", "e", "s", "pre")}
    for split, n_queries in (("train", 50), ("val", 15)):
        for q in range(n_queries):
            grades = rng.choice(5, size=16, p=GRADE_P)
            grades[0], grades[1] = 4, 0
            full = planted_features(grades, rng)
            x = np.zeros_like(full)
            x[:, column] = full[:, column]
            xs.append(x)
            labels = 4 - grades if kind == "bad" else grades
            cols["y"].extend(int(g) for g in labels)
            cols["q"].extend([f"{split}-{q}"] * 16)
            cols["e"].extend(f"{split}-{q}-{i}" for i in range(16))
            cols["s"].extend([split] * 16)
            cols["pre"].extend(range(1, 17))
    return TrainingSet(
        X=np.vstack(xs),
        y=np.asarray(cols["y"], np.int64),
        query_ids=np.asarray(cols["q"], np.str_),
        episode_ids=np.asarray(cols["e"], np.str_),
        splits=np.asarray(cols["s"], np.str_),
        rank_pre=np.asarray(cols["pre"], np.int64),
    )


@cache
def trained(
    profile: RankingProfile,
    kind: Kind,
    masked: bool,
    seed: int = 0,
    exclusion: tuple[str, ...] = (),
) -> TrainedModel:
    """A deterministic small model of one kind (cached: LightGBM runs once per variant). The
    full and the masked model of one ``(kind, seed)`` are trained from the SAME set; the
    ``exclusion`` reaches both through the trainer config (the twin's mask is then exclusion union
    ablation, D-7)."""
    ts = planted_training_set(profile, kind, seed)
    mask = tuple(sorted(ablation_feature_mask(profile))) if masked else ()
    return train_profile(ts, profile, trainer_config(profile, exclusion), feature_mask=mask)


@cache
def null_ensemble_of(
    profile: RankingProfile,
    kind: Kind,
    seed: int = 0,
    n: int = 3,
    exclusion: tuple[str, ...] = (),
) -> NullEnsemble:
    """The label-shuffled null ensemble of ``(profile, kind, seed)`` with ``n`` members per family
    (cached: ``n`` LightGBM fits)."""
    return build_null_ensemble(
        planted_training_set(profile, kind, seed),
        profile,
        trainer_config(profile, exclusion),
        alpha=0.3,
        spec=NullSpec(n_shuffled=n, n_random=n),
    )


# ------------------------------------------------------------------------------- fakes
def gate_corpus_episodes(corpus: str) -> list[str]:
    if corpus == BURNED:
        return [ulid(i) for i in range(500)]
    if corpus == BURNED_GATE:
        return [ulid(9000 + i) for i in range(400)]
    number = int(corpus.rsplit("-", 1)[1])
    return [ulid(1000 * number + i) for i in range(400)]


def key_of(episode_id: str) -> str:
    return hashlib.sha256(f"key|{episode_id}".encode()).hexdigest()


def training_rows(tag: str = "feedback") -> dict[str, Any]:
    """The ``tier3.training_rows`` block of the planted lineage (200 queries x 10 rows); ``tag``
    names the data: two candidates with the same tag were trained on the same rows."""
    segments = [f"s{j:02d}" for j in range(10)]
    return {
        "segment_ids": {f"q{i:04d}": segments for i in range(200)},
        "features_sha256": hashlib.sha256(tag.encode()).hexdigest(),
    }


@dataclass
class FakeSources:
    data_dir: Path
    corpora: dict[str, list[str]] = field(default_factory=lambda: {})
    keys: dict[str, str] = field(default_factory=lambda: {})  # overrides of key_of
    tier1_over: dict[str, Any] = field(default_factory=lambda: {})
    seeds: dict[str, int] = field(default_factory=lambda: {})
    index_corpora: dict[str, str] = field(default_factory=lambda: {})  # default: the index name

    def _episodes(self, corpus: str) -> list[str]:
        if corpus not in self.corpora:
            if corpus not in (BURNED, BURNED_GATE) and not corpus.startswith("gate-"):
                return []
            self.corpora[corpus] = gate_corpus_episodes(corpus)
        return self.corpora[corpus]

    def corpus_episodes(self, corpus: str) -> Mapping[str, str]:
        return {e: self.keys.get(e, key_of(e)) for e in self._episodes(corpus)}

    def episode_keys(self, episode_ids: Sequence[str]) -> Mapping[str, str]:
        known = {BURNED, BURNED_GATE, *self.corpora}
        everything = {e for c in known for e in self._episodes(c)}
        return {e: self.keys.get(e, key_of(e)) for e in episode_ids if e in everything}

    def corpus_fingerprint(self, corpus: str) -> str:
        return f"fingerprint-{corpus}"

    def corpus_run_seed(self, corpus: str) -> int | None:
        return self.seeds.get(corpus)

    def index_manifest_sha256(self, index_name: str) -> str:
        return hashlib.sha256(f"index|{index_name}".encode()).hexdigest()

    def index_corpus_name(self, index_name: str) -> str:
        return self.index_corpora.get(index_name, index_name)

    def tier1(self, corpus: str, version: str) -> Tier1Info:
        fields: dict[str, Any] = {
            "manifest_sha256": hashlib.sha256(f"t1|{corpus}|{version}".encode()).hexdigest(),
            "seed": 7,
            "pool_scope": "corpus",
            "corpus": corpus,
            "corpus_fingerprint": f"fingerprint-{corpus}",
            "config_sha256": "c" * 64,
            "query_hashes": (hashlib.sha256(b"tier1 text").hexdigest(),),
        }
        fields.update(self.tier1_over)
        return Tier1Info(**fields)

    def expected_tier1_config_sha256(self) -> str:
        return "c" * 64

    def file_bytes(self, relative: str) -> bytes:
        return (self.data_dir / relative).read_bytes()


@dataclass
class PlantedEvaluator:
    """Ranks planted pools of the gate corpus with the requested models."""

    sources: FakeSources
    n_tier1: int = 60
    n_tier2: int = 40
    corrupt: frozenset[str] = frozenset()  # ranker names whose top items are corrupted
    # ranker name -> the ranker whose list it returns (plants null members equal to the candidate
    # or to RRF); "ghost" nulls return segment ids that exist in no pool and no grade table (a
    # judge asked about them would fail), proving that null lists are never judged
    alias: dict[str, str] = field(default_factory=lambda: {})
    ghost_nulls: bool = False
    calls: list[EvaluationRequest] = field(default_factory=lambda: [])
    fail: Exception | None = None

    def evaluate(self, request: EvaluationRequest) -> GateRecords:
        self.calls.append(request)
        if self.fail is not None:
            raise self.fail
        record = request.gate_set
        profile = request.profile
        tier2 = load_gate_tier2(self.sources, record)
        mine = [q for q in tier2 if q.profile == profile.value][: self.n_tier2]
        episodes = list(record.identity.episode_ids)
        records: list[QueryRecord] = []
        truth: dict[str, GroundTruth] = {}
        seed_base = int(hashlib.sha256(record.eval_set_id.encode()).hexdigest()[:8], 16)
        jobs = [(1, f"t1-{ABBR[profile.value]}-{i:03d}") for i in range(self.n_tier1)]
        jobs += [(2, q.query_id) for q in mine]
        for index, (tier, query_id) in enumerate(jobs):
            rng = np.random.default_rng([seed_base, tier, index])
            pool: list[str] = []
            for j in range(POOL):
                episode = episodes[(index * POOL + j) % len(episodes)]
                pool.append(f"{episode}:sliding_2s:{index:04d}")
            grades = rng.choice(5, size=POOL, p=GRADE_P)
            grades[0] = 4
            order0 = rng.permutation(POOL)
            grades = grades[order0]
            x = planted_features(grades, rng)
            rrf_order = [int(i) for i in np.argsort(-x[:, RRF], kind="stable")]
            ids = [pool[i] for i in rrf_order]
            x = x[rrf_order]
            grades = grades[rrf_order]
            lists = {
                "rrf": _ranked(ids, ids),
                "rrf_nms_only": _ranked(ids, ids),
            }
            for name, model in request.models.items():
                scores = model.predict(x)
                order = sorted(range(POOL), key=lambda i: (-float(scores[i]), i))
                lists[name] = _ranked([ids[i] for i in order], ids)
            for name, random_seed in request.random_seeds.items():
                scores = random_scores(random_seed, [(query_id, s) for s in ids])
                order = sorted(range(POOL), key=lambda i: (-float(scores[i]), i))
                lists[name] = _ranked([ids[i] for i in order], ids)
            for name, source in self.alias.items():
                if name in lists:
                    lists[name] = lists[source]
            if self.ghost_nulls:
                for name in [n for n in lists if n.startswith("null_")]:
                    lists[name] = _ranked(
                        [f"ghost-{name}-{j:02d}:sliding_2s:{index:04d}" for j in range(POOL)], ids
                    )
            corrupted = {s for name in self.corrupt if name in lists for s in lists[name].ids[:3]}
            grade_of = {s: int(g) for s, g in zip(ids, grades.tolist(), strict=True)}
            for position, s in enumerate(ids):
                truth[s] = gt(
                    s,
                    robot="franka_panda" if position % 2 else "ur5e_2f85",
                    shape="box" if position % 3 else "cylinder",
                    mass=0.1 + 0.05 * position,
                    friction=0.3 + 0.03 * position,
                    stability=0.0 if s in corrupted else 1.0,
                )
            if tier == 1:
                records.append(
                    QueryRecord(
                        tier=1,
                        query_id=query_id,
                        profile=profile.value,
                        cluster=f"seed-{index // 2}",
                        pool_ids=tuple(ids),
                        n_before_filter=POOL,
                        lists=lists,
                        display=plain_display,
                        grade_of={s: g for s, g in grade_of.items() if g > 0},
                        relevant_episodes=frozenset(
                            s.split(":")[0] for s, g in grade_of.items() if g >= 3
                        ),
                        seed_episode=episodes[-1],
                        lang="en" if index % 2 == 0 else "ja",
                        kind=_KIND_CYCLE[index % len(_KIND_CYCLE)],
                    )
                )
            else:
                q = next(q for q in mine if q.query_id == query_id)
                self.truth_grades.update({(q.query_hash, s): g for s, g in grade_of.items()})
                records.append(
                    QueryRecord(
                        tier=2,
                        query_id=query_id,
                        profile=profile.value,
                        cluster=q.cluster,
                        pool_ids=tuple(ids),
                        n_before_filter=POOL,
                        lists=lists,
                        display=plain_display,
                        lang=q.lang,
                        # half of the Tier 2 plans have an event query (report-only diagnostics)
                        notes=("plan:event_query",) if index % 2 == 0 else (),
                    )
                )
        return GateRecords(
            records=tuple(records),
            dropped=(),
            gt=GroundTruthIndex(truth),
            spans=spans(),
            queries={q.query_id: q for q in tier2},
            info={"planted": "yes"},
        )

    truth_grades: dict[tuple[str, str], int] = field(default_factory=lambda: {})


def _ranked(ids: Sequence[str], pool: Sequence[str]) -> RankedList:
    return RankedList(tuple(ids), tuple(float(len(pool) - i) for i in range(len(ids))))


@dataclass
class PlantedJudge:
    """Answers with the planted grades; ``answer`` limits the share of pairs it grades."""

    evaluator: PlantedEvaluator
    partition_id: str = JUDGE_PARTITION
    answer: float = 1.0
    fail: Exception | None = None
    asked: list[int] = field(default_factory=lambda: [])

    def judge(self, pairs: Sequence[StageBPair]) -> Mapping[tuple[str, str], int]:
        self.asked.append(len(pairs))
        if self.fail is not None:
            raise self.fail
        keep = int(len(pairs) * self.answer)
        return {p.key: self.evaluator.truth_grades[p.key] for p in pairs[:keep]}


@dataclass
class RecordingTagger:
    calls: list[tuple[str, dict[str, str]]] = field(default_factory=lambda: [])
    exclusions: list[tuple[str, ...]] = field(default_factory=lambda: [])
    fail: bool = False

    def __call__(
        self,
        profile: RankingProfile,
        model_sha256: str,
        dataset_fingerprint: str | None,
        tags: Mapping[str, str],
        training_exclusion: Sequence[str] = (),
    ) -> str:
        if self.fail:
            raise RuntimeError("store down")
        self.calls.append((model_sha256, dict(tags)))
        self.exclusions.append(tuple(training_exclusion))
        return "tagged:fake"


# ------------------------------------------------------------------------------- the world
class GateWorld:
    """One data directory with registered gate sets, candidates and incumbents."""

    def __init__(self, root: Path, n_null: int = 3) -> None:
        self.n_null = n_null
        self.settings = Settings(data_dir=root / "data")
        self.data = Path(self.settings.data_dir)
        self.paths = PromotionPaths.from_settings(self.settings)
        self.ship: ShipConfig = load_ship_config()
        self.sources = FakeSources(self.data)
        v1 = self._write_queries("v1", "burned", 2)
        base = load_promotion_config()
        self.config: PromotionConfig = base.model_copy(
            update={
                "gate_set": base.gate_set.model_copy(
                    update={"tier2_v1_queries": "labels/tier2/queries/v1/queries.yaml",
                            "tier2_v1_queries_sha256": v1}
                ),
                # the planted world: ADR-0013's 3 looks and a small null ensemble (model_copy
                # skips the loader bounds on purpose; the Z tests use the committed 99)
                "looks": base.looks.model_copy(update={"max_per_set_and_profile": 3}),
                "null_models": base.null_models.model_copy(
                    update={"n_shuffled": n_null, "n_random": n_null}
                ),
            }
        )  # fmt: skip
        # the "committed" trainer config of this world (GateDependencies.committed_trainer): the
        # planted config every fixture model is trained with; a test whose candidates carry a
        # training exclusion commits the matching config (``trainer_config(profile, exclusion)``)
        self.trainer: TrainerConfig = trainer_config()
        self.evaluator = PlantedEvaluator(self.sources)
        self.judge = PlantedJudge(self.evaluator)
        self.tagger = RecordingTagger()
        self._exports = 0

    # -- files
    def _write_queries(self, folder: str, tag: str, pairs: int) -> str:
        path = self.data / "labels" / "tier2" / "queries" / folder / "queries.yaml"
        lines = ["version: 1", "queries:"]
        for profile, abbr in ABBR.items():
            for i in range(pairs):
                for lang in ("en", "ja"):
                    word = "query" if lang == "en" else "検索"  # ja needs Japanese script
                    lines += [
                        f"- id: {abbr}-{lang}-{i:02d}",
                        f"  lang: {lang}",
                        f"  profile: {profile}",
                        f"  text: {tag} {profile} {word} {i} {lang}",
                    ]
        data = ("\n".join(lines) + "\n").encode()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    # -- gate sets
    def request(self, number: int, **over: Any) -> GateSetRequest:
        self._write_queries(f"gate{number}", f"gate{number}", 20)
        fields: dict[str, Any] = {
            "corpus_name": f"gate-{number}",
            "run_seed": 2000 + number,
            "index_name": f"gate-{number}",
            "tier1_version": "v",
            "tier2_queries": f"labels/tier2/queries/gate{number}/queries.yaml",
            "judge_partition_id": JUDGE_PARTITION,
        }
        fields.update(over)
        return GateSetRequest(**fields)

    def register(self, number: int = 1) -> str:
        return register_gate_set(
            self.request(number), paths=self.paths, sources=self.sources, config=self.config
        ).eval_set_id

    # -- models
    def _lineage(
        self,
        manifest: ModelManifest,
        variant: str,
        twin: str | None,
        negative: bool,
        over: Mapping[str, Any],
        blocks: Mapping[str, Mapping[str, Any]],
        extra: Mapping[str, Any] | None = None,
        exclusion: tuple[str, ...] = (),
    ) -> bytes:
        sha = "a" * 64
        fields: dict[str, Any] = {
            "profile": manifest.profile.value,
            "variant": variant,
            "model_sha256": manifest.model_sha256,
            "masked_model_sha256": twin,
            "dataset_fingerprint": manifest.dataset_fingerprint,
            "training_corpora": [BURNED],
            "episode_ids": [ulid(i) for i in range(20)],
            "query_hashes": [sha],
            "tier1": {
                "frames_corpus": BURNED,
                "frames_version": "frames-v",
                "frames_manifest_sha256": sha,
                "qrels_version": "qrels-v",
                "qrels_manifest_sha256": sha,
                "n_train_queries": 10,
                "n_val_queries": 5,
            },
            "tier3": {
                "cutoff": "2026-11-29T00:00:00+00:00",
                "training_corpus": BURNED,
                "n_queries": 200,
                "n_rows": 2000,
                "grade_counts": {"0": 1800, "1": 200},
                "exclusions": {},
                "eta": 1.0,
                "eta_source": "assumed",
                "scheme": "S2",
                "floor": 0.1,
                "alpha": 0.3,
                "val_scores": {"0.3": 0.5},
                "val_metric": "ndcg@10",
                "label_gain": [0, 1, 3, 15, 63],
                "eta_report_sha256": None,
                "session_manifest_sha256s": [],
                "training_rows": training_rows(),
            },
            "config_sha256s": {
                "search/dtw.yaml": dtw_config_sha256(),
                TRAINER_KEY: trainer_sha256(trainer_config(manifest.profile, exclusion)),
            },
            "training_exclusion": sorted(exclusion),
            "negative_control": {"shuffle_seed": self.config.negative_control.shuffle_seed}
            if negative
            else None,
        }
        for name, changes in blocks.items():
            fields[name] = {**fields[name], **changes}
        fields.update(extra or {})
        fields.update(over)
        return Lineage.sealed(fields).to_json().encode()

    def candidate(
        self,
        kind: Kind,
        *,
        profile: RankingProfile = ANOMALY,
        seed: int = 0,
        negative: bool = False,
        lineage: Mapping[str, Any] | None = None,
        root: Path | None = None,
        masked_root: Path | None = None,
        tier1: Mapping[str, Any] | None = None,
        tier3: Mapping[str, Any] | None = None,
        nulls: bool | None = None,
        n_null: int | None = None,
        exclusion: tuple[str, ...] = (),
        twin_mask: tuple[str, ...] | None = None,
        twin_lineage: Mapping[str, Any] | None = None,
    ) -> str:
        """Export a candidate (and its twin) with lineage; returns the version. ``lineage``
        replaces top-level lineage fields, ``tier1`` / ``tier3`` single fields of those blocks.

        ``nulls`` (default: unless ``negative``) publishes the candidate's null ensemble
        (``n_null`` members per family, default the world's) and names it in the lineage.
        ``exclusion`` is the training exclusion of the run (full model, twin and nulls);
        ``twin_mask`` replaces the twin's ablation mask (the exclusion is still added), to plant
        a twin whose mask is not exclusion union ablation; ``twin_lineage`` replaces top-level
        fields of the TWIN's lineage only."""
        from datetime import UTC, datetime, timedelta

        exclusion = tuple(sorted(exclusion))
        full = trained(profile, kind, False, seed, exclusion)
        twin = trained(profile, kind, True, seed, exclusion)
        if twin_mask is not None:
            twin = train_profile(
                planted_training_set(profile, kind, seed),
                profile,
                trainer_config(profile, exclusion),
                feature_mask=twin_mask,
            )
        self._exports = len(list(self.data.rglob("manifest.json")))
        when = datetime(2026, 11, 29, tzinfo=UTC) + timedelta(seconds=self._exports)
        over = dict(lineage or {})
        blocks = {"tier1": dict(tier1 or {}), "tier3": dict(tier3 or {})}
        twin_sha = hashlib.sha256(twin.model_text().encode()).hexdigest()

        with_nulls = (not negative) if nulls is None else nulls
        ensemble = null_ensemble_of(profile, kind, seed, n_null or self.n_null, exclusion)

        def files(variant: str, other: str | None) -> Callable[[ModelManifest], dict[str, bytes]]:
            def build(m: ModelManifest) -> dict[str, bytes]:
                extra: dict[str, Any] = {}
                if variant == "full" and with_nulls:
                    extra["null_ensemble_sha256"] = publish_null_ensemble(
                        ensemble,
                        root=self.paths.candidates_null,
                        candidate_version=m.version,
                        candidate_model_sha256=m.model_sha256,
                        candidate_dataset_fingerprint=m.dataset_fingerprint,
                        created_at=when,
                    )
                chosen = {**over, **(twin_lineage or {})} if variant == "masked" else over
                return {
                    LINEAGE_FILE: self._lineage(
                        m, variant, other, negative, chosen, blocks, extra, exclusion
                    )
                }

            return build

        export_model_dir(
            twin,
            root=masked_root or self.paths.candidates_masked,
            created_at=when,
            extra_files=files("masked", None),
        )
        return export_model_dir(
            full,
            root=root or self.paths.candidates,
            created_at=when,
            extra_files=files("full", twin_sha),
        ).version

    def block_of(self, profile: RankingProfile, version: str, evidence: Evidence) -> ModelBlock:
        """Publish a candidate into the served roots and describe it as a pointer block."""
        source = self.paths.candidates / profile.value / version
        manifest = publish_model_dir(source, self.paths.models)
        lineage = Lineage.model_validate_json((source / LINEAGE_FILE).read_bytes())
        twin_sha = lineage.masked_model_sha256
        assert twin_sha is not None
        twin_dir = next(
            d
            for d in (self.paths.candidates_masked / profile.value).iterdir()
            if d.name.endswith(twin_sha[:12])
        )
        publish_model_dir(twin_dir, self.paths.masked)
        return ModelBlock(
            version, manifest.model_sha256, manifest.manifest_sha256, twin_sha, evidence
        )

    def bootstrap(
        self,
        kind: Kind,
        *,
        profile: RankingProfile = ANOMALY,
        seed: int = 1,
    ) -> Pointer:
        """A served bootstrap incumbent (no lineage: exactly what ``promote init`` leaves)."""
        version = self.candidate(kind, profile=profile, seed=seed, nulls=False)
        block = self.block_of(
            profile,
            version,
            Evidence(
                kind="adr-0012-evidence",
                run_id="p3-eval-test",
                report_sha256="b" * 64,
                eval_set_id=None,
                look_no=None,
                fresh=False,
                rrf_verdict="PASS",
            ),
        )
        for root in (self.paths.models, self.paths.masked):
            for path in (root / profile.value).glob(f"*/{LINEAGE_FILE}"):
                path.unlink()
        pointer = build_pointer(profile, "bootstrap", served=block)
        before = read_pointer(self.paths.models, profile)
        with promotion_lock(self.paths, timeout_sec=5) as lock:
            write_pointer(lock, pointer, expected_digest=before.digest)
        return pointer

    # -- running
    def _judge_for(self, record: GateSetRecord) -> PlantedJudge:
        return self.judge

    def deps(self, **over: Any) -> GateDependencies:
        fields: dict[str, Any] = {
            "sources": self.sources,
            "evaluator": self.evaluator,
            "judge_factory": self._judge_for,
            "tagger": self.tagger,
            "config": self.config,
            "eval_config": load_eval_config(),
            "ship": self.ship,
            "committed_trainer": self._committed_trainer,
        }
        fields.update(over)
        return GateDependencies(**fields)

    def _committed_trainer(self) -> TrainerConfig:
        return self.trainer

    def promote(
        self,
        version: str,
        eval_set_id: str,
        *,
        profile: RankingProfile = ANOMALY,
        share: int = 10_000,
        negative: bool = False,
        rrf_only: frozenset[RankingProfile] = frozenset(),
        **deps: Any,
    ) -> PromoteOutcome:
        """``rrf_only`` defaults to EMPTY here so the N5 tests (mining) keep running; the scope
        tests pass ``RRF_ONLY_PROFILES`` (the library default) explicitly."""
        return run_promotion(
            self.settings,
            PromoteRequest(profile, version, eval_set_id, share, negative),
            dependencies=self.deps(**deps),
            rrf_only=rrf_only,
        )

    def pointer(self, profile: RankingProfile = ANOMALY) -> Pointer:
        read = read_pointer(self.paths.models, profile)
        assert read.pointer is not None, read.reason
        return read.pointer

    def pointer_bytes(self, profile: RankingProfile = ANOMALY) -> bytes:
        return self.paths.pointer(profile).read_bytes()

    def ledger(self) -> LedgerView:
        return Ledger(self.paths.ledger).read()

    def kinds(self) -> list[str]:
        return [r.body.kind for r in self.ledger().records]


def crash_promotion(root: str, version: str, eval_set_id: str, point: str) -> None:
    """Run in a subprocess: a promotion that SIGKILLs itself at checkpoint ``point``."""

    def kill(name: str) -> None:
        if name == point:
            os.kill(os.getpid(), signal.SIGKILL)

    GateWorld(Path(root)).promote(version, eval_set_id, checkpoint=kill)
    raise SystemExit(f"checkpoint {point} was never reached")
