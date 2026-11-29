"""Tier 1 queries and qrels of a gate corpus (ADR-0013 D-8, D-9; task P4-10).

The unchanged Tier 1 labeler with two differences: ``pool_scope: corpus`` (every episode of a gate
corpus is held out, only the query's seed episode is removed) and a generator seed other than the
collection's. The version directory ``<data_dir>/labels/tier1/<corpus>/<version>/`` is create-only
(``ensure_tier1``): an existing version is read back and verified, never rewritten, and versions of
other corpora are not touched. No leakage report is written (nothing trains on a gate set).

Before anything is written the build refuses: a burned corpus, the collection seed, a corpus with a
training run seed, an episode count below the gate-set minimum or different from the corpus config,
and (in :func:`~robosearch.ltr._labels.tier1_table.load_corpus_table`) an episode without
annotation.

``with_positive`` counts the queries with at least one positive in the corpus-wide pool. It is an
UPPER bound of the queries with a defined NDCG@10: the gate run scores only the production recall
pool and drops queries it cannot plan, and its report states the real number
(``n.tier1_defined_ndcg``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from robosearch.ltr._collect.tier1 import ensure_tier1
from robosearch.ltr._eval.config import repo_root
from robosearch.ltr._labels.tier1_config import Tier1Config, config_sha256, load_tier1_config
from robosearch.ltr._labels.tier1_table import SegmentTable, load_corpus_table
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.errors import PromotionRefusedError
from robosearch.ltr._promotion.gate_data_config import GateDataConfig, load_gate_data_config
from robosearch.ltr._promotion.gate_sets import LakeGateSources
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings
from robosearch.storage.lake_paths import LakePaths

__all__ = ["GateTier1Profile", "GateTier1Result", "build_gate_tier1", "gate_labels_config"]


@dataclass(frozen=True, slots=True)
class GateTier1Profile:
    queries: int
    with_positive: int
    required: int


@dataclass(frozen=True, slots=True, eq=False)
class GateTier1Result:
    """The version built (or read back) and whether it holds enough usable queries."""

    corpus: str
    version: str
    created: bool
    seed: int
    manifest_sha256: str
    config_sha256: str
    corpus_fingerprint: str
    run_seed: int | None
    n_episodes: int
    n_segments: int
    profiles: Mapping[str, GateTier1Profile]
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def location(self) -> str:
        """Relative to the data directory."""
        return f"labels/tier1/{self.corpus}/{self.version}"

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "corpus": self.corpus,
            "version": self.version,
            "location": self.location,
            "created": self.created,
            "seed": self.seed,
            "pool_scope": "corpus",
            "manifest_sha256": self.manifest_sha256,
            "config_sha256": self.config_sha256,
            "corpus_fingerprint": self.corpus_fingerprint,
            "run_seed": self.run_seed,
            "n_episodes": self.n_episodes,
            "n_segments": self.n_segments,
            "profiles": {
                name: {"queries": p.queries, "with_positive": p.with_positive,
                       "required": p.required}
                for name, p in self.profiles.items()
            },
            "problems": list(self.problems),
        }  # fmt: skip

    def lines(self) -> tuple[str, ...]:
        out = [
            f"gate Tier 1 {self.corpus}: version {self.version} "
            f"({'created' if self.created else 'already present, verified'})",
            f"  location (under the data directory): {self.location}",
            f"  seed {self.seed}, pool_scope corpus, {self.n_episodes} episodes, "
            f"{self.n_segments} segments, corpus run seed {self.run_seed}",
            f"  manifest sha256 {self.manifest_sha256}",
        ]
        out += [
            f"  {name}: queries={p.queries} with_positive={p.with_positive} "
            f"(required {p.required}; upper bound of the queries with a defined NDCG@10)"
            for name, p in self.profiles.items()
        ]
        out += [f"  problem: {p}" for p in self.problems]
        return tuple(out)


def gate_labels_config(base: Tier1Config | None = None) -> Tier1Config:
    """``labels.yaml`` with ``pool_scope: corpus``: what a gate registration expects."""
    return (base or load_tier1_config()).model_copy(update={"pool_scope": "corpus"})


def _configured_episodes(corpus: str) -> int | None:
    """``pass1.n_episodes`` of ``configs/sim/<corpus>.yaml`` (``None``: no such config)."""
    path = repo_root() / "configs" / "sim" / f"{corpus}.yaml"
    if Path(corpus).name != corpus or not path.is_file():
        return None
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, Mapping):
        return None
    pass1 = cast("Mapping[str, object]", raw).get("pass1")
    if not isinstance(pass1, Mapping):
        return None
    found = cast("Mapping[str, object]", pass1).get("n_episodes")
    return found if isinstance(found, int) else None


def build_gate_tier1(
    settings: Settings,
    config: GateDataConfig | None = None,
    *,
    promotion: PromotionConfig | None = None,
    table: SegmentTable | None = None,
) -> GateTier1Result:
    """Create (or read back) the gate corpus' Tier 1 version (module docstring).

    ``table`` is an injection point for tests (default: the annotated corpus of the data lake).
    :class:`PromotionRefusedError` lists the violated preconditions; nothing is written then. It
    is also raised, after the version was written, when a profile got no query at all.
    A result with ``problems`` means the version exists but holds too few usable queries.
    """
    cfg = config or load_gate_data_config()
    rules = (promotion or load_promotion_config()).gate_set
    labels = gate_labels_config()
    run_seed = LakeGateSources(settings).corpus_run_seed(cfg.corpus)
    problems: list[str] = []
    if cfg.corpus in rules.burned_corpora:
        problems.append(f"corpus {cfg.corpus!r} is burned (training or test looks)")
    if cfg.tier1.seed == rules.collection_seed:
        problems.append(f"the Tier 1 seed must differ from the collection seed {cfg.tier1.seed}")
    if run_seed in rules.training_run_seeds:
        problems.append(f"run seed {run_seed} is the seed of a training corpus")
    if problems:
        raise PromotionRefusedError(problems)
    if table is None:
        table = load_corpus_table(
            LakePaths.from_settings(settings),
            cfg.corpus,
            phase_min_overlap_frac=labels.phase_min_overlap_frac,
        )
    if table.corpus != cfg.corpus:
        raise PromotionRefusedError(f"the table belongs to corpus {table.corpus!r}")
    if table.n_episodes < rules.min_episodes:
        problems.append(
            f"{table.n_episodes} episodes (a gate set needs at least {rules.min_episodes})"
        )
    configured = _configured_episodes(cfg.corpus)
    if configured is not None and table.n_episodes != configured:
        problems.append(
            f"{table.n_episodes} annotated episodes, the corpus config asks for {configured}: "
            "finish the corpus build and annotation first"
        )
    if problems:
        raise PromotionRefusedError(problems)

    per_profile = {p: cfg.tier1.queries_per_profile[p] for p in RankingProfile}
    try:
        tier1 = ensure_tier1(
            table,
            settings.labels_dir / "tier1",
            seed=cfg.tier1.seed,
            cfg=labels,
            per_profile=per_profile,
            with_leakage=False,
        )
    except ValueError as exc:  # e.g. a profile without any eligible seed segment (no path in it)
        raise PromotionRefusedError(f"the Tier 1 version cannot be used: {exc}") from None
    qrels = tier1.qrels
    if qrels.pool_scope != "corpus" or qrels.config_sha256 != config_sha256(labels):
        raise PromotionRefusedError(
            f"the existing version {tier1.version} was not built with pool_scope corpus and the "
            "current labels.yaml"
        )
    positive = {str(q) for q in qrels.query_ids.tolist()}
    profiles: dict[str, GateTier1Profile] = {}
    short: list[str] = []
    for profile in RankingProfile:
        mine = [q.query_id for q in qrels.queries if q.profile is profile]
        found = GateTier1Profile(
            len(mine),
            sum(1 for q in mine if q in positive),
            cfg.tier1.required_with_positive[profile],
        )
        profiles[profile.value] = found
        if found.with_positive < found.required:
            short.append(
                f"{profile.value}: {found.with_positive} queries with a positive "
                f"(required {found.required}); do not register this version, raise "
                "queries_per_profile"
            )
    return GateTier1Result(
        corpus=cfg.corpus,
        version=tier1.version,
        created=tier1.created,
        seed=qrels.seed,
        manifest_sha256=tier1.manifest_sha256,
        config_sha256=qrels.config_sha256,
        corpus_fingerprint=qrels.fingerprint,
        run_seed=run_seed,
        n_episodes=table.n_episodes,
        n_segments=table.n_segments,
        profiles=profiles,
        problems=tuple(short),
    )
