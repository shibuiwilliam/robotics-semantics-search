"""Fresh evaluation ("gate") sets: registration, verification and freshness (ADR-0013 D-9).

A registration writes ``reports/p4-gate/sets/<eval_set_id>/gate_set.json`` and a ledger entry that
pins its sha256. ``eval_set_id`` is the first 16 hex of the sha256 of the set's IDENTITY (corpus
fingerprint, run seed, index manifest hash, episode ids and the hash of their reproducibility keys,
Tier 1 manifest hash and seed, Tier 2 query-file hash and counts, judge partition): no names, no
times. Every rule fails closed: something that cannot be read rejects the set or the run.

Rules enforced at registration (D-9 1 to 4): the named index manifest holds the named corpus,
enough episodes, a new run seed, no reproducibility
key shared with a burned corpus (``bench-medium``) or an earlier set, a corpus-scoped Tier 1
version with another seed than the collection's, new bilingual Tier 2 queries in a structurally
sound file (``gate_tier2_structure``, the checks of ``check-tier2``) and the ADR-0011 judge
partition. Rules checked per run (:func:`freshness_problems`): nothing shared with the
lineage of the candidate or of a served model; a served model without lineage must be a bootstrap
model.

What cannot be checked by code: that the Tier 2 queries were written without access to model
outputs.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Protocol, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from robosearch.ltr._eval.bootstrap import cluster_key_tier2
from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._export.lineage import Lineage
from robosearch.ltr._promotion.config import PromotionConfig
from robosearch.ltr._promotion.errors import GateSetError, PromotionRefusedError
from robosearch.ltr._promotion.gate_tier2_structure import tier2_structure_problems
from robosearch.ltr._promotion.ledger import Ledger, LedgerView, RegistrationBody
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr._promotion.pointer import promotion_lock
from robosearch.schemas import IndexManifest, RankingProfile, query_hash_of
from robosearch.schemas.episode import EpisodeRecord
from robosearch.settings import Settings

__all__ = [
    "GATE_SET_SCHEMA",
    "FreshnessModel",
    "GateSetIdentity",
    "GateSetRecord",
    "GateSetRequest",
    "GateSources",
    "LakeGateSources",
    "Tier1Info",
    "eval_set_id_of",
    "freshness_problems",
    "load_gate_set",
    "load_gate_tier2",
    "parse_tier2_queries",
    "register_gate_set",
    "registered_gate_data",
    "registered_sets",
    "reproducibility_key",
    "verify_gate_set",
]

GATE_SET_SCHEMA: Final[str] = "robosearch-gate-set-v1"
RECORD_FILE: Final[str] = "gate_set.json"
_Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha(obj: object) -> str:
    return _sha(canonical_json(obj).encode("utf-8"))


def reproducibility_key(episode: EpisodeRecord) -> str:
    """sha256 of ``(mjcf_sha256, asset_manifest_sha256, random_seed, controller_id, canonical
    controller_params)`` (D-9)."""
    return _canonical_sha(
        [
            episode.mjcf_sha256,
            episode.asset_manifest_sha256,
            episode.random_seed,
            episode.controller_id,
            episode.controller_params,
        ]
    )


@dataclass(frozen=True, slots=True)
class Tier1Info:
    """What registration reads of one Tier 1 qrels version of the gate corpus."""

    manifest_sha256: str
    seed: int
    pool_scope: str
    corpus: str
    corpus_fingerprint: str
    config_sha256: str
    query_hashes: tuple[str, ...]


class GateSources(Protocol):
    """Read-only access to the facts a gate set is built from (all fail by raising)."""

    def corpus_episodes(self, corpus: str) -> Mapping[str, str]:
        """``{episode_id: reproducibility key}`` of a corpus (empty: unknown corpus)."""
        ...

    def episode_keys(self, episode_ids: Sequence[str]) -> Mapping[str, str]:
        """Keys of the given episodes; ids missing from the catalog are absent."""
        ...

    def corpus_fingerprint(self, corpus: str) -> str: ...

    def corpus_run_seed(self, corpus: str) -> int | None:
        """The pinned run seed of ``configs/sim/<corpus>.yaml`` (``None``: no such config)."""
        ...

    def index_manifest_sha256(self, index_name: str) -> str: ...

    def index_corpus_name(self, index_name: str) -> str:
        """``corpus_name`` of the index manifest."""
        ...

    def tier1(self, corpus: str, version: str) -> Tier1Info: ...

    def expected_tier1_config_sha256(self) -> str:
        """Hash of ``labels.yaml`` with ``pool_scope: corpus``."""
        ...

    def file_bytes(self, relative: str) -> bytes:
        """A file under the data directory, by relative path."""
        ...


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class GateSetIdentity(_Frozen):
    """The content ``eval_set_id`` is the hash of (no names, no times)."""

    corpus_fingerprint: str = Field(min_length=1)
    run_seed: int = Field(ge=0)
    index_manifest_sha256: _Sha
    episode_ids: tuple[str, ...]
    reproducibility_keys_sha256: _Sha
    tier1_manifest_sha256: _Sha
    tier1_seed: int
    tier2_queries_sha256: _Sha
    tier2_counts: dict[str, int]
    judge_partition_id: str = Field(min_length=1)


def eval_set_id_of(identity: GateSetIdentity) -> str:
    return _canonical_sha(identity.model_dump(mode="json"))[:16]


class GateSetRecord(_Frozen):
    """``gate_set.json``."""

    schema_id: Literal["robosearch-gate-set-v1"] = Field(alias="schema")
    eval_set_id: Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]
    corpus_name: str = Field(min_length=1)
    index_name: str = Field(min_length=1)
    tier1_version: str = Field(min_length=1)
    tier2_queries: str = Field(min_length=1)  # relative to the data directory
    identity: GateSetIdentity
    reproducibility_keys: tuple[str, ...]
    tier1_query_hashes: tuple[str, ...]
    tier2_query_hashes: tuple[str, ...]
    registered_at: str


@dataclass(frozen=True, slots=True)
class GateSetRequest:
    """``robosearch eval gate-set register``. ``tier2_queries``: path relative to the data dir."""

    corpus_name: str
    run_seed: int
    index_name: str
    tier1_version: str
    tier2_queries: str
    judge_partition_id: str


# ---------------------------------------------------------------------------------- tier 2
def _structure_problems(blob: bytes) -> list[str]:
    """The structural findings of a file that :func:`parse_tier2_queries` accepted."""
    document = cast("dict[str, Any]", yaml.safe_load(blob.decode("utf-8")))
    problems, _ = tier2_structure_problems(list(cast("list[object]", document["queries"])))
    return [f"Tier 2 query file: {p}" for p in problems]


def parse_tier2_queries(blob: bytes) -> list[Tier2Query]:
    """The queries of a gate Tier 2 file, by query id; :class:`GateSetError` if malformed."""
    try:
        raw = cast("dict[str, Any]", yaml.safe_load(blob.decode("utf-8")))
        out: list[Tier2Query] = []
        for item in cast("list[dict[str, Any]]", raw["queries"]):
            text = str(item["text"])
            out.append(
                Tier2Query(
                    str(item["id"]),
                    str(item["lang"]),
                    RankingProfile(str(item["profile"])).value,
                    text,
                    query_hash_of(text),
                    cast("Mapping[str, Any]", item.get("intended") or {}),
                )
            )
    except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise GateSetError(f"the Tier 2 query file is malformed ({type(exc).__name__})") from None
    if len({q.query_id for q in out}) != len(out):
        raise GateSetError("the Tier 2 query file has duplicate query ids")
    return sorted(out, key=lambda q: q.query_id)


def _read(sources: GateSources, relative: str, what: str) -> bytes:
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise GateSetError(f"{what} must be a path relative to the data directory")
    try:
        return sources.file_bytes(relative)
    except OSError as exc:
        raise GateSetError(f"{what} cannot be read ({exc.strerror or 'I/O error'})") from None


def load_gate_tier2(sources: GateSources, record: GateSetRecord) -> list[Tier2Query]:
    """The registered Tier 2 queries (verified against the identity's file hash)."""
    blob = _read(sources, record.tier2_queries, "the Tier 2 query file")
    if _sha(blob) != record.identity.tier2_queries_sha256:
        raise GateSetError("the Tier 2 query file changed since the set was registered")
    return parse_tier2_queries(blob)


def _tier2_problems(
    queries: Sequence[Tier2Query], config: PromotionConfig
) -> tuple[list[str], dict[str, int]]:
    problems: list[str] = []
    counts: dict[str, int] = {}
    cfg = config.gate_set
    hashes = [q.query_hash for q in queries]
    if len(set(hashes)) != len(hashes):
        problems.append("the Tier 2 queries repeat a query text")
    for profile in RankingProfile:
        mine = [q for q in queries if q.profile == profile.value]
        counts[profile.value] = len(mine)
        langs: dict[str, set[str]] = {}
        for q in mine:
            langs.setdefault(cluster_key_tier2(q.query_id), set()).add(q.lang)
        pairs = sum(1 for v in langs.values() if {"en", "ja"} <= v)
        if len(mine) < cfg.min_tier2_queries_per_profile:
            problems.append(
                f"{profile.value}: {len(mine)} Tier 2 queries "
                f"(need {cfg.min_tier2_queries_per_profile})"
            )
        if pairs < cfg.min_tier2_twin_pairs_per_profile:
            problems.append(
                f"{profile.value}: {pairs} EN/JA twin pairs "
                f"(need {cfg.min_tier2_twin_pairs_per_profile})"
            )
    return problems, counts


# ------------------------------------------------------------------------------ registry
def _record_path(paths: PromotionPaths, eval_set_id: str) -> Path:
    return paths.sets_dir / eval_set_id / RECORD_FILE


def load_gate_set(paths: PromotionPaths, view: LedgerView, eval_set_id: str) -> GateSetRecord:
    """The registered record of ``eval_set_id``, verified against the ledger's hash."""
    entry = view.registrations().get(eval_set_id)
    if entry is None:
        raise GateSetError(f"gate set {eval_set_id!r} is not registered")
    try:
        blob = _record_path(paths, eval_set_id).read_bytes()
    except OSError as exc:
        raise GateSetError(
            f"the record of gate set {eval_set_id} cannot be read ({exc.strerror})"
        ) from None
    if _sha(blob) != entry.record_sha256:
        raise GateSetError(f"the record of gate set {eval_set_id} was altered")
    try:
        record = GateSetRecord.model_validate_json(blob)
    except ValidationError:
        raise GateSetError(f"the record of gate set {eval_set_id} is malformed") from None
    if record.eval_set_id != eval_set_id or eval_set_id_of(record.identity) != eval_set_id:
        raise GateSetError(f"the record of gate set {eval_set_id} does not match its id")
    return record


def registered_sets(paths: PromotionPaths, view: LedgerView) -> tuple[GateSetRecord, ...]:
    """Every registered set (each verified; one unreadable record fails the call)."""
    return tuple(load_gate_set(paths, view, i) for i in view.registrations())


def registered_gate_data(paths: PromotionPaths) -> tuple[frozenset[str], frozenset[str]]:
    """``(corpus names, episode ids)`` of EVERY registered gate set: what Tier 3 may never train
    on (ADR-0008 A1.8, ADR-0013 D-9.5). Raises when the ledger or a record cannot be read."""
    view = Ledger.of(paths).read()
    records = registered_sets(paths, view)
    return (
        frozenset(r.corpus_name for r in records),
        frozenset(e for r in records for e in r.identity.episode_ids),
    )


def _build_record(
    request: GateSetRequest, sources: GateSources, config: PromotionConfig, now: datetime
) -> tuple[GateSetRecord, list[str], list[Tier2Query]]:
    problems: list[str] = []
    cfg = config.gate_set
    episodes = dict(sources.corpus_episodes(request.corpus_name))
    if not episodes:
        raise PromotionRefusedError(f"corpus {request.corpus_name!r} has no episodes")
    tier1 = sources.tier1(request.corpus_name, request.tier1_version)
    blob = _read(sources, request.tier2_queries, "the Tier 2 query file")
    queries = parse_tier2_queries(blob)
    fingerprint = sources.corpus_fingerprint(request.corpus_name)
    t2_problems, counts = _tier2_problems(queries, config)
    problems += _structure_problems(blob) + t2_problems
    indexed = sources.index_corpus_name(request.index_name)
    if indexed != request.corpus_name:
        problems.append(
            f"index {request.index_name!r} holds corpus {indexed!r}, not {request.corpus_name!r}"
        )
    if request.corpus_name in cfg.burned_corpora:
        problems.append(f"corpus {request.corpus_name!r} is burned (training or test looks)")
    if len(episodes) < cfg.min_episodes:
        problems.append(f"{len(episodes)} episodes (a gate set needs at least {cfg.min_episodes})")
    if request.run_seed in cfg.training_run_seeds:
        problems.append(f"run seed {request.run_seed} is the seed of a training corpus")
    pinned = sources.corpus_run_seed(request.corpus_name)
    if pinned is not None and pinned != request.run_seed:
        problems.append(
            f"run seed {request.run_seed} differs from the corpus config's run_seed {pinned}"
        )
    if tier1.corpus != request.corpus_name or tier1.corpus_fingerprint != fingerprint:
        problems.append("the Tier 1 qrels belong to another corpus or corpus fingerprint")
    if tier1.pool_scope != "corpus":
        problems.append("the Tier 1 qrels of a gate set need pool_scope: corpus")
    elif tier1.config_sha256 != sources.expected_tier1_config_sha256():
        problems.append("the Tier 1 qrels were built with another labels.yaml")
    if tier1.seed == cfg.collection_seed:
        problems.append(f"the Tier 1 seed must differ from the collection seed {tier1.seed}")
    if request.judge_partition_id != cfg.judge_partition_id:
        problems.append("the judge partition is not the ADR-0011 partition")
    ids = tuple(sorted(episodes))
    keys = tuple(episodes[i] for i in ids)
    identity = GateSetIdentity(
        corpus_fingerprint=fingerprint,
        run_seed=request.run_seed,
        index_manifest_sha256=sources.index_manifest_sha256(request.index_name),
        episode_ids=ids,
        reproducibility_keys_sha256=_canonical_sha(sorted(keys)),
        tier1_manifest_sha256=tier1.manifest_sha256,
        tier1_seed=tier1.seed,
        tier2_queries_sha256=_sha(blob),
        tier2_counts=counts,
        judge_partition_id=request.judge_partition_id,
    )
    record = GateSetRecord.model_validate(
        {
            "schema": GATE_SET_SCHEMA,
            "eval_set_id": eval_set_id_of(identity),
            "corpus_name": request.corpus_name,
            "index_name": request.index_name,
            "tier1_version": request.tier1_version,
            "tier2_queries": request.tier2_queries,
            "identity": identity.model_dump(mode="json"),
            "reproducibility_keys": list(keys),
            "tier1_query_hashes": sorted(set(tier1.query_hashes)),
            "tier2_query_hashes": sorted({q.query_hash for q in queries}),
            "registered_at": now.astimezone(UTC).isoformat(timespec="seconds"),
        }
    )
    return record, problems, queries


def _independence_problems(
    record: GateSetRecord,
    earlier: Sequence[GateSetRecord],
    sources: GateSources,
    config: PromotionConfig,
) -> list[str]:
    """D-9 rules 1, 2 and 4 against burned corpora, earlier sets and the v1 Tier 2 file."""
    problems: list[str] = []
    cfg = config.gate_set
    keys = set(record.reproducibility_keys)
    ids = set(record.identity.episode_ids)
    for corpus in cfg.burned_corpora:
        burned = sources.corpus_episodes(corpus)
        if not burned:
            problems.append(f"the catalog rows of {corpus!r} cannot be read")
            continue
        shared = len(keys & set(burned.values()))
        if shared or ids & set(burned):
            problems.append(
                f"{shared} reproducibility key(s) / {len(ids & set(burned))} episode id(s) are "
                f"shared with {corpus!r}"
            )
    v1 = _read(sources, cfg.tier2_v1_queries, "the v1 Tier 2 query file")
    if _sha(v1) != cfg.tier2_v1_queries_sha256:
        problems.append("the v1 Tier 2 query file differs from its pinned sha256")
    else:
        overlap = set(record.tier2_query_hashes) & {q.query_hash for q in parse_tier2_queries(v1)}
        if overlap:
            problems.append(f"{len(overlap)} Tier 2 queries are already in the v1 query file")
    for other in earlier:
        if other.identity.run_seed == record.identity.run_seed:
            problems.append(f"run seed already used by gate set {other.eval_set_id}")
        if keys & set(other.reproducibility_keys) or ids & set(other.identity.episode_ids):
            problems.append(f"episodes are shared with gate set {other.eval_set_id}")
        if set(record.tier2_query_hashes) & set(other.tier2_query_hashes):
            problems.append(f"Tier 2 queries are shared with gate set {other.eval_set_id}")
    return problems


def register_gate_set(
    request: GateSetRequest,
    *,
    paths: PromotionPaths,
    sources: GateSources,
    config: PromotionConfig,
    now: datetime | None = None,
) -> GateSetRecord:
    """Register a fresh set (before any candidate is scored on it).

    Registering the identical content again returns the stored record without a new entry.
    :class:`PromotionRefusedError` lists every violated rule; nothing is written then.
    """
    moment = now or datetime.now(UTC)
    with promotion_lock(paths, timeout_sec=config.lock_timeout_sec):
        ledger = Ledger.of(paths)
        view = ledger.read()
        record, problems, _ = _build_record(request, sources, config, moment)
        if record.eval_set_id in view.registrations():
            return load_gate_set(paths, view, record.eval_set_id)
        earlier = registered_sets(paths, view)
        problems += _independence_problems(record, earlier, sources, config)
        if problems:
            raise PromotionRefusedError(problems)
        data = (
            canonical_json(record.model_dump(mode="json", by_alias=True), indent=1) + "\n"
        ).encode("utf-8")
        target = _record_path(paths, record.eval_set_id)
        if os.path.lexists(target):
            # left by a registration that crashed before its ledger entry: only identical content
            # (apart from the time) may be adopted
            old = GateSetRecord.model_validate_json(target.read_bytes())
            if old.model_copy(update={"registered_at": record.registered_at}) != record:
                raise GateSetError("an unrecorded gate set record with other content exists")
        # a crash from here on leaves an (empty) ledger next to the record, never a missing one
        ledger.create()
        atomic_write_bytes(target, data)
        ledger.append(
            RegistrationBody(
                eval_set_id=record.eval_set_id,
                record_sha256=_sha(data),
                corpus_name=record.corpus_name,
                run_seed=record.identity.run_seed,
            ),
            now=moment,
        )
    return record


def verify_gate_set(record: GateSetRecord, sources: GateSources) -> list[str]:
    """How the current data differ from the registered identity (empty: the set verifies)."""
    problems: list[str] = []
    identity = record.identity
    episodes = dict(sources.corpus_episodes(record.corpus_name))
    if tuple(sorted(episodes)) != identity.episode_ids:
        problems.append("the corpus episodes differ from the registered ones")
    elif _canonical_sha(sorted(episodes.values())) != identity.reproducibility_keys_sha256:
        problems.append("the reproducibility keys differ from the registered ones")
    if sources.corpus_fingerprint(record.corpus_name) != identity.corpus_fingerprint:
        problems.append("the corpus fingerprint changed")
    if sources.index_manifest_sha256(record.index_name) != identity.index_manifest_sha256:
        problems.append("the index manifest changed")
    if sources.index_corpus_name(record.index_name) != record.corpus_name:
        problems.append("the index does not hold the corpus of the set")
    tier1 = sources.tier1(record.corpus_name, record.tier1_version)
    if tier1.manifest_sha256 != identity.tier1_manifest_sha256:
        problems.append("the Tier 1 qrels changed")
    if tier1.config_sha256 != sources.expected_tier1_config_sha256():
        problems.append("labels.yaml changed since the Tier 1 qrels were built")
    blob = _read(sources, record.tier2_queries, "the Tier 2 query file")
    if _sha(blob) != identity.tier2_queries_sha256:
        problems.append("the Tier 2 query file changed")
    return problems


# ----------------------------------------------------------------------------- freshness
@dataclass(frozen=True, slots=True)
class FreshnessModel:
    """One model whose training data must not touch the set. ``bootstrap``: its evidence is
    ``adr-0012-evidence`` (only such a model may lack a lineage)."""

    label: str
    lineage: Lineage | None
    bootstrap: bool = False


def freshness_problems(
    record: GateSetRecord,
    models: Sequence[FreshnessModel],
    sources: GateSources,
    config: PromotionConfig,
) -> list[str]:
    """D-9 rule 2 (and 4) for the candidate and every served model; fails closed."""
    problems: list[str] = []
    keys = set(record.reproducibility_keys)
    ids = set(record.identity.episode_ids)
    queries = set(record.tier2_query_hashes)
    for corpus in config.gate_set.burned_corpora:
        burned = sources.corpus_episodes(corpus)
        if not burned:
            problems.append(f"the catalog rows of {corpus!r} cannot be read")
        elif keys & set(burned.values()) or ids & set(burned):
            problems.append(f"the set shares episodes or reproducibility keys with {corpus!r}")
    for model in models:
        lineage = model.lineage
        if lineage is None:
            if not model.bootstrap:
                problems.append(f"{model.label}: no lineage and not a bootstrap model")
            continue
        if record.corpus_name in lineage.training_corpora:
            problems.append(f"{model.label}: trained on the gate corpus")
        for corpus in lineage.training_corpora:
            if sources.corpus_run_seed(corpus) == record.identity.run_seed:
                problems.append(f"{model.label}: a training corpus has the set's run seed")
        trained = sources.episode_keys(lineage.episode_ids)
        missing = set(lineage.episode_ids) - set(trained)
        if missing:
            problems.append(
                f"{model.label}: {len(missing)} lineage episode(s) are not in the catalog"
            )
        shared = len(keys & set(trained.values()))
        if shared or ids & set(lineage.episode_ids):
            problems.append(
                f"{model.label}: the lineage shares {shared} reproducibility key(s) / "
                f"{len(ids & set(lineage.episode_ids))} episode(s) with the set"
            )
        overlap = queries & set(lineage.query_hashes)
        if overlap:
            problems.append(f"{model.label}: {len(overlap)} Tier 2 queries were training queries")
    return problems


# ------------------------------------------------------------------------------ the lake
class LakeGateSources:
    """:class:`GateSources` over the data lake of ``settings`` (read only)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._all: dict[str, str] | None = None

    def _catalog(self) -> Any:
        from robosearch.storage.catalog import Catalog
        from robosearch.storage.lake_paths import LakePaths

        return Catalog(LakePaths.from_settings(self._settings))

    def corpus_episodes(self, corpus: str) -> Mapping[str, str]:
        rows = cast("list[EpisodeRecord]", self._catalog().query_episodes(run_id=corpus))
        return {e.episode_id: reproducibility_key(e) for e in rows}

    def episode_keys(self, episode_ids: Sequence[str]) -> Mapping[str, str]:
        if self._all is None:
            rows = cast("list[EpisodeRecord]", self._catalog().query_episodes())
            self._all = {e.episode_id: reproducibility_key(e) for e in rows}
        return {i: self._all[i] for i in episode_ids if i in self._all}

    def corpus_fingerprint(self, corpus: str) -> str:
        from robosearch.ltr._labels.tier1_config import load_tier1_config
        from robosearch.ltr._labels.tier1_table import load_corpus_table
        from robosearch.storage.lake_paths import LakePaths

        cfg = load_tier1_config()
        return load_corpus_table(
            LakePaths.from_settings(self._settings),
            corpus,
            phase_min_overlap_frac=cfg.phase_min_overlap_frac,
        ).fingerprint

    def corpus_run_seed(self, corpus: str) -> int | None:
        from robosearch.ltr._eval.config import repo_root

        if Path(corpus).name != corpus:
            return None
        path = repo_root() / "configs" / "sim" / f"{corpus}.yaml"
        if not path.is_file():
            return None
        found = _find_key(
            cast("object", yaml.safe_load(path.read_text(encoding="utf-8"))), "run_seed"
        )
        return found if isinstance(found, int) else None

    def _index_manifest(self, index_name: str) -> bytes:
        if Path(index_name).name != index_name:
            raise GateSetError("invalid index name")
        path = self._settings.index_dir / index_name / "index_manifest.json"
        try:
            return path.read_bytes()
        except OSError as exc:
            raise GateSetError(f"no index named {index_name!r} ({exc.strerror})") from None

    def index_manifest_sha256(self, index_name: str) -> str:
        return _sha(self._index_manifest(index_name))

    def index_corpus_name(self, index_name: str) -> str:
        blob = self._index_manifest(index_name)
        try:
            return IndexManifest.model_validate_json(blob).corpus_name
        except ValidationError:
            raise GateSetError(f"the manifest of index {index_name!r} is malformed") from None

    def tier1(self, corpus: str, version: str) -> Tier1Info:
        from robosearch.ltr._eval.data import load_tier1_dir

        if Path(corpus).name != corpus or Path(version).name != version:
            raise GateSetError("invalid corpus or Tier 1 version name")
        try:
            found = load_tier1_dir(self._settings.labels_dir / "tier1", corpus, version)
        except (OSError, ValueError) as exc:
            raise GateSetError(
                f"Tier 1 version {corpus}/{version} cannot be read ({type(exc).__name__})"
            ) from None
        q = found.qrels
        return Tier1Info(
            found.manifest_sha256,
            q.seed,
            q.pool_scope,
            q.corpus,
            q.fingerprint,
            q.config_sha256,
            tuple(sorted({x.query_hash for x in q.queries if x.query_hash is not None})),
        )

    def expected_tier1_config_sha256(self) -> str:
        from robosearch.ltr._labels.tier1_config import config_sha256, load_tier1_config

        return config_sha256(load_tier1_config().model_copy(update={"pool_scope": "corpus"}))

    def file_bytes(self, relative: str) -> bytes:
        return (Path(self._settings.data_dir) / relative).read_bytes()


def _find_key(obj: object, key: str) -> object:
    if isinstance(obj, Mapping):
        mapping = cast("Mapping[object, object]", obj)
        if key in mapping:
            return mapping[key]
        for value in mapping.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    return None
