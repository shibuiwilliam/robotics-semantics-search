"""Stage-B judging of a gate set: the pairs, the grades that never change and the local judge.

The union of the displayed top-10 of every compared ranker is judged (ADR-0013 D-8.3). Grades of a
gate set live in ``reports/p4-gate/sets/<eval_set_id>/grades.jsonl``: append-only and FIRST WINS,
so a stored successful grade never changes between looks (D-9) even if the judgment cache is
rewritten. A pair the judge fails on has no grade (and lowers the coverage). A judging job that
does not finish raises :class:`JudgingIncompleteError`: no decision is derived.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from filelock import FileLock

from robosearch.ltr._eval.scoring import QueryRecord
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._export.fsio import fsync_dir
from robosearch.ltr._promotion.errors import GateSetError, JudgingIncompleteError
from robosearch.ltr._promotion.gate_sets import GateSetRecord
from robosearch.settings import Settings

if TYPE_CHECKING:
    from robosearch.schemas import SegmentDocument

__all__ = [
    "GradeStore",
    "Grades",
    "LocalStageBJudge",
    "StageBJudge",
    "StageBPair",
    "fetch_segment_documents",
    "grades_by_query",
    "judge_with_local_provider",
    "stage_b_pairs_of",
]

GRADES_FILE: Final[str] = "grades.jsonl"
TOP_N: Final[int] = 10
_UNJUDGED_RANKERS: Final[frozenset[str]] = frozenset({"rrf_nms_only"})

Grades = dict[tuple[str, str], int]
"""``(query_hash, segment_id) -> grade``."""


@dataclass(frozen=True, slots=True)
class StageBPair:
    query_id: str
    query_hash: str
    segment_id: str
    profile: str
    lang: str
    text: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.query_hash, self.segment_id)


class StageBJudge(Protocol):
    """Judges the pairs of one gate set with the registered judge partition."""

    @property
    def partition_id(self) -> str: ...

    def judge(self, pairs: Sequence[StageBPair]) -> Mapping[tuple[str, str], int]:
        """Grades 0..4 of the pairs that could be judged (failed pairs are absent). Raises
        :class:`JudgingIncompleteError` (or anything else) if the job did not finish."""
        ...


def stage_b_pairs_of(
    records: Sequence[QueryRecord], queries: Mapping[str, Tier2Query], top_n: int = TOP_N
) -> list[StageBPair]:
    """The union of the top-``top_n`` of every compared ranker of every Tier 2 query."""
    out: dict[tuple[str, str], StageBPair] = {}
    for record in sorted(records, key=lambda r: r.query_id):
        if record.tier != 2:
            continue
        q = queries[record.query_id]
        for name in sorted(record.lists):
            if name in _UNJUDGED_RANKERS:
                continue
            for segment_id in record.lists[name].ids[:top_n]:
                pair = StageBPair(q.query_id, q.query_hash, segment_id, q.profile, q.lang, q.text)
                out.setdefault(pair.key, pair)
    return [out[k] for k in sorted(out, key=lambda k: (out[k].query_id, k[1]))]


def grades_by_query(grades: Mapping[tuple[str, str], int]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for (query_hash, segment_id), grade in sorted(grades.items()):
        out.setdefault(query_hash, {})[segment_id] = grade
    return out


class GradeStore:
    """The append-only, first-wins grades of one gate set."""

    def __init__(self, set_dir: Path) -> None:
        self.path = Path(set_dir) / GRADES_FILE

    def read(self) -> Grades:
        """Every stored grade. A torn final fragment is ignored; any other damage raises."""
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return {}
        out: Grades = {}
        for line in data[: data.rfind(b"\n") + 1].split(b"\n")[:-1]:
            try:
                row = cast("dict[str, Any]", json.loads(line))
                key = (str(row["query_hash"]), str(row["segment_id"]))
                grade = row["grade"]
                if type(grade) is not int or not 0 <= grade <= 4:
                    raise ValueError("grade")
            except (ValueError, KeyError, TypeError):
                raise GateSetError("the stored grades of the gate set are unreadable") from None
            out.setdefault(key, grade)
        return out

    def merge(self, new: Mapping[tuple[str, str], int]) -> Grades:
        """Durably add the grades of pairs not yet stored; returns all stored grades."""
        for grade in new.values():
            if type(grade) is not int or not 0 <= grade <= 4:
                raise ValueError(f"invalid grade {grade!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.path.with_name(f".{self.path.name}.lock"))):
            have = self.read()
            add = {k: v for k, v in sorted(new.items()) if k not in have}
            if add:
                payload = "".join(
                    json.dumps({"query_hash": q, "segment_id": s, "grade": g}, sort_keys=True)
                    + "\n"
                    for (q, s), g in add.items()
                ).encode("utf-8")
                existed = self.path.exists()
                data = self.path.read_bytes() if existed else b""
                committed = data.rfind(b"\n") + 1
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o644)
                try:
                    if committed < len(data):
                        os.ftruncate(fd, committed)
                    os.lseek(fd, committed, os.SEEK_SET)
                    view = memoryview(payload)
                    while view:
                        view = view[os.write(fd, view) :]
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if not existed:
                    fsync_dir(self.path.parent)
            return {**have, **add}


class LocalStageBJudge:
    """The ADR-0011 judge (``configs/providers.yaml`` ``judge`` row) over a gate set's documents.

    Text-only, resumable (``JudgeRunner`` + the judgment cache). The API tier is refused here:
    the registered partition is the local one. Loading the judge is heavy: run under the heavy
    lock.
    """

    def __init__(
        self,
        settings: Settings,
        record: GateSetRecord,
        *,
        announce: Callable[[str], None] | None = print,
    ) -> None:
        self._settings = settings
        self._record = record
        self._announce = announce

    @property
    def partition_id(self) -> str:
        return self._record.identity.judge_partition_id

    def judge(self, pairs: Sequence[StageBPair]) -> Mapping[tuple[str, str], int]:
        return judge_with_local_provider(
            self._settings,
            pairs,
            index_name=self._record.index_name,
            partition_id=self.partition_id,
            cache_root=self._settings.labels_dir / "tier2",
            announce=self._announce,
        )


def fetch_segment_documents(
    settings: Settings, index_name: str, segment_ids: Sequence[str]
) -> dict[str, SegmentDocument]:
    """The documents of ``segment_ids`` of the local index ``index_name``, read exactly as the
    gate judge reads them (the stored manifest with the current schema version and feature-spec
    hash, batches of 200). Ids absent from the index are absent from the result."""
    from robosearch.index.local_backend import LocalIndexBackendFactory
    from robosearch.schemas import (
        SCHEMA_VERSION,
        IndexManifest,
        feature_spec_hash,
        uri_from_local_path,
    )

    path = settings.index_dir / index_name
    stored = IndexManifest.model_validate_json(
        (path / "index_manifest.json").read_text(encoding="utf-8")
    )
    expected = stored.model_copy(
        update={"schema_version": SCHEMA_VERSION, "feature_spec_hash": feature_spec_hash()}
    )
    ids = sorted(set(segment_ids))
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), expected)
    try:
        docs: dict[str, SegmentDocument] = {}
        for lo in range(0, len(ids), 200):
            docs.update({d.segment_id: d for d in backend.fetch(ids[lo : lo + 200])})
    finally:
        backend.close()
    return docs


def judge_with_local_provider(
    settings: Settings,
    pairs: Sequence[StageBPair],
    *,
    index_name: str,
    partition_id: str,
    cache_root: Path,
    announce: Callable[[str], None] | None,
) -> Mapping[tuple[str, str], int]:
    """The judging job of :class:`LocalStageBJudge` over the documents of ``index_name``, with the
    judgment cache under ``cache_root`` (the gate: ``labels/tier2``; the runtime smoke test: a
    temporary directory, so that nothing of the gate's cache is read or written)."""
    from robosearch.ltr._labels.judge import (
        JudgeRunner,
        PlannedPair,
        StrataPlan,
        load_judge_config,
        open_cache,
        plan_to_items,
    )
    from robosearch.providers.base import Judge
    from robosearch.providers.factory import build_provider
    from robosearch.settings import Tier, load_providers_config

    if not pairs:
        return {}
    providers = load_providers_config(settings.providers_config_path)
    jcfg = providers.get("judge")
    if jcfg.tier is Tier.API:
        raise JudgingIncompleteError("the gate judge must be the registered local judge")
    cfg = load_judge_config()
    ids = sorted({p.segment_id for p in pairs})
    docs = fetch_segment_documents(settings, index_name, ids)
    if set(ids) - set(docs):
        raise JudgingIncompleteError("segments to be judged are missing from the index")
    provider = cast(Judge, build_provider("judge", jcfg, device=settings.device))
    try:
        cache = open_cache(provider.info, cfg, root=cache_root)
        if cache.identity.partition_name() != partition_id:
            raise JudgingIncompleteError(
                "the configured judge is not the partition the gate set was registered with"
            )
        ordered = sorted(pairs, key=lambda p: (p.query_id, p.segment_id))
        plan = StrataPlan(
            pairs=tuple(
                PlannedPair(p.query_id, p.segment_id, "stage_b", i + 1, 0.0)
                for i, p in enumerate(ordered)
            ),
            shortfalls={},
            seed=cfg.sampler_seed,
        )
        items = plan_to_items(
            plan, {p.query_id: p.text for p in ordered}, lambda s: docs[s], cfg.prompt
        )
        report = JudgeRunner(provider, cache, cfg, announce=announce).run(items)
        if report.stopped_reason != "completed":
            raise JudgingIncompleteError(f"the judging job stopped early ({report.stopped_reason})")
        cache.refresh()
        out: Grades = {}
        for pair in ordered:
            entry = cache.get(*pair.key)
            if entry is not None and entry.status == "ok" and entry.grade is not None:
                out[pair.key] = entry.grade
        return out
    finally:
        provider.close()
