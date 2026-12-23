"""P7-K2 cross-check judge runner (D-097): grade (query, segment) pairs with a second text judge.

The Phase 3 text judge machinery (``JudgeRunner``, the ``tier2-judge-v2s`` prompt, the judgment
cache) is used unchanged. Only the judge provider differs: it is built from the providers config
that ``Settings.providers_config_path`` names (env ``ROBOSEARCH_PROVIDERS_CONFIG_PATH``), whose
``judge`` row names another model than the pinned Qwen2.5-7B-Instruct of ADR-0011. The model id
and revision are part of the partition name (``judge_cache.JudgeIdentity``), so the labels land in
their own partition under ``<data_dir>/labels/tier2`` and never touch the 7B partitions
(invariant 15). The repository ``judge`` row of ``configs/providers.yaml`` is never edited.

What the judge sees (the circularity rule, risk R-21): the physics facts and the TEMPLATE caption
of the segment, read from the documents of the BASE index (``bench-diverse``), rendered by
``judge_prompt.render_segment`` exactly as in Phase 3. A document whose ``caption_source`` is not
``template`` (an ER caption of an overlay index such as ``bench-diverse-er``, or any VLM caption)
is refused: the run fails closed before a single call is made.

Input files (read only through path arguments, validated strictly; unknown or missing columns,
duplicate rows and unknown references fail closed):

* queries (``queries.jsonl`` of ``visual-v1``): one JSON object per line with ``id`` (unique),
  ``language`` and ``text`` (non-empty), and optionally ``intended_gates`` (ignored). The prompt
  template is that of the Tier 2 judge with the query text verbatim; the cache key uses
  ``query_hash_of(text)`` (``schemas.feature_log``), so a text is cached once whatever its id.
* pairs (``pairs_pool.jsonl``, as written by the P7-K2 step 1 tool): one JSON object per line
  with the columns ``query_id`` (an id of the queries file), ``segment_id``, ``episode_id`` (the
  episode prefix of ``segment_id``) and ``sources`` (a non-empty string such as ``base`` /
  ``overlay`` / ``both``, or a non-empty list of strings). The informational columns
  ``rendered``, ``rank_base``, ``rank_overlay``, ``rrf_score_base`` and ``rrf_score_overlay`` are
  accepted and ignored (the judge never sees ranks or scores); any other column, a missing
  column, a duplicate ``(query_id, segment_id)`` or an unknown ``query_id`` fails closed.

Command line (``python -m robosearch.ltr._labels.k2_crosscheck``)::

    run    --pairs P --queries Q [--dry-run] [--limit N] [--seed S] [--sec-per-pair X]
           [--expect-model M] [--expect-revision R] [--index-name bench-diverse]
    grades --pairs P --queries Q --out grades.json [--expect-model M] [--expect-revision R]

``run`` is resumable and idempotent: a pair already in the partition costs no call (and with
nothing left to judge the model is never loaded). ``--limit N`` judges the first N pairs of a
fixed seeded order (the speed measurement); ``--dry-run`` calls nothing and prints the number of
pairs, of cached pairs, the prompt-token estimate and ``calls * --sec-per-pair`` seconds.
Loading weights is heavy: the orchestrator wraps ``run`` in ``scripts/heavy_lock.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import numpy as np

from robosearch.ltr._labels.judge import (
    Estimate,
    JudgeConfig,
    JudgeItem,
    JudgeRunner,
    PlannedPair,
    RunReport,
    StrataPlan,
    load_judge_config,
    open_cache,
    plan_to_items,
)
from robosearch.ltr._labels.judge_cache import JudgeIdentity, Tier2Qrels
from robosearch.ltr._labels.judge_prompt import prompt_version_of
from robosearch.ltr._labels.k2_stats import query_grades
from robosearch.providers.base import Judge, ProviderInfo
from robosearch.schemas import CaptionSource, SegmentDocument
from robosearch.schemas.feature_log import query_hash_of
from robosearch.settings import Tier

__all__ = [
    "BASE_INDEX_NAME",
    "PINNED_JUDGE_MODEL",
    "PINNED_JUDGE_REVISION",
    "STRATUM",
    "DocumentSource",
    "K2Error",
    "K2JudgeRefusedError",
    "K2Outcome",
    "PairRow",
    "VisualQuery",
    "build_items",
    "check_cross_check_judge",
    "check_template_captions",
    "main",
    "read_pairs",
    "read_queries",
    "run_k2",
    "select_pairs",
]

BASE_INDEX_NAME: Final = "bench-diverse"
PINNED_JUDGE_MODEL: Final = "mlx-community/Qwen2.5-7B-Instruct-4bit"
PINNED_JUDGE_REVISION: Final = "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed"
"""The ADR-0011 judge (``configs/providers.yaml``); the cross-check must not be this judge."""
STRATUM: Final = "k2_pool"
_PAIR_COLUMNS: Final = frozenset({"query_id", "segment_id", "episode_id", "sources"})
_PAIR_INFO_COLUMNS: Final = frozenset(
    {"rendered", "rank_base", "rank_overlay", "rrf_score_base", "rrf_score_overlay"}
)
_QUERY_REQUIRED: Final = frozenset({"id", "language", "text"})
_QUERY_ALLOWED: Final = _QUERY_REQUIRED | {"intended_gates"}

DocumentSource = Callable[[Sequence[str]], Mapping[str, SegmentDocument]]
"""``segment ids -> {segment_id: document}`` of the BASE index (template captions)."""


class K2Error(ValueError):
    """An input, a document or a run precondition is invalid (fail closed, nothing was judged)."""


class K2JudgeRefusedError(K2Error):
    """The resolved ``judge`` row is not an acceptable cross-check judge."""


# ----------------------------------------------------------------------------- inputs
@dataclass(frozen=True, slots=True)
class VisualQuery:
    query_id: str
    language: str
    text: str

    @property
    def query_hash(self) -> str:
        return query_hash_of(self.text)


@dataclass(frozen=True, slots=True)
class PairRow:
    query_id: str
    segment_id: str
    episode_id: str
    sources: tuple[str, ...]


def _read_jsonl(path: Path, label: str) -> list[dict[str, object]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise K2Error(f"cannot read the {label} file {path.name}: {exc.strerror}") from exc
    rows: list[dict[str, object]] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw: object = json.loads(line)
        except ValueError as exc:
            raise K2Error(f"{label} line {n}: invalid JSON") from exc
        if not isinstance(raw, dict):
            raise K2Error(f"{label} line {n}: not a JSON object")
        rows.append({str(k): v for k, v in raw.items()})  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    if not rows:
        raise K2Error(f"the {label} file {path.name} has no rows")
    return rows


def _text_field(row: Mapping[str, object], key: str, label: str, n: int) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise K2Error(f"{label} row {n}: {key!r} must be a non-empty string")
    return value


def read_queries(path: Path) -> dict[str, VisualQuery]:
    """The queries file (columns in the module docstring), ``query_id -> VisualQuery``."""
    out: dict[str, VisualQuery] = {}
    by_hash: dict[str, str] = {}
    for n, row in enumerate(_read_jsonl(path, "queries"), start=1):
        missing = sorted(_QUERY_REQUIRED - set(row))
        unknown = sorted(set(row) - _QUERY_ALLOWED)
        if missing or unknown:
            raise K2Error(f"queries row {n}: missing columns {missing}, unknown columns {unknown}")
        q = VisualQuery(
            _text_field(row, "id", "queries", n),
            _text_field(row, "language", "queries", n),
            _text_field(row, "text", "queries", n),
        )
        if q.query_id in out:
            raise K2Error(f"queries row {n}: duplicate id {q.query_id!r}")
        if q.query_hash in by_hash:
            raise K2Error(
                f"queries {by_hash[q.query_hash]!r} and {q.query_id!r} have the same text"
            )
        by_hash[q.query_hash] = q.query_id
        out[q.query_id] = q
    return out


def _sources_of(raw: object, n: int) -> tuple[str, ...]:
    if isinstance(raw, str) and raw.strip():
        return (raw,)
    if isinstance(raw, list) and raw:
        items = cast("list[object]", raw)
        if all(isinstance(x, str) and x for x in items):
            return tuple(cast("list[str]", items))
    raise K2Error(f"pairs row {n}: 'sources' must be a non-empty string or list of strings")


def read_pairs(path: Path, queries: Mapping[str, VisualQuery]) -> list[PairRow]:
    """The pairs file (columns in the module docstring), sorted by ``(query_id, segment_id)``."""
    seen: set[tuple[str, str]] = set()
    out: list[PairRow] = []
    for n, row in enumerate(_read_jsonl(path, "pairs"), start=1):
        missing = sorted(_PAIR_COLUMNS - set(row))
        unknown = sorted(set(row) - _PAIR_COLUMNS - _PAIR_INFO_COLUMNS)
        if missing or unknown:
            raise K2Error(f"pairs row {n}: missing columns {missing}, unknown columns {unknown}")
        query_id = _text_field(row, "query_id", "pairs", n)
        segment_id = _text_field(row, "segment_id", "pairs", n)
        episode_id = _text_field(row, "episode_id", "pairs", n)
        sources = _sources_of(row["sources"], n)
        if query_id not in queries:
            raise K2Error(f"pairs row {n}: unknown query_id {query_id!r}")
        if segment_id.partition(":")[0] != episode_id:
            raise K2Error(f"pairs row {n}: episode_id is not the episode of {segment_id!r}")
        if (query_id, segment_id) in seen:
            raise K2Error(f"pairs row {n}: duplicate pair ({query_id!r}, {segment_id!r})")
        seen.add((query_id, segment_id))
        out.append(PairRow(query_id, segment_id, episode_id, sources))  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    out.sort(key=lambda p: (p.query_id, p.segment_id))
    return out


def select_pairs(pairs: Sequence[PairRow], *, limit: int | None, seed: int) -> list[PairRow]:
    """All pairs in sorted order, or the first ``limit`` of a fixed ``default_rng(seed)`` order."""
    ordered = sorted(pairs, key=lambda p: (p.query_id, p.segment_id))
    if limit is None:
        return ordered
    if limit < 1:
        raise K2Error("--limit must be >= 1")
    if seed < 0:
        raise K2Error("--seed must be >= 0")
    perm = np.random.default_rng(seed).permutation(len(ordered))
    return [ordered[int(i)] for i in perm[:limit]]


# ----------------------------------------------------------------------------- guards
def _safe_slug(text: str, limit: int) -> str:
    """Mirror of the partition slug of ``judge_cache`` (checked against it by a unit test)."""
    out = re.sub(r"[^A-Za-z0-9._-]+", "-", text)
    out = re.sub(r"\.{2,}", ".", out).strip("-.")
    return (out or "x")[:limit]


def check_cross_check_judge(
    info: ProviderInfo,
    config: JudgeConfig,
    *,
    expect_model: str | None = None,
    expect_revision: str | None = None,
) -> JudgeIdentity:
    """Refuse a judge that is not an acceptable cross-check; return the identity of its partition.

    Refused: the ``api`` tier (no paid call here), the pinned 7B judge itself (model and revision
    equal to ``PINNED_JUDGE_*``, or a partition equal to the 7B partition), a revision-less
    non-mock judge, a mismatch with ``expect_model`` / ``expect_revision`` and any partition name
    that does not carry the actual model id and revision of the provider.
    """
    if info.tier is Tier.API:
        raise K2JudgeRefusedError("the cross-check judge must be a local or mock judge, not api")
    if info.model == PINNED_JUDGE_MODEL and info.revision == PINNED_JUDGE_REVISION:
        raise K2JudgeRefusedError(
            "the resolved judge row is the pinned ADR-0011 judge; point "
            "ROBOSEARCH_PROVIDERS_CONFIG_PATH at a providers config whose judge row names the "
            "cross-check model"
        )
    if info.tier is not Tier.MOCK and not info.revision:
        raise K2JudgeRefusedError("the cross-check judge row must pin a revision")
    if expect_model is not None and info.model != expect_model:
        raise K2JudgeRefusedError(
            f"the resolved judge model is {info.model!r}, expected {expect_model!r}"
        )
    if expect_revision is not None and info.revision != expect_revision:
        raise K2JudgeRefusedError(
            f"the resolved judge revision is {info.revision!r}, expected {expect_revision!r}"
        )
    version = prompt_version_of(config.prompt.variant)
    identity = JudgeIdentity.from_provider(
        info, prompt_version=version, options_hash=config.prompt.options_hash()
    )
    name = identity.partition_name()
    pinned = JudgeIdentity(
        provider="mlx_local",
        model=PINNED_JUDGE_MODEL,
        revision=PINNED_JUDGE_REVISION,
        prompt_version=version,
        options_hash=config.prompt.options_hash(),
    )
    if name == pinned.partition_name():
        raise K2JudgeRefusedError("the partition of the judge is the partition of the pinned 7B")
    revision_slug = _safe_slug(info.revision, 16) if info.revision else "norev"
    if not name.startswith(f"{_safe_slug(info.model, 48)}__{revision_slug}__"):
        raise K2JudgeRefusedError(
            "the partition name does not carry the model id and revision of the judge"
        )
    return identity


def check_template_captions(docs: Mapping[str, SegmentDocument]) -> None:
    """Fail closed unless every document carries its template caption (never an ER/VLM one)."""
    bad = sorted(sid for sid, d in docs.items() if d.caption_source is not CaptionSource.template)
    if bad:
        raise K2Error(
            f"{len(bad)} segment(s) carry a non-template caption (an overlay or VLM index?); "
            f"the judge must see the template caption only, first: {bad[0]!r}"
        )


# ----------------------------------------------------------------------------- items / run
def build_items(
    pairs: Sequence[PairRow],
    queries: Mapping[str, VisualQuery],
    docs: Mapping[str, SegmentDocument],
    config: JudgeConfig,
) -> list[JudgeItem]:
    """Judge items in the order of ``pairs`` (prompt of ``config.prompt``; template captions)."""
    missing = sorted({p.segment_id for p in pairs} - set(docs))
    if missing:
        raise K2Error(
            f"{len(missing)} segment(s) are missing from the index, first: {missing[0]!r}"
        )
    check_template_captions(docs)
    plan = StrataPlan(
        pairs=tuple(
            PlannedPair(p.query_id, p.segment_id, STRATUM, i + 1, 0.0) for i, p in enumerate(pairs)
        ),
        shortfalls={},
        seed=config.sampler_seed,
    )
    return plan_to_items(
        plan, {q: v.text for q, v in queries.items()}, lambda sid: docs[sid], config.prompt
    )


@dataclass(frozen=True, slots=True)
class K2Outcome:
    """What a ``run_k2`` call did: the report of the runner plus the planning numbers."""

    partition: str
    n_pairs: int
    n_cached: int
    n_calls_needed: int
    est_input_tokens: int
    est_seconds: float | None
    report: RunReport

    @property
    def estimate(self) -> Estimate | None:
        return self.report.estimate

    def summary(self) -> str:
        secs = "n/a" if self.est_seconds is None else f"{self.est_seconds:.0f} s"
        return (
            f"k2 partition {self.partition}: {self.n_pairs} pairs, {self.n_cached} cached, "
            f"{self.n_calls_needed} calls needed, ~{self.est_input_tokens} prompt tokens, "
            f"estimated {secs}; stopped: {self.report.stopped_reason}, judged "
            f"{self.report.n_judged}, failed {self.report.n_failed}, calls {self.report.n_calls}"
        )


def run_k2(
    judge: Judge,
    *,
    pairs: Sequence[PairRow],
    queries: Mapping[str, VisualQuery],
    documents: DocumentSource,
    cache_root: Path,
    config: JudgeConfig | None = None,
    limit: int | None = None,
    seed: int = 0,
    dry_run: bool = False,
    sec_per_pair: float | None = None,
    expect_model: str | None = None,
    expect_revision: str | None = None,
    announce: Callable[[str], None] | None = print,
) -> K2Outcome:
    """Judge ``pairs`` with ``judge`` into its own partition below ``cache_root``.

    Order of events: guard the judge identity, select the pairs (``limit``, ``seed``), read the
    documents of exactly those pairs, refuse non-template captions, render the items, then run the
    resumable runner (``dry_run`` makes no call and no write). Results are written only through
    the judgment cache (keyed on provider, model, revision, prompt version, query hash, segment).
    """
    cfg = config if config is not None else load_judge_config()
    check_cross_check_judge(
        judge.info, cfg, expect_model=expect_model, expect_revision=expect_revision
    )
    if sec_per_pair is not None and sec_per_pair < 0:
        raise K2Error("--sec-per-pair must be >= 0")
    chosen = select_pairs(pairs, limit=limit, seed=seed)
    docs = documents(sorted({p.segment_id for p in chosen}))
    items = build_items(chosen, queries, docs, cfg)
    cache = open_cache(judge.info, cfg, root=cache_root)
    runner = JudgeRunner(judge, cache, cfg, announce=announce)
    report = runner.run(items, dry_run=dry_run)
    est = report.estimate
    if est is None:  # pragma: no cover - the runner always sets it
        raise K2Error("the runner returned no estimate")
    seconds = None if sec_per_pair is None else est.n_calls * sec_per_pair
    outcome = K2Outcome(
        partition=cache.identity.partition_name(),
        n_pairs=est.n_pairs,
        n_cached=est.n_cached,
        n_calls_needed=est.n_calls,
        est_input_tokens=est.est_input_tokens,
        est_seconds=seconds,
        report=report,
    )
    if announce is not None:
        announce(outcome.summary())
    return outcome


# ----------------------------------------------------------------------------- command line
def _documents_from_index(index_name: str) -> DocumentSource:
    from robosearch.ltr._promotion.judging import fetch_segment_documents
    from robosearch.settings import get_settings

    settings = get_settings()

    def load(ids: Sequence[str]) -> Mapping[str, SegmentDocument]:
        return fetch_segment_documents(settings, index_name, ids)

    return load


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m robosearch.ltr._labels.k2_crosscheck",
        description="P7-K2 cross-check judge: grade a pairs file into its own tier-2 partition.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "grades"):
        s = sub.add_parser(name)
        s.add_argument("--pairs", type=Path, required=True)
        s.add_argument("--queries", type=Path, required=True)
        s.add_argument("--expect-model", default=None)
        s.add_argument("--expect-revision", default=None)
        s.add_argument("--judge-config", type=Path, default=None)
        s.add_argument("--cache-root", type=Path, default=None)
    run = sub.choices["run"]
    run.add_argument("--index-name", default=BASE_INDEX_NAME)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--sec-per-pair", type=float, default=None)
    sub.choices["grades"].add_argument("--out", type=Path, required=True)
    return p


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Exit codes: 0 done, 2 refused or invalid input, 3 the run did not complete."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    from robosearch.providers.factory import build_provider
    from robosearch.settings import get_settings, load_providers_config

    try:
        settings = get_settings()
        queries = read_queries(args.queries)
        pairs = read_pairs(args.pairs, queries)
        config = load_judge_config(args.judge_config)
        row = load_providers_config(settings.providers_config_path).get("judge")
        if row.tier is Tier.API:
            raise K2JudgeRefusedError("the api tier is not allowed for the cross-check judge")
        provider = build_provider("judge", row, device=settings.device)
    except (K2Error, ValueError, OSError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    judge = cast(Judge, provider)
    cache_root = args.cache_root if args.cache_root is not None else settings.labels_dir / "tier2"
    try:
        if args.command == "run":
            outcome = run_k2(
                judge,
                pairs=pairs,
                queries=queries,
                documents=_documents_from_index(args.index_name),
                cache_root=cache_root,
                config=config,
                limit=args.limit,
                seed=args.seed,
                dry_run=args.dry_run,
                sec_per_pair=args.sec_per_pair,
                expect_model=args.expect_model,
                expect_revision=args.expect_revision,
            )
            done = args.dry_run or outcome.report.stopped_reason == "completed"
            return 0 if done else 3
        identity = check_cross_check_judge(
            judge.info,
            config,
            expect_model=args.expect_model,
            expect_revision=args.expect_revision,
        )
        cache = open_cache(judge.info, config, root=cache_root)
        qrels = Tier2Qrels.from_cache(cache)
        texts = {q: v.text for q, v in queries.items()}
        wanted = {p.query_id for p in pairs}
        by_query = query_grades(qrels, {q: t for q, t in texts.items() if q in wanted})
        _atomic_write_json(
            args.out,
            {
                "partition": identity.partition_name(),
                "n_graded": qrels.n_graded,
                "n_failed": qrels.n_failed,
                "grades": by_query,
            },
        )
        print(f"wrote grades of {len(by_query)} queries ({qrels.n_graded} graded pairs)")
        return 0
    except K2Error as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    finally:
        provider.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
