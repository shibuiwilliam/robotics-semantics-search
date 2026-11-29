"""Validator of a gate set's Tier 2 query file, BEFORE it is registered (ADR-0013 D-9 rule 4).

Read only. File format (the v1 layout; the sha256 of the bytes is pinned by the registration)::

    version: 1                       # optional, like any other top-level metadata
    queries:
    - id: sa-en-01                   # unique; contains -en- or -ja- matching `lang`
      lang: en                       # en | ja
      profile: sensor_anomaly_debug  # a ranking profile
      text: ...                      # English text without, Japanese text with, Japanese script
      intended: {}                   # optional; `ranges`: {field: [low, high]}

The twin of ``sa-en-01`` is ``sa-ja-01`` (the id without the language token is the pair and the
bootstrap cluster). Checks, all collected rather than stopping at the first:

* structure, ids, languages, profiles, ``intended.ranges`` (a malformed range would crash the
  evaluation of a look), no query text twice and well-formed twin pairs
  (``gate_tier2_structure``; registration enforces the same checks);
* the per-profile minima of queries and EN/JA pairs (``promotion.yaml``);
* no query hash in common with the pinned v1 file, with a training query (Tier 1 queries of every
  other corpus, the lineage of every candidate and published model, the search log, which holds
  the queries of feedback sessions) or with another registered gate set. A source that cannot be
  read fails the check.

Not checkable by code: that the queries were written without access to model outputs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from robosearch.ltr._eval.bootstrap import cluster_key_tier2
from robosearch.ltr._export.lineage import LINEAGE_FILE, read_lineage
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.errors import PromotionError
from robosearch.ltr._promotion.gate_data_config import GateDataConfig, load_gate_data_config
from robosearch.ltr._promotion.gate_sets import (
    parse_tier2_queries,
    registered_sets,
)
from robosearch.ltr._promotion.gate_tier2_structure import (
    TIER2_LANGS,
    Tier2Item,
    named_ids,
    tier2_structure_problems,
)
from robosearch.ltr._promotion.ledger import Ledger
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings

__all__ = ["Tier2CheckReport", "Tier2ProfileCount", "check_gate_tier2"]


@dataclass(frozen=True, slots=True)
class Tier2ProfileCount:
    queries: int
    en: int
    ja: int
    twin_pairs: int


@dataclass(frozen=True, slots=True, eq=False)
class Tier2CheckReport:
    path: str  # relative to the data directory
    sha256: str | None
    n_queries: int
    profiles: Mapping[str, Tier2ProfileCount]
    compared: Mapping[str, int]  # source -> number of distinct query hashes compared against
    problems: tuple[str, ...]
    notices: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "path": self.path,
            "sha256": self.sha256,
            "n_queries": self.n_queries,
            "profiles": {
                name: {"queries": c.queries, "en": c.en, "ja": c.ja, "twin_pairs": c.twin_pairs}
                for name, c in self.profiles.items()
            },
            "compared": dict(self.compared),
            "problems": list(self.problems),
            "notices": list(self.notices),
        }

    def lines(self) -> tuple[str, ...]:
        out = [f"gate Tier 2 queries {self.path}: {'OK' if self.ok else 'NOT ACCEPTABLE'}"]
        if self.sha256 is not None:
            out.append(f"  sha256 {self.sha256}, {self.n_queries} queries")
        out += [
            f"  {name}: queries={c.queries} en={c.en} ja={c.ja} twin_pairs={c.twin_pairs}"
            for name, c in self.profiles.items()
        ]
        out += [f"  compared with {n} query hashes of {s}" for s, n in self.compared.items()]
        out += [f"  problem: {p}" for p in self.problems]
        out += [f"  note: {n}" for n in self.notices]
        return tuple(out)


def _counts(
    items: Sequence[Tier2Item], config: PromotionConfig, problems: list[str], notices: list[str]
) -> dict[str, Tier2ProfileCount]:
    rules = config.gate_set
    out: dict[str, Tier2ProfileCount] = {}
    for profile in RankingProfile:
        mine = [i for i in items if i.profile == profile.value]
        langs_of: dict[str, set[str]] = {}
        for item in mine:
            langs_of.setdefault(cluster_key_tier2(item.query_id), set()).add(item.lang)
        pairs = sum(1 for v in langs_of.values() if {"en", "ja"} <= v)
        out[profile.value] = Tier2ProfileCount(
            len(mine),
            sum(1 for i in mine if i.lang == "en"),
            sum(1 for i in mine if i.lang == "ja"),
            pairs,
        )
        if len(mine) < rules.min_tier2_queries_per_profile:
            problems.append(
                f"{profile.value}: {len(mine)} queries "
                f"(need at least {rules.min_tier2_queries_per_profile})"
            )
        if pairs < rules.min_tier2_twin_pairs_per_profile:
            problems.append(
                f"{profile.value}: {pairs} EN/JA twin pairs "
                f"(need at least {rules.min_tier2_twin_pairs_per_profile})"
            )
        unpaired = sorted(
            i.query_id for i in mine if langs_of[cluster_key_tier2(i.query_id)] != set(TIER2_LANGS)
        )
        if unpaired:
            notices.append(f"{profile.value}: queries without a twin: {named_ids(unpaired)}")
    return out


# ---------------------------------------------------------------------------- hash sources
def _tier1_hashes(settings: Settings, gate_corpus: str, config: PromotionConfig) -> set[str]:
    """Query hashes of the Tier 1 versions of every corpus but the gate corpus. The burned
    (training) corpora must be present, otherwise the check would be vacuous."""
    root = settings.labels_dir / "tier1"
    for corpus in config.gate_set.burned_corpora:
        if not any((root / corpus).glob("*/queries.jsonl")):
            raise ValueError(f"no Tier 1 queries of the training corpus {corpus!r}")
    out: set[str] = set()
    for path in sorted(root.glob("*/*/queries.jsonl")):
        if path.parent.parent.name == gate_corpus:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = cast("Mapping[str, object]", json.loads(line))
            found = row["query_hash"]
            if isinstance(found, str):
                out.add(found)
    return out


def _lineage_hashes(paths: PromotionPaths) -> set[str]:
    out: set[str] = set()
    for root in (paths.candidates, paths.candidates_masked, paths.models, paths.masked):
        for found in sorted(root.glob(f"*/*/{LINEAGE_FILE}")):
            lineage = read_lineage(found.parent)
            if lineage is not None:
                out.update(lineage.query_hashes)
    return out


def _search_log_hashes(settings: Settings) -> set[str]:
    root = settings.search_logs_dir
    if not root.is_dir():
        return set()
    from robosearch.ltr.feature_logger import read_query_log

    return {r.query_hash for r in read_query_log(root) if r.query_hash is not None}


def _overlap_problems(
    settings: Settings,
    items: Sequence[Tier2Item],
    sha: str,
    gate_corpus: str,
    config: PromotionConfig,
    problems: list[str],
    notices: list[str],
) -> dict[str, int]:
    paths = PromotionPaths.from_settings(settings)
    compared: dict[str, int] = {}

    def compare(source: str, hashes: set[str]) -> None:
        compared[source] = len(hashes)
        shared = sorted(i.query_id for i in items if i.query_hash in hashes)
        if shared:
            problems.append(
                f"{len(shared)} query hash(es) in common with {source}: {named_ids(shared)}"
            )

    rules = config.gate_set
    try:
        blob = (Path(settings.data_dir) / rules.tier2_v1_queries).read_bytes()
        if hashlib.sha256(blob).hexdigest() != rules.tier2_v1_queries_sha256:
            problems.append("the v1 Tier 2 query file differs from its pinned sha256")
        else:
            compare("the v1 Tier 2 file", {q.query_hash for q in parse_tier2_queries(blob)})
    except (OSError, PromotionError) as exc:
        problems.append(f"the v1 Tier 2 query file cannot be checked ({type(exc).__name__})")
    sources = (
        (
            "the Tier 1 queries of the training corpora",
            lambda: _tier1_hashes(settings, gate_corpus, config),
        ),
        ("the lineage of a candidate or published model", lambda: _lineage_hashes(paths)),
        ("the search log (feedback training queries)", lambda: _search_log_hashes(settings)),
    )
    for source, load in sources:
        try:
            compare(source, load())
        except Exception as exc:  # fail closed, e.g. FeatureLogError of an unreadable log
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            problems.append(f"{source} cannot be checked ({reason})")
    try:
        earlier = registered_sets(paths, Ledger.of(paths).read())
    except (OSError, PromotionError) as exc:
        problems.append(f"the registered gate sets cannot be checked ({type(exc).__name__})")
    else:
        for record in earlier:
            if record.identity.tier2_queries_sha256 == sha:
                notices.append(f"this file is already registered as gate set {record.eval_set_id}")
                continue
            compare(f"gate set {record.eval_set_id}", set(record.tier2_query_hashes))
    return compared


def check_gate_tier2(
    settings: Settings,
    queries: str | None = None,
    *,
    config: GateDataConfig | None = None,
    promotion: PromotionConfig | None = None,
) -> Tier2CheckReport:
    """Check the candidate file ``queries`` (relative to the data directory; default: the one of
    ``gate_data.yaml``). Never raises for a bad file: every finding is in ``problems``."""
    cfg = config or load_gate_data_config()
    rules = promotion or load_promotion_config()
    relative = queries if queries is not None else cfg.tier2.queries

    def failed(reason: str) -> Tier2CheckReport:
        shown = Path(relative).name if Path(relative).is_absolute() else relative
        return Tier2CheckReport(shown, None, 0, {}, {}, (reason,), ())

    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        return failed("the query file must be a path relative to the data directory")
    try:
        blob = (Path(settings.data_dir) / relative).read_bytes()
    except OSError as exc:
        return failed(f"the query file cannot be read ({exc.strerror or 'I/O error'})")
    try:
        document: object = yaml.safe_load(blob.decode("utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (UnicodeError, yaml.YAMLError) as exc:
        mark = getattr(exc, "problem_mark", None)
        at = "" if mark is None else f" at line {mark.line + 1}"
        return failed(f"the query file is not valid UTF-8 YAML ({type(exc).__name__}{at})")
    entries: object = (
        cast("Mapping[str, object]", document).get("queries")
        if isinstance(document, Mapping)
        else None
    )
    if not isinstance(entries, list) or not entries:
        return failed("the file needs a non-empty top-level list `queries`")

    problems, items = tier2_structure_problems(cast("list[object]", entries))
    notices: list[str] = []
    counts = _counts(items, rules, problems, notices)
    sha = hashlib.sha256(blob).hexdigest()
    compared = _overlap_problems(settings, items, sha, cfg.corpus, rules, problems, notices)
    if not problems:
        try:  # the parser the registration itself uses
            parse_tier2_queries(blob)
        except PromotionError as exc:
            problems.append(str(exc))
    notices.append(
        "not checked by code: the queries must have been written without access to model outputs"
    )
    notices.append(
        f"a gate run needs at least {rules.eligibility.min_tier2_evaluable} queries per profile "
        "with a defined NDCG@10; queries without a relevant judged segment do not count"
    )
    return Tier2CheckReport(
        relative,
        sha,
        len(cast("list[object]", entries)),
        counts,
        compared,
        tuple(problems),
        tuple(notices),
    )
