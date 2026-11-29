"""Structural checks of a gate set's Tier 2 query file (ADR-0013 D-9 rule 4).

One implementation for ``check-tier2`` (before registration) and for registration itself, so a file
that would break or skew the evaluation of a look is refused before a set exists. All findings are
collected rather than stopping at the first:

* every entry: known keys, non-empty ``id`` / ``lang`` / ``profile`` / ``text``, a ranking profile,
  ``lang`` en or ja, exactly one ``-<lang>-`` token in the id, Japanese script exactly in ``ja``
  texts, ``intended`` a mapping and ``intended.ranges`` ``{known field: [low, high]}``;
* the file: no query id and no normalised text twice; a twin pair (the id without the language
  token) stays in one profile and holds at most one query per language.

The per-profile minima are not checked here (``promotion.yaml``; the callers count them).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

from robosearch.ltr._eval.bootstrap import cluster_key_tier2
from robosearch.ltr._eval.groundtruth import RANGE_FIELD_NAMES
from robosearch.schemas import RankingProfile, query_hash_of

__all__ = ["TIER2_LANGS", "Tier2Item", "tier2_structure_problems"]

TIER2_LANGS: Final[tuple[str, ...]] = ("en", "ja")
_KEYS: Final[frozenset[str]] = frozenset({"id", "lang", "profile", "text", "intended"})
_JAPANESE: Final[re.Pattern[str]] = re.compile(r"[぀-ヿ㐀-䶿一-鿿ｦ-ﾟ]")
_SHOWN: Final[int] = 8


@dataclass(frozen=True, slots=True)
class Tier2Item:
    """One entry that is well-formed enough to be counted and compared."""

    query_id: str
    lang: str
    profile: str
    query_hash: str


def named_ids(ids: Sequence[str]) -> str:
    """The first few ids of a finding, with the total."""
    shown = ", ".join(ids[:_SHOWN])
    return shown if len(ids) <= _SHOWN else f"{shown}, ... ({len(ids)} in total)"


def _range_problems(where: str, intended: object) -> list[str]:
    if intended is None:
        return []
    if not isinstance(intended, Mapping):
        return [f"{where}: intended must be a mapping"]
    ranges = cast("Mapping[object, object]", intended).get("ranges")
    if ranges is None:
        return []
    if not isinstance(ranges, Mapping):
        return [f"{where}: intended.ranges must be a mapping of field to [low, high]"]
    problems: list[str] = []
    for field, bounds in cast("Mapping[object, object]", ranges).items():
        if str(field).removeprefix("params.") not in RANGE_FIELD_NAMES:
            problems.append(
                f"{where}: unknown range field {str(field)!r} (known: "
                f"{', '.join(sorted(RANGE_FIELD_NAMES))})"
            )
        values = cast("list[object]", bounds) if isinstance(bounds, list) else []
        numbers = [
            float(v)
            for v in values
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
        ]
        if len(values) != 2 or len(numbers) != 2 or numbers[0] > numbers[1]:
            problems.append(
                f"{where}: range {str(field)!r} must be [low, high] (finite numbers, low <= high)"
            )
    return problems


def _item(index: int, raw: object, problems: list[str]) -> Tier2Item | None:
    """One validated query, or ``None`` after recording why it cannot be counted."""
    where = f"query #{index + 1}"
    if not isinstance(raw, Mapping):
        problems.append(f"{where}: not a mapping")
        return None
    entry = {str(k): v for k, v in cast("Mapping[object, object]", raw).items()}
    if isinstance(entry.get("id"), str):
        where = f"query {entry['id']!r}"
    unknown = sorted(set(entry) - _KEYS)
    if unknown:
        problems.append(f"{where}: unknown key(s) {', '.join(unknown)}")
    bad = [
        key
        for key in ("id", "lang", "profile", "text")
        if not isinstance(entry.get(key), str) or not str(entry.get(key)).strip()
    ]
    if bad:
        problems.append(f"{where}: missing or empty string field(s) {', '.join(bad)}")
        return None
    query_id, lang, profile, text = (str(entry[k]) for k in ("id", "lang", "profile", "text"))
    problems.extend(_range_problems(where, entry.get("intended")))
    valid = True
    if profile not in {p.value for p in RankingProfile}:
        problems.append(f"{where}: unknown profile {profile!r}")
        valid = False
    if lang not in TIER2_LANGS:
        problems.append(f"{where}: lang must be en or ja, not {lang!r}")
        return None
    tokens = [x for x in TIER2_LANGS if f"-{x}-" in query_id]
    if tokens != [lang] or query_id.count(f"-{lang}-") != 1:
        problems.append(f"{where}: the id must contain exactly one '-{lang}-' and no other token")
        valid = False
    japanese = _JAPANESE.search(text) is not None
    if japanese != (lang == "ja"):
        problems.append(
            f"{where}: lang is {lang} but the text "
            + ("has no Japanese script" if lang == "ja" else "contains Japanese script")
        )
    return Tier2Item(query_id, lang, profile, query_hash_of(text)) if valid else None


def _duplicates(items: Sequence[Tier2Item], problems: list[str]) -> None:
    for what, key in (("query id", "query_id"), ("query text (after normalisation)", "query_hash")):
        seen: dict[str, list[str]] = {}
        for item in items:
            seen.setdefault(str(getattr(item, key)), []).append(item.query_id)
        for ids in seen.values():
            if len(ids) > 1:
                problems.append(f"the same {what} is used more than once: {named_ids(ids)}")


def _pairs(items: Sequence[Tier2Item], problems: list[str]) -> None:
    clusters: dict[str, list[Tier2Item]] = {}
    for item in items:
        clusters.setdefault(cluster_key_tier2(item.query_id), []).append(item)
    for key, members in sorted(clusters.items()):
        langs = [m.lang for m in members]
        if len({m.profile for m in members}) > 1:
            problems.append(
                f"pair {key!r} spans two profiles: {named_ids([m.query_id for m in members])}"
            )
        elif len(set(langs)) != len(langs):
            problems.append(
                f"pair {key!r} has two queries of one language: "
                f"{named_ids([m.query_id for m in members])}"
            )


def tier2_structure_problems(entries: Sequence[object]) -> tuple[list[str], list[Tier2Item]]:
    """``(problems, countable items)`` of the entries of the file's ``queries`` list."""
    problems: list[str] = []
    items: list[Tier2Item] = []
    for index, raw in enumerate(entries):
        item = _item(index, raw, problems)
        if item is not None:
            items.append(item)
    _duplicates(items, problems)
    _pairs(items, problems)
    return problems, items
