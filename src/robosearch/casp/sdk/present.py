"""Observation helpers: ``show`` and ``summary`` (ADR-0024 D-4 "Untrusted text", spec 4.9.8).

These are the only primitives through which data reaches the generator. Both return size-capped
JSON text with ``"is_data": true`` at the top: the content is data, not instructions. A string cell
(a caption, an id) is cut to 40 words (``MAX_DATA_WORDS``). A segment set is NMS-cleaned
first (invariant 7). The size cap is ``SdkEnv.observation_token_cap`` estimated tokens (the cap is
a setting, so the workspace ablation is a switch); rows are dropped until the text fits.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from typing import Final

from pydantic import JsonValue

from robosearch.schemas import EPISODE_FIELDS, MAX_DATA_WORDS, CellValue

from ._common import (
    RowCollection,
    as_int,
    as_str_list,
    begin,
    columns_of,
    data_of,
    resolve_column,
    wrong_type,
)
from .env import SdkEnv
from .errors import SdkError
from .values import CoverageReport, EpisodeSet, Groups, Row, SegmentSet, Table

__all__ = ["cut_words", "estimate_tokens", "show", "summary"]

MAX_SHOW_ROWS: Final[int] = 50
DEFAULT_SHOW_ROWS: Final[int] = 10
_MAX_OBSERVATIONS: Final[int] = 200
_TOP_VALUES: Final[int] = 8
_EPISODE_SHOW_FIELDS: Final[tuple[str, ...]] = (
    "episode_id",
    "task_type",
    "robot_model",
    "shape",
    "style",
    "task_success",
    "failure_mode",
)
_SUMMARY_FIELDS: Final[tuple[str, ...]] = (
    "task_type",
    "robot_model",
    "shape",
    "task_success",
    "failure_mode",
)
_CAPTION_FIELDS: Final[tuple[str, ...]] = ("caption_en", "caption_ja")


def estimate_tokens(text: str) -> int:
    """A cheap, deterministic token estimate (about four characters per token)."""
    return math.ceil(len(text) / 4)


def cut_words(text: str, limit: int = MAX_DATA_WORDS) -> str:
    """``text`` cut to ``limit`` words (the cut is marked with an ellipsis on the last word)."""
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]) + "…"


def _cell(value: CellValue) -> JsonValue:
    if isinstance(value, str):
        return cut_words(value)
    if isinstance(value, float):
        return round(value, 6)
    return value


def _emit(env: SdkEnv, payload: dict[str, JsonValue]) -> str:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    env.observations.append(text)
    if len(env.observations) > _MAX_OBSERVATIONS:
        del env.observations[: len(env.observations) - _MAX_OBSERVATIONS]
    return text


def _fit(env: SdkEnv, build: Callable[[int], dict[str, JsonValue]], n_rows: int) -> tuple[str, int]:
    """Largest row count <= ``n_rows`` whose JSON fits the token cap (``build(k)`` -> payload)."""
    cap = env.observation_token_cap
    k = n_rows
    while True:
        payload = build(k)
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if estimate_tokens(text) <= cap:
            return text, k
        if k == 0:
            raise SdkError(
                "TooLarge",
                f"even the header of this observation exceeds {cap} estimated tokens",
                "show fewer fields",
            )
        k = k // 2 if k > 4 else k - 1


def show(env: SdkEnv, x: object, n: object = DEFAULT_SHOW_ROWS, fields: object = None) -> str:
    """The first ``n`` rows (at most 50) of a set or table, or one row, as size-capped data text.

    ``fields`` picks columns (a segment set also offers ``caption_en`` and ``caption_ja``, cut
    to 40 words). Rows are dropped from the end until the text fits the observation cap; the
    text says how many rows exist and how many are shown.
    """
    begin(env, "show")
    limit = as_int("show", "n", n, minimum=1, maximum=MAX_SHOW_ROWS)
    if isinstance(x, Row):
        columns = x.columns
        rows: list[tuple[CellValue, ...]] = [x.values]
        kind = "row"
        meta: dict[str, JsonValue] = {}
        captions: list[tuple[str, str]] = []
    elif isinstance(x, EpisodeSet | Table | SegmentSet):
        source: RowCollection = env.ensure_clean(x) if isinstance(x, SegmentSet) else x
        columns = columns_of(source)
        rows = data_of(source)
        kind = (
            "episode_set"
            if isinstance(source, EpisodeSet)
            else "segment_set"
            if isinstance(source, SegmentSet)
            else "table"
        )
        prov = source.provenance
        meta = {"exhaustive": prov.exhaustive, "capped_at": prov.capped_at}
        if isinstance(source, SegmentSet):
            meta["nms_clean"] = source.nms_clean
            captions = [
                (c.segment.auto_caption_en, c.segment.auto_caption_ja) for c in source.candidates
            ]
        else:
            captions = []
    else:
        raise wrong_type("show", "x", "an episode set, a table, a segment set or a row", x)
    wanted: list[str]
    if fields is not None:
        wanted = as_str_list("show", "fields", fields, limit=16)
    elif kind == "episode_set":
        wanted = list(_EPISODE_SHOW_FIELDS)
    else:
        wanted = list(columns[:12])
    indices: list[int | None] = []
    for name in wanted:
        if kind == "segment_set" and name in _CAPTION_FIELDS:
            indices.append(None)
        else:
            indices.append(resolve_column("show", name, columns))
    total = len(rows)

    def build(k: int) -> dict[str, JsonValue]:
        out_rows: list[JsonValue] = []
        for position in range(min(k, limit, total)):
            cells: list[JsonValue] = []
            for name, i in zip(wanted, indices, strict=True):
                if i is None:
                    pair = captions[position]
                    cells.append(cut_words(pair[0] if name == "caption_en" else pair[1]))
                else:
                    cells.append(_cell(rows[position][i]))
            out_rows.append(cells)
        return {
            "is_data": True,
            "kind": kind,
            "total": total,
            "shown": len(out_rows),
            "columns": list(wanted),
            "rows": out_rows,
            **meta,
        }

    text, _ = _fit(env, build, min(limit, total))
    env.observations.append(text)
    if len(env.observations) > _MAX_OBSERVATIONS:
        del env.observations[: len(env.observations) - _MAX_OBSERVATIONS]
    return text


def _distribution(cells: Sequence[CellValue]) -> dict[str, JsonValue]:
    counts: dict[str, int] = {}
    for cell in cells:
        label = (
            "null"
            if cell is None
            else ("true" if cell is True else "false" if cell is False else str(cell))
        )
        counts[label] = counts.get(label, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    out: dict[str, JsonValue] = {cut_words(k, 8): v for k, v in ordered[:_TOP_VALUES]}
    rest = sum(v for _, v in ordered[_TOP_VALUES:])
    if rest:
        out["other"] = rest
    return out


def summary(env: SdkEnv, x: object) -> str:
    """A small data summary of a handle: size, provenance and distributions.

    Episode set: counts per scenario, robot, shape, outcome and failure mode. Table: its columns
    and, per numeric column, min, max and mean. Segment set (NMS-cleaned first): counts per
    segment type and phase and the number of episodes.
    """
    begin(env, "summary")
    payload: dict[str, JsonValue] = {"is_data": True}
    if isinstance(x, EpisodeSet):
        by: dict[str, JsonValue] = {}
        for name in _SUMMARY_FIELDS:
            i = EPISODE_FIELDS.index(name)
            key = "outcome" if name == "task_success" else name
            cells = [r.values[i] for r in x.rows]
            by[key] = _distribution(
                [("success" if c else "failure") if name == "task_success" else c for c in cells]
            )
        payload.update(
            {
                "kind": "episode_set",
                "count": len(x),
                "exhaustive": x.provenance.exhaustive,
                "capped_at": x.provenance.capped_at,
                "notes": list(x.provenance.notes),
                "shortfalls": list(x.provenance.shortfalls),
                "by": by,
            }
        )
    elif isinstance(x, SegmentSet):
        clean = env.ensure_clean(x)
        by_seg: dict[str, JsonValue] = {
            "segment_type": _distribution([r.values[2] for r in clean.rows]),
            "phase_label": _distribution([r.values[5] for r in clean.rows]),
        }
        payload.update(
            {
                "kind": "segment_set",
                "count": len(clean),
                "n_episodes": len(clean.episode_ids),
                "nms_clean": clean.nms_clean,
                "exhaustive": clean.provenance.exhaustive,
                "capped_at": clean.provenance.capped_at,
                "by": by_seg,
            }
        )
    elif isinstance(x, Table):
        stats: dict[str, JsonValue] = {}
        for name in x.columns[:12]:
            values = [c for c in x.column(name) if c is not None]
            numbers = [
                float(c) for c in values if isinstance(c, int | float) and not isinstance(c, bool)
            ]
            if values and len(numbers) == len(values):
                stats[name] = {
                    "min": round(min(numbers), 6),
                    "max": round(max(numbers), 6),
                    "mean": round(math.fsum(numbers) / len(numbers), 6),
                }
            else:
                stats[name] = {"distinct": len(set(values)), "nulls": len(x) - len(values)}
        payload.update(
            {
                "kind": "table",
                "count": len(x),
                "columns": list(x.columns),
                "exhaustive": x.provenance.exhaustive,
                "capped_at": x.provenance.capped_at,
                "columns_summary": stats,
            }
        )
    elif isinstance(x, Groups):
        payload.update({"kind": "groups", "keys": list(x.key_names), "n_groups": len(x.members)})
    elif isinstance(x, CoverageReport):
        payload.update(
            {
                "kind": "coverage",
                "satisfied": x.satisfied,
                "n_buckets": len(x.table),
                "n_missing": len(x.missing),
                "missing": [cut_words(m) for m in x.missing[:10]],
            }
        )
    elif isinstance(x, Row):
        payload.update(
            {
                "kind": "row",
                "cells": {c: _cell(v) for c, v in zip(x.columns, x.values, strict=True)},
            }
        )
    else:
        raise wrong_type("summary", "x", "a set, a table, groups, a coverage report or a row", x)
    text = _emit(env, payload)
    if estimate_tokens(text) > env.observation_token_cap:
        raise SdkError("TooLarge", "the summary exceeds the observation size cap")
    return text
