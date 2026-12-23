"""Evaluation harness of the media-query path, analysis side (ADR-0023 D-11, task P7-D3a).

Pure functions from stored data to the report of ``robosearch er media-eval report``: nothing here
calls a provider, the index or the network, and the output is deterministic (sorted keys, every
float rounded to 4 decimals, no timestamps and no paths), so the same lake records and run files
give the same bytes and the same digest (G7-3).

What the report states, per parsed field of ``MediaQueryParse`` (accuracy against the ground truth
of the source episode, with ``n``, ``k`` and the Wilson 95 % interval, overall and by scenario,
robot, shape and outcome; strata with ``n < 20`` are flagged ``insufficient``):

====================  ======================================================================
field                 correct when
====================  ======================================================================
``robot_model``       equal to the catalog ``robot_model`` (``other`` and null: abstained)
``task_type``         equal to the catalog ``task_type`` = scenario (null: abstained)
``shape``             the TARGET's shape is among the parsed shapes (``other`` ignored)
``shape_exact``       the parsed shapes (``other`` ignored) are exactly the scene's object shapes
``environment_part``  the parsed set is exactly the set of parts present in ``mjcf_entities``
``outcome``           ``success``/``failure`` equal to ``task_success`` (``unknown``: abstained)
``failure_kind``      equal to ``failure_mode`` (``none`` for a success; ``unknown``: abstained)
``visible_events``    non-empty and every parsed token is an event of the episode's annotation
``failure_frame``     null (an image has no time; a non-null label is an invalid parse)
====================  ======================================================================

An abstention (``unknown``, ``other``, null, an empty list for ``shape`` and ``visible_events``)
counts as NOT correct in ``accuracy`` and is shown by ``n_answered`` / ``accuracy_answered``. An
episode whose request failed has no parse and is not in any field's ``n``: it is listed in the
fallback section and the failed-items table (it takes the safe plan, as the route does).

End to end (when it was run), the HEADLINE is leave-one-out: the class precision at k of the plan
when the source episode (``loo``) and its variation family (``loo_family``) are NOT candidates,
because the query image is a frame of an indexed video and the source would otherwise come back
trivially; the ``plain`` variant (nothing excluded) is a sanity check only.

Overall figures are UNWEIGHTED over the stratified sample (equal allocation per stratum value, so
failures are over-represented against the corpus): read the strata, and weight before quoting a
corpus rate.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np
from pydantic import JsonValue

from robosearch.api.media_eval import (
    CURRENT_POLICY,
    SAMPLE_DIMENSIONS,
    EpisodeTruth,
    MediaEvalConfig,
    MediaSample,
    filter_matches,
)
from robosearch.schemas import MediaQueryParse, TrustPolicy
from robosearch.schemas.er import (
    ERPartition,
    ERRecord,
    canonical_json_bytes,
    parse_er_json,
    wilson_lower,
)
from robosearch.search.media_query import MediaConfig, plan_from_media_parse

__all__ = [
    "CALIBRATION_FIELDS",
    "FIELDS",
    "REPORT_SCHEMA",
    "ItemOutcome",
    "ReportInputs",
    "build_report",
    "item_outcome",
    "render_markdown",
    "report_bytes",
    "report_digest",
    "score_parse",
]

REPORT_SCHEMA: Final[str] = "er-media-eval-report-v1"
FIELDS: Final[tuple[str, ...]] = (
    "robot_model",
    "task_type",
    "shape",
    "shape_exact",
    "environment_part",
    "outcome",
    "failure_kind",
    "visible_events",
    "failure_frame",
)
CALIBRATION_FIELDS: Final[tuple[str, ...]] = (
    "robot_model",
    "task_type",
    "shape",
    "environment_part",
    "outcome",
    "failure_kind",
)
"""The fields whose correctness is pooled per confidence bin (the parse's own claims about the
scene; ``failure_frame`` and ``visible_events`` are protocol-dependent and left out)."""

_BINS: Final[int] = 10
_DECIMALS: Final[int] = 4


def _r(value: float) -> float:
    return round(float(value), _DECIMALS)


def _wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson 95 % interval; ``(0, 0)`` for no unit (the caller reports ``n = 0``)."""
    if n == 0:
        return 0.0, 0.0
    return _r(wilson_lower(k, n)), _r(1.0 - wilson_lower(n - k, n))


# ==================================================================================== the scoring
@dataclass(frozen=True, slots=True)
class FieldScore:
    """One field of one parse: whether it gave an answer and whether the answer is right."""

    answered: bool
    correct: bool


@dataclass(frozen=True, slots=True)
class ItemOutcome:
    """What the lake holds for one sampled episode.

    ``status`` ``ok`` (``parse`` set), ``failed`` (``error_class`` set; ``raw_parse`` is the payload
    when the answer text validated, e.g. a non-null ``failure_frame`` for an image) or ``missing``
    (no record or item).
    """

    episode_id: str
    status: str
    parse: MediaQueryParse | None = None
    raw_parse: MediaQueryParse | None = None
    error_class: str | None = None
    reason: str | None = None


def item_outcome(episode_id: str, record: ERRecord | None, item_id: str) -> ItemOutcome:
    """The outcome of ``episode_id`` read from its lake record (``None``: not asked yet)."""
    item = None if record is None else next((i for i in record.items if i.item_id == item_id), None)
    if item is None:
        return ItemOutcome(episode_id, "missing", reason="no_record")
    if item.status == "ok":
        return ItemOutcome(episode_id, "ok", parse=MediaQueryParse.model_validate(item.answer))
    raw: MediaQueryParse | None = None
    reason = str(item.error_class.value) if item.error_class is not None else "failed"
    if item.response_text is not None:
        try:
            raw = parse_er_json(item.response_text, MediaQueryParse)
        except Exception:  # not a valid parse: the class says why
            raw = None
        if raw is not None and raw.failure_frame is not None:
            reason = "failure_frame_on_image"
    return ItemOutcome(
        episode_id,
        "failed",
        raw_parse=raw,
        error_class=None if item.error_class is None else str(item.error_class.value),
        reason=reason,
    )


def score_parse(
    parse: MediaQueryParse, truth: EpisodeTruth, media: MediaConfig
) -> dict[str, FieldScore]:
    """Score every field of ``parse`` against ``truth`` (the table of the module docstring)."""
    shapes = {o.shape for o in parse.objects if o.shape != "other"}
    parts = set(parse.environment_parts)
    true_parts = truth.environment_parts(media)
    events = set(parse.visible_events)
    robot_answered = parse.robot_model not in (None, "other")
    return {
        "robot_model": FieldScore(
            robot_answered, robot_answered and (parse.robot_model == truth.robot_model)
        ),
        "task_type": FieldScore(parse.task_type is not None, parse.task_type == truth.scenario),
        "shape": FieldScore(bool(shapes), truth.target_shape in shapes),
        "shape_exact": FieldScore(
            bool(shapes), bool(shapes) and shapes == set(truth.object_shapes)
        ),
        "environment_part": FieldScore(True, parts == set(true_parts)),
        "outcome": FieldScore(
            parse.outcome != "unknown",
            parse.outcome != "unknown" and parse.outcome == truth.outcome,
        ),
        "failure_kind": FieldScore(
            parse.failure_kind != "unknown",
            parse.failure_kind != "unknown" and parse.failure_kind == truth.failure_mode,
        ),
        "visible_events": FieldScore(
            bool(events), bool(events) and events <= set(truth.event_tokens)
        ),
        "failure_frame": FieldScore(True, parse.failure_frame is None),
    }


# ==================================================================================== the inputs
@dataclass(frozen=True, slots=True)
class ReportInputs:
    """Everything the report reads (all of it from stored files)."""

    corpus: str
    partition: ERPartition
    records_sha256: str
    sample: MediaSample
    config: MediaEvalConfig
    media: MediaConfig
    truths: Mapping[str, EpisodeTruth]
    outcomes: Mapping[str, ItemOutcome]
    parse_seconds: Mapping[str, float]
    e2e: Mapping[tuple[str, str, str], Mapping[str, JsonValue]]
    e2e_embedding: str | None
    policies: Mapping[str, TrustPolicy | None]
    current_policy_note: Mapping[str, JsonValue]


# ======================================================================================= helpers
def _cell(k: int, n: int, n_answered: int, min_n: int) -> dict[str, JsonValue]:
    low, high = _wilson(k, n)
    return {
        "n": n,
        "k": k,
        "accuracy": _r(k / n) if n else None,
        "wilson_lower": low,
        "wilson_upper": high,
        "n_answered": n_answered,
        "accuracy_answered": _r(k / n_answered) if n_answered else None,
        "insufficient": n < min_n,
    }


def _percentiles(values: Sequence[float]) -> dict[str, JsonValue] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50": _r(float(np.percentile(arr, 50))),
        "p95": _r(float(np.percentile(arr, 95))),
        "max": _r(float(arr.max())),
        "mean": _r(float(arr.mean())),
    }


def _strata_of(inputs: ReportInputs, episode_id: str) -> Mapping[str, str]:
    return inputs.sample.strata[episode_id]


# ===================================================================================== sections
def _fields_section(
    inputs: ReportInputs, scored: Mapping[str, dict[str, FieldScore]]
) -> dict[str, JsonValue]:
    min_n = inputs.config.min_stratum_n
    out: dict[str, JsonValue] = {}
    for name in FIELDS:
        ids = [e for e in inputs.sample.episode_ids if e in scored and name in scored[e]]
        k = sum(scored[e][name].correct for e in ids)
        na = sum(scored[e][name].answered for e in ids)
        by_dim: dict[str, JsonValue] = {}
        for dim in SAMPLE_DIMENSIONS:
            cells: dict[str, JsonValue] = {}
            for value in sorted({_strata_of(inputs, e)[dim] for e in inputs.sample.episode_ids}):
                part = [e for e in ids if _strata_of(inputs, e)[dim] == value]
                cells[value] = _cell(
                    sum(scored[e][name].correct for e in part),
                    len(part),
                    sum(scored[e][name].answered for e in part),
                    min_n,
                )
            by_dim[dim] = cells
        out[name] = {"overall": _cell(k, len(ids), na, min_n), "strata": by_dim}
    return out


def _environment_micro(
    inputs: ReportInputs, parses: Mapping[str, MediaQueryParse]
) -> dict[str, JsonValue]:
    """Part-level precision and recall of ``environment_parts`` (micro over the episodes)."""
    hit = n_parsed = n_true = 0
    for eid, parse in parses.items():
        truth_parts = set(inputs.truths[eid].environment_parts(inputs.media))
        parsed = set(parse.environment_parts)
        hit += len(parsed & truth_parts)
        n_parsed += len(parsed)
        n_true += len(truth_parts)
    return {
        "precision": _cell(hit, n_parsed, n_parsed, inputs.config.min_stratum_n),
        "recall": _cell(hit, n_true, n_true, inputs.config.min_stratum_n),
    }


def _calibration(
    inputs: ReportInputs,
    parses: Mapping[str, MediaQueryParse],
    scored: Mapping[str, dict[str, FieldScore]],
) -> dict[str, JsonValue]:
    """Confidence in tenths against the pooled correctness of the fields of
    :data:`CALIBRATION_FIELDS`; ``ece`` is the field-weighted mean ``|accuracy - confidence|``."""
    bins: list[dict[str, Any]] = [{"items": 0, "conf": 0.0, "k": 0, "n": 0} for _ in range(_BINS)]
    for eid, parse in parses.items():
        b = min(int(parse.confidence * _BINS), _BINS - 1)
        row = bins[b]
        row["items"] += 1
        row["conf"] += parse.confidence
        row["k"] += sum(scored[eid][f].correct for f in CALIBRATION_FIELDS)
        row["n"] += len(CALIBRATION_FIELDS)
    total = sum(int(b["n"]) for b in bins)
    ece = 0.0
    rows: list[JsonValue] = []
    for i, row in enumerate(bins):
        n, k, items = int(row["n"]), int(row["k"]), int(row["items"])
        mean_conf = row["conf"] / items if items else None
        acc = k / n if n else None
        if n and mean_conf is not None and acc is not None and total:
            ece += n / total * abs(acc - mean_conf)
        low, high = _wilson(k, n)
        rows.append(
            {
                "bin": f"{i / _BINS:.1f}-{(i + 1) / _BINS:.1f}",
                "items": items,
                "mean_confidence": None if mean_conf is None else _r(mean_conf),
                "n_fields": n,
                "k_correct": k,
                "accuracy": None if acc is None else _r(acc),
                "wilson_lower": low,
                "wilson_upper": high,
            }
        )
    return {
        "fields": list(CALIBRATION_FIELDS),
        "bins": rows,
        "ece": _r(ece) if total else None,
        "n_items": len(parses),
    }


def _mapper_section(
    inputs: ReportInputs, parses: Mapping[str, MediaQueryParse]
) -> dict[str, JsonValue]:
    out: dict[str, JsonValue] = {}
    for name, policy in inputs.policies.items():
        routes: dict[str, Counter[str]] = {}
        tiers: dict[str, Counter[str]] = {}
        with_hard = survived = with_soft = with_lexical = with_event = n_filters = 0
        for eid, parse in parses.items():
            plan = plan_from_media_parse(parse, policy, config=inputs.media)
            for d in plan.decisions:
                routes.setdefault(d.element, Counter())[d.route] += 1
                tiers.setdefault(d.element, Counter())[d.tier] += 1
            hard = plan.plan.hard_filters
            n_filters += len(hard)
            if hard:
                with_hard += 1
                survived += all(filter_matches(f, inputs.truths[eid]) for f in hard)
            with_soft += bool(plan.plan.soft_boosts)
            with_lexical += plan.plan.lexical_query is not None
            with_event += plan.plan.event_query is not None
        low, high = _wilson(survived, with_hard)
        out[name] = {
            "n_items": len(parses),
            "routes": {e: dict(sorted(c.items())) for e, c in sorted(routes.items())},
            "tiers": {e: dict(sorted(c.items())) for e, c in sorted(tiers.items())},
            "items_with_hard_filter": with_hard,
            "hard_filters_total": n_filters,
            "items_with_soft_boost": with_soft,
            "items_with_lexical_words": with_lexical,
            "items_with_event_query": with_event,
            "source_survives_hard_filters": {
                "n": with_hard,
                "k": survived,
                "rate": _r(survived / with_hard) if with_hard else None,
                "wilson_lower": low,
                "wilson_upper": high,
            },
        }
    return out


def _row_matches(row: Mapping[str, Any], truth: EpisodeTruth) -> bool:
    return (
        row["scenario"] == truth.scenario
        and row["robot_model"] == truth.robot_model
        and bool(row["task_success"]) == truth.task_success
        and truth.target_shape in cast("Sequence[str]", row["shapes"])
    )


def _variant_stats(inputs: ReportInputs, name: str, variant: str) -> dict[str, JsonValue]:
    """Hit and precision of one policy under one search variant (module docstring)."""
    ids = [e for e in inputs.sample.episode_ids if (e, name, variant) in inputs.e2e]
    hit_src = hit_cls = no_results = n_family = 0
    precision_sum = 0.0
    errors: Counter[str] = Counter()
    for eid in ids:
        event = inputs.e2e[(eid, name, variant)]
        rows = cast("Sequence[Mapping[str, Any]]", event["top"])
        truth = inputs.truths[eid]
        n_family += int(cast("int", event.get("n_excluded", 0))) > 1
        if event.get("error") is not None:
            errors[str(event["error"])] += 1
        if not rows:
            no_results += 1
            continue
        hit_src += any(r["episode_id"] == eid for r in rows)
        match = [_row_matches(r, truth) for r in rows]
        hit_cls += any(match)
        precision_sum += sum(match) / len(rows)
    n = len(ids)
    cl, ch = _wilson(hit_cls, n)
    out: dict[str, JsonValue] = {
        "n": n,
        "hit_class": {
            "k": hit_cls,
            "rate": _r(hit_cls / n) if n else None,
            "wilson_lower": cl,
            "wilson_upper": ch,
        },
        "class_precision_at_k": _r(precision_sum / n) if n else None,
        "no_results": no_results,
        "search_errors": dict(sorted(errors.items())),
    }
    if variant == "plain":  # only here is the source retrievable: a sanity check, not a result
        sl, sh = _wilson(hit_src, n)
        out["hit_source"] = {
            "k": hit_src,
            "rate": _r(hit_src / n) if n else None,
            "wilson_lower": sl,
            "wilson_upper": sh,
        }
    if variant == "loo_family":
        out["n_with_family_excluded"] = n_family
    return out


_VARIANT_ROLE: Final[dict[str, str]] = {
    "loo": "headline: the source episode is not a candidate",
    "loo_family": "headline, stricter: the source and its variation family are not candidates",
    "plain": "sanity check only: nothing excluded, the source is retrievable",
}


def _e2e_section(inputs: ReportInputs) -> dict[str, JsonValue]:
    if not inputs.e2e:
        return {"available": False}
    first = inputs.e2e[min(inputs.e2e)]
    model = str(first.get("embedding_model", ""))
    policies: dict[str, JsonValue] = {}
    for name in inputs.policies:
        variants: dict[str, JsonValue] = {}
        for variant in ("loo", "loo_family", "plain"):
            stats = _variant_stats(inputs, name, variant)
            variants[variant] = {"role": _VARIANT_ROLE[variant], **stats}
        policies[name] = {"variants": variants}
    return {
        "available": True,
        "headline": "leave-one-out class precision at k (variants.loo and variants.loo_family)",
        "sanity": "variants.plain.hit_source must be near 1.0 for all_hard (the source is not "
        "excluded); it is not a result",
        "embedding": inputs.e2e_embedding,
        "embedding_model": model,
        "embedding_cache_sha256": str(first.get("embedding_cache_sha256", "")),
        "real_embeddings": inputs.e2e_embedding in ("cached", "live")
        and model.split("/", 1)[0] not in ("mock", "fake", "replay"),
        "top_k": inputs.config.top_k,
        "policies": policies,
    }


def _latency_section(inputs: ReportInputs) -> dict[str, JsonValue]:
    parse = [
        inputs.parse_seconds[e] for e in inputs.sample.episode_ids if e in inputs.parse_seconds
    ]
    totals: list[float] = []
    for eid in inputs.sample.episode_ids:
        event = inputs.e2e.get((eid, CURRENT_POLICY, "plain"))
        if event is None or eid not in inputs.parse_seconds or event.get("error") is not None:
            continue
        local_ms = sum(
            float(cast("float", event.get(k, 0.0))) for k in ("decode_ms", "embed_ms", "search_ms")
        )
        totals.append(inputs.parse_seconds[eid] + local_ms / 1000.0)
    return {
        "parse_sec": _percentiles(parse),
        "total_sec": _percentiles(totals),
        "total_definition": "parse seconds of the run plus decode, embedding and search of the "
        "end-to-end pass under the current policy",
    }


def _fallback_section(
    inputs: ReportInputs, parses: Mapping[str, MediaQueryParse]
) -> dict[str, JsonValue]:
    outcomes = inputs.outcomes.values()
    classes: Counter[str] = Counter(o.reason or "failed" for o in outcomes if o.status == "failed")
    threshold = inputs.media.confidence.low_threshold
    low = sum(p.confidence < threshold for p in parses.values())
    dropped: dict[str, Counter[str]] = {}
    echoed: Counter[str] = Counter()
    hard = inputs.policies.get("all_hard")
    for parse in parses.values():
        for d in plan_from_media_parse(parse, hard, config=inputs.media).decisions:
            if d.route == "dropped":
                dropped.setdefault(d.element, Counter())[d.value] += 1
        for d in plan_from_media_parse(
            parse, inputs.policies.get(CURRENT_POLICY), config=inputs.media
        ).decisions:
            if d.route == "echo":
                echoed[d.element] += 1
    n_failed = sum(o.status == "failed" for o in outcomes)
    n_missing = sum(o.status == "missing" for o in outcomes)
    return {
        "n_sampled": len(inputs.sample.episode_ids),
        "n_parsed": len(parses),
        "n_failed": n_failed,
        "n_missing": n_missing,
        "safe_plan_items": n_failed + n_missing,
        "parse_failure_classes": dict(sorted(classes.items())),
        "low_confidence_items": low,
        "low_confidence_threshold": threshold,
        "values_dropped": {e: dict(sorted(c.items())) for e, c in sorted(dropped.items())},
        "values_echoed_only_by_current_policy": dict(sorted(echoed.items())),
    }


def _failed_items(inputs: ReportInputs) -> list[JsonValue]:
    rows: list[JsonValue] = []
    for eid in inputs.sample.episode_ids:
        o = inputs.outcomes[eid]
        if o.status == "ok":
            continue
        s = _strata_of(inputs, eid)
        rows.append(
            {
                "episode_id": eid,
                "scenario": s["scenario"],
                "robot": s["robot"],
                "shape": s["shape"],
                "outcome": s["outcome"],
                "status": o.status,
                "error_class": o.error_class,
                "reason": o.reason,
            }
        )
    return rows


# ======================================================================================== report
def build_report(inputs: ReportInputs) -> dict[str, JsonValue]:
    """The report of one partition as a JSON-ready mapping (deterministic)."""
    parses = {
        e: o.parse for e in inputs.sample.episode_ids if (o := inputs.outcomes[e]).parse is not None
    }
    scored = {e: score_parse(p, inputs.truths[e], inputs.media) for e, p in parses.items()}
    for e in inputs.sample.episode_ids:  # an invalid parse (failure_frame on an image) still counts
        o = inputs.outcomes[e]
        if e not in scored and o.raw_parse is not None:
            scored[e] = {
                "failure_frame": score_parse(o.raw_parse, inputs.truths[e], inputs.media)[
                    "failure_frame"
                ]
            }
    options = inputs.partition.options
    return {
        "schema": REPORT_SCHEMA,
        "partition": {
            "partition_id": inputs.partition.partition_id,
            "provider": inputs.partition.provider,
            "model": inputs.partition.model,
            "prompt_version": inputs.partition.prompt_version,
            "options_sha256": inputs.partition.options_sha256,
            "keyframe_rule": options["keyframe_rule"],
            "records_sha256": inputs.records_sha256,
        },
        "corpus": inputs.corpus,
        "sample": {
            "n": inputs.sample.n,
            "seed": inputs.sample.seed,
            "tag": inputs.sample.tag,
            "pool_size": inputs.sample.pool_size,
            "sha256": inputs.sample.digest(),
            "counts": cast("JsonValue", inputs.sample.counts()),
            "design": "equal allocation per value of each dimension; overall figures unweighted",
        },
        "trust_policy": {
            "current": dict(inputs.current_policy_note),
            "hypothetical": ["all_soft", "all_hard"],
        },
        "fields": _fields_section(inputs, scored),
        "environment_part_micro": _environment_micro(inputs, parses),
        "calibration": _calibration(inputs, parses, scored),
        "mapper": _mapper_section(inputs, parses),
        "end_to_end": _e2e_section(inputs),
        "latency": _latency_section(inputs),
        "fallbacks": _fallback_section(inputs, parses),
        "failed_items": _failed_items(inputs),
    }


def report_bytes(report: Mapping[str, JsonValue]) -> bytes:
    """The canonical bytes of ``report.json`` (sorted keys, compact, one trailing newline)."""
    return canonical_json_bytes(dict(report)) + b"\n"


def report_digest(data: bytes) -> str:
    """sha256 of ``report.json`` (the digest the command prints)."""
    return hashlib.sha256(data).hexdigest()


# ===================================================================================== markdown
def _pct(value: object) -> str:
    return "n/a" if value is None else f"{float(cast('float', value)):.3f}"


def _md_cell(cell: Mapping[str, Any]) -> str:
    flag = " *" if cell["insufficient"] else ""
    if not cell["n"]:
        return "-"
    return (
        f"{_pct(cell['accuracy'])} ({cell['k']}/{cell['n']}) "
        f"[{_pct(cell['wilson_lower'])}, {_pct(cell['wilson_upper'])}]{flag}"
    )


def render_markdown(report: Mapping[str, JsonValue]) -> str:
    """``report.md``: the same numbers as ``report.json`` as tables (deterministic)."""
    r = cast("Mapping[str, Any]", report)
    part, sample = r["partition"], r["sample"]
    lines = [
        f"# Media-query evaluation: {part['partition_id']}",
        "",
        f"- corpus `{r['corpus']}`, sample n={sample['n']} of {sample['pool_size']} rendered "
        f"episodes (seed {sample['seed']}, tag {sample['tag']}, sha256 `{sample['sha256'][:12]}`)",
        f"- model `{part['model']}`, prompt `{part['prompt_version']}`, options "
        f"`{part['options_sha256'][:12]}`, records `{part['records_sha256'][:12]}`",
        f"- {sample['design']}; cells marked `*` have n < 20 (insufficient)",
        "",
        "## Parse accuracy against the physics ground truth (k/n, Wilson 95 %)",
        "",
        "| field | accuracy | answered | accuracy when answered |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for name in FIELDS:
        c = r["fields"][name]["overall"]
        lines.append(
            f"| {name} | {_md_cell(c)} | {c['n_answered']} | {_pct(c['accuracy_answered'])} |"
        )
    micro = r["environment_part_micro"]
    lines += [
        "",
        f"environment parts, per part: precision {_md_cell(micro['precision'])}, "
        f"recall {_md_cell(micro['recall'])}",
    ]
    for dim in SAMPLE_DIMENSIONS:
        values = sorted(r["fields"][FIELDS[0]]["strata"][dim])
        lines += ["", f"### By {dim}", "", "| " + " | ".join(["field", *values]) + " |"]
        lines.append("| :--- " + "| :--- " * len(values) + "|")
        for name in FIELDS:
            cells = [_md_cell(r["fields"][name]["strata"][dim][v]) for v in values]
            lines.append("| " + " | ".join([name, *cells]) + " |")
    cal = r["calibration"]
    lines += [
        "",
        "## Calibration of the parse confidence",
        "",
        f"fields pooled: {', '.join(cal['fields'])}; ECE {_pct(cal['ece'])}",
        "",
        "| confidence | items | mean confidence | accuracy (k/n fields) |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for b in cal["bins"]:
        lines.append(
            f"| {b['bin']} | {b['items']} | {_pct(b['mean_confidence'])} | "
            f"{_pct(b['accuracy'])} ({b['k_correct']}/{b['n_fields']}) |"
        )
    lines += ["", "## The mapper under each trust policy", ""]
    lines.append(
        "| policy | items | with hard filter | source survives the filters | soft boosts | "
        "lexical words | event queries |"
    )
    lines.append("| :--- | ---: | ---: | :--- | ---: | ---: | ---: |")
    for name, m in r["mapper"].items():
        s = m["source_survives_hard_filters"]
        lines.append(
            f"| {name} | {m['n_items']} | {m['items_with_hard_filter']} | "
            f"{_pct(s['rate'])} ({s['k']}/{s['n']}) | {m['items_with_soft_boost']} | "
            f"{m['items_with_lexical_words']} | {m['items_with_event_query']} |"
        )
    lines += ["", "Routes per element and policy:", ""]
    for name, m in r["mapper"].items():
        lines.append(
            f"- `{name}`: "
            + "; ".join(
                f"{e}: " + ", ".join(f"{k} {v}" for k, v in c.items())
                for e, c in m["routes"].items()
            )
        )
    e2e = r["end_to_end"]
    lines += ["", "## End to end (top-k of the plan through the corpus index)", ""]
    if not e2e["available"]:
        lines.append("not run (`er media-eval e2e` or `run --end-to-end`)")
    else:
        source = {
            "cached": "cached vectors of `er media-eval embed`",
            "live": "a model in the end-to-end process",
            "none": "none (no visual leg)",
        }.get(e2e["embedding"], str(e2e["embedding"]))
        lines.append(
            f"image embedding: {source}; model `{e2e['embedding_model']}`; "
            f"real embeddings: {'yes' if e2e['real_embeddings'] else 'no'}"
            + (
                f"; cache `{e2e['embedding_cache_sha256'][:12]}`"
                if e2e["embedding_cache_sha256"]
                else ""
            )
            + f"; k = {e2e['top_k']}"
        )
        lines += [
            "",
            f"**Headline: leave-one-out class precision@{e2e['top_k']}** (the source episode "
            "is not a candidate; `loo_family` also drops its variation family). The top-k is a "
            "real top-k of the remaining episodes.",
        ]
        for variant, title in (("loo", "Leave-one-out"), ("loo_family", "Leave-one-out family")):
            lines += [
                "",
                f"{title}:",
                "",
                "| policy | n | same class in top-k | class precision@k | no results |",
                "| :--- | ---: | :--- | ---: | ---: |",
            ]
            for name, p in e2e["policies"].items():
                v = p["variants"][variant]
                extra = (
                    f" (family excluded for {v['n_with_family_excluded']})"
                    if variant == "loo_family"
                    else ""
                )
                lines.append(
                    f"| {name} | {v['n']}{extra} | {_pct(v['hit_class']['rate'])} "
                    f"({v['hit_class']['k']}) [{_pct(v['hit_class']['wilson_lower'])}, "
                    f"{_pct(v['hit_class']['wilson_upper'])}] | "
                    f"{_pct(v['class_precision_at_k'])} | {v['no_results']} |"
                )
        lines += [
            "",
            "Sanity check only (nothing excluded: the query image is a frame of an indexed video, "
            "so the source comes back for any policy that does not misfilter it; for `all_hard` "
            "it must be near 1.0, and for `current` it says nothing about ER):",
            "",
            "| policy | n | source in top-k | same class in top-k | class precision@k |",
            "| :--- | ---: | :--- | :--- | ---: |",
        ]
        for name, p in e2e["policies"].items():
            v = p["variants"]["plain"]
            lines.append(
                f"| {name} | {v['n']} | {_pct(v['hit_source']['rate'])} ({v['hit_source']['k']}) "
                f"| {_pct(v['hit_class']['rate'])} ({v['hit_class']['k']}) | "
                f"{_pct(v['class_precision_at_k'])} |"
            )
    lat = r["latency"]
    lines += ["", "## Latency (seconds)", ""]
    for key in ("parse_sec", "total_sec"):
        v = lat[key]
        lines.append(
            f"- {key}: "
            + (
                "not available"
                if v is None
                else f"n {v['n']}, p50 {v['p50']}, p95 {v['p95']}, max {v['max']}"
            )
        )
    fb = r["fallbacks"]
    lines += [
        "",
        "## Fallback behaviour",
        "",
        f"- sampled {fb['n_sampled']}, parsed {fb['n_parsed']}, failed {fb['n_failed']}, "
        f"no record {fb['n_missing']}; safe plan for {fb['safe_plan_items']}",
        f"- parse failure classes: {fb['parse_failure_classes'] or 'none'}",
        f"- low confidence (< {fb['low_confidence_threshold']}): {fb['low_confidence_items']}",
        f"- values dropped (unknown, other, none, contradictory): {fb['values_dropped'] or 'none'}",
        f"- values echoed only by the current policy: "
        f"{fb['values_echoed_only_by_current_policy'] or 'none'}",
        "",
        "## Failed items (never graded by hand)",
        "",
    ]
    if not r["failed_items"]:
        lines.append("none")
    else:
        lines += [
            "| episode | scenario | robot | shape | outcome | status | reason |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for f in r["failed_items"]:
            lines.append(
                f"| {f['episode_id']} | {f['scenario']} | {f['robot']} | {f['shape']} | "
                f"{f['outcome']} | {f['status']} | {f['reason']} |"
            )
    return "\n".join(lines) + "\n"
