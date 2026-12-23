"""ER-Sim-Bench report generator (ADR-0023 D-5, D-7, D-9; G7-3, G7-4).

L3 (``pipeline``). Turns the lake records of ONE partition into ``report.json`` (canonical bytes)
and ``report.md``. Everything is derived from lake records and the lake's ground truth; there is no
provider, no guard, no network and no clock here, so a rerun regenerates both files **byte for
byte** (``digest`` = sha256 of ``report.json``, the digest of G7-3). The digested part holds no
timestamp, no absolute path and no secret: strings are checked before the bytes are produced.

* ``report.json``: sorted keys, ``(",", ":")`` separators, ``allow_nan=False`` (a NaN that slipped
  through is an error, never a silent ``null``), floats rounded to the configured decimals, one
  trailing newline. Every capability of D-9 (media rows excluded) has, per stratum present, the
  counts, the rate or mean with its interval and the ``insufficient`` flag; the cells are never
  dropped. A ``trust`` block states, per capability and stratum, the tier that the Wilson lower
  bound supports and the best lower bound that ``n`` could reach at all (F10 of the ADR).
* ``report.md``: the same numbers as tables, with the digest of ``report.json`` in its header.

Resolution ablation (decision of P7-RV2f): the ``resolution_640`` partition is scored against the
STORED 320 x 240 masks, not against 640 x 480 renders. The answers are normalized 0-1000
coordinates and the pixel thresholds (``hit_dilation``, ``min_visible_px``) scale with the image
size, so the mask size does not change the verdict; the truth factory deliberately does not read
``er_frames`` for scoring.

Refusals: records of mixed partitions (:class:`~robosearch.pipeline._er.scoring.MixedPartitionError`
and the reader of :mod:`robosearch.storage.er_store`), no records, a stored config hash that
differs from the current goal files (:class:`~robosearch.pipeline._er.errors.ConfigMismatchError`).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from robosearch.pipeline._er.config import GtConfig, load_gt_config
from robosearch.pipeline._er.ground_truth import GroundTruthReader
from robosearch.pipeline._er.scoring import (
    BENCH_CAPABILITIES,
    REPORT_ONLY_CAPABILITIES,
    CapabilityTrust,
    CounterfactualTruth,
    PolicyConflict,
    ScoreSet,
    ScoringConfig,
    TrustDecision,
    TruthFactory,
    evaluate_trust,
    load_scoring_config,
    policy_conflicts,
    score_records,
    summarise,
)
from robosearch.schemas.er import (
    TrustPolicy,
    TrustThresholds,
    canonical_json_bytes,
    parse_partition_id,
    wilson_lower,
)
from robosearch.storage.er_store import LakeRoot, iter_er_records

__all__ = [
    "REPORT_SCHEMA",
    "BenchReport",
    "ReportError",
    "StrataReader",
    "build_report",
    "generate_report",
    "lake_truth_factory",
    "read_report_digest",
    "render_markdown",
    "report_directory",
    "write_report",
]

REPORT_SCHEMA: Final = "er-bench-report-v1"
type Json = dict[str, Any]
type StrataReader = Callable[[Sequence[str]], Mapping[str, Mapping[str, str]]]
"""``episode ids -> {episode: {dimension: value}}`` read from the lake catalog (read-only)."""

_SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)\bBearer\s+\S+"),
    re.compile(r"(?i)\b[a-z0-9_.-]*(?:key|token|secret|password)\s*[=:]\s*\S+"),
)
_WIN_ABS: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:[\\/]")


class ReportError(RuntimeError):
    """The report cannot be produced (no records, a path or secret in a string, a bad digest)."""


@dataclass(frozen=True)
class BenchReport:
    """The report data, its canonical bytes and Markdown; ``digest`` = sha256 of ``json_bytes``."""

    data: Json
    json_bytes: bytes
    markdown: str
    digest: str


# ====================================================================================== hygiene
def _walk_strings(value: object, where: str) -> Iterable[tuple[str, str]]:
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, dict):
        for key, item in cast("dict[object, object]", value).items():
            yield from _walk_strings(key, f"{where}.<key>")
            yield from _walk_strings(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(cast("Sequence[object]", value)):
            yield from _walk_strings(item, f"{where}[{i}]")


def _assert_clean(data: Mapping[str, Any]) -> None:
    """No absolute path, URI or secret anywhere in the report (invariant 14)."""
    for where, text in _walk_strings(dict(data), "report"):
        absolute = text.startswith(("/", "~", "\\\\")) or _WIN_ABS.match(text) is not None
        if absolute or "://" in text or any(p.search(text) for p in _SECRET_PATTERNS):
            raise ReportError(f"{where} holds an absolute path, a URI or a secret")


# ==================================================================================== builders
def lake_truth_factory(lake: LakeRoot, gt_cfg: GtConfig | None = None) -> TruthFactory:
    """``episode_id -> GroundTruthReader`` over the lake (read-only; nothing is rendered)."""

    def factory(episode_id: str) -> GroundTruthReader:
        return GroundTruthReader.open(lake, episode_id, config=gt_cfg)

    return factory


def _decision_json(d: TrustDecision, digits: int) -> Json:
    out: Json = {
        "n": d.n,
        "successes": d.successes,
        "wilson_lower": round(d.wilson_lower, digits) + 0.0,
        "max_lower_bound": round(wilson_lower(d.n, d.n), digits) + 0.0,
        "tier": "none" if d.tier is None else d.tier.value,
        "reason": d.reason,
    }
    if d.dimension is not None:
        out["dimension"] = d.dimension
        out["value"] = d.value
    return out


def _trust_json(
    decisions: Mapping[str, CapabilityTrust],
    thresholds: TrustThresholds,
    conflicts: tuple[PolicyConflict, ...] | None,
    digits: int,
) -> Json:
    caps: Json = {}
    for name, cap in decisions.items():
        caps[name] = {
            "metric": cap.metric,
            "default": _decision_json(cap.default, digits),
            "strata": [_decision_json(d, digits) for d in cap.strata],
        }
    out: Json = {
        "thresholds": thresholds.model_dump(mode="json"),
        "note": (
            "A tier is derived from the Wilson 95 % lower bound; a stratum of n units cannot "
            "reach a lower bound above max_lower_bound (ADR-0023 F10). Until the trust-policy "
            "addendum is accepted every consumer treats ER output as audit_only."
        ),
        "capabilities": caps,
        "policy_conflicts": None
        if conflicts is None
        else [
            {
                "capability": c.capability,
                "dimension": c.dimension,
                "value": c.value,
                "granted": c.granted.value,
                "supported": "none" if c.supported is None else c.supported.value,
                "reason": c.reason,
            }
            for c in conflicts
        ],
    }
    return out


def _warnings(data: Mapping[str, Any]) -> list[str]:
    inputs: Mapping[str, Any] = data["inputs"]
    out: list[str] = []
    if len(inputs["served_model_versions"]) > 1:
        out.append(
            "the partition holds more than one served_model_version: "
            + ", ".join(inputs["served_model_versions"])
        )
    if inputs["episodes_excluded"]:
        out.append(f"{len(inputs['episodes_excluded'])} episode(s) excluded: no ground truth")
    if inputs["episodes_missing_strata"]:
        out.append(
            f"{len(inputs['episodes_missing_strata'])} scored episode(s) lack a stratum dimension "
            "(catalog strata not supplied): their cells are partial"
        )
    if inputs["items_failed"]:
        out.append(f"{inputs['items_failed']} failed item(s) are not scored")
    for reason, count in inputs["unscored"].items():
        out.append(f"{count} item(s) not scored: {reason}")
    for name, cap in data["capabilities"].items():
        if cap["metrics"]["primary"]["overall"]["n_units"] == 0:
            out.append(f"capability {name} has no scored unit")
    quality = data["data_quality"]
    for task, q in quality["gt_unavailable"].items():
        if q["flagged"]:
            out.append(
                f"task {task}: {q['gt_unavailable']} of {q['successful_episodes']} successful "
                "episodes have no ground-truth completion time (temporal cells flagged)"
            )
    for note, count in quality["notes"].items():
        out.append(f"{count} occurrence(s) of {note}")
    return sorted(out)


def build_report(
    score_set: ScoreSet,
    *,
    cfg: ScoringConfig | None = None,
    gt_cfg: GtConfig | None = None,
    trust_policy: TrustPolicy | None = None,
) -> BenchReport:
    """The report of a :class:`ScoreSet` (pure: same input, same bytes).

    ``trust_policy``: when given, its thresholds are used for the ``trust`` block and every grant
    that the measurement does not support is listed under ``policy_conflicts``; without it the
    default thresholds of D-9 are used and ``policy_conflicts`` is ``null``.
    """
    config = load_scoring_config() if cfg is None else cfg
    gt = load_gt_config() if gt_cfg is None else gt_cfg
    summary = summarise(score_set, config, gt)
    thresholds = TrustThresholds() if trust_policy is None else trust_policy.thresholds
    decisions = evaluate_trust(summary.measured, thresholds)
    conflicts = (
        None
        if trust_policy is None
        else policy_conflicts(
            summary.measured, trust_policy, partition_id=score_set.partition.partition_id
        )
    )
    partition = score_set.partition
    data: Json = {
        "schema": REPORT_SCHEMA,
        "partition": {
            "partition_id": partition.partition_id,
            "provider": partition.provider,
            "model": partition.model,
            "revision": partition.revision,
            "prompt_version": partition.prompt_version,
            "options_sha256": partition.options_sha256,
            "options": partition.options,
        },
        "config": {
            "scoring_sha256": config.sha256(),
            "gt_sha256": hashlib.sha256(
                canonical_json_bytes(gt.model_dump(mode="json"))
            ).hexdigest(),
            "strata_dimensions": list(config.strata.dimensions),
            "min_units": config.strata.min_units,
            "bootstrap_resamples": config.bootstrap.resamples,
        },
        "inputs": summary.inputs,
        "capabilities": summary.capabilities,
        "data_quality": summary.data_quality,
        "trust": _trust_json(decisions, thresholds, conflicts, config.rounding_digits),
    }
    data["warnings"] = _warnings(data)
    _assert_clean(data)
    try:
        json_bytes = canonical_json_bytes(data) + b"\n"
    except ValueError as exc:  # NaN or infinity somewhere: never written as a silent null
        raise ReportError(f"the report holds a non-finite number ({exc})") from None
    digest = hashlib.sha256(json_bytes).hexdigest()
    return BenchReport(
        data=data, json_bytes=json_bytes, markdown=render_markdown(data, digest), digest=digest
    )


def generate_report(
    lake: LakeRoot,
    partition_id: str,
    *,
    truth_factory: TruthFactory | None = None,
    episode_ids: Iterable[str] | None = None,
    strata: Mapping[str, Mapping[str, str]] | None = None,
    strata_reader: StrataReader | None = None,
    sample_ids: Iterable[str] | None = None,
    cf_truth: Mapping[tuple[str, str], CounterfactualTruth] | None = None,
    cfg: ScoringConfig | None = None,
    gt_cfg: GtConfig | None = None,
    trust_policy: TrustPolicy | None = None,
) -> BenchReport:
    """Read the records of ``partition_id`` from the lake, score them and build the report.

    ``strata`` are the catalog strata the caller already has (typically the sample's);
    ``strata_reader`` supplies them for every record whose episode is not in ``strata`` (the
    counterfactual hosts outside the sample: the catalog knows their material, style and lighting,
    ``er_bench.catalog_strata_reader``). ``sample_ids`` is the benchmark sample, so the report
    states ``sample_size`` apart from ``episodes_scored`` (sample plus hosts).

    When ``sample_ids`` is given and ``episode_ids`` is not, only the sample episodes and the
    counterfactual hosts named by ``cf_truth`` are read: records of other episodes in the same
    partition (the annotation audit writes suspicion-selected episodes there, ADR-0023 D-10) are
    not part of the benchmark and never enter its cells; ``er audit report`` still reads them.

    Offline by construction: the records and the ground truth come from the lake; nothing is
    called that could reach a model or the network. A record file whose embedded partition or
    episode differs from its path raises :class:`~robosearch.storage.er_store.ERStoreError`
    (partitions never mix); an empty partition raises :class:`ReportError`.
    """
    parse_partition_id(partition_id)
    gt = load_gt_config() if gt_cfg is None else gt_cfg
    if sample_ids is not None:
        sample_ids = list(sample_ids)  # may be a one-shot iterable: read it once, use it twice
        if episode_ids is None:
            scope = {str(e) for e in sample_ids} | {ep for ep, _ in (cf_truth or {})}
            episode_ids = sorted(scope)
    records = list(iter_er_records(lake, partition_id, episode_ids))
    if not records:
        raise ReportError(f"no ER records of partition {partition_id} in the lake")
    factory = lake_truth_factory(lake, gt) if truth_factory is None else truth_factory
    config = load_scoring_config() if cfg is None else cfg
    merged: dict[str, Mapping[str, str]] = dict(strata or {})
    if strata_reader is not None:
        absent = sorted({r.episode_id for r in records} - merged.keys())
        if absent:
            merged.update(strata_reader(absent))
    score_set = score_records(
        records, factory, cfg=config, strata=merged, cf_truth=cf_truth, sample_ids=sample_ids
    )
    return build_report(score_set, cfg=config, gt_cfg=gt, trust_policy=trust_policy)


# ======================================================================================= files
def report_directory(reports_root: Path, partition_id: str) -> Path:
    """``<reports_root>/p7/er-bench/<partition_id>`` (``reports_root`` is ``data/reports``)."""
    parse_partition_id(partition_id)
    return reports_root / "p7" / "er-bench" / partition_id


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_report(report: BenchReport, directory: Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` atomically; ``(json path, markdown path)``.

    Rewriting an identical report is byte-identical. Raises :class:`ReportError` when
    ``report.json`` already exists with a different digest AND the caller did not remove it: a
    report of a partition is replaced only by an identical regeneration (the digest of G7-3 is
    recorded when the report is first written).
    """
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "report.json"
    md_path = directory / "report.md"
    if json_path.exists():
        existing = hashlib.sha256(json_path.read_bytes()).hexdigest()
        if existing != report.digest:
            raise ReportError(
                f"report.json of {directory.name} exists with another digest "
                f"({existing[:12]} vs {report.digest[:12]}); remove it deliberately to replace it"
            )
    _atomic_write(json_path, report.json_bytes)
    _atomic_write(md_path, report.markdown.encode("utf-8"))
    return json_path, md_path


def read_report_digest(directory: Path) -> str:
    """sha256 of the ``report.json`` in ``directory`` (``FileNotFoundError`` if there is none)."""
    return hashlib.sha256((directory / "report.json").read_bytes()).hexdigest()


# ===================================================================================== markdown
def _f(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _interval(cell: Mapping[str, Any]) -> str:
    if cell.get("lower") is None:
        return "n/a"
    return f"[{cell['lower']:.3f}, {cell['upper']:.3f}]"


def _value(cell: Mapping[str, Any], kind: str) -> str:
    return _f(
        cell["rate"] if kind == "rate" else cell["mean"] if kind == "mean" else cell["median"]
    )


def _trials(cell: Mapping[str, Any], kind: str) -> str:
    return _f(cell["n_trials"] if kind == "rate" else cell["n_obs"])


def _flag(cell: Mapping[str, Any], semantics: str | None = None) -> str:
    parts: list[str] = []
    if cell["insufficient"]:
        parts.append(f"insufficient ({cell['insufficient_reason']})")
    if semantics:
        parts.append(f"bucket_semantics: {semantics}")
    return "; ".join(parts)


def _sample_lines(inputs: Mapping[str, Any]) -> list[str]:
    if inputs["sample_size"] is None:
        return []
    return [
        f"- sample: {inputs['sample_size']} episodes; scored {inputs['episodes_scored']} = "
        f"{inputs['episodes_scored_in_sample']} in the sample + "
        f"{inputs['episodes_scored_outside_sample']} counterfactual hosts outside it"
    ]


def render_markdown(data: Mapping[str, Any], digest: str) -> str:
    """The Markdown form of the report data (deterministic; ASCII punctuation only)."""
    part: Mapping[str, Any] = data["partition"]
    inputs: Mapping[str, Any] = data["inputs"]
    lines: list[str] = [
        f"# ER-Sim-Bench report: {part['partition_id']}",
        "",
        f"- report.json sha256: `{digest}`",
        f"- model: `{part['model']}`, prompt version `{part['prompt_version']}`, "
        f"options sha256 `{part['options_sha256'][:16]}`",
        f"- episodes: {inputs['episodes']} ({inputs['episodes_scored']} scored), items: "
        f"{inputs['items']} ({inputs['items_ok']} ok, {inputs['items_failed']} failed)",
        *_sample_lines(inputs),
        f"- records digest: `{inputs['records_digest']}`",
        f"- scoring config sha256: `{data['config']['scoring_sha256'][:16]}`, ground-truth config "
        f"sha256: `{data['config']['gt_sha256'][:16]}`",
        "",
    ]
    if data["warnings"]:
        lines += ["## Warnings", ""]
        lines += [f"- {w}" for w in data["warnings"]]
        lines.append("")
    lines += ["## Capabilities", ""]
    for name in (*BENCH_CAPABILITIES, *REPORT_ONLY_CAPABILITIES):
        cap: Mapping[str, Any] = data["capabilities"][name]
        lines += [f"### {name}", ""]
        lines += [
            "| metric | kind | n units | n | value | 95 % interval | flag |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
        ]
        for metric, entry in cap["metrics"].items():
            cell = entry["overall"]
            kind = entry["kind"]
            lines.append(
                f"| {metric} | {kind} | {cell['n_units']} | {_trials(cell, kind)} | "
                f"{_value(cell, kind)} | {_interval(cell)} | {_flag(cell)} |"
            )
        lines.append("")
        if "ambiguous" in cap:
            amb = cap["ambiguous"]
            lines += [
                f"Cuts: {amb['n_cuts']} ({amb['n_scorable']} scorable, {amb['n_ambiguous']} "
                f"ambiguous, ambiguous share {_f(amb['ambiguous_share'])}); ambiguous cuts are "
                "excluded and counted, never scored.",
                "",
            ]
        if "above_base_rate" in cap:
            lines += [
                f"Base rate {_f(cap['base_rate'])}: lower bound above it: "
                f"{_f(cap['above_base_rate'])}.",
                "",
            ]
        if "repeatability" in cap:
            rep = cap["repeatability"]
            lines += [
                f"Repeatability: {rep['agreeing']} of {rep['groups']} repeated items agree "
                f"(share {_f(rep['share'])}, interval [{_f(rep['lower'])}, {_f(rep['upper'])}]).",
                "",
            ]
        if cap["excluded"]:
            lines += [
                "Excluded: " + ", ".join(f"{r} {c}" for r, c in cap["excluded"].items()) + ".",
                "",
            ]
        primary = cap["metrics"]["primary"]
        strata = primary.get("strata", [])
        if strata:
            with_cuts = "n_cuts" in primary["overall"]
            head = "| dimension | value | n units | n | value | 95 % interval | flag |"
            sep = "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |"
            if with_cuts:
                head += " cuts | ambiguous |"
                sep += " ---: | ---: |"
            lines += [f"Primary metric by stratum ({primary['description']}):", "", head, sep]
            for cell in strata:
                row = (
                    f"| {cell['dimension']} | {cell['value']} | {cell['n_units']} | "
                    f"{cell['n_trials']} | {_f(cell['rate'])} | {_interval(cell)} | "
                    f"{_flag(cell, cell.get('bucket_semantics'))} |"
                )
                if with_cuts:
                    row += f" {cell['n_cuts']} | {_f(cell['ambiguous_share'])} |"
                lines.append(row)
            lines.append("")
        if "confusion" in cap:
            conf = cap["confusion"]
            lines += [
                "Confusion matrix (rows: truth, columns: ER):",
                "",
                "| truth \\ ER | " + " | ".join(conf["buckets"]) + " |",
                "| :--- | " + " | ".join("---:" for _ in conf["buckets"]) + " |",
            ]
            for bucket, row in zip(conf["buckets"], conf["matrix"], strict=True):
                lines.append(f"| {bucket} | " + " | ".join(str(v) for v in row) + " |")
            lines.append("")
    diag: Mapping[str, Any] = data["data_quality"]["outcome_binary_diagnostic"]
    lines += [
        "## Diagnostics",
        "",
        "Binary outcome accuracy with and without the failed episodes whose goal predicate holds "
        f"at the last sample ({diag['failed_episodes_goal_true_at_end']} episodes; a diagnostic, "
        "not a trust stratum): "
        f"all {_f(diag['accuracy_all']['rate'])} ({diag['accuracy_all']['n_units']} units), "
        f"without {_f(diag['accuracy_without']['rate'])} "
        f"({diag['accuracy_without']['n_units']} units).",
        "",
    ]
    lines += ["## Trust (derived from the Wilson lower bound)", "", data["trust"]["note"], ""]
    lines += [
        "| capability | cell | n | successes | lower bound | max lower bound | tier | reason |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for name, cap in data["trust"]["capabilities"].items():
        rows = [
            ("default", cap["default"]),
            *[(f"{d['dimension']}={d['value']}", d) for d in cap["strata"]],
        ]
        for label, d in rows:
            lines.append(
                f"| {name} | {label} | {d['n']} | {d['successes']} | {_f(d['wilson_lower'])} | "
                f"{_f(d['max_lower_bound'])} | {d['tier']} | {d['reason']} |"
            )
    lines.append("")
    conflicts = data["trust"]["policy_conflicts"]
    if conflicts:
        lines += ["Policy conflicts (grants the measurement does not support):", ""]
        for c in conflicts:
            cell = "default" if c["dimension"] is None else f"{c['dimension']}={c['value']}"
            lines.append(
                f"- {c['capability']} {cell}: granted {c['granted']}, supported {c['supported']} "
                f"({c['reason']})"
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
