"""Tier 2 (Silver+) judge labeling: strata sampler, run-level budget guard, resumable runner.

CLAUDE.md 2.2 (the judge is the one API-allowlisted label task; the API guard enforces the budget,
the opt-in flag and the response cache INSIDE the provider; nothing here bypasses or duplicates
it), 4.6 (Tier 2 labels, label-leakage guard) and 10.8 (subagents never use the API tier).

Works with ANY ``Judge`` provider (mock, a local model, or the API tier, chosen by config): the
runner only calls ``Judge.judge(JudgeRequest)``. Around that it adds

* a ``(query_hash, segment_id)`` cache partitioned by judge model@revision, prompt version and
  prompt options (``judge_cache``), so a re-run costs zero calls and a changed judge or prompt
  never reuses old labels;
* retries on invalid output (``max_retries`` after the first attempt) and, when they run out, a
  ``failed`` entry. A grade is never invented, clamped or repaired;
* a run-level ``max_calls`` stop and a dry-run :class:`Estimate` that is printed before any run
  (cost from ``configs/api_prices.yaml``; ``None`` when the model has no price);
* clean aborts: a guard-raised budget / not-allowed error stops the run, judgments already written
  stay valid, the original exception propagates with a note and ``runner.last_report`` holds the
  partial-run report.

The strata sampler (:func:`sample_pairs`) takes a caller-supplied hard-negative predicate; it does
not import the Tier 1 labeler.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from robosearch.ltr._labels.judge_cache import (
    JudgeIdentity,
    Judgment,
    JudgmentCache,
    PairKey,
    ScanReport,
)
from robosearch.ltr._labels.judge_prompt import (
    JudgeInput,
    KeyframeSource,
    PromptOptions,
    prompt_version_of,
)
from robosearch.providers.api_guard import (
    CONFIRM_CALLS,
    CONFIRM_COST_USD,
    ApiPricesError,
    LedgerCorruptError,
    PaidCallError,
    PriceTable,
    default_prices_path,
    load_price_table,
)
from robosearch.providers.base import Judge, ProviderInfo, Usage
from robosearch.schemas import SegmentDocument
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderError,
    StructuredOutputError,
)
from robosearch.settings import Tier, get_settings

__all__ = [
    "STRATA",
    "Estimate",
    "JudgeConfig",
    "JudgeItem",
    "JudgeRunAbortedError",
    "JudgeRunNotConfirmedError",
    "JudgeRunner",
    "PlannedPair",
    "RunReport",
    "StopReason",
    "StrataConfig",
    "StrataPlan",
    "default_config_path",
    "load_judge_config",
    "open_cache",
    "plan_to_items",
    "sample_pairs",
]

_log = logging.getLogger(__name__)

STRATA: Final = ("top", "mid", "hard_negative")
MAX_RATIONALE_CHARS: Final = 1000
_MAX_ERROR_CHARS: Final = 240
_PATH_RE: Final = re.compile(r"(?<![\w.])/(?:[\w.\-]+/)+[\w.\-]*")

StopReason = Literal[
    "completed",
    "dry_run",
    "max_calls",
    "budget_exceeded",
    "api_not_allowed",
    "ledger_error",
    "consecutive_failures",
    "error",
]


# ----------------------------------------------------------------------------- config
class StrataConfig(BaseModel):
    """Per-query stratum sizes and the rank windows they are drawn from.

    ``top``: the best-ranked candidates. ``hard_negative``: the highest-ranked non-top candidates
    (within the first ``hard_negative_pool`` ranks) for which the caller's predicate says "other
    scenario family". ``mid``: a seeded random sample from the candidates whose 0-based rank
    position ``i`` satisfies ``lo <= i / n < hi`` (``mid_band``) that are neither top nor hard
    negatives.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    top: int = Field(default=5, ge=0)
    mid: int = Field(default=3, ge=0)
    hard_negative: int = Field(default=3, ge=0)
    mid_band: tuple[float, float] = (0.25, 0.75)
    hard_negative_pool: int = Field(default=30, ge=1)

    @model_validator(mode="after")
    def _band_ordered(self) -> StrataConfig:
        lo, hi = self.mid_band
        if not 0.0 <= lo < hi <= 1.0:
            raise ValueError(f"mid_band must satisfy 0 <= lo < hi <= 1, got {self.mid_band}")
        return self


class JudgeConfig(BaseModel):
    """``configs/ltr/judge.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_retries: int = Field(default=2, ge=0, le=10)  # retries AFTER the first attempt
    max_calls: int | None = Field(default=None, ge=1)  # run-level cap on provider calls
    timeout_sec: float | None = Field(default=120.0, gt=0.0, allow_inf_nan=False)
    retry_failed: bool = True  # re-judge pairs whose cached entry is `failed` on resume
    abort_after_consecutive_failures: int = Field(default=10, ge=1)
    est_output_tokens_per_call: int = Field(default=60, ge=1)  # dry-run heuristic
    prompt: PromptOptions = PromptOptions()
    strata: StrataConfig = StrataConfig()
    sampler_seed: int = Field(default=0, ge=0)


def default_config_path() -> Path:
    """Repo-root ``configs/ltr/judge.yaml`` (cwd-relative outside a source checkout)."""
    candidate = Path(__file__).resolve().parents[4] / "configs" / "ltr" / "judge.yaml"
    return candidate if candidate.is_file() else Path("configs/ltr/judge.yaml")


def load_judge_config(path: Path | None = None) -> JudgeConfig:
    """Parse and validate the judge config; raise ``ValueError`` on any problem."""
    target = path if path is not None else default_config_path()
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read judge config {target.name}: {exc.strerror}") from exc
    try:
        raw: object = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in judge config {target.name}: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{target.name}: top level must be a mapping")
    try:
        return JudgeConfig.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ValueError(f"{target.name}: {details}") from exc


def open_cache(
    info: ProviderInfo,
    config: JudgeConfig,
    *,
    root: Path | None = None,
    prompt_version: str | None = None,
) -> JudgmentCache:
    """The cache partition of ``(provider info, prompt version, prompt options)``.

    ``prompt_version`` defaults to the version of ``config.prompt.variant``.

    ``root`` defaults to ``<data_dir>/labels/tier2``. No I/O happens until ``refresh``/``append``.
    """
    base = root if root is not None else get_settings().labels_dir / "tier2"
    version = (
        prompt_version if prompt_version is not None else prompt_version_of(config.prompt.variant)
    )
    identity = JudgeIdentity.from_provider(
        info, prompt_version=version, options_hash=config.prompt.options_hash()
    )
    return JudgmentCache(base, identity)


# ----------------------------------------------------------------------------- strata sampler
@dataclass(frozen=True, slots=True)
class PlannedPair:
    """One sampled ``(query, candidate)`` with its stratum and 1-based rank in the ranking."""

    query_id: str
    segment_id: str
    stratum: str
    rank: int
    score: float


@dataclass(frozen=True, slots=True)
class StrataPlan:
    """Deterministic sampling plan, sorted by ``(query_id, stratum, rank)``.

    ``shortfalls[(query_id, stratum)]`` is how many requested pairs could not be found.
    """

    pairs: tuple[PlannedPair, ...]
    shortfalls: Mapping[tuple[str, str], int]
    seed: int

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = dict.fromkeys(STRATA, 0)
        for p in self.pairs:
            out[p.stratum] += 1
        return out


def _rng_for(seed: int, query_id: str) -> np.random.Generator:
    salt = int(hashlib.sha256(query_id.encode("utf-8")).hexdigest()[:16], 16)
    return np.random.default_rng([seed, salt])


def _ranked(query_id: str, candidates: Iterable[tuple[str, float]]) -> list[tuple[str, float]]:
    seen: set[str] = set()
    out: list[tuple[str, float]] = []
    for segment_id, score in candidates:
        if not math.isfinite(score):
            raise ValueError(f"query {query_id!r}: score of {segment_id!r} must be finite")
        if segment_id in seen:
            raise ValueError(f"query {query_id!r}: duplicate candidate {segment_id!r}")
        seen.add(segment_id)
        out.append((segment_id, float(score)))
    out.sort(key=lambda c: (-c[1], c[0]))
    return out


def sample_pairs(
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    strata: StrataConfig,
    seed: int,
    *,
    is_hard_negative: Callable[[str, str], bool] | None = None,
) -> StrataPlan:
    """Pick the pairs to judge: ``top``, ``mid`` and ``hard_negative`` per query.

    ``rankings`` maps ``query_id`` to ``(segment_id, score)`` candidates (any order; they are
    ranked by descending score, then id). ``is_hard_negative(query_id, segment_id)`` returns True
    when the candidate is a different scenario family than the query's (caller-supplied; this
    module does not know scenario families) and is required when ``strata.hard_negative > 0``.
    Deterministic for a given ``seed``; each query draws from its own generator seeded with
    ``(seed, query_id)``, so other queries and their order never change a query's sample.
    A candidate is assigned to exactly one stratum (top first, then hard negative, then mid).
    """
    if seed < 0:
        raise ValueError("seed must be >= 0")
    if strata.hard_negative > 0 and is_hard_negative is None:
        raise ValueError("is_hard_negative is required when hard_negative > 0")
    pairs: list[PlannedPair] = []
    shortfalls: dict[tuple[str, str], int] = {}
    order = {name: i for i, name in enumerate(STRATA)}
    for query_id in sorted(rankings):
        cands = _ranked(query_id, rankings[query_id])
        n = len(cands)
        chosen: dict[str, list[int]] = {name: [] for name in STRATA}
        taken: set[int] = set()

        chosen["top"] = list(range(min(strata.top, n)))
        taken.update(chosen["top"])

        if strata.hard_negative > 0 and is_hard_negative is not None:
            for i in range(strata.top, min(n, strata.hard_negative_pool)):
                if len(chosen["hard_negative"]) >= strata.hard_negative:
                    break
                if is_hard_negative(query_id, cands[i][0]):
                    chosen["hard_negative"].append(i)
            taken.update(chosen["hard_negative"])

        if strata.mid > 0:
            lo, hi = strata.mid_band
            pool = [i for i in range(n) if lo <= i / n < hi and i not in taken]
            k = min(strata.mid, len(pool))
            if k > 0:
                picks = _rng_for(seed, query_id).choice(len(pool), size=k, replace=False)
                chosen["mid"] = sorted(pool[int(j)] for j in picks)

        wanted = {"top": strata.top, "mid": strata.mid, "hard_negative": strata.hard_negative}
        for name in STRATA:
            missing = wanted[name] - len(chosen[name])
            if missing > 0:
                shortfalls[(query_id, name)] = missing
            for i in chosen[name]:
                segment_id, score = cands[i]
                pairs.append(PlannedPair(query_id, segment_id, name, i + 1, score))
    pairs.sort(key=lambda p: (p.query_id, order[p.stratum], p.rank))
    return StrataPlan(pairs=tuple(pairs), shortfalls=shortfalls, seed=seed)


# ----------------------------------------------------------------------------- items
@dataclass(frozen=True, slots=True, eq=False)
class JudgeItem:
    """One pair to judge: the rendered input plus bookkeeping stored on the judgment."""

    input: JudgeInput
    stratum: str | None = None
    query_id: str | None = None

    @property
    def key(self) -> PairKey:
        return (self.input.query_hash, self.input.segment_id)


def plan_to_items(
    plan: StrataPlan,
    query_texts: Mapping[str, str],
    segment_lookup: Callable[[str], SegmentDocument],
    options: PromptOptions | None = None,
    *,
    keyframe_source: KeyframeSource | None = None,
) -> list[JudgeItem]:
    """Render a :class:`StrataPlan` into judge items (strata and query ids are recorded)."""
    return [
        JudgeItem(
            input=JudgeInput.from_segment(
                query_texts[p.query_id],
                segment_lookup(p.segment_id),
                options,
                keyframe_source=keyframe_source,
            ),
            stratum=p.stratum,
            query_id=p.query_id,
        )
        for p in plan.pairs
    ]


# ----------------------------------------------------------------------------- estimate / report
@dataclass(frozen=True, slots=True)
class Estimate:
    """Dry-run numbers. Retries are NOT included (each pair is assumed to succeed first time).

    ``est_cost_usd`` is ``None`` when the model is on the API tier and has no entry in
    ``configs/api_prices.yaml`` (never invented); local and mock tiers cost 0.0.
    """

    model: str
    tier: str
    n_pairs: int
    n_cached: int
    n_calls: int
    est_input_tokens: int
    est_output_tokens: int
    est_cost_usd: float | None
    max_calls: int | None
    requires_confirmation: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "tier": self.tier,
            "n_pairs": self.n_pairs,
            "n_cached": self.n_cached,
            "n_calls": self.n_calls,
            "est_input_tokens": self.est_input_tokens,
            "est_output_tokens": self.est_output_tokens,
            "est_cost_usd": self.est_cost_usd,
            "max_calls": self.max_calls,
            "requires_confirmation": self.requires_confirmation,
        }

    def summary(self) -> str:
        cost = (
            "unknown (no price configured)"
            if self.est_cost_usd is None
            else f"${self.est_cost_usd:.4f}"
        )
        cap = "" if self.max_calls is None else f" (run cap max_calls={self.max_calls})"
        confirm = (
            " CONFIRMATION REQUIRED before running (above $1 / 1000 calls or unknown cost)."
            if self.requires_confirmation
            else ""
        )
        return (
            f"Tier 2 judge estimate for {self.model} ({self.tier}): {self.n_pairs} pairs, "
            f"{self.n_cached} cached, {self.n_calls} calls needed{cap}, "
            f"~{self.est_input_tokens} input / ~{self.est_output_tokens} output tokens, "
            f"estimated cost {cost}.{confirm}"
        )


@dataclass(frozen=True, slots=True)
class RunReport:
    """Outcome of one :meth:`JudgeRunner.run` (also kept as ``runner.last_report``)."""

    stopped_reason: StopReason
    n_requested: int  # unique pairs in the request
    n_cached: int  # already resolved in the cache, no call made
    n_judged: int  # new graded judgments
    n_failed: int  # new failed entries
    n_not_attempted: int
    n_calls: int  # provider calls made in this run, retries included
    usage_input_tokens: int = 0  # informational, from provider-reported usage
    usage_output_tokens: int = 0
    usage_cost_usd: float = 0.0
    error: str | None = None
    scan: ScanReport | None = None
    estimate: Estimate | None = None


class JudgeRunAbortedError(RuntimeError):
    """The run was stopped by the harness (too many consecutive failures); carries the report."""

    def __init__(self, message: str, *, report: RunReport) -> None:
        super().__init__(message)
        self.report = report


class JudgeRunNotConfirmedError(RuntimeError):
    """An API-tier run above $1 / 1000 calls (or of unknown cost) needs ``confirmed=True``."""


# ----------------------------------------------------------------------------- runner
_ABORT_REASONS: Final[tuple[tuple[type[Exception], StopReason], ...]] = (
    (BudgetExceededError, "budget_exceeded"),
    (ApiNotAllowedError, "api_not_allowed"),
    (LedgerCorruptError, "ledger_error"),
    (PaidCallError, "ledger_error"),
)


class _CallLimitError(Exception):
    """Internal: ``max_calls`` reached before a pair was resolved."""


def _scrub(text: str) -> str:
    return _PATH_RE.sub("<path>", text).replace("\n", " ")[:_MAX_ERROR_CHARS]


def _describe(exc: BaseException) -> str:
    return _scrub(f"{type(exc).__name__}: {exc}")


@dataclass(slots=True)
class _Counters:
    n_cached: int = 0
    n_judged: int = 0
    n_failed: int = 0
    n_calls: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    cost_usd: float = 0.0


class JudgeRunner:
    """Resumable judge run over :class:`JudgeItem` s; see the module docstring.

    The runner is serial (provider calls are made one at a time; the API guard and local
    providers serialise or lock internally) and appends each resolved pair to the cache
    immediately, so a crash loses at most the pair in flight.
    """

    def __init__(
        self,
        judge: Judge,
        cache: JudgmentCache,
        config: JudgeConfig | None = None,
        *,
        prices: PriceTable | None = None,
        announce: Callable[[str], None] | None = print,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        info = judge.info
        ident = cache.identity
        if ident.model != info.model or ident.revision != info.revision:
            raise ValueError(
                f"cache partition is for {ident.model}@{ident.revision} but the judge is "
                f"{info.model}@{info.revision}; build the cache with open_cache(judge.info, ...)"
            )
        self._judge = judge
        self._cache = cache
        self._config = config if config is not None else JudgeConfig()
        self._prices = prices
        self._announce = announce
        self._clock = clock if clock is not None else (lambda: datetime.now(UTC))
        self._last_report: RunReport | None = None

    @property
    def cache(self) -> JudgmentCache:
        return self._cache

    @property
    def config(self) -> JudgeConfig:
        return self._config

    @property
    def last_report(self) -> RunReport | None:
        return self._last_report

    # -- selection / estimate
    @staticmethod
    def _unique(items: Iterable[JudgeItem]) -> list[JudgeItem]:
        seen: set[PairKey] = set()
        out: list[JudgeItem] = []
        for item in items:
            if item.key not in seen:
                seen.add(item.key)
                out.append(item)
        return out

    def _needs_judging(self, item: JudgeItem) -> bool:
        entry = self._cache.get(*item.key)
        if entry is None:
            return True
        return entry.status == "failed" and self._config.retry_failed

    def _price_table(self) -> PriceTable | None:
        if self._prices is not None:
            return self._prices
        try:
            return load_price_table(default_prices_path())
        except ApiPricesError:
            return None

    def _cost_usd(self, info: ProviderInfo, in_tokens: int, out_tokens: int) -> float | None:
        if info.tier is not Tier.API:
            return 0.0  # local and mock tiers never spend money
        table = self._price_table()
        price = None if table is None else table.models.get(f"{info.provider}/{info.model}")
        if price is None:
            return None
        return (in_tokens * price.input_usd_per_mtok + out_tokens * price.output_usd_per_mtok) / (
            1_000_000
        )

    def estimate(self, items: Iterable[JudgeItem], *, refresh: bool = True) -> Estimate:
        """Dry-run estimate over the pairs that would need a call (cache applied)."""
        if refresh:
            self._cache.refresh()
        unique = self._unique(items)
        todo = [it for it in unique if self._needs_judging(it)]
        return self._estimate(unique, todo)

    def _estimate(self, unique: Sequence[JudgeItem], todo: Sequence[JudgeItem]) -> Estimate:
        info = self._judge.info
        in_tokens = sum(it.input.approx_input_tokens() for it in todo)
        out_tokens = len(todo) * self._config.est_output_tokens_per_call
        cost = self._cost_usd(info, in_tokens, out_tokens)
        confirm = info.tier is Tier.API and (
            cost is None or cost > CONFIRM_COST_USD or len(todo) > CONFIRM_CALLS
        )
        return Estimate(
            model=f"{info.model}@{info.revision}" if info.revision else info.model,
            tier=info.tier.value,
            n_pairs=len(unique),
            n_cached=len(unique) - len(todo),
            n_calls=len(todo),
            est_input_tokens=in_tokens,
            est_output_tokens=out_tokens,
            est_cost_usd=cost,
            max_calls=self._config.max_calls,
            requires_confirmation=confirm,
        )

    # -- run
    def run(
        self, items: Iterable[JudgeItem], *, dry_run: bool = False, confirmed: bool = False
    ) -> RunReport:
        """Judge every pair not yet resolved in the cache.

        ``dry_run`` prints the estimate and returns without a call or a write. An API-tier run
        whose estimate needs confirmation raises :class:`JudgeRunNotConfirmedError` unless
        ``confirmed=True`` (set it only after the user approved the printed estimate).
        A guard-raised ``BudgetExceededError`` / ``ApiNotAllowedError`` stops the run and
        propagates (with a note); ``max_calls`` stops it cleanly. See ``last_report``.
        """
        scan = self._cache.refresh()
        unique = self._unique(items)
        todo = [it for it in unique if self._needs_judging(it)]
        estimate = self._estimate(unique, todo)
        if self._announce is not None:
            self._announce(estimate.summary())
        counters = _Counters(n_cached=len(unique) - len(todo))
        if dry_run:
            return self._finish(
                "dry_run", unique, todo, counters, scan=scan, estimate=estimate, error=None
            )
        if estimate.requires_confirmation and not confirmed:
            raise JudgeRunNotConfirmedError(
                "this API-tier run is above $1 / 1000 calls or has an unknown cost; show the "
                "estimate to the user and pass confirmed=True only after they confirm"
            )

        consecutive = 0
        try:
            for item in todo:
                judgment = self._resolve(item, counters)
                self._cache.append([judgment])
                if judgment.status == "ok":
                    counters.n_judged += 1
                    consecutive = 0
                else:
                    counters.n_failed += 1
                    consecutive += 1
                    limit = self._config.abort_after_consecutive_failures
                    if consecutive >= limit:
                        report = self._finish(
                            "consecutive_failures",
                            unique,
                            todo,
                            counters,
                            scan=scan,
                            estimate=estimate,
                            error=judgment.error,
                        )
                        raise JudgeRunAbortedError(
                            f"{consecutive} consecutive judge failures (last: {judgment.error}); "
                            "the judge looks unusable, run stopped (judgments so far are kept)",
                            report=report,
                        )
        except _CallLimitError:
            return self._finish(
                "max_calls", unique, todo, counters, scan=scan, estimate=estimate, error=None
            )
        except JudgeRunAbortedError:
            raise
        except Exception as exc:
            reason: StopReason = "error"
            for exc_type, mapped in _ABORT_REASONS:
                if isinstance(exc, exc_type):
                    reason = mapped
                    break
            report = self._finish(
                reason, unique, todo, counters, scan=scan, estimate=estimate, error=_describe(exc)
            )
            exc.add_note(
                f"judge run aborted ({reason}): {report.n_judged} judged, {report.n_failed} "
                f"failed, {report.n_cached} cached, {report.n_not_attempted} not attempted; "
                f"judgments already written stay valid in partition "
                f"{self._cache.identity.partition_name()}"
            )
            raise
        return self._finish(
            "completed", unique, todo, counters, scan=scan, estimate=estimate, error=None
        )

    def _finish(
        self,
        reason: StopReason,
        unique: Sequence[JudgeItem],
        todo: Sequence[JudgeItem],
        counters: _Counters,
        *,
        scan: ScanReport,
        estimate: Estimate,
        error: str | None,
    ) -> RunReport:
        report = RunReport(
            stopped_reason=reason,
            n_requested=len(unique),
            n_cached=counters.n_cached,
            n_judged=counters.n_judged,
            n_failed=counters.n_failed,
            n_not_attempted=len(todo) - counters.n_judged - counters.n_failed,
            n_calls=counters.n_calls,
            usage_input_tokens=counters.in_tokens,
            usage_output_tokens=counters.out_tokens,
            usage_cost_usd=counters.cost_usd,
            error=error,
            scan=scan,
            estimate=estimate,
        )
        self._last_report = report
        if scan.torn_tail or scan.n_corrupt:
            _log.warning(
                "judgments file had %d corrupt line(s)%s; skipped",
                scan.n_corrupt,
                " and a torn final line" if scan.torn_tail else "",
            )
        _log.info("judge run %s: %s", reason, report)
        return report

    # -- one pair
    def _resolve(self, item: JudgeItem, counters: _Counters) -> Judgment:
        """Judge one pair with retries; returns an ok or failed judgment (never invents a grade).

        Raises ``_CallLimitError`` when ``max_calls`` is reached before the pair resolves (no
        entry is written for it) and re-raises budget / not-allowed / ledger errors untouched.
        """
        request = item.input.to_request()
        attempts = self._config.max_retries + 1
        last_error = "no attempt made"
        for attempt in range(1, attempts + 1):
            cap = self._config.max_calls
            if cap is not None and counters.n_calls >= cap:
                raise _CallLimitError
            counters.n_calls += 1
            try:
                verdict = self._judge.judge(request, timeout_sec=self._config.timeout_sec)
            except tuple(t for t, _ in _ABORT_REASONS):
                raise
            except (ProviderError, ValueError) as exc:  # includes StructuredOutputError, timeouts
                last_error = _describe(exc)
                if isinstance(exc, StructuredOutputError):
                    _log.debug("judge output invalid (attempt %d/%d)", attempt, attempts)
                continue
            usage: object = getattr(verdict, "usage", None)
            if isinstance(usage, Usage):
                counters.in_tokens += usage.input_tokens
                counters.out_tokens += usage.output_tokens
                counters.cost_usd += usage.cost_usd
            grade: object = getattr(verdict, "grade", None)
            if type(grade) is not int or not 0 <= grade <= 4:
                last_error = _scrub(f"invalid grade from judge: {grade!r}")
                continue
            raw_rationale: object = getattr(verdict, "rationale", "")
            rationale = raw_rationale.strip() if isinstance(raw_rationale, str) else ""
            return Judgment.ok(
                query_hash=item.input.query_hash,
                segment_id=item.input.segment_id,
                grade=grade,
                rationale=rationale[:MAX_RATIONALE_CHARS],
                identity=self._cache.identity,
                timestamp=self._clock(),
                attempts=attempt,
                stratum=item.stratum,
                query_id=item.query_id,
            )
        return Judgment.failed(
            query_hash=item.input.query_hash,
            segment_id=item.input.segment_id,
            error=last_error,
            attempts=attempts,
            identity=self._cache.identity,
            timestamp=self._clock(),
            stratum=item.stratum,
            query_id=item.query_id,
        )
