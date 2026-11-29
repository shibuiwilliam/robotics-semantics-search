"""The ``eta`` estimator of ADR-0008 D-9 and its report.

Randomised top-k swaps show the server's rank-1 item (the probe) at a uniformly drawn rank ``r``,
so under the position-based model ``P(probe clicked | r) = c r^-eta`` with one ``c`` for all
ranks. ``(c, eta)`` maximise the binomial likelihood with ``c`` in ``(0, 1)`` and ``eta`` in
``[eta_min, eta_max]``.

The optimiser is deterministic. With ``a = ln c <= 0`` the log-likelihood

    sum_r  k_r x_r + (n_r - k_r) ln(1 - e^x_r),      x_r = a - eta ln r

is jointly concave in ``(a, eta)``, so ``a`` is found by bisection of its score at a fixed ``eta``
and ``eta`` by bisection of the profile score (monotone). Both bisections run for all bootstrap
replicates at once. The standard errors come from a bootstrap over impressions: resampling
impressions with replacement is a multinomial draw over the ``(rank, clicked)`` cells.

The report holds no ``eta_true``: training reads the report and never the simulator's truth.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.tier3_dataset import Propensity
from robosearch.ltr._simulation.config import EtaFitConfig
from robosearch.ltr._simulation.journal import canonical_sha256, write_json_atomic

__all__ = [
    "ETA_REPORT_SCHEMA",
    "EtaFit",
    "EtaReport",
    "EtaReportError",
    "EtaStatus",
    "fit_binomial",
    "fit_eta",
    "propensity_from_eta_report",
    "rank_counts",
    "read_eta_report",
    "write_eta_report",
]

ETA_REPORT_SCHEMA: Final[str] = "robosearch-eta-fit-v1"
EtaStatus = Literal["ok", "insufficient_sessions", "degenerate"]
_A_LO: Final[float] = -60.0
_A_HI: Final[float] = -1e-12  # c < 1: keeps ln(1 - c) finite at rank 1
_A_STEPS: Final[int] = 64
_ETA_STEPS: Final[int] = 52
_SHA_FIELD: Final[str] = "report_sha256"

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


class EtaReportError(RuntimeError):
    """An eta report is unreadable, altered or not usable for training."""


@dataclass(frozen=True, slots=True)
class EtaFit:
    """A fit of the swap sample. ``eta`` is usable only with status ``ok``."""

    status: EtaStatus
    eta: float | None
    c: float | None
    se_eta: float | None
    se_c: float | None
    impressions: tuple[int, ...]
    """Counted impressions per probe rank ``1..max_rank``."""
    clicks: tuple[int, ...]
    eta_min: float
    eta_max: float
    min_impressions: int
    min_per_rank: int
    bootstrap: int
    bootstrap_seed: tuple[int, ...]
    degenerate_replicates: int

    @property
    def n_impressions(self) -> int:
        return sum(self.impressions)


def rank_counts(ranks: Sequence[int], clicked: Sequence[bool], max_rank: int) -> tuple[I64, I64]:
    """``(impressions, clicks)`` per probe rank ``1..max_rank``."""
    r = np.asarray(ranks, dtype=np.int64)
    hit = np.asarray(clicked, dtype=np.bool_)
    if r.shape != hit.shape or r.ndim != 1:
        raise ValueError("ranks and clicked must be 1-D and of equal length")
    if r.size and (int(r.min()) < 1 or int(r.max()) > max_rank):
        raise ValueError(f"probe ranks must be in 1..{max_rank}")
    n = np.bincount(r - 1, minlength=max_rank).astype(np.int64)
    k = np.bincount(r[hit] - 1, minlength=max_rank).astype(np.int64)
    return n, k


def _score_x(a: F64, eta: F64, n: F64, k: F64, log_r: F64) -> F64:
    """``d logL / d x_r`` per replicate and rank, shape ``(B, R)``."""
    x = a[:, None] - eta[:, None] * log_r  # <= _A_HI < 0
    odds = np.exp(x) / -np.expm1(x)  # p / (1 - p)
    out: F64 = k - (n - k) * odds
    return out


def _best_a(eta: F64, n: F64, k: F64, log_r: F64) -> F64:
    """``argmax_a logL(a, eta)`` over ``[_A_LO, _A_HI]`` (the score decreases in ``a``)."""
    lo: F64 = np.full(eta.shape, _A_LO)
    hi: F64 = np.full(eta.shape, _A_HI)
    at_top = _score_x(hi, eta, n, k, log_r).sum(axis=1) >= 0.0
    for _ in range(_A_STEPS):
        mid = 0.5 * (lo + hi)
        up = _score_x(mid, eta, n, k, log_r).sum(axis=1) > 0.0
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    out: F64 = np.where(at_top, _A_HI, 0.5 * (lo + hi))
    return out


def _profile_score(eta: F64, n: F64, k: F64, log_r: F64) -> F64:
    """``d/d eta`` of ``max_a logL(a, eta)`` (envelope theorem), non-increasing in ``eta``."""
    a = _best_a(eta, n, k, log_r)
    out: F64 = -(_score_x(a, eta, n, k, log_r) * log_r).sum(axis=1)
    return out


def fit_binomial(
    impressions: NDArray[np.int64], clicks: NDArray[np.int64], *, eta_min: float, eta_max: float
) -> tuple[F64, F64]:
    """Maximum-likelihood ``(eta, c)`` of every row of ``(B, R)`` counts (ranks ``1..R``).

    A row needs at least one click and two ranks with impressions; the caller guarantees it.
    """
    n = np.asarray(impressions, dtype=np.float64)
    k = np.asarray(clicks, dtype=np.float64)
    if n.ndim != 2 or n.shape != k.shape or n.shape[1] < 2:
        raise ValueError("counts must have the shape (B, R) with R >= 2")
    if np.any(k < 0) or np.any(k > n):
        raise ValueError("need 0 <= clicks <= impressions")
    log_r: F64 = np.log(np.arange(1, n.shape[1] + 1, dtype=np.float64))
    batch = n.shape[0]
    lo: F64 = np.full(batch, eta_min)
    hi: F64 = np.full(batch, eta_max)
    at_min = _profile_score(lo, n, k, log_r) <= 0.0
    at_max = _profile_score(hi, n, k, log_r) >= 0.0
    for _ in range(_ETA_STEPS):
        mid = 0.5 * (lo + hi)
        up = _profile_score(mid, n, k, log_r) > 0.0
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    eta: F64 = np.where(at_min, eta_min, np.where(at_max, eta_max, 0.5 * (lo + hi)))
    c: F64 = np.exp(_best_a(eta, n, k, log_r))
    return eta, c


def fit_eta(
    impressions: NDArray[np.int64],
    clicks: NDArray[np.int64],
    cfg: EtaFitConfig,
    *,
    bootstrap_seed: Sequence[int],
) -> EtaFit:
    """Fit ``(eta, c)`` of per-rank counts with bootstrap standard errors.

    Status ``degenerate`` (no click, or fewer than two ranks shown): nothing is estimated.
    ``insufficient_sessions`` (below ``min_impressions`` or ``min_per_rank``): the estimate is
    reported but must not be used.
    """
    n = np.asarray(impressions, dtype=np.int64)
    k = np.asarray(clicks, dtype=np.int64)
    if n.ndim != 1 or n.shape != k.shape or n.size < 2:
        raise ValueError("counts must be 1-D with at least two ranks")
    if np.any(k < 0) or np.any(k > n):
        raise ValueError("need 0 <= clicks <= impressions")
    seed = tuple(int(s) for s in bootstrap_seed)
    total = int(n.sum())
    eta = c = se_eta = se_c = None
    bad = 0
    status: EtaStatus = "degenerate"
    if int(k.sum()) > 0 and int(np.count_nonzero(n)) >= 2:
        point_eta, point_c = fit_binomial(
            n[None, :], k[None, :], eta_min=cfg.eta_min, eta_max=cfg.eta_max
        )
        eta, c = float(point_eta[0]), float(point_c[0])
        cells = np.concatenate([k, n - k]).astype(np.float64) / total
        draws = np.random.default_rng(list(seed)).multinomial(total, cells, size=cfg.bootstrap)
        k_star = draws[:, : n.size].astype(np.int64)
        n_star = k_star + draws[:, n.size :].astype(np.int64)
        usable = (k_star.sum(axis=1) > 0) & (np.count_nonzero(n_star, axis=1) >= 2)
        bad = int(cfg.bootstrap - np.count_nonzero(usable))
        if np.count_nonzero(usable) >= 2:
            boot_eta, boot_c = fit_binomial(
                n_star[usable], k_star[usable], eta_min=cfg.eta_min, eta_max=cfg.eta_max
            )
            se_eta = float(np.std(boot_eta, ddof=1))
            se_c = float(np.std(boot_c, ddof=1))
        enough = total >= cfg.min_impressions and int(n.min()) >= cfg.min_per_rank
        status = "ok" if enough and se_eta is not None else "insufficient_sessions"
    return EtaFit(
        status=status,
        eta=eta,
        c=c,
        se_eta=se_eta,
        se_c=se_c,
        impressions=tuple(int(v) for v in n),
        clicks=tuple(int(v) for v in k),
        eta_min=cfg.eta_min,
        eta_max=cfg.eta_max,
        min_impressions=cfg.min_impressions,
        min_per_rank=cfg.min_per_rank,
        bootstrap=cfg.bootstrap,
        bootstrap_seed=seed,
        degenerate_replicates=bad,
    )


# ------------------------------------------------------------------------------ report
@dataclass(frozen=True, slots=True, eq=False)
class EtaReport:
    """A verified report file; ``raw`` is the whole document."""

    status: EtaStatus
    eta: float | None
    se_eta: float | None
    run_id: str
    corpus: str
    manifest_sha256: str
    sha256: str
    raw: Mapping[str, Any]


def _document(fit: EtaFit, provenance: Mapping[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema": ETA_REPORT_SCHEMA,
        "status": fit.status,
        "model": "P(probe clicked | displayed rank r) = c * r^-eta",
        "eta": fit.eta,
        "c": fit.c,
        "se_eta": fit.se_eta,
        "se_c": fit.se_c,
        "eta_bounds": [fit.eta_min, fit.eta_max],
        "per_rank": [
            {"rank": r, "impressions": n, "clicks": k}
            for r, (n, k) in enumerate(zip(fit.impressions, fit.clicks, strict=True), start=1)
        ],
        "n_impressions": fit.n_impressions,
        "minimum": {"impressions": fit.min_impressions, "per_rank": fit.min_per_rank},
        "bootstrap": {
            "replicates": fit.bootstrap,
            "seed": list(fit.bootstrap_seed),
            "degenerate_replicates": fit.degenerate_replicates,
        },
        "provenance": dict(provenance),
    }
    body[_SHA_FIELD] = canonical_sha256(body)
    return body


def write_eta_report(path: Path, fit: EtaFit, provenance: Mapping[str, Any]) -> str:
    """Write the report atomically and return its sha256.

    ``provenance`` must name ``run_id``, ``corpus`` and ``manifest_sha256`` (the session manifest).
    The content depends only on the arguments, so a refit of the same journal rewrites the same
    bytes.
    """
    missing = {"run_id", "corpus", "manifest_sha256"} - set(provenance)
    if missing:
        raise ValueError(f"provenance lacks {sorted(missing)}")
    if "eta_true" in provenance:
        raise ValueError("the eta report must not carry eta_true")
    document = _document(fit, provenance)
    write_json_atomic(path, document)
    return str(document[_SHA_FIELD])


def read_eta_report(path: Path) -> EtaReport:
    """Read a report and verify its sha256."""
    try:
        raw = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
        if raw.get("schema") != ETA_REPORT_SCHEMA:
            raise EtaReportError(f"{path.name} is not a {ETA_REPORT_SCHEMA} document")
        stored = str(raw[_SHA_FIELD])
        if canonical_sha256({k: v for k, v in raw.items() if k != _SHA_FIELD}) != stored:
            raise EtaReportError(f"{path.name} does not match its sha256")
        status = raw["status"]
        if status not in ("ok", "insufficient_sessions", "degenerate"):
            raise EtaReportError(f"{path.name} has an unknown status")
        provenance = cast("dict[str, Any]", raw["provenance"])
        return EtaReport(
            status=status,
            eta=None if raw["eta"] is None else float(raw["eta"]),
            se_eta=None if raw["se_eta"] is None else float(raw["se_eta"]),
            run_id=str(provenance["run_id"]),
            corpus=str(provenance["corpus"]),
            manifest_sha256=str(provenance["manifest_sha256"]),
            sha256=stored,
            raw=raw,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EtaReportError(f"cannot read {path.name} ({type(exc).__name__})") from None


def propensity_from_eta_report(path: Path) -> Propensity:
    """``Propensity(eta, "fitted")`` of a usable report (ADR-0008 D-9); else it raises."""
    report = read_eta_report(path)
    if report.status != "ok" or report.eta is None:
        raise EtaReportError(f"{path.name} has status {report.status!r}: no fitted eta")
    return Propensity(report.eta, "fitted")
