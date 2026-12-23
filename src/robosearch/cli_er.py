"""``robosearch er``: the Phase 7 ER commands (ADR-0023 D-6, D-7, D-8, D-10; tasks P7-A4, P7-B5).

Layer L6, a sibling of :mod:`robosearch.cli` that registers :data:`er_app` (``robosearch er ...``).
It must NOT import ``robosearch.cli`` (the layers contract puts ``cli`` above this module); the
few helpers it shares in spirit (error lines, guarded commands) are small and local. Importing it
stays cheap: only ``typer`` and the L1 modules at import time, everything else is imported inside
the command that needs it.

Commands (all print a summary on stdout, diagnostics and refusals on stderr)::

    er dry-run --task bench --index-name NAME [--pilot | --ablation NAME]
    er bench run --index-name NAME [--pilot | --ablation NAME] [--batch] [--mock] --max-usd X
    er bench report --partition ID
    er judge run --variant er-v|er-vf --queries SET [--pairs overlap|visual-v1] [--sample N]
                 [--batch] [--mock] [--dry-run] --max-usd X
    er judge report --partition NAME [--view NAME]
    er audit run [--index-name NAME] [--batch] [--mock] [--dry-run] --max-usd X [--retry-failed]
    er audit report --partition ID
    er caption dry-run --index-name NAME [--pilot]
    er caption run [--index-name NAME] [--pilot] [--batch] [--mock] [--dry-run] --max-usd X
                   [--retry-failed]
    er caption report --partition ID [--index-name NAME] [--pilot] [--json]
    er batch status | collect --job ID | release --rid RID [--force]
    er agent prompts [--json]
    er agent dry-run [--pilot] [--run-id ID] [--json]
    er agent run [--pilot] [--mock [--real-sim]] [--max-usd X] [--max-total-calls N]
                 [--confirm-estimate X] [--allow-api] [--run-id ID] [--resume] [--override-stop]
    er agent report --run-id ID [--json] [--allow-partial]
    er plan dry-run [--target-accepted N] [--retry-failed] [--json]
    er plan run [--mock] [--target-accepted N] --max-usd X [--confirm-estimate X] [--allow-api]
                [--retry-failed] [--run-id ID]
    er plan report [--partition ID | --mock] [--write] [--json]
    er media-eval run [--index-name NAME] [--n N] [--mock [--mock-blind]] [--dry-run]
                      [--max-usd X] [--confirm-estimate X] [--allow-api] [--end-to-end
                      [--no-image-embedding]] [--retry-failed] [--run-id ID]
    er media-eval embed [--index-name NAME] [--n N]
    er media-eval e2e --partition ID [--index-name NAME] [--n N] [--no-image-embedding]
    er media-eval report --partition ID [--index-name NAME] [--n N] [--write/--no-write] [--json]

Ablations of ``er bench run`` / ``er dry-run``: ``local_baseline`` runs the local ``er_baseline``
reasoner (no API, no allow flag, no price; it loads model weights, so run it under
``scripts/heavy_lock.py``) and ``code_execution`` feeds ``fewest_visible_subset`` with the K1
target-pixel counts that it reads from the lake (read-only).

Exit codes (every command's ``--help`` repeats the ones it uses)::

    0  ok
    1  error (one ``error:`` line on stderr; a ``batch status`` with a problem to resolve)
    2  usage error (bad option, unknown ablation, a task that is not available yet)
    3  no price entry for the ER model (``er_bench.EXIT_NO_PRICE``); nothing was sent
    4  the estimate is above $1 or 1,000 calls and ``--confirm-estimate`` does not equal it
       (``er_bench.EXIT_NEEDS_CONFIRMATION``); nothing was sent
    5  refused by policy: the api tier is not allowed, the task row (``er_bench``, ``er_judge``,
       ``er_annotate``, ``er_baseline``) is not enabled in ``configs/providers.yaml``, or a batch
       reservation is not released (a live or succeeded job, an unbound reservation without
       ``--force``); nothing was sent and nothing was settled
    6  incomplete but resumable: stopped at ``--max-usd``, a batch job is still pending or running,
       or a batch left unanswered requests; run the same command again (or ``er batch collect``).
       Also ``er caption run --pilot`` above its rejection ceiling (the pilot is complete; the full
       caption run is NOT requested, the user decides)

Guard rails (CLAUDE.md 2.2): paid modes need ``--allow-api`` (or ``ROBOSEARCH_ALLOW_API=1``) and
always print the dry run FIRST. Above $1 or 1,000 calls a paid mode REFUSES unless
``--confirm-estimate <usd>`` equals the printed estimate; that flag stands for the user's approval
relayed by the orchestrator, and subagents never pass it. The paid order is fixed: allow check, task
row check, sample or selection, guard built, dry run printed, price, confirmation, and only then the
paid reasoner or judge is built (a batch run builds the batch runner for its estimate, which never
sends anything).
``er caption run`` follows the same order with the ``er_annotate`` row; its
``--pilot`` is the 60-segment pilot of ADR-0023 A-23 with the pre-registered ceiling: the rejection
share ``1 - accepted / (ok + failed)`` over the pilot segments (A-39: a failed item counts as not
accepted, a segment never sent is outside the denominator) above 50 % is exit 6 and the full run is
not requested. The caption stage sends every request through ``reason_json_detailed`` with the
registered ``ERCaptionAnswer`` (A-28), interactive and batch alike (one request builder). The key
is read only by ``Settings.gemini_api_key`` inside the provider; no command reads ``.env``. The
``report`` commands and ``er batch status`` (without ``--allow-api``) never build a provider and
never touch the network.

``er agent run`` follows the same order with the ``er_agent`` row (its absence is the kill switch of
the agent experiments: exit 5 with ``er_agent row is not enabled in configs/providers.yaml
(P7-E5a)``) and builds, after the confirmation, the agent reasoner, the spawned attempt workers
(the run renders: the orchestrator wraps it in ``scripts/heavy_lock.py``), the sealed-outcome reader
and the index-backed tools; the loop process never imports ``mujoco``. ``er agent report`` and
``er agent prompts`` read files only.

``er plan`` (workstream E2, tasks P7-E4 and P7-E4c; ADR-0023 A-22, A-24, A-25) is the plan stage of
the ER-planned corpus ``bench-erplan``. It follows the same paid order with the same ``er_agent``
row (the same kill switch, same message, exit 5) and two more refusals before anything is built: the
api tier needs ``configs/pipeline/er/trust_policy.yaml`` with ``version >= 1`` (A-22; a missing or
invalid file is a clean refusal, exit 5, with the message of ``PlanPreconditionError``). ``plan
run`` asks ER for the xy positions of each slot from the t = 0 (Pass 0) frame, lifts and checks them
and writes the plan records; it stops at ``--target-accepted`` accepted plans (default 300). Pass 0
renders lazily inside the run in spawned workers: the orchestrator wraps the paid run in
``scripts/heavy_lock.py``. ``plan dry-run`` and ``plan report`` are offline; the model id of the
dry run comes from the row, else from ER_MODEL_ID (the row is not needed).

``er media-eval`` (task P7-D3a, ADR-0023 D-11 "Evaluation") measures the media query. ``run``
samples ``--n`` rendered episodes (balanced over scenario, shape, robot and outcome; tag 13), sends
ER the request the media route sends for an uploaded mid-episode keyframe (prompt
``media-parse-v1``; no episode id or parameter of the source episode) and stores one lake record
per episode. It follows the paid order of ``er judge run`` and ``er audit run`` with the
``media_query`` row (allow check and row check, sample, guard, dry run printed, price,
confirmation, and only then the paid reasoner) and has no batch mode. ``embed`` loads ONLY the
SigLIP2 embedder (no index: duckdb or tantivy plus torch in one process can segfault) and caches
the keyframe vectors in the run directory. ``e2e`` (or ``run --end-to-end``) opens the index in a
process that never loads a model and replays the stored parses through the real media service
with the cached vectors, under the current policy and two hypothetical ones (every value
``soft_boost``, every value ``hard_filter``); it fails closed on a missing vector or other pins,
and ``--no-image-embedding`` leaves the visual leg out. ``report`` is offline and deterministic
(canonical bytes, digest printed; a report with other bytes is never replaced).

The corpus is built in STAGES with the staged ``corpus build`` commands (ADR-0023 A-30; the plan
stage visits the slots in scenario round robin, ``plan.yaml`` ``selection.visit_order``, and ``plan
run`` / ``plan report`` print the accepted and rejected plans per scenario and the visit order).
``robosearch corpus build bench-erplan`` WITHOUT ``--stage`` is refused (Pass 1 would look
incomplete: only the slots with an accepted plan become episodes). The steps: (1) ``er plan run``
(Pass 0 and the plan stage), then (2) ``uv run python scripts/heavy_lock.py -- uv run robosearch
corpus build bench-erplan --stage pass1 [--target-accepted N]`` (N = the ``--target-accepted`` of
the plan run, default 300), (3) the same command with ``--stage pass2``, then (4) ``robosearch
annotate --run-id bench-erplan`` and (5) ``robosearch index --run-id bench-erplan --backend local
--index-name bench-erplan`` (the corpus name is the run id).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
import re
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, cast

import typer
import typer.exceptions
from pydantic import ValidationError

from robosearch.schemas.errors import ApiNotAllowedError
from robosearch.settings import Settings, get_settings, settings_override

if TYPE_CHECKING:
    from pydantic import BaseModel

    from robosearch.api.media_eval import (
        E2EEnvironment,
        KeyframeSource,
        MediaEvalConfig,
        MediaSample,
        TruthSource,
    )
    from robosearch.ltr._labels.er_judge import ERJudgePair
    from robosearch.ltr._labels.judge_cache import JudgmentCache
    from robosearch.pipeline._er.config import GtConfig
    from robosearch.pipeline._er.requests import CounterfactualPair, PromptSet
    from robosearch.pipeline.er_audit import (
        AuditCandidate,
        AuditConfig,
        AuditEpisodeSource,
        AuditSelection,
    )
    from robosearch.pipeline.er_bench import (
        BatchLike,
        BenchConfig,
        BenchEpisodeSource,
        BenchSample,
        DryRunSummary,
        PriceQuote,
        RunDir,
        RunSpec,
        SampleCandidate,
        T0FrameSource,
    )
    from robosearch.pipeline.er_caption import (
        CaptionConfig,
        CaptionDryRun,
        CaptionEventSource,
        CaptionOverlay,
        CaptionSelection,
        CaptionTarget,
    )
    from robosearch.pipeline.vlm_captioner import KeyframeMedia
    from robosearch.providers.api_guard import ApiGuard
    from robosearch.providers.base import (
        EmbodiedReasoner,
        ERRequest,
        ImageTextEmbedder,
        Judge,
        ProviderInfo,
    )
    from robosearch.providers.gemini_batch import BatchItem
    from robosearch.schemas import TrustPolicy
    from robosearch.schemas.segment import SegmentDocument
    from robosearch.search.media_query import MediaConfig, MediaDecoder
    from robosearch.settings import ProvidersConfig, ProviderTaskConfig
    from robosearch.storage.lake_paths import LakePaths

__all__ = [
    "EXIT_ERROR",
    "EXIT_INCOMPLETE",
    "EXIT_NEEDS_CONFIRMATION",
    "EXIT_NO_PRICE",
    "EXIT_OK",
    "EXIT_REFUSED",
    "EXIT_USAGE",
    "er_app",
]

EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1
EXIT_USAGE: Final[int] = 2
EXIT_NO_PRICE: Final[int] = 3
"""Equals ``robosearch.pipeline.er_bench.EXIT_NO_PRICE`` (a test pins it; er_bench is imported
lazily so that ``--help`` stays cheap)."""
EXIT_NEEDS_CONFIRMATION: Final[int] = 4
"""Equals ``robosearch.pipeline.er_bench.EXIT_NEEDS_CONFIRMATION`` (a test pins it)."""
EXIT_REFUSED: Final[int] = 5
EXIT_INCOMPLETE: Final[int] = 6

ROW_NOT_ENABLED: Final[str] = "er_bench row is not enabled in configs/providers.yaml (P7-03c)"
"""Printed (stderr) when a paid mode finds no ``er_bench`` row."""
BENCH_TASK: Final[str] = "er_bench"
JUDGE_TASK: Final[str] = "er_judge"
AUDIT_TASK: Final[str] = "er_annotate"
CAPTION_TASK: Final[str] = AUDIT_TASK
"""The caption run is paid by the same ``er_annotate`` row as the audit (ADR-0023 A-19, A-25)."""
BASELINE_TASK: Final[str] = "er_baseline"
_ER_SEED: Final[int] = 7001
"""Seed of every ER draw (ADR-0023 D-4): ``SeedSequence(7001, spawn_key=(TAG,))``."""
_TAG_OVERLAP: Final[int] = 4
"""D-4 tag 4: the overlap study and the ``er-vf`` subset draw (``er judge run --sample``)."""
_TAG_CAPTION_PILOT: Final[int] = 12
"""D-4 tag 12 (ADR-0023 A-24): the K pilot sample (``er caption run --pilot``)."""
_CAPTION_PILOT_SIZE: Final[int] = 60
"""A-23 / A-25 K2a: 9 segments for each of the first four scenarios in name order, 8 each after."""
_CAPTION_PILOT_CEILING: Final[float] = 0.5
"""A-23, A-39: more than this share of the sent pilot items (ok plus failed) without an accepted
caption stops the K plan."""
_AUDIT_MAX_EPISODES: Final[int] = 300
"""ADR-0023 D-10: the audit never runs on more episodes than this."""
_CACHE_HIT_LIMIT_USD: Final[float] = 1e-9
"""The interactive pass after a batch import must be all response-cache hits ($0): the first
request that spends anything stops the pass (so a request-key mismatch costs one call, not all)."""
_RUN_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._-]{1,64}")
_PARTITION_DIR: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._-]{1,200}")
_SAFETY_FACTOR: Final[float] = 1.25
"""Default ``--max-usd`` = this factor times the estimate (ADR-0023 D-6)."""
_PROVIDER: Final[str] = "gemini_api"
BATCH_CONTEXT_EVENT: Final[str] = "batch_context"
"""Run-manifest event written before a batch is submitted: what ``er batch collect`` needs to
rebuild the items of the job (``kind`` and the plain options of the run; never a path)."""

er_app = typer.Typer(
    name="er",
    help="Embodied reasoning (Phase 7, ADR-0023): ER-Sim-Bench, the ER judge and the audit.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
bench_app = typer.Typer(
    name="bench",
    help="ER-Sim-Bench: run it against the lake (ER or the mock) and report from lake records.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
batch_app = typer.Typer(
    name="batch",
    help="Gemini batch jobs and reservations (read from the ledger and the run manifests).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
judge_app = typer.Typer(
    name="judge",
    help="ER Tier 2 judge (er-v, er-vf): run it on a query set, report from the label partition.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
audit_app = typer.Typer(
    name="audit",
    help="Annotation audit: ER as a second opinion on the physics labels (suspect strata).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
caption_app = typer.Typer(
    name="caption",
    help="ER caption overlay (workstream K): estimate, run and report; the index is built with "
    "`robosearch index --caption-overlay er:<partition>`.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
er_app.add_typer(bench_app, name="bench")
er_app.add_typer(batch_app, name="batch")
er_app.add_typer(judge_app, name="judge")
er_app.add_typer(audit_app, name="audit")
er_app.add_typer(caption_app, name="caption")


class ErTask(StrEnum):
    """``er dry-run --task``: only ``bench`` has an offline dry run here (the judge and the audit
    print theirs with ``er judge run --dry-run`` / ``er audit run --dry-run``; ``media`` is the
    online media query, which has none)."""

    BENCH = "bench"
    JUDGE = "judge"
    AUDIT = "audit"
    MEDIA = "media"


# --------------------------------------------------------------------------- errors and output
_SECRETS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)\bBearer\s+[^\s'\"]+"),
)
_ABS_PATH: Final[re.Pattern[str]] = re.compile(r"(?<![\w.:/-])(?:~|/)(?:[\w.@+-]+/)*[\w.@+-]*")
_MAX_ERROR_CHARS: Final[int] = 400


def _scrub(text: str) -> str:
    """One line without secrets and absolute paths (errors may name either)."""
    for pattern in _SECRETS:
        text = pattern.sub("<redacted>", text)
    text = _ABS_PATH.sub("<path>", re.sub(r"file://\S+", "<path>", text))
    return " ".join(text.split())[:_MAX_ERROR_CHARS]


def _stop(code: int, message: str) -> typer.Exit:
    """Print a scrubbed one-line ``error:`` on stderr and return the exit exception."""
    typer.echo(f"error: {_scrub(message)}", err=True)
    return typer.Exit(code)


def _usage(message: str) -> typer.Exit:
    typer.echo(f"Error: {_scrub(message)}", err=True)
    return typer.Exit(EXIT_USAGE)


def _refused(message: str) -> typer.Exit:
    typer.echo(f"error: refused: {_scrub(message)}", err=True)
    return typer.Exit(EXIT_REFUSED)


def _guarded[**P](func: Callable[P, None]) -> Callable[P, None]:
    """One-line ``error:`` and exit 1 for unexpected exceptions; typer control flow passes."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            func(*args, **kwargs)
            sys.stdout.flush()
        except (typer.exceptions.TyperException, typer.Exit, typer.Abort):
            raise
        except BrokenPipeError:
            raise typer.Exit(EXIT_OK) from None
        except ValidationError as exc:
            if exc.title == "Settings":
                raise _usage(
                    "invalid settings: "
                    + "; ".join(
                        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
                    )
                ) from exc
            raise _stop(EXIT_ERROR, f"{type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            raise _stop(EXIT_ERROR, f"{type(exc).__name__}: {exc}") from exc

    return wrapper


@contextlib.contextmanager
def _allow_scope(allow_api: bool) -> Generator[Settings]:
    """The settings of a command; ``--allow-api`` is scoped to it (nothing leaks to the process)."""
    if allow_api:
        with settings_override(allow_api=True) as settings:
            yield settings
    else:
        yield get_settings()


def _checked_name(value: str, what: str) -> str:
    if _RUN_NAME.fullmatch(value) is None:
        raise _usage(f"{what} {value!r} must match [A-Za-z0-9._-]{{1,64}}")
    return value


# --------------------------------------------------------------------------- the seams
# Everything that reaches the lake, the catalog or a paid provider goes through these functions, so
# that tests (and the orchestrator's smoke runs) replace one piece at a time.
def _open_lake(settings: Settings) -> LakePaths:
    from robosearch.storage.lake_paths import LakePaths

    return LakePaths(root=settings.lake_root_uri)


def _candidates(lake: LakePaths, config: BenchConfig) -> Sequence[SampleCandidate]:
    from robosearch.pipeline.er_bench import read_sample_candidates

    return read_sample_candidates(lake, config)


def _pairs(lake: LakePaths, config: BenchConfig) -> Sequence[CounterfactualPair]:
    from robosearch.pipeline.er_bench import read_counterfactual_pairs

    return read_counterfactual_pairs(lake, config)


def _make_source(lake: LakePaths, config: BenchConfig) -> BenchEpisodeSource:
    from robosearch.pipeline.er_bench import LakeBenchSource

    return LakeBenchSource(lake, config.keyframes)


def _make_t0(lake: LakePaths, config: BenchConfig) -> T0FrameSource:
    from robosearch.pipeline.er_bench import LakeT0Frames

    return LakeT0Frames(lake, config.keyframes)


def _make_guard(
    settings: Settings, providers: ProvidersConfig, prices_path: Path | None
) -> ApiGuard:
    from robosearch.providers.api_guard import ApiGuard

    return ApiGuard(settings, providers, prices_path=prices_path)


def _make_reasoner(
    settings: Settings, row: ProviderTaskConfig, guard: ApiGuard, task: str = BENCH_TASK
) -> EmbodiedReasoner:
    from robosearch.providers.gemini_robotics import build_gemini_robotics

    return build_gemini_robotics(task, row, guard, settings)


def _make_batch(
    settings: Settings,
    row: ProviderTaskConfig,
    guard: ApiGuard,
    on_event: Callable[[str, Mapping[str, object]], None] | None,
    task: str = BENCH_TASK,
) -> Any:
    """The batch runner of ``task`` (``BatchLike`` for ``run``/``estimate``; ``collect`` and
    ``release`` use its ``plan``, ``resume``, ``wait``, ``import_job`` and ``release`` too)."""
    from robosearch.providers.gemini_batch import build_batch_runner

    return build_batch_runner(task, row, guard, settings, on_event=on_event)


def _make_local_baseline(row: ProviderTaskConfig) -> EmbodiedReasoner:
    """The local ``er_baseline`` reasoner of its row (mock rows build the ER mock); it never
    touches the guard, the ledger, a key or the network."""
    from robosearch.providers.factory import build_provider

    return cast("EmbodiedReasoner", build_provider(BASELINE_TASK, row))


def _make_media(lake: LakePaths) -> KeyframeMedia:
    from robosearch.pipeline.vlm_captioner import LakeKeyframeMedia

    return LakeKeyframeMedia(lake)


def _segment_lookup(lake: LakePaths) -> Callable[[str], SegmentDocument | None]:
    """``segment_id -> SegmentDocument | None`` over the annotation records of the lake (read-only;
    the documents carry placeholder vectors and are never indexed)."""
    from robosearch.storage.annotation_store import AnnotationStore

    store = AnnotationStore(lake)
    cache: dict[str, dict[str, SegmentDocument]] = {}

    def lookup(segment_id: str) -> SegmentDocument | None:
        episode_id = segment_id.split(":", 1)[0]
        if episode_id not in cache:
            record = store.read(episode_id)
            cache[episode_id] = (
                {}
                if record is None
                else {d.segment_id: d for d in record.to_placeholder_documents(lake)}
            )
        return cache[episode_id].get(segment_id)

    return lookup


def _event_times(lake: LakePaths, episode_id: str) -> tuple[float, ...]:
    """Stored times of the detector events of an episode (the event-first frame rule needs them).

    The frames-only judge needs no goal thresholds, so this uses the light accessor and does not
    open a full ground-truth reader (whose fail-closed config-hash check protects goal scoring).
    """
    from robosearch.pipeline._er.ground_truth import detector_event_times

    return detector_event_times(lake, episode_id)


def _audit_candidates(lake: LakePaths, run_id: str) -> tuple[Sequence[AuditCandidate], int]:
    """Rendered candidates of a corpus and the number of episodes that could not be read."""
    from robosearch.pipeline.er_audit import read_candidates

    scan = read_candidates(lake, run_id)
    return scan.candidates, len(scan.skipped)


def _audit_source(lake: LakePaths) -> AuditEpisodeSource:
    from robosearch.pipeline.er_audit import LakeAuditSource

    return LakeAuditSource(lake)


# --------------------------------------------------------------------------- shared preparation
@dataclass(frozen=True, slots=True)
class _Prepared:
    settings: Settings
    lake: LakePaths
    config: BenchConfig
    prompts: PromptSet
    sample: BenchSample
    spec: RunSpec
    pairs: tuple[CounterfactualPair, ...]
    source: BenchEpisodeSource
    t0: T0FrameSource


def _load_config(
    path: Path | None, index_name: str, *, paid: bool, local: bool = False
) -> BenchConfig:
    from robosearch.pipeline.er_bench import DEFAULT_BENCH_CONFIG_PATH, load_bench_config

    config = load_bench_config(DEFAULT_BENCH_CONFIG_PATH if path is None else path)
    name = _checked_name(index_name, "index name")
    if name != config.corpus.run_id:
        if paid or local:
            kind = "local baseline" if local else "paid"
            raise _usage(
                f"the {kind} benchmark is defined on the corpus {config.corpus.run_id!r} "
                f"(bench.yaml), not {name!r}; use --mock for another corpus"
            )
        config = config.model_copy(
            update={"corpus": config.corpus.model_copy(update={"run_id": name})}
        )
    return config


@dataclass(frozen=True, slots=True)
class _K1Pixels:
    """Pixels of the K1 target per episode (``code_execution`` ablation) and what was skipped."""

    px: Mapping[str, int]
    floor: int | None
    skipped: Mapping[str, int]


def _k1_target_pixels(lake: LakePaths, episode_ids: Sequence[str]) -> _K1Pixels:
    """Visible pixels of the target at the K1 frame of every episode (read-only, no render).

    K1 is the bench rule of ADR-0023 A-1 (the first stored frame at or after the earliest
    ``CONTACT_START``); the count is the stored segmentation's target pixels (the ground truth of
    D-3). ``floor`` is the visibility floor ``min_visible_px`` scaled to the stored frame size.
    An episode whose ground truth cannot be read is counted under ``skipped`` with a reason.
    """
    from robosearch.pipeline._er.config import load_gt_config
    from robosearch.pipeline._er.errors import GroundTruthError
    from robosearch.pipeline._er.ground_truth import GroundTruthReader
    from robosearch.pipeline._er.requests import RequestError, spatial_indices
    from robosearch.schemas.events import PhysicsEventType

    gt = load_gt_config()
    px: dict[str, int] = {}
    skipped: dict[str, int] = {}
    floor: int | None = None

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for episode_id in sorted(episode_ids):
        try:
            reader = GroundTruthReader.open(lake, episode_id, config=gt)
        except (FileNotFoundError, KeyError, GroundTruthError) as exc:
            skip(type(exc).__name__)
            continue
        try:
            if not reader.has_frames:
                skip("no_frames")
                continue
            events = reader.detector_events()
            k1 = spatial_indices(
                reader.frame_timestamps_sec,
                contact_start_sec=reader.first_event_time(PhysicsEventType.CONTACT_START),
                earliest_event_sec=min((e.t_sec for e in events), default=None),
            ).k1
            frame = reader.frame_ground_truth(k1)
            target = frame.target
            px[episode_id] = 0 if target is None else int(target.n_px)
            floor = frame.min_visible_px if floor is None else floor
        except (GroundTruthError, RequestError, ValueError) as exc:
            skip(type(exc).__name__)
        finally:
            reader.close()
    return _K1Pixels(px=px, floor=floor, skipped=skipped)


def _select_spec(
    lake: LakePaths,
    sample: BenchSample,
    config: BenchConfig,
    *,
    pilot: bool,
    ablation: str | None,
) -> RunSpec:
    from robosearch.pipeline.er_bench import (
        ablation_spec,
        fewest_visible_subset,
        full_spec,
        pilot_spec,
    )

    if pilot and ablation is not None:
        raise _usage("--pilot and --ablation are exclusive")
    if pilot:
        return pilot_spec(sample, config)
    if ablation is None:
        return full_spec(sample, config)
    cfg = config.ablations.get(ablation)
    if cfg is None:
        raise _usage(f"unknown ablation {ablation!r}; known: {', '.join(sorted(config.ablations))}")
    if cfg.subset_rule is None:
        return ablation_spec(ablation, sample, config)
    # fewest_visible_px_at_k1 (code_execution): the data-dependent subset, read from the lake
    found = _k1_target_pixels(lake, sample.episode_ids)
    subset = fewest_visible_subset(
        found.px, n=cfg.subset, min_visible_px=found.floor if cfg.min_visible_px_floor else None
    )
    note = f", skipped {dict(found.skipped)}" if found.skipped else ""
    typer.echo(
        f"ablation {ablation}: K1 target pixels of {len(found.px)} episode(s){note}; "
        f"subset of {len(subset)} (rule {cfg.subset_rule}, floor {found.floor})"
    )
    if not subset:
        raise _stop(
            EXIT_ERROR,
            f"ablation {ablation!r}: no sampled episode has a visible K1 target; nothing to ask",
        )
    return ablation_spec(ablation, sample, config, subset_ids=subset)


def _prepare(
    settings: Settings,
    *,
    index_name: str,
    bench_config: Path | None,
    pilot: bool,
    ablation: str | None,
    paid: bool,
    local: bool = False,
) -> _Prepared:
    from robosearch.pipeline._er.requests import load_prompt_set
    from robosearch.pipeline.er_bench import BenchError, draw_sample

    config = _load_config(bench_config, index_name, paid=paid, local=local)
    lake = _open_lake(settings)
    try:
        candidates = _candidates(lake, config)
        sample = draw_sample(candidates, config)
    except (BenchError, FileNotFoundError) as exc:
        raise _stop(
            EXIT_ERROR,
            f"cannot draw the sample of corpus {config.corpus.run_id!r}: "
            f"{type(exc).__name__}: {exc}",
        ) from exc
    spec = _select_spec(lake, sample, config, pilot=pilot, ablation=ablation)
    pairs = tuple(_pairs(lake, config)) if spec.with_counterfactual else ()
    return _Prepared(
        settings=settings,
        lake=lake,
        config=config,
        prompts=load_prompt_set(),
        sample=sample,
        spec=spec,
        pairs=pairs,
        source=_make_source(lake, config),
        t0=_make_t0(lake, config),
    )


def _quote_lookup(
    price_of: Callable[[str, str], Any], digest8: str
) -> Callable[[str, str], PriceQuote | None]:
    """``(provider, model) -> PriceQuote | None`` over a price source (the guard or a table)."""
    from robosearch.pipeline.er_bench import PriceQuote
    from robosearch.schemas.errors import ProviderUnavailableError

    def lookup(provider: str, model: str) -> PriceQuote | None:
        try:
            price = price_of(provider, model)
        except (ProviderUnavailableError, KeyError):
            return None
        return PriceQuote(
            model=model,
            input_usd_per_mtok=float(price.input_usd_per_mtok),
            output_usd_per_mtok=float(price.output_usd_per_mtok),
            batch_factor=float(price.batch_factor),
            digest8=digest8,
        )

    return lookup


def _table_lookup(prices_path: Path | None) -> Callable[[str, str], PriceQuote | None]:
    """A lookup over the price file itself (``er dry-run`` builds no guard)."""
    from robosearch.providers.api_guard import default_prices_path, load_price_table_with_digest

    table, digest8 = load_price_table_with_digest(
        default_prices_path() if prices_path is None else prices_path
    )

    def price_of(provider: str, model: str) -> Any:
        return table.models[f"{provider}/{model}"]

    return _quote_lookup(price_of, digest8)


def _guard_lookup(guard: ApiGuard) -> Callable[[str, str], PriceQuote | None]:
    """The lookup over the guard's own price table (what the paid calls are charged by)."""
    return _quote_lookup(guard.price_of, guard.price_digest8())


def _load_providers(settings: Settings) -> ProvidersConfig:
    from robosearch.settings import ProvidersConfigError

    try:
        return settings.load_providers()
    except (ProvidersConfigError, OSError) as exc:
        raise _stop(EXIT_ERROR, f"providers config: {type(exc).__name__}: {exc}") from exc


def _baseline_row(providers: ProvidersConfig) -> ProviderTaskConfig:
    """The ``er_baseline`` row (local or mock tier); refused (5) when it is not enabled."""
    row = providers.er_baseline
    if row is None:
        raise _refused(f"{BASELINE_TASK} row is not enabled in configs/providers.yaml (P7-03c)")
    return row


def _local_info(row: ProviderTaskConfig) -> ProviderInfo:
    """The identity of the local baseline of its row, without loading any weights."""
    from robosearch.providers.base import ProviderInfo
    from robosearch.settings import Tier

    if row.tier is Tier.MOCK:  # the ER mock's own identity (provider, model and revision "mock")
        return _make_local_baseline(row).info
    return ProviderInfo(
        provider=row.provider,
        model=row.model or "",
        revision=row.revision,
        tier=row.tier,
        task=BASELINE_TASK,
    )


def _api_info(model: str, task: str = BENCH_TASK) -> ProviderInfo:
    """The identity of the paid provider of ``task`` (what ``GeminiRobotics.info`` reports), known
    before any provider is built: partitions and estimates need nothing else."""
    from robosearch.providers.base import ProviderInfo
    from robosearch.settings import Tier

    return ProviderInfo(provider=_PROVIDER, model=model, tier=Tier.API, task=task)


def _dry_run_of(
    prep: _Prepared,
    info: Any,
    lookup: Callable[[str, str], PriceQuote | None] | None,
    *,
    retry_failed: bool,
) -> DryRunSummary:
    from robosearch.pipeline.er_bench import dry_run

    return dry_run(
        prep.spec,
        lake=prep.lake,
        reasoner_info=info,
        source=prep.source,
        prompts=prep.prompts,
        config=prep.config,
        pairs=prep.pairs,
        t0_source=prep.t0,
        price_lookup=lookup,
        retry_failed=retry_failed,
    )


def _header(prep: _Prepared) -> str:
    return (
        f"corpus {prep.config.corpus.run_id}: sample of {len(prep.sample.episode_ids)} "
        f"episode(s), sample digest {prep.sample.digest()[:12]}"
    )


# --------------------------------------------------------------------------- er dry-run
@er_app.command("dry-run")
@_guarded
def er_dry_run(
    task: Annotated[
        ErTask, typer.Option("--task", help="What to estimate (only 'bench' exists so far).")
    ] = ErTask.BENCH,
    index_name: Annotated[
        str, typer.Option("--index-name", help="The corpus (index) name, e.g. bench-diverse.")
    ] = "",
    pilot: Annotated[bool, typer.Option("--pilot", help="The 8-episode pilot.")] = False,
    ablation: Annotated[
        str | None, typer.Option("--ablation", help="An ablation of bench.yaml.")
    ] = None,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Count failed items of the partition again.")
    ] = False,
    bench_config: Annotated[
        Path | None, typer.Option("--bench-config", help="bench.yaml (default: the repository's).")
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Estimate calls, tokens and USD of an ER-Sim-Bench run. Sends nothing, writes nothing.

    The model id comes from the er_bench row of configs/providers.yaml, else from ER_MODEL_ID; the
    prices from the price file (the user fills it; the repository holds none). --ablation
    local_baseline plans the local er_baseline run instead: its identity comes from the
    er_baseline row, no price is needed. --ablation code_execution reads the K1 target pixels
    from the lake (read-only).

    \b
    Exit codes:
      0  estimated (the cost line says so when the price is known)
      1  error (no catalog, unreadable price file, ...)
      2  usage error, or a task that has no dry run here (use judge/audit run --dry-run)
      3  no price entry for gemini_api/<model>: no cost can be estimated
      5  --ablation local_baseline without an er_baseline row in configs/providers.yaml
    """
    from robosearch.providers.api_guard import ApiPricesError
    from robosearch.schemas.er import ER_MODEL_ID

    if task is not ErTask.BENCH:
        raise _usage(
            f"the dry run of task {task.value!r} is not available here: use `er judge run "
            "--dry-run` or `er audit run --dry-run` (the media query has no offline dry run)"
        )
    if not index_name:
        raise _usage("--index-name is required")
    settings = get_settings()
    local = ablation == "local_baseline"
    prep = _prepare(
        settings,
        index_name=index_name,
        bench_config=bench_config,
        pilot=pilot,
        ablation=ablation,
        paid=False,
        local=local,
    )
    note: str | None = None
    lookup: Callable[[str, str], PriceQuote | None] | None = None
    if local:
        info = _local_info(_baseline_row(_load_providers(settings)))
    else:
        model = ER_MODEL_ID
        try:
            row = settings.load_providers().er_bench
        except Exception as exc:  # a dry run never needs a readable providers file
            row = None
            note = f"providers config not readable ({type(exc).__name__}): using ER_MODEL_ID"
        if row is not None and row.model:
            model = row.model
        try:
            lookup = _table_lookup(prices)
        except ApiPricesError as exc:
            raise _stop(EXIT_ERROR, str(exc)) from exc
        info = _api_info(model)
    summary = _dry_run_of(prep, info, lookup, retry_failed=retry_failed)
    if as_json:
        payload = dataclasses.asdict(summary)
        payload.update(
            exit_code=summary.exit_code,
            requires_user_confirmation=summary.requires_user_confirmation,
            sample_digest=prep.sample.digest(),
        )
        typer.echo(json.dumps(payload, sort_keys=True, default=str))
    else:
        typer.echo(_header(prep))
        if note:
            typer.echo(f"  note: {note}")
        typer.echo(summary.render())
        if summary.cost_expected_usd is not None:
            typer.echo(
                "  confirm value (interactive run): --confirm-estimate "
                f"{summary.cost_expected_usd:.4f}"
            )
        if summary.cost_expected_batch_usd is not None:
            typer.echo(
                "  confirm value (--batch run, expected; the run prints the exact batch figure): "
                f"--confirm-estimate {summary.cost_expected_batch_usd:.4f}"
            )
        typer.echo("  dry run: no request was sent and nothing was written")
    if summary.exit_code:
        raise typer.Exit(summary.exit_code)


# --------------------------------------------------------------------------- the mock oracle
class _EpisodeTracker:
    """Which episode the runner is on: the mock oracle answers from that episode's ground truth.

    The runner opens an episode, plans, closes it and then asks its requests, one episode at a
    time; counterfactual requests build their two frames from two t=0 lookups (A then B).
    """

    def __init__(self) -> None:
        self.episode_id: str | None = None
        self.t0_ids: list[str] = []


class _TrackedSource:
    def __init__(self, inner: BenchEpisodeSource, tracker: _EpisodeTracker) -> None:
        self._inner = inner
        self._tracker = tracker

    def open(self, episode_id: str) -> Any:
        self._tracker.episode_id = episode_id
        return self._inner.open(episode_id)


class _TrackedT0:
    def __init__(self, inner: T0FrameSource, tracker: _EpisodeTracker) -> None:
        self._inner = inner
        self._tracker = tracker

    def t0_frame(self, episode_id: str) -> Any:
        frame = self._inner.t0_frame(episode_id)
        self._tracker.t0_ids = [*self._tracker.t0_ids[-1:], episode_id]
        return frame


def _temporal_answer(reader: Any, request: ERRequest) -> BaseModel:
    """The ground-truth answer of the combined temporal request (bench ``erb-temporal-v1`` and the
    audit): the outcome of the labels and the labelled frames nearest to the true times, since ER
    can only name a frame that was sent."""
    from robosearch.schemas.er import EROutcome, ERTemporalAnswer

    facts = reader.facts
    comp = reader.completion().time_sec
    fail = reader.failure_times().monitor_sec
    modes = {"slip": "not_completed", "drop": "object_dropped", "collision": "collision"}
    outcome = "success" if facts.task_success else modes.get(facts.failure_mode, "not_completed")

    def label_of(t: float | None) -> str | None:
        if t is None:
            return None
        return min(request.frames, key=lambda f: abs(f.t_sec - t)).label

    return ERTemporalAnswer(
        completion_frame=label_of(comp), failure_frame=label_of(fail), outcome=EROutcome(outcome)
    )


def _build_oracle(
    lake: LakePaths,
    prompts: PromptSet,
    gt: GtConfig,
    pairs: Sequence[CounterfactualPair],
    tracker: _EpisodeTracker,
) -> Callable[[ERRequest, type[BaseModel]], BaseModel]:
    """A ground-truth oracle for the ER mock: answers every bench prompt from the lake's truth."""
    import numpy as np
    from numpy.typing import NDArray

    from robosearch.pipeline._er.ground_truth import GroundTruthReader
    from robosearch.pipeline.er_bench import BenchError
    from robosearch.schemas.er import (
        ERBox,
        ERBoxList,
        ERCount,
        ERCounterfactualAnswer,
        ERMoment,
        ERPoint,
        ERPointList,
        ERProgress,
        ERProgressAnswer,
        ERTrajectory,
        ERTrajectoryStep,
    )

    marks = ("{shape}", "{goal}", "{task_sentence}", "{a_text}", "{b_text}")

    def head(template: str) -> str:
        text = template.strip()
        cuts = [text.find(m) for m in marks if m in text]
        return text[: min([*cuts, 80])]

    heads = {pid: head(spec.template) for pid, spec in prompts.prompts.items()}
    by_ids = {(p.a.episode_id, p.b.episode_id): p for p in pairs}
    cache: dict[str, GroundTruthReader] = {}

    def prompt_id(text: str) -> str:
        found = [pid for pid, h in heads.items() if text.startswith(h)]
        if len(found) != 1:
            raise BenchError(f"the mock oracle cannot recognise the prompt {text[:40]!r}")
        return found[0]

    def reader_of(episode_id: str) -> GroundTruthReader:
        if episode_id not in cache:
            for old in cache.values():
                old.close()
            cache.clear()
            cache[episode_id] = GroundTruthReader.open(lake, episode_id, config=gt)
        return cache[episode_id]

    def norm(u: float, v: float, width: int, height: int) -> tuple[int, int]:
        return round(v / height * 1000), round(u / width * 1000)

    def center(mask: NDArray[np.bool_], width: int, height: int) -> tuple[int, int]:
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return norm(width / 2, height / 2, width, height)
        return norm(float(cols.mean()) + 0.5, float(rows.mean()) + 0.5, width, height)

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del schema
        pid = prompt_id(request.prompt)
        if pid == "erb-cf-v1":
            pair = (
                by_ids.get((tracker.t0_ids[-2], tracker.t0_ids[-1]))
                if len(tracker.t0_ids) >= 2
                else None
            )
            if pair is None:
                raise BenchError("the mock oracle found no counterfactual pair for the request")
            return ERCounterfactualAnswer(choice=pair.failing_choice)
        if tracker.episode_id is None:
            raise BenchError("the mock oracle has no current episode")
        reader = reader_of(tracker.episode_id)
        facts = reader.facts
        if pid == "erb-mp4-v1":
            return ERMoment(completion_time_seconds=reader.completion().time_sec)
        if pid == "erb-temporal-v1":
            return _temporal_answer(reader, request)
        if pid == "erb-progress-v1":
            res = reader.progress_at(request.frames[-1].t_sec)
            return ERProgressAnswer(
                progress=res.bucket if res.bucket is not None else ERProgress.b0_20
            )
        frame = request.frames[0]
        height, width = int(frame.image.shape[0]), int(frame.image.shape[1])
        j = reader.frame_index_at_time(frame.t_sec)
        fgt = reader.frame_ground_truth(j)
        if pid == "erb-point-named-v1":
            target = fgt.target
            if target is None or not target.visible:
                return ERPointList(items=())
            y, x = center(target.mask, width, height)
            return ERPointList(items=(ERPoint(y=y, x=x, label=facts.target_shape or "object"),))
        if pid == "erb-point-all-v1":
            kinds = {"object", "distractor", "obstacle", "stack_base", "bin", "robot"}
            points: list[ERPoint] = []
            for e in fgt.entities:
                if e.visible and e.kind in kinds:
                    cy, cx = center(e.mask, width, height)
                    points.append(ERPoint(y=cy, x=cx, label="item"))
            return ERPointList(items=tuple(points))
        if pid == "erb-contact-v1":
            cp = reader.contact_pixel(j)
            if cp is None or not cp.in_image:
                return ERPointList(items=())
            return ERPointList(items=(ERPoint(y=round(cp.y), x=round(cp.x), label="touch"),))
        if pid == "erb-boxes-v1":
            boxes: list[ERBox] = []
            for tb in fgt.truth_boxes():
                y0, x0 = norm(tb.box.u0, tb.box.v0, width, height)
                y1, x1 = norm(tb.box.u1, tb.box.v1, width, height)
                boxes.append(ERBox(y=y0, x=x0, y2=y1, x2=x1, label=str(tb.family)))
            return ERBoxList(items=tuple(boxes))
        if pid == "erb-count-v1":
            return ERCount(count=fgt.counts().total)
        if pid == "erb-traj-v1":
            target = fgt.target
            if target is None:
                raise BenchError("the mock oracle found no target for a trajectory request")
            y0, x0 = center(target.mask, width, height)
            region = fgt.region_mask()
            y1, x1 = (
                center(region, width, height)
                if region is not None and bool(region.any())
                else norm(width / 2, height / 2, width, height)
            )
            return ERTrajectory(
                steps=(
                    ERTrajectoryStep(step=0, y=y0, x=x0, action="grasp"),
                    ERTrajectoryStep(step=1, y=y1, x=x1, action="place"),
                )
            )
        raise BenchError(f"the mock oracle has no answer for prompt {pid!r}")

    return oracle


# --------------------------------------------------------------------------- planning only
class _RequestPlanner:
    """Stands in for the paid reasoner while requests are only PLANNED (batch estimates, ``batch
    collect``): it has the identity and the request builder of the provider and never asks.

    A paid run builds its real reasoner only after the user's confirmation (CLAUDE.md 2.2): the
    batch path needs the request builder before that, and this class is all it gets.
    """

    def __init__(self, info: ProviderInfo) -> None:
        self._info = info

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def build_request(self, request: ERRequest, schema: type[BaseModel]) -> Any:
        from robosearch.providers.gemini_robotics import build_request

        return build_request(request, schema, model=self._info.model)

    def reason_json(self, *args: object, **kwargs: object) -> Any:
        del args, kwargs
        raise RuntimeError("a planning-only reasoner never asks")

    def close(self) -> None:
        return None


class SpendLimitReached(RuntimeError):
    """The spend since the start of a run reached ``--max-usd``; the run is resumable."""


class _Budget:
    """Ledger delta since the start of a run (``probe`` is the guard's ``spent_usd``)."""

    def __init__(self, probe: Callable[[], float], limit_usd: float) -> None:
        self._probe = probe
        self._limit = limit_usd
        self._base = probe()

    def spent(self) -> float:
        return self._probe() - self._base

    def check(self) -> None:
        if self.spent() >= self._limit:
            raise SpendLimitReached(f"max_usd ${self._limit:.4f} reached")


class _BudgetedReasoner:
    """An :class:`EmbodiedReasoner` that checks the budget before every request (the audit runner
    has no spend probe of its own); every other attribute is the inner reasoner's."""

    def __init__(self, inner: Any, budget: _Budget) -> None:
        self._inner = inner
        self._budget = budget

    @property
    def info(self) -> ProviderInfo:
        return cast("ProviderInfo", self._inner.info)

    def reason_json(
        self,
        request: ERRequest,
        schema: type[BaseModel],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> Any:
        self._budget.check()
        return self._inner.reason_json(
            request, schema, max_retries=max_retries, timeout_sec=timeout_sec
        )

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._inner, name)  # AttributeError for what the inner reasoner lacks
        if name != "reason_json_detailed":
            return target

        def checked(*args: Any, **kwargs: Any) -> Any:
            self._budget.check()
            return target(*args, **kwargs)

        return checked


class _BudgetedJudge:
    """A :class:`Judge` that checks the budget before every request."""

    def __init__(self, inner: Judge, budget: _Budget) -> None:
        self._inner = inner
        self._budget = budget

    @property
    def info(self) -> ProviderInfo:
        return self._inner.info

    def judge(self, request: Any, *, timeout_sec: float | None = None) -> Any:
        self._budget.check()
        return self._inner.judge(request, timeout_sec=timeout_sec)

    def close(self) -> None:
        closer = getattr(self._inner, "close", None)
        if callable(closer):
            closer()


# --------------------------------------------------------------------------- er bench run
def _check_max_usd(max_usd: float | None) -> None:
    """``--max-usd`` must be a finite number above 0: ``nan`` and ``inf`` would never trip a cap."""
    if max_usd is not None and (not math.isfinite(max_usd) or max_usd <= 0):
        raise _usage("--max-usd must be a finite number > 0")


def _confirmation(
    *, needed: bool, estimate_usd: float, calls: int, confirm: float | None, what: str
) -> None:
    """Refuse (exit 4) above $1 or 1,000 calls unless ``--confirm-estimate`` equals the estimate."""
    if not needed:
        return
    if confirm is not None and round(confirm, 4) == round(estimate_usd, 4):
        typer.echo(f"  estimate ${estimate_usd:.4f} confirmed by --confirm-estimate")
        return
    raise _stop(
        EXIT_NEEDS_CONFIRMATION,
        f"{what}: estimate ${estimate_usd:.4f} for {calls} call(s) is above $1 or 1,000 calls; "
        "the user must approve it first. Nothing was sent. After the approval run again with "
        f"--confirm-estimate {estimate_usd:.4f}",
    )


def _print_run_report(report: Any) -> None:
    typer.echo(
        f"run [{report.spec_name}] partition {report.partition_id}: {report.n_episodes} episode(s)"
        f": {report.n_episodes_finished} finished, {report.n_episodes_done_before} done before, "
        f"skipped {dict(report.skipped) or 'none'}"
    )
    typer.echo(
        f"  calls {report.n_called} (ok {report.n_ok}, failed {report.n_failed}), "
        f"already recorded {report.n_already_recorded}"
        + (
            f"; counterfactual pairs {report.n_cf_done}/{report.n_cf_pairs}"
            + (f", skipped {dict(report.n_cf_skipped)}" if report.n_cf_skipped else "")
            if report.n_cf_pairs
            else ""
        )
    )
    if report.n_failed:
        typer.echo("  failed items are recorded with their class; --retry-failed asks them again")
    if report.stopped:
        typer.echo(f"  STOPPED: {report.stopped}; run the same command again to resume")


def _run_dir_path(prep: _Prepared, run_id: str | None, *, mock: bool) -> Path:
    """``data/runs/er-bench-<run id>``; nothing is created until a run is going to happen."""
    from robosearch.pipeline.er_bench import run_dir_for

    default = f"{prep.config.corpus.run_id}-{prep.spec.name}" + ("-mock" if mock else "")
    name = _checked_name(run_id if run_id is not None else default, "run id")
    return run_dir_for(prep.settings.runs_dir, name)


def _make_runner(
    prep: _Prepared,
    reasoner: EmbodiedReasoner,
    *,
    source: BenchEpisodeSource,
    t0: T0FrameSource,
    spend_probe: Callable[[], float] | None,
) -> Any:
    from robosearch.pipeline.er_bench import BenchRunner, decoder_info

    return BenchRunner(
        prep.lake,
        reasoner,
        source,
        prep.prompts,
        prep.config,
        t0_source=t0,
        spend_probe=spend_probe,
        decoder_info=decoder_info(),
    )


def _run_mock(prep: _Prepared, *, run_id: str | None, retry_failed: bool, blind: bool) -> None:
    from robosearch.pipeline._er.config import load_gt_config
    from robosearch.pipeline.er_bench import RunDir
    from robosearch.providers.mock_er import MockEmbodiedReasoner

    tracker = _EpisodeTracker()
    oracle = (
        None
        if blind
        else _build_oracle(prep.lake, prep.prompts, load_gt_config(), prep.pairs, tracker)
    )
    reasoner = MockEmbodiedReasoner(oracle, task=BENCH_TASK)
    runner = _make_runner(
        prep,
        reasoner,
        source=_TrackedSource(prep.source, tracker),
        t0=_TrackedT0(prep.t0, tracker),
        spend_probe=None,
    )
    typer.echo(_header(prep))
    typer.echo(
        f"mock run [{prep.spec.name}] with "
        + ("blind hash-seeded answers" if blind else "the ground-truth oracle")
        + " (no key, no ledger, no network)"
    )
    report = runner.run(
        prep.spec,
        run_dir=RunDir(_run_dir_path(prep, run_id, mock=True)),
        sample=prep.sample,
        pairs=prep.pairs,
        retry_failed=retry_failed,
    )
    _print_run_report(report)
    typer.echo(f"partition: {report.partition_id}")
    if report.stopped:
        raise typer.Exit(EXIT_INCOMPLETE)


def _paid_row(
    settings: Settings, task: str = BENCH_TASK
) -> tuple[ProvidersConfig, ProviderTaskConfig]:
    """Allow check, then the task row check (the paid order's first two steps)."""
    from robosearch.settings import Tier

    try:
        settings.require_api_allowed(task)
    except ApiNotAllowedError as exc:
        raise _refused(str(exc)) from exc
    providers = _load_providers(settings)
    row: ProviderTaskConfig | None = getattr(providers, task)
    if row is None:
        raise _refused(f"{task} row is not enabled in configs/providers.yaml (P7-03c)")
    if row.tier is not Tier.API or not row.model:
        raise _refused(f"the {task} row has tier {row.tier.value!r}; a paid run needs tier api")
    return providers, row


def _run_paid(
    prep: _Prepared,
    *,
    providers: ProvidersConfig,
    row: ProviderTaskConfig,
    prices: Path | None,
    batch: bool,
    interactive_fallback: bool,
    max_usd: float | None,
    max_polls: int | None,
    confirm_estimate: float | None,
    retry_failed: bool,
    run_id: str | None,
) -> None:
    from robosearch.pipeline.er_bench import RunDir

    guard = _make_guard(prep.settings, providers, prices)
    model = row.model or ""
    info = _api_info(model)
    summary = _dry_run_of(prep, info, _guard_lookup(guard), retry_failed=retry_failed)
    typer.echo(_header(prep))
    typer.echo(summary.render())
    if summary.exit_code:
        raise _stop(
            summary.exit_code,
            f"no price entry for {_PROVIDER}/{model} in the price file: nothing was sent",
        )
    if summary.n_to_call == 0 and not batch:
        typer.echo("  nothing to ask: every request is already in the lake")
        return
    run_dir_path = _run_dir_path(prep, run_id, mock=False)

    def sink(name: str, payload: Mapping[str, object]) -> None:
        RunDir(run_dir_path).append_event({"event": name, **cast("Mapping[str, Any]", payload)})

    if batch:
        _run_batch(
            prep,
            guard=guard,
            row=row,
            summary=summary,
            run_dir_path=run_dir_path,
            sink=sink,
            interactive_fallback=interactive_fallback,
            max_usd=max_usd,
            max_polls=max_polls,
            confirm_estimate=confirm_estimate,
            retry_failed=retry_failed,
        )
        return
    estimate = summary.cost_expected_usd or 0.0
    _confirmation(
        needed=summary.requires_user_confirmation,
        estimate_usd=estimate,
        calls=summary.n_to_call,
        confirm=confirm_estimate,
        what="interactive run",
    )
    limit = max_usd if max_usd is not None else _SAFETY_FACTOR * estimate
    typer.echo(f"  spend limit --max-usd ${limit:.4f}")
    reasoner = _make_reasoner(prep.settings, row, guard)
    try:
        runner = _make_runner(
            prep, reasoner, source=prep.source, t0=prep.t0, spend_probe=guard.spent_usd
        )
        before = guard.spent_usd()
        report = runner.run(
            prep.spec,
            run_dir=RunDir(run_dir_path),
            sample=prep.sample,
            pairs=prep.pairs,
            retry_failed=retry_failed,
            max_usd=limit,
        )
        _print_run_report(report)
        typer.echo(f"  spent this run: ${guard.spent_usd() - before:.4f} (ledger)")
    finally:
        reasoner.close()
    if report.stopped:
        raise typer.Exit(EXIT_INCOMPLETE)


def _run_batch(
    prep: _Prepared,
    *,
    guard: ApiGuard,
    row: ProviderTaskConfig,
    summary: DryRunSummary,
    run_dir_path: Path,
    sink: Callable[[str, Mapping[str, object]], None],
    interactive_fallback: bool,
    max_usd: float | None,
    max_polls: int | None,
    confirm_estimate: float | None,
    retry_failed: bool,
) -> None:
    from robosearch.pipeline.er_bench import RunDir, submit_batch

    # Planning needs the request builder, not the paid reasoner: that one is built only after the
    # user's confirmation, for the interactive pass over the imported (cached) answers.
    planner = cast("EmbodiedReasoner", _RequestPlanner(_api_info(row.model or "")))
    batch = _make_batch(prep.settings, row, guard, sink)
    runner = _make_runner(prep, planner, source=prep.source, t0=prep.t0, spend_probe=None)
    outcome = submit_batch(
        runner, prep.spec, batch, pairs=prep.pairs, dry_run_only=True, retry_failed=retry_failed
    )
    estimate = outcome.dry_run
    if interactive_fallback and max_usd is None:  # bench_run checks it; a direct caller too
        raise _usage("--interactive-fallback needs an explicit --max-usd (its spend cap)")
    if estimate is not None:
        typer.echo("  " + estimate.summary())
        figure, calls, needed = _batch_confirmation_figure(
            estimate, summary, interactive_fallback=interactive_fallback, max_usd=max_usd
        )
        _confirmation(
            needed=needed,
            estimate_usd=figure,
            calls=calls,
            confirm=confirm_estimate,
            what="batch + interactive fallback" if interactive_fallback else "batch",
        )
        if max_usd is not None and estimate.estimated_cost_usd > max_usd:
            raise _stop(
                EXIT_NEEDS_CONFIRMATION,
                f"batch estimate ${estimate.estimated_cost_usd:.4f} is above --max-usd "
                f"${max_usd:.4f}: nothing was submitted",
            )
    pending_ok = estimate is None or estimate.requests > 0
    if pending_ok and outcome.n_items > 0:
        sink(
            BATCH_CONTEXT_EVENT,
            {
                "kind": "bench",
                "index_name": prep.config.corpus.run_id,
                "spec": prep.spec.name,
                "retry_failed": retry_failed,
            },
        )
        submitted = submit_batch(
            runner,
            prep.spec,
            batch,
            pairs=prep.pairs,
            dry_run_only=False,
            max_polls=max_polls,
            retry_failed=retry_failed,
        )
        report = submitted.report
        if report is not None:
            _print_batch_report(report)
            if report.pending is not None:
                typer.echo(
                    f"  job {report.pending.job} is still running; `er batch status` lists it. "
                    "Import it with `er batch collect --job <id>` once it has finished, then run "
                    "the same command again"
                )
                raise typer.Exit(EXIT_INCOMPLETE)
            if report.requeue and not interactive_fallback:
                typer.echo(
                    f"  {len(report.requeue)} request(s) were not answered; they are asked "
                    "interactively (paid, standard price) only with --interactive-fallback"
                )
                raise typer.Exit(EXIT_INCOMPLETE)
    # The records are written by an interactive pass; after a clean import it is all cache hits.
    left = _uncached_left(runner, prep, batch, retry_failed)
    if left > 0 and not interactive_fallback:
        typer.echo(f"  {left} request(s) are not cached: use --interactive-fallback")
        raise typer.Exit(EXIT_INCOMPLETE)
    # Without --interactive-fallback this pass is cache hits only ($0), as in judge and audit: the
    # user confirmed the (cheaper) batch estimate, never the interactive price. With the flag the
    # explicit --max-usd caps what the fallback may spend (it is part of the confirmed figure).
    limit = max_usd if interactive_fallback and max_usd is not None else _CACHE_HIT_LIMIT_USD
    reasoner = _make_reasoner(prep.settings, row, guard)
    try:
        runner = _make_runner(
            prep, reasoner, source=prep.source, t0=prep.t0, spend_probe=guard.spent_usd
        )
        run = runner.run(
            prep.spec,
            run_dir=RunDir(run_dir_path),
            sample=prep.sample,
            pairs=prep.pairs,
            retry_failed=retry_failed,
            max_usd=limit,
        )
        _print_run_report(run)
        if run.stopped:
            raise typer.Exit(EXIT_INCOMPLETE)
    finally:
        reasoner.close()


def _batch_confirmation_figure(
    estimate: Any,
    summary: DryRunSummary,
    *,
    interactive_fallback: bool,
    max_usd: float | None,
) -> tuple[float, int, bool]:
    """``(figure, calls, needed)`` the batch confirmation checks, and prints the fallback part.

    Without ``--interactive-fallback`` it is the batch estimate. With it the figure also holds the
    worst case of the fallback: the interactive estimate, capped by ``--max-usd`` (the cap of that
    pass), so the user approves everything the command may spend.
    """
    from robosearch.providers.api_guard import CONFIRM_CALLS, CONFIRM_COST_USD

    batch_usd = float(estimate.estimated_cost_usd)
    if not interactive_fallback:
        return batch_usd, int(estimate.requests), bool(estimate.requires_user_confirmation)
    assert max_usd is not None
    fallback_usd = min(summary.cost_expected_usd or 0.0, max_usd)
    figure = batch_usd + fallback_usd
    calls = int(estimate.requests) + summary.n_to_call
    typer.echo(
        f"  interactive fallback (standard price, at most --max-usd ${max_usd:.4f}): up to "
        f"${fallback_usd:.4f} for requests the batch leaves unanswered"
    )
    typer.echo(
        f"  confirm value: --confirm-estimate {figure:.4f} (batch ${batch_usd:.4f} + fallback "
        f"${fallback_usd:.4f})"
    )
    needed = (
        bool(estimate.requires_user_confirmation)
        or figure > CONFIRM_COST_USD
        or calls > CONFIRM_CALLS
    )
    return figure, calls, needed


def _print_batch_report(report: Any) -> None:
    """One line per imported job of a ``BatchRunReport``."""
    for imp in report.imports:
        typer.echo(
            f"  job {imp.job}: {len(imp.answered)} answered, charged "
            f"${imp.charged_usd:.4f}, requeue {len(imp.requeue)}, "
            f"settled {imp.settled or imp.already_settled}"
        )


def _uncached_left(runner: Any, prep: _Prepared, batch: BatchLike, retry_failed: bool) -> int:
    """Pending requests that are not in the response cache (a clean batch import leaves none)."""
    from robosearch.pipeline.er_bench import collect_batch_items

    items = collect_batch_items(runner, prep.spec, pairs=prep.pairs, retry_failed=retry_failed)
    if not items:
        return 0
    return batch.estimate(items).requests


@bench_app.command("run")
@_guarded
def bench_run(
    index_name: Annotated[
        str, typer.Option("--index-name", help="The corpus (index) name, e.g. bench-diverse.")
    ] = "",
    pilot: Annotated[bool, typer.Option("--pilot", help="The 8-episode pilot.")] = False,
    ablation: Annotated[
        str | None, typer.Option("--ablation", help="An ablation of bench.yaml.")
    ] = None,
    batch: Annotated[
        bool, typer.Option("--batch", help="Submit as a Gemini batch job (half price, up to 48 h).")
    ] = False,
    mock: Annotated[
        bool,
        typer.Option(
            "--mock", help="The ER mock with the ground-truth oracle: no key, no ledger, no API."
        ),
    ] = False,
    mock_blind: Annotated[
        bool, typer.Option("--mock-blind", help="With --mock: hash-seeded answers, no oracle.")
    ] = False,
    max_usd: Annotated[
        float | None,
        typer.Option(
            "--max-usd",
            help="Stop before a request once this much was spent in the run (default: 1.25 x the "
            "estimate).",
        ),
    ] = None,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Ask failed items of the partition again.")
    ] = False,
    interactive_fallback: Annotated[
        bool,
        typer.Option(
            "--interactive-fallback",
            help="With --batch: ask unanswered requests interactively (paid, standard price); "
            "needs an explicit --max-usd, which caps that pass.",
        ),
    ] = False,
    max_polls: Annotated[
        int | None,
        typer.Option("--max-polls", min=1, help="With --batch: stop polling after N reads."),
    ] = None,
    confirm_estimate: Annotated[
        float | None,
        typer.Option(
            "--confirm-estimate",
            help="The user's approval of an estimate above $1 or 1,000 calls: the printed "
            "estimate in USD. Only the orchestrator passes it, after asking the user.",
        ),
    ] = None,
    run_id: Annotated[
        str | None, typer.Option("--run-id", help="Run directory id (default: <index>-<spec>).")
    ] = None,
    bench_config: Annotated[
        Path | None, typer.Option("--bench-config", help="bench.yaml (default: the repository's).")
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    allow_api: Annotated[
        bool, typer.Option("--allow-api", help="Opt in to the paid API tier for this command.")
    ] = False,
) -> None:
    """Run ER-Sim-Bench against the lake and store every answer as a lake record.

    A paid run needs --allow-api (or ROBOSEARCH_ALLOW_API=1) and an enabled er_bench row in
    configs/providers.yaml, prints the dry run FIRST, and refuses above $1 or 1,000 calls unless
    --confirm-estimate equals the printed estimate. It resumes: finished items are never asked
    twice. --mock needs none of that and prints the partition id for `er bench report`.

    --ablation local_baseline runs the local er_baseline reasoner (its row of
    configs/providers.yaml): no API, no allow flag, no price, no ledger. It loads model weights:
    run it as `uv run python scripts/heavy_lock.py -- uv run robosearch er bench run ...`.

    \b
    Exit codes:
      0  finished (failed items, if any, are recorded and counted)
      1  error
      2  usage error
      3  no price entry: nothing was sent
      4  estimate above $1 or 1,000 calls, no matching --confirm-estimate
         (or a batch estimate above --max-usd): nothing was sent
      5  refused: api tier not allowed, or the er_bench (er_baseline) row is not enabled
      6  incomplete (--max-usd reached, batch pending or unanswered): rerun
    """
    if not index_name:
        raise _usage("--index-name is required")
    if mock and batch:
        raise _usage("--mock and --batch are exclusive")
    if mock_blind and not mock:
        raise _usage("--mock-blind needs --mock")
    _check_max_usd(max_usd)
    if interactive_fallback and not batch:
        raise _usage("--interactive-fallback needs --batch")
    if interactive_fallback and max_usd is None:
        raise _usage(
            "--interactive-fallback needs an explicit --max-usd: the standard-price spend cap "
            "of the fallback pass (the confirmation figure includes it)"
        )
    local = ablation == "local_baseline" and not mock
    if local:
        for flag, given in (
            ("--batch", batch),
            ("--max-usd", max_usd is not None),
            ("--max-polls", max_polls is not None),
            ("--confirm-estimate", confirm_estimate is not None),
        ):
            if given:
                raise _usage(f"the local baseline is free and never batched: {flag} does not apply")
    with _allow_scope(allow_api and not mock and not local) as settings:
        if mock:
            prep = _prepare(
                settings,
                index_name=index_name,
                bench_config=bench_config,
                pilot=pilot,
                ablation=ablation,
                paid=False,
            )
            _run_mock(prep, run_id=run_id, retry_failed=retry_failed, blind=mock_blind)
            return
        if local:
            row = _baseline_row(_load_providers(settings))
            prep = _prepare(
                settings,
                index_name=index_name,
                bench_config=bench_config,
                pilot=pilot,
                ablation=ablation,
                paid=False,
                local=True,
            )
            _run_local(prep, row, run_id=run_id, retry_failed=retry_failed)
            return
        providers, row = _paid_row(settings)
        prep = _prepare(
            settings,
            index_name=index_name,
            bench_config=bench_config,
            pilot=pilot,
            ablation=ablation,
            paid=True,
        )
        _run_paid(
            prep,
            providers=providers,
            row=row,
            prices=prices,
            batch=batch,
            interactive_fallback=interactive_fallback,
            max_usd=max_usd,
            max_polls=max_polls,
            confirm_estimate=confirm_estimate,
            retry_failed=retry_failed,
            run_id=run_id,
        )


def _run_local(
    prep: _Prepared, row: ProviderTaskConfig, *, run_id: str | None, retry_failed: bool
) -> None:
    """The local ``er_baseline`` run: the same request list, a local reasoner, no guard at all."""
    from robosearch.pipeline.er_bench import RunDir

    typer.echo(
        "note: the local baseline loads model weights: wrap it in "
        "`uv run python scripts/heavy_lock.py -- ...` (the machine-wide heavy-job lock)",
        err=True,
    )
    reasoner = _make_local_baseline(row)
    try:
        info = reasoner.info
        typer.echo(_header(prep))
        typer.echo(
            f"local run [{prep.spec.name}] with {info.provider}/{info.model} "
            f"(tier {info.tier.value}; no key, no ledger, no network, no price)"
        )
        runner = _make_runner(prep, reasoner, source=prep.source, t0=prep.t0, spend_probe=None)
        report = runner.run(
            prep.spec,
            run_dir=RunDir(_run_dir_path(prep, run_id, mock=False)),
            sample=prep.sample,
            pairs=prep.pairs,
            retry_failed=retry_failed,
        )
        _print_run_report(report)
        typer.echo(f"partition: {report.partition_id}")
    finally:
        reasoner.close()


# --------------------------------------------------------------------------- er bench report
def _find_run_dir(runs_dir: Path, partition_id: str, run_id: str | None) -> Path | None:
    """The run directory that wrote ``partition_id`` (``run_id`` names it; else the first plan)."""
    from robosearch.pipeline.er_bench import run_dir_for

    if run_id is not None:
        return run_dir_for(runs_dir, _checked_name(run_id, "run id"))
    if not runs_dir.is_dir():
        return None
    for plan in sorted(runs_dir.glob("er-bench-*/plan-*.json")):
        try:
            doc = json.loads(plan.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            isinstance(doc, dict)
            and cast("dict[str, Any]", doc).get("partition_id") == partition_id
        ):
            return plan.parent
    return None


def _load_trust_policy(path: Path | None) -> Any:
    """The trust policy of ``--trust-policy`` or of the repository, ``None`` when that file is
    absent (an absent default file means no policy; an invalid file is an error, never ignored)."""
    import yaml

    from robosearch.pipeline.er_bench import DEFAULT_BENCH_CONFIG_PATH
    from robosearch.schemas.er import TrustPolicy

    target = DEFAULT_BENCH_CONFIG_PATH.with_name("trust_policy.yaml") if path is None else path
    if not target.is_file():
        if path is not None:
            raise _usage(f"--trust-policy {path.name!r} does not exist")
        return None
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
        if not isinstance(raw, dict):
            raise ValueError("expected a mapping at the top level")
        return TrustPolicy.model_validate(cast("Mapping[str, object]", raw))
    except (OSError, ValueError, yaml.YAMLError) as exc:  # ValueError: pydantic ValidationError
        raise _stop(EXIT_ERROR, f"trust policy {target.name}: {type(exc).__name__}: {exc}") from exc


def _strata_reader(lake: LakePaths, config: BenchConfig) -> Any:
    from robosearch.pipeline.er_bench import catalog_strata_reader

    return catalog_strata_reader(lake, config)


@bench_app.command("report")
@_guarded
def bench_report(
    partition: Annotated[
        str, typer.Option("--partition", help="Partition id <model-slug>__<prompt>__<hash8>.")
    ] = "",
    index_name: Annotated[
        str | None,
        typer.Option("--index-name", help="Corpus of the catalog strata (default: bench.yaml)."),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Run directory with cf_truth.json (default: auto-detect)."),
    ] = None,
    bench_config: Annotated[
        Path | None, typer.Option("--bench-config", help="bench.yaml (default: the repository's).")
    ] = None,
    write: Annotated[
        bool, typer.Option("--write/--no-write", help="Write report.json and report.md.")
    ] = True,
    trust_policy: Annotated[
        Path | None,
        typer.Option(
            "--trust-policy",
            help="Trust policy file (default: configs/pipeline/er/trust_policy.yaml, if present).",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Score the lake records of one partition and build the report. Offline and deterministic.

    Reads lake records, the lake's ground truth and the run directory's counterfactual truth only;
    it never builds a provider, a guard or a client, and the same records give the same bytes. It
    prints the sha256 of report.json (the digest of G7-3) and writes the files under
    data/reports/p7/er-bench/<partition>/ (an existing report with another digest is refused).
    When configs/pipeline/er/trust_policy.yaml exists it is loaded (TrustPolicy; an invalid file
    is an error) and the report lists every grant that the measurement does not support; without
    the file the report carries no policy.

    \b
    Exit codes:
      0  report built
      1  error (no records, mixed partitions, another report digest, invalid trust policy, ...)
      2  usage error (malformed partition id, a --trust-policy file that does not exist)
    """
    from robosearch.pipeline._er.report import (
        ReportError,
        generate_report,
        report_directory,
        write_report,
    )
    from robosearch.pipeline.er_bench import (
        DEFAULT_BENCH_CONFIG_PATH,
        RunDir,
        load_bench_config,
        load_cf_truth,
    )
    from robosearch.schemas.er import parse_partition_id

    if not partition:
        raise _usage("--partition is required")
    try:
        parse_partition_id(partition)
    except ValueError as exc:
        raise _usage(str(exc)) from exc
    settings = get_settings()
    policy = _load_trust_policy(trust_policy)
    lake = _open_lake(settings)
    config = load_bench_config(DEFAULT_BENCH_CONFIG_PATH if bench_config is None else bench_config)
    if index_name is not None:
        name = _checked_name(index_name, "index name")
        config = config.model_copy(
            update={"corpus": config.corpus.model_copy(update={"run_id": name})}
        )
    run_dir = _find_run_dir(settings.runs_dir, partition, run_id)
    cf_truth: Any = None
    sample_ids: list[str] | None = None
    if run_dir is not None:
        if (run_dir / "cf_truth.json").is_file():
            cf_truth = load_cf_truth(run_dir)
        sample_doc = RunDir(run_dir).read_json("sample.json") if run_dir.is_dir() else None
        if isinstance(sample_doc, dict):
            ids = cast("dict[str, Any]", sample_doc).get("episode_ids")
            if isinstance(ids, list):
                sample_ids = [str(i) for i in cast("list[Any]", ids)]
    try:
        report = generate_report(
            lake,
            partition,
            strata_reader=_strata_reader(lake, config),
            sample_ids=sample_ids,
            cf_truth=cf_truth,
            trust_policy=policy,
        )
    except ReportError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    files: dict[str, str] = {}
    if write:
        directory = report_directory(settings.reports_dir, partition)
        try:
            write_report(report, directory)
        except ReportError as exc:
            raise _stop(EXIT_ERROR, str(exc)) from exc
        files = {
            "json": f"p7/er-bench/{partition}/report.json",
            "markdown": f"p7/er-bench/{partition}/report.md",
        }
    warnings = cast("list[str]", report.data.get("warnings", []))
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "partition_id": partition,
                    "digest": report.digest,
                    "n_warnings": len(warnings),
                    "files": files,
                    "counterfactual_truth": cf_truth is not None,
                    "trust_policy": policy is not None,
                },
                sort_keys=True,
            )
        )
        return
    typer.echo(f"partition: {partition}")
    typer.echo(f"report digest: {report.digest}")
    if files:
        typer.echo(f"written: data/reports/{files['json']} and report.md")
    typer.echo(
        "trust policy: "
        + ("none (no trust_policy.yaml)" if policy is None else f"version {policy.version}")
    )
    if cf_truth is None:
        typer.echo("note: no counterfactual truth found (no run directory of this partition)")
    if sample_ids is None:
        typer.echo("note: no sample.json found: the report cannot separate the sample from hosts")
    for line in warnings:
        typer.echo(f"warning: {line}")


# --------------------------------------------------------------------------- er batch status
_BATCH_TASKS: Final[tuple[str, ...]] = (BENCH_TASK, JUDGE_TASK, AUDIT_TASK)
"""The tasks whose runs submit batch jobs (run directories er-bench-, er-judge-, er-audit-)."""


def _manifest_events(manifest: Path) -> list[dict[str, Any]]:
    """The events of one run manifest (a torn or foreign line is skipped)."""
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(cast("dict[str, Any]", event))
    return events


def _manifest_jobs(runs_dir: Path) -> list[dict[str, Any]]:
    """Batch jobs named in the run manifests (``batch_job_created`` and its closing events)."""
    jobs: dict[tuple[str, str], dict[str, Any]] = {}
    if not runs_dir.is_dir():
        return []
    for manifest in sorted(runs_dir.glob("er-*/manifest.jsonl")):
        for ev in _manifest_events(manifest):
            name, rid = ev.get("event"), ev.get("rid")
            if not isinstance(name, str) or not isinstance(rid, str):
                continue
            key = (manifest.parent.name, rid)
            if name == "batch_job_created":
                jobs[key] = {
                    "run": manifest.parent.name,
                    "rid": rid,
                    "job": ev.get("job"),
                    "requests": ev.get("requests"),
                    "state": "created",
                }
            elif name in {"batch_settled", "batch_released"} and key in jobs:
                jobs[key]["state"] = "settled" if name == "batch_settled" else "released"
    return list(jobs.values())


@batch_app.command("status")
@_guarded
def batch_status(
    allow_api: Annotated[
        bool,
        typer.Option(
            "--allow-api",
            help="Also read the state of every bound job from the service (network).",
        ),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the status as JSON.")] = False,
) -> None:
    """List batch reservations (ledger) and batch jobs (run manifests). No network by default.

    Without --allow-api nothing but local files is read: the ledger's unsettled batch reservations
    (an UNBOUND one lost its job id: recover it from the manifest; a reservation_expired_unsettled
    one may still be billed: ask the user) and the jobs named in the run manifests
    (data/runs/er-bench-*/manifest.jsonl).
    With --allow-api the state of each bound job is read from the service.

    \b
    Exit codes:
      0  listed, nothing to resolve
      1  error, or a reservation to resolve (unbound, expired, unreadable)
      5  --allow-api without an enabled er_bench row
    """
    from robosearch.providers.gemini_batch import BatchStatus

    with _allow_scope(allow_api) as settings:
        providers = _load_providers(settings)
        guard = _make_guard(settings, providers, None)
        status = BatchStatus(reservations=tuple(guard.list_batch_reservations()))
        if allow_api:
            row = providers.er_bench
            if row is None:
                raise _refused(ROW_NOT_ENABLED)
            from robosearch.providers.gemini_batch import build_batch_runner

            status = build_batch_runner(BENCH_TASK, row, guard, settings).status(refresh=True)
        manifest = _manifest_jobs(settings.runs_dir)
        spent, in_flight = guard.spent_usd(), guard.in_flight_usd()
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "reservations": [
                        dataclasses.asdict(r) | {"flag": r.flag} for r in status.reservations
                    ],
                    "jobs": [dataclasses.asdict(j) for j in status.jobs],
                    "manifest_jobs": manifest,
                    "spent_usd": spent,
                    "in_flight_usd": in_flight,
                    "has_problems": status.has_problems,
                },
                sort_keys=True,
            )
        )
    else:
        typer.echo(status.summary())
        typer.echo(
            f"jobs in run manifests: {len(manifest)}"
            + "".join(
                f"\n  {j['run']}: rid {j['rid']} job {j['job']} ({j['requests']} request(s)) "
                f"{j['state']}"
                for j in manifest
            )
        )
        typer.echo(f"ledger: spent ${spent:.4f}, reserved in flight ${in_flight:.4f}")
    if status.has_problems:
        raise typer.Exit(EXIT_ERROR)


# --------------------------------------------------------------------------- er batch collect
@dataclass(frozen=True, slots=True)
class _ManifestBatch:
    """What the run manifest of a run knows about one of its jobs."""

    run: str
    rid: str
    job: str | None
    keys_sha256: str | None
    context: Mapping[str, Any] | None


def _manifest_batch(runs_dir: Path, *, rid: str | None, job: str | None) -> _ManifestBatch | None:
    """The ``batch_job_created`` event of a job (by rid or job id) with the ``batch_context`` event
    that the same run wrote before it."""
    if not runs_dir.is_dir():
        return None
    for manifest in sorted(runs_dir.glob("er-*/manifest.jsonl")):
        context: Mapping[str, Any] | None = None
        for ev in _manifest_events(manifest):
            name = ev.get("event")
            if name == BATCH_CONTEXT_EVENT:
                context = ev
            elif name == "batch_job_created" and (
                (rid is not None and ev.get("rid") == rid)
                or (job is not None and ev.get("job") == job)
            ):
                found_job, keys = ev.get("job"), ev.get("keys_sha256")
                return _ManifestBatch(
                    run=manifest.parent.name,
                    rid=str(ev.get("rid")),
                    job=found_job if isinstance(found_job, str) else None,
                    keys_sha256=keys if isinstance(keys, str) else None,
                    context=context,
                )
    return None


def _batch_row(providers: ProvidersConfig, task: str) -> ProviderTaskConfig:
    """The api row of a batch task; refused (5) when it is not enabled."""
    from robosearch.settings import Tier

    row: ProviderTaskConfig | None = (
        getattr(providers, task, None) if task in _BATCH_TASKS else None
    )
    if row is None:
        raise _refused(f"{task} row is not enabled in configs/providers.yaml (P7-03c)")
    if row.tier is not Tier.API or not row.model:
        raise _refused(f"the {task} row has tier {row.tier.value!r}; a batch needs tier api")
    return row


def _manifest_sink(
    runs_dir: Path, run: str | None
) -> Callable[[str, Mapping[str, object]], None] | None:
    """Events of ``batch collect`` / ``batch release`` go to the manifest of the job's own run."""
    if run is None:
        return None
    from robosearch.pipeline.er_bench import RunDir

    run_dir = runs_dir / run

    def sink(name: str, payload: Mapping[str, object]) -> None:
        RunDir(run_dir).append_event({"event": name, **cast("Mapping[str, Any]", payload)})

    return sink


def _find_reservation(guard: ApiGuard, ident: str) -> Any:
    """The unsettled batch reservation whose bound job id or rid is ``ident`` (``None``: none)."""
    return guard.find_batch_reservation(job=ident) or guard.find_batch_reservation(rid=ident)


@batch_app.command("collect")
@_guarded
def batch_collect(
    job: Annotated[
        str, typer.Option("--job", help="The job id (batches/...) or the reservation id (rid).")
    ] = "",
    bench_config: Annotated[
        Path | None, typer.Option("--bench-config", help="bench.yaml (default: the repository's).")
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    allow_api: Annotated[
        bool, typer.Option("--allow-api", help="Opt in to the paid API tier for this command.")
    ] = False,
) -> None:
    """Import the answers of a FINISHED batch job into the response cache and settle it.

    Needs --allow-api (the job state is read from the service and the usage is charged to the
    ledger). The items of the job are rebuilt from its run manifest (the batch_context event
    written before the submit) and checked against the job's key digest; a rebuilt set that
    differs is refused before anything is downloaded, charged or settled. A job that is still
    running is NEVER imported or settled (exit 6: run `er batch status`, wait, collect again).
    After a clean import every answer is a $0 cache hit: run the original `er ... run` command
    again to write the lake records (or label partition). An unbound reservation whose job id is
    in the run manifest is bound first.

    \b
    Exit codes:
      0  imported and settled
      1  error (no such reservation, no run manifest or context, a rebuilt set that differs, ...)
      5  refused: api tier not allowed, or the task row is not enabled
      6  job still running (nothing imported), or some requests were left unanswered
    """
    if not job:
        raise _usage("--job is required")
    with _allow_scope(allow_api) as settings:
        try:
            settings.require_api_allowed(BENCH_TASK)  # the flag is task independent
        except ApiNotAllowedError as exc:
            raise _refused(str(exc)) from exc
        providers = _load_providers(settings)
        guard = _make_guard(settings, providers, prices)
        token = _find_reservation(guard, job)
        if token is None:
            raise _stop(
                EXIT_ERROR,
                f"no unsettled batch reservation has the job id or rid {job!r}: it was settled "
                "already (run the original command again: its answers are in the cache) or the "
                "id is wrong",
            )
        task = str(token.task)
        row = _batch_row(providers, task)
        facts = _manifest_batch(settings.runs_dir, rid=token.rid, job=None)
        runner = _make_batch(
            settings,
            row,
            guard,
            _manifest_sink(settings.runs_dir, None if facts is None else facts.run),
            task=task,
        )
        job_id: str | None = token.job
        if job_id is None:
            if facts is None or facts.job is None:
                raise _stop(
                    EXIT_ERROR,
                    f"reservation {token.rid} is not bound to a job and no run manifest names one: "
                    "look the job up in the console and bind it before collecting",
                )
            runner.bind_recovered(token.rid, facts.job)
            job_id = facts.job
            typer.echo(f"  bound reservation {token.rid} to job {job_id} (from the run manifest)")
        if facts is None or facts.context is None:
            raise _stop(
                EXIT_ERROR,
                f"the run manifests hold no batch_context for reservation {token.rid}: the items "
                "of the job cannot be rebuilt (a run of an older version?)",
            )
        items = _rebuild_items(
            settings, providers, row, guard, task, facts.context, bench_config=bench_config
        )
        handle = _resume_handle(runner, items, job_id, facts.keys_sha256)
        if handle is None:
            typer.echo(f"  job {job_id}: nothing left to import (the reservation is settled)")
            return
        from robosearch.providers.gemini_batch import TERMINAL_STATES

        info = runner.wait(handle, max_polls=1)
        if info.state not in TERMINAL_STATES:
            typer.echo(
                f"  job {job_id} is {info.raw_state}: still running; nothing was imported or "
                "settled. Run `er batch status`, wait, and collect again"
            )
            raise typer.Exit(EXIT_INCOMPLETE)
        report = runner.import_job(handle, info)
        typer.echo(
            f"  job {report.job}: {len(report.answered)} answered, charged "
            f"${report.charged_usd:.4f}, requeue {len(report.requeue)}, "
            f"settled {report.settled or report.already_settled}"
        )
        if report.requeue:
            typer.echo(
                f"  {len(report.requeue)} request(s) were not answered; run the original "
                "command again to submit them as a new batch"
            )
            raise typer.Exit(EXIT_INCOMPLETE)
        typer.echo(
            "  every answer is in the response cache: run the original `er ... run` command "
            "again to write the records at $0"
        )


def _resume_handle(
    runner: Any, items: Sequence[BatchItem], job: str, keys_sha256: str | None
) -> Any:
    """The handle of ``job`` among the chunks that ``items`` plan into (a job is one chunk).

    The plan drops the keys that are already cached, exactly as at the submit; each chunk is tried
    against the job's key digest (``BatchRunner.resume`` refuses a different set).
    """
    from robosearch.providers.gemini_batch import BatchImportError
    from robosearch.providers.gemini_robotics import request_cache_key

    chunks = list(runner.plan(items).chunks)
    if not chunks:  # everything is cached already: only the settle is left
        return runner.resume(job, items, expected_keys_sha256=keys_sha256)
    failure: BatchImportError | None = None
    for chunk in chunks:
        wanted = set(chunk.keys)
        part = [it for it in items if request_cache_key(it.request) in wanted]
        try:
            return runner.resume(job, part, expected_keys_sha256=keys_sha256)
        except BatchImportError as exc:
            failure = exc
    assert failure is not None
    raise failure


# --------------------------------------------------------------------------- er batch release
@batch_app.command("release")
@_guarded
def batch_release(
    rid: Annotated[
        str, typer.Option("--rid", help="The reservation id (see `er batch status`).")
    ] = "",
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Release although the job state is not read as failed: ONLY after the user "
            "confirmed that no billable job exists (the job may still be billed otherwise).",
        ),
    ] = False,
    confirm_no_billable_job: Annotated[
        str | None,
        typer.Option(
            "--confirm-no-billable-job",
            help="With --force: type the --rid again. It states that YOU verified that no "
            "billable job exists for the reservation; the tool cannot check it.",
        ),
    ] = None,
    allow_api: Annotated[
        bool,
        typer.Option(
            "--allow-api",
            help="Opt in to reading the job state (network); optional with --force, which then "
            "prints the state it can read first.",
        ),
    ] = False,
) -> None:
    """Release (settle) an unsettled batch reservation through BatchRunner.release.

    Without --force the reservation must be BOUND to a job that the service reports as failed,
    cancelled or expired (the state is read now: needs --allow-api). A running job is billable and
    a succeeded one holds paid answers (use `er batch collect`): both are refused (exit 5), as is
    an UNBOUND reservation (its job may exist after an ambiguous create timeout). --force skips
    the check, so it needs the typed acknowledgement --confirm-no-billable-job RID (equal to
    --rid): settling the budget hold of a RUNNING job lets the run spend past the cap, and the
    responsibility that no billable job exists is yours. With --allow-api --force prints the job
    state first (when it can be read). The orchestrator passes --force only after the user
    confirmed that no billable job exists, never on its own initiative.

    \b
    Exit codes:
      0  released
      1  error (no such unsettled reservation, a service error while reading the job)
      2  usage error (--force without --confirm-no-billable-job equal to --rid)
      5  refused: api tier not allowed (without --force), the task row is not enabled, or the
         reservation may not be released (live or succeeded job, unbound without --force)
    """
    from robosearch.providers.api_guard import BatchReservationError

    if not rid:
        raise _usage("--rid is required")
    if force and confirm_no_billable_job != rid:
        raise _usage(
            "--force needs --confirm-no-billable-job equal to --rid: it states that you verified "
            "that no billable job exists for the reservation (releasing the hold of a running job "
            "lets the run spend past its cap)"
        )
    if confirm_no_billable_job is not None and not force:
        raise _usage("--confirm-no-billable-job only goes with --force")
    with _allow_scope(allow_api) as settings:
        providers = _load_providers(settings)
        guard = _make_guard(settings, providers, None)
        token = guard.find_batch_reservation(rid=rid)
        if token is None:
            raise _stop(
                EXIT_ERROR,
                f"no unsettled batch reservation has the rid {rid!r}: nothing to release (it "
                "was settled already, or the rid is wrong)",
            )
        task = str(token.task)
        if not force:
            try:
                settings.require_api_allowed(task)
            except ApiNotAllowedError as exc:
                raise _refused(str(exc)) from exc
        row = _batch_row(providers, task)
        facts = _manifest_batch(settings.runs_dir, rid=rid, job=None)
        runner = _make_batch(
            settings,
            row,
            guard,
            _manifest_sink(settings.runs_dir, None if facts is None else facts.run),
            task=task,
        )
        if force and allow_api:
            _print_job_state(runner, token)
        try:
            released = runner.release(rid, force=force)
        except (BatchReservationError, ApiNotAllowedError) as exc:
            raise _refused(str(exc)) from exc
    if not released:
        raise _stop(EXIT_ERROR, f"reservation {rid} was not found: nothing was released")
    typer.echo(
        f"released reservation {rid} (task {task})"
        + ("; FORCED: the job, if it exists, may still be billed" if force else "")
    )


def _print_job_state(runner: Any, token: Any) -> None:
    """Print the state of the reservation's job before a forced release (best effort)."""
    if token.job is None:
        typer.echo(f"  reservation {token.rid} is not bound to a job: its state cannot be read")
        return
    try:
        status = runner.status(refresh=True)
        jobs = [j for j in status.jobs if j.rid == token.rid]
    except Exception as exc:  # the release is the user's call even when the read fails
        typer.echo(f"  job {token.job}: state not readable ({type(exc).__name__})")
        return
    if not jobs:
        typer.echo(f"  job {token.job}: state not readable")
    for job in jobs:
        typer.echo(f"  job {job.job}: {job.state or 'state not readable'} (read now)")


# --------------------------------------------------------------------------- shared batch step
def _submit_items(
    batch: Any,
    items: Sequence[BatchItem],
    *,
    sink: Callable[[str, Mapping[str, object]], None],
    context: Mapping[str, object],
    confirm_estimate: float | None,
    max_usd: float | None,
    max_polls: int | None,
    what: str,
) -> None:
    """Estimate, confirm, submit and import a batch of ``items`` (judge and audit).

    Refuses (exit 4) above $1 or 1,000 calls without the matching ``--confirm-estimate``, and above
    ``--max-usd``, BEFORE anything is submitted. The ``batch_context`` event is written before the
    submit so that ``er batch collect`` can rebuild the items. Exit 6 while the job runs, when
    requests were not answered, or when any request is still not cached after the import.
    """
    estimate = batch.estimate(items)
    typer.echo("  " + estimate.summary())
    _confirmation(
        needed=estimate.requires_user_confirmation,
        estimate_usd=estimate.estimated_cost_usd,
        calls=estimate.requests,
        confirm=confirm_estimate,
        what=what,
    )
    if max_usd is not None and estimate.estimated_cost_usd > max_usd:
        raise _stop(
            EXIT_NEEDS_CONFIRMATION,
            f"{what} estimate ${estimate.estimated_cost_usd:.4f} is above --max-usd "
            f"${max_usd:.4f}: nothing was submitted",
        )
    if estimate.requests > 0:
        sink(BATCH_CONTEXT_EVENT, context)
        report = batch.run(items, max_polls=max_polls)
        _print_batch_report(report)
        if report.pending is not None:
            typer.echo(
                f"  job {report.pending.job} is still running; `er batch status` lists it. "
                "Import it with `er batch collect --job <id>` once it has finished, then run "
                "the same command again"
            )
            raise typer.Exit(EXIT_INCOMPLETE)
        if report.requeue:
            typer.echo(
                f"  {len(report.requeue)} request(s) were not answered; run the same command "
                "again to submit them as a new batch"
            )
            raise typer.Exit(EXIT_INCOMPLETE)
    left = int(batch.estimate(items).requests)
    if left > 0:
        typer.echo(
            f"  {left} request(s) are not cached after the import: run the same command again"
        )
        raise typer.Exit(EXIT_INCOMPLETE)


def _run_manifest_sink(
    settings: Settings, kind: str, name: str
) -> Callable[[str, Mapping[str, object]], None]:
    """Events of a judge or audit run go to ``data/runs/er-<kind>-<name>/manifest.jsonl``."""
    from robosearch.pipeline.er_bench import RunDir

    run_dir = settings.runs_dir / f"er-{kind}-{_checked_name(name, 'run id')}"

    def sink(event: str, payload: Mapping[str, object]) -> None:
        RunDir(run_dir).append_event({"event": event, **cast("Mapping[str, Any]", payload)})

    return sink


def _price_table_of(guard: ApiGuard, info: ProviderInfo) -> Any:
    """A ``PriceTable`` holding only the guard's entry of ``info`` (empty: no price entry)."""
    from robosearch.providers.api_guard import PriceTable
    from robosearch.schemas.errors import ProviderUnavailableError

    try:
        price = guard.price_of(info.provider, info.model)
    except (ProviderUnavailableError, KeyError):
        return PriceTable(models={})
    return PriceTable(models={f"{info.provider}/{info.model}": price})


# --------------------------------------------------------------------------- er judge
class JudgeVariant(StrEnum):
    ER_V = "er-v"
    ER_VF = "er-vf"


class PairSet(StrEnum):
    OVERLAP = "overlap"
    VISUAL_V1 = "visual-v1"


@dataclass(frozen=True, slots=True)
class _JudgeArgs:
    """The plain options of a judge run (also what ``batch_context`` stores for ``collect``)."""

    variant: str
    queries: str
    pairs: str | None
    overlap_view: str
    sample: int | None
    retry_failed: bool


@dataclass(frozen=True, slots=True)
class _QuerySet:
    name: str
    root: Path
    texts: Mapping[str, str]  # query id -> text


@dataclass(frozen=True, slots=True)
class _RawPair:
    query_id: str
    query_text: str
    segment_id: str
    stratum: str


def _load_query_set(settings: Settings, name: str) -> _QuerySet:
    """A query set by name: ``data/reports/p7/queries/<name>/queries.jsonl`` (``visual-v1``) or
    ``data/labels/tier2/queries/<name>/queries.yaml`` (the sets of the 7B judge)."""
    import yaml

    _checked_name(name, "query set")
    visual = settings.reports_dir / "p7" / "queries" / name
    labels = settings.labels_dir / "tier2" / "queries" / name
    if (visual / "queries.jsonl").is_file():
        texts: dict[str, str] = {}
        for line in (visual / "queries.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = cast("dict[str, Any]", json.loads(line))
                texts[str(row["id"])] = str(row["text"])
        return _QuerySet(name, visual, texts)
    if (labels / "queries.yaml").is_file():
        raw: object = yaml.safe_load((labels / "queries.yaml").read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
        rows = cast("list[dict[str, Any]]", cast("dict[str, Any]", raw)["queries"])
        return _QuerySet(name, labels, {str(r["id"]): str(r["text"]) for r in rows})
    raise _stop(
        EXIT_ERROR,
        f"unknown query set {name!r}: neither data/reports/p7/queries/{name}/queries.jsonl nor "
        f"data/labels/tier2/queries/{name}/queries.yaml exists",
    )


def _raw_pairs(
    settings: Settings, qs: _QuerySet, kind: str, overlap_view: str
) -> tuple[list[_RawPair], dict[str, int]]:
    """The ``(query, segment)`` pairs of a pair set, with the counts of what could not be used."""
    from robosearch.ltr._labels.judge_cache import Tier2Qrels
    from robosearch.schemas.feature_log import query_hash_of

    notes: dict[str, int] = {}
    pairs: list[_RawPair] = []
    if kind == PairSet.VISUAL_V1.value:
        path = qs.root / "pools.jsonl"
        if not path.is_file():
            raise _stop(EXIT_ERROR, f"query set {qs.name!r} has no pools.jsonl (--pairs visual-v1)")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = cast("dict[str, Any]", json.loads(line))
            qid = str(row["query_id"])
            if qid not in qs.texts:
                notes["unknown_query"] = notes.get("unknown_query", 0) + 1
                continue
            pairs.append(_RawPair(qid, qs.texts[qid], str(row["segment_id"]), str(row["source"])))
        return pairs, notes
    qrels_path = settings.labels_dir / "tier2" / "qrels" / overlap_view / "qrels.jsonl"
    if not qrels_path.is_file():
        raise _stop(EXIT_ERROR, f"no Tier 2 qrels view {overlap_view!r} (--pairs overlap)")
    qrels = Tier2Qrels.read(qrels_path)
    by_hash = {query_hash_of(text): (qid, text) for qid, text in qs.texts.items()}
    for (query_hash, segment_id), grade in sorted(qrels.grades.items()):
        found = by_hash.get(query_hash)
        if found is None:
            notes["unknown_query"] = notes.get("unknown_query", 0) + 1
            continue
        pairs.append(_RawPair(found[0], found[1], segment_id, f"g{grade}"))
    return pairs, notes


def _largest_remainder(counts: Mapping[str, int], n: int) -> dict[str, int]:
    """``n`` seats over strata in proportion to ``counts`` (largest remainder, ties by name)."""
    total = sum(counts.values())
    quota = {k: n * v / total for k, v in counts.items()}
    seats = {k: int(q) for k, q in quota.items()}
    spare = n - sum(seats.values())
    order = sorted(counts, key=lambda k: (-(quota[k] - seats[k]), k))
    for k in order[:spare]:
        seats[k] += 1
    return seats


def _draw_sample(pairs: Sequence[ERJudgePair], n: int) -> list[ERJudgePair]:
    """``n`` rendered pairs stratified by ``stratum`` (ADR-0023 D-8: largest remainder per stratum,
    drawn with the tag-4 generator over pairs sorted by key; fewer rendered pairs: all of them)."""
    import numpy as np

    rendered = sorted(
        (p for p in pairs if p.segment.uris.video_third_person_uri is not None),
        key=lambda p: p.key,
    )
    if n >= len(rendered):
        return rendered
    strata: dict[str, list[ERJudgePair]] = {}
    for pair in rendered:
        strata.setdefault(pair.stratum or "", []).append(pair)
    seats = _largest_remainder({k: len(v) for k, v in strata.items()}, n)
    rng = np.random.default_rng(np.random.SeedSequence(_ER_SEED, spawn_key=(_TAG_OVERLAP,)))
    chosen: list[ERJudgePair] = []
    for name in sorted(strata):
        members = strata[name]
        if seats[name]:
            picks = np.sort(rng.choice(len(members), size=seats[name], replace=False))
            chosen.extend(members[int(i)] for i in picks)
    return sorted(chosen, key=lambda p: p.key)


def _build_pairs(
    settings: Settings, lake: LakePaths, args: _JudgeArgs, *, with_events: bool
) -> tuple[list[ERJudgePair], str, dict[str, int]]:
    """The judge pairs of a pair set: segments from the annotation records, the optional seeded
    sample, and (``with_events``) the detector event times that the event-first frame rule needs.
    A pair whose segment is not in the lake is counted in the notes, never graded."""
    import dataclasses as dc

    from robosearch.ltr._labels.er_judge import ERJudgePair

    qs = _load_query_set(settings, args.queries)
    kind = args.pairs or (
        PairSet.VISUAL_V1.value if (qs.root / "pools.jsonl").is_file() else PairSet.OVERLAP.value
    )
    raw, notes = _raw_pairs(settings, qs, kind, args.overlap_view)
    lookup = _segment_lookup(lake)
    pairs: list[ERJudgePair] = []
    for r in raw:
        segment = lookup(r.segment_id)
        if segment is None:
            notes["segment_not_in_lake"] = notes.get("segment_not_in_lake", 0) + 1
            continue
        pairs.append(
            ERJudgePair(
                query_text=r.query_text, segment=segment, stratum=r.stratum, query_id=r.query_id
            )
        )
    if args.sample is not None:
        # the draw is over rendered pairs only: the others are left out, so they are counted
        n_unrendered = sum(1 for p in pairs if p.segment.uris.video_third_person_uri is None)
        if n_unrendered:
            notes["not_rendered"] = notes.get("not_rendered", 0) + n_unrendered
        pairs = _draw_sample(pairs, args.sample)
    if with_events:
        events: dict[str, tuple[float, ...]] = {}
        with_times: list[ERJudgePair] = []
        for pair in pairs:
            if pair.segment.uris.video_third_person_uri is not None:
                eid = pair.segment.episode_id
                if eid not in events:
                    events[eid] = _event_times(lake, eid)
                pair = dc.replace(pair, event_times_sec=events[eid])
            with_times.append(pair)
        pairs = with_times
    return pairs, kind, notes


def _judge_config(row: ProviderTaskConfig | None, *, retry_failed: bool) -> Any:
    """The run settings of a judge: the row's ``thinking_level`` and ``judge_max_output_tokens``
    (what the provider sends), so the partition options are the ones of the real requests."""
    from robosearch.ltr._labels.er_judge import ERJudgeConfig

    extra: Mapping[str, Any] = {} if row is None else row.extra
    values: dict[str, Any] = {"retry_failed": retry_failed}
    if "thinking_level" in extra:
        values["thinking_level"] = extra["thinking_level"]
    if "judge_max_output_tokens" in extra:
        values["max_output_tokens"] = int(extra["judge_max_output_tokens"])
    return ERJudgeConfig(**values)


class _PlanningJudge:
    """The identity of the paid judge for a dry run: it can never grade."""

    def __init__(self, info: ProviderInfo) -> None:
        self._info = info

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def judge(self, request: object, *, timeout_sec: float | None = None) -> Any:
        del request, timeout_sec
        raise RuntimeError("a planning-only judge never grades")


def _judge_gemini_request(
    inp: Any, *, model: str, thinking_level: str, max_output_tokens: int
) -> Any:
    """The request that ``GeminiRobotics.judge`` builds for ``inp`` (same parts, prompt, schema and
    caps, hence the same response-cache key: a test pins it), so that the interactive pass after a
    batch import is a $0 cache hit."""
    from robosearch.providers._generative import resolve_judge_prompt
    from robosearch.providers.gemini_robotics import (
        JUDGE_SYSTEM_INSTRUCTION,
        RequestPart,
        build_request_from_parts,
    )
    from robosearch.schemas.er import ERJudgeAnswer

    request = inp.to_request()
    media: list[Any] = []
    labels: list[str] = []
    for index, frame in enumerate(request.frames):
        label = f"F{index:02d}"
        labels.append(label)
        media.append(RequestPart.of_text(label))
        media.append(RequestPart.of_image(frame))
    return build_request_from_parts(
        model=model,
        system_instruction=JUDGE_SYSTEM_INSTRUCTION,
        prompt=resolve_judge_prompt(request),
        media=media,
        frame_labels=labels,
        schema=ERJudgeAnswer,
        thinking_level=cast("Any", thinking_level),
        max_output_tokens=max_output_tokens,
    )


def _judge_batch_items(
    pairs: Sequence[ERJudgePair],
    variant: Any,
    cache: JudgmentCache,
    media: KeyframeMedia,
    config: Any,
    *,
    model: str,
) -> tuple[list[BatchItem], dict[str, int]]:
    """The batch items of the pairs that still need a judgment (decoded frames; skips counted)."""
    from robosearch.ltr._labels.er_judge import ERSkip, prepare_er_input
    from robosearch.providers.gemini_batch import BatchItem
    from robosearch.schemas.er import ERJudgeAnswer

    cache.refresh()
    seen: set[tuple[str, str]] = set()
    items: list[BatchItem] = []
    skipped: dict[str, int] = {}
    for pair in pairs:
        if pair.key in seen:
            continue
        seen.add(pair.key)
        entry = cache.get(*pair.key)
        if entry is not None and not (entry.status == "failed" and config.retry_failed):
            continue
        prepared = prepare_er_input(pair, variant, media, resolution=config.resolution)
        if isinstance(prepared, ERSkip):
            skipped[prepared.reason] = skipped.get(prepared.reason, 0) + 1
            continue
        request = _judge_gemini_request(
            prepared,
            model=model,
            thinking_level=config.thinking_level,
            max_output_tokens=config.max_output_tokens,
        )
        items.append(BatchItem(request=request, schema=ERJudgeAnswer))
    return items, skipped


def _qrels_digest(cache: JudgmentCache) -> str:
    """sha256 of the graded and failed pairs of a partition (no timestamps: stable across runs)."""
    import hashlib

    from robosearch.ltr._labels.judge_cache import Tier2Qrels

    qrels = Tier2Qrels.from_cache(cache)
    doc = {
        "graded": sorted([qh, seg, grade] for (qh, seg), grade in qrels.grades.items()),
        "failed": sorted([qh, seg] for qh, seg in qrels.failed),
    }
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _print_judge_report(
    report: Any, cache: JudgmentCache, args: _JudgeArgs, kind: str, notes: Mapping[str, int]
) -> None:
    import hashlib

    run = report.run
    typer.echo(f"judge run [{args.variant}] pairs {kind}: {report.summary()}")
    typer.echo(
        f"  judged {run.n_judged}, failed {run.n_failed}, calls {run.n_calls}, "
        f"not attempted {run.n_not_attempted} ({run.stopped_reason})"
    )
    if notes:
        typer.echo(
            "  left out (not in the lake, not in the query set, or not rendered with --sample): "
            f"{dict(sorted(notes.items()))}"
        )
    if run.n_failed:
        typer.echo("  failed pairs keep their error class and no grade; --retry-failed asks again")
    typer.echo(f"partition: {cache.partition_dir.name}")
    if report.manifest_path is not None:
        digest = hashlib.sha256(report.manifest_path.read_bytes()).hexdigest()
        typer.echo(f"manifest sha256: {digest}")
        typer.echo(f"qrels digest: {_qrels_digest(cache)}")


def _judge_header(args: _JudgeArgs, kind: str, pairs: Sequence[ERJudgePair]) -> str:
    sample = "" if args.sample is None else f", sample {args.sample}"
    return (
        f"judge [{args.variant}] queries {args.queries}, pairs {kind}{sample}: "
        f"{len(pairs)} candidate pair(s)"
    )


@judge_app.command("run")
@_guarded
def judge_run(
    variant: Annotated[
        JudgeVariant | None,
        typer.Option("--variant", help="er-v (frames only) or er-vf (frames + facts)."),
    ] = None,
    queries: Annotated[
        str, typer.Option("--queries", help="Query set, e.g. visual-v1 or v1.")
    ] = "",
    pairs: Annotated[
        PairSet | None,
        typer.Option(
            "--pairs",
            help="overlap (the Tier 2 qrels view of --overlap-view) or visual-v1 (pools.jsonl); "
            "default: visual-v1 when the set has pools.jsonl, else overlap.",
        ),
    ] = None,
    overlap_view: Annotated[
        str, typer.Option("--overlap-view", help="The 7B Tier 2 qrels view of --pairs overlap.")
    ] = "v3",
    sample: Annotated[
        int | None,
        typer.Option(
            "--sample",
            min=1,
            help="Draw N rendered pairs stratified by grade (overlap) or pool source (visual-v1), "
            "tag-4 generator (ADR-0023 D-8: 500 for the overlap study, 300 for er-vf).",
        ),
    ] = None,
    batch: Annotated[
        bool, typer.Option("--batch", help="Submit as a Gemini batch job (half price, up to 48 h).")
    ] = False,
    mock: Annotated[
        bool, typer.Option("--mock", help="The ER mock judge: no key, no ledger, no API.")
    ] = False,
    dry_run_only: Annotated[
        bool, typer.Option("--dry-run", help="Print the dry run and stop (sends nothing).")
    ] = False,
    max_usd: Annotated[
        float | None,
        typer.Option(
            "--max-usd",
            help="Stop before a request once this much was spent in the run (default: 1.25 x the "
            "estimate).",
        ),
    ] = None,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Judge failed pairs of the partition again.")
    ] = False,
    max_polls: Annotated[
        int | None,
        typer.Option("--max-polls", min=1, help="With --batch: stop polling after N reads."),
    ] = None,
    confirm_estimate: Annotated[
        float | None,
        typer.Option(
            "--confirm-estimate",
            help="The user's approval of an estimate above $1 or 1,000 calls: the printed "
            "estimate in USD. Only the orchestrator passes it, after asking the user.",
        ),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Run directory id (default: <variant>-<queries>)."),
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    allow_api: Annotated[
        bool, typer.Option("--allow-api", help="Opt in to the paid API tier for this command.")
    ] = False,
) -> None:
    """Judge the pairs of a query set with ER (task er_judge) into a label partition.

    The judge sees six labelled frames of the third-person camera (er-v) plus the facts of the
    segment (er-vf) and NEVER grades from text: a candidate without a rendered video, a stored
    frame in its window or a decodable frame is recorded as skipped with its reason. Each
    variant is its own partition under data/labels/tier2/ (resumable: graded pairs are never
    asked twice). A paid run needs --allow-api and an enabled er_judge row, prints the dry run
    FIRST, and refuses above $1 or 1,000 calls unless --confirm-estimate equals the printed
    estimate. --mock needs none of that. --dry-run stops after the estimate.

    \b
    Exit codes:
      0  finished (failed pairs, if any, are recorded and counted)
      1  error
      2  usage error
      3  no price entry: nothing was sent
      4  estimate above $1 or 1,000 calls, no matching --confirm-estimate
         (or a batch estimate above --max-usd): nothing was sent
      5  refused: api tier not allowed, or the er_judge row is not enabled
      6  incomplete (--max-usd reached, batch pending or unanswered): rerun
    """
    if variant is None:
        raise _usage("--variant is required (er-v or er-vf)")
    if not queries:
        raise _usage("--queries is required")
    if mock and batch:
        raise _usage("--mock and --batch are exclusive")
    _check_max_usd(max_usd)
    if max_polls is not None and not batch:
        raise _usage("--max-polls needs --batch")
    args = _JudgeArgs(
        variant=variant.value,
        queries=_checked_name(queries, "query set"),
        pairs=None if pairs is None else pairs.value,
        overlap_view=_checked_name(overlap_view, "overlap view"),
        sample=sample,
        retry_failed=retry_failed,
    )
    with _allow_scope(allow_api and not mock) as settings:
        lake = _open_lake(settings)
        if mock:
            _judge_mock(settings, lake, args, dry_run_only=dry_run_only)
            return
        providers, row = _paid_row(settings, JUDGE_TASK)
        _judge_paid(
            settings,
            lake,
            providers,
            row,
            args,
            prices=prices,
            batch=batch,
            dry_run_only=dry_run_only,
            max_usd=max_usd,
            max_polls=max_polls,
            confirm_estimate=confirm_estimate,
            run_id=run_id if run_id is not None else f"{args.variant}-{args.queries}",
        )


def _judge_mock(
    settings: Settings, lake: LakePaths, args: _JudgeArgs, *, dry_run_only: bool
) -> None:
    from datetime import UTC, datetime

    from robosearch.ltr._labels.er_judge import ERVariant, open_er_cache, run_er_judge
    from robosearch.providers.mock_er import MockERJudge

    judge = MockERJudge(task=JUDGE_TASK)
    config = _judge_config(None, retry_failed=args.retry_failed)
    pairs, kind, notes = _build_pairs(settings, lake, args, with_events=not dry_run_only)
    cache = open_er_cache(
        cast("ERVariant", args.variant),
        judge.info,
        root=settings.labels_dir / "tier2",
        config=config,
    )
    typer.echo(_judge_header(args, kind, pairs))
    typer.echo("mock run with the ER mock judge (no key, no ledger, no network)")
    report = run_er_judge(
        pairs,
        judge,
        cache,
        media=_make_media(lake),
        config=config,
        dry_run=dry_run_only,
        announce=None,
        clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),  # a fixed clock: the partition is stable
    )
    if dry_run_only:
        typer.echo(f"  {report.summary()}")
        typer.echo("  dry run: no request was sent and nothing was written")
        return
    _print_judge_report(report, cache, args, kind, notes)


def _judge_paid(
    settings: Settings,
    lake: LakePaths,
    providers: ProvidersConfig,
    row: ProviderTaskConfig,
    args: _JudgeArgs,
    *,
    prices: Path | None,
    batch: bool,
    dry_run_only: bool,
    max_usd: float | None,
    max_polls: int | None,
    confirm_estimate: float | None,
    run_id: str,
) -> None:
    from robosearch.ltr._labels.er_judge import ERVariant, open_er_cache, run_er_judge

    model = row.model or ""
    info = _api_info(model, JUDGE_TASK)
    config = _judge_config(row, retry_failed=args.retry_failed)
    variant = cast("ERVariant", args.variant)
    plain, kind, notes = _build_pairs(settings, lake, args, with_events=False)
    guard = _make_guard(settings, providers, prices)
    table = _price_table_of(guard, info)
    cache = open_er_cache(variant, info, root=settings.labels_dir / "tier2", config=config)
    media = _make_media(lake)
    dry = run_er_judge(
        plain,
        cast("Judge", _PlanningJudge(info)),
        cache,
        media=media,
        config=config,
        prices=table,
        dry_run=True,
        announce=None,
    )
    estimate = dry.estimate
    assert estimate is not None
    typer.echo(_judge_header(args, kind, plain))
    typer.echo(f"  partition {cache.partition_dir.name}")
    typer.echo(f"  {dry.summary()}")
    typer.echo(f"  prices sha256 {guard.price_digest8()}")
    if estimate.est_cost_usd is None:
        raise _stop(
            EXIT_NO_PRICE,
            f"NO PRICE ENTRY for {_PROVIDER}/{model}: add it to configs/api_prices.yaml (the user "
            "fills it); nothing was sent",
        )
    if dry_run_only:
        typer.echo(f"  confirm value: --confirm-estimate {estimate.est_cost_usd:.4f}")
        typer.echo("  dry run: no request was sent and nothing was written")
        return
    pairs, _, _ = _build_pairs(settings, lake, args, with_events=True)
    if estimate.n_calls == 0:
        typer.echo("  nothing to ask: every pair is already judged or skipped")
        if (
            dry.n_skipped
        ):  # nothing can be called: only the skipped log and the manifest are written
            done = run_er_judge(
                pairs,
                cast("Judge", _PlanningJudge(info)),
                cache,
                media=media,
                config=config,
                prices=table,
                confirmed=True,
                announce=None,
            )
            _print_judge_report(done, cache, args, kind, notes)
        return
    if batch:
        sink = _run_manifest_sink(settings, "judge", run_id)
        items, skipped = _judge_batch_items(pairs, variant, cache, media, config, model=model)
        if skipped:
            typer.echo(f"  skipped (never graded from text): {dict(sorted(skipped.items()))}")
        runner = _make_batch(settings, row, guard, sink, task=JUDGE_TASK)
        _submit_items(
            runner,
            items,
            sink=sink,
            context={"kind": "judge", **dataclasses.asdict(args)},
            confirm_estimate=confirm_estimate,
            max_usd=max_usd,
            max_polls=max_polls,
            what="judge batch",
        )
        limit = _CACHE_HIT_LIMIT_USD
    else:
        _confirmation(
            needed=estimate.requires_confirmation,
            estimate_usd=estimate.est_cost_usd,
            calls=estimate.n_calls,
            confirm=confirm_estimate,
            what="interactive judge run",
        )
        limit = max_usd if max_usd is not None else _SAFETY_FACTOR * estimate.est_cost_usd
        typer.echo(f"  spend limit --max-usd ${limit:.4f}")
    reasoner = _make_reasoner(settings, row, guard, task=JUDGE_TASK)
    try:
        budget = _Budget(guard.spent_usd, limit)
        judge = _BudgetedJudge(cast("Judge", reasoner), budget)
        try:
            report = run_er_judge(
                pairs,
                judge,
                cache,
                media=media,
                config=config,
                prices=table,
                confirmed=True,
                announce=None,
            )
        except SpendLimitReached as exc:
            typer.echo(f"  STOPPED: {exc}; run the same command again to resume")
            raise typer.Exit(EXIT_INCOMPLETE) from None
        _print_judge_report(report, cache, args, kind, notes)
        typer.echo(f"  spent this run: ${budget.spent():.4f} (ledger)")
    finally:
        reasoner.close()


# --------------------------------------------------------------------------- er judge report
@judge_app.command("report")
@_guarded
def judge_report(
    partition: Annotated[
        str, typer.Option("--partition", help="Partition directory name under data/labels/tier2/.")
    ] = "",
    view: Annotated[
        str | None,
        typer.Option(
            "--view",
            help="Also write the read-only qrels view data/labels/tier2/qrels/<view>/ "
            "(er-<variant>-<set>-<n>, e.g. er-v-overlap-500); an existing view is never rewritten.",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Summarise one ER judge label partition (offline) and optionally write its qrels view.

    Reads the partition directory only (judgments, skipped log, manifest): no provider, guard or
    network. Prints the grade histogram, failed and skipped counts and the qrels digest (sha256 of
    the graded and failed pairs, independent of timestamps).

    \b
    Exit codes:
      0  reported
      1  error (no such partition or manifest, not an ER partition, a view that exists or whose
         name does not fit the partition)
      2  usage error
    """
    from collections import Counter

    from robosearch.ltr._labels.er_judge import read_skipped, variant_of, write_er_qrels_view
    from robosearch.ltr._labels.judge_cache import JudgeIdentity, JudgmentCache, Tier2Qrels

    if not partition:
        raise _usage("--partition is required")
    settings = get_settings()
    root = settings.labels_dir / "tier2"
    if _PARTITION_DIR.fullmatch(partition) is None or partition.startswith("."):
        raise _usage(f"partition {partition!r} must match [A-Za-z0-9._-]{{1,200}}")
    pdir = root / partition
    manifest_path = pdir / "manifest.json"
    if not manifest_path.is_file():
        raise _stop(
            EXIT_ERROR, f"partition {partition!r} has no manifest.json (not an ER judge run)"
        )
    manifest = cast("dict[str, Any]", json.loads(manifest_path.read_text(encoding="utf-8")))
    identity = JudgeIdentity.model_validate(manifest["identity"])
    variant = variant_of(identity.prompt_version)
    if identity.partition_name() != partition:
        raise _stop(EXIT_ERROR, f"the manifest of {partition!r} names another identity")
    cache = JudgmentCache(root, identity)
    cache.refresh()
    qrels = Tier2Qrels.from_cache(cache)
    grades = Counter(qrels.grades.values())
    skipped = Counter(row.reason for row in read_skipped(pdir))
    digest = _qrels_digest(cache)
    view_dir: Path | None = None
    if view is not None:
        view_dir = write_er_qrels_view(cache, root / "qrels", _checked_name(view, "view"))
    summary: dict[str, Any] = {
        "partition": partition,
        "variant": variant,
        "graded": qrels.n_graded,
        "failed": qrels.n_failed,
        "grades": {str(g): grades.get(g, 0) for g in range(5)},
        "skipped": dict(sorted(skipped.items())),
        "qrels_digest": digest,
        "view": None if view_dir is None else view_dir.name,
    }
    if as_json:
        typer.echo(json.dumps(summary, sort_keys=True))
        return
    typer.echo(f"partition: {partition} ({variant})")
    typer.echo(
        f"  graded {qrels.n_graded}, failed {qrels.n_failed}, skipped {dict(skipped) or 'none'}"
    )
    typer.echo("  grades " + ", ".join(f"{g}: {grades.get(g, 0)}" for g in range(5)))
    typer.echo(f"qrels digest: {digest}")
    if view_dir is not None:
        typer.echo(f"view written: data/labels/tier2/qrels/{view_dir.name}/")


# --------------------------------------------------------------------------- er audit
class _TrackedAuditSource:
    """An :class:`AuditEpisodeSource` that tells the mock oracle which episode is being asked
    (the audit asks the labels of an episode right before its request)."""

    def __init__(self, inner: AuditEpisodeSource, tracker: _EpisodeTracker) -> None:
        self._inner = inner
        self._tracker = tracker

    def facts(self, episode_id: str) -> Any:
        self._tracker.episode_id = episode_id
        return self._inner.facts(episode_id)


class _AuditOracle:
    """The ground-truth oracle of the audit's ER mock (the temporal answer of the lake's truth)."""

    def __init__(self, lake: LakePaths, tracker: _EpisodeTracker) -> None:
        from robosearch.pipeline._er.config import load_gt_config

        self._lake = lake
        self._tracker = tracker
        self._gt = load_gt_config()
        self._reader: Any = None
        self._reader_of: str | None = None

    def __call__(self, request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        from robosearch.pipeline._er.ground_truth import GroundTruthReader

        del schema
        episode_id = self._tracker.episode_id
        if episode_id is None:
            raise RuntimeError("the audit mock oracle has no current episode")
        if self._reader_of != episode_id:
            self.close()
            self._reader = GroundTruthReader.open(self._lake, episode_id, config=self._gt)
            self._reader_of = episode_id
        return _temporal_answer(self._reader, request)

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
        self._reader, self._reader_of = None, None


def _audit_mock_oracle(lake: LakePaths, tracker: _EpisodeTracker) -> Any:
    return _AuditOracle(lake, tracker)


def _load_audit_config(path: Path | None) -> AuditConfig:
    from robosearch.pipeline.er_audit import DEFAULT_AUDIT_CONFIG_PATH, load_audit_config

    return load_audit_config(DEFAULT_AUDIT_CONFIG_PATH if path is None else path)


def _default_corpus() -> str:
    from robosearch.pipeline.er_bench import load_bench_config

    return load_bench_config().corpus.run_id


def _audit_selection(lake: LakePaths, cfg: AuditConfig, index_name: str) -> AuditSelection:
    """The suspect-strata selection of a corpus (at most 300 episodes, seeded, D-10)."""
    from robosearch.pipeline.er_audit import select_audit_episodes

    candidates, n_unreadable = _audit_candidates(lake, index_name)
    if not candidates:
        raise _stop(
            EXIT_ERROR,
            f"no rendered episode of corpus {index_name!r} can be audited "
            f"({n_unreadable} without readable labels or annotation)",
        )
    selection = select_audit_episodes(candidates, cfg)
    if len(selection.episodes) > _AUDIT_MAX_EPISODES:
        raise _stop(
            EXIT_ERROR,
            f"the audit selection holds {len(selection.episodes)} episodes; the audit never runs "
            f"on more than {_AUDIT_MAX_EPISODES} (ADR-0023 D-10)",
        )
    return selection


def _audit_header(index_name: str, selection: AuditSelection, cfg: AuditConfig) -> str:
    strata = ", ".join(f"{k} {v}" for k, v in sorted(selection.selected.items()))
    return (
        f"audit corpus {index_name}: {len(selection.episodes)} episode(s) selected ({strata}) "
        f"of {selection.n_candidates} rendered, config sha256 {cfg.digest()[:12]}"
    )


def _audit_dry_run(
    lake: LakePaths,
    selection: AuditSelection,
    source: AuditEpisodeSource,
    media: KeyframeMedia,
    cfg: AuditConfig,
    info: ProviderInfo,
    lookup: Callable[[str, str], PriceQuote | None] | None,
    *,
    retry_failed: bool,
) -> DryRunSummary:
    """Calls, tokens and USD of the pending episodes of an audit; nothing is sent or written.

    Each pending episode's request is built with the audit's own builder over BLANK frames of the
    stored size (no pixel is decoded): the prompt, the labels and so the token estimate are the real
    ones. The output estimate is the bench's ``dry_run.expected_output_tokens`` (capped by the
    request's cap), the ceiling the cap.
    """
    import numpy as np

    from robosearch.pipeline.er_audit import (
        AuditError,
        AuditSourceError,
        audit_partition,
        build_temporal_request,
        pending_episodes,
    )
    from robosearch.pipeline.er_bench import DryRunSummary, load_bench_config
    from robosearch.providers.gemini_robotics import build_request, load_token_config
    from robosearch.schemas.er import ERTemporalAnswer

    partition = audit_partition(info.provider, info.model, info.revision, cfg)
    pending = pending_episodes(lake, selection, partition.partition_id, retry_failed=retry_failed)
    expected = load_bench_config().dry_run.expected_output_tokens
    tokens = load_token_config()
    width, height = cfg.partition.resolution

    def blank(indices: Sequence[int]) -> Any:
        return np.zeros((len(indices), height, width, 3), dtype=np.uint8)

    skipped: dict[str, int] = {}
    n_to_call = input_tokens = out_expected = out_ceiling = 0
    for eid in pending:
        try:
            facts = source.facts(eid)
        except AuditSourceError as exc:
            skipped[f"source:{exc.reason}"] = skipped.get(f"source:{exc.reason}", 0) + 1
            continue
        stream = media.open_stream(eid, cfg.request.camera)
        if stream is None:
            skipped["no_rendered_frames"] = skipped.get("no_rendered_frames", 0) + 1
            continue
        try:
            built = build_temporal_request(
                eid,
                facts.task_type,
                facts.target_shape,
                np.asarray(stream.timestamps_sec, dtype=np.float64),
                blank,
                cfg,
            )
        except AuditError as exc:
            key = f"request:{type(exc).__name__}"
            skipped[key] = skipped.get(key, 0) + 1
            continue
        gem = build_request(built.request, ERTemporalAnswer, model=info.model)
        input_tokens += tokens.estimate_input_tokens(gem)
        out_expected += min(expected, built.request.max_output_tokens)
        out_ceiling += built.request.max_output_tokens
        n_to_call += 1
    n_recorded = len(selection.episodes) - len(pending)
    paid = info.tier.value == "api"
    price = lookup(info.provider, info.model) if paid and lookup is not None else None
    cost = ceiling = batch = None
    if price is not None:
        in_usd = input_tokens * price.input_usd_per_mtok / 1e6
        cost = in_usd + out_expected * price.output_usd_per_mtok / 1e6
        ceiling = in_usd + out_ceiling * price.output_usd_per_mtok / 1e6
        batch = cost * price.batch_factor
    return DryRunSummary(
        spec_name="audit",
        partition_id=partition.partition_id,
        provider=info.provider,
        model=info.model,
        tier=info.tier.value,
        n_episodes=len(selection.episodes),
        n_requests=n_recorded + n_to_call,
        n_recorded=n_recorded,
        n_to_call=n_to_call,
        by_prompt={cfg.request.prompt_id: n_to_call} if n_to_call else {},
        n_cf_pairs=0,
        n_cf_t0_unavailable=0,
        skipped=dict(sorted(skipped.items())),
        input_tokens=input_tokens,
        output_tokens_expected=out_expected,
        output_tokens_ceiling=out_ceiling,
        price=price,
        price_needed=paid,
        cost_expected_usd=cost,
        cost_ceiling_usd=ceiling,
        cost_expected_batch_usd=batch,
    )


def _audit_batch_items(
    lake: LakePaths,
    selection: AuditSelection,
    source: AuditEpisodeSource,
    media: KeyframeMedia,
    cfg: AuditConfig,
    info: ProviderInfo,
    *,
    retry_failed: bool,
) -> tuple[list[BatchItem], dict[str, int]]:
    """The batch items of the pending episodes (decoded frames; unreadable episodes counted)."""
    import numpy as np

    from robosearch.pipeline.er_audit import (
        AuditError,
        AuditSourceError,
        audit_partition,
        build_temporal_request,
        pending_episodes,
    )
    from robosearch.providers.gemini_batch import BatchItem
    from robosearch.providers.gemini_robotics import build_request
    from robosearch.schemas.er import ERTemporalAnswer

    partition = audit_partition(info.provider, info.model, info.revision, cfg)
    pending = pending_episodes(lake, selection, partition.partition_id, retry_failed=retry_failed)
    items: list[BatchItem] = []
    skipped: dict[str, int] = {}
    for eid in pending:
        try:
            facts = source.facts(eid)
            stream = media.open_stream(eid, cfg.request.camera)
            if stream is None:
                skipped["no_rendered_frames"] = skipped.get("no_rendered_frames", 0) + 1
                continue
            built = build_temporal_request(
                eid,
                facts.task_type,
                facts.target_shape,
                np.asarray(stream.timestamps_sec, dtype=np.float64),
                stream.read_frames,
                cfg,
            )
        except (AuditSourceError, AuditError) as exc:
            key = f"{type(exc).__name__}"
            skipped[key] = skipped.get(key, 0) + 1
            continue
        items.append(
            BatchItem(
                request=build_request(built.request, ERTemporalAnswer, model=info.model),
                schema=ERTemporalAnswer,
            )
        )
    return items, skipped


def _print_audit_run(report: Any) -> None:
    typer.echo(
        f"audit run partition {report.partition_id}: {report.n_selected} episode(s) selected, "
        f"{report.n_already_done} done before, called {report.n_called} "
        f"(ok {report.n_ok}, failed {report.n_failed})"
    )
    if report.skipped:
        counts: dict[str, int] = {}
        for _, reason in report.skipped:
            counts[reason] = counts.get(reason, 0) + 1
        typer.echo(f"  skipped (nothing written): {dict(sorted(counts.items()))}")
    if report.n_failed:
        typer.echo("  failed items are recorded with their class; --retry-failed asks them again")
    typer.echo(f"partition: {report.partition_id}")


@audit_app.command("run")
@_guarded
def audit_run(
    index_name: Annotated[
        str | None,
        typer.Option("--index-name", help="The corpus to audit (default: the bench corpus)."),
    ] = None,
    batch: Annotated[
        bool, typer.Option("--batch", help="Submit as a Gemini batch job (half price, up to 48 h).")
    ] = False,
    mock: Annotated[
        bool,
        typer.Option(
            "--mock", help="The ER mock with the ground-truth oracle: no key, no ledger, no API."
        ),
    ] = False,
    mock_blind: Annotated[
        bool, typer.Option("--mock-blind", help="With --mock: hash-seeded answers, no oracle.")
    ] = False,
    dry_run_only: Annotated[
        bool, typer.Option("--dry-run", help="Print the dry run and stop (sends nothing).")
    ] = False,
    max_usd: Annotated[
        float | None,
        typer.Option(
            "--max-usd",
            help="Stop before a request once this much was spent in the run (default: 1.25 x the "
            "estimate).",
        ),
    ] = None,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Ask failed episodes of the partition again.")
    ] = False,
    max_polls: Annotated[
        int | None,
        typer.Option("--max-polls", min=1, help="With --batch: stop polling after N reads."),
    ] = None,
    confirm_estimate: Annotated[
        float | None,
        typer.Option(
            "--confirm-estimate",
            help="The user's approval of an estimate above $1 or 1,000 calls: the printed "
            "estimate in USD. Only the orchestrator passes it, after asking the user.",
        ),
    ] = None,
    run_id: Annotated[
        str | None, typer.Option("--run-id", help="Run directory id (default: the corpus name).")
    ] = None,
    audit_config: Annotated[
        Path | None, typer.Option("--audit-config", help="audit.yaml (default: the repository's).")
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    allow_api: Annotated[
        bool, typer.Option("--allow-api", help="Opt in to the paid API tier for this command.")
    ] = False,
) -> None:
    """Ask ER the combined temporal question for the suspect strata of a corpus (task er_annotate).

    At most 300 rendered episodes (strata S1..S5 plus a seeded control, ADR-0023 D-10); one request
    per episode, stored as a lake record of the bench partition (a repeated episode costs nothing,
    a killed run resumes). Labels and annotations are never written. A paid run needs --allow-api
    and an enabled er_annotate row, prints the dry run FIRST, and refuses above $1 or 1,000 calls
    unless --confirm-estimate equals the printed estimate. --mock needs none of that. --dry-run
    stops after the estimate. Read the disagreements with `er audit report`.

    \b
    Exit codes:
      0  finished (failed episodes, if any, are recorded and counted)
      1  error
      2  usage error
      3  no price entry: nothing was sent
      4  estimate above $1 or 1,000 calls, no matching --confirm-estimate
         (or a batch estimate above --max-usd): nothing was sent
      5  refused: api tier not allowed, or the er_annotate row is not enabled
      6  incomplete (--max-usd reached, batch pending or unanswered): rerun
    """
    if mock and batch:
        raise _usage("--mock and --batch are exclusive")
    if mock_blind and not mock:
        raise _usage("--mock-blind needs --mock")
    _check_max_usd(max_usd)
    if max_polls is not None and not batch:
        raise _usage("--max-polls needs --batch")
    corpus = _checked_name(
        index_name if index_name is not None else _default_corpus(), "index name"
    )
    with _allow_scope(allow_api and not mock) as settings:
        lake = _open_lake(settings)
        cfg = _load_audit_config(audit_config)
        if mock:
            selection = _audit_selection(lake, cfg, corpus)
            _audit_mock(
                lake, cfg, selection, corpus,
                blind=mock_blind, dry_run_only=dry_run_only, retry_failed=retry_failed,
            )  # fmt: skip
            return
        providers, row = _paid_row(settings, AUDIT_TASK)
        selection = _audit_selection(lake, cfg, corpus)
        _audit_paid(
            settings,
            lake,
            providers,
            row,
            cfg,
            selection,
            corpus,
            prices=prices,
            batch=batch,
            dry_run_only=dry_run_only,
            retry_failed=retry_failed,
            max_usd=max_usd,
            max_polls=max_polls,
            confirm_estimate=confirm_estimate,
            run_id=run_id if run_id is not None else corpus,
        )


def _audit_run_limits() -> tuple[int, float | None]:
    """``(max_retries, timeout_sec)`` of an audit request: the bench's run settings (bench.yaml)."""
    from robosearch.pipeline.er_bench import load_bench_config

    run = load_bench_config().run
    return run.max_retries, float(run.timeout_sec)


def _audit_mock(
    lake: LakePaths,
    cfg: AuditConfig,
    selection: AuditSelection,
    corpus: str,
    *,
    blind: bool,
    dry_run_only: bool,
    retry_failed: bool,
) -> None:
    from robosearch.pipeline.er_audit import audit_partition, pending_episodes
    from robosearch.providers.mock_er import MockEmbodiedReasoner

    typer.echo(_audit_header(corpus, selection, cfg))
    tracker = _EpisodeTracker()
    oracle = None if blind else _audit_mock_oracle(lake, tracker)
    reasoner = MockEmbodiedReasoner(oracle, task=AUDIT_TASK)
    try:
        info = reasoner.info
        pid = audit_partition(info.provider, info.model, info.revision, cfg).partition_id
        if dry_run_only:
            n = len(pending_episodes(lake, selection, pid, retry_failed=retry_failed))
            typer.echo(f"  partition {pid}: {n} episode(s) to ask (mock: no price, $0)")
            typer.echo("  dry run: no request was sent and nothing was written")
            return
        typer.echo(
            "mock audit with "
            + ("blind hash-seeded answers" if blind else "the ground-truth oracle")
            + " (no key, no ledger, no network)"
        )
        max_retries, timeout_sec = _audit_run_limits()
        report = _run_audit_of(
            lake, reasoner, selection, _TrackedAuditSource(_audit_source(lake), tracker), cfg,
            retry_failed=retry_failed, max_retries=max_retries, timeout_sec=timeout_sec,
        )  # fmt: skip
        _print_audit_run(report)
    finally:
        close = getattr(oracle, "close", None)
        if callable(close):
            close()
        reasoner.close()


def _run_audit_of(
    lake: LakePaths,
    reasoner: Any,
    selection: AuditSelection,
    source: Any,
    cfg: AuditConfig,
    *,
    retry_failed: bool,
    max_retries: int,
    timeout_sec: float | None,
) -> Any:
    from robosearch.pipeline.er_audit import run_audit

    return run_audit(
        lake,
        reasoner,
        selection,
        source,
        _make_media(lake),
        cfg,
        retry_failed=retry_failed,
        max_retries=max_retries,
        timeout_sec=timeout_sec,
    )


def _audit_paid(
    settings: Settings,
    lake: LakePaths,
    providers: ProvidersConfig,
    row: ProviderTaskConfig,
    cfg: AuditConfig,
    selection: AuditSelection,
    corpus: str,
    *,
    prices: Path | None,
    batch: bool,
    dry_run_only: bool,
    retry_failed: bool,
    max_usd: float | None,
    max_polls: int | None,
    confirm_estimate: float | None,
    run_id: str,
) -> None:
    model = row.model or ""
    info = _api_info(model, AUDIT_TASK)
    guard = _make_guard(settings, providers, prices)
    media = _make_media(lake)
    source = _audit_source(lake)
    summary = _audit_dry_run(
        lake, selection, source, media, cfg, info, _guard_lookup(guard), retry_failed=retry_failed
    )
    typer.echo(_audit_header(corpus, selection, cfg))
    typer.echo(summary.render())
    if summary.exit_code:
        raise _stop(
            summary.exit_code,
            f"no price entry for {_PROVIDER}/{model} in the price file: nothing was sent",
        )
    if dry_run_only:
        typer.echo(f"  confirm value: --confirm-estimate {summary.cost_expected_usd or 0.0:.4f}")
        typer.echo("  dry run: no request was sent and nothing was written")
        return
    if summary.n_to_call == 0:
        typer.echo("  nothing to ask: every selected episode is already in the lake")
        return
    estimate = summary.cost_expected_usd or 0.0
    if batch:
        sink = _run_manifest_sink(settings, "audit", run_id)
        items, skipped = _audit_batch_items(
            lake, selection, source, media, cfg, info, retry_failed=retry_failed
        )
        if skipped:
            typer.echo(f"  skipped (nothing written): {dict(sorted(skipped.items()))}")
        runner = _make_batch(settings, row, guard, sink, task=AUDIT_TASK)
        _submit_items(
            runner,
            items,
            sink=sink,
            context={"kind": "audit", "index_name": corpus, "retry_failed": retry_failed},
            confirm_estimate=confirm_estimate,
            max_usd=max_usd,
            max_polls=max_polls,
            what="audit batch",
        )
        limit = _CACHE_HIT_LIMIT_USD
    else:
        _confirmation(
            needed=summary.requires_user_confirmation,
            estimate_usd=estimate,
            calls=summary.n_to_call,
            confirm=confirm_estimate,
            what="interactive audit run",
        )
        limit = max_usd if max_usd is not None else _SAFETY_FACTOR * estimate
        typer.echo(f"  spend limit --max-usd ${limit:.4f}")
    max_retries, timeout_sec = _audit_run_limits()
    reasoner = _make_reasoner(settings, row, guard, task=AUDIT_TASK)
    try:
        budget = _Budget(guard.spent_usd, limit)
        try:
            report = _run_audit_of(
                lake, _BudgetedReasoner(reasoner, budget), selection, source, cfg,
                retry_failed=retry_failed, max_retries=max_retries, timeout_sec=timeout_sec,
            )  # fmt: skip
        except SpendLimitReached as exc:
            typer.echo(f"  STOPPED: {exc}; run the same command again to resume")
            raise typer.Exit(EXIT_INCOMPLETE) from None
        _print_audit_run(report)
        typer.echo(f"  spent this run: ${budget.spent():.4f} (ledger)")
    finally:
        reasoner.close()


# --------------------------------------------------------------------------- er audit report
@audit_app.command("report")
@_guarded
def audit_report(
    partition: Annotated[
        str, typer.Option("--partition", help="Partition id <model-slug>__<prompt>__<hash8>.")
    ] = "",
    index_name: Annotated[
        str | None,
        typer.Option(
            "--index-name", help="The corpus that was audited (default: the bench corpus)."
        ),
    ] = None,
    audit_config: Annotated[
        Path | None, typer.Option("--audit-config", help="audit.yaml (default: the repository's).")
    ] = None,
    write: Annotated[
        bool,
        typer.Option(
            "--write/--no-write", help="Write selection.json, disagreements.jsonl and summary.json."
        ),
    ] = True,
    as_json: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Apply the disagreement rules to the stored records of one partition. Offline, deterministic.

    Re-derives the seeded selection from the lake, reads the records of ONE partition and the
    labels, and builds the files under data/reports/p7/er-audit/<partition>/ (canonical bytes: no
    timestamps, no paths, no secrets; an existing file with other bytes is refused). It never builds
    a provider, a guard or a client. Prints the sha256 of summary.json (the report digest).

    \b
    Exit codes:
      0  report built
      1  error (no records of the partition, another digest than the files already written, ...)
      2  usage error (malformed partition id)
    """
    import tempfile

    from robosearch.pipeline.er_audit import evaluate_audit, write_audit_outputs
    from robosearch.schemas.er import parse_partition_id

    if not partition:
        raise _usage("--partition is required")
    try:
        parse_partition_id(partition)
    except ValueError as exc:
        raise _usage(str(exc)) from exc
    corpus = _checked_name(
        index_name if index_name is not None else _default_corpus(), "index name"
    )
    settings = get_settings()
    lake = _open_lake(settings)
    cfg = _load_audit_config(audit_config)
    selection = _audit_selection(lake, cfg, corpus)
    evaluation = evaluate_audit(lake, selection, _audit_source(lake), partition, cfg)
    if not evaluation.judgements and all(r == "no_record" for _, r in evaluation.unevaluated):
        raise _stop(EXIT_ERROR, f"no ER records of partition {partition} for the selected episodes")
    names = ("selection.json", "disagreements.jsonl", "summary.json")
    with tempfile.TemporaryDirectory() as tmp:
        outputs = write_audit_outputs(Path(tmp), selection, evaluation, cfg)
        fresh = {name: (Path(tmp) / name).read_bytes() for name in names}
    target = settings.reports_dir / "p7" / "er-audit" / partition
    if write:
        for name in names:
            old = target / name
            if old.is_file() and old.read_bytes() != fresh[name]:
                raise _stop(
                    EXIT_ERROR,
                    f"refusing to replace {name} of partition {partition}: the report has "
                    "another digest than the file already written",
                )
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            tmp_path = target / f".{name}.tmp"
            tmp_path.write_bytes(fresh[name])
            tmp_path.replace(target / name)
    summary: dict[str, Any] = {
        "partition_id": partition,
        "n_selected": len(selection.episodes),
        "n_evaluated": len(evaluation.judgements),
        "n_unevaluated": len(evaluation.unevaluated),
        "n_disagreements": outputs.n_disagreements,
        "selection_sha256": outputs.selection_sha256,
        "disagreements_sha256": outputs.disagreements_sha256,
        "summary_sha256": outputs.summary_sha256,
        "digest": outputs.summary_sha256,
        "files": {n: f"p7/er-audit/{partition}/{n}" for n in names} if write else {},
    }
    if as_json:
        typer.echo(json.dumps(summary, sort_keys=True))
        return
    typer.echo(f"partition: {partition}")
    typer.echo(
        f"selected {summary['n_selected']}, evaluated {summary['n_evaluated']}, "
        f"unevaluated {summary['n_unevaluated']}, disagreements {summary['n_disagreements']}"
    )
    for eid, reason in evaluation.unevaluated:
        typer.echo(f"  unevaluated {eid}: {reason}")
    typer.echo(f"selection sha256: {outputs.selection_sha256}")
    typer.echo(f"disagreements sha256: {outputs.disagreements_sha256}")
    typer.echo(f"report digest: {outputs.summary_sha256}")
    if write:
        typer.echo(f"written: data/reports/p7/er-audit/{partition}/")


# --------------------------------------------------------------------------- er caption
def _load_caption_cfg(path: Path | None) -> CaptionConfig:
    from robosearch.pipeline.er_caption import load_caption_config

    return load_caption_config() if path is None else load_caption_config(path)


def _caption_events(lake: LakePaths) -> CaptionEventSource:
    from robosearch.pipeline.er_caption import LakeCaptionEvents

    return LakeCaptionEvents(lake)


def _caption_corpus_episodes(lake: LakePaths, corpus: str) -> tuple[str, ...]:
    from robosearch.pipeline.er_caption import corpus_episode_ids

    return corpus_episode_ids(lake, corpus)


def _caption_scenarios(lake: LakePaths, corpus: str) -> Mapping[str, str]:
    """``episode_id -> scenario`` (the catalog's ``task_type``) of the rendered episodes."""
    from robosearch.storage.catalog import Catalog

    rows = Catalog(lake).query_episodes(run_id=corpus, rendered=True)
    return {r.episode_id: str(r.task_type) for r in rows}


def _make_mock_captioner() -> Any:
    """The ER mock of the ``er_annotate`` task (an ``EmbodiedReasoner``): no key, no guard, no
    ledger."""
    from robosearch.providers.mock_er import MockERCaptioner

    return MockERCaptioner(task=CAPTION_TASK)


def _caption_pilot(
    selection: CaptionSelection, scenario_of: Mapping[str, str], *, size: int = _CAPTION_PILOT_SIZE
) -> CaptionSelection:
    """The K2a pilot sample (ADR-0023 A-23, A-24 tag 12): ``size`` segments, the quota split evenly
    over the scenarios present with the extra seats going to the first scenarios in name order (60
    over 7 scenarios: 9, 9, 9, 9, 8, 8, 8); a scenario with fewer segments gives all of them and the
    shortfall goes to the next scenarios in name order. Within a scenario the segments are sorted by
    id and drawn without replacement by ``SeedSequence(7001, spawn_key=(12,))`` (scenarios in name
    order, one draw each). Fewer segments than ``size``: all of them. The result keeps the order of
    ``selection``."""
    import numpy as np

    from robosearch.pipeline.er_caption import CaptionSelection

    if len(selection.targets) <= size:
        return selection
    by_scenario: dict[str, list[CaptionTarget]] = {}
    for target in selection.targets:
        by_scenario.setdefault(scenario_of.get(target.episode_id, "unknown"), []).append(target)
    for members in by_scenario.values():
        members.sort(key=lambda t: t.segment_id)
    names = sorted(by_scenario)
    base, extra = divmod(size, len(names))
    seats = {
        name: min(base + (1 if i < extra else 0), len(by_scenario[name]))
        for i, name in enumerate(names)
    }
    spare = size - sum(seats.values())
    while spare > 0 and any(seats[n] < len(by_scenario[n]) for n in names):
        for name in names:
            if spare > 0 and seats[name] < len(by_scenario[name]):
                seats[name] += 1
                spare -= 1
    rng = np.random.default_rng(np.random.SeedSequence(_ER_SEED, spawn_key=(_TAG_CAPTION_PILOT,)))
    chosen: set[str] = set()
    for name in names:
        members = by_scenario[name]
        if seats[name]:
            picks = np.sort(rng.choice(len(members), size=seats[name], replace=False))
            chosen.update(members[int(i)].segment_id for i in picks)
    targets = tuple(t for t in selection.targets if t.segment_id in chosen)
    return CaptionSelection(targets, len({t.episode_id for t in targets}), dict(selection.skipped))


def _scope_sha256(selection: CaptionSelection) -> str:
    import hashlib

    ids = sorted(t.segment_id for t in selection.targets)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _caption_selection(
    lake: LakePaths, cfg: CaptionConfig, corpus: str, *, pilot: bool
) -> CaptionSelection:
    """The rendered ``event_phase`` segments of ``corpus`` (or the 60-segment pilot of them)."""
    from robosearch.pipeline.er_caption import select_caption_segments

    episodes = _caption_corpus_episodes(lake, corpus)
    if not episodes:
        raise _stop(EXIT_ERROR, f"no rendered episode of corpus {corpus!r} in the catalog")
    selection = select_caption_segments(lake, episodes, cfg)
    if not selection.targets:
        raise _stop(
            EXIT_ERROR,
            f"no rendered event_phase segment to caption in corpus {corpus!r} "
            f"(skipped episodes: {dict(selection.skipped)})",
        )
    if pilot:
        selection = _caption_pilot(selection, _caption_scenarios(lake, corpus))
    return selection


def _caption_header(
    corpus: str, selection: CaptionSelection, cfg: CaptionConfig, *, pilot: bool
) -> str:
    kind = f"pilot of {len(selection.targets)}" if pilot else "full scope"
    return (
        f"caption corpus {corpus}: {kind}, {len(selection.targets)} segment(s) in "
        f"{len(selection.episode_ids)} episode(s), scope sha256 {_scope_sha256(selection)[:12]}, "
        f"config sha256 {cfg.digest()[:12]}"
    )


def _caption_dry_run(
    lake: LakePaths,
    info: ProviderInfo,
    selection: CaptionSelection,
    cfg: CaptionConfig,
    lookup: Callable[[str, str], PriceQuote | None] | None,
    *,
    retry_failed: bool,
) -> CaptionDryRun:
    from robosearch.pipeline.er_caption import dry_run_captions

    return dry_run_captions(
        lake,
        info,
        selection,
        _make_media(lake),
        cfg,
        price_lookup=lookup,
        retry_failed=retry_failed,
        events=_caption_events(lake),
    )


def _write_scope(settings: Settings, run_id: str, selection: CaptionSelection) -> None:
    """``data/runs/er-captions-<run id>/scope.jsonl``: the sorted scope list (A-23), published
    atomically; written before the first paid call. Only segment and episode ids, no paths."""
    run_dir = settings.runs_dir / f"er-captions-{_checked_name(run_id, 'run id')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted((t.segment_id, t.episode_id) for t in selection.targets)
    data = "".join(
        json.dumps({"segment_id": s, "episode_id": e}, sort_keys=True) + "\n" for s, e in rows
    )
    tmp = run_dir / ".scope.jsonl.tmp"
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(run_dir / "scope.jsonl")


def _caption_batch_items(
    lake: LakePaths,
    selection: CaptionSelection,
    cfg: CaptionConfig,
    info: ProviderInfo,
    *,
    retry_failed: bool,
) -> tuple[list[BatchItem], dict[str, int]]:
    """The batch items of the segments that still need a caption (decoded frames; skips counted).

    Each item is ``build_request(planned.request, ERCaptionAnswer, model=...)``, the builder that
    the interactive ``reason_json_detailed`` call uses for the same request (ADR-0023 A-28), so a
    batch result and an interactive call of one segment share the response-cache key."""
    from robosearch.pipeline.er_caption import (
        CaptionPlanError,
        caption_partition,
        plan_caption_request,
    )
    from robosearch.providers.gemini_batch import BatchItem
    from robosearch.providers.gemini_robotics import build_request
    from robosearch.schemas.er import ERCaptionAnswer
    from robosearch.storage.annotation_store import AnnotationStore
    from robosearch.storage.er_store import read_er_record

    partition = caption_partition(info.provider, info.model, info.revision, cfg)
    store = AnnotationStore(lake)
    media = _make_media(lake)
    events = _caption_events(lake)
    items: list[BatchItem] = []
    skipped: dict[str, int] = {}

    def skip(reason: str, n: int = 1) -> None:
        skipped[reason] = skipped.get(reason, 0) + n

    for eid, targets in selection.by_episode().items():
        record = read_er_record(lake, eid, partition.partition_id)
        done = {} if record is None else {i.item_id: i for i in record.items}
        todo = [
            t
            for t in targets
            if (item := done.get(t.item_id(cfg))) is None
            or (retry_failed and item.status == "failed")
        ]
        if not todo:
            continue
        annotation = store.read(eid)
        stream = media.open_stream(eid, cfg.camera)
        if annotation is None or stream is None:
            skip("no_annotation" if annotation is None else "no_rendered_frames", len(todo))
            continue
        docs = {d.segment_id: d for d in annotation.to_placeholder_documents(lake)}
        event_times = events.event_times_sec(eid)
        for target in todo:
            doc = docs.get(target.segment_id)
            if doc is None:
                skip("segment_missing")
                continue
            try:
                planned = plan_caption_request(doc, event_times, stream, cfg)
            except CaptionPlanError as exc:
                skip(f"request:{exc.reason}")
                continue
            items.append(
                BatchItem(
                    request=build_request(planned.request, ERCaptionAnswer, model=info.model),
                    schema=ERCaptionAnswer,
                )
            )
    return items, skipped


def _run_caption_of(
    lake: LakePaths,
    reasoner: Any,
    selection: CaptionSelection,
    cfg: CaptionConfig,
    *,
    retry_failed: bool,
    max_usd: float | None,
) -> Any:
    from robosearch.pipeline.er_caption import run_caption_annotation

    return run_caption_annotation(
        lake,
        reasoner,
        selection,
        _caption_events(lake),
        _make_media(lake),
        cfg,
        retry_failed=retry_failed,
        max_usd=max_usd,
    )


def _print_caption_run(report: Any) -> None:
    typer.echo(
        f"caption run partition {report.partition_id}: {report.n_selected} segment(s) selected, "
        f"{report.n_already_done} done before, called {report.n_called} "
        f"(ok {report.n_ok}, failed {report.n_failed})"
    )
    if report.n_ok:
        typer.echo(
            f"  post-check of this run: accepted {report.accepted}, rejected {report.rejected} "
            f"{dict(report.rejected_by_rule)}"
        )
    if report.skipped:
        counts: dict[str, int] = {}
        for _, reason in report.skipped:
            counts[reason] = counts.get(reason, 0) + 1
        typer.echo(f"  skipped (nothing written): {dict(sorted(counts.items()))}")
    if report.n_failed:
        typer.echo("  failed items are recorded with their class; --retry-failed asks them again")
    typer.echo(f"  reported cost of this run: ${report.spent_usd:.4f}")
    typer.echo(f"partition: {report.partition_id}")


@dataclass(frozen=True, slots=True)
class _PilotVerdict:
    """The pilot's gate numbers (recomputed offline from the stored records).

    ADR-0023 A-39: the denominator is the items that were SENT and ended ``ok`` or ``failed``
    (``sent``); a failed item counts as not accepted (it cost a request and gave no caption). A
    pilot segment that was never sent (stopped, skipped) is outside the denominator
    (``not_sent``).
    """

    n_segments: int
    ok: int
    failed: int
    accepted: int

    @property
    def sent(self) -> int:
        return self.ok + self.failed

    @property
    def not_sent(self) -> int:
        return max(self.n_segments - self.sent, 0)

    @property
    def rejected(self) -> int:
        """Sent items that produced no accepted caption (post-check rejects plus failed items)."""
        return self.sent - self.accepted

    @property
    def rate(self) -> float:
        """``1 - accepted / (ok + failed)``; 0 when nothing was sent."""
        return 1.0 - self.accepted / self.sent if self.sent else 0.0

    @property
    def exceeded(self) -> bool:
        return self.rate > _CAPTION_PILOT_CEILING

    def render(self) -> str:
        return (
            f"  pilot gate: {self.sent} item(s) sent (ok {self.ok}, failed {self.failed}) of "
            f"{self.n_segments} segment(s), accepted by the post-check {self.accepted}, "
            f"not accepted {self.rejected}, never sent {self.not_sent} "
            f"(rejection share 1 - {self.accepted}/{self.sent} = {self.rate:.1%}, "
            f"ceiling {_CAPTION_PILOT_CEILING:.0%})"
        )


def _pilot_verdict(
    lake: LakePaths, cfg: CaptionConfig, partition_id: str, selection: CaptionSelection
) -> _PilotVerdict:
    """Gate numbers of the stored records of ``partition_id``: only the items of the pilot
    segments count (a full run in the same partition does not move the rate)."""
    from robosearch.pipeline.er_caption import load_caption_overlay
    from robosearch.storage.er_store import iter_er_records

    ids = selection.episode_ids
    scope = {t.segment_id for t in selection.targets}
    overlay = load_caption_overlay(lake, partition_id, ids, cfg)
    ok = failed = 0
    for record in iter_er_records(lake, partition_id, ids):
        for item in record.items:
            if item.item_id.split("/", 1)[-1] not in scope:
                continue
            if item.status == "ok":
                ok += 1
            else:
                failed += 1
    accepted = sum(1 for s in scope if s in overlay.captions)
    return _PilotVerdict(len(scope), ok, failed, accepted)


def _check_pilot(
    lake: LakePaths, cfg: CaptionConfig, partition_id: str, selection: CaptionSelection
) -> None:
    """Print the pilot gate numbers; exit 6 above the pre-registered ceiling (A-23, A-39)."""
    from robosearch.pipeline.er_caption import CaptionOverlayError

    try:
        verdict = _pilot_verdict(lake, cfg, partition_id, selection)
    except CaptionOverlayError as exc:
        typer.echo(f"  pilot gate: no stored caption to check ({_scrub(str(exc))})")
        raise typer.Exit(EXIT_INCOMPLETE) from None
    typer.echo(verdict.render())
    if verdict.sent == 0:
        typer.echo("  PILOT INCOMPLETE: no item was sent; run the same command again")
        raise typer.Exit(EXIT_INCOMPLETE)
    if verdict.exceeded:
        typer.echo(
            f"  PILOT CEILING EXCEEDED: {verdict.rate:.1%} of the sent pilot items "
            f"({verdict.rejected} of {verdict.sent}, failed items included) gave no accepted "
            f"caption (ceiling {_CAPTION_PILOT_CEILING:.0%}); the full run is NOT requested, "
            "report the rate to the user"
        )
        raise typer.Exit(EXIT_INCOMPLETE)
    typer.echo("  pilot within the ceiling: the full run may be requested from the user")


@caption_app.command("dry-run")
@_guarded
def caption_dry_run(
    index_name: Annotated[
        str | None,
        typer.Option("--index-name", help="The corpus to caption (default: the bench corpus)."),
    ] = None,
    pilot: Annotated[bool, typer.Option("--pilot", help="The 60-segment pilot (A-23).")] = False,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Count failed items of the partition again.")
    ] = False,
    caption_config: Annotated[
        Path | None,
        typer.Option("--caption-config", help="caption.yaml (default: the repository's)."),
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Estimate calls, tokens and USD of a caption run. Sends nothing, writes nothing.

    Scope: the rendered event_phase segments of the corpus (or, with --pilot, the 60-segment pilot
    drawn with seed tag 12). The model id comes from the er_annotate row of configs/providers.yaml,
    else from ER_MODEL_ID; the prices from the price file (the user fills it). Builds no provider
    and no guard.

    \b
    Exit codes:
      0  estimated
      1  error (no catalog, nothing to caption, unreadable price file, ...)
      2  usage error
      3  no price entry for gemini_api/<model>: no cost can be estimated
    """
    from robosearch.providers.api_guard import ApiPricesError
    from robosearch.schemas.er import ER_MODEL_ID

    corpus = _checked_name(
        index_name if index_name is not None else _default_corpus(), "index name"
    )
    settings = get_settings()
    lake = _open_lake(settings)
    cfg = _load_caption_cfg(caption_config)
    selection = _caption_selection(lake, cfg, corpus, pilot=pilot)
    note: str | None = None
    model = ER_MODEL_ID
    try:
        row = settings.load_providers().er_annotate
    except Exception as exc:  # a dry run never needs a readable providers file
        row = None
        note = f"providers config not readable ({type(exc).__name__}): using ER_MODEL_ID"
    if row is not None and row.model:
        model = row.model
    try:
        lookup = _table_lookup(prices)
    except ApiPricesError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    summary = _caption_dry_run(
        lake, _api_info(model, CAPTION_TASK), selection, cfg, lookup, retry_failed=retry_failed
    )
    if as_json:
        payload = dataclasses.asdict(summary)
        payload.update(
            exit_code=summary.exit_code,
            requires_user_confirmation=summary.requires_user_confirmation,
            scope_sha256=_scope_sha256(selection),
            pilot=pilot,
        )
        typer.echo(json.dumps(payload, sort_keys=True, default=str))
    else:
        typer.echo(_caption_header(corpus, selection, cfg, pilot=pilot))
        if note:
            typer.echo(f"  note: {note}")
        typer.echo(summary.render())
        if summary.cost_expected_usd is not None:
            typer.echo(
                "  confirm value (interactive run): --confirm-estimate "
                f"{summary.cost_expected_usd:.4f}"
            )
        if summary.cost_expected_batch_usd is not None:
            typer.echo(
                "  confirm value (--batch run, expected; the run prints the exact batch figure): "
                f"--confirm-estimate {summary.cost_expected_batch_usd:.4f}"
            )
        typer.echo("  dry run: no request was sent and nothing was written")
    if summary.exit_code:
        raise typer.Exit(summary.exit_code)


@caption_app.command("run")
@_guarded
def caption_run(
    index_name: Annotated[
        str | None,
        typer.Option("--index-name", help="The corpus to caption (default: the bench corpus)."),
    ] = None,
    pilot: Annotated[
        bool,
        typer.Option(
            "--pilot",
            help="The 60-segment pilot (A-23): exit 6 when more than 50 percent of its sent "
            "items (ok + failed) have no caption accepted by the post-check (A-39).",
        ),
    ] = False,
    batch: Annotated[
        bool, typer.Option("--batch", help="Submit as a Gemini batch job (half price, up to 48 h).")
    ] = False,
    mock: Annotated[
        bool,
        typer.Option("--mock", help="The ER mock tier: no key, no ledger, no API, no price."),
    ] = False,
    dry_run_only: Annotated[
        bool, typer.Option("--dry-run", help="Print the dry run and stop (sends nothing).")
    ] = False,
    max_usd: Annotated[
        float | None,
        typer.Option(
            "--max-usd",
            help="Stop before a request once this much was spent in the run (default: 1.25 x the "
            "estimate).",
        ),
    ] = None,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Ask failed segments of the partition again.")
    ] = False,
    max_polls: Annotated[
        int | None,
        typer.Option("--max-polls", min=1, help="With --batch: stop polling after N reads."),
    ] = None,
    confirm_estimate: Annotated[
        float | None,
        typer.Option(
            "--confirm-estimate",
            help="The user's approval of an estimate above $1 or 1,000 calls: the printed "
            "estimate in USD. Only the orchestrator passes it, after asking the user.",
        ),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Run directory id (default: the corpus name, +-pilot)."),
    ] = None,
    caption_config: Annotated[
        Path | None,
        typer.Option("--caption-config", help="caption.yaml (default: the repository's)."),
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    allow_api: Annotated[
        bool, typer.Option("--allow-api", help="Opt in to the paid API tier for this command.")
    ] = False,
) -> None:
    """Ask ER for a caption of every rendered event_phase segment of a corpus (task er_annotate).

    One request per segment, stored as a lake record of its own partition (er-cap-v1); a stored
    segment costs nothing, a killed run resumes. The captions are NOT checked or used here: the
    ADR-0004 post-check runs offline (`er caption report`) and when the overlay index is built
    (`robosearch index --caption-overlay er:<partition>`). A paid run needs --allow-api and an
    enabled er_annotate row, prints the dry run FIRST, and refuses above $1 or 1,000 calls unless
    --confirm-estimate equals the printed estimate. --mock needs none of that. --pilot runs the
    60-segment pilot and checks its rejection share 1 - accepted / (ok + failed) against the
    pre-registered ceiling of 50 percent (a failed item counts as not accepted, A-39).

    \b
    Exit codes:
      0  finished (failed segments, if any, are recorded and counted); a pilot within its ceiling
      1  error
      2  usage error
      3  no price entry: nothing was sent
      4  estimate above $1 or 1,000 calls, no matching --confirm-estimate
         (or a batch estimate above --max-usd): nothing was sent
      5  refused: api tier not allowed, or the er_annotate row is not enabled
      6  incomplete (--max-usd reached, batch pending or unanswered): rerun; or the pilot is above
         its ceiling (the full run is not requested)
    """
    if mock and batch:
        raise _usage("--mock and --batch are exclusive")
    _check_max_usd(max_usd)
    if max_polls is not None and not batch:
        raise _usage("--max-polls needs --batch")
    corpus = _checked_name(
        index_name if index_name is not None else _default_corpus(), "index name"
    )
    name = run_id if run_id is not None else f"{corpus}-pilot" if pilot else corpus
    with _allow_scope(allow_api and not mock) as settings:
        lake = _open_lake(settings)
        cfg = _load_caption_cfg(caption_config)
        if mock:
            selection = _caption_selection(lake, cfg, corpus, pilot=pilot)
            _caption_mock(
                lake, cfg, selection, corpus,
                pilot=pilot, dry_run_only=dry_run_only, retry_failed=retry_failed,
            )  # fmt: skip
            return
        providers, row = _paid_row(settings, CAPTION_TASK)
        selection = _caption_selection(lake, cfg, corpus, pilot=pilot)
        _caption_paid(
            settings,
            lake,
            providers,
            row,
            cfg,
            selection,
            corpus,
            pilot=pilot,
            prices=prices,
            batch=batch,
            dry_run_only=dry_run_only,
            retry_failed=retry_failed,
            max_usd=max_usd,
            max_polls=max_polls,
            confirm_estimate=confirm_estimate,
            run_id=name,
        )


def _caption_mock(
    lake: LakePaths,
    cfg: CaptionConfig,
    selection: CaptionSelection,
    corpus: str,
    *,
    pilot: bool,
    dry_run_only: bool,
    retry_failed: bool,
) -> None:
    captioner = _make_mock_captioner()
    try:
        info = captioner.info
        dry = _caption_dry_run(lake, info, selection, cfg, None, retry_failed=retry_failed)
        typer.echo(_caption_header(corpus, selection, cfg, pilot=pilot))
        typer.echo(dry.render())
        if dry_run_only:
            typer.echo("  dry run: no request was sent and nothing was written")
            return
        typer.echo("mock caption run (no key, no ledger, no network)")
        report = _run_caption_of(
            lake, captioner, selection, cfg, retry_failed=retry_failed, max_usd=None
        )
        _print_caption_run(report)
        if pilot:
            _check_pilot(lake, cfg, report.partition_id, selection)
    finally:
        captioner.close()


def _caption_paid(
    settings: Settings,
    lake: LakePaths,
    providers: ProvidersConfig,
    row: ProviderTaskConfig,
    cfg: CaptionConfig,
    selection: CaptionSelection,
    corpus: str,
    *,
    pilot: bool,
    prices: Path | None,
    batch: bool,
    dry_run_only: bool,
    retry_failed: bool,
    max_usd: float | None,
    max_polls: int | None,
    confirm_estimate: float | None,
    run_id: str,
) -> None:
    model = row.model or ""
    info = _api_info(model, CAPTION_TASK)
    guard = _make_guard(settings, providers, prices)
    summary = _caption_dry_run(
        lake, info, selection, cfg, _guard_lookup(guard), retry_failed=retry_failed
    )
    typer.echo(_caption_header(corpus, selection, cfg, pilot=pilot))
    typer.echo(summary.render())
    if summary.exit_code:
        raise _stop(
            summary.exit_code,
            f"no price entry for {_PROVIDER}/{model} in the price file: nothing was sent",
        )
    if dry_run_only:
        typer.echo(f"  confirm value: --confirm-estimate {summary.cost_expected_usd or 0.0:.4f}")
        typer.echo("  dry run: no request was sent and nothing was written")
        return
    partition_id = summary.partition_id
    if summary.n_to_call == 0:
        typer.echo("  nothing to ask: every selected segment is already in the lake")
        if pilot:
            _check_pilot(lake, cfg, partition_id, selection)
        return
    estimate = summary.cost_expected_usd or 0.0
    if batch:
        sink = _run_manifest_sink(settings, "captions", run_id)
        items, skipped = _caption_batch_items(lake, selection, cfg, info, retry_failed=retry_failed)
        if skipped:
            typer.echo(f"  skipped (nothing written): {dict(sorted(skipped.items()))}")
        runner = _make_batch(settings, row, guard, sink, task=CAPTION_TASK)
        _write_scope(settings, run_id, selection)
        _submit_items(
            runner,
            items,
            sink=sink,
            context={
                "kind": "caption",
                "index_name": corpus,
                "pilot": pilot,
                "retry_failed": retry_failed,
            },
            confirm_estimate=confirm_estimate,
            max_usd=max_usd,
            max_polls=max_polls,
            what="caption batch",
        )
        limit = _CACHE_HIT_LIMIT_USD
    else:
        _confirmation(
            needed=summary.requires_user_confirmation,
            estimate_usd=estimate,
            calls=summary.n_to_call,
            confirm=confirm_estimate,
            what="interactive caption run",
        )
        _write_scope(settings, run_id, selection)
        limit = max_usd if max_usd is not None else _SAFETY_FACTOR * estimate
        typer.echo(f"  spend limit --max-usd ${limit:.4f}")
    reasoner = _make_reasoner(settings, row, guard, task=CAPTION_TASK)
    try:
        budget = _Budget(guard.spent_usd, limit)
        try:
            report = _run_caption_of(
                lake, _BudgetedReasoner(reasoner, budget), selection, cfg,
                retry_failed=retry_failed, max_usd=limit,
            )  # fmt: skip
        except SpendLimitReached as exc:
            typer.echo(f"  STOPPED: {exc}; run the same command again to resume")
            raise typer.Exit(EXIT_INCOMPLETE) from None
        _print_caption_run(report)
        typer.echo(f"  spent this run: ${budget.spent():.4f} (ledger)")
        if report.stopped:
            typer.echo(f"  STOPPED: {report.stopped}; run the same command again to resume")
            raise typer.Exit(EXIT_INCOMPLETE)
    finally:
        reasoner.close()
    if pilot:
        _check_pilot(lake, cfg, partition_id, selection)


# --------------------------------------------------------------------------- er caption report
def _caption_report_payload(
    overlay: CaptionOverlay, *, corpus: str, n_scope: int, pilot: bool
) -> dict[str, Any]:
    import hashlib

    from robosearch.schemas.er import canonical_json_bytes

    identity = overlay.identity()
    body: dict[str, Any] = {
        "partition_id": overlay.partition.partition_id,
        "corpus": corpus,
        "pilot": pilot,
        "n_scope": n_scope,
        "overlay": identity,
    }
    body["digest"] = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    return body


@caption_app.command("report")
@_guarded
def caption_report(
    partition: Annotated[
        str, typer.Option("--partition", help="Partition id <model-slug>__er-cap-v1__<hash8>.")
    ] = "",
    index_name: Annotated[
        str | None,
        typer.Option("--index-name", help="The corpus that was captioned (default: bench corpus)."),
    ] = None,
    pilot: Annotated[
        bool, typer.Option("--pilot", help="Only the episodes of the 60-segment pilot.")
    ] = False,
    caption_config: Annotated[
        Path | None,
        typer.Option("--caption-config", help="caption.yaml (default: the repository's)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
) -> None:
    """Run the ADR-0004 post-check on the stored caption records of one partition. Offline.

    Reads the ER records of ONE partition and the annotation files, applies the post-check in code
    (rules R1 to R9 and Q0 to Q5) and prints the record counts, the rejection rate, the hard
    contradictions, the counts per rule and the overlay identity (partition, model, digests). The
    report digest is a sha256 of the canonical report: no timestamps, no paths, no secrets. It
    never builds a provider, a guard or a client, and writes nothing.

    \b
    Exit codes:
      0  report printed
      1  error (no records of the partition, a partition of another prompt version, ...)
      2  usage error (malformed partition id)
    """
    from robosearch.pipeline.er_caption import load_caption_overlay
    from robosearch.schemas.er import parse_partition_id

    if not partition:
        raise _usage("--partition is required")
    try:
        parse_partition_id(partition)
    except ValueError as exc:
        raise _usage(str(exc)) from exc
    corpus = _checked_name(
        index_name if index_name is not None else _default_corpus(), "index name"
    )
    settings = get_settings()
    lake = _open_lake(settings)
    cfg = _load_caption_cfg(caption_config)
    selection = _caption_selection(lake, cfg, corpus, pilot=pilot)
    overlay = load_caption_overlay(lake, partition, selection.episode_ids, cfg)
    payload = _caption_report_payload(
        overlay, corpus=corpus, n_scope=len(selection.targets), pilot=pilot
    )
    if as_json:
        typer.echo(json.dumps(payload, sort_keys=True))
        return
    stats = overlay.stats
    typer.echo(f"partition: {partition}")
    typer.echo(
        f"corpus {corpus}{' (pilot episodes)' if pilot else ''}: {len(selection.targets)} "
        f"segment(s) in scope, {stats.episodes_with_record} of {stats.episodes_requested} "
        f"episode(s) with a record"
    )
    typer.echo(
        f"records: {stats.items} item(s), ok {stats.items_ok}, failed {stats.items_failed} "
        f"{dict(stats.failed_by_class)}, segment missing {stats.segment_missing}"
    )
    typer.echo(
        f"post-check: checked {stats.checked}, accepted {stats.accepted}, rejected "
        f"{stats.rejected} (rate {stats.rejection_rate:.1%}), hard contradictions "
        f"{stats.hard_rejected}"
    )
    for rule, count in sorted(stats.rejected_by_rule.items()):
        typer.echo(f"  rule {rule}: {count}")
    identity = payload["overlay"]
    typer.echo(
        f"overlay identity: model {identity['model']}, prompt {identity['prompt_version']}, "
        f"options {identity['options_sha256'][:12]}, captions {identity['captions']}"
    )
    typer.echo(f"  records sha256 {identity['records_sha256']}")
    typer.echo(f"  overlay sha256 {identity['overlay_sha256']}")
    typer.echo(f"  config sha256 {identity['config_sha256']}")
    typer.echo(f"report digest: {payload['digest']}")


# --------------------------------------------------------------------------- batch collect: rebuild
def _rebuild_items(
    settings: Settings,
    providers: ProvidersConfig,
    row: ProviderTaskConfig,
    guard: ApiGuard,
    task: str,
    context: Mapping[str, Any],
    *,
    bench_config: Path | None,
) -> list[BatchItem]:
    """The items of a batch job, rebuilt from the ``batch_context`` of its run (no provider)."""
    del providers
    kind = context.get("kind")
    expected = {
        BENCH_TASK: ("bench",),
        JUDGE_TASK: ("judge",),
        AUDIT_TASK: ("audit", "caption"),  # the audit and the caption run share er_annotate
    }.get(task, ())
    if kind not in expected:
        raise _stop(EXIT_ERROR, f"the batch context ({kind!r}) does not belong to task {task!r}")
    model = row.model or ""
    if kind == "bench":
        from robosearch.pipeline.er_bench import collect_batch_items

        spec_name = str(context["spec"])
        prep = _prepare(
            settings,
            index_name=str(context["index_name"]),
            bench_config=bench_config,
            pilot=spec_name == "pilot",
            ablation=None if spec_name in {"full", "pilot"} else spec_name,
            paid=True,
        )
        planner = cast("EmbodiedReasoner", _RequestPlanner(_api_info(model)))
        runner = _make_runner(prep, planner, source=prep.source, t0=prep.t0, spend_probe=None)
        return collect_batch_items(
            runner, prep.spec, pairs=prep.pairs, retry_failed=bool(context.get("retry_failed"))
        )
    lake = _open_lake(settings)
    info = _api_info(model, task)
    if kind == "judge":
        from robosearch.ltr._labels.er_judge import ERVariant, open_er_cache

        sample = context.get("sample")
        args = _JudgeArgs(
            variant=str(context["variant"]),
            queries=str(context["queries"]),
            pairs=None if context.get("pairs") is None else str(context["pairs"]),
            overlap_view=str(context["overlap_view"]),
            sample=None if sample is None else int(sample),
            retry_failed=bool(context.get("retry_failed")),
        )
        config = _judge_config(row, retry_failed=args.retry_failed)
        pairs, _, _ = _build_pairs(settings, lake, args, with_events=True)
        variant = cast("ERVariant", args.variant)
        cache = open_er_cache(variant, info, root=settings.labels_dir / "tier2", config=config)
        items, _ = _judge_batch_items(pairs, variant, cache, _make_media(lake), config, model=model)
        return items
    if kind == "caption":
        caption_cfg = _load_caption_cfg(None)
        caption_selection = _caption_selection(
            lake, caption_cfg, str(context["index_name"]), pilot=bool(context.get("pilot"))
        )
        caption_items, _ = _caption_batch_items(
            lake,
            caption_selection,
            caption_cfg,
            info,
            retry_failed=bool(context.get("retry_failed")),
        )
        return caption_items
    cfg = _load_audit_config(None)
    selection = _audit_selection(lake, cfg, str(context["index_name"]))
    items, _ = _audit_batch_items(
        lake,
        selection,
        _audit_source(lake),
        _make_media(lake),
        cfg,
        info,
        retry_failed=bool(context.get("retry_failed")),
    )
    del guard
    return items


# =========================================================================== er agent (E1)
# ADR-0023 A-18, A-19, A-21, A-24, A-25 (task P7-E2c). The paired experiment "an ER agent with and
# without RoboSearch tools" over fresh simulated tasks. ``agent_app`` is registered last so that the
# commands above keep their place in ``er --help``.
if TYPE_CHECKING:
    from robosearch.agentic.config import AgentConfig
    from robosearch.agentic.estimate import RunEstimate, TokenModel
    from robosearch.agentic.harness import RunSummary
    from robosearch.providers.base import ERAgentReasoner

AGENT_TASK: Final[str] = "er_agent"
AGENT_ROW_NOT_ENABLED: Final[str] = "er_agent row is not enabled in configs/providers.yaml (P7-E5a)"
"""Printed (stderr, exit 5) when a paid agent run finds no ``er_agent`` row: the row's absence IS
the kill switch of E1 and E2 (A-19), the orchestrator adds it at the approval of the pilot."""
_AGENT_RUN_PREFIX: Final[str] = "er-agent-"
_CONFIRM_USD: Final[float] = 1.0
_CONFIRM_CALLS: Final[int] = 1000
_STOPS_RESUMABLE: Final[frozenset[str]] = frozenset(
    {
        "stop_file",
        "max_usd",
        "max_total_calls",
        "budget_exceeded",
        "provider_unavailable",
        "invalid_call_rate",
        "cost_multiple",
    }
)

agent_app = typer.Typer(
    name="agent",
    help="E1: the paired agent experiment (an ER agent with and without the RoboSearch tools): "
    "review the prompts, estimate, run and report. Simulation only.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
er_app.add_typer(agent_app, name="agent")


# --------------------------------------------------------------------------- the seams
def _agent_token_model(config: AgentConfig) -> TokenModel:
    """The token coefficients of ``tokens.yaml`` (``er_agent`` section, estimates)."""
    from robosearch.agentic.config import ATTEMPT_RESOLUTION
    from robosearch.agentic.estimate import TokenModel
    from robosearch.providers.gemini_robotics import load_token_config

    del config
    width, _, height = ATTEMPT_RESOLUTION.partition("x")
    tokens = load_token_config()
    return TokenModel(
        image_tokens=tokens.image_tokens(height=int(height), width=int(width)),
        chars_per_token=tokens.chars_per_token,
        tool_declaration_tokens=tokens.agent_tool_declaration_tokens,
        history_growth_tokens_per_turn=tokens.agent_history_growth_tokens_per_turn,
        input_safety_factor=tokens.input_safety_factor,
    )


def _agent_corpus(
    settings: Settings, lake: LakePaths, config: AgentConfig
) -> tuple[frozenset[str], dict[str, Any]]:
    """Scene digests of every catalog episode (the fresh-scene check) and the manifest block."""
    from robosearch.agentic.wiring import corpus_info, corpus_scene_digests
    from robosearch.storage.catalog import Catalog

    del settings
    found = corpus_scene_digests(lake, Catalog(lake))
    return found.digests, dict(corpus_info(config, found, index_name=config.tools.corpus_run_id))


def _open_agent_tools(settings: Settings, lake: LakePaths, config: AgentConfig) -> Any:
    """The open corpus of the tools (``toolbox_for`` and ``close``): the local index of
    ``tools.corpus_run_id`` read-only, a real orchestrator, the catalog."""
    from robosearch.agentic.wiring import open_corpus_tools

    return open_corpus_tools(
        lake=lake, index_path=settings.index_dir / config.tools.corpus_run_id, config=config
    )


def _agent_sim(lake: LakePaths) -> Any:
    """The attempt runner, reference runner and initial-frame source of a real run: the spawned
    attempt client of ``sim.attempt`` behind the agentic adapter. The loop process never imports
    ``mujoco``; every rollout and render runs in a spawned worker."""
    from robosearch.agentic.adapter import SimAttemptAdapter
    from robosearch.sim.attempt import SpawnedAttemptRunner

    return SimAttemptAdapter(SpawnedAttemptRunner(lake))


def _make_vault(lake: LakePaths) -> Any:
    from robosearch.storage.agent_store import SealedOutcomeVault

    return SealedOutcomeVault(lake)


def _make_agent_reasoner(
    settings: Settings, row: ProviderTaskConfig, guard: ApiGuard
) -> ERAgentReasoner:
    """The paid agent-turn reasoner of the ``er_agent`` row: ``GeminiRobotics`` behind the guard
    (the same construction as every other ER stage)."""
    return cast("ERAgentReasoner", _make_reasoner(settings, row, guard, task=AGENT_TASK))


def _make_mock_agent() -> ERAgentReasoner:
    """The ER mock of ``er_agent`` (a scripted, deterministic agent policy)."""
    from robosearch.providers.factory import build_provider
    from robosearch.settings import ProviderTaskConfig, Tier

    row = ProviderTaskConfig(tier=Tier.MOCK, provider="mock")
    return cast("ERAgentReasoner", build_provider(AGENT_TASK, row))


# --------------------------------------------------------------------------- shared helpers
def _agent_cfg(path: Path | None) -> AgentConfig:
    from robosearch.agentic.config import AgentConfigError, load_agent_config

    try:
        return load_agent_config(path)
    except AgentConfigError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc


def _check_max_calls(max_total_calls: int | None) -> None:
    if max_total_calls is not None and max_total_calls < 1:
        raise _usage("--max-total-calls must be a positive integer")


def _agent_run_name(config: AgentConfig, run_id: str | None, *, mock: bool) -> str:
    default = config.version.removeprefix(_AGENT_RUN_PREFIX) + ("-mock" if mock else "")
    return _checked_name(run_id if run_id is not None else default, "run id")


def _agent_run_dir(settings: Settings, name: str) -> Path:
    """``data/runs/er-agent-<run id>``; nothing is created here."""
    return settings.runs_dir / f"{_AGENT_RUN_PREFIX}{name}"


def _check_run_dir(run_dir: Path, *, resume: bool) -> None:
    """A run directory is continued only on purpose (``--resume``)."""
    exists = (run_dir / "manifest.json").is_file()
    if exists and not resume:
        raise _usage(
            f"the run directory {run_dir.name!r} already holds a run; pass --resume to continue "
            "it or choose another --run-id"
        )
    if resume and not exists:
        raise _usage(f"--resume: there is no run {run_dir.name!r} to continue")


def _check_resume_manifest(run_dir: Path, config: AgentConfig, partition_id: str) -> None:
    """``--resume`` refuses a run of another prompt set or partition (A-36), exit 2, before any
    reasoner, worker or tool is built."""
    from robosearch.agentic.harness import ResumeMismatchError, check_run_manifest

    path = run_dir / "manifest.json"
    if not path.is_file():
        return
    try:
        check_run_manifest(json.loads(path.read_text(encoding="utf-8")), config, partition_id)
    except ResumeMismatchError as exc:
        raise _usage(f"--resume refused: {exc}") from exc


@dataclass(frozen=True, slots=True)
class _AgentQuote:
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    digest8: str


@dataclass(frozen=True, slots=True)
class _AgentPlan:
    """What a run will do and cost: the selected variant and the two reference variants."""

    config: AgentConfig
    run_name: str
    run_dir: Path
    pilot: bool
    model: str
    partition_id: str
    quote: _AgentQuote | None
    selected: RunEstimate
    full: RunEstimate
    pilot_estimate: RunEstimate

    @property
    def estimate_usd_per_pair(self) -> float | None:
        return self.selected.usd_per_pair

    def default_max_usd(self) -> float | None:
        total = self.selected.total_usd
        return None if total is None else self.config.stops.max_usd_multiple * total

    def default_max_calls(self) -> int:
        return math.ceil(self.config.stops.max_calls_multiple * self.selected.total_calls)

    def needs_confirmation(self) -> bool:
        usd = self.selected.remaining_usd
        return (usd is not None and usd > _CONFIRM_USD) or (
            self.selected.remaining_calls > _CONFIRM_CALLS
        )


def _agent_plan(
    config: AgentConfig,
    *,
    run_name: str,
    run_dir: Path,
    pilot: bool,
    model: str,
    provider: str,
    revision: str | None,
    lookup: Callable[[str, str], PriceQuote | None] | None,
) -> _AgentPlan:
    from robosearch.agentic.config import build_partition
    from robosearch.agentic.estimate import completed_pairs, run_estimate

    found = None if lookup is None else lookup(_PROVIDER, model)
    quote = (
        None
        if found is None
        else _AgentQuote(found.input_usd_per_mtok, found.output_usd_per_mtok, found.digest8)
    )
    tokens = _agent_token_model(config)
    done = completed_pairs(run_dir)

    def estimate(pairs: int) -> RunEstimate:
        return run_estimate(
            config,
            tokens,
            pairs=pairs,
            done_pairs=min(done, pairs),
            input_usd_per_mtok=None if quote is None else quote.input_usd_per_mtok,
            output_usd_per_mtok=None if quote is None else quote.output_usd_per_mtok,
        )

    full = estimate(config.experiment.n_tasks)
    pilot_estimate = estimate(config.experiment.pilot_pairs)
    partition = build_partition(config, provider=provider, model=model, revision=revision)
    return _AgentPlan(
        config=config,
        run_name=run_name,
        run_dir=run_dir,
        pilot=pilot,
        model=model,
        partition_id=partition.partition_id,
        quote=quote,
        selected=pilot_estimate if pilot else full,
        full=full,
        pilot_estimate=pilot_estimate,
    )


def _usd(value: float | None) -> str:
    return "n/a (no price)" if value is None else f"${value:.4f}"


def _estimate_lines(label: str, est: RunEstimate) -> list[str]:
    return [
        f"  {label}: {est.pairs} pair(s), {est.total_calls} call(s), "
        f"input {est.input_tokens_per_pair * est.pairs} tok, "
        f"output {est.output_tokens_per_pair * est.pairs} tok, {_usd(est.total_usd)}"
        + (f"; {est.done_pairs} pair(s) already done" if est.done_pairs else "")
    ]


def _plan_lines(plan: _AgentPlan, *, mock: bool) -> list[str]:
    from robosearch.agentic.config import prompt_set_sha256

    cfg, est = plan.config, plan.selected
    lines = [
        f"agent experiment {cfg.version}: {cfg.experiment.n_tasks} task instance(s), arms N and T "
        f"(S is free), pilot = the first {cfg.experiment.pilot_pairs} pair(s); "
        f"prompt set sha256 {prompt_set_sha256(cfg)[:12]}",
        f"  model {plan.model}, partition {plan.partition_id}"
        + (" (mock tier: no key, no ledger, no price)" if mock else ""),
        f"  run {plan.run_name}: variant {'pilot' if plan.pilot else 'full'}",
    ]
    for arm in (est.arm_n, est.arm_t):
        lines.append(
            f"  arm {arm.arm.upper()}: {arm.turns} turn(s)/episode, input {arm.input_tokens} tok, "
            f"output {arm.output_tokens} tok, {_usd(est.usd(arm))} per episode"
        )
    lines.append(
        f"  per pair: {est.calls_per_pair} call(s), input {est.input_tokens_per_pair} tok, "
        f"output {est.output_tokens_per_pair} tok, {_usd(est.usd_per_pair)} "
        f"(A-21 reference ${cfg.budget.expected_usd_per_pair:.3f}, "
        f"{cfg.budget.expected_calls_per_pair} calls)"
    )
    lines += _estimate_lines("pilot", plan.pilot_estimate)
    lines += _estimate_lines("full ", plan.full)
    lines.append(
        f"  estimate_usd_per_pair {_usd(plan.estimate_usd_per_pair)}; this run will spend about "
        f"{_usd(est.remaining_usd)} on {est.remaining_calls} call(s) "
        f"({est.remaining_pairs} pair(s))"
    )
    max_usd = plan.default_max_usd()
    lines.append(
        f"  --max-usd default {cfg.stops.max_usd_multiple:g} x estimate = {_usd(max_usd)}, "
        f"--max-total-calls default {cfg.stops.max_calls_multiple:g} x estimate = "
        f"{plan.default_max_calls()}"
    )
    lines.append(
        f"  pre-registered stop after {cfg.stops.check_after_pairs} pair(s): invalid-call rate "
        f"> {cfg.stops.max_invalid_call_rate:.0%} or mean cost per pair > "
        f"{cfg.stops.max_cost_multiple:g} x estimate"
    )
    if plan.quote is not None:
        lines.append(f"  prices sha256 {plan.quote.digest8} (configs/api_prices.yaml)")
    lines.append(f"  STOP file: {plan.run_dir / 'STOP'} (checked before every model turn)")
    return lines


def _plan_payload(plan: _AgentPlan) -> dict[str, Any]:
    def block(est: RunEstimate) -> dict[str, Any]:
        return {
            "pairs": est.pairs,
            "done_pairs": est.done_pairs,
            "calls": est.total_calls,
            "remaining_calls": est.remaining_calls,
            "input_tokens": est.input_tokens_per_pair * est.pairs,
            "output_tokens": est.output_tokens_per_pair * est.pairs,
            "usd": est.total_usd,
            "remaining_usd": est.remaining_usd,
            "usd_per_pair": est.usd_per_pair,
            "arms": {
                a.arm: {
                    "turns": a.turns,
                    "input_tokens": a.input_tokens,
                    "output_tokens": a.output_tokens,
                    "usd": est.usd(a),
                }
                for a in (est.arm_n, est.arm_t)
            },
        }

    return {
        "version": plan.config.version,
        "model": plan.model,
        "partition_id": plan.partition_id,
        "run_id": plan.run_name,
        "variant": "pilot" if plan.pilot else "full",
        "estimate_usd_per_pair": plan.estimate_usd_per_pair,
        "max_usd_default": plan.default_max_usd(),
        "max_total_calls_default": plan.default_max_calls(),
        "requires_user_confirmation": plan.needs_confirmation(),
        "prices_sha256_8": None if plan.quote is None else plan.quote.digest8,
        "pilot": block(plan.pilot_estimate),
        "full": block(plan.full),
    }


def _heavy_lock_notice(run_name: str, *, pilot: bool) -> str:
    return (
        "  note: the run renders attempts (spawned workers) and holds the machine for its whole "
        "duration: the orchestrator wraps it, e.g. `uv run python scripts/heavy_lock.py -- uv run "
        f"robosearch er agent run {'--pilot ' if pilot else ''}--run-id {run_name} ...` "
        "(ROBOSEARCH_WORKERS=2)"
    )


# --------------------------------------------------------------------------- er agent prompts
@agent_app.command("prompts")
@_guarded
def agent_prompts(
    agent_config: Annotated[
        Path | None,
        typer.Option("--agent-config", help="er_agent.yaml (default: the repository's)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the prompt set as JSON.")] = False,
) -> None:
    """Print the prompt set of the experiment and its sha256, for review before the pilot.

    The system instruction, the task prompt (arm N, and arm T with its one extra sentence), the
    loop's own messages, the goal sentence of every scenario and the six tool descriptions with the
    digest of their argument schemas. A changed word is a new prompt version, a new partition and
    discarded pilot data (A-21 "No effect peeking"). Reads the config only: no provider, no lake.

    \b
    Exit codes:
      0  printed
      1  error (the config cannot be read or is inconsistent)
    """
    from robosearch.agentic.config import prompt_set_sha256

    cfg = _agent_cfg(agent_config)
    digest = prompt_set_sha256(cfg)
    declarations = cfg.all_declarations()
    if as_json:
        body = {
            "version": cfg.version,
            "prompt_set_sha256": digest,
            "prompts": cfg.prompts.model_dump(mode="json"),
            "descriptions": dict(cfg.tools.descriptions),
            "tool_schema_sha256": {d.name: d.schema_sha256 for d in declarations},
            "limits": cfg.limits.model_dump(mode="json"),
            "generation": cfg.generation.model_dump(mode="json"),
        }
        typer.echo(json.dumps(body, sort_keys=True, ensure_ascii=False))
        return
    p = cfg.prompts
    example = cfg.task_prompt(
        arm="t",
        robot_model="franka_panda",
        task_type="pick_and_place",
        target_shape="box",
        goal_sentence=cfg.goal_sentence("pick_and_place", "box"),
    )
    typer.echo(f"prompt set {cfg.version}")
    typer.echo(f"  limits: {cfg.limits.model_dump(mode='json')}")
    typer.echo(f"  generation: {cfg.generation.model_dump(mode='json')}")
    typer.echo("\n[system instruction]\n" + " ".join(p.system_instruction.split()))
    typer.echo(
        "\n[task prompt, arm N] (placeholders in braces)\n" + " ".join(p.task_prompt.split())
    )
    typer.echo("\n[task prompt, arm T] = arm N + one sentence\n  + " + p.tool_sentence)
    typer.echo("\n[example, arm T, pick_and_place on franka_panda]\n" + " ".join(example.split()))
    typer.echo("\n[goal sentences]")
    for name in sorted(p.goal_sentences):
        typer.echo(f"  {name}: {p.goal_sentences[name]}")
    typer.echo("\n[loop messages]")
    for name in (
        "forced_finish",
        "no_call_reminder",
        "attempt_result",
        "tool_budget_exhausted",
        "no_attempts_left",
        "extra_call_ignored",
        "bad_attempt_index",
        "finish_result",
        "finish_no_attempt",
        "empty_model_text",
    ):
        typer.echo(f"  {name}: {getattr(p, name)}")
    typer.echo("\n[tool descriptions] (schema digest of the arguments in brackets)")
    for decl in declarations:
        typer.echo(f"  {decl.name} [{decl.schema_sha256[:12]}]: {decl.description}")
    typer.echo(f"\nprompt set sha256: {digest}")


# --------------------------------------------------------------------------- er agent dry-run
@agent_app.command("dry-run")
@_guarded
def agent_dry_run(
    pilot: Annotated[
        bool, typer.Option("--pilot", help="Select the 6-pair pilot (A-25 E5a).")
    ] = False,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Run id; pairs already done in it are not counted again."),
    ] = None,
    agent_config: Annotated[
        Path | None,
        typer.Option("--agent-config", help="er_agent.yaml (default: the repository's)."),
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the estimate as JSON.")] = False,
) -> None:
    """Estimate calls, tokens and USD of an agent run per arm and in total. Sends nothing.

    Prints the pilot (6 pairs) and the full (100 pairs) variants, the per-pair estimate that the
    pre-registered cost stop uses (estimate_usd_per_pair), the default --max-usd and
    --max-total-calls (1.25 x the estimate) and the corpus the tools read. The coefficients come
    from configs/pipeline/er/tokens.yaml (er_agent section) and the arm shapes of the A-21 budget
    in er_agent.yaml; the prices from the price file. The model id comes from the er_agent row of
    configs/providers.yaml, else from ER_MODEL_ID: the row is NOT needed (its absence is the kill
    switch of the paid run). Builds no provider and no guard; writes nothing.

    \b
    Exit codes:
      0  estimated
      1  error (unreadable config or price file, ...)
      2  usage error
      3  no price entry for gemini_api/<model>: calls and tokens are printed, no cost
    """
    from robosearch.providers.api_guard import ApiPricesError
    from robosearch.schemas.er import ER_MODEL_ID

    settings = get_settings()
    cfg = _agent_cfg(agent_config)
    name = _agent_run_name(cfg, run_id, mock=False)
    note: str | None = None
    model = ER_MODEL_ID
    try:
        row = settings.load_providers().er_agent
    except Exception as exc:  # a dry run never needs a readable providers file
        row = None
        note = f"providers config not readable ({type(exc).__name__}): using ER_MODEL_ID"
    if row is not None and row.model:
        model = row.model
    try:
        lookup = _table_lookup(prices)
    except ApiPricesError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    plan = _agent_plan(
        cfg,
        run_name=name,
        run_dir=_agent_run_dir(settings, name),
        pilot=pilot,
        model=model,
        provider=_PROVIDER,
        revision=None,
        lookup=lookup,
    )
    corpus_line: str
    try:
        digests, info = _agent_corpus(settings, _open_lake(settings), cfg)
        corpus_line = (
            f"  corpus {cfg.tools.corpus_run_id}: {info['episodes']} episode(s), "
            f"{len(digests)} scene digest(s), set sha256 {str(info['scene_digests_sha256'])[:12]}"
            + (f", {info['unreadable']} unreadable" if info["unreadable"] else "")
        )
    except Exception as exc:  # the estimate does not need the corpus
        info = {}
        corpus_line = f"  corpus {cfg.tools.corpus_run_id}: unavailable ({type(exc).__name__})"
    row_state = "enabled" if row is not None else "NOT enabled (the kill switch: paid runs refuse)"
    if as_json:
        payload = _plan_payload(plan)
        payload["corpus"] = info
        payload["er_agent_row"] = row is not None
        typer.echo(json.dumps(payload, sort_keys=True, default=str))
    else:
        for line in _plan_lines(plan, mock=False):
            typer.echo(line)
        typer.echo(corpus_line)
        typer.echo(f"  er_agent row of configs/providers.yaml: {row_state}")
        if note:
            typer.echo(f"  note: {note}")
        if plan.selected.remaining_usd is not None:
            typer.echo(
                "  confirm value: --confirm-estimate "
                f"{plan.selected.remaining_usd:.4f}"
                + ("" if plan.needs_confirmation() else " (not needed: below $1 and 1,000 calls)")
            )
        typer.echo(_heavy_lock_notice(name, pilot=pilot))
        typer.echo("  dry run: no request was sent and nothing was written")
    if plan.quote is None:
        typer.echo(
            f"error: no price entry for {_PROVIDER}/{model} in the price file: no cost can be "
            "estimated",
            err=True,
        )
        raise typer.Exit(EXIT_NO_PRICE)


# --------------------------------------------------------------------------- er agent run
def _agent_summary_lines(summary: RunSummary, config: AgentConfig) -> list[str]:
    rate = summary.invalid_call_rate
    return [
        f"run: status {summary.status}"
        + (f" ({summary.stop_reason})" if summary.stop_reason else "")
        + f", pairs done {summary.pairs_done}/{summary.pairs_total} "
        f"(excluded {summary.pairs_excluded}), episodes {summary.episodes}",
        f"  model turns {summary.turns}, failed {summary.invalid_turns} "
        f"(invalid-call rate {'n/a' if rate is None else f'{rate:.1%}'} = failed turns / model "
        f"turns), live calls {summary.calls}, spent ${summary.usd:.4f}",
        f"  prompt {config.version}; no success rate is shown here (A-21 no effect peeking): "
        "`er agent report` computes it once the run is complete",
    ]


def _finish_agent_run(summary: RunSummary, config: AgentConfig, run_dir: Path) -> None:
    from robosearch.agentic.status import StatusError, mechanics_lines, run_status

    for line in _agent_summary_lines(summary, config):
        typer.echo(line)
    # the mechanics numbers (A-38): reported, never an automatic stop, never an outcome
    try:
        mech = run_status(run_dir, config)["mechanics"]
    except StatusError:  # a harness that wrote no manifest (a test double) has nothing to report
        mech = None
    if mech is not None:
        for line in mechanics_lines(cast("Mapping[str, Any]", mech)):
            typer.echo(line)
    if summary.status == "stopped":
        reason = summary.stop_reason or "unknown"
        if reason == "leakage_audit":
            raise _stop(
                EXIT_ERROR,
                "leakage audit found a violation: the run is INVALID (see audit.jsonl in the run "
                "directory); do not resume it",
            )
        if reason == "provider_unavailable":
            typer.echo(
                "  the provider could not be used (ledger, key, model or service): nothing was "
                "excluded and no turn was recorded; fix it and run the same command with --resume"
            )
        typer.echo(f"  STOPPED: {reason}; run the same command with --resume to continue")
        if reason in {"invalid_call_rate", "cost_multiple"}:
            typer.echo("  this is a pre-registered stop: resuming needs --override-stop")
        typer.echo(f"  run directory: {run_dir.name}")
        raise typer.Exit(EXIT_INCOMPLETE)


def _build_experiment(
    *,
    config: AgentConfig,
    run_name: str,
    run_dir: Path,
    lake: LakePaths,
    partition: Any,
    reasoner: Any,
    sim: Any,
    vault: Any,
    toolbox_factory: Callable[[Any, Any], Any],
    corpus_digests: frozenset[str],
    corpus_info: Mapping[str, Any],
    estimate_usd_per_pair: float | None,
    max_usd: float | None,
    max_total_calls: int | None,
    spent_usd: Callable[[], float] | None,
) -> Any:
    from robosearch.agentic.harness import AgentExperiment

    return AgentExperiment(
        config=config,
        run_id=run_name,
        run_dir=run_dir,
        lake=lake,
        partition=partition,
        reasoner=reasoner,
        runner=sim,
        reference_runner=sim,
        vault=vault,
        initial_frames=sim,
        toolbox_factory=toolbox_factory,
        corpus_digests=corpus_digests,
        corpus_info=corpus_info,
        estimate_usd_per_pair=estimate_usd_per_pair,
        max_usd=max_usd,
        max_total_calls=max_total_calls,
        spent_usd=spent_usd,
    )


@agent_app.command("run")
@_guarded
def agent_run(
    pilot: Annotated[
        bool, typer.Option("--pilot", help="Only the first 6 pairs (A-25 E5a).")
    ] = False,
    mock: Annotated[
        bool,
        typer.Option(
            "--mock",
            help="The ER mock tier and a fake simulator: no key, no ledger, no renderer, no price.",
        ),
    ] = False,
    real_sim: Annotated[
        bool,
        typer.Option(
            "--real-sim",
            help="With --mock: use the real spawned attempt workers (renders; heavy lock).",
        ),
    ] = False,
    max_usd: Annotated[
        float | None,
        typer.Option(
            "--max-usd",
            help="Stop before a model turn once this much was spent (finite; default: 1.25 x the "
            "estimate of the whole run).",
        ),
    ] = None,
    max_total_calls: Annotated[
        int | None,
        typer.Option(
            "--max-total-calls",
            min=1,
            help="Stop before a live model call once this many were made (default: 1.25 x the "
            "estimate of the whole run).",
        ),
    ] = None,
    confirm_estimate: Annotated[
        float | None,
        typer.Option(
            "--confirm-estimate",
            help="The user's approval of an estimate above $1 or 1,000 calls: the printed "
            "estimate in USD. Only the orchestrator passes it, after asking the user.",
        ),
    ] = None,
    allow_api: Annotated[
        bool, typer.Option("--allow-api", help="Opt in to the paid API tier for this command.")
    ] = False,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Run id (default: v1, or v1-mock); data/runs/er-agent-<id>."),
    ] = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue the run directory of --run-id.")
    ] = False,
    override_stop: Annotated[
        bool,
        typer.Option(
            "--override-stop",
            help="Resume past a pre-registered stop (invalid-call rate, cost). Only the "
            "orchestrator, after reading the stop.",
        ),
    ] = False,
    agent_config: Annotated[
        Path | None,
        typer.Option("--agent-config", help="er_agent.yaml (default: the repository's)."),
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
) -> None:
    """Run (or resume) the paired agent experiment: arms N and T, then the scripted arm S.

    A paid run needs --allow-api and an enabled er_agent row, prints the dry run FIRST, and
    refuses above $1 or 1,000 calls unless --confirm-estimate equals the printed estimate (the
    estimate of the pairs this command will run). Only then are the reasoner, the attempt workers
    and the sealed-outcome reader built. The order is fixed: allow check, row check, dry run,
    price, confirmation, build. The experiment is resumable per turn (a killed run continues with
    --resume), stops cleanly when the STOP file of the run directory appears, at --max-usd or at
    --max-total-calls, and stops by itself after the first 12 pairs on a pre-registered rule
    (invalid-call rate above 30 percent of model turns, mean cost per pair above 1.5 x the
    estimate). The invalid-call rate is failed turns / model turns (A-21 said "of attempts"; A-33
    amends it). At the end it prints the same mechanics numbers as `er agent status` (a report,
    not an automatic stop). Only a failure of the attempt worker, after one retry, excludes a pair;
    a provider error stops the run (exit 6) and excludes nothing.
    --mock runs the whole harness on the ER mock with a fake simulator.

    \b
    Exit codes:
      0  finished (a pilot that ran its pairs, or a complete run)
      1  error (including a leakage audit violation: the run is invalid)
      2  usage error (bad option, a run directory that exists without --resume, a --resume
         whose manifest holds another prompt set or partition: use a new --run-id)
      3  no price entry for the ER model: nothing was sent
      4  estimate above $1 or 1,000 calls, no matching --confirm-estimate: nothing was sent
      5  refused: api tier not allowed, or the er_agent row is not enabled in
         configs/providers.yaml (the kill switch): nothing was sent
      6  incomplete but resumable: STOP file, --max-usd, --max-total-calls, the budget, the
         provider (ledger, key, model or service unusable: nothing is excluded), or a
         pre-registered stop (needs --override-stop to resume)
    """
    _check_max_usd(max_usd)
    _check_max_calls(max_total_calls)
    if real_sim and not mock:
        raise _usage(
            "--real-sim only applies to --mock (a paid run always uses the real simulator)"
        )
    with _allow_scope(allow_api and not mock) as settings:
        if mock:
            _agent_mock(
                settings, agent_config, pilot=pilot, real_sim=real_sim, max_usd=max_usd,
                max_total_calls=max_total_calls, run_id=run_id, resume=resume,
                override_stop=override_stop,
            )  # fmt: skip
            return
        providers, row = _agent_paid_row(settings)
        _agent_paid(
            settings, providers, row, agent_config, pilot=pilot, prices=prices, max_usd=max_usd,
            max_total_calls=max_total_calls, confirm_estimate=confirm_estimate, run_id=run_id,
            resume=resume, override_stop=override_stop,
        )  # fmt: skip


def _agent_paid_row(settings: Settings) -> tuple[ProvidersConfig, ProviderTaskConfig]:
    """Allow check, then the ``er_agent`` row check (the paid order's first two steps)."""
    from robosearch.settings import Tier

    try:
        settings.require_api_allowed(AGENT_TASK)
    except ApiNotAllowedError as exc:
        raise _refused(str(exc)) from exc
    providers = _load_providers(settings)
    row: ProviderTaskConfig | None = providers.er_agent
    if row is None:
        raise _refused(AGENT_ROW_NOT_ENABLED)
    if row.tier is not Tier.API or not row.model:
        raise _refused(
            f"the {AGENT_TASK} row has tier {row.tier.value!r}; a paid run needs tier api"
        )
    return providers, row


def _agent_mock(
    settings: Settings,
    agent_config: Path | None,
    *,
    pilot: bool,
    real_sim: bool,
    max_usd: float | None,
    max_total_calls: int | None,
    run_id: str | None,
    resume: bool,
    override_stop: bool,
) -> None:
    from robosearch.agentic.config import build_partition
    from robosearch.agentic.fakes import FakePhysics, FakeSim, FakeToolbox, FakeVault
    from robosearch.agentic.tools import EmptyToolbox

    cfg = _agent_cfg(agent_config)
    name = _agent_run_name(cfg, run_id, mock=True)
    run_dir = _agent_run_dir(settings, name)
    _check_run_dir(run_dir, resume=resume)
    reasoner = _make_mock_agent()
    info = reasoner.info
    plan = _agent_plan(
        cfg, run_name=name, run_dir=run_dir, pilot=pilot, model=info.model,
        provider=info.provider, revision=None, lookup=None,
    )  # fmt: skip
    for line in _plan_lines(plan, mock=True):
        typer.echo(line)
    _check_resume_manifest(run_dir, cfg, plan.partition_id)
    lake = _open_lake(settings)
    sim: Any
    vault: Any
    if real_sim:
        typer.echo(_heavy_lock_notice(name, pilot=pilot))
        sim, vault = _agent_sim(lake), _make_vault(lake)
    else:
        physics = FakePhysics()
        sim, vault = FakeSim(physics), FakeVault(physics)
    typer.echo(
        f"mock agent run (no key, no ledger, no network; "
        f"{'real attempt workers' if real_sim else 'fake simulator'})"
    )
    partition = build_partition(cfg, provider=info.provider, model=info.model, revision=None)
    declarations = cfg.search_declarations()

    def toolbox(task: Any, arm: Any) -> Any:
        del task
        return EmptyToolbox() if arm == "n" else FakeToolbox(declarations)

    experiment = _build_experiment(
        config=cfg, run_name=name, run_dir=run_dir, lake=lake, partition=partition,
        reasoner=reasoner, sim=sim, vault=vault, toolbox_factory=toolbox,
        corpus_digests=frozenset(), corpus_info={"mock": True},
        estimate_usd_per_pair=None, max_usd=max_usd, max_total_calls=max_total_calls,
        spent_usd=None,
    )  # fmt: skip
    try:
        summary = experiment.run(
            pairs=cfg.experiment.pilot_pairs if pilot else None, override_stop=override_stop
        )
    finally:
        reasoner.close()
    _finish_agent_run(summary, cfg, run_dir)


def _agent_paid(
    settings: Settings,
    providers: ProvidersConfig,
    row: ProviderTaskConfig,
    agent_config: Path | None,
    *,
    pilot: bool,
    prices: Path | None,
    max_usd: float | None,
    max_total_calls: int | None,
    confirm_estimate: float | None,
    run_id: str | None,
    resume: bool,
    override_stop: bool,
) -> None:
    from robosearch.agentic.config import build_partition

    cfg = _agent_cfg(agent_config)
    name = _agent_run_name(cfg, run_id, mock=False)
    run_dir = _agent_run_dir(settings, name)
    _check_run_dir(run_dir, resume=resume)
    model = row.model or ""
    lake = _open_lake(settings)
    try:
        digests, corpus = _agent_corpus(settings, lake, cfg)
    except Exception as exc:
        raise _stop(
            EXIT_ERROR,
            f"cannot read the corpus {cfg.tools.corpus_run_id!r} for the fresh-scene check: "
            f"{type(exc).__name__}: {exc}",
        ) from exc
    guard = _make_guard(settings, providers, prices)
    plan = _agent_plan(
        cfg, run_name=name, run_dir=run_dir, pilot=pilot, model=model, provider=_PROVIDER,
        revision=None, lookup=_guard_lookup(guard),
    )  # fmt: skip
    for line in _plan_lines(plan, mock=False):
        typer.echo(line)
    typer.echo(
        f"  corpus {cfg.tools.corpus_run_id}: {corpus['episodes']} episode(s), "
        f"{len(digests)} scene digest(s), set sha256 {str(corpus['scene_digests_sha256'])[:12]}"
        + (f", {corpus['unreadable']} unreadable" if corpus["unreadable"] else "")
    )
    typer.echo(_heavy_lock_notice(name, pilot=pilot))
    _check_resume_manifest(run_dir, cfg, plan.partition_id)
    if plan.quote is None:
        raise _stop(
            EXIT_NO_PRICE,
            f"no price entry for {_PROVIDER}/{model} in the price file: nothing was sent",
        )
    est = plan.selected
    if est.remaining_pairs == 0:
        typer.echo("  nothing to run: every pair of this variant is already done")
        return
    _confirmation(
        needed=plan.needs_confirmation(),
        estimate_usd=est.remaining_usd or 0.0,
        calls=est.remaining_calls,
        confirm=confirm_estimate,
        what="agent run",
    )
    default_usd = plan.default_max_usd()
    limit_usd = max_usd if max_usd is not None else default_usd
    limit_calls = max_total_calls if max_total_calls is not None else plan.default_max_calls()
    typer.echo(f"  spend limit --max-usd {_usd(limit_usd)}, --max-total-calls {limit_calls}")
    # only now: the paid reasoner, the attempt workers, the sealed-outcome reader and the tools
    reasoner = _make_agent_reasoner(settings, row, guard)
    tools: Any = None
    try:
        info = reasoner.info
        if (info.provider, info.model) != (_PROVIDER, model):
            raise _stop(
                EXIT_ERROR, "the built reasoner is not the one of the dry run (provider or model)"
            )
        partition = build_partition(
            cfg, provider=info.provider, model=info.model, revision=info.revision
        )
        if partition.partition_id != plan.partition_id:
            raise _stop(EXIT_ERROR, "the partition of the built reasoner differs from the dry run")
        tools = _open_agent_tools(settings, lake, cfg)
        budget = _Budget(guard.spent_usd, limit_usd if limit_usd is not None else math.inf)
        experiment = _build_experiment(
            config=cfg, run_name=name, run_dir=run_dir, lake=lake, partition=partition,
            reasoner=reasoner, sim=_agent_sim(lake), vault=_make_vault(lake),
            toolbox_factory=tools.toolbox_for, corpus_digests=digests, corpus_info=corpus,
            estimate_usd_per_pair=plan.estimate_usd_per_pair, max_usd=limit_usd,
            max_total_calls=limit_calls, spent_usd=budget.spent,
        )  # fmt: skip
        summary = experiment.run(
            pairs=cfg.experiment.pilot_pairs if pilot else None, override_stop=override_stop
        )
        typer.echo(f"  spent this run: ${budget.spent():.4f} (ledger)")
    finally:
        if tools is not None:
            tools.close()
        reasoner.close()
    _finish_agent_run(summary, cfg, run_dir)


# --------------------------------------------------------------------------- er agent report
@agent_app.command("report")
@_guarded
def agent_report(
    run_id: Annotated[
        str, typer.Option("--run-id", help="The run id (data/runs/er-agent-<id>).")
    ] = "",
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
    allow_partial: Annotated[
        bool,
        typer.Option(
            "--allow-partial", help="An interim view of an unfinished run (not for decision)."
        ),
    ] = False,
    agent_config: Annotated[
        Path | None,
        typer.Option("--agent-config", help="er_agent.yaml (default: the repository's)."),
    ] = None,
) -> None:
    """Report an agent run from stored artefacts only. Offline and deterministic.

    Reads the trace records of the run's partition (with their revealed outcomes), tasks.jsonl,
    reference.jsonl, costs.jsonl and the recorded request streams of the run directory; it builds
    no provider, no guard and no client, writes nothing, and never calls the API. The report digest
    is a sha256 of the canonical report (no timestamps, no paths, no secrets): the same files give
    the same digest. The leakage audit count must be 0; any other value invalidates the run. The
    report refuses to compute success rates until every pair is done or a stop fired (no effect
    peeking); --allow-partial prints them marked "interim, not for decision".

    \b
    Exit codes:
      0  report printed
      1  error (no such run, an unfinished run without --allow-partial, ...)
      2  usage error (--run-id missing or malformed)
    """
    from robosearch.agentic.report import ReportRefusedError, build_report, render_report

    if not run_id:
        raise _usage("--run-id is required")
    name = _checked_name(run_id, "run id")
    settings = get_settings()
    cfg = _agent_cfg(agent_config)
    run_dir = _agent_run_dir(settings, name)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise _stop(EXIT_ERROR, f"no run {name!r} (no manifest in {run_dir.name})")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    partition_id = str(manifest.get("partition_id"))
    try:
        report = build_report(
            config=cfg,
            lake=_open_lake(settings),
            partition_id=partition_id,
            run_dir=run_dir,
            allow_partial=allow_partial,
        )
    except ReportRefusedError as exc:
        raise _stop(EXIT_ERROR, f"{exc}") from exc
    if as_json:
        typer.echo(json.dumps(report, sort_keys=True, ensure_ascii=False))
        return
    typer.echo(render_report(report), nl=False)
    typer.echo(f"report digest: {report['digest']}")


# --------------------------------------------------------------------------- er agent status
@agent_app.command("status")
@_guarded
def agent_status(
    run_id: Annotated[
        str, typer.Option("--run-id", help="The run id (data/runs/er-agent-<id>).")
    ] = "",
    as_json: Annotated[bool, typer.Option("--json", help="Print the status as JSON.")] = False,
    agent_config: Annotated[
        Path | None,
        typer.Option("--agent-config", help="er_agent.yaml (default: the repository's)."),
    ] = None,
) -> None:
    """Progress, cost and mechanics of an agent run. Offline; never an outcome (A-38).

    Reads only the run directory (manifest, cost lines, excluded and reference rows, the journals
    of the episodes still in flight): no provider, no guard, no lake, no sealed file. It prints the
    pairs done, excluded and remaining, the live calls and USD so far, the cost per pair, the
    invalid-call rate, the tool-use counts per arm and the state of the pre-registered stop. The
    invalid-call rate is failed turns / model turns (a turn whose status is not ok); a call refused
    by a limit is counted apart. A-21 said "of attempts"; A-33 amends it to "of model turns". It
    shows no outcome, no success rate and no efficacy number (A-21 "No effect peeking"); use
    `er agent report` once the run is complete.

    \b
    Exit codes:
      0  status printed
      1  error (no such run, unreadable files)
      2  usage error (--run-id missing or malformed)
    """
    from robosearch.agentic.status import StatusError, run_status, status_lines

    if not run_id:
        raise _usage("--run-id is required")
    name = _checked_name(run_id, "run id")
    settings = get_settings()
    cfg = _agent_cfg(agent_config)
    try:
        status = run_status(_agent_run_dir(settings, name), cfg)
    except StatusError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    if as_json:
        typer.echo(json.dumps(status, sort_keys=True, ensure_ascii=False))
        return
    for line in status_lines(status):
        typer.echo(line)


# =========================================================================== er plan (E2, P7-E4c)
if TYPE_CHECKING:
    from robosearch.pipeline.er_plan import Pass0Runner, PlanConfig, PlanDryRun
    from robosearch.sim._pass1.config import Pass1Config

PLAN_TASK: Final[str] = AGENT_TASK
"""The plan stage is paid by the ``er_agent`` row (its absence is the kill switch, A-19)."""
_PLAN_CORPUS: Final[str] = "bench-erplan"
_PLAN_RUN_PREFIX: Final[str] = "er-plan-"
_PLAN_PROCEDURE: Final[str] = (
    "Staged corpus procedure (`robosearch corpus build bench-erplan` without --stage is refused: "
    "Pass 1 would look incomplete, only the slots with an accepted plan become episodes): "
    "(1) `robosearch er plan run` (Pass 0 renders the t=0 frames lazily inside it, then the plan "
    "stage); then, each under the heavy lock, "
    "(2) `uv run python scripts/heavy_lock.py -- uv run robosearch corpus build bench-erplan "
    "--stage pass1 [--target-accepted N]` (N = the --target-accepted of the plan run, default "
    "300), (3) the same command with `--stage pass2`; then "
    "(4) `robosearch annotate --run-id bench-erplan` and "
    "(5) `robosearch index --run-id bench-erplan --backend local --index-name bench-erplan`."
)

plan_app = typer.Typer(
    name="plan",
    help="E2: the ER plan stage of the ER-planned corpus bench-erplan (Pass 0 frame -> ER -> lift "
    "and checks -> plan records): estimate, run and report. Simulation only.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
er_app.add_typer(plan_app, name="plan")


# --------------------------------------------------------------------------- the seams
def _plan_cfg(path: Path | None) -> PlanConfig:
    from robosearch.pipeline.er_plan import DEFAULT_PLAN_CONFIG_PATH, load_plan_config

    try:
        return load_plan_config(DEFAULT_PLAN_CONFIG_PATH if path is None else path)
    except Exception as exc:
        raise _stop(EXIT_ERROR, f"plan config: {type(exc).__name__}: {exc}") from exc


def _plan_corpus(path: Path | None) -> Pass1Config:
    """The Pass 1 part of the corpus file (``configs/sim/bench-erplan.yaml``): the slots."""
    from robosearch.sim.corpus import load_corpus_config

    try:
        return load_corpus_config(_PLAN_CORPUS if path is None else path).pass1
    except Exception as exc:
        raise _stop(EXIT_ERROR, f"corpus config: {type(exc).__name__}: {exc}") from exc


def _plan_pass0_runner(
    settings: Settings, lake: LakePaths, pass1: Pass1Config, plan_cfg: PlanConfig
) -> Pass0Runner:
    """The real Pass 0 runner (spawned render workers; the caller holds the heavy lock). A slot
    whose frame is stored and fresh costs nothing."""
    from robosearch.pipeline.er_plan import make_pass0_runner

    return make_pass0_runner(pass1, lake, plan_cfg, max_workers=settings.workers)


def _plan_run_dir(settings: Settings, name: str) -> Path:
    return settings.runs_dir / f"{_PLAN_RUN_PREFIX}{name}"


def _plan_model(settings: Settings) -> tuple[str, str | None]:
    """``(model id, note)``: the ``er_agent`` row's model, else ER_MODEL_ID (a dry run and a report
    never need the row, nor a readable providers file)."""
    from robosearch.schemas.er import ER_MODEL_ID

    try:
        row = settings.load_providers().er_agent
    except Exception as exc:
        return (
            ER_MODEL_ID,
            f"providers config not readable ({type(exc).__name__}): using ER_MODEL_ID",
        )
    return (row.model if row is not None and row.model else ER_MODEL_ID), None


def _plan_heavy_notice(run_name: str) -> str:
    return (
        "  note: Pass 0 renders the t=0 frames of the slots that have none (spawned render "
        "workers) and holds the machine while it does: the orchestrator wraps the run, e.g. `uv "
        f"run python scripts/heavy_lock.py -- uv run robosearch er plan run --run-id {run_name} "
        "...` (ROBOSEARCH_WORKERS=2)"
    )


def _plan_dry_lines(dry: PlanDryRun) -> list[str]:
    lines = dry.render().splitlines()
    if dry.requires_user_confirmation:
        lines.append(
            "  the paid run needs the user's approval: the orchestrator asks, then passes "
            "--confirm-estimate"
        )
    return lines


def _plan_print_report(report: Any) -> None:
    """The run report: counts, accepted and rejected plans per scenario with the visit order (A-30,
    printed by ``PlanRunReport.render``), the partition and, when the stage finished, the next
    steps of the staged corpus procedure."""
    typer.echo(report.render())
    if not report.accepted_by_scenario:
        typer.echo(f"  visit order: {report.visit_order}")
    typer.echo(f"partition: {report.partition_id}")
    if report.stopped == "exhausted" and report.n_accepted < report.target_accepted:
        typer.echo(
            f"  note: every slot was visited and only {report.n_accepted} of "
            f"{report.target_accepted} plans were accepted; the corpus has that many episodes"
        )
    if report.stopped == "max_usd":
        typer.echo("  STOPPED: --max-usd reached; run the same command again to resume")
    else:
        typer.echo(f"  next: {_PLAN_PROCEDURE}")


# --------------------------------------------------------------------------- er plan dry-run
@plan_app.command("dry-run")
@_guarded
def plan_dry_run(
    target_accepted: Annotated[
        int | None,
        typer.Option(
            "--target-accepted", min=1, help="Stop at this many accepted plans (default: 300)."
        ),
    ] = None,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Count failed items of the partition again.")
    ] = False,
    plan_config: Annotated[
        Path | None, typer.Option("--plan-config", help="plan.yaml (default: the repository's).")
    ] = None,
    corpus_config: Annotated[
        Path | None,
        typer.Option(
            "--corpus-config", help="Corpus YAML with the slots (default: bench-erplan.yaml)."
        ),
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the estimate as JSON.")] = False,
) -> None:
    """Estimate calls, tokens and USD of the ER plan stage (worst case: every slot). Sends nothing.

    Two requests per candidate slot (400 slots: 800 calls, about $4.3 at $2 / $10 per Mtok; the
    stage stops at 300 accepted plans, so a run asks for fewer). The model id comes from the
    er_agent row of configs/providers.yaml, else from ER_MODEL_ID: the row is NOT needed (its
    absence is the kill switch of the paid run); the prices from the price file. Needs no Pass 0
    frame, builds no provider and no guard, writes nothing. A paid run needs the user's approval
    above $1 or 1,000 calls (--confirm-estimate with the printed estimate, passed by the
    orchestrator) and the trust policy file (version >= 1).

    Staged corpus procedure (`robosearch corpus build bench-erplan` without --stage is refused:
    Pass 1 would look incomplete): `robosearch er plan run` (Pass 0 and the plan stage), then
    `uv run python scripts/heavy_lock.py -- uv run robosearch corpus build bench-erplan --stage
    pass1 [--target-accepted N]` and the same with `--stage pass2`, then `robosearch annotate
    --run-id bench-erplan` and `robosearch index --run-id bench-erplan --backend local --index-name
    bench-erplan`.

    \b
    Exit codes:
      0  estimated
      1  error (unreadable config or price file, ...)
      2  usage error
      3  no price entry for gemini_api/<model>: calls and tokens are printed, no cost
    """
    from robosearch.pipeline.er_plan import dry_run_plans
    from robosearch.providers.api_guard import ApiPricesError

    settings = get_settings()
    cfg = _plan_cfg(plan_config)
    pass1 = _plan_corpus(corpus_config)
    model, note = _plan_model(settings)
    try:
        lookup = _table_lookup(prices)
    except ApiPricesError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    dry = dry_run_plans(
        _open_lake(settings), pass1, _api_info(model, PLAN_TASK), plan_config=cfg,
        price_lookup=lookup, target_accepted=target_accepted, retry_failed=retry_failed,
    )  # fmt: skip
    if as_json:
        payload = dataclasses.asdict(dry)
        payload.update(
            exit_code=dry.exit_code, requires_user_confirmation=dry.requires_user_confirmation
        )
        typer.echo(json.dumps(payload, sort_keys=True, default=str))
    else:
        for line in _plan_dry_lines(dry):
            typer.echo(line)
        if dry.cost_expected_usd is not None:
            typer.echo(
                f"  confirm value: --confirm-estimate {dry.cost_expected_usd:.4f}"
                + ("" if dry.requires_user_confirmation else " (not needed: below $1)")
            )
        if note:
            typer.echo(f"  note: {note}")
        typer.echo(_plan_heavy_notice(_PLAN_CORPUS))
        typer.echo("  dry run: no request was sent and nothing was written")
    if dry.exit_code:
        typer.echo(
            f"error: no price entry for {_PROVIDER}/{model} in the price file: no cost can be "
            "estimated",
            err=True,
        )
        raise typer.Exit(dry.exit_code)


# --------------------------------------------------------------------------- er plan run
@plan_app.command("run")
@_guarded
def plan_run(
    mock: Annotated[
        bool,
        typer.Option(
            "--mock",
            help="The ER mock with the ground-truth scene oracle: no key, no guard, no ledger, "
            "no price.",
        ),
    ] = False,
    target_accepted: Annotated[
        int | None,
        typer.Option(
            "--target-accepted", min=1, help="Stop at this many accepted plans (default: 300)."
        ),
    ] = None,
    max_usd: Annotated[
        float | None,
        typer.Option(
            "--max-usd",
            help="Stop before a request once this much was spent (finite; default: 1.25 x the "
            "estimate).",
        ),
    ] = None,
    confirm_estimate: Annotated[
        float | None,
        typer.Option(
            "--confirm-estimate",
            help="The user's approval of an estimate above $1 or 1,000 calls: the printed "
            "estimate in USD. Only the orchestrator passes it, after asking the user.",
        ),
    ] = None,
    allow_api: Annotated[
        bool, typer.Option("--allow-api", help="Opt in to the paid API tier for this command.")
    ] = False,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Ask the failed items of the partition again.")
    ] = False,
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run-id",
            help="Run id (default: bench-erplan, or bench-erplan-mock); data/runs/er-plan-<id>.",
        ),
    ] = None,
    plan_config: Annotated[
        Path | None, typer.Option("--plan-config", help="plan.yaml (default: the repository's).")
    ] = None,
    corpus_config: Annotated[
        Path | None,
        typer.Option(
            "--corpus-config", help="Corpus YAML with the slots (default: bench-erplan.yaml)."
        ),
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
) -> None:
    """Run (or resume) the ER plan stage: Pass 0 frame, two ER requests, lift, checks, plan record.

    A paid run needs --allow-api, an enabled er_agent row and the trust policy file
    (configs/pipeline/er/trust_policy.yaml, version >= 1; without it the run is refused before
    anything is built), prints the dry run FIRST, and refuses above $1 or 1,000 calls (400 slots:
    800 calls, about $4.3) unless --confirm-estimate equals the printed estimate. Only then are the
    reasoner, the plan runner and the Pass 0 runner built. The order is fixed: allow check, row
    check, trust policy, dry run, price, confirmation, build. The run is resumable (stored items
    are never asked again), stops at --target-accepted accepted plans or when the slots are
    exhausted, and at --max-usd (exit 6). Pass 0 renders the t=0 frames lazily in spawned workers
    (the orchestrator wraps the paid run in scripts/heavy_lock.py). --mock answers with the true
    target positions (no key, no ledger); it renders only the frames that are missing.

    The slots are visited in scenario round robin (plan.yaml selection.visit_order); the report
    prints the accepted and rejected plans per scenario and the visit order.

    Staged corpus procedure (`robosearch corpus build bench-erplan` without --stage is refused:
    Pass 1 would look incomplete, only the slots with an accepted plan become episodes): this
    command (Pass 0 and the plan stage); then, each under `uv run python scripts/heavy_lock.py --`,
    `robosearch corpus build bench-erplan --stage pass1 [--target-accepted N]` (N = this command's
    --target-accepted, default 300) and `robosearch corpus build bench-erplan --stage pass2`; then
    `robosearch annotate --run-id bench-erplan` and `robosearch index --run-id bench-erplan
    --backend local --index-name bench-erplan`.

    \b
    Exit codes:
      0  finished (target reached or every slot visited)
      1  error (unreadable config, changed wording, a stored record that does not fit, ...)
      2  usage error (bad option)
      3  no price entry for the ER model: nothing was sent
      4  estimate above $1 or 1,000 calls, no matching --confirm-estimate: nothing was sent
      5  refused: api tier not allowed, the er_agent row is not enabled in
         configs/providers.yaml (the kill switch), or the trust policy file is missing or invalid:
         nothing was sent
      6  incomplete but resumable: stopped at --max-usd
    """
    _check_max_usd(max_usd)
    with _allow_scope(allow_api and not mock) as settings:
        if mock:
            _plan_mock(
                settings, plan_config, corpus_config, target_accepted=target_accepted,
                retry_failed=retry_failed, run_id=run_id,
            )  # fmt: skip
            return
        providers, row = _agent_paid_row(settings)
        _plan_paid(
            settings, providers, row, plan_config, corpus_config, prices=prices,
            target_accepted=target_accepted, max_usd=max_usd, confirm_estimate=confirm_estimate,
            retry_failed=retry_failed, run_id=run_id,
        )  # fmt: skip


def _plan_mock(
    settings: Settings,
    plan_config: Path | None,
    corpus_config: Path | None,
    *,
    target_accepted: int | None,
    retry_failed: bool,
    run_id: str | None,
) -> None:
    from robosearch.pipeline.er_bench import RunDir
    from robosearch.pipeline.er_plan import PlanRunner, SceneOracle, dry_run_plans
    from robosearch.providers.mock_er import MockEmbodiedReasoner
    from robosearch.sim.pass0 import pass0_slots

    cfg = _plan_cfg(plan_config)
    pass1 = _plan_corpus(corpus_config)
    name = _checked_name(run_id if run_id is not None else f"{_PLAN_CORPUS}-mock", "run id")
    lake = _open_lake(settings)
    reasoner = MockEmbodiedReasoner(SceneOracle(lake, pass0_slots(pass1), cfg), task=PLAN_TASK)
    try:
        dry = dry_run_plans(
            lake, pass1, reasoner.info, plan_config=cfg, target_accepted=target_accepted,
            retry_failed=retry_failed,
        )  # fmt: skip
        for line in _plan_dry_lines(dry):
            typer.echo(line)
        if dry.n_pass0_missing:
            typer.echo(_plan_heavy_notice(name))
        typer.echo(
            "mock plan run with the ground-truth scene oracle (no key, no ledger, no network)"
        )
        runner = PlanRunner(
            lake, pass1, reasoner, plan_config=cfg,
            pass0_runner=_plan_pass0_runner(settings, lake, pass1, cfg),
        )  # fmt: skip
        report = runner.run(
            target_accepted=target_accepted, retry_failed=retry_failed,
            run_dir=RunDir(_plan_run_dir(settings, name)),
        )  # fmt: skip
    finally:
        reasoner.close()
    _plan_print_report(report)


def _plan_paid(
    settings: Settings,
    providers: ProvidersConfig,
    row: ProviderTaskConfig,
    plan_config: Path | None,
    corpus_config: Path | None,
    *,
    prices: Path | None,
    target_accepted: int | None,
    max_usd: float | None,
    confirm_estimate: float | None,
    retry_failed: bool,
    run_id: str | None,
) -> None:
    from robosearch.pipeline.er_bench import RunDir
    from robosearch.pipeline.er_plan import (
        PlanPreconditionError,
        PlanRunner,
        dry_run_plans,
        require_trust_policy_file,
    )

    cfg = _plan_cfg(plan_config)
    try:  # A-22: refuse before anything is built (the runner checks again before its first call)
        require_trust_policy_file(cfg.policy_file)
    except PlanPreconditionError as exc:
        raise _refused(str(exc)) from exc
    pass1 = _plan_corpus(corpus_config)
    name = _checked_name(run_id if run_id is not None else _PLAN_CORPUS, "run id")
    model = row.model or ""
    lake = _open_lake(settings)
    guard = _make_guard(settings, providers, prices)
    dry = dry_run_plans(
        lake, pass1, _api_info(model, PLAN_TASK), plan_config=cfg,
        price_lookup=_guard_lookup(guard), target_accepted=target_accepted,
        retry_failed=retry_failed,
    )  # fmt: skip
    for line in _plan_dry_lines(dry):
        typer.echo(line)
    typer.echo(_plan_heavy_notice(name))
    if dry.exit_code:
        raise _stop(
            dry.exit_code,
            f"no price entry for {_PROVIDER}/{model} in the price file: nothing was sent",
        )
    _confirmation(
        needed=dry.requires_user_confirmation,
        estimate_usd=dry.cost_expected_usd or 0.0,
        calls=dry.n_to_call,
        confirm=confirm_estimate,
        what="plan run",
    )
    limit = max_usd if max_usd is not None else dry.suggested_max_usd
    typer.echo(f"  spend limit --max-usd {_usd(limit)}")
    # only now: the paid reasoner, the plan runner and the real Pass 0 runner
    reasoner = _make_reasoner(settings, row, guard, task=PLAN_TASK)
    try:
        info = reasoner.info
        if (info.provider, info.model) != (_PROVIDER, model):
            raise _stop(
                EXIT_ERROR, "the built reasoner is not the one of the dry run (provider or model)"
            )
        runner = PlanRunner(
            lake, pass1, reasoner, plan_config=cfg, spend_probe=guard.spent_usd,
            pass0_runner=_plan_pass0_runner(settings, lake, pass1, cfg),
        )  # fmt: skip
        if runner.partition.partition_id != dry.partition_id:
            raise _stop(EXIT_ERROR, "the partition of the built reasoner differs from the dry run")
        before = guard.spent_usd()
        try:
            report = runner.run(
                target_accepted=target_accepted, max_usd=limit, retry_failed=retry_failed,
                run_dir=RunDir(_plan_run_dir(settings, name)),
            )  # fmt: skip
        except PlanPreconditionError as exc:
            raise _refused(str(exc)) from exc
        _plan_print_report(report)
        typer.echo(f"  spent this run: ${guard.spent_usd() - before:.4f} (ledger)")
    finally:
        reasoner.close()
    if report.stopped == "max_usd":
        raise typer.Exit(EXIT_INCOMPLETE)


# --------------------------------------------------------------------------- er plan report
def _write_plan_report(path: Path, data: bytes) -> bool:
    """Write ``data`` atomically; ``False`` when the identical file exists. A different file is an
    error (reports are never replaced silently)."""
    import os
    import tempfile

    if path.is_file():
        if path.read_bytes() == data:
            return False
        raise _stop(
            EXIT_ERROR,
            "a report with different bytes already exists for this partition; it is never "
            "overwritten (the records changed: move the old report aside first)",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".report.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True


@plan_app.command("report")
@_guarded
def plan_report(
    partition: Annotated[
        str | None,
        typer.Option(
            "--partition",
            help="Partition id <model-slug>__er-plan-v1__<hash8> (default: the partition of the "
            "ER model).",
        ),
    ] = None,
    mock: Annotated[
        bool,
        typer.Option("--mock", help="The partition of the ER mock (what `plan run --mock` wrote)."),
    ] = False,
    write: Annotated[
        bool,
        typer.Option("--write", help="Write report.json to data/reports/p7/er-plan/<partition>/."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json", help="Print the canonical report bytes (their sha256 is the digest)."
        ),
    ] = False,
    plan_config: Annotated[
        Path | None, typer.Option("--plan-config", help="plan.yaml (default: the repository's).")
    ] = None,
    corpus_config: Annotated[
        Path | None,
        typer.Option(
            "--corpus-config", help="Corpus YAML with the slots (default: bench-erplan.yaml)."
        ),
    ] = None,
) -> None:
    """Report the stored plan records of one partition. Offline and deterministic.

    Reads the ER and plan records of the lake only (no frames, no model, no guard, no client, no
    network): slots planned, accepted and rejected by reason, by scenario and robot, the
    diagnostics (pick on the true target, wrong object in cluttered_pick, place in the target
    region, the pick's xy error), model calls and tokens, the accepted and rejected plans per
    scenario with the visit order of plan.yaml, and the sha256 of the records. The same
    records give the same bytes and digest. --write stores the bytes under
    data/reports/p7/er-plan/<partition>/report.json and refuses to replace a file whose bytes
    differ. Success after execution and the paired comparison belong to P7-E6.

    \b
    Exit codes:
      0  report printed
      1  error (no plan record of the partition, a report with other bytes exists, ...)
      2  usage error (malformed partition id, --partition with --mock)
    """
    from robosearch.pipeline.er_plan import evaluate_plans
    from robosearch.providers.mock_er import MockEmbodiedReasoner
    from robosearch.schemas.er import parse_partition_id

    if partition is not None and mock:
        raise _usage("--partition and --mock are exclusive")
    settings = get_settings()
    cfg = _plan_cfg(plan_config)
    pass1 = _plan_corpus(corpus_config)
    if partition is not None:
        try:
            parse_partition_id(partition)
        except ValueError as exc:
            raise _usage(str(exc)) from exc
        pid = partition
    else:
        from robosearch.pipeline._er.requests import load_prompt_set
        from robosearch.pipeline.er_plan import plan_partition

        info = (
            MockEmbodiedReasoner(None, task=PLAN_TASK).info
            if mock
            else _api_info(_plan_model(settings)[0], PLAN_TASK)
        )
        pid = plan_partition(info, load_prompt_set(), cfg).partition_id
    if _PARTITION_DIR.fullmatch(pid) is None:
        raise _usage(f"partition {pid!r} is not a plain token")
    evaluation = evaluate_plans(_open_lake(settings), pass1, pid, plan_config=cfg)
    if evaluation.body.get("n_planned") == 0:
        raise _stop(
            EXIT_ERROR,
            f"no plan record of partition {pid} in the slots of the corpus (run `er plan run` "
            "first, or pass --partition)",
        )
    data = evaluation.to_bytes()
    if write:
        path = settings.reports_dir / "p7" / "er-plan" / pid / "report.json"
        _write_plan_report(path, data)
    if as_json:
        typer.echo(data.decode("utf-8"), nl=False)
        return
    typer.echo(evaluation.render())
    typer.echo(f"  visit order: {evaluation.body.get('visit_order')}")
    typer.echo(f"report digest: {evaluation.digest}")
    if write:
        typer.echo(f"written: data/reports/p7/er-plan/{pid}/report.json")


# --------------------------------------------------------------------------- er media-eval
MEDIA_TASK: Final[str] = "media_query"
"""The media evaluation is paid by the ``media_query`` row (ADR-0023 D-6, D-11)."""
_TAG_MEDIA: Final[int] = 13
"""D-4 tag of the media-evaluation sample: the next free tag (agent 10 and 11, caption pilot 12)."""
_MEDIA_N_DEFAULT: Final[int] = 60

media_eval_app = typer.Typer(
    name="media-eval",
    help="P7-D3a: evaluate the media query (ER reads one keyframe per sampled episode; accuracy "
    "against the physics ground truth, the mapper under each trust policy, end-to-end hit rate, "
    "latency, fallbacks). run (paid or --mock), e2e (local replay), report (offline).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
er_app.add_typer(media_eval_app, name="media-eval")


def _media_eval_config(seed_tag: int, frame_fraction: float) -> MediaEvalConfig:
    from robosearch.api.media_frames import MediaEvalConfig

    try:
        return MediaEvalConfig(tag=seed_tag, frame_fraction=frame_fraction)
    except ValueError as exc:
        raise _usage(str(exc)) from exc


def _media_config() -> MediaConfig:
    from robosearch.search.media_query import default_media_config

    return default_media_config()


def _media_keyframes(lake: LakePaths, ev: MediaEvalConfig) -> KeyframeSource:
    """The stored keyframes of the lake (a seam: tests replace it)."""
    from robosearch.api.media_frames import LakeKeyframeSource

    return LakeKeyframeSource(_make_media(lake), camera=ev.camera, fraction=ev.frame_fraction)


def _media_truth_source(lake: LakePaths, candidates: Sequence[AuditCandidate]) -> TruthSource:
    from robosearch.api.media_eval import LakeTruthSource

    return LakeTruthSource(lake, candidates)


def _media_decoder() -> MediaDecoder | None:
    """``None``: the route's own ffmpeg decoder (a seam: tests pass a pure-numpy one)."""
    return None


def _media_current_policy() -> TrustPolicy | None:
    """The repository's trust policy as the media route loads it (``None``: fail closed)."""
    from robosearch.api.media_search import load_trust_policy

    return load_trust_policy()


def _media_families(
    lake: LakePaths, corpus: str, episode_ids: Sequence[str]
) -> Mapping[str, frozenset[str]]:
    """``episode id -> the episode ids of its variation family`` (itself included) for the sampled
    episodes that have one (a seam). A family is ``episode.controller_params.variation_family_id``
    of ``ground_truth.json``; its members are searched over EVERY episode of the corpus, rendered
    or not, because the index holds them all. Read-only."""
    from robosearch.storage.catalog import Catalog
    from robosearch.storage.uri import read_bytes

    def family_of(episode_id: str) -> str | None:
        try:
            doc: object = json.loads(read_bytes(str(lake.ground_truth(episode_id))))
        except (FileNotFoundError, ValueError):
            return None
        top: Mapping[str, Any] = cast("Mapping[str, Any]", doc) if isinstance(doc, dict) else {}
        episode = cast("Mapping[str, Any]", top.get("episode") or {})
        params = cast("Mapping[str, Any]", episode.get("controller_params") or {})
        value = params.get("variation_family_id")
        return value if isinstance(value, str) and value else None

    wanted = {e: f for e in episode_ids if (f := family_of(e)) is not None}
    if not wanted:
        return {}
    members: dict[str, set[str]] = {f: set() for f in set(wanted.values())}
    for row in Catalog(lake).query_episodes(run_id=corpus):
        fam = family_of(row.episode_id)
        if fam in members:
            members[fam].add(row.episode_id)
    return {e: frozenset(members[f] | {e}) for e, f in wanted.items()}


def _media_embedder(settings: Settings) -> ImageTextEmbedder:
    """The real image-text embedder of the ``video_embed`` row (a seam). Builds the provider only
    (no index, no catalog: the weights load at the first ``embed_images``)."""
    from robosearch.providers.factory import build_provider

    providers = _load_providers(settings)
    return cast(
        "ImageTextEmbedder",
        build_provider("video_embed", providers.video_embed, device=settings.device),
    )


def _media_env(
    settings: Settings, corpus: str, *, image_embedder: ImageTextEmbedder | None
) -> tuple[E2EEnvironment, Callable[[], None]]:
    """The query side of ``corpus``: the index and its orchestrator, with ``image_embedder`` (the
    cache reader of an ``embed`` run, or ``None`` for ``--no-image-embedding``) as the image-text
    embedder (a seam). Opening the index takes its writer lock: stop the API server first. No
    model is loaded in this process."""
    from robosearch.api.media_eval import E2EEnvironment
    from robosearch.api.state import build_default_services
    from robosearch.schemas import ManifestMismatchError

    try:
        services = build_default_services(
            settings, index_name=corpus, image_embedder=image_embedder
        )
    except FileNotFoundError as exc:
        raise _stop(EXIT_ERROR, f"no index named {corpus!r} under the index directory") from exc
    except ManifestMismatchError as exc:
        raise _stop(EXIT_ERROR, f"the index {corpus!r} does not match this code: {exc}") from exc
    env = E2EEnvironment(
        orchestrator=services.orchestrator,
        manifest=services.backend.manifest(),
        image_embedder=image_embedder,
    )
    return env, services.close


def _media_run_name(corpus: str, n: int, ev: MediaEvalConfig, run_id: str | None) -> str:
    return _checked_name(run_id if run_id is not None else f"{corpus}-n{n}-t{ev.tag}", "run id")


def _media_run_path(settings: Settings, name: str) -> Path:
    return settings.runs_dir / f"er-media-eval-{name}"


def _media_sample(
    lake: LakePaths, corpus: str, n: int, ev: MediaEvalConfig
) -> tuple[MediaSample, Sequence[AuditCandidate]]:
    """The seeded stratified sample of the rendered episodes of ``corpus`` (and its pool)."""
    from robosearch.api.media_eval import MediaEvalError, draw_media_sample

    candidates, n_unreadable = _audit_candidates(lake, corpus)
    if not candidates:
        raise _stop(
            EXIT_ERROR,
            f"no rendered episode of corpus {corpus!r} can be sampled "
            f"({n_unreadable} without readable labels or annotation)",
        )
    try:
        sample = draw_media_sample(candidates, corpus=corpus, n=n, seed=ev.seed, tag=ev.tag)
    except MediaEvalError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    return sample, candidates


def _media_header(sample: MediaSample) -> str:
    return (
        f"media-eval corpus {sample.corpus}: sample of {len(sample.episode_ids)} of "
        f"{sample.pool_size} rendered episode(s), seed {sample.seed} tag {sample.tag}, "
        f"sample digest {sample.digest()[:12]}"
    )


def _media_write_sample(run_dir: RunDir, sample: MediaSample) -> None:
    """``sample.json`` of the run directory; another sample under the same run id is an error."""
    fresh = json.loads(json.dumps(sample.to_json()))
    old = run_dir.read_json("sample.json")
    if old is None:
        run_dir.write_json("sample.json", fresh)
    elif old != fresh:
        raise _stop(
            EXIT_ERROR,
            "the run directory holds another sample (other n, seed, tag or corpus data): "
            "use another --run-id",
        )


def _print_media_run(report: Any) -> None:
    typer.echo(
        f"media-eval run partition {report.partition_id}: {report.n_selected} episode(s) "
        f"selected, {report.n_already_done} done before, called {report.n_called} "
        f"(ok {report.n_ok}, failed {report.n_failed})"
    )
    if report.skipped:
        counts: dict[str, int] = {}
        for _, reason in report.skipped:
            counts[reason] = counts.get(reason, 0) + 1
        typer.echo(f"  skipped (nothing written): {dict(sorted(counts.items()))}")
    if report.n_failed:
        typer.echo("  failed items are recorded with their class; --retry-failed asks them again")
    typer.echo(f"partition: {report.partition_id}")


def _media_e2e_pass(
    settings: Settings,
    lake: LakePaths,
    sample: MediaSample,
    partition_id: str,
    ev: MediaEvalConfig,
    run_dir: RunDir,
    *,
    embed: bool,
) -> None:
    """Replay the stored parses through the real search path under every policy (no API)."""
    from robosearch.api.media_embed import (
        CACHE_FILE,
        CachedImageEmbedder,
        EmbeddingCache,
        EmbeddingCacheError,
    )
    from robosearch.api.media_eval import policies_of, run_end_to_end
    from robosearch.search.media_query import MediaEmbedUnavailableError

    embedder: CachedImageEmbedder | None = None
    if embed:
        try:
            embedder = CachedImageEmbedder(EmbeddingCache.load(run_dir.path / CACHE_FILE))
        except EmbeddingCacheError as exc:
            raise _stop(
                EXIT_ERROR, f"{exc} (or pass --no-image-embedding to leave the visual leg out)"
            ) from exc
    env, close = _media_env(settings, sample.corpus, image_embedder=embedder)
    try:
        try:
            report = run_end_to_end(
                lake,
                sample,
                partition_id,
                _media_keyframes(lake, ev),
                env,
                policies_of(_media_current_policy()),
                run_dir,
                config=ev,
                decoder=_media_decoder(),
                families=_media_families(lake, sample.corpus, sample.episode_ids),
            )
        except MediaEmbedUnavailableError as exc:
            cause = exc.__cause__
            detail = str(cause) if isinstance(cause, EmbeddingCacheError) else str(exc)
            raise _stop(EXIT_ERROR, f"image embedding failed closed: {detail}") from exc
    finally:
        close()
    typer.echo(
        f"media-eval e2e partition {partition_id}: {report.n_episodes} episode(s), embedding "
        f"{report.embedding}"
        + ("" if embedder is None else f" (cache {embedder.cache_sha256[:12]})")
        + f", searched {report.n_run}, done before {report.n_done_before}, "
        f"search errors {report.n_errors}"
    )
    if report.embedding == "none":
        typer.echo(
            "  --no-image-embedding: the visual leg is absent, so the hit rates measure the "
            "filters and words of the plan only"
        )


@media_eval_app.command("run")
@_guarded
def media_eval_run(
    index_name: Annotated[
        str, typer.Option("--index-name", help="The corpus (index) name, e.g. bench-diverse.")
    ] = "bench-diverse",
    n: Annotated[
        int, typer.Option("--n", min=1, help="Sample size (rendered episodes, stratified, seeded).")
    ] = _MEDIA_N_DEFAULT,
    seed_tag: Annotated[
        int, typer.Option("--seed-tag", min=0, help="Seed tag of SeedSequence(7001, (TAG,)).")
    ] = _TAG_MEDIA,
    frame_fraction: Annotated[
        float,
        typer.Option(
            "--frame-fraction", help="Keyframe position in the episode: 0 first, 1 last, 0.5 mid."
        ),
    ] = 0.5,
    mock: Annotated[
        bool,
        typer.Option(
            "--mock", help="The ER mock with the ground-truth oracle: no key, no ledger, no API."
        ),
    ] = False,
    mock_blind: Annotated[
        bool, typer.Option("--mock-blind", help="With --mock: hash-seeded answers, no oracle.")
    ] = False,
    dry_run_only: Annotated[
        bool, typer.Option("--dry-run", help="Print the dry run and stop (sends nothing).")
    ] = False,
    max_usd: Annotated[
        float | None,
        typer.Option(
            "--max-usd",
            help="Stop before a request once this much was spent in the run (default: 1.25 x the "
            "estimate).",
        ),
    ] = None,
    retry_failed: Annotated[
        bool, typer.Option("--retry-failed", help="Ask failed episodes of the partition again.")
    ] = False,
    confirm_estimate: Annotated[
        float | None,
        typer.Option(
            "--confirm-estimate",
            help="The user's approval of an estimate above $1 or 1,000 calls: the printed "
            "estimate in USD. Only the orchestrator passes it, after asking the user.",
        ),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Run directory id (default: <corpus>-n<N>-t<TAG>)."),
    ] = None,
    prices: Annotated[
        Path | None,
        typer.Option("--prices", help="Price file (default: configs/api_prices.yaml)."),
    ] = None,
    end_to_end: Annotated[
        bool,
        typer.Option(
            "--end-to-end",
            help="After the parse run, replay the stored parses through the search path "
            "(opens the index; needs the vectors of `er media-eval embed`, or "
            "--no-image-embedding).",
        ),
    ] = False,
    no_image_embedding: Annotated[
        bool,
        typer.Option(
            "--no-image-embedding",
            help="With --end-to-end: skip SigLIP2 (no visual leg; the plan's filters and words "
            "only).",
        ),
    ] = False,
    allow_api: Annotated[
        bool, typer.Option("--allow-api", help="Opt in to the paid API tier for this command.")
    ] = False,
) -> None:
    """Ask ER to read one stored keyframe per sampled episode (task media_query).

    Samples n rendered episodes of the corpus (balanced over scenario, shape, robot and outcome,
    SeedSequence(7001, spawn_key=(13,))), takes the third_person_cam frame nearest to the middle
    of each, and sends the request the media route sends for an uploaded image (prompt
    media-parse-v1; no episode id and no parameter of the source episode). One lake record per
    episode (a repeated episode costs nothing, a killed run resumes); labels are never touched.
    A paid run needs --allow-api and an enabled media_query row, prints the dry run FIRST
    (calls, tokens by tokens.yaml, USD by the price file, the confirm value), and refuses above
    $1 or 1,000 calls unless --confirm-estimate equals the printed estimate. --mock needs none of
    that. --dry-run stops after the estimate. Read the result with `er media-eval report`.

    \b
    Exit codes:
      0  finished (failed episodes, if any, are recorded and counted)
      1  error
      2  usage error
      3  no price entry: nothing was sent
      4  estimate above $1 or 1,000 calls, no matching --confirm-estimate: nothing was sent
      5  refused: api tier not allowed, or the media_query row is not enabled
      6  incomplete (--max-usd reached): run the same command again
    """
    if mock_blind and not mock:
        raise _usage("--mock-blind needs --mock")
    if no_image_embedding and not end_to_end:
        raise _usage("--no-image-embedding needs --end-to-end")
    if end_to_end and dry_run_only:
        raise _usage("--end-to-end and --dry-run are exclusive")
    _check_max_usd(max_usd)
    corpus = _checked_name(index_name, "index name")
    ev = _media_eval_config(seed_tag, frame_fraction)
    with _allow_scope(allow_api and not mock) as settings:
        lake = _open_lake(settings)
        name = _media_run_name(corpus, n, ev, run_id)
        if mock:
            sample, candidates = _media_sample(lake, corpus, n, ev)
            _media_mock(
                settings, lake, candidates, sample, ev, name,
                blind=mock_blind, dry_run_only=dry_run_only, retry_failed=retry_failed,
                end_to_end=end_to_end, embed=not no_image_embedding,
            )  # fmt: skip
            return
        providers, row = _paid_row(settings, MEDIA_TASK)
        sample, _ = _media_sample(lake, corpus, n, ev)
        _media_paid(
            settings, lake, providers, row, sample, ev, name,
            prices=prices, dry_run_only=dry_run_only, retry_failed=retry_failed,
            max_usd=max_usd, confirm_estimate=confirm_estimate,
            end_to_end=end_to_end, embed=not no_image_embedding,
        )  # fmt: skip


def _media_mock(
    settings: Settings,
    lake: LakePaths,
    candidates: Sequence[AuditCandidate],
    sample: MediaSample,
    ev: MediaEvalConfig,
    run_name: str,
    *,
    blind: bool,
    dry_run_only: bool,
    retry_failed: bool,
    end_to_end: bool,
    embed: bool,
) -> None:
    from robosearch.api.media_eval import (
        media_oracle,
        media_partition,
        pending_media_episodes,
        run_media_parse,
    )
    from robosearch.pipeline.er_bench import RunDir
    from robosearch.providers.mock_er import MockEmbodiedReasoner

    cfg = _media_config()
    tracker = _EpisodeTracker()
    truths = _media_truth_source(lake, candidates)
    oracle = (
        None if blind else media_oracle(lambda: truths.truth(cast("str", tracker.episode_id)), cfg)
    )
    reasoner = MockEmbodiedReasoner(oracle, task=MEDIA_TASK)
    try:
        info = reasoner.info
        pid = media_partition(info.provider, info.model, info.revision, cfg, ev).partition_id
        typer.echo(_media_header(sample))
        if dry_run_only:
            n = len(pending_media_episodes(lake, sample, pid, retry_failed=retry_failed))
            typer.echo(f"  partition {pid}: {n} episode(s) to ask (mock: no price, $0)")
            typer.echo("  dry run: no request was sent and nothing was written")
            return
        typer.echo(
            "mock media-eval with "
            + ("blind hash-seeded answers" if blind else "the ground-truth oracle")
            + " (no key, no ledger, no network)"
        )
        run_dir = RunDir(_media_run_path(settings, run_name))
        _media_write_sample(run_dir, sample)
        report = run_media_parse(
            lake, reasoner, sample, _media_keyframes(lake, ev),
            media=cfg, config=ev, decoder=_media_decoder(), run_dir=run_dir,
            retry_failed=retry_failed, on_episode=lambda e: setattr(tracker, "episode_id", e),
        )  # fmt: skip
        _print_media_run(report)
        if end_to_end:
            _media_e2e_pass(settings, lake, sample, pid, ev, run_dir, embed=embed)
    finally:
        reasoner.close()


def _media_paid(
    settings: Settings,
    lake: LakePaths,
    providers: ProvidersConfig,
    row: ProviderTaskConfig,
    sample: MediaSample,
    ev: MediaEvalConfig,
    run_name: str,
    *,
    prices: Path | None,
    dry_run_only: bool,
    retry_failed: bool,
    max_usd: float | None,
    confirm_estimate: float | None,
    end_to_end: bool,
    embed: bool,
) -> None:
    """The paid order: allow and row checked by the caller; then sample, guard, dry run printed,
    price (3), confirmation (4), and only then the paid reasoner is built."""
    from robosearch.api.media_eval import media_dry_run, media_partition, pending_media_episodes
    from robosearch.api.media_eval import run_media_parse as run_parse
    from robosearch.pipeline.er_bench import RunDir, load_bench_config

    model = row.model or ""
    info = _api_info(model, MEDIA_TASK)
    cfg = _media_config()
    pid = media_partition(info.provider, info.model, info.revision, cfg, ev).partition_id
    guard = _make_guard(settings, providers, prices)
    pending = pending_media_episodes(lake, sample, pid, retry_failed=retry_failed)
    summary = media_dry_run(
        sample, pid, info, pending, _guard_lookup(guard), media=cfg, config=ev,
        expected_output_tokens=load_bench_config().dry_run.expected_output_tokens,
    )  # fmt: skip
    typer.echo(_media_header(sample))
    typer.echo(summary.render())
    if summary.exit_code:
        raise _stop(
            summary.exit_code,
            f"no price entry for {_PROVIDER}/{model} in the price file: nothing was sent",
        )
    if dry_run_only:
        typer.echo(f"  confirm value: --confirm-estimate {summary.cost_expected_usd or 0.0:.4f}")
        typer.echo("  dry run: no request was sent and nothing was written")
        return
    run_path = _media_run_path(settings, run_name)
    if summary.n_to_call == 0:
        typer.echo("  nothing to ask: every sampled episode is already in the lake")
    else:
        estimate = summary.cost_expected_usd or 0.0
        _confirmation(
            needed=summary.requires_user_confirmation,
            estimate_usd=estimate,
            calls=summary.n_to_call,
            confirm=confirm_estimate,
            what="interactive media-eval run",
        )
        limit = max_usd if max_usd is not None else _SAFETY_FACTOR * estimate
        typer.echo(f"  spend limit --max-usd ${limit:.4f}")
        run_dir = RunDir(run_path)  # nothing is created before the approval
        _media_write_sample(run_dir, sample)
        reasoner = _make_reasoner(settings, row, guard, task=MEDIA_TASK)
        try:
            budget = _Budget(guard.spent_usd, limit)
            try:
                report = run_parse(
                    lake, _BudgetedReasoner(reasoner, budget), sample, _media_keyframes(lake, ev),
                    media=cfg, config=ev, decoder=_media_decoder(), run_dir=run_dir,
                    retry_failed=retry_failed,
                )  # fmt: skip
            except SpendLimitReached as exc:
                typer.echo(f"  STOPPED: {exc}; run the same command again to resume")
                raise typer.Exit(EXIT_INCOMPLETE) from None
            _print_media_run(report)
            typer.echo(f"  spent this run: ${budget.spent():.4f} (ledger)")
        finally:
            reasoner.close()
    if end_to_end:
        run_dir = RunDir(run_path)
        _media_write_sample(run_dir, sample)
        _media_e2e_pass(settings, lake, sample, pid, ev, run_dir, embed=embed)


# --------------------------------------------------------------------------- er media-eval embed
@media_eval_app.command("embed")
@_guarded
def media_eval_embed(
    index_name: Annotated[
        str, typer.Option("--index-name", help="The corpus that was sampled.")
    ] = "bench-diverse",
    n: Annotated[
        int, typer.Option("--n", min=1, help="Sample size of the run.")
    ] = _MEDIA_N_DEFAULT,
    seed_tag: Annotated[int, typer.Option("--seed-tag", min=0)] = _TAG_MEDIA,
    frame_fraction: Annotated[float, typer.Option("--frame-fraction")] = 0.5,
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
) -> None:
    """Embed the sampled keyframes with the real image embedder and cache the vectors. No index.

    Loads ONLY the image-text embedder of the video_embed row (SigLIP2: no index, no catalog, so no
    duckdb or tantivy in this process; run it under scripts/heavy_lock.py) and embeds the keyframe
    of every episode of the run's sample.json exactly as the media route would see it (stored
    frame, PNG, the route's ffmpeg decode, embed_images). The vectors go to embeddings.json of the
    run directory with the embedder pins (provider, model, revision, dims) and a sha256 per vector;
    `er media-eval e2e` then answers from that file and fails closed on a missing vector or other
    pins. Needs the run directory that `er media-eval run` wrote (sample.json). Resumable. The
    sample does not depend on the partition, so there is no --partition: one cache serves every
    partition of the run. No API, no key, no network.

    \b
    Exit codes:
      0  done
      1  error (no sample.json, a cache of another embedder, an embedder failure, ...)
      2  usage error
    """
    from robosearch.api.media_embed import (
        CACHE_FILE,
        EmbeddingCacheError,
        embed_sample,
        read_sample_ids,
    )
    from robosearch.api.media_frames import default_decoder

    corpus = _checked_name(index_name, "index name")
    ev = _media_eval_config(seed_tag, frame_fraction)
    settings = get_settings()
    run_path = _media_run_path(settings, _media_run_name(corpus, n, ev, run_id))
    try:
        ids = read_sample_ids(run_path)
    except EmbeddingCacheError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    lake = _open_lake(settings)
    media = _media_config()
    decoder = _media_decoder()
    typer.echo(
        f"media-eval embed corpus {corpus}: {len(ids)} keyframe(s) of the run sample "
        f"(fraction {ev.frame_fraction}, camera {ev.camera})"
    )
    typer.echo(
        "note: loads the image embedder only (no index); heavy: wrap it in scripts/heavy_lock.py",
        err=True,
    )
    embedder = _media_embedder(settings)
    try:
        report = embed_sample(
            ids,
            _media_keyframes(lake, ev),
            embedder,
            decoder if decoder is not None else default_decoder(media),
            media,
            ev,
            run_path / CACHE_FILE,
        )
    except EmbeddingCacheError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    finally:
        embedder.close()
    info = embedder.info
    typer.echo(
        f"  embedded {report.n_embedded} new, {report.n_cached_before} cached before, "
        f"skipped {dict(report.skipped) or 'none'}"
    )
    typer.echo(f"  embedder {info.provider}/{info.model}@{info.revision} dims {info.dims}")
    typer.echo(f"embeddings cache sha256: {report.cache_sha256}")


# --------------------------------------------------------------------------- er media-eval e2e
@media_eval_app.command("e2e")
@_guarded
def media_eval_e2e(
    partition: Annotated[
        str, typer.Option("--partition", help="Partition id <model-slug>__<prompt>__<hash8>.")
    ] = "",
    index_name: Annotated[
        str, typer.Option("--index-name", help="The corpus (index) name.")
    ] = "bench-diverse",
    n: Annotated[
        int, typer.Option("--n", min=1, help="Sample size of the run.")
    ] = _MEDIA_N_DEFAULT,
    seed_tag: Annotated[int, typer.Option("--seed-tag", min=0)] = _TAG_MEDIA,
    frame_fraction: Annotated[float, typer.Option("--frame-fraction")] = 0.5,
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
    no_image_embedding: Annotated[
        bool, typer.Option("--no-image-embedding", help="Skip SigLIP2 (no visual leg).")
    ] = False,
) -> None:
    """Replay the stored parses of one partition through the search path. Local; no API.

    For every sampled episode and every trust policy (current, all soft_boost, all hard_filter;
    the last two are hypothetical) the stored parse goes through the real media service (decode,
    embedding, plan, search) and the top-10 is stored in the run directory. The image vectors come
    from embeddings.json of `er media-eval embed` (a missing vector or other pins is an error);
    this process opens the index (stop the API server) and loads no model. --no-image-embedding
    leaves the visual leg out. It never builds a provider, a guard or a client. Resumable.

    \b
    Exit codes:
      0  done
      1  error (no index, no records of the partition, ...)
      2  usage error (malformed partition id)
    """
    from robosearch.pipeline.er_bench import RunDir
    from robosearch.schemas.er import parse_partition_id

    if not partition:
        raise _usage("--partition is required")
    try:
        parse_partition_id(partition)
    except ValueError as exc:
        raise _usage(str(exc)) from exc
    corpus = _checked_name(index_name, "index name")
    ev = _media_eval_config(seed_tag, frame_fraction)
    settings = get_settings()
    lake = _open_lake(settings)
    sample, _ = _media_sample(lake, corpus, n, ev)
    typer.echo(_media_header(sample))
    run_dir = RunDir(_media_run_path(settings, _media_run_name(corpus, n, ev, run_id)))
    _media_write_sample(run_dir, sample)
    _media_e2e_pass(settings, lake, sample, partition, ev, run_dir, embed=not no_image_embedding)


# --------------------------------------------------------------------------- er media-eval report
def _media_events(
    run_path: Path, partition: str
) -> tuple[dict[str, float], dict[tuple[str, str, str], Any], str | None]:
    """``(parse seconds per episode, e2e events per (episode, policy, variant), embedding)`` of one
    partition from the run directory (the LAST event of a key wins; a missing directory is empty).
    The embedding label is ``cached``, else ``live``, else ``none`` (the first that has events)."""
    from robosearch.api.media_eval import E2E_EVENT, ITEM_EVENT
    from robosearch.pipeline.er_bench import RunDir

    parse_sec: dict[str, float] = {}
    by_embedding: dict[str, dict[tuple[str, str, str], Any]] = {
        "cached": {},
        "live": {},
        "none": {},
    }
    if run_path.is_dir():
        for event in RunDir(run_path).events():
            if event.get("partition_id") != partition:
                continue
            if event.get("event") == ITEM_EVENT:
                parse_sec[str(event["episode_id"])] = float(event["parse_sec"])
            elif event.get("event") == E2E_EVENT:
                by_embedding[str(event["embedding"])][
                    (
                        str(event["episode_id"]),
                        str(event["policy"]),
                        str(event.get("variant", "plain")),
                    )
                ] = event
    for embedding in ("cached", "live", "none"):
        if by_embedding[embedding]:
            return parse_sec, by_embedding[embedding], embedding
    return parse_sec, {}, None


def _media_policy_note(policy: TrustPolicy | None) -> dict[str, Any]:
    if policy is None:
        return {"loaded": False, "note": "no usable trust policy: every value is audit_only"}
    return {
        "loaded": True,
        "version": policy.version,
        "model": policy.model,
        "partitions": list(policy.partitions),
        "media_parse_capabilities": sorted(
            c for c in policy.capabilities if c.startswith("media_parse.")
        ),
    }


@media_eval_app.command("report")
@_guarded
def media_eval_report(
    partition: Annotated[
        str, typer.Option("--partition", help="Partition id <model-slug>__<prompt>__<hash8>.")
    ] = "",
    index_name: Annotated[
        str, typer.Option("--index-name", help="The corpus that was sampled.")
    ] = "bench-diverse",
    n: Annotated[
        int, typer.Option("--n", min=1, help="Sample size of the run.")
    ] = _MEDIA_N_DEFAULT,
    seed_tag: Annotated[int, typer.Option("--seed-tag", min=0)] = _TAG_MEDIA,
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
    write: Annotated[
        bool, typer.Option("--write/--no-write", help="Write report.json and report.md.")
    ] = True,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report bytes.")] = False,
) -> None:
    """Score the stored records of one partition against the physics ground truth. Offline.

    Re-derives the seeded sample from the lake, reads the records of ONE partition, the labels and
    the run directory (latency, end-to-end events) and builds data/reports/p7/media/<partition>/
    report.json and report.md (canonical bytes: sorted keys, no timestamps, no paths, no secrets;
    an existing file with other bytes is refused). It never builds a provider, a guard, a client
    or the index and never touches the network. Prints the sha256 of report.json (the digest).

    \b
    Exit codes:
      0  report built
      1  error (no records of the partition, another digest than the file already written, ...)
      2  usage error (malformed partition id)
    """
    from robosearch.api.media_eval import (
        MEDIA_ITEM_ID,
        MediaEvalError,
        policies_of,
    )
    from robosearch.api.media_eval_report import (
        ReportInputs,
        build_report,
        item_outcome,
        render_markdown,
        report_bytes,
        report_digest,
    )
    from robosearch.schemas.er import parse_partition_id
    from robosearch.storage.er_store import er_digest, read_er_record

    if not partition:
        raise _usage("--partition is required")
    try:
        parse_partition_id(partition)
    except ValueError as exc:
        raise _usage(str(exc)) from exc
    corpus = _checked_name(index_name, "index name")
    ev = _media_eval_config(seed_tag, 0.5)
    settings = get_settings()
    lake = _open_lake(settings)
    sample, candidates = _media_sample(lake, corpus, n, ev)
    run_path = _media_run_path(settings, _media_run_name(corpus, n, ev, run_id))
    stored_sample = (
        json.loads((run_path / "sample.json").read_text(encoding="utf-8"))
        if (run_path / "sample.json").is_file()
        else None
    )
    if stored_sample is not None and stored_sample != json.loads(json.dumps(sample.to_json())):
        raise _stop(EXIT_ERROR, "the sample of the run directory differs from the re-derived one")
    records = {e: read_er_record(lake, e, partition) for e in sample.episode_ids}
    present = [r for r in records.values() if r is not None]
    if not present:
        raise _stop(EXIT_ERROR, f"no ER records of partition {partition} for the sampled episodes")
    truths = _media_truth_source(lake, candidates)
    try:
        truth_of = {e: truths.truth(e) for e in sample.episode_ids}
    except MediaEvalError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    parse_sec, e2e, embedding = _media_events(run_path, partition)
    current = _media_current_policy()
    inputs = ReportInputs(
        corpus=corpus,
        partition=present[0].partition,
        records_sha256=er_digest(present),
        sample=sample,
        config=ev,
        media=_media_config(),
        truths=truth_of,
        outcomes={e: item_outcome(e, records[e], MEDIA_ITEM_ID) for e in sample.episode_ids},
        parse_seconds=parse_sec,
        e2e=e2e,
        e2e_embedding=embedding,
        policies=policies_of(current),
        current_policy_note=_media_policy_note(current),
    )
    report = build_report(inputs)
    data = report_bytes(report)
    digest = report_digest(data)
    files = {"report.json": data, "report.md": render_markdown(report).encode("utf-8")}
    target = settings.reports_dir / "p7" / "media" / partition
    if write:
        for fname, payload in files.items():
            old = target / fname
            if old.is_file() and old.read_bytes() != payload:
                raise _stop(
                    EXIT_ERROR,
                    f"refusing to replace {fname} of partition {partition}: the report has "
                    "another digest than the file already written",
                )
        target.mkdir(parents=True, exist_ok=True)
        for fname, payload in files.items():
            tmp_path = target / f".{fname}.tmp"
            tmp_path.write_bytes(payload)
            tmp_path.replace(target / fname)
    if as_json:
        typer.echo(data.decode("utf-8"), nl=False)
        return
    fb = cast("Mapping[str, Any]", report["fallbacks"])
    typer.echo(f"partition: {partition}")
    typer.echo(
        f"sampled {sample.n}, parsed {fb['n_parsed']}, failed {fb['n_failed']}, "
        f"no record {fb['n_missing']}"
    )
    typer.echo(f"report digest: {digest}")
    if write:
        typer.echo(f"written: data/reports/p7/media/{partition}/")
