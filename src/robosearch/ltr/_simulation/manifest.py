"""The session manifest: the run descriptor plus everything the journal says (ADR-0008 A1.8).

``manifest.json`` carries every ``ClickModel`` value (``eta_true`` included), the configuration and
seeds, every server query the run created with its Tier 1 query, seed and example episode, the
session counts, ``behaviour_sha256`` (a digest of what the simulated user saw and did, without
server query ids or times: equal for two runs of the same configuration against the same index and
models) and ``manifest_sha256``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from robosearch.ltr._simulation.config import SimulatorConfig
from robosearch.ltr._simulation.journal import (
    MANIFEST_FILE,
    MANIFEST_SCHEMA,
    FeedbackDone,
    FeedbackSearch,
    SessionError,
    SwapSession,
    canonical_sha256,
    read_journal,
    write_json_atomic,
)
from robosearch.schemas import FeedbackAction, RankingProfile

__all__ = ["ManifestStatus", "write_session_manifest"]

ManifestStatus = Literal["complete", "incomplete", "failed"]
Records = Sequence[FeedbackSearch | FeedbackDone | SwapSession | SessionError]


def _latest_done(records: Records) -> list[FeedbackSearch]:
    """The acknowledged search of every finished feedback session, by session key."""
    done = {(r.key, r.query_id) for r in records if isinstance(r, FeedbackDone)}
    out = {
        r.key: r for r in records if isinstance(r, FeedbackSearch) and (r.key, r.query_id) in done
    }
    return [out[k] for k in sorted(out)]


def _swaps(records: Records) -> list[SwapSession]:
    return sorted((r for r in records if isinstance(r, SwapSession)), key=lambda r: r.key)


def _behaviour(records: Records, min_play_sec: float) -> tuple[str, dict[str, Any]]:
    """``(behaviour_sha256, session counts)``."""
    feedback = _latest_done(records)
    swaps = _swaps(records)
    finished = {r.key for r in feedback} | {r.key for r in swaps}
    errors = {r.key: r for r in records if isinstance(r, SessionError) and r.key not in finished}
    events = {"play_long": 0, "play_short": 0, "bookmark": 0, "export": 0}
    per_profile: dict[str, int] = {}
    with_events = 0
    for session in feedback:
        per_profile[session.profile.value] = per_profile.get(session.profile.value, 0) + 1
        with_events += bool(session.events)
        for event in session.events:
            if event.action is FeedbackAction.play:
                assert event.watched_sec is not None
                name = "play_long" if event.watched_sec >= min_play_sec else "play_short"
            else:
                name = event.action.value
            events[name] += 1
    digest = canonical_sha256(
        {
            "feedback": [
                [
                    s.key,
                    s.tier1_query_id,
                    list(s.segment_ids),
                    [[e.segment_id, e.action.value, e.watched_sec] for e in s.events],
                ]
                for s in feedback
            ],
            "swap": [
                [s.key, s.tier1_query_id, s.probe_segment_id, s.n_hits, s.r, s.clicked, s.counted]
                for s in swaps
            ],
        }
    )

    def _errors(stream: str, *, retry: bool) -> int:
        return sum(1 for k, e in errors.items() if k.startswith(stream) and e.retry is retry)

    counts: dict[str, Any] = {
        "feedback": {
            "completed": len(feedback),
            "completed_per_profile": per_profile,
            "zero_hit": sum(1 for s in feedback if not s.segment_ids),
            "with_events": with_events,
            "events": events,
            "unsearchable": _errors("feedback", retry=False),
            "failed": _errors("feedback", retry=True),
        },
        "swap": {
            "searched": len(swaps),
            "counted": sum(s.counted for s in swaps),
            "short_lists_not_counted": sum(1 for s in swaps if s.n_hits and not s.counted),
            "zero_hit": sum(1 for s in swaps if not s.n_hits),
            "unsearchable": _errors("swap", retry=False),
            "failed": _errors("swap", retry=True),
        },
    }
    return digest, counts


def write_session_manifest(
    run_dir: Path,
    descriptor: Mapping[str, Any],
    *,
    streams: Collection[str],
    problems: Sequence[str],
    interrupted: bool = False,
) -> dict[str, Any]:
    """Rebuild ``manifest.json`` from the journal and return it.

    Status ``failed``: ``problems`` is not empty. ``incomplete``: ``interrupted``, or a requested
    stream did not reach its plan. Else ``complete``.
    """
    records: Records = read_journal(run_dir)
    config = SimulatorConfig.model_validate(descriptor["config"])
    digest, counts = _behaviour(records, float(descriptor["min_play_sec"]))
    planned_feedback = config.feedback.sessions_per_profile * len(config.feedback.profiles)
    counts["feedback"]["planned"] = planned_feedback
    counts["swap"]["planned_impressions"] = config.swap.impressions
    short = (
        "feedback" in streams
        and counts["feedback"]["completed"] + counts["feedback"]["unsearchable"] < planned_feedback
    ) or ("swap" in streams and counts["swap"]["counted"] < config.swap.impressions)
    status: ManifestStatus = "complete"
    if problems:
        status = "failed"
    elif interrupted or short:
        status = "incomplete"
    queries = [
        {
            "query_id": r.query_id,
            "stream": "feedback" if isinstance(r, FeedbackSearch) else "swap",
            "profile": RankingProfile(r.profile).value,
            "tier1_query_id": r.tier1_query_id,
            "seed_episode_id": r.seed_episode_id,
            "example_episode_id": r.example_episode_id,
        }
        for r in records
        if isinstance(r, FeedbackSearch | SwapSession)
    ]
    manifest: dict[str, Any] = {
        **{k: v for k, v in descriptor.items() if k != "schema"},
        "schema": MANIFEST_SCHEMA,
        "status": status,
        "streams_last_invocation": sorted(streams),
        "problems": list(problems),
        "sessions": counts,
        "queries": queries,
        "seed_episode_ids": sorted({str(q["seed_episode_id"]) for q in queries}),
        "example_episode_ids": sorted(
            {str(q["example_episode_id"]) for q in queries if q["example_episode_id"]}
        ),
        "behaviour_sha256": digest,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json_atomic(run_dir / MANIFEST_FILE, manifest)
    return manifest
