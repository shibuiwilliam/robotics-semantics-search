"""Post-run leakage audit of the stored request streams (ADR-0023 addendum A-21 guard 6, A-35).

``er agent report`` greps every stored request for the strings that must never reach the model: the
scene digest of the instance and the attempt keys (identity), the instance's physics outcome (the
key names ``task_success`` and ``failure_mode`` and every failure kind of a revealed attempt) and a
fixed list of outcome STEMS. The expected count is 0; any other value invalidates the run. This is a
defence in depth, not the guarantee (the guarantee is structural: fresh scenes, exclusion set,
closed references, whitelisted rows, sealed outcomes).

Scope, stated honestly:

* identity strings are searched in EVERY recorded text (system, user, tool results, model text);
* outcome strings (the exact words) are searched only in the text the HARNESS wrote: the system
  instruction, user messages and the results of ``run_attempt`` and ``finish`` and of errors. The
  model's own words are not harness text, and the rows of the four search tools legitimately carry
  the outcome words of OTHER (corpus) episodes (``failure_mode=slip``), so a grep over them would
  flag every healthy arm-T run; they are excluded from the outcome search and kept in the identity
  search;
* the **stems** (``AuditSettings.stems``: ``fail``, ``slip``, ``succe``, ``diverg``, ...; the list
  lives in ``configs/agentic/er_agent.yaml`` and may only grow) are matched case-insensitively as
  substrings over the harness text WITHOUT the system instruction and the task prompt (both are
  pinned by ``prompt_set_sha256`` and read once; a goal sentence may legitimately hold a stem), so
  over the notices, attempt results, finish results and error results. Error results echo text the
  model chose (an unknown tool name in quotes) and the names of the declared tools
  (``outcome_stats`` holds the stem ``outcome``); both are removed before the stem search, never
  from the exact-word search;
* **no stream, no pass**: a revealed trace whose request stream is missing or empty is a finding
  (``missing_stream``), as is a revealed trace whose task is not in ``tasks.jsonl``
  (``missing_task``). The report states ``traces_revealed`` and ``streams_read``; they agree on a
  valid run.

A paraphrase of an outcome that no stem catches, or an outcome the model infers from the frames, is
not detected (stated in the report).

Pure functions over recorded lines (see ``agentic/journal.py``); no I/O except
:func:`audit_run_dir`'s reads.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

from pydantic import JsonValue

from robosearch.agentic.base import AgentTask
from robosearch.agentic.journal import read_request_stream
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import (
    AGENT_ACTION_TOOL_NAMES,
    AGENT_SEARCH_TOOL_NAMES,
    ERAgentTraceRecord,
)

__all__ = ["AuditFinding", "AuditResult", "audit_run_dir", "audit_stream", "outcome_terms"]

_OUTCOME_KEYS: Final[tuple[str, ...]] = ("task_success", "failure_mode")
_TOOL_NAMES: Final[tuple[str, ...]] = tuple(
    sorted((*AGENT_SEARCH_TOOL_NAMES, *AGENT_ACTION_TOOL_NAMES), key=len, reverse=True)
)
_QUOTED: Final[re.Pattern[str]] = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"")


@dataclass(frozen=True, slots=True)
class AuditFinding:
    """One forbidden string found in one recorded text, or a stream that could not be audited."""

    task_id: str
    arm: str
    turn: int
    kind: Literal["identity", "outcome", "stem", "missing_stream", "missing_task"]
    term: str


@dataclass(frozen=True, slots=True)
class AuditResult:
    """Findings over a run; the run is valid only when :attr:`count` is 0."""

    traces_revealed: int
    streams_read: int
    findings: tuple[AuditFinding, ...]

    @property
    def count(self) -> int:
        return len(self.findings)


def outcome_terms(failure_modes: Iterable[str]) -> frozenset[str]:
    """The outcome strings of an instance: the two key names and every failure kind except
    ``none`` among ``failure_modes`` (the revealed attempts of the instance)."""
    kinds = {m for m in failure_modes if m and m != FailureMode.none.value}
    return frozenset((*_OUTCOME_KEYS, *kinds))


def _pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", re.IGNORECASE)


def _scrub(text: str, *, quoted: bool = False) -> str:
    """``text`` without the tool names and, for an error result (``quoted``), without the quoted
    spans (the model-chosen name that an unknown-tool error echoes)."""
    out = _QUOTED.sub(" ", text) if quoted else text
    for name in _TOOL_NAMES:
        out = out.replace(name, " ")
    return out


@dataclass(frozen=True, slots=True)
class _Texts:
    everything: list[str]  # every text (identity search)
    harness: list[str]  # written by the harness (exact outcome words)
    stem_scope: list[str]  # harness text after the task prompt, scrubbed (stem search)


def _texts(line: Mapping[str, JsonValue]) -> _Texts:
    """The texts of one recorded line, by search scope."""
    role = str(line.get("role", ""))
    turn = line.get("turn", 0)
    prompt_line = role == "system" or (role == "user" and turn == 0)  # system + task prompt
    found = _Texts([], [], [])
    text = line.get("text")
    if isinstance(text, str) and text:
        found.everything.append(text)
        if role in ("system", "user", "tool"):
            found.harness.append(text)
            if not prompt_line:
                found.stem_scope.append(_scrub(text))
    results = line.get("tool_results")
    if isinstance(results, list):
        for item in results:
            if not isinstance(item, dict):
                continue
            body = cast("Mapping[str, JsonValue]", item)
            value = body.get("text")
            if isinstance(value, str) and value:
                found.everything.append(value)
                if body.get("name") not in AGENT_SEARCH_TOOL_NAMES:
                    found.harness.append(value)
                    found.stem_scope.append(_scrub(value, quoted=body.get("is_error") is True))
    return found


def audit_stream(
    lines: Sequence[Mapping[str, JsonValue]],
    *,
    task_id: str,
    arm: str,
    identity_terms: Collection[str],
    outcome_term_set: Collection[str],
    stems: Collection[str] = (),
) -> list[AuditFinding]:
    """Findings of one recorded request stream (see the module docstring for the scope).

    An empty ``lines`` is a ``missing_stream`` finding: nothing was audited. ``stems`` are the
    case-insensitive substrings of ``AuditSettings.stems`` (none: the exact words only).
    """
    if not lines:
        return [AuditFinding(task_id, arm, 0, "missing_stream", "")]
    identity = [(t, re.compile(re.escape(t))) for t in sorted(identity_terms) if t]
    outcome = [(t, _pattern(t)) for t in sorted(outcome_term_set) if t]
    stem_list = sorted({s.lower() for s in stems if s.strip()})
    found: list[AuditFinding] = []
    for line in lines:
        turn_value = line.get("turn", 0)
        turn = turn_value if isinstance(turn_value, int) else 0
        texts = _texts(line)
        for term, pattern in identity:
            if any(pattern.search(t) for t in texts.everything):
                found.append(AuditFinding(task_id, arm, turn, "identity", term))
        for term, pattern in outcome:
            if any(pattern.search(t) for t in texts.harness):
                found.append(AuditFinding(task_id, arm, turn, "outcome", term))
        lowered = [t.lower() for t in texts.stem_scope]
        for stem in stem_list:
            if any(stem in t for t in lowered):
                found.append(AuditFinding(task_id, arm, turn, "stem", stem))
    return found


def audit_run_dir(
    run_dir: Path,
    traces: Iterable[ERAgentTraceRecord],
    tasks: Mapping[str, AgentTask],
    *,
    stems: Collection[str] = (),
) -> AuditResult:
    """Audit ``requests/<task>__<arm>.jsonl`` of every REVEALED trace in ``traces``.

    A trace without ``reveal`` has no outcome to grep for and is skipped (the audit runs per
    episode right after the reveal and again over the whole run by the report). A revealed trace
    with no task row or with a missing or empty stream is a finding: nothing was checked for it.
    ``streams_read`` counts only the streams that held lines.
    """
    findings: list[AuditFinding] = []
    revealed = read = 0
    for record in sorted(traces, key=lambda r: (r.task_id, r.arm)):
        if record.reveal is None:
            continue
        revealed += 1
        task = tasks.get(record.task_id)
        if task is None:
            findings.append(AuditFinding(record.task_id, record.arm, 0, "missing_task", ""))
            continue
        lines = read_request_stream(run_dir / "requests" / f"{record.task_id}__{record.arm}.jsonl")
        if lines:
            read += 1
        identity = {task.params_sha256, *(a.attempt_key for a in record.attempts)}
        terms = outcome_terms(r.failure_mode.value for r in record.reveal)
        findings.extend(
            audit_stream(
                lines,
                task_id=record.task_id,
                arm=record.arm,
                identity_terms=identity,
                outcome_term_set=terms,
                stems=stems,
            )
        )
    return AuditResult(traces_revealed=revealed, streams_read=read, findings=tuple(findings))
