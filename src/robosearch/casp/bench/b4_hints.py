"""Concrete fix instructions for the observations of system B4 (task P8-X1, tuning iteration 1).

The B4 counterpart of ``casp/repair.py``: where a refused program came back to P with the nearest
valid form, a failed tool call used to come back to B4 as ``error, message, hint`` only, and the 7B
model answered most errors with an empty ``result`` (dev run ``p8-x1-B4-0``). This module turns an
error of one tool call, or a reply that is not a call, into one short instruction with the nearest
valid call. It gives B4 the same KIND of help as P got and no more: the valid names come from the
Capability Registry (never hard-coded), the corrected call is derived from the model's own call
(a JSON object that is only read, never run) and the handle names come from the loop.

Pure functions of their arguments, deterministic, no clock, no I/O. The wording is part of the
generation options of the partition through :data:`B4_HINT_VERSION` (the CaSP rule: a changed hint
text is a new partition).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

from pydantic import JsonValue

from robosearch.casp.lang.hints import close_matches
from robosearch.casp.lang.scrub import scrub_text
from robosearch.casp.registry import (
    FIELD_ALIASES,
    OPEN_KEYWORD_PRIMITIVES,
    POSITIONAL_ONLY_PRIMITIVES,
    available_entries,
)
from robosearch.casp.sdk import EpisodeSet, Groups, Row, SegmentSet, Table
from robosearch.schemas import EPISODE_FIELDS, WHERE_OPERATORS, CapabilityRegistry

__all__ = [
    "B4_HINT_VERSION",
    "B4Advisor",
    "Fix",
    "bad_reply_fix",
    "call_dict",
    "error_fix",
    "handle_note",
]

B4_HINT_VERSION: Final[str] = "casp-b4-hints-v1"
"""Version of the fix instructions, the error fields, the call-line text and the task-block text
of B4; part of the generation options (a new value is a new partition: the CaSP rule).
``casp-b4-hints-v0`` was the bare ``error, message, hint`` of the first dev run."""

_FIX_CHARS: Final[int] = 720
_CALL_CHARS: Final[int] = 330
_ECHO_CHARS: Final[int] = 160
_COLUMNS_SHOWN: Final[int] = 12
_NO_PARAMETER: Final[re.Pattern[str]] = re.compile(r"^(\w+): no parameter '([^']{1,80})'")
_MULTIPLE: Final[re.Pattern[str]] = re.compile(r"^(\w+): .*multiple values for argument '([^']+)'")
_BAD_ARGUMENTS_OF: Final[re.Pattern[str]] = re.compile(r"^(\w+): ")
_WHERE_VALUE: Final[re.Pattern[str]] = re.compile(
    r"^where: (\S+) must be (a list of values|a string, number, boolean or null)"
)
_AGGREGATE_ARGUMENT: Final[re.Pattern[str]] = re.compile(r"^table: (\S+) must be an aggregate")
_HANDLE_NAME: Final[re.Pattern[str]] = re.compile(r"^\$(h[0-9]{1,3})$")
_CALL_SYNTAX: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ctx|count_where|count|rate|mean|median)\s*[.(]"
)
_PYTHON_WORDS: Final[re.Pattern[str]] = re.compile(r"\b(?:True|False|None)\b")
_CALL_KEYS: Final[frozenset[str]] = frozenset({"tool", "args", "kwargs"})
_SEND_CHARS: Final[int] = 700
AGGREGATE_EXAMPLE: Final[JsonValue] = {
    "n": {"call": "count"},
    "ok": {"call": "rate", "args": ["task_success"]},
    "slips": {"call": "count_where", "args": ["failure_mode", "slip"]},
    "typical": {"call": "median", "args": ["duration_sec"]},
    "average": {"call": "mean", "args": ["duration_sec"]},
}
"""The accepted forms of the aggregates of ``table`` (the keys are column names of your own)."""


# ------------------------------------------------------------------------------ small helpers
def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _tick(text: str) -> str:
    return "`" + text.replace("`", "'") + "`"


def _names(items: Sequence[str]) -> str:
    return ", ".join(items)


def call_text(tool: str, args: Sequence[JsonValue], kwargs: Mapping[str, JsonValue]) -> str:
    """The compact JSON text of one call (``args`` and ``kwargs`` left out when empty)."""
    return _cut(json.dumps(call_dict(tool, args, kwargs), ensure_ascii=False), _CALL_CHARS)


def _canonical(field: str) -> str:
    return FIELD_ALIASES.get(field, field)


def handle_note(value: object) -> str:
    """A short description of a stored handle value: its kind, size and (table) columns."""
    if isinstance(value, EpisodeSet):
        return f"episode_set, {len(value)} rows"
    if isinstance(value, SegmentSet):
        return f"segment_set, {len(value)} rows"
    if isinstance(value, Table):
        shown = list(value.columns[:_COLUMNS_SHOWN])
        more = "" if len(value.columns) <= _COLUMNS_SHOWN else ", ..."
        return f"table, {len(value)} rows, columns: {_names(shown)}{more}"
    if isinstance(value, Groups):
        return "groups (pass them to table)"
    if isinstance(value, Row):
        return "row"
    return type(value).__name__


def _handles_text(handle_notes: Mapping[str, str]) -> str:
    if not handle_notes:
        return "no call has run yet, so there is no handle"
    return "; ".join(f"{name} = {note}" for name, note in handle_notes.items())


# ------------------------------------------------------------------------------ the advisor
@dataclass(frozen=True)
class B4Advisor:
    """The registry facts the fix instructions quote (built once per run from the registry).

    ``parameters`` maps a primitive to ``(name, required)`` pairs of its signature in registry
    order, ``returns`` to its return type, ``available`` is the primitive names of the index.
    """

    parameters: Mapping[str, tuple[tuple[str, bool], ...]]
    returns: Mapping[str, str]
    available: tuple[str, ...]

    @classmethod
    def from_registry(cls, registry: CapabilityRegistry, *, index_name: str) -> B4Advisor:
        shown = available_entries(registry, index_name=index_name)
        return cls(
            parameters={
                e.name: tuple((p.name, p.required) for p in e.signature) for e in registry.entries
            },
            returns={e.name: e.returns for e in registry.entries},
            available=tuple(e.name for e in shown),
        )

    def names_of(self, primitive: str) -> tuple[str, ...]:
        return tuple(name for name, _ in self.parameters.get(primitive, ()))

    def keywords_of(self, primitive: str) -> tuple[str, ...] | None:
        """The keyword names of ``primitive`` (``()``: positional only; ``None``: unknown or
        open keywords)."""
        if primitive in OPEN_KEYWORD_PRIMITIVES or primitive not in self.parameters:
            return None
        if primitive in POSITIONAL_ONLY_PRIMITIVES:
            return ()
        return self.names_of(primitive)

    def signature_text(self, primitive: str) -> str:
        params = self.parameters.get(primitive, ())
        required = [n for n, req in params if req]
        optional = [n for n, req in params if not req]
        text = f"parameters of {primitive}: {_names(required)}"
        if optional:
            text += f" (optional: {_names(optional)})"
        return text


# ------------------------------------------------------------------------------ a bad reply
@dataclass(frozen=True)
class Fix:
    """One fix instruction: the text, the corrected call(s) to send in order (``send``) and an
    illustrative JSON value (``example``); the corrected calls are derived from the model's own
    call and are only data."""

    text: str
    send: tuple[dict[str, JsonValue], ...] = ()
    example: JsonValue = None


def call_dict(
    tool: str, args: Sequence[JsonValue], kwargs: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    body: dict[str, JsonValue] = {"tool": tool}
    if args:
        body["args"] = list(args)
    if kwargs:
        body["kwargs"] = dict(kwargs)
    return body


def _outside_strings(text: str) -> tuple[str, bool]:
    """``text`` with the content of every JSON string removed, and whether a string stays open."""
    out: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
                out.append(char)
            continue
        out.append(char)
        if char == '"':
            in_string = True
    return "".join(out), in_string


def _first_decoded(text: str) -> dict[str, object] | None:
    """The object that starts at the first ``{`` of ``text`` when it is complete JSON."""
    try:
        value, _end = json.JSONDecoder().raw_decode(text[text.find("{") :])
    except ValueError:
        return None
    return cast("dict[str, object]", value) if isinstance(value, dict) else None


def _shape_problems(value: Mapping[str, object]) -> list[str]:
    problems: list[str] = []
    if "call" in value and "tool" not in value:
        problems.append(
            "the form with `call` is only for an aggregate inside `table`; a call of its own "
            "has the keys tool, args and kwargs"
        )
    extra = sorted(set(value) - _CALL_KEYS)
    if extra and not problems:
        problems.append(
            f"the keys of a call are tool, args and kwargs only (you wrote {_names(extra)})"
        )
    tool = value.get("tool")
    if not isinstance(tool, str) or not tool:
        problems.append("`tool` must be the name of a tool, as a string")
    if "args" in value and not isinstance(value["args"], list):
        problems.append("`args` must be a list")
    if "kwargs" in value and not isinstance(value["kwargs"], dict):
        problems.append("`kwargs` must be an object")
    return problems


def bad_reply_fix(raw: str | None) -> tuple[Fix, str]:
    """``(fix, echo)`` for a reply that is not one valid call: what is wrong with the text of the
    reply (found in the reply itself) and the scrubbed start of the reply."""
    text = (raw or "").strip()
    echo = scrub_text(" ".join(text.split()), _ECHO_CHARS) if text else ""
    if not text:
        return Fix("the reply was empty: send one JSON object, one tool call"), echo
    if "{" not in text:
        return Fix(
            "the reply holds no JSON object: send exactly one object with the keys tool, args "
            "and kwargs and nothing else"
        ), echo
    outside, open_string = _outside_strings(text[text.find("{") :])
    findings: list[str] = []
    example: JsonValue = None
    decoded = _first_decoded(text)
    if decoded is not None:
        findings.extend(_shape_problems(decoded))
        if not findings:
            findings.append(
                "the object is not a valid call (a tool name is at most 40 characters and "
                "args holds at most 32 values)"
            )
    else:
        braces = outside.count("{") - outside.count("}")
        brackets = outside.count("[") - outside.count("]")
        if open_string:
            findings.append("a string is not closed (a closing double quote is missing)")
        if braces > 0 or brackets > 0:
            findings.append(
                f"{max(braces, 0)} `{{` and {max(brackets, 0)} `[` are not closed: every `{{` "
                "needs its `}` and every `[` its `]`; each aggregate object inside `kwargs` has "
                "its own braces"
            )
        elif braces < 0 or brackets < 0:
            findings.append("there are more closing brackets than opening ones")
        if _CALL_SYNTAX.search(outside):
            findings.append(
                "it is JSON, not Python: an aggregate of `table` is an object (see `example`), "
                "never ctx.rate(...) or count()"
            )
            example = AGGREGATE_EXAMPLE
        if _PYTHON_WORDS.search(outside):
            findings.append("write `true`, `false` and `null`, not True, False and None")
        if "'" in outside:
            findings.append("use double quotes for strings and names, not single quotes")
        if not findings:
            findings.append("it is not valid JSON: check commas, colons and quotes")
    fix_text = _cut("; ".join(findings[:3]) + ". Send one corrected call object.", _FIX_CHARS)
    return Fix(fix_text, example=example), echo


# ------------------------------------------------------------------------------ the fixes
def _split_conditions(
    kwargs: Mapping[str, JsonValue], keywords: Sequence[str]
) -> tuple[dict[str, JsonValue], dict[str, JsonValue], list[str]]:
    """Split the keywords of a call of a field-filter primitive into the plain ones it accepts,
    the conditions that belong to ``where`` and the names that are no field at all."""
    plain: dict[str, JsonValue] = {}
    moved: dict[str, JsonValue] = {}
    unknown: list[str] = []
    for key, value in kwargs.items():
        base, separator, operator = key.partition("__")
        if key in keywords:
            plain[key] = value
        elif not separator and FIELD_ALIASES.get(key) in keywords:
            plain[FIELD_ALIASES[key]] = value
        elif separator and operator in ("in", "eq") and _canonical(base) in keywords:
            plain[_canonical(base)] = value
        elif (not separator or operator in WHERE_OPERATORS) and _canonical(base) in EPISODE_FIELDS:
            moved[key] = value
        else:
            unknown.append(key)
    return plain, moved, unknown


@dataclass(frozen=True)
class _Call:
    tool: str
    args: tuple[JsonValue, ...]
    kwargs: Mapping[str, JsonValue]
    turn: int
    max_turns: int
    handle_notes: Mapping[str, str]


def _unknown_argument(advisor: B4Advisor, call: _Call, message: str) -> Fix | None:
    match = _NO_PARAMETER.match(message)
    if match is None:
        return None
    primitive, argument = match.group(1), match.group(2)
    keywords = advisor.keywords_of(primitive)
    if keywords is None:
        return None
    if not keywords:
        return Fix(
            f"{primitive} takes positional arguments only: put every value in `args`, with no "
            "keyword"
        )
    if "task_type" in keywords:
        plain, moved, unknown = _split_conditions(call.kwargs, keywords)
        if moved:
            first = call.turn + 1
            text = (
                f"{primitive} takes plain field=value keywords only ({_names(keywords)}); a "
                "condition with an operator, or on another field, is a `where` call on the set. "
                f"Send the two calls of `send` in order: call {first} ({primitive}, the plain "
                f"fields only), then call {first + 1} (where, on the handle h{first})"
            )
            if unknown:
                text += f". `{_names(unknown)}` is no field of an episode"
            send = (
                call_dict(primitive, [], plain),
                call_dict("where", [f"$h{first}"], moved),
            )
            return Fix(text, send)
        if plain and not unknown:
            return Fix(
                "use the canonical field names (see `send`); the aliases are only for where "
                "and group_by",
                (call_dict(primitive, [], plain),),
            )
    near = close_matches(argument, keywords)
    closest = f"; closest: {_names(near)}" if near else ""
    return Fix(f"{primitive} has no keyword {_tick(argument)}{closest}; valid: {_names(keywords)}")


def _one_way(advisor: B4Advisor, call: _Call, primitive: str) -> dict[str, JsonValue] | None:
    """The call with every parameter given once: the first (the set) in ``args``, the rest named."""
    names = advisor.names_of(primitive)
    if not names:
        return None
    merged: dict[str, JsonValue] = {}
    for name, value in zip(names, call.args, strict=False):
        merged[name] = value
    for key, value in call.kwargs.items():
        if key in names:
            merged[key] = value
    first = names[0]
    positional: list[JsonValue] = [merged.pop(first)] if first in merged else []
    rest = {name: merged[name] for name in names[1:] if name in merged}
    return call_dict(primitive, positional, rest)


def _bad_arguments(advisor: B4Advisor, call: _Call, message: str) -> Fix | None:
    match = _BAD_ARGUMENTS_OF.match(message)
    if match is None:
        return None
    primitive = match.group(1)
    if primitive not in advisor.parameters:
        return None
    signature = advisor.signature_text(primitive)
    multiple = _MULTIPLE.match(message)
    if multiple is not None and advisor.keywords_of(primitive):
        twice = f"{_tick(multiple.group(2))} was given twice (by position and by name)"
        corrected = _one_way(advisor, call, primitive)
        if corrected is not None:
            return Fix(
                f"{twice}. Put the set in `args` and every other parameter by name, as in "
                f"`send`. {signature}",
                (corrected,),
            )
        return Fix(f"{twice}. {signature}")
    return Fix(
        f"{signature}. Put the set or table the call works on in `args` and every other "
        "parameter by name in `kwargs`"
    )


def _result_items(call: _Call, message: str) -> Fix | None:
    if not message.startswith("items cannot be a table"):
        return None
    raw = call.kwargs.get("items")
    kwargs = {k: v for k, v in call.kwargs.items() if k != "items"}
    if "table" not in kwargs and raw is not None:
        kwargs["table"] = raw
    text = (
        "a table goes in `table`, as in `send`. To return the episodes of a table as `items`, "
        "pass one column of ids, for example the reference of its episode_id column"
    )
    return Fix(text, (call_dict("result", [], kwargs),))


def _result_table(call: _Call, message: str) -> Fix | None:
    if not message.startswith("table must come from"):
        return None
    raw = call.kwargs.get("table")
    note = ""
    if isinstance(raw, str):
        match = _HANDLE_NAME.match(raw)
        if match is not None:
            note = call.handle_notes.get(match.group(1), "")
    text = "`table` takes a table (the value of table, where, sort, take, twins or check)"
    if note.startswith("episode_set") and raw is not None:
        kwargs = {k: v for k, v in call.kwargs.items() if k != "table"}
        kwargs.setdefault("items", raw)
        return Fix(
            f"{text}; this handle is an episode set, so it goes in `items`, as in `send`",
            (call_dict("result", [], kwargs),),
        )
    return Fix(text)


def _unknown_item(call: _Call, message: str) -> Fix:
    del message
    return Fix(
        "`items` takes the reference of an episode set or of a column of ids that a call "
        "returned (a string such as $h3 or $h3[episode_id]), never ids or text you wrote "
        "yourself. Pairs of episodes are returned as the table of `twins`, in `table`. "
        f"Handles: {_handles_text(call.handle_notes)}"
    )


def _unknown_handle(call: _Call, message: str) -> Fix:
    del message
    return Fix(
        f"handles that exist: {_handles_text(call.handle_notes)}. A call that failed stored no "
        f"handle; this is call {call.turn}, the next one is call {call.turn + 1} and, when it "
        f"runs, its handle is h{call.turn + 1}"
    )


def _bad_reference(call: _Call, message: str) -> Fix:
    del message
    return Fix(
        "a reference is the whole string ($h3, $h3.rows or $h3[column]); it cannot be put "
        "inside a longer text, inside a list or next to other characters. "
        f"Handles: {_handles_text(call.handle_notes)}"
    )


def _is_column_reference(value: JsonValue) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"\$h[0-9]{1,3}\[[A-Za-z0-9_]+\]", value) is not None
    )


def _where_value(call: _Call, message: str) -> Fix | None:
    match = _WHERE_VALUE.match(message)
    if match is None:
        return None
    key, expected = match.group(1), match.group(2)
    send: tuple[dict[str, JsonValue], ...] = ()
    if call.tool == "where":
        value = call.kwargs.get(key)
        fixed: dict[str, JsonValue] | None = None
        if (
            key.endswith("__in")
            and isinstance(value, list)
            and len(value) == 1
            and _is_column_reference(value[0])
        ):
            fixed = {**call.kwargs, key: value[0]}
        elif not key.endswith("__in") and value is not None and _is_column_reference(value):
            fixed = {k: v for k, v in call.kwargs.items() if k != key}
            fixed[f"{key}__in"] = value
        if fixed is not None:
            send = (call_dict("where", call.args, fixed),)
    if expected == "a list of values":
        return Fix(
            f"`{key}` takes ONE list of values: write the reference of one column as the "
            "whole value, for example $h2[twin_id]; a table or a set is not a list",
            send,
        )
    if key.endswith("__in"):
        return Fix(
            f"`{key}` takes ONE list: write the column reference alone (a string such as "
            "$h2[episode_id]), not inside brackets",
            send,
        )
    return Fix(
        f"`{key}` compares with one value (a string, a number, true, false or null). A list "
        f"of values needs `{key}__in` with a column reference written alone as its value",
        send,
    )


def _aggregate_argument(call: _Call, message: str) -> Fix | None:
    match = _AGGREGATE_ARGUMENT.match(message)
    if match is None:
        return None
    del call
    return Fix(
        f"`{match.group(1)}` must be an aggregate object (see `example`); an aggregate is "
        "never a string or a Python call",
        example=AGGREGATE_EXAMPLE,
    )


def _unknown_tool(advisor: B4Advisor, call: _Call) -> Fix:
    near = close_matches(call.tool, advisor.available)
    closest = f"closest: {_names(near)}; " if near else ""
    return Fix(f"{closest}the tools are: {_names(advisor.available)}")


def error_fix(
    advisor: B4Advisor,
    *,
    code: str,
    message: str,
    tool: str,
    args: Sequence[JsonValue],
    kwargs: Mapping[str, JsonValue],
    turn: int,
    max_turns: int,
    handle_notes: Mapping[str, str],
    repeated: bool = False,
) -> Fix | None:
    """One fix instruction for the error ``code`` of the call ``tool(args, kwargs)`` of turn
    ``turn`` (``None`` when there is nothing concrete to add)."""
    call = _Call(tool, tuple(args), kwargs, turn, max_turns, handle_notes)
    fix: Fix | None = None
    if code == "UnknownArgument":
        fix = _unknown_argument(advisor, call, message)
    elif code == "BadArguments":
        fix = _bad_arguments(advisor, call, message)
    elif code == "UnknownPrimitive":
        fix = _unknown_tool(advisor, call)
    elif code == "UnknownHandle":
        fix = _unknown_handle(call, message)
    elif code == "BadReference":
        fix = _bad_reference(call, message)
    elif code == "UnknownItem":
        fix = _unknown_item(call, message)
    elif code == "WrongType":
        fix = (
            _result_items(call, message)
            or _result_table(call, message)
            or _where_value(call, message)
            or _aggregate_argument(call, message)
        )
    if repeated:
        same = "this is the same call that failed in the previous turn: change it, it fails again"
        fix = Fix(same) if fix is None else Fix(f"{same}. {fix.text}", fix.send, fix.example)
    if fix is None:
        return None
    send = fix.send if len(json.dumps(fix.send)) <= _SEND_CHARS else ()
    return Fix(scrub_text(_cut(fix.text, _FIX_CHARS), _FIX_CHARS + 120), send, fix.example)
