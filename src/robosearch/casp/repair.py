"""Concrete fix instructions for the repair message of the generator loop (task P8-X1).

Iteration 1 (``casp-repair-v2``): a failed validation used to come back to the model as ``code,
line, message, hint``; the 7B model repeated the refused form in every round. This module turns
each validator error into one short, registry-true instruction with the nearest valid form: the
valid arguments of the primitive come from the Capability Registry (never hard-coded), the
replacement line is derived from the model's own source (``ast.parse`` and ``ast.unparse`` only:
the source is data and is never run here, invariant 16) and, for ``**`` of a dict that is part of
the request, from the key names of ``objective["params"]`` (key names only; the values are read
by the program at run time).

Iteration 2 (``casp-repair-v3``): the same kind of help for the errors of a RUN. A program that
passes the validator failed 11 of 20 dev tasks at run time with a message that names the fault
but not the repair (``EpisodeSet has no attribute 'x'``, ``key not found in the dict``, ``list
cannot be a dict key``, ``where: no field 'events'``, a coverage target with tuple keys) or
returned an empty answer. Each runtime error code now has one instruction with the nearest valid
form, derived the same way (the model's own source, the registry, the column names the SDK
reports in its own hint, the key names of the request); ``EmptyResult`` and ``BudgetExceeded``
get an instruction as well. A spent budget is final in the loop (the meter is shared by the
repair rounds), so the ``BudgetExceeded`` text can only reach a caller that renders it; the same
advice is in the prompt ``casp-gen-v3``.

Pure functions of their arguments, deterministic, no clock, no I/O. The text is part of the
generation options of the partition through :data:`REPAIR_TEXT_VERSION` (the CaSP rule: a changed
repair text is a new partition).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, cast

from pydantic import JsonValue

from robosearch.casp.lang.hints import close_matches
from robosearch.casp.lang.scrub import scrub_text
from robosearch.casp.lang.tables import (
    ALLOWED_BUILTINS,
    CTX_NAME,
    METHODS,
    PYTHON_BUILTIN_NAMES,
)
from robosearch.casp.registry import (
    FIELD_ALIASES,
    OPEN_KEYWORD_PRIMITIVES,
    POSITIONAL_ONLY_PRIMITIVES,
    available_entries,
)
from robosearch.casp.sdk.values import TWIN_COLUMNS
from robosearch.schemas import (
    EPISODE_FIELDS,
    WHERE_OPERATORS,
    CapabilityRegistry,
    ValidationErrorInfo,
)

__all__ = [
    "REPAIR_TEXT_VERSION",
    "RepairAdvisor",
    "fix_instructions",
]

REPAIR_TEXT_VERSION: Final[str] = "casp-repair-v3"
"""Version of the fix instructions and of the guidance lines of the repair message; part of the
generation options (a new value is a new partition: the CaSP rule). ``casp-repair-v1`` was the
plain list of errors and hints, ``casp-repair-v2`` added the instructions for validator errors."""

_FIX_CHARS: Final[int] = 900
_SNIPPET_CHARS: Final[int] = 300
_LIST_LIMIT: Final[int] = 24
_MAX_LINES_SHOWN: Final[int] = 6
_MAX_RESOLVE_DEPTH: Final[int] = 5
_QUOTED: Final[re.Pattern[str]] = re.compile(r"'([^']{1,64})'")
_NO_ARGUMENT: Final[re.Pattern[str]] = re.compile(r"^ctx\.(\w+) has no argument '([^']+)'")
_BINDING: Final[re.Pattern[str]] = re.compile(r"^(?:[a-z ]+ )?'([^']{1,64})' shadows")
_IDENT: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_ATTRIBUTE: Final[re.Pattern[str]] = re.compile(r"^(\w+) has no attribute '([^']{1,64})'")
_NO_FIELD: Final[re.Pattern[str]] = re.compile(r"^(\w+): no field '([^']{1,64})'")
_ROW_FIELD: Final[re.Pattern[str]] = re.compile(r"^(\w+) has no field '([^']{1,64})'")
_READABLE: Final[re.Pattern[str]] = re.compile(r"readable: ([\w, ]+)")
_COLUMNS_HINT: Final[re.Pattern[str]] = re.compile(r"fields: ([\w, ]+)")
_MUST_BE: Final[re.Pattern[str]] = re.compile(r"^(\w+): (\w+) must be ([^,]+?)(?:, got (\w+))?$")
_SPENT_CLASS: Final[re.Pattern[str]] = re.compile(r"budget of \d+ (\w+) primitive calls")
_OBJECTIVE_KEYS: Final[tuple[str, ...]] = ("question", "intent", "params")
_ORDER_OPERATORS: Final[frozenset[str]] = frozenset({"gt", "gte", "lt", "lte"})
_LOOP_NODES: Final[tuple[type[ast.AST], ...]] = (
    ast.For,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)

_NEUTRAL_NAMES: Final[Mapping[str, str]] = {
    # naming aids for a rebinding, not registry facts: the first free name is suggested
    "episodes": "pool",
    "twins": "pairs",
    "facts": "sheet",
    "segments_of": "segs",
    "episode_of": "owner",
    "group_by": "groups",
    "table": "tbl",
    "count": "n",
    "count_where": "n_where",
    "rate": "ratio",
    "mean": "avg",
    "median": "mid",
    "where": "kept",
    "sort": "ordered",
    "take": "top",
    "dedupe": "unique",
    "union": "merged",
    "quota_select": "chosen",
    "coverage": "cover",
    "search": "hits",
    "similar": "near",
    "check": "checked",
    "show": "shown",
    "summary": "info",
    "evidence": "proof",
    "result": "answer",
    "list": "items",
    "dict": "mapping",
    "set": "members",
    "tuple": "pair",
    "str": "text",
    "int": "whole",
    "float": "number",
    "bool": "flag",
    "min": "lowest",
    "max": "highest",
    "sum": "total",
    "len": "size",
    "abs": "magnitude",
    "round": "rounded",
    "sorted": "ranked",
    "range": "span",
    "zip": "paired",
    "enumerate": "numbered",
    "reversed": "backwards",
    "any": "some",
    "all": "every",
    "id": "ident",
    "type": "kind",
    "filter": "selected",
    "map": "mapped",
    "next": "following",
    "iter": "cursor",
    "format": "layout",
    "input": "given",
    "hash": "digest",
    "object": "thing",
    "ctx": "env",
}

_NODE_ADVICE: Final[Mapping[str, str]] = {
    "While": "there is no while loop: use `for x in <list or set or table>` or `for i in range(n)`",
    "Try": "there is no try/except: primitives return empty values for things that are absent and "
    "report real problems as errors that you read in the next round",
    "Import": "there is no import: everything comes from ctx and the builtins of the language",
    "ImportFrom": "there is no import: everything comes from ctx and the builtins of the language",
    "ClassDef": "there are no classes: use dicts, lists and functions defined with def",
    "With": "there is no with statement: call the primitives directly",
    "Raise": "there is no raise: finish with return ctx.result(unresolved=[...], stop=...)",
    "Assert": "there is no assert: use if and return ctx.result(unresolved=[...])",
    "Global": "there is no global or nonlocal: pass values as parameters and return them",
    "Nonlocal": "there is no global or nonlocal: pass values as parameters and return them",
    "Delete": "there is no del: build a new list or dict with a comprehension",
    "Yield": "there is no yield: build a list and return it",
    "YieldFrom": "there is no yield: build a list and return it",
    "Await": "there is no async or await: call the primitives directly",
    "Starred": "there is no * unpacking: use slicing (`xs[1:]`), `+` or a comprehension",
    "NamedExpr": "there is no := : assign on a line of its own",
    "AnnAssign": "write `x = value` without a type annotation",
    "Match": "there is no match statement: use if/elif/else",
    "MatchValue": "there is no match statement: use if/elif/else",
    "AsyncFor": "there is no async: use a plain for loop",
    "AsyncWith": "there is no async: call the primitives directly",
    "TypeAlias": "there are no type aliases: write plain assignments",
}

_STATIC_FIX: Final[Mapping[str, str]] = {
    "SyntaxError": (
        "the text is not valid Python: check brackets, quotes, colons and indentation; reply "
        "with one complete python code block that defines `def policy(ctx, objective):`"
    ),
    "SourceTooLarge": "write a much shorter program (fewer lines, no long literals)",
    "TooDeep": "flatten the nesting: use fewer nested calls, comprehensions or blocks",
    "TooManyNodes": "write a shorter program: fewer statements and fewer repeated expressions",
    "TooManyFunctions": "define fewer helper functions; inline the small ones",
    "ForbiddenName": (
        "a name, attribute or keyword may not start with an underscore: rename it without "
        "the leading underscore"
    ),
    "ForbiddenFormat": (
        "an f-string holds plain `{value}` only: no `!r`, no `=` and no `:format`; "
        "use str(value) or round(value, 2) before the f-string"
    ),
    "AliasedCallee": (
        "call a primitive or builtin directly (`ctx.name(...)`, `len(...)`); to pass one as a "
        "value wrap it in a lambda, and never store, return or pass `ctx` itself"
    ),
    "ComputedCallee": (
        "a call target is `ctx.<primitive>(...)`, a function you defined with def, a builtin of "
        "the language or an allowed method; a variable, a subscript or a call result cannot be "
        "called"
    ),
    "StoreIntoHandle": (
        "values are read-only: no `x[k] = v` and no `x.a = v`; build a new list with `.append`, "
        "`+` or a comprehension and a new dict with a dict display or comprehension"
    ),
    "RecursionRefused": "a function cannot call itself, directly or through others: use a for loop",
    "MissingEntry": (
        "define exactly `def policy(ctx, objective):` (two plain parameters, no defaults) at "
        "the top level and end it with `return ctx.result(...)`"
    ),
    "LiteralTooLarge": (
        "use a smaller number: integer literals stay below 2**63 and floats are finite"
    ),
}


_RUNTIME_CODES: Final[frozenset[str]] = frozenset(
    {
        "UnknownAttribute",
        "UnknownField",
        "KeyMissing",
        "InvalidValue",
        "WrongType",
        "TypeMismatch",
        "ArityMismatch",
        "UnboundName",
        "IndexOutOfRange",
        "BadArgument",
        "BadTable",
        "OutOfRange",
        "EmptyResult",
        "BudgetExceeded",
    }
)
"""The codes of errors that happen while a validated program runs (the repair loop classes
``PrimitiveError``, ``RuntimeError``, ``EmptyResult`` and ``BudgetExceeded``)."""


# ------------------------------------------------------------------------------ the advisor
@dataclass(frozen=True)
class RepairAdvisor:
    """The registry facts the fix instructions quote (built once per run from the registry).

    ``arguments`` maps a primitive to the keyword names of its signature in registry order
    (``positional_only`` primitives take none; the open-keyword primitives ``where`` and ``table``
    are listed in ``open_keyword``), ``returns`` to its return type, ``available`` is the names of
    the primitives of the index in registry order, ``value_types`` maps a primitive to the
    declared value type of each argument and ``cost_classes`` to its cost class (both used by the
    instructions for run errors).
    """

    arguments: Mapping[str, tuple[str, ...]]
    returns: Mapping[str, str]
    positional_only: frozenset[str]
    open_keyword: frozenset[str]
    available: tuple[str, ...]
    value_types: Mapping[str, Mapping[str, str]] = field(default_factory=lambda: {})
    cost_classes: Mapping[str, str] = field(default_factory=lambda: {})

    @classmethod
    def from_registry(cls, registry: CapabilityRegistry, *, index_name: str) -> RepairAdvisor:
        shown = available_entries(registry, index_name=index_name)
        return cls(
            arguments={e.name: tuple(p.name for p in e.signature) for e in registry.entries},
            returns={e.name: e.returns for e in registry.entries},
            positional_only=POSITIONAL_ONLY_PRIMITIVES,
            open_keyword=OPEN_KEYWORD_PRIMITIVES,
            available=tuple(e.name for e in shown),
            value_types={
                e.name: {p.name: p.value_type for p in e.signature} for e in registry.entries
            },
            cost_classes={e.name: e.cost_class for e in registry.entries},
        )

    @property
    def primitive_names(self) -> frozenset[str]:
        return frozenset(self.arguments)

    def keywords_of(self, primitive: str) -> tuple[str, ...] | None:
        """The accepted keyword names of ``primitive`` (``None``: unknown or open keywords)."""
        if primitive in self.open_keyword or primitive not in self.arguments:
            return None
        if primitive in self.positional_only:
            return ()
        return self.arguments[primitive]


# ------------------------------------------------------------------------------ small helpers
def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _unparse(node: ast.AST) -> str:
    try:
        return _cut(" ".join(ast.unparse(node).split()), _SNIPPET_CHARS)
    except (ValueError, RecursionError, TypeError):
        return ""


def _tick(text: str) -> str:
    return "`" + text.replace("`", "'") + "`"


def _names(items: Iterable[str]) -> str:
    shown = list(items)
    more = len(shown) - _LIST_LIMIT
    text = ", ".join(shown[:_LIST_LIMIT])
    return text if more <= 0 else f"{text}, ... (+{more})"


def _parse(source: str | None) -> ast.Module | None:
    if source is None:
        return None
    try:
        return ast.parse(source, filename="<policy>", mode="exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError):
        return None


def _ctx_primitive(call: ast.Call) -> str | None:
    func = call.func
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == CTX_NAME
    ):
        return func.attr
    return None


def _str_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _canonical(field: str) -> str:
    return FIELD_ALIASES.get(field, field)


def _is_episode_field(name: str) -> bool:
    return _canonical(name) in EPISODE_FIELDS


def _readable(hint: str | None) -> str:
    match = _READABLE.search(hint or "")
    return match.group(1).strip() if match is not None else ""


def _join_key(key: ast.expr) -> ast.expr:
    """``key`` as one text: ``"|".join(<cell>)`` (``tuple(cell)`` and a tuple of constants are
    unwrapped first)."""
    if isinstance(key, ast.Tuple) and all(
        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in key.elts
    ):
        return ast.Constant(value="|".join(str(cast("ast.Constant", e).value) for e in key.elts))
    inner = key
    if (
        isinstance(key, ast.Call)
        and isinstance(key.func, ast.Name)
        and key.func.id in ("tuple", "list")
        and len(key.args) == 1
    ):
        inner = key.args[0]
    if isinstance(inner, ast.Constant) and isinstance(inner.value, str):
        return inner
    return ast.Call(
        func=ast.Attribute(value=ast.Constant(value="|"), attr="join", ctx=ast.Load()),
        args=[inner],
        keywords=[],
    )


class _Fixer:
    """One fix instruction per error of one failed attempt (the state of a single call)."""

    def __init__(
        self,
        source: str | None,
        advisor: RepairAdvisor | None,
        objective: Mapping[str, JsonValue] | None,
    ) -> None:
        self.tree = _parse(source)
        self.lines = [] if source is None else source.splitlines()
        self.advisor = advisor
        self.objective = objective
        self.used: set[int] = set()
        self.listed_primitives = False
        self.parents: dict[int, ast.AST] = {}
        self.assigns: dict[str, list[tuple[int, ast.expr]]] = {}
        self.identifiers: set[str] = set()
        if self.tree is not None:
            for node in ast.walk(self.tree):
                for child in ast.iter_child_nodes(node):
                    self.parents[id(child)] = node
                if isinstance(node, ast.Name):
                    self.identifiers.add(node.id)
                elif isinstance(node, ast.arg):
                    self.identifiers.add(node.arg)
                elif isinstance(node, ast.FunctionDef):
                    self.identifiers.add(node.name)
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    self.assigns.setdefault(node.targets[0].id, []).append(
                        (node.lineno, node.value)
                    )

    # ------------------------------------------------------------------ dispatch
    def fix(self, info: ValidationErrorInfo) -> str | None:
        code = info.code
        text: str | None
        if code == "ForbiddenSyntax":
            text = self._forbidden_syntax(info)
        elif code == "BadBinding":
            text = self._bad_binding(info)
        elif code == "UnknownArgument":
            text = self._unknown_argument(info)
        elif code == "UnknownPrimitive":
            text = self._unknown_primitive(info)
        elif code == "ForbiddenAttribute":
            text = self._forbidden_attribute(info)
        elif code == "ForbiddenOperator":
            text = self._forbidden_operator(info)
        elif code in _RUNTIME_CODES:
            text = self._runtime(info)
        elif code in ("NoCodeBlock", "TruncatedBlock", "EmptyCodeBlock"):
            text = (
                "reply with exactly one python code block that holds the complete program "
                "`def policy(ctx, objective): ... return ctx.result(...)`; keep it short"
            )
        else:
            text = _STATIC_FIX.get(code)
        if text is None:
            return None
        return _cut(text, _FIX_CHARS)

    def _where(self, info: ValidationErrorInfo) -> str:
        return "" if info.line is None else f"line {info.line}: "

    # ------------------------------------------------------------------ ForbiddenSyntax
    def _forbidden_syntax(self, info: ValidationErrorInfo) -> str:
        message = info.message
        where = self._where(info)
        if message.startswith("** in a call"):
            return where + self._star_star(info)
        if message.startswith("GeneratorExp"):
            return where + self._generator(info)
        if message.startswith("dict unpacking"):
            return where + (
                "`**` is not allowed in a dict display: write the keys out (`{'a': x['a'], "
                "'b': x['b']}`) or build the dict with a dict comprehension"
            )
        node_name = message.split(" ", 1)[0]
        if node_name in _NODE_ADVICE and "is not part of PolicyPy" in message:
            return where + _NODE_ADVICE[node_name]
        if "outside a for loop" in message:
            return where + "break and continue are only allowed inside a for loop"
        if "top level" in message:
            return where + (
                "only `def` blocks may stand at the top level: move every other statement "
                "inside `def policy(ctx, objective):`"
            )
        if "default argument" in message:
            return where + (
                "a default value cannot use ctx: give the parameter no default and pass the "
                "value in the call, or compute it inside the function body"
            )
        if "for-else" in message:
            return where + "a for loop has no else block: test after the loop instead"
        if "annotations" in message:
            return where + "write plain names without type annotations"
        if "decorators" in message:
            return where + "define the function without a decorator"
        if "only plain positional-or-keyword parameters" in message:
            return where + (
                "give every function plain named parameters: no `*args`, no `**kwargs`, no "
                "keyword-only marker `*`"
            )
        if "literals are not allowed" in message:
            return where + "use only numbers, strings, True, False and None as constants"
        return where + "use def, return, assignment, if, for, comprehensions and calls only"

    def _star_star(self, info: ValidationErrorInfo) -> str:
        found = self._find_star_call(info.line)
        primitive = None if found is None else _ctx_primitive(found[0])
        keywords = None
        if self.advisor is not None and primitive is not None:
            keywords = self.advisor.keywords_of(primitive)
        if found is not None and primitive is not None:
            call, star = found
            resolved = self._resolve(star.value, 0)
            if resolved is not None:
                path, value = resolved
                if value is not None:
                    return self._star_replacement(call, primitive, path, value, keywords)
        return self._star_generic(primitive, keywords)

    def _find_star_call(self, line: int | None) -> tuple[ast.Call, ast.keyword] | None:
        if self.tree is None or line is None:
            return None
        candidates: list[tuple[int, ast.Call, ast.keyword]] = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg is None and kw.lineno == line and id(kw) not in self.used:
                        candidates.append((kw.col_offset, node, kw))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        _, call, kw = candidates[0]
        self.used.add(id(kw))
        return call, kw

    def _star_generic(self, primitive: str | None, keywords: tuple[str, ...] | None) -> str:
        names = [k for k in (keywords or ()) if k][:2]
        shown = ", ".join(f"{n}=<value>" for n in names) or "name=<value>"
        target = f"ctx.{primitive}" if primitive is not None else "the call"
        valid = ""
        if keywords:
            valid = f" Valid arguments of ctx.{primitive}: {_names(keywords)}."
        return (
            f"`**` is not allowed in a call: write every filter as its own keyword, for "
            f"example {_tick(f'{target}({shown})')}, and read each value from the dict by key "
            f'(`d["<key>"]`). objective has only the keys question, intent and params: a dict '
            f'of the request is `objective["params"][<its key>]`, and its key names are in the '
            f"parameters JSON of the task message.{valid}"
        )

    def _star_replacement(
        self,
        call: ast.Call,
        primitive: str,
        path: ast.expr,
        value: Mapping[str, JsonValue],
        keywords: tuple[str, ...] | None,
    ) -> str:
        explicit = [kw for kw in call.keywords if kw.arg is not None]
        taken = {kw.arg for kw in explicit}
        kept: list[str] = []
        dropped: list[str] = []
        for key in sorted(value):
            if not _IDENT.fullmatch(key) or key in taken:
                continue
            if keywords is None or key in keywords:
                kept.append(key)
            else:
                dropped.append(key)
        new_kws = [
            ast.keyword(
                arg=key,
                value=ast.Subscript(value=path, slice=ast.Constant(value=key), ctx=ast.Load()),
            )
            for key in kept
        ]
        replacement = ast.Call(func=call.func, args=call.args, keywords=[*new_kws, *explicit])
        text = _unparse(replacement)
        out = f"`**` is not allowed in a call. Replace the call by {_tick(text)}"
        if dropped:
            out += (
                f". The keys {_names(dropped)} are not arguments of ctx.{primitive} "
                f"(valid: {_names(keywords or ())}): apply each with "
                "ctx.where(result, key=value) or leave it out"
            )
        return out + "."

    def _resolve(
        self, expr: ast.expr, depth: int
    ) -> tuple[ast.expr, Mapping[str, JsonValue] | None] | None:
        """The path expression and the dict value of ``expr`` when it is data of the objective."""
        if depth > _MAX_RESOLVE_DEPTH:
            return None
        if isinstance(expr, ast.Name):
            if expr.id == "objective":
                return expr, self.objective
            history = self.assigns.get(expr.id)
            if not history:
                return None
            earlier = [h for h in history if h[0] <= getattr(expr, "lineno", 10**9)]
            target = (earlier or history)[-1][1]
            return self._resolve(target, depth + 1)
        if isinstance(expr, ast.Subscript):
            key = _str_key(expr.slice)
            if key is None:
                return None
            base = self._resolve(expr.value, depth + 1)
            if base is None:
                return None
            base_path, base_value = base
            if base_value is None:
                return None
            if key in base_value:
                return self._descend(base_path, key, base_value[key])
            params = base_value.get("params")
            if (
                isinstance(expr.value, ast.Name)
                and expr.value.id == "objective"
                and isinstance(params, dict)
                and key in cast("dict[str, JsonValue]", params)
            ):
                params_path = ast.Subscript(
                    value=base_path, slice=ast.Constant(value="params"), ctx=ast.Load()
                )
                return self._descend(params_path, key, cast("dict[str, JsonValue]", params)[key])
            return None
        return None

    @staticmethod
    def _descend(
        path: ast.expr, key: str, child: JsonValue
    ) -> tuple[ast.expr, Mapping[str, JsonValue] | None]:
        node = ast.Subscript(value=path, slice=ast.Constant(value=key), ctx=ast.Load())
        if isinstance(child, dict):
            return node, cast("dict[str, JsonValue]", child)
        return node, None

    # ------------------------------------------------------------------ GeneratorExp
    def _generator(self, info: ValidationErrorInfo) -> str:
        generic = (
            "a generator expression is not allowed: write a list comprehension with square "
            "brackets inside the call, for example `all([x in ys for x in xs])`, "
            "`any([...])`, `sum([...])` or `len([...])`"
        )
        if self.tree is None or info.line is None:
            return generic
        found = [
            n
            for n in ast.walk(self.tree)
            if isinstance(n, ast.GeneratorExp) and n.lineno == info.line and id(n) not in self.used
        ]
        if not found:
            return generic
        found.sort(key=lambda n: n.col_offset)
        node = found[0]
        self.used.add(id(node))
        listcomp = ast.ListComp(elt=node.elt, generators=node.generators)
        parent = self.parents.get(id(node))
        shown: ast.AST = listcomp
        if isinstance(parent, ast.Call) and node in parent.args:
            args = [listcomp if arg is node else arg for arg in parent.args]
            shown = ast.Call(func=parent.func, args=args, keywords=parent.keywords)
        return f"a generator expression is not allowed: replace it by {_tick(_unparse(shown))}"

    # ------------------------------------------------------------------ BadBinding
    def _bad_binding(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        quoted = _QUOTED.search(info.message)
        name = quoted.group(1) if quoted is not None else None
        if "duplicate parameter" in info.message:
            return where + "give every parameter of a function a different name"
        if "defined twice" in info.message:
            return where + "define each function once, under a different name per function"
        if name is None or _BINDING.match(info.message) is None:
            return where + "choose another name that is not ctx, a builtin or a primitive"
        free = self._free_name(name)
        uses = self._lines_of(name)
        lines = ""
        if uses:
            shown = ", ".join(str(n) for n in uses[:_MAX_LINES_SHOWN])
            lines = f" on every line that uses it (lines {shown})"
        example = ""
        if info.line is not None and 0 < info.line <= len(self.lines):
            row = self.lines[info.line - 1].strip()
            renamed = re.sub(rf"(?<![\w.]){re.escape(name)}\b", free, row, count=1)
            if renamed != row:
                example = f", for example {_tick(_cut(renamed, 160))}"
        use = ""
        if name in (self.advisor.primitive_names if self.advisor is not None else ()):
            use = f" The primitive is still called as ctx.{name}(...)."
        return (
            f"{where}the name {_tick(name)} is reserved (ctx, a builtin or a primitive): rename "
            f"the variable to {_tick(free)}{lines}{example}.{use}"
        )

    def _taken(self) -> set[str]:
        reserved = {CTX_NAME} | set(ALLOWED_BUILTINS) | set(PYTHON_BUILTIN_NAMES)
        if self.advisor is not None:
            reserved |= set(self.advisor.primitive_names)
        return reserved | self.identifiers

    def _free_name(self, name: str) -> str:
        taken = self._taken()
        preferred = _NEUTRAL_NAMES.get(name)
        stem = name.lstrip("_") or "value"
        candidates = [c for c in (preferred, f"{stem}_rows", f"my_{stem}", f"{stem}_x") if c]
        for candidate in candidates:
            if candidate not in taken and candidate.isidentifier():
                return candidate
        for n in range(2, 100):
            candidate = f"{stem}_{n}"
            if candidate not in taken:
                return candidate
        return f"{stem}_free"

    def _lines_of(self, name: str) -> list[int]:
        if self.tree is None:
            return []
        lines: set[int] = set()
        for node in ast.walk(self.tree):
            if (
                (isinstance(node, ast.Name) and node.id == name)
                or (isinstance(node, ast.arg) and node.arg == name)
                or (isinstance(node, ast.FunctionDef) and node.name == name)
            ):
                lines.add(node.lineno)
        return sorted(lines)

    # ------------------------------------------------------------------ UnknownArgument
    def _unknown_argument(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        match = _NO_ARGUMENT.match(info.message)
        if match is None:
            return where + "use only the argument names of the signature in the reference"
        primitive, argument = match.group(1), match.group(2)
        keywords = None if self.advisor is None else self.advisor.keywords_of(primitive)
        head = f"ctx.{primitive} has no argument {_tick(argument)}"
        if keywords is not None and not keywords:
            return (
                f"{where}{head}: ctx.{primitive} takes positional arguments only, "
                f"for example {_tick(f'ctx.{primitive}(value, ...)')}"
            )
        valid = f" Valid arguments of ctx.{primitive}: {_names(keywords)}." if keywords else ""
        near = close_matches(argument, keywords or ())
        found = self._find_keyword(info.line, primitive, argument)
        base, separator, operator = argument.partition("__")
        accepts_fields = keywords is not None and _canonical(base) in keywords
        returns_set = (
            self.advisor.returns.get(primitive) == "episode_set"
            if self.advisor is not None
            else primitive == "episodes"
        )
        if (
            separator
            and operator in ("in", "eq")
            and keywords is not None
            and (base in keywords or _canonical(base) in keywords)
        ):
            target = base if base in keywords else _canonical(base)
            fixed = self._call_with(found, drop=argument, add=(target, None))
            how = (
                f" Write {_tick(fixed)}"
                if fixed
                else f" Write {_tick(f'{target}=<value or list>')}"
            )
            return (
                f"{where}{head}: a value or a list of values (any of) is written as a plain "
                f"keyword.{how}.{valid}"
            )
        if (
            returns_set
            and (not separator or operator in WHERE_OPERATORS)
            and _is_episode_field(base)
            and not accepts_fields
        ):
            inner = self._call_with(found, drop=argument, add=None)
            outer = (
                f"ctx.where({inner or f'ctx.{primitive}()'}, {argument}="
                f"{self._value_text(found, argument)})"
            )
            return (
                f"{where}{head}: a condition on the field {_tick(base)} belongs to ctx.where "
                f"on the set. Write {_tick(_cut(outer, _SNIPPET_CHARS))}.{valid}"
            )
        if (
            not separator
            and argument in FIELD_ALIASES
            and FIELD_ALIASES[argument] in (keywords or ())
        ):
            return (
                f"{where}{head}: use the canonical name {_tick(FIELD_ALIASES[argument])} "
                f"(alias {argument} = {FIELD_ALIASES[argument]}).{valid}"
            )
        hint = f" Closest: {', '.join(_tick(n) for n in near)}." if near else ""
        return f"{where}{head}.{hint}{valid}"

    def _find_keyword(
        self, line: int | None, primitive: str, argument: str
    ) -> tuple[ast.Call, ast.keyword] | None:
        if self.tree is None or line is None:
            return None
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call) and _ctx_primitive(node) == primitive:
                for kw in node.keywords:
                    if kw.arg == argument and kw.lineno == line:
                        return node, kw
        return None

    @staticmethod
    def _value_text(found: tuple[ast.Call, ast.keyword] | None, argument: str) -> str:
        del argument
        if found is None:
            return "<value>"
        return _unparse(found[1].value) or "<value>"

    @staticmethod
    def _call_with(
        found: tuple[ast.Call, ast.keyword] | None,
        *,
        drop: str,
        add: tuple[str, None] | None,
    ) -> str:
        """The offending call without the keyword ``drop`` (and, for ``add``, with the plain
        keyword of that name taking the dropped value)."""
        if found is None:
            return ""
        call, offending = found
        # a ``**`` entry is refused itself (and has its own instruction): never echo it back
        kept = [kw for kw in call.keywords if kw.arg is not None and kw.arg != drop]
        if add is not None:
            kept.append(ast.keyword(arg=add[0], value=offending.value))
        return _unparse(ast.Call(func=call.func, args=call.args, keywords=kept))

    # ------------------------------------------------------------------ the other codes
    def _unknown_primitive(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        quoted = _QUOTED.search(info.message)
        name = quoted.group(1) if quoted is not None else "?"
        available = () if self.advisor is None else self.advisor.available
        near = close_matches(name, available)
        listing = f" The primitives are: {_names(available)}." if available else ""
        if self.listed_primitives:
            listing = ""
        self.listed_primitives = True
        closest = f" Closest: {', '.join('ctx.' + n for n in near)}." if near else ""
        if info.message.startswith("ctx has no primitive"):
            field = (
                f" A field is read as {_tick(f'row.{name}')} or {_tick(f'row[{name!r}]')} "
                f"inside a loop or comprehension, never called as ctx.{name}()."
                if _is_episode_field(name)
                else ""
            )
            if field:
                closest = ""
            return f"{where}ctx.{name} is not a primitive.{field}{closest}{listing}"
        if self.advisor is not None and name in self.advisor.primitive_names:
            return f"{where}call the primitive as ctx.{name}(...)."
        near_names = close_matches(name, self.identifiers | set(ALLOWED_BUILTINS))
        near_text = f" Closest: {', '.join(_tick(n) for n in near_names)}." if near_names else ""
        return (
            f"{where}the name {_tick(name)} is not defined: assign it before you use it, "
            f"or call a primitive as ctx.<name>(...).{near_text}"
        )

    def _forbidden_attribute(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        if "starts with an underscore" in info.message:
            return where + _STATIC_FIX["ForbiddenName"]
        quoted = _QUOTED.search(info.message)
        name = quoted.group(1) if quoted is not None else "?"
        allowed = {t.__name__: sorted(names) for t, names in METHODS.items()}
        listing = "; ".join(f"{t}: {', '.join(names)}" for t, names in allowed.items())
        near = close_matches(name, {n for names in allowed.values() for n in names})
        closest = f" Closest: {', '.join(_tick(n) for n in near)}." if near else ""
        return (
            f"{where}the method {_tick(name)} is not allowed. Allowed methods: {listing}.{closest}"
        )

    def _forbidden_operator(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        message = info.message
        if "repetition" in message:
            return where + "build a repeated list with a comprehension: `[0 for i in range(n)]`"
        if "formatting" in message:
            return where + "use an f-string without conversions or format specs instead of `%`"
        if "identity comparison" in message:
            return where + "use `==` to compare values; `is` only against None, True or False"
        return where + (
            "only the operators `+ - * / // %` on numbers (and `+` on strings or lists), the "
            "comparisons and `and`/`or`/`not` exist: no `**` power, no shifts, no bit operators; "
            "write `x * x` instead of `x ** 2`"
        )

    # ------------------------------------------------------------------ errors of a run
    def _runtime(self, info: ValidationErrorInfo) -> str | None:
        code = info.code
        if code == "UnknownAttribute":
            return self._unknown_attribute(info)
        if code == "UnknownField":
            return self._unknown_field(info)
        if code == "KeyMissing":
            return self._key_missing(info)
        if code == "InvalidValue":
            return self._invalid_value(info)
        if code == "WrongType":
            return self._wrong_type(info)
        if code == "EmptyResult":
            return self._empty_result(info)
        if code == "BudgetExceeded":
            return self._budget_exceeded(info)
        return self._generic_runtime(info)

    def _calls_spanning(self, line: int | None, primitive: str | None = None) -> list[ast.Call]:
        """The ``ctx.<primitive>`` calls whose lines include ``line``, the innermost first."""
        if self.tree is None or line is None:
            return []
        found: list[ast.Call] = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call):
                continue
            name = _ctx_primitive(node)
            end = node.end_lineno if node.end_lineno is not None else node.lineno
            if name is None or not node.lineno <= line <= end:
                continue
            if primitive is None or name == primitive:
                found.append(node)
        found.sort(key=lambda n: (n.end_lineno or n.lineno) - n.lineno)
        return found

    def _dicts_spanning(self, line: int | None) -> list[ast.DictComp | ast.Dict]:
        if self.tree is None or line is None:
            return []
        found: list[ast.DictComp | ast.Dict] = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.DictComp | ast.Dict):
                end = node.end_lineno if node.end_lineno is not None else node.lineno
                if node.lineno <= line <= end:
                    found.append(node)
        found.sort(key=lambda n: (n.end_lineno or n.lineno) - n.lineno)
        return found

    def _statement_text(self, line: int | None) -> str:
        if line is None or not 0 < line <= len(self.lines):
            return ""
        return _cut(" ".join(self.lines[line - 1].split()), 160)

    # ------------------------------------------------------------------ UnknownAttribute
    def _unknown_attribute(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        match = _ATTRIBUTE.match(info.message)
        if match is None:
            return where + (
                "read only the attributes that the hint lists; a field of a row is `row.field`"
            )
        kind, attribute = match.group(1), match.group(2)
        readable = _readable(info.hint)
        shown = f" Readable on this {kind}: {readable}." if readable else ""
        if kind in ("EpisodeSet", "SegmentSet", "Table", "Groups"):
            head = (
                f"{where}this {kind} is a collection of rows and has no field attribute "
                f"{_tick(attribute)}: read a field from ONE row, in a loop (`for row in x:` and "
                f"`row.{attribute}`) or as a list (`[row.{attribute} for row in x]`)."
            )
            return head + self._collection_extra(info, attribute) + shown
        near = close_matches(attribute, readable.split(", ")) if readable else []
        closest = f" Closest: {', '.join(_tick(n) for n in near)}." if near else ""
        return f"{where}this {kind} has no attribute {_tick(attribute)}.{closest}{shown}"

    def _collection_extra(self, info: ValidationErrorInfo, attribute: str) -> str:
        extra = ""
        line = info.line
        pair_fix = self._pair_condition_fix(line)
        if pair_fix is not None:
            extra += " " + pair_fix
        if self._calls_spanning(line, "episode_of"):
            extra += (
                " ctx.episode_of maps a SEGMENT (a row, id or set from ctx.search or ctx.similar) "
                "to its episode; it does not look up the episode of a pair or of an episode set."
            )
        if self._calls_spanning(line, "table") and _is_episode_field(attribute):
            extra += (
                " The keyword values of ctx.table are aggregates only (count, count_where, rate, "
                "mean, median); a list of episodes is returned with ctx.result(items=<the set>)."
            )
        return extra

    def _pair_condition_fix(self, line: int | None) -> str | None:
        """What to write instead of a condition that looks the anchor up for a pair table.

        ``ctx.where(pairs, twin_value__gt=<lookup>)`` becomes ``ctx.where(pairs, delta__gt=0)``;
        an equality test of the twin against the anchor (``axis__ne`` and the like) is dropped,
        because every row of a pair table already differs on its axis. Only when the registry has
        a ``twins`` table with a ``delta`` column.
        """
        if self.advisor is None or self.advisor.returns.get("twins") != "table":
            return None
        if "delta" not in TWIN_COLUMNS:
            return None
        for call in self._calls_spanning(line, "where"):
            for kw in call.keywords:
                if kw.arg is None:
                    continue
                base, _, operator = kw.arg.partition("__")
                if base not in ("twin_value", "axis"):
                    continue
                others = [k for k in call.keywords if k is not kw]
                if base == "twin_value" and operator in _ORDER_OPERATORS:
                    others.append(
                        ast.keyword(arg=f"delta__{operator}", value=ast.Constant(value=0))
                    )
                    rewritten = _unparse(ast.Call(func=call.func, args=call.args, keywords=others))
                    return (
                        "The pair table of ctx.twins already compares each twin with its anchor: "
                        "its column `delta` is twin_value minus episode_value, so a twin with a "
                        "higher (lower) value is a row with delta above (below) 0. Write "
                        f"{_tick(rewritten)}."
                    )
                if operator in ("ne", "eq"):
                    kept = (
                        _unparse(ast.Call(func=call.func, args=call.args, keywords=others))
                        if others
                        else _unparse(call.args[0])
                        if call.args
                        else ""
                    )
                    return (
                        "Every row of the pair table of ctx.twins already differs from its "
                        "anchor on the axis you asked for, so this condition is not needed"
                        + (f": use {_tick(kept)}" if kept else "")
                        + "."
                    )
        return None

    # ------------------------------------------------------------------ UnknownField
    def _unknown_field(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        match = _NO_FIELD.match(info.message)
        if match is None:
            return where + "name only columns that the table you pass really has"
        primitive, name = match.group(1), match.group(2)
        columns_match = _COLUMNS_HINT.search(info.hint or "")
        columns = [c for c in columns_match.group(1).split(", ") if c] if columns_match else []
        head = f"{where}the set or table given to ctx.{primitive} has no column {_tick(name)}"
        if columns:
            head += f" (its columns: {', '.join(columns)})"
        head += "."
        if "event" in name.lower():
            return head + (
                " Event sequences are not columns of any set or table: give the narrowed episode "
                'set to `ctx.check(<set>, "has_events", [<tokens in order>])` as the LAST step, '
                "keep `passed` with ctx.where and read `subject_id`."
            )
        if name == "episode_id" and "subject_id" in columns:
            return head + (
                " This is the table of ctx.check (its id column is `subject_id`), not an episode "
                "set: run ctx.twins and `ctx.where(<set>, episode_id__in=[...])` on the episode "
                "sets BEFORE the check, then read the ids at the end with "
                "`[row.subject_id for row in ctx.where(seen, passed=True)]`."
            )
        if _is_episode_field(name) and columns:
            return head + (
                " A condition on a field of an episode belongs to ctx.where on the episode SET, "
                "before ctx.twins or ctx.table builds the table."
            )
        near = close_matches(name, columns)
        if near:
            head += f" Closest: {', '.join(_tick(n) for n in near)}."
        return head

    # ------------------------------------------------------------------ KeyMissing
    def _key_missing(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        row = _ROW_FIELD.match(info.message)
        if row is not None:
            readable = _readable(info.hint)
            tail = f" Readable: {readable}." if readable else ""
            return (
                f"{where}this {row.group(1)} has no field {_tick(row.group(2))}: read only the "
                f"columns that the table or row has (see the observation).{tail}"
            )
        generic = (
            f"{where}a dict key that is not there stops the program: read an optional key with "
            '`d.get("key")` (None when absent)'
        )
        if self.tree is None or self.objective is None or info.line is None:
            return generic + "."
        for node in ast.walk(self.tree):
            if not (isinstance(node, ast.Subscript) and node.lineno == info.line):
                continue
            key = _str_key(node.slice)
            base = self._resolve(node.value, 0) if key is not None else None
            if key is None or base is None:
                continue
            path, value = base
            if value is None or key in value:
                continue
            if isinstance(node.value, ast.Name) and node.value.id == "objective":
                params = value.get("params")
                if isinstance(params, dict) and key in cast("dict[str, JsonValue]", params):
                    fixed = _unparse(
                        ast.Subscript(
                            value=ast.Subscript(
                                value=path, slice=ast.Constant(value="params"), ctx=ast.Load()
                            ),
                            slice=ast.Constant(value=key),
                            ctx=ast.Load(),
                        )
                    )
                    return (
                        f"{where}objective has only the keys {', '.join(_OBJECTIVE_KEYS)}; "
                        f"{_tick(key)} is a key of its params. Write {_tick(fixed)}."
                    )
            available = sorted(value)
            near = close_matches(key, available)
            closest = f" Closest: {', '.join(_tick(n) for n in near)}." if near else ""
            return (
                f"{where}the dict {_tick(_unparse(node.value))} has no key {_tick(key)}; its keys "
                f"are: {_names(available)}.{closest} Read an optional key with "
                f"{_tick(_unparse(node.value) + '.get(' + repr(key) + ')')}."
            )
        return generic + "."

    # ------------------------------------------------------------------ InvalidValue
    def _invalid_value(self, info: ValidationErrorInfo) -> str | None:
        where = self._where(info)
        if "cannot be a dict key or set member" in info.message:
            return where + self._dict_key_fix(self._dicts_spanning(info.line))
        if "cannot be turned into text" in info.message:
            return where + "an f-string or str() takes numbers, strings, booleans and None only"
        if "not in the list" in info.message or "not in the tuple" in info.message:
            return where + "test `x in values` before `values.index(x)`"
        return None

    def _dict_key_fix(self, dicts: Sequence[ast.DictComp | ast.Dict]) -> str:
        rule = (
            "a dict key must be one text or number, not a list or a tuple: ctx.coverage names a "
            "bucket by its key values joined with `|` (one field: the value itself; two fields: "
            "`a|b`)"
        )
        for node in dicts:
            if isinstance(node, ast.DictComp):
                fixed = ast.DictComp(
                    key=_join_key(node.key), value=node.value, generators=node.generators
                )
                return f"{rule}. Write {_tick(_unparse(fixed))}."
            keys = [_join_key(k) for k in node.keys if k is not None]
            if len(keys) == len(node.keys):
                fixed_dict = ast.Dict(keys=cast("list[ast.expr | None]", keys), values=node.values)
                return f"{rule}. Write {_tick(_unparse(fixed_dict))}."
        return rule + ': `{"|".join(cell): value for cell in cells}`.'

    # ------------------------------------------------------------------ WrongType
    def _wrong_type(self, info: ValidationErrorInfo) -> str:
        where = self._where(info)
        message = info.message
        if message.startswith("coverage: targets must be a dict with string keys"):
            for call in self._calls_spanning(info.line, "coverage"):
                target = self._argument(call, "targets", self._position("coverage", "targets"))
                if target is None:
                    continue
                resolved = self._through_name(target)
                if isinstance(resolved, ast.DictComp | ast.Dict):
                    return where + self._dict_key_fix([resolved])
            return where + self._dict_key_fix([])
        match = _MUST_BE.match(message)
        if match is None:
            return where + self._signature_note(message.partition(":")[0])
        primitive, argument, expected, got = match.groups()
        wrote = ""
        for call in self._calls_spanning(info.line, primitive):
            node = self._argument(call, argument, self._position(primitive, argument))
            if node is not None:
                wrote = f" You wrote {_tick(_unparse(node))}."
                break
        gotten = f"; the value you passed is a {got}" if got else ""
        declared = ""
        if self.advisor is not None:
            kind = self.advisor.value_types.get(primitive, {}).get(argument)
            if kind is not None:
                declared = f" (declared type in the reference: {kind})"
        head = (
            f"{where}`{argument}` of ctx.{primitive} must be {expected}{gotten}{declared}.{wrote}"
        )
        if primitive == "episodes" and "list of strings" in expected:
            return head + (
                " A filter takes one flat text or one flat list of texts (any of); a list inside "
                "a list, a dict or a whole cell such as [value_a, value_b] is refused. A cell of "
                "several fields is not a filter: put only the plain filters of the request into "
                "ctx.episodes, and name the cell fields in `by=` of ctx.quota_select or in "
                "`keys=` of ctx.group_by."
            )
        return head

    def _signature_note(self, primitive: str) -> str:
        if self.advisor is None or primitive not in self.advisor.arguments:
            return "check the type of every argument against the signature in the reference"
        types = self.advisor.value_types.get(primitive, {})
        pairs = ", ".join(f"{n}: {types.get(n, 'any')}" for n in self.advisor.arguments[primitive])
        return f"ctx.{primitive} takes {pairs or 'positional arguments only'}"

    def _position(self, primitive: str, argument: str) -> int | None:
        """The positional index of ``argument`` in the signature of ``primitive`` (if any)."""
        if self.advisor is None or self.advisor.keywords_of(primitive) in (None, ()):
            return None
        names = self.advisor.arguments.get(primitive, ())
        return names.index(argument) if argument in names else None

    def _argument(self, call: ast.Call, name: str, position: int | None) -> ast.expr | None:
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        if position is not None and position < len(call.args):
            return call.args[position]
        return None

    def _through_name(self, node: ast.expr) -> ast.expr:
        depth = 0
        while isinstance(node, ast.Name) and depth < _MAX_RESOLVE_DEPTH:
            history = self.assigns.get(node.id)
            if not history:
                break
            node = history[-1][1]
            depth += 1
        return node

    # ------------------------------------------------------------------ other run errors
    def _generic_runtime(self, info: ValidationErrorInfo) -> str | None:
        where = self._where(info)
        code = info.code
        statement = self._statement_text(info.line)
        shown = f" The statement is {_tick(statement)}." if statement else ""
        prefix = info.message.partition(":")[0]
        if code == "UnboundName":
            return where + (
                "assign the name on a line before you use it, in the body of the function (a name "
                "that is set only inside an if or a for block may not exist afterwards)." + shown
            )
        if code == "IndexOutOfRange":
            return where + (
                "test `len(x) > 0` (or `len(x) > i`) before you read `x[0]` or `x[i]`; a set or "
                "table that is empty has no first row." + shown
            )
        if code == "ArityMismatch":
            return where + "call the function with exactly the parameters it declares." + shown
        if code == "TypeMismatch":
            return where + (
                "an operation got a value of the wrong kind: compare numbers with numbers and "
                "texts with texts, and drop null cells with `ctx.where(x, field__ne=None)` before "
                "you order or add them." + shown
            )
        if self.advisor is not None and prefix in self.advisor.arguments:
            return where + self._signature_note(prefix) + "." + shown
        return None

    # ------------------------------------------------------------------ EmptyResult
    def _empty_result(self, info: ValidationErrorInfo) -> str:
        del info
        returned: list[str] = []
        conditions: list[str] = []
        for call in self._all_ctx_calls():
            name = _ctx_primitive(call)
            if name == "result":
                for kw in call.keywords:
                    if kw.arg in ("items", "table") and isinstance(kw.value, ast.Name):
                        returned.append(kw.value.id)
            elif name in ("episodes", "where"):
                for kw in call.keywords:
                    if kw.arg is not None:
                        conditions.append(kw.arg)
        subject = f"`{returned[0]}`" if returned else "the set or table you return"
        seen = ""
        if conditions:
            seen = f" The conditions in your program: {_names(dict.fromkeys(conditions))}."
        return (
            "the answer is empty. In the observation find the first handle whose `count` is 0 "
            "(or far below what the question implies): that call, or one condition on it, is "
            "the cause. Remove every condition that the question does not state, and check that "
            "a value you filter on is one that exists (see the sample rows)."
            f"{seen} If every condition comes from the question and {subject} really has 0 rows, "
            f"that is the answer: `if len({returned[0] if returned else 'x'}) == 0:` return "
            '`ctx.result(unresolved=["no episode matches ..."], stop="no_results")`. A twin '
            "axis that does not exist for a scenario gives an empty pair table: also an answer."
        )

    def _all_ctx_calls(self) -> list[ast.Call]:
        if self.tree is None:
            return []
        return [n for n in ast.walk(self.tree) if isinstance(n, ast.Call) and _ctx_primitive(n)]

    # ------------------------------------------------------------------ BudgetExceeded
    def _budget_exceeded(self, info: ValidationErrorInfo) -> str:
        kind = info.message.partition(":")[0].strip()
        if kind == "calls":
            spent = _SPENT_CLASS.search(info.message)
            klass = spent.group(1) if spent is not None else None
            looped = self._looped_calls(klass)
            where = ""
            if looped:
                line, name = looped[0]
                where = (
                    f" Line {line} calls ctx.{name} once for every element of a loop: that is "
                    f"one {klass or 'charged'} call per element."
                )
            return (
                "a call budget is spent; failed runs keep what they used."
                f"{where} Give the whole set to ONE call (for events: narrow the set with "
                'ctx.episodes, ctx.twins and ctx.where first, then `ctx.check(<set>, "has_events", '
                "[...])` once) and read the result table with a comprehension."
            )
        if kind == "rows":
            return (
                "too many rows were materialised: filter with ctx.episodes arguments first, build "
                "fewer intermediate sets and tables, and take the aggregate instead of the rows."
            )
        if kind in ("output_rows", "output_bytes"):
            return (
                "the answer is larger than the output limit: return an aggregate table or "
                "ctx.take(x, n)."
            )
        return "a budget is spent: write a program that needs fewer calls, rows and steps."

    def _looped_calls(self, klass: str | None) -> list[tuple[int, str]]:
        if self.tree is None or self.advisor is None:
            return []
        found: list[tuple[int, str]] = []
        for call in self._all_ctx_calls():
            name = _ctx_primitive(call)
            if name is None:
                continue
            cost = self.advisor.cost_classes.get(name)
            if cost is None or cost == "free" or (klass is not None and cost != klass):
                continue
            node: ast.AST | None = self.parents.get(id(call))
            while node is not None:
                if isinstance(node, _LOOP_NODES):
                    found.append((call.lineno, name))
                    break
                node = self.parents.get(id(node))
        return sorted(found)


def fix_instructions(
    errors: Sequence[ValidationErrorInfo],
    *,
    source: str | None = None,
    advisor: RepairAdvisor | None = None,
    objective: Mapping[str, JsonValue] | None = None,
) -> list[str | None]:
    """One fix instruction (or ``None`` when the code has none) per error, in the order given.

    ``source`` is the code block of the failed attempt (line 1 is its first line), ``advisor``
    carries the registry facts and ``objective`` the objective of the task
    (``question``, ``intent``, ``params``): only the KEY names of ``params`` are read, to write
    the explicit keywords that replace a ``**`` of a dict of the request. Without them the
    instruction is generic but still names the valid form. Text derived from the model's code is
    scrubbed and cut; the code is only parsed, never run.
    """
    fixer = _Fixer(source, advisor, objective)
    out: list[str | None] = []
    for info in errors:
        text = fixer.fix(info)
        out.append(None if text is None else scrub_text(text, _FIX_CHARS + 120))
    return out
