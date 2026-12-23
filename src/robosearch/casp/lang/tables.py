"""Closed tables of the PolicyPy language: builtins, methods, reserved names, operators."""

from __future__ import annotations

import ast
from typing import Final

ALLOWED_BUILTINS: Final[frozenset[str]] = frozenset(
    {
        "len",
        "min",
        "max",
        "sum",
        "sorted",
        "range",
        "enumerate",
        "zip",
        "abs",
        "round",
        "any",
        "all",
        "int",
        "float",
        "str",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "reversed",
    }
)
"""The only builtins a policy may call (spec 4.9.6)."""

PYTHON_BUILTIN_NAMES: Final[frozenset[str]] = frozenset(
    {
        "print", "open", "eval", "exec", "compile", "input", "getattr", "setattr", "delattr",
        "hasattr", "vars", "globals", "locals", "dir", "type", "object", "id", "hash", "repr",
        "ascii", "format", "map", "filter", "next", "iter", "isinstance", "issubclass", "callable",
        "divmod", "pow", "bin", "hex", "oct", "ord", "chr", "bytes", "bytearray", "memoryview",
        "frozenset", "slice", "property", "staticmethod", "classmethod", "super", "complex",
        "exit", "quit", "breakpoint", "help", "copyright", "credits", "license", "NotImplemented",
        "Ellipsis", "True", "False", "None", "Exception", "BaseException",
    }
)  # fmt: skip
"""Python builtins that are not callable from a policy but may not be rebound either."""

METHODS: Final[dict[type, frozenset[str]]] = {
    str: frozenset({"lower", "upper", "startswith", "endswith", "split", "join", "strip"}),
    list: frozenset({"append", "extend", "index", "count"}),
    dict: frozenset({"get", "keys", "values", "items"}),
    set: frozenset({"add", "union", "intersection", "difference"}),
    tuple: frozenset({"index", "count"}),
}
"""The closed method table per value type (spec 4.9.6)."""

ALLOWED_METHOD_NAMES: Final[frozenset[str]] = frozenset(
    name for names in METHODS.values() for name in names
)

ALLOWED_BINOPS: Final[tuple[type[ast.operator], ...]] = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
)
ALLOWED_UNARYOPS: Final[tuple[type[ast.unaryop], ...]] = (ast.UAdd, ast.USub, ast.Not)
ALLOWED_CMPOPS: Final[tuple[type[ast.cmpop], ...]] = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)
ALLOWED_BOOLOPS: Final[tuple[type[ast.boolop], ...]] = (ast.And, ast.Or)

MAX_LITERAL_INT: Final[int] = 2**63
ENTRY_NAME: Final[str] = "policy"
ENTRY_PARAMS: Final[tuple[str, str]] = ("ctx", "objective")
CTX_NAME: Final[str] = "ctx"


def kind_of(value: object) -> type[object]:
    """``type(value)`` with a declared result type (no narrowing, no unknown types)."""
    return type(value)
