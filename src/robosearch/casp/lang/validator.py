"""The PolicyPy validator (ADR-0024 D-2, spec 4.9.6).

``validate`` is the only gate between model-written text and the interpreter: a byte cap before
``ast.parse``, one parse (never ``compile``), a pre-pass that counts nodes and collects the
functions, then an **iterative** whitelist walk (an explicit stack; no recursion over the tree)
that **denies by default** every node type it does not list (no ``generic_visit`` fall-through, so
the result is the same on Python 3.12 and 3.13 and nodes added by later versions are refused).

Rules enforced here (each has a test and a mutant): no ``import``/``class``/``while``/``try``/
``with``/``global``/``nonlocal``/``del``/``yield``/``await``/``assert``/walrus/star-args/
decorators/annotations; names and attributes starting with ``_`` are refused; no binding may shadow
``ctx``, a builtin, a primitive or a helper function; calls go only to ``ctx.<primitive>``, to
functions defined in the policy, to allow-listed builtins and to allow-listed methods; ``ctx`` and
callees cannot be aliased or computed; attribute and subscript stores are refused; ``**``, shifts
and bit operators, sequence repetition and ``%`` on literal sequences/strings, f-string conversions
and specs are refused; recursion (direct or mutual) is refused.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from .errors import PolicyValidationError, ValidationIssue
from .hints import close_matches
from .limits import ValidatorLimits
from .scrub import scrub_text
from .sha256 import sha256_hex
from .tables import (
    ALLOWED_BINOPS,
    ALLOWED_BOOLOPS,
    ALLOWED_BUILTINS,
    ALLOWED_CMPOPS,
    ALLOWED_METHOD_NAMES,
    ALLOWED_UNARYOPS,
    CTX_NAME,
    ENTRY_NAME,
    ENTRY_PARAMS,
    MAX_LITERAL_INT,
    PYTHON_BUILTIN_NAMES,
)


@dataclass(frozen=True)
class FunctionInfo:
    """One function of the policy (the entry, a helper or a nested function)."""

    name: str
    line: int
    params: tuple[str, ...]
    calls: tuple[str, ...]  # helper functions called directly, sorted
    nested: bool


@dataclass(frozen=True)
class ValidatedModule:
    """A validated policy: the parsed tree, its function table and the digest of its source."""

    tree: ast.Module
    functions: tuple[FunctionInfo, ...]
    source_sha256: str
    source_bytes: int
    node_count: int


@dataclass
class _Scope:
    names: set[str]
    parent: _Scope | None
    function: str | None  # the enclosing function (call edges are attributed to it)

    def has(self, name: str) -> bool:
        scope: _Scope | None = self
        while scope is not None:
            if name in scope.names:
                return True
            scope = scope.parent
        return False

    def visible(self) -> set[str]:
        out: set[str] = set()
        scope: _Scope | None = self
        while scope is not None:
            out |= scope.names
            scope = scope.parent
        return out


@dataclass
class _Item:
    node: ast.AST
    scope: _Scope
    depth: int
    in_loop: bool


@dataclass
class _FnRecord:
    name: str
    line: int
    params: tuple[str, ...]
    nested: bool
    calls: set[str] = field(default_factory=lambda: set[str]())


def _pos(node: ast.AST) -> tuple[int | None, int | None]:
    if isinstance(node, (ast.stmt, ast.expr, ast.arg, ast.keyword)):
        return node.lineno, node.col_offset
    return None, None


def _is_sequence_literal(node: ast.expr) -> bool:
    if isinstance(node, (ast.List, ast.Tuple, ast.JoinedStr, ast.ListComp)):
        return True
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_singleton_constant(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, bool))


def _bound_names(body: list[ast.stmt]) -> set[str]:
    """Names bound in a function body, not descending into nested scopes."""
    names: set[str] = set()
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                names.add(node.id)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue
        if isinstance(
            node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return names


def _target_names(target: ast.expr) -> set[str]:
    names: set[str] = set()
    stack: list[ast.AST] = [target]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            stack.extend(node.elts)
    return names


class _Walker:
    def __init__(
        self,
        primitive_names: frozenset[str],
        limits: ValidatorLimits,
        primitive_params: Mapping[str, frozenset[str]] | None,
        helper_names: frozenset[str],
    ) -> None:
        self.primitive_names = primitive_names
        self.limits = limits
        self.primitive_params = primitive_params or {}
        self.helper_names = helper_names
        self.base_reserved: frozenset[str] = (
            frozenset({CTX_NAME}) | ALLOWED_BUILTINS | PYTHON_BUILTIN_NAMES | primitive_names
        )
        self.reserved: frozenset[str] = self.base_reserved | helper_names
        self.issues: list[ValidationIssue] = []
        self.stack: list[_Item] = []
        self.records: dict[str, _FnRecord] = {}
        self._seen: set[tuple[str, int | None, int | None, str]] = set()
        self._depth_reported = False
        self.dispatch: dict[type, Callable[..., None]] = {
            ast.FunctionDef: self._function_def,
            ast.Return: self._return,
            ast.Assign: self._assign,
            ast.AugAssign: self._aug_assign,
            ast.For: self._for,
            ast.If: self._if,
            ast.Expr: self._expr_stmt,
            ast.Pass: self._nothing,
            ast.Break: self._break_continue,
            ast.Continue: self._break_continue,
            ast.BoolOp: self._bool_op,
            ast.BinOp: self._bin_op,
            ast.UnaryOp: self._unary_op,
            ast.Lambda: self._lambda,
            ast.IfExp: self._if_exp,
            ast.Dict: self._dict,
            ast.Set: self._elts,
            ast.List: self._elts,
            ast.Tuple: self._elts,
            ast.ListComp: self._comprehension,
            ast.SetComp: self._comprehension,
            ast.DictComp: self._comprehension,
            ast.Compare: self._compare,
            ast.Call: self._call,
            ast.FormattedValue: self._formatted_value,
            ast.JoinedStr: self._joined_str,
            ast.Constant: self._constant,
            ast.Attribute: self._attribute,
            ast.Subscript: self._subscript,
            ast.Name: self._name,
            ast.Slice: self._slice,
        }

    # ------------------------------------------------------------------ plumbing
    def add(
        self,
        code: str,
        node: ast.AST | None,
        message: str,
        hint: str | None = None,
        *,
        line: int | None = None,
    ) -> None:
        ln, col = _pos(node) if node is not None else (line, None)
        key = (code, ln, col, message)
        if key in self._seen:
            return
        self._seen.add(key)
        self.issues.append(
            ValidationIssue(
                code=code, line=ln, col=col, message=scrub_text(message, 400), hint=hint
            )
        )

    def push(self, node: ast.AST, item: _Item) -> _Item:
        child = _Item(node, item.scope, item.depth + 1, item.in_loop)
        self.stack.append(child)
        return child

    def push_all(self, nodes: list[ast.expr] | list[ast.stmt], item: _Item) -> None:
        for node in reversed(nodes):
            self.push(node, item)

    def run(self, module: ast.Module) -> None:
        top = _Scope(names=set(self.helper_names), parent=None, function=None)
        for stmt in reversed(module.body):
            self.stack.append(_Item(stmt, top, 1, False))
        while self.stack and len(self.issues) < self.limits.max_errors:
            item = self.stack.pop()
            if item.depth > self.limits.max_depth:
                if not self._depth_reported:
                    self._depth_reported = True
                    self.add(
                        "TooDeep",
                        item.node,
                        f"nesting is deeper than {self.limits.max_depth} levels",
                    )
                continue
            handler = self.dispatch.get(type(item.node))
            if handler is None:
                self.add(
                    "ForbiddenSyntax",
                    item.node,
                    f"{type(item.node).__name__} is not part of PolicyPy",
                    "use def, return, assignment, if, for, comprehensions and calls only",
                )
                continue
            handler(item.node, item)

    # ------------------------------------------------------------------ bindings
    def _check_binding_name(
        self, name: str, node: ast.AST, what: str, *, allow_ctx: bool = False
    ) -> bool:
        if name.startswith("_"):
            self.add("ForbiddenName", node, f"{what} {name!r} starts with an underscore")
            return False
        if allow_ctx and name == CTX_NAME:
            return True
        if name in self.reserved:
            self.add(
                "BadBinding",
                node,
                f"{what} {name!r} shadows ctx, a builtin, a primitive or a function of the policy",
                "choose another name",
            )
            return False
        return True

    def _check_arguments(
        self, args: ast.arguments, node: ast.AST, *, entry: bool
    ) -> tuple[str, ...]:
        if args.posonlyargs or args.kwonlyargs or args.vararg is not None or args.kwarg is not None:
            self.add(
                "ForbiddenSyntax",
                node,
                "only plain positional-or-keyword parameters are allowed (no *args, **kwargs, "
                "keyword-only or positional-only parameters)",
            )
        names: list[str] = []
        for index, arg in enumerate(args.args):
            if arg.annotation is not None:
                self.add("ForbiddenSyntax", arg, "annotations are not part of PolicyPy")
            self._check_binding_name(
                arg.arg, arg, "parameter", allow_ctx=entry and index == 0 and arg.arg == CTX_NAME
            )
            if arg.arg in names:
                self.add("BadBinding", arg, f"duplicate parameter {arg.arg!r}")
            names.append(arg.arg)
        return tuple(names)

    # ------------------------------------------------------------------ statements
    def _function_def(self, node: ast.FunctionDef, item: _Item) -> None:
        top_level = item.scope.function is None and item.scope.parent is None
        entry = top_level and node.name == ENTRY_NAME
        if node.decorator_list:
            self.add("ForbiddenSyntax", node, "decorators are not allowed")
        if node.returns is not None:
            self.add("ForbiddenSyntax", node, "annotations are not part of PolicyPy")
        if node.type_params:
            self.add("ForbiddenSyntax", node, "generic functions (type parameters) are not allowed")
        if node.name.startswith("_"):
            self.add(
                "ForbiddenName", node, f"function name {node.name!r} starts with an underscore"
            )
        elif node.name in self.base_reserved:
            self.add(
                "BadBinding",
                node,
                f"function name {node.name!r} shadows ctx, a builtin or a primitive",
            )
        params = self._check_arguments(node.args, node, entry=entry)
        if entry and (params != ENTRY_PARAMS or node.args.defaults):
            self.add(
                "MissingEntry",
                node,
                "the entry must be defined exactly as policy(ctx, objective)",
            )
        for default in reversed(node.args.defaults):
            for sub in ast.walk(default):
                if isinstance(sub, ast.Name) and sub.id == CTX_NAME:
                    self.add(
                        "ForbiddenSyntax",
                        sub,
                        "ctx cannot be used in a default argument (it is evaluated when the "
                        "function is defined, before the policy starts)",
                        "compute the value inside the function body",
                    )
            self.push(default, item)
        record = _FnRecord(node.name, node.lineno, params, nested=not top_level)
        self.records.setdefault(node.name, record)
        scope = _Scope(
            names={p for p in params if p != CTX_NAME} | _bound_names(node.body),
            parent=item.scope,
            function=node.name,
        )
        inner = _Item(node, scope, item.depth, False)
        for stmt in reversed(node.body):
            self.stack.append(_Item(stmt, scope, inner.depth + 1, False))

    def _return(self, node: ast.Return, item: _Item) -> None:
        if node.value is not None:
            self.push(node.value, item)

    def _assign(self, node: ast.Assign, item: _Item) -> None:
        self.push(node.value, item)
        for target in reversed(node.targets):
            self.push(target, item)

    def _aug_assign(self, node: ast.AugAssign, item: _Item) -> None:
        self._check_binop(node.op, node, node.target, node.value)
        self.push(node.value, item)
        self.push(node.target, item)

    def _for(self, node: ast.For, item: _Item) -> None:
        if node.orelse:
            self.add("ForbiddenSyntax", node, "for-else is not allowed")
        for stmt in reversed(node.body):
            self.stack.append(_Item(stmt, item.scope, item.depth + 1, True))
        self.push(node.iter, item)
        self.push(node.target, item)

    def _if(self, node: ast.If, item: _Item) -> None:
        self.push_all(node.orelse, item)
        self.push_all(node.body, item)
        self.push(node.test, item)

    def _expr_stmt(self, node: ast.Expr, item: _Item) -> None:
        self.push(node.value, item)

    def _nothing(self, node: ast.AST, item: _Item) -> None:
        return

    def _break_continue(self, node: ast.Break | ast.Continue, item: _Item) -> None:
        if not item.in_loop:
            self.add("ForbiddenSyntax", node, f"{type(node).__name__.lower()} outside a for loop")

    # ------------------------------------------------------------------ operators
    def _check_binop(
        self, op: ast.operator, node: ast.AST, left: ast.expr, right: ast.expr
    ) -> None:
        if not isinstance(op, ALLOWED_BINOPS):
            self.add(
                "ForbiddenOperator",
                node,
                f"operator {type(op).__name__} is not allowed",
                "only + - * / // % on numbers (and + on strings or lists) are allowed",
            )
        elif isinstance(op, ast.Mult) and (
            _is_sequence_literal(left) or _is_sequence_literal(right)
        ):
            self.add(
                "ForbiddenOperator",
                node,
                "sequence repetition with * is not allowed on a literal sequence or string",
                "build the sequence with a comprehension",
            )
        elif isinstance(op, ast.Mod) and _is_sequence_literal(left):
            self.add(
                "ForbiddenOperator",
                node,
                "% string formatting is not allowed",
                "use an f-string without conversions or format specs",
            )

    def _bin_op(self, node: ast.BinOp, item: _Item) -> None:
        self._check_binop(node.op, node, node.left, node.right)
        self.push(node.right, item)
        self.push(node.left, item)

    def _unary_op(self, node: ast.UnaryOp, item: _Item) -> None:
        if not isinstance(node.op, ALLOWED_UNARYOPS):
            self.add("ForbiddenOperator", node, f"operator {type(node.op).__name__} is not allowed")
        self.push(node.operand, item)

    def _bool_op(self, node: ast.BoolOp, item: _Item) -> None:
        if not isinstance(node.op, ALLOWED_BOOLOPS):  # pragma: no cover - and/or only
            self.add("ForbiddenOperator", node, f"operator {type(node.op).__name__} is not allowed")
        self.push_all(node.values, item)

    def _compare(self, node: ast.Compare, item: _Item) -> None:
        previous = node.left
        for op, right in zip(node.ops, node.comparators, strict=False):
            if not isinstance(op, ALLOWED_CMPOPS):
                self.add("ForbiddenOperator", node, f"operator {type(op).__name__} is not allowed")
            elif isinstance(op, (ast.Is, ast.IsNot)) and not (
                _is_singleton_constant(previous) or _is_singleton_constant(right)
            ):
                self.add(
                    "ForbiddenOperator",
                    node,
                    "identity comparison is only allowed against None, True or False",
                    "use == to compare values",
                )
            previous = right
        self.push_all(node.comparators, item)
        self.push(node.left, item)

    def _if_exp(self, node: ast.IfExp, item: _Item) -> None:
        self.push(node.orelse, item)
        self.push(node.body, item)
        self.push(node.test, item)

    # ------------------------------------------------------------------ displays and comprehensions
    def _dict(self, node: ast.Dict, item: _Item) -> None:
        for key, value in zip(reversed(node.keys), reversed(node.values), strict=True):
            self.push(value, item)
            if key is None:
                self.add("ForbiddenSyntax", node, "dict unpacking ** is not allowed")
            else:
                self.push(key, item)

    def _elts(self, node: ast.Set | ast.List | ast.Tuple, item: _Item) -> None:
        if isinstance(node, (ast.List, ast.Tuple)) and isinstance(node.ctx, ast.Del):
            self.add("ForbiddenSyntax", node, "del is not allowed")
        self.push_all(node.elts, item)

    def _comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp, item: _Item) -> None:
        names: set[str] = set()
        for gen in node.generators:
            names |= _target_names(gen.target)
        scope = _Scope(names=names, parent=item.scope, function=item.scope.function)
        inner = _Item(node, scope, item.depth, item.in_loop)
        if isinstance(node, ast.DictComp):
            self.stack.append(_Item(node.value, scope, inner.depth + 1, False))
            self.stack.append(_Item(node.key, scope, inner.depth + 1, False))
        else:
            self.stack.append(_Item(node.elt, scope, inner.depth + 1, False))
        for gen in reversed(node.generators):
            if gen.is_async:
                self.add("ForbiddenSyntax", node, "async comprehensions are not allowed")
            for cond in reversed(gen.ifs):
                self.stack.append(_Item(cond, scope, inner.depth + 1, False))
            self.stack.append(_Item(gen.iter, scope, inner.depth + 1, False))
            self.stack.append(_Item(gen.target, scope, inner.depth + 1, False))

    def _lambda(self, node: ast.Lambda, item: _Item) -> None:
        params = self._check_arguments(node.args, node, entry=False)
        for default in reversed(node.args.defaults):
            self.push(default, item)
        scope = _Scope(names=set(params), parent=item.scope, function=item.scope.function)
        self.stack.append(_Item(node.body, scope, item.depth + 1, False))

    # ------------------------------------------------------------------ leaves
    def _constant(self, node: ast.Constant, item: _Item) -> None:
        value = node.value
        if value is None or isinstance(value, (bool, str)):
            return
        if isinstance(value, int):
            if abs(value) > MAX_LITERAL_INT:
                self.add("LiteralTooLarge", node, "integer literal exceeds 2**63")
        elif isinstance(value, float):
            if value != value or value in (float("inf"), float("-inf")):
                self.add("LiteralTooLarge", node, "float literal is not finite")
        else:
            self.add("ForbiddenSyntax", node, f"{type(value).__name__} literals are not allowed")

    def _formatted_value(self, node: ast.FormattedValue, item: _Item) -> None:
        if node.conversion != -1:
            self.add(
                "ForbiddenFormat",
                node,
                "f-string conversions (!r !s !a and =) are not allowed",
                "use a plain {value} or call str(value)",
            )
        if node.format_spec is not None:
            self.add(
                "ForbiddenFormat",
                node,
                "f-string format specs are not allowed",
                "use round() or str() instead of a format spec",
            )
        self.push(node.value, item)

    def _joined_str(self, node: ast.JoinedStr, item: _Item) -> None:
        self.push_all(node.values, item)

    def _slice(self, node: ast.Slice, item: _Item) -> None:
        for part in (node.step, node.upper, node.lower):
            if part is not None:
                self.push(part, item)

    def _subscript(self, node: ast.Subscript, item: _Item) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.add(
                "StoreIntoHandle",
                node,
                "subscript stores are not allowed",
                "build a new list or dict with a comprehension",
            )
        if isinstance(node.slice, ast.Tuple) and any(
            isinstance(e, ast.Slice) for e in node.slice.elts
        ):
            self.add("ForbiddenSyntax", node, "slices inside a tuple subscript are not allowed")
        self.push(node.slice, item)
        self.push(node.value, item)

    def _attribute(self, node: ast.Attribute, item: _Item) -> None:
        if node.attr.startswith("_"):
            self.add(
                "ForbiddenAttribute", node, f"attribute {node.attr!r} starts with an underscore"
            )
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.add(
                "StoreIntoHandle",
                node,
                "attribute stores are not allowed",
                "handles, rows and tables are read-only",
            )
        if isinstance(node.value, ast.Name) and node.value.id == CTX_NAME:
            if isinstance(node.ctx, ast.Load) and not node.attr.startswith("_"):
                self.add(
                    "AliasedCallee",
                    node,
                    f"ctx.{node.attr} may only be called directly: ctx.{node.attr}(...)",
                    "aliasing a primitive or passing it as a value is not allowed",
                )
            return
        self.push(node.value, item)

    def _name(self, node: ast.Name, item: _Item) -> None:
        name = node.id
        if isinstance(node.ctx, ast.Store):
            self._check_binding_name(name, node, "variable")
            return
        if isinstance(node.ctx, ast.Del):
            self.add("ForbiddenSyntax", node, "del is not allowed")
            return
        if name.startswith("_"):
            self.add("ForbiddenName", node, f"name {name!r} starts with an underscore")
        elif name == CTX_NAME:
            self.add(
                "AliasedCallee",
                node,
                "ctx may only be used as ctx.<primitive>(...)",
                "ctx cannot be returned, stored, passed or aliased",
            )
        elif item.scope.has(name):
            return
        elif name in ALLOWED_BUILTINS:
            self.add(
                "AliasedCallee",
                node,
                f"builtin {name!r} may only be called directly",
                "aliasing or passing a builtin as a value is not allowed; use a lambda",
            )
        else:
            self._unknown_name(node, item.scope)

    def _unknown_name(
        self, node: ast.Name | ast.expr, scope: _Scope, name: str | None = None
    ) -> None:
        text = name if name is not None else (node.id if isinstance(node, ast.Name) else "?")
        near = close_matches(text, scope.visible() | ALLOWED_BUILTINS | self.helper_names)
        hint = f"did you mean {', '.join(repr(n) for n in near)}?" if near else None
        if text in self.primitive_names:
            hint = f"call it as ctx.{text}(...)"
        self.add("UnknownPrimitive", node, f"unknown name {text!r}", hint)

    # ------------------------------------------------------------------ calls
    def _call(self, node: ast.Call, item: _Item) -> None:
        func = node.func
        scope = item.scope
        if isinstance(func, ast.Name):
            self._call_name(func, node, scope)
        elif isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id == CTX_NAME:
                self._call_primitive(func, node)
            else:
                if func.attr.startswith("_"):
                    self.add(
                        "ForbiddenAttribute",
                        func,
                        f"method {func.attr!r} starts with an underscore",
                    )
                elif func.attr not in ALLOWED_METHOD_NAMES:
                    near = close_matches(func.attr, ALLOWED_METHOD_NAMES)
                    self.add(
                        "ForbiddenAttribute",
                        func,
                        f"method {func.attr!r} is not allowed",
                        f"did you mean {', '.join(repr(n) for n in near)}?" if near else None,
                    )
                self.push(func.value, item)
        else:
            self.add(
                "ComputedCallee",
                node,
                "the call target must be ctx.<primitive>, a function of the policy, a builtin or a method",  # noqa: E501
            )
            self.push(func, item)
        for kw in reversed(node.keywords):
            if kw.arg is None:
                self.add("ForbiddenSyntax", kw, "** in a call is not allowed")
            elif kw.arg.startswith("_"):
                self.add("ForbiddenName", kw, f"keyword {kw.arg!r} starts with an underscore")
            self.push(kw.value, item)
        for arg in reversed(node.args):
            self.push(arg, item)

    def _call_name(self, func: ast.Name, node: ast.Call, scope: _Scope) -> None:
        name = func.id
        if name.startswith("_"):
            self.add("ForbiddenName", func, f"name {name!r} starts with an underscore")
        elif name == CTX_NAME:
            self.add("ComputedCallee", func, "ctx cannot be called")
        elif name in self.helper_names:
            if scope.function is not None and scope.function in self.records:
                self.records[scope.function].calls.add(name)
        elif name in ALLOWED_BUILTINS:
            return
        elif scope.has(name):
            self.add(
                "ComputedCallee",
                func,
                f"{name!r} is a variable, not a function of the policy",
                "only functions defined with def can be called by name",
            )
        else:
            self._unknown_name(func, scope)

    def _call_primitive(self, func: ast.Attribute, node: ast.Call) -> None:
        name = func.attr
        if name.startswith("_"):
            self.add("ForbiddenAttribute", func, f"primitive {name!r} starts with an underscore")
            return
        if name not in self.primitive_names:
            near = close_matches(name, self.primitive_names)
            self.add(
                "UnknownPrimitive",
                func,
                f"ctx has no primitive {name!r}",
                f"did you mean {', '.join(repr('ctx.' + n) for n in near)}?" if near else None,
            )
            return
        allowed = self.primitive_params.get(name)
        if allowed is None:
            return
        for kw in node.keywords:
            if kw.arg is not None and kw.arg not in allowed:
                near = close_matches(kw.arg, allowed)
                self.add(
                    "UnknownArgument",
                    kw,
                    f"ctx.{name} has no argument {kw.arg!r}",
                    f"did you mean {', '.join(repr(n) for n in near)}?" if near else None,
                )


def _prepass(
    tree: ast.Module, limits: ValidatorLimits
) -> tuple[int, frozenset[str], list[ValidationIssue]]:
    """Count nodes (refusing early) and collect every function name of the module."""
    count = 0
    names: set[str] = set()
    issues: list[ValidationIssue] = []
    functions = 0
    work: list[ast.AST] = [tree]
    while work:
        node = work.pop()
        count += 1
        if count > limits.max_nodes:
            raise PolicyValidationError(
                (
                    ValidationIssue(
                        "TooManyNodes",
                        None,
                        None,
                        f"the program has more than {limits.max_nodes} nodes",
                    ),
                )
            )
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions += 1
            if functions > limits.max_functions:
                raise PolicyValidationError(
                    (
                        ValidationIssue(
                            "TooManyFunctions",
                            None,
                            None,
                            f"the program defines more than {limits.max_functions} functions",
                        ),
                    )
                )
            if node.name in names:
                ln, col = _pos(node)
                issues.append(
                    ValidationIssue(
                        "BadBinding", ln, col, f"function {node.name!r} is defined twice"
                    )
                )
            names.add(node.name)
        work.extend(ast.iter_child_nodes(node))
    return count, frozenset(names), issues


def _find_cycles(records: Mapping[str, _FnRecord]) -> list[list[str]]:
    """Cycles of the helper call graph by iterative DFS (each distinct cycle once)."""
    cycles: list[list[str]] = []
    reported: set[frozenset[str]] = set()
    state: dict[str, int] = {}  # 1 = on the path, 2 = done
    for root in sorted(records):
        if state.get(root):
            continue
        path: list[str] = [root]
        iterators: list[list[str]] = [sorted(records[root].calls)]
        state[root] = 1
        while path:
            pending = iterators[-1]
            if not pending:
                state[path.pop()] = 2
                iterators.pop()
                continue
            callee = pending.pop(0)
            if callee not in records:
                continue
            if state.get(callee) == 1:
                cycle = [*path[path.index(callee) :], callee]
                key = frozenset(cycle)
                if key not in reported:
                    reported.add(key)
                    cycles.append(cycle)
            elif not state.get(callee):
                state[callee] = 1
                path.append(callee)
                iterators.append(sorted(records[callee].calls))
    return cycles


def validate(
    source: str,
    *,
    primitive_names: frozenset[str],
    limits: ValidatorLimits,
    primitive_params: Mapping[str, frozenset[str]] | None = None,
) -> ValidatedModule:
    """Validate ``source`` or raise ``PolicyValidationError`` with every issue found.

    ``primitive_names`` are the names callable as ``ctx.<name>``; the optional ``primitive_params``
    maps a primitive to the keyword names it accepts (an unknown keyword is then refused with a
    close-match hint; a primitive absent from the mapping is not checked).
    """
    if not isinstance(source, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError("source must be a str")
    size = len(source.encode("utf-8", errors="replace"))
    if size > limits.max_source_bytes:  # BEFORE ast.parse
        raise PolicyValidationError(
            (
                ValidationIssue(
                    "SourceTooLarge",
                    None,
                    None,
                    f"the source has {size} bytes; the limit is {limits.max_source_bytes}",
                    "write a shorter policy",
                ),
            )
        )
    try:
        tree = ast.parse(source, filename="<policy>", mode="exec")
    except SyntaxError as exc:
        text = exc.msg or "invalid syntax"
        code = "TooDeep" if "nested" in text or "too complex" in text else "SyntaxError"
        raise PolicyValidationError(
            (ValidationIssue(code, exc.lineno, exc.offset, scrub_text(text, 300)),)
        ) from None
    except RecursionError:
        raise PolicyValidationError(
            (ValidationIssue("TooDeep", None, None, "the source is nested too deeply to parse"),)
        ) from None
    except MemoryError:
        raise PolicyValidationError(
            (ValidationIssue("TooDeep", None, None, "the source is too complex to parse"),)
        ) from None
    except (ValueError, OverflowError):
        raise PolicyValidationError(
            (ValidationIssue("SyntaxError", None, None, "the source cannot be parsed"),)
        ) from None

    node_count, function_names, pre_issues = _prepass(tree, limits)
    walker = _Walker(primitive_names, limits, primitive_params, function_names)
    for issue in pre_issues:
        walker.issues.append(issue)

    entry: ast.FunctionDef | None = None
    top_items: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            top_items.append(stmt)
            if stmt.name == ENTRY_NAME:
                entry = stmt
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        else:
            walker.add(
                "ForbiddenSyntax",
                stmt,
                f"{type(stmt).__name__} is not allowed at the top level; only function definitions are",  # noqa: E501
                "put every statement inside a function",
            )
    walker.run(ast.Module(body=top_items, type_ignores=[]))
    if entry is None:
        walker.add(
            "MissingEntry",
            None,
            "the policy must define policy(ctx, objective) at the top level",
            line=1,
        )
    for cycle in _find_cycles(walker.records):
        record = walker.records[cycle[0]]
        walker.add(
            "RecursionRefused",
            None,
            "recursion is not allowed: " + " -> ".join(cycle),
            "use a for loop over a bounded sequence",
            line=record.line,
        )

    if walker.issues:
        ordered = sorted(
            walker.issues, key=lambda i: (i.line if i.line is not None else 0, i.col or 0, i.code)
        )
        raise PolicyValidationError(tuple(ordered[: limits.max_errors]))

    infos = tuple(
        FunctionInfo(
            name=r.name,
            line=r.line,
            params=r.params,
            calls=tuple(sorted(r.calls)),
            nested=r.nested,
        )
        for r in sorted(walker.records.values(), key=lambda r: r.line)
    )
    return ValidatedModule(
        tree=tree,
        functions=infos,
        source_sha256=sha256_hex(source.encode("utf-8", errors="replace")),
        source_bytes=size,
        node_count=node_count,
    )
