"""The PolicyPy interpreter: a metered tree walker over a validated AST (ADR-0024 D-2, spec 4.9.6).

Safe by construction, not by hope: there is no path from policy text to the Python object graph.
Values are ``None``/``bool``/``int``/``float``/``str``, ``list``/``tuple``/``dict``/``set``, a
``range`` and the opaque handle types the host registers in ``attributes``. Names resolve through
the policy's own environments only (never ``builtins``); ``ctx.<name>`` resolves only through the
injected ``primitives``; attributes of handles resolve only if ``type(value)`` and the name are in
``attributes``; methods come from the closed table of ``tables.METHODS``. There is no ``getattr``,
``eval``, ``exec``, ``compile`` or ``import`` anywhere in this package (a unit test scans it).

Metering (reproduced attack: 26 statements ``x = x * x`` build a 106-million-bit integer): every
node visit costs a step; builtins, copies and string/sequence building are charged by element
count BEFORE the work; every integer result is bounded by ``2**63`` and every float must be
finite; ``range`` is bounded at the call; containers and strings are capped on every construction;
nested containers are copied when stored into a container (no shared sub-structure, so no
exponential traversal); recursion depth and the wall clock (injected) are checked. A policy
cannot observe object identity or addresses: ``is`` is limited to ``None``/``True``/``False``,
``id``/``hash``/``repr`` do not exist, handles cannot be turned into text, sets iterate sorted and
a set of incomparable members is a structured error.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

from .errors import BudgetExceeded, PolicyRuntimeError, PrimitiveFailure
from .limits import Hooks, RunLimits, RunStats
from .scrub import scrub_text
from .tables import ALLOWED_BUILTINS, METHODS, PYTHON_BUILTIN_NAMES, kind_of
from .validator import ValidatedModule

_NORMAL: Final[int] = 0
_BREAK: Final[int] = 1
_CONTINUE: Final[int] = 2
_RETURN: Final[int] = 3

_ATOMS: Final[frozenset[type]] = frozenset({type(None), bool, int, float})
_NUMBERS: Final[frozenset[type]] = frozenset({bool, int, float})
_CTX: Final[str] = "ctx"
_ENTRY: Final[str] = "policy"

_OP_SYMBOL: Final[dict[type, str]] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
}


def is_mapping(value: object) -> bool:
    """Whether ``value`` is a ``Mapping`` (a bool, so type checkers do not narrow it)."""
    return isinstance(value, Mapping)


class _Env:
    """One scope: a dict of names and the enclosing scope (closures)."""

    __slots__ = ("parent", "vars")

    def __init__(self, parent: _Env | None) -> None:
        self.vars: dict[str, object] = {}
        self.parent = parent


@dataclass(frozen=True)
class _Function:
    node: ast.FunctionDef
    env: _Env
    defaults: tuple[object, ...]


@dataclass(frozen=True)
class _Closure:
    node: ast.Lambda
    env: _Env
    defaults: tuple[object, ...]


_INTERNAL_TYPES: Final[tuple[type, ...]] = (_Function, _Closure, range)


class Interpreter:
    """Runs validated policies against injected primitives.

    ``primitives`` maps ``ctx.<name>`` to a callable (the host's SDK; a callable validates its own
    arguments against the registry). ``attributes`` is the closed table of handle types and the
    attribute names a policy may read on them (an empty frozenset registers an opaque handle).
    ``iterable_types`` is the explicit set of handle types a policy may iterate, subscript by
    index or pass to ``list``/``len``-like builtins (default: none); every other handle is
    readable only through ``attributes`` (iterating it would bypass that allow-list).
    ``clock`` is a monotonic seconds clock (injected so tests can fake time).
    """

    def __init__(
        self,
        primitives: Mapping[str, Callable[..., object]],
        attributes: Mapping[type, frozenset[str]],
        limits: RunLimits,
        clock: Callable[[], float],
        hooks: Hooks | None = None,
        attribute_reader: Callable[[object, str], object] | None = None,
        iterable_types: frozenset[type] = frozenset(),
    ) -> None:
        for name in primitives:
            if not name or name.startswith("_") or not name.isidentifier():
                raise ValueError(f"invalid primitive name {name!r}")
        self._primitives = dict(primitives)
        self._attributes = dict(attributes)
        self._limits = limits
        self._clock = clock
        self._hooks = hooks or Hooks()
        self._attribute_reader = attribute_reader
        self._iterable_types = frozenset(iterable_types)
        self.last_stats: RunStats | None = None

    def run(self, module: ValidatedModule, objective: object) -> object:
        """Execute ``policy(ctx, objective)`` and return its plain value or handle.

        Raises ``PolicyRuntimeError`` (a structured error), ``BudgetExceeded`` (a budget named by
        ``kind``), or whatever the host's ``on_primitive_call`` hook raises; never a bare Python
        exception caused by the policy.
        """
        engine = _Run(
            self._primitives,
            self._attributes,
            self._limits,
            self._clock,
            self._hooks,
            self._attribute_reader,
            self._iterable_types,
        )
        try:
            return engine.execute(module, objective)
        except (BudgetExceeded, PolicyRuntimeError):
            raise
        except RecursionError:
            raise BudgetExceeded("call_depth", "the policy nests too deeply", engine.line) from None
        except MemoryError:
            raise BudgetExceeded(
                "container_size", "the policy used too much memory", engine.line
            ) from None
        except Exception as exc:
            if engine.host_error is exc:  # raised by a host hook: propagates unchanged
                raise
            # any other ordinary exception is a defect of the run, never a policy outcome that may
            # leak host objects or paths: report the type name only
            raise PolicyRuntimeError(
                "InternalError",
                engine.line,
                f"unexpected {type(exc).__name__} while running the policy",
            ) from None
        finally:
            self.last_stats = engine.stats()


class _Run:
    """The state of one run (never reused: counters start at zero)."""

    def __init__(
        self,
        primitives: dict[str, Callable[..., object]],
        attributes: dict[type, frozenset[str]],
        limits: RunLimits,
        clock: Callable[[], float],
        hooks: Hooks,
        attribute_reader: Callable[[object, str], object] | None = None,
        iterable_types: frozenset[type] = frozenset(),
    ) -> None:
        self.primitives = primitives
        self.attributes = attributes
        self.handle_types: frozenset[type] = frozenset(attributes)
        self.limits = limits
        self.clock = clock
        self.hooks = hooks
        self.attribute_reader = attribute_reader
        self.iterable_types: frozenset[type] = iterable_types & self.handle_types
        self.host_error: BaseException | None = None
        self.steps = 0
        self.max_steps = limits.max_steps
        self.deadline = 0.0
        self.next_check = limits.deadline_check_every
        self.depth = 0
        self.max_depth_seen = 0
        self.call_depth = 0
        self.line: int | None = None
        self.primitive_calls = 0
        self.ret: object = None
        self.reserved: frozenset[str] = (
            frozenset({_CTX}) | ALLOWED_BUILTINS | PYTHON_BUILTIN_NAMES | frozenset(primitives)
        )
        self.int_cap = limits.max_int_abs
        self.expr_table: dict[type, Callable[[Any, _Env], object]] = {
            ast.Constant: self._e_constant,
            ast.Name: self._e_name,
            ast.Attribute: self._e_attribute,
            ast.Subscript: self._e_subscript,
            ast.Call: self._e_call,
            ast.BinOp: self._e_binop,
            ast.UnaryOp: self._e_unaryop,
            ast.BoolOp: self._e_boolop,
            ast.Compare: self._e_compare,
            ast.IfExp: self._e_ifexp,
            ast.Lambda: self._e_lambda,
            ast.List: self._e_list,
            ast.Tuple: self._e_tuple,
            ast.Set: self._e_set,
            ast.Dict: self._e_dict,
            ast.ListComp: self._e_listcomp,
            ast.SetComp: self._e_setcomp,
            ast.DictComp: self._e_dictcomp,
            ast.JoinedStr: self._e_joinedstr,
        }
        self.stmt_table: dict[type, Callable[[Any, _Env], int]] = {
            ast.Expr: self._s_expr,
            ast.Assign: self._s_assign,
            ast.AugAssign: self._s_augassign,
            ast.For: self._s_for,
            ast.If: self._s_if,
            ast.Return: self._s_return,
            ast.Pass: self._s_pass,
            ast.Break: self._s_break,
            ast.Continue: self._s_continue,
            ast.FunctionDef: self._s_functiondef,
        }
        self.builtin_table: dict[str, Callable[[list[Any], dict[str, Any]], object]] = {
            "len": self._b_len,
            "min": self._b_min,
            "max": self._b_max,
            "sum": self._b_sum,
            "sorted": self._b_sorted,
            "range": self._b_range,
            "enumerate": self._b_enumerate,
            "zip": self._b_zip,
            "abs": self._b_abs,
            "round": self._b_round,
            "any": self._b_any,
            "all": self._b_all,
            "int": self._b_int,
            "float": self._b_float,
            "str": self._b_str,
            "bool": self._b_bool,
            "list": self._b_list,
            "dict": self._b_dict,
            "set": self._b_set,
            "tuple": self._b_tuple,
            "reversed": self._b_reversed,
        }

    # ------------------------------------------------------------------ plumbing
    def stats(self) -> RunStats:
        return RunStats(self.steps, self.primitive_calls, self.max_depth_seen)

    def error(self, code: str, message: str, hint: str | None = None) -> PolicyRuntimeError:
        return PolicyRuntimeError(
            code, self.line, scrub_text(message, 300), scrub_text(hint, 200) if hint else None
        )

    def budget(self, kind: str, message: str) -> BudgetExceeded:
        return BudgetExceeded(kind, scrub_text(message, 300), self.line)

    def tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise self.budget("steps", f"the step budget of {self.max_steps} is exhausted")
        if self.steps >= self.next_check:
            self.check_deadline()

    def charge(self, count: int) -> None:
        """Charge ``count`` element-steps BEFORE doing work proportional to it."""
        if count <= 0:
            return
        self.steps += count
        if self.steps > self.max_steps:
            raise self.budget(
                "element_charge", f"an operation over {count} elements exceeds the step budget"
            )
        if self.steps >= self.next_check:
            self.check_deadline()

    def check_deadline(self) -> None:
        self.next_check = self.steps + self.limits.deadline_check_every
        if self.clock() > self.deadline:
            raise self.budget("wall_sec", "the wall-clock budget is exhausted")

    def check_number(self, value: Any) -> Any:
        if type(value) is int:
            if value > self.int_cap or value < -self.int_cap:
                raise self.budget("int_magnitude", "an integer result exceeds 2**63 in magnitude")
        elif type(value) is float and not math.isfinite(value):
            raise self.budget("float_range", "a float result is not finite")
        return value

    # ------------------------------------------------------------------ entry
    def execute(self, module: ValidatedModule, objective: object) -> object:
        self.deadline = self.clock() + self.limits.wall_sec
        env = _Env(None)
        for stmt in module.tree.body:
            if type(stmt) is ast.FunctionDef:
                self.line = stmt.lineno
                self.define(stmt, env)
            elif (
                type(stmt) is ast.Expr
                and type(stmt.value) is ast.Constant
                and type(stmt.value.value) is str
            ):
                continue
            else:
                self.line = line_of(stmt)
                raise self.error(
                    "ForbiddenSyntax", "only function definitions are allowed at the top level"
                )
        entry = env.vars.get(_ENTRY)
        if type(entry) is not _Function:
            raise self.error("MissingEntry", "the policy must define policy(ctx, objective)")
        value = self.own(objective, foreign=True, internal=False)
        result = self.call_function(entry, [_CTX, value], {}, entry=True)
        return self.finish(result)

    def finish(self, value: object) -> object:
        return self.own(value, foreign=True, internal=False)

    # ------------------------------------------------------------------ values
    def type_name(self, value: object) -> str:
        return type(value).__name__

    def own(
        self, value: Any, nest: int = 0, *, foreign: bool = False, internal: bool = True
    ) -> Any:
        """A value safe to store: containers are copied (deep), types are checked.

        ``foreign`` validates ints and floats (data from a host or a caller); ``internal=False``
        refuses the interpreter's own values (functions, lambdas, ranges): they cannot leave.
        """
        kind = kind_of(value)
        if kind in _ATOMS:
            if foreign:
                self.check_foreign_number(value)
            return value
        if kind is str:
            if len(value) > self.limits.max_string_len:
                raise self.budget("container_size", "a string exceeds the string length cap")
            return value
        if kind is list or kind is tuple or kind is dict or kind is set:
            if nest >= self.limits.max_nesting:
                raise self.budget("container_size", "a container is nested too deeply")
            size = len(value)
            if size > self.limits.max_container_len:
                raise self.budget("container_size", "a container exceeds the container length cap")
            self.charge(size)
            if kind is list:
                return [self.own(v, nest + 1, foreign=foreign, internal=internal) for v in value]
            if kind is tuple:
                return tuple(
                    self.own(v, nest + 1, foreign=foreign, internal=internal) for v in value
                )
            if kind is set:
                return {self.own(v, nest + 1, foreign=foreign, internal=internal) for v in value}
            out: dict[object, object] = {}
            for k, v in value.items():
                out[self.own(k, nest + 1, foreign=foreign, internal=internal)] = self.own(
                    v, nest + 1, foreign=foreign, internal=internal
                )
            return out
        if kind in self.handle_types:
            return value
        if kind in _INTERNAL_TYPES:
            if internal:
                return value
            raise self.error(
                "InvalidValue", f"a {self.type_name(value)} cannot be passed out of the policy"
            )
        raise self.error("InvalidValue", f"unsupported value of type {self.type_name(value)}")

    def check_foreign_number(self, value: object) -> None:
        if type(value) is int and (value > self.int_cap or value < -self.int_cap):
            raise self.error("InvalidValue", "an integer outside +-2**63 is not a valid value")
        if type(value) is float and not math.isfinite(value):
            raise self.error("InvalidValue", "a non-finite float is not a valid value")

    def hashable(self, value: Any) -> bool:
        kind = kind_of(value)
        if kind in _ATOMS or kind is str or kind in self.handle_types:
            return True
        if kind is tuple:
            return all(self.hashable(v) for v in value)
        return False

    def require_hashable(self, value: object) -> None:
        if not self.hashable(value):
            raise self.error(
                "InvalidValue", f"{self.type_name(value)} cannot be a dict key or set member"
            )

    def truth(self, value: object) -> bool:
        return bool(value)

    # ------------------------------------------------------------------ evaluation core
    def ev(self, node: ast.expr, env: _Env) -> object:
        self.steps += 1
        if self.steps > self.max_steps:
            raise self.budget("steps", f"the step budget of {self.max_steps} is exhausted")
        if self.steps >= self.next_check:
            self.check_deadline()
        self.depth += 1
        if self.depth > self.limits.max_eval_depth:
            raise self.budget("call_depth", "the policy nests too deeply")
        if self.depth > self.max_depth_seen:
            self.max_depth_seen = self.depth
        handler = self.expr_table.get(type(node))
        if handler is None:
            self.line = line_of(node)
            raise self.error("ForbiddenSyntax", f"{type(node).__name__} is not part of PolicyPy")
        self.line = node.lineno
        value = handler(node, env)
        self.depth -= 1
        return value

    def exec_stmt(self, stmt: ast.stmt, env: _Env) -> int:
        self.steps += 1
        if self.steps > self.max_steps:
            raise self.budget("steps", f"the step budget of {self.max_steps} is exhausted")
        if self.steps >= self.next_check:
            self.check_deadline()
        self.depth += 1
        if self.depth > self.limits.max_eval_depth:
            raise self.budget("call_depth", "the policy nests too deeply")
        if self.depth > self.max_depth_seen:
            self.max_depth_seen = self.depth
        handler = self.stmt_table.get(type(stmt))
        if handler is None:
            self.line = line_of(stmt)
            raise self.error("ForbiddenSyntax", f"{type(stmt).__name__} is not part of PolicyPy")
        self.line = stmt.lineno
        signal = handler(stmt, env)
        self.depth -= 1
        return signal

    def exec_block(self, body: list[ast.stmt], env: _Env) -> int:
        for stmt in body:
            signal = self.exec_stmt(stmt, env)
            if signal != _NORMAL:
                return signal
        return _NORMAL

    # ------------------------------------------------------------------ names and binding
    def lookup(self, name: str, env: _Env) -> object:
        scope: _Env | None = env
        while scope is not None:
            if name in scope.vars:
                return scope.vars[name]
            scope = scope.parent
        if name.startswith("_"):
            raise self.error("ForbiddenName", f"name {name!r} starts with an underscore")
        if name == _CTX:
            raise self.error("AliasedCallee", "ctx may only be used as ctx.<primitive>(...)")
        if name in ALLOWED_BUILTINS:
            raise self.error("AliasedCallee", f"builtin {name!r} may only be called directly")
        raise self.error("UnboundName", f"name {name!r} is not defined at this point")

    def bind(self, env: _Env, name: str, value: object) -> None:
        if name.startswith("_") or name in self.reserved:
            raise self.error("ForbiddenName", f"name {name!r} cannot be bound")
        env.vars[name] = value

    def assign_target(self, target: ast.expr, value: Any, env: _Env) -> None:
        if isinstance(target, ast.Name):
            self.bind(env, target.id, value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            value_kind = kind_of(value)
            if value_kind is not list and value_kind is not tuple:
                raise self.error("TypeMismatch", f"cannot unpack a {self.type_name(value)}")
            items: list[Any] = list(value)
            if len(items) != len(target.elts):
                raise self.error(
                    "InvalidValue",
                    f"cannot unpack {len(items)} values into {len(target.elts)} names",
                )
            for sub, item in zip(target.elts, items, strict=True):
                self.assign_target(sub, item, env)
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            raise self.error("StoreIntoHandle", "attribute and subscript stores are not allowed")
        else:
            raise self.error(
                "ForbiddenSyntax", f"{type(target).__name__} cannot be an assignment target"
            )

    # ------------------------------------------------------------------ statements
    def define(self, node: ast.FunctionDef, env: _Env) -> None:
        if node.decorator_list or node.returns is not None or node.type_params:
            raise self.error(
                "ForbiddenSyntax", "decorators, annotations and type parameters are not allowed"
            )
        a = node.args
        if a.posonlyargs or a.kwonlyargs or a.vararg is not None or a.kwarg is not None:
            raise self.error("ForbiddenSyntax", "only plain parameters are allowed")
        defaults = tuple(self.own(self.ev(d, env)) for d in a.defaults)
        self.bind(env, node.name, _Function(node, env, defaults))

    def _s_functiondef(self, node: ast.FunctionDef, env: _Env) -> int:
        self.define(node, env)
        return _NORMAL

    def _s_expr(self, node: ast.Expr, env: _Env) -> int:
        self.ev(node.value, env)
        return _NORMAL

    def _s_assign(self, node: ast.Assign, env: _Env) -> int:
        value = self.ev(node.value, env)
        for target in node.targets:
            self.assign_target(target, value, env)
        return _NORMAL

    def _s_augassign(self, node: ast.AugAssign, env: _Env) -> int:
        if type(node.target) is not ast.Name:
            raise self.error("StoreIntoHandle", "attribute and subscript stores are not allowed")
        current = self.lookup(node.target.id, env)
        right = self.ev(node.value, env)
        self.line = node.lineno
        self.bind(env, node.target.id, self.binop(type(node.op), current, right))
        return _NORMAL

    def _s_for(self, node: ast.For, env: _Env) -> int:
        if node.orelse:
            raise self.error("ForbiddenSyntax", "for-else is not allowed")
        iterable = self.ev(node.iter, env)
        for item in self.iter_values(iterable):
            self.tick()
            self.assign_target(node.target, item, env)
            signal = self.exec_block(node.body, env)
            if signal == _BREAK:
                break
            if signal == _RETURN:
                return _RETURN
        return _NORMAL

    def _s_if(self, node: ast.If, env: _Env) -> int:
        if self.truth(self.ev(node.test, env)):
            return self.exec_block(node.body, env)
        return self.exec_block(node.orelse, env)

    def _s_return(self, node: ast.Return, env: _Env) -> int:
        self.ret = self.ev(node.value, env) if node.value is not None else None
        return _RETURN

    def _s_pass(self, node: ast.Pass, env: _Env) -> int:
        return _NORMAL

    def _s_break(self, node: ast.Break, env: _Env) -> int:
        return _BREAK

    def _s_continue(self, node: ast.Continue, env: _Env) -> int:
        return _CONTINUE

    # ------------------------------------------------------------------ iteration
    def ordered_set(self, value: set[Any]) -> list[object]:
        """A set as a sorted list: deterministic, or a structured error for incomparable members."""
        n = len(value)
        self.charge(n + (n * n.bit_length()) // 8)
        items: list[Any] = list(value)
        if n <= 1:
            return items
        kinds = {self.sort_kind(x) for x in items}
        if len(kinds) != 1 or None in kinds:
            raise self.error(
                "Unorderable", "a set of members that cannot be ordered cannot be iterated"
            )
        try:
            return sorted(items)
        except TypeError:
            raise self.error(
                "Unorderable", "a set of members that cannot be ordered cannot be iterated"
            ) from None

    @staticmethod
    def sort_kind(value: object) -> str | None:
        kind = kind_of(value)
        if kind in _NUMBERS:
            return "num"
        if kind is str:
            return "str"
        if kind is tuple:
            return "tuple"
        if kind is list:
            return "list"
        return None

    def iter_values(self, value: Any) -> Any:
        kind = kind_of(value)
        if kind is list or kind is tuple or kind is str or kind is range:
            return value
        if kind is dict:
            return list(value)
        if kind is set:
            return self.ordered_set(value)
        if kind in self.iterable_types:
            items: list[object] = []
            cap = self.limits.max_container_len
            try:
                for element in value:
                    if len(items) >= cap:
                        raise self.budget(
                            "container_size", "a handle holds more rows than the container cap"
                        )
                    items.append(self.own(element, foreign=True))
            except TypeError:
                raise self.error(
                    "TypeMismatch", f"{self.type_name(value)} is not iterable"
                ) from None
            self.charge(len(items))
            return items
        raise self.error("TypeMismatch", f"{self.type_name(value)} is not iterable")

    def elements(self, value: Any) -> Any:
        """The elements of an iterable value, charged by count BEFORE they are materialised."""
        kind = kind_of(value)
        if kind is list or kind is tuple or kind is str or kind is range:
            self.charge(len(value))
            return value
        if kind is dict:
            self.charge(len(value))
            return list(value)
        if kind is set:
            return self.ordered_set(value)
        if kind in self.iterable_types:
            return self.iter_values(value)
        raise self.error("TypeMismatch", f"{self.type_name(value)} is not iterable")

    # ------------------------------------------------------------------ expressions
    def _e_constant(self, node: ast.Constant, env: _Env) -> object:
        value = node.value
        if type(value) in _ATOMS or type(value) is str:
            if type(value) is int:
                self.check_foreign_number(value)
            return value
        raise self.error("ForbiddenSyntax", f"{type(value).__name__} literals are not allowed")

    def _e_name(self, node: ast.Name, env: _Env) -> object:
        return self.lookup(node.id, env)

    def _e_attribute(self, node: ast.Attribute, env: _Env) -> object:
        attr = node.attr
        if attr.startswith("_"):
            raise self.error("ForbiddenAttribute", f"attribute {attr!r} starts with an underscore")
        base = node.value
        if type(base) is ast.Name and base.id == _CTX:
            raise self.error("AliasedCallee", f"ctx.{attr} may only be called directly")
        return self.read_attribute(self.ev(base, env), attr)

    def read_attribute(self, value: object, attr: str) -> object:
        """Attribute of a non-builtin value. Names starting with ``_`` never reach here.

        With an injected ``attribute_reader`` it is the ONLY way such attributes resolve (the
        reader decides which names exist, e.g. the dynamic fields of a row, and may raise);
        otherwise the closed ``attributes`` table and ``Hooks.read_attribute`` apply.
        """
        names = self.attributes.get(type(value))
        if names is None:
            raise self.error(
                "ForbiddenAttribute",
                f"{self.type_name(value)} has no readable attribute {attr!r}",
            )
        reader = self.attribute_reader
        if reader is None:
            if attr not in names:
                raise self.error(
                    "ForbiddenAttribute",
                    f"{self.type_name(value)} has no readable attribute {attr!r}",
                    "only the documented fields of rows and tables can be read",
                )
            reader = self.hooks.read_attribute
        result: Any
        try:
            if reader is not None:
                result = reader(value, attr)
            elif is_mapping(value):
                result = cast("Mapping[str, object]", value)[attr]
            else:
                raise self.error(
                    "ForbiddenAttribute", "no attribute reader is configured for this handle"
                )
        except KeyError:
            raise self.error(
                "KeyMissing", f"{self.type_name(value)} has no field {attr!r}"
            ) from None
        except PrimitiveFailure as exc:
            raise PolicyRuntimeError(
                exc.code or "ForbiddenAttribute",
                self.line,
                scrub_text(exc.message or "the attribute cannot be read", 300),
                scrub_text(exc.hint, 200) if exc.hint else None,
            ) from None
        return self.own(result, foreign=True)

    def _e_subscript(self, node: ast.Subscript, env: _Env) -> object:
        value = self.ev(node.value, env)
        spec = node.slice
        key: object
        if type(spec) is ast.Slice:
            parts: list[int | None] = []
            for part in (spec.lower, spec.upper, spec.step):
                if part is None:
                    parts.append(None)
                else:
                    bound = self.ev(part, env)
                    if type(bound) is not int:
                        raise self.error("TypeMismatch", "slice indices must be integers")
                    parts.append(bound)
            if parts[2] == 0:
                raise self.error("InvalidValue", "slice step cannot be zero")
            key = slice(parts[0], parts[1], parts[2])
        else:
            key = self.ev(spec, env)
        self.line = node.lineno
        return self.subscript(value, key)

    def subscript(self, value: Any, key: object) -> object:
        kind = kind_of(value)
        try:
            if kind is list or kind is tuple or kind is str or kind is range:
                if type(key) is slice:
                    result = value[key]
                    self.charge(len(result) // 8 + 1)
                    return self.own(result) if kind is not str else result
                if type(key) is not int:
                    raise self.error(
                        "TypeMismatch", f"{kind.__name__} indices must be integers or slices"
                    )
                return value[key]
            if kind is dict:
                self.require_hashable(key)
                return value[key]
            if kind in self.handle_types:
                if type(key) is str:
                    # a name: the same allow-list and translation as ``handle.name``
                    if key.startswith("_"):
                        raise self.error(
                            "ForbiddenAttribute", f"attribute {key!r} starts with an underscore"
                        )
                    return self.read_attribute(value, key)
                if kind in self.iterable_types and type(key) is int:
                    return self.own(value[key], foreign=True)
                raise self.error(
                    "TypeMismatch",
                    f"cannot subscript a {kind.__name__} with a {self.type_name(key)}",
                )
        except IndexError:
            raise self.error("IndexOutOfRange", f"{kind.__name__} index out of range") from None
        except KeyError:
            raise self.error("KeyMissing", f"key not found in the {kind.__name__}") from None
        except TypeError:
            raise self.error(
                "TypeMismatch", f"cannot subscript a {kind.__name__} with a {self.type_name(key)}"
            ) from None
        raise self.error("TypeMismatch", f"{kind.__name__} is not subscriptable")

    # ---- operators
    def binop(self, op: type, left: Any, right: Any) -> Any:
        lt = kind_of(left)
        rt = kind_of(right)
        if lt in _NUMBERS and rt in _NUMBERS:
            return self.arith(op, left, right)
        if op is ast.Add:
            if lt is str and rt is str:
                total = len(left) + len(right)
                if total > self.limits.max_string_len:
                    raise self.budget(
                        "container_size", "a string would exceed the string length cap"
                    )
                self.charge(total // 1024 + 1)
                return left + right
            if (lt is list and rt is list) or (lt is tuple and rt is tuple):
                total = len(left) + len(right)
                if total > self.limits.max_container_len:
                    raise self.budget(
                        "container_size", "a sequence would exceed the container length cap"
                    )
                self.charge(total // 8 + 1)
                return self.own(left + right)
        elif op is ast.Mult:
            if lt in (str, list, tuple) and rt is int:
                return self.repeat(left, right)
            if rt in (str, list, tuple) and lt is int:
                return self.repeat(right, left)
        elif op is ast.Sub and lt is set and rt is set:
            self.charge(len(left) // 8 + 1)
            return left - right
        elif op is ast.Mod and lt is str:
            raise self.error("ForbiddenOperator", "% string formatting is not allowed")
        symbol = _OP_SYMBOL.get(op)
        if symbol is None:
            raise self.error("ForbiddenOperator", f"operator {op.__name__} is not allowed")
        raise self.error(
            "TypeMismatch",
            f"unsupported operand types for {symbol}: {lt.__name__} and {rt.__name__}",
        )

    def repeat(self, sequence: Any, count: int) -> Any:
        if count <= 0:
            return sequence[:0]
        cap = self.limits.max_string_len if type(sequence) is str else self.limits.max_container_len
        if len(sequence) * count > cap:
            raise self.budget("container_size", "sequence repetition would exceed the size cap")
        self.charge(len(sequence) * count // 8 + 1)
        result = sequence * count
        return result if type(sequence) is str else self.own(result)

    def arith(self, op: type, left: Any, right: Any) -> Any:
        try:
            if op is ast.Add:
                result = left + right
            elif op is ast.Sub:
                result = left - right
            elif op is ast.Mult:
                result = left * right
            elif op is ast.Div:
                if right == 0:
                    raise self.error("DivisionByZero", "division by zero")
                result = left / right
            elif op is ast.FloorDiv:
                if right == 0:
                    raise self.error("DivisionByZero", "integer division by zero")
                result = left // right
            elif op is ast.Mod:
                if right == 0:
                    raise self.error("DivisionByZero", "modulo by zero")
                result = left % right
            else:
                raise self.error("ForbiddenOperator", f"operator {op.__name__} is not allowed")
        except OverflowError:
            raise self.budget("float_range", "a numeric result is out of range") from None
        return self.check_number(result)

    def _e_binop(self, node: ast.BinOp, env: _Env) -> object:
        left = self.ev(node.left, env)
        right = self.ev(node.right, env)
        self.line = node.lineno
        return self.binop(type(node.op), left, right)

    def _e_unaryop(self, node: ast.UnaryOp, env: _Env) -> object:
        operand = self.ev(node.operand, env)
        op = type(node.op)
        if op is ast.Not:
            return not self.truth(operand)
        if type(operand) not in _NUMBERS:
            raise self.error(
                "TypeMismatch", f"bad operand type for unary operator: {self.type_name(operand)}"
            )
        number: Any = operand
        if op is ast.USub:
            return self.check_number(-number)
        if op is ast.UAdd:
            return self.check_number(+number)
        raise self.error("ForbiddenOperator", f"operator {op.__name__} is not allowed")

    def _e_boolop(self, node: ast.BoolOp, env: _Env) -> object:
        is_and = type(node.op) is ast.And
        value: object = None
        for part in node.values:
            value = self.ev(part, env)
            if is_and and not self.truth(value):
                return value
            if not is_and and self.truth(value):
                return value
        return value

    def _e_ifexp(self, node: ast.IfExp, env: _Env) -> object:
        if self.truth(self.ev(node.test, env)):
            return self.ev(node.body, env)
        return self.ev(node.orelse, env)

    def _e_compare(self, node: ast.Compare, env: _Env) -> object:
        left = self.ev(node.left, env)
        for op, comparator in zip(node.ops, node.comparators, strict=False):
            right = self.ev(comparator, env)
            self.line = node.lineno
            if not self.compare(type(op), left, right):
                return False
            left = right
        return True

    def compare(self, op: type, left: Any, right: Any) -> bool:
        if op is ast.Eq:
            return self.equal(left, right)
        if op is ast.NotEq:
            return not self.equal(left, right)
        if op is ast.Is or op is ast.IsNot:
            if not (self.singleton(left) or self.singleton(right)):
                raise self.error(
                    "ForbiddenOperator",
                    "identity comparison is only allowed against None, True or False",
                )
            return (left is right) if op is ast.Is else (left is not right)
        if op is ast.In:
            return self.contains(right, left)
        if op is ast.NotIn:
            return not self.contains(right, left)
        return self.order(op, left, right)

    @staticmethod
    def singleton(value: object) -> bool:
        return value is None or value is True or value is False

    def equal(self, left: Any, right: Any) -> bool:
        if type(left) in (list, tuple, dict, set):
            self.charge(len(left) // 8 + 1)
        try:
            return bool(left == right)
        except RecursionError:
            raise self.budget("call_depth", "values are nested too deeply to compare") from None

    def order(self, op: type, left: Any, right: Any) -> bool:
        lk = self.sort_kind(left)
        rk = self.sort_kind(right)
        if lk is None or lk != rk:
            raise self.error(
                "TypeMismatch",
                f"cannot order a {self.type_name(left)} and a {self.type_name(right)}",
            )
        if lk in ("tuple", "list"):
            self.charge(min(len(left), len(right)) // 8 + 1)
        try:
            if op is ast.Lt:
                return bool(left < right)
            if op is ast.LtE:
                return bool(left <= right)
            if op is ast.Gt:
                return bool(left > right)
            return bool(left >= right)
        except TypeError:
            raise self.error("TypeMismatch", "the elements cannot be ordered") from None
        except RecursionError:
            raise self.budget("call_depth", "values are nested too deeply to compare") from None

    def contains(self, container: Any, item: Any) -> bool:
        kind = kind_of(container)
        try:
            if kind is str:
                if type(item) is not str:
                    raise self.error("TypeMismatch", "'in <string>' requires a string")
                return item in container
            if kind is list or kind is tuple:
                self.charge(len(container) // 4 + 1)
                return item in container
            if kind is dict or kind is set:
                self.require_hashable(item)
                return item in container
            if kind is range:
                return type(item) is int and item in container
        except TypeError:
            raise self.error("TypeMismatch", "the value cannot be searched for here") from None
        raise self.error("TypeMismatch", f"argument of type {kind.__name__} is not a container")

    # ---- displays
    def check_len(self, count: int) -> None:
        if count > self.limits.max_container_len:
            raise self.budget("container_size", "a container would exceed the container length cap")

    def _e_list(self, node: ast.List, env: _Env) -> object:
        self.check_len(len(node.elts))
        return [self.own(self.ev(e, env)) for e in node.elts]

    def _e_tuple(self, node: ast.Tuple, env: _Env) -> object:
        self.check_len(len(node.elts))
        return tuple(self.own(self.ev(e, env)) for e in node.elts)

    def _e_set(self, node: ast.Set, env: _Env) -> object:
        self.check_len(len(node.elts))
        out: set[object] = set()
        for e in node.elts:
            value = self.own(self.ev(e, env))
            self.require_hashable(value)
            out.add(value)
        return out

    def _e_dict(self, node: ast.Dict, env: _Env) -> object:
        self.check_len(len(node.keys))
        out: dict[object, object] = {}
        for key_node, value_node in zip(node.keys, node.values, strict=True):
            if key_node is None:
                raise self.error("ForbiddenSyntax", "dict unpacking ** is not allowed")
            key = self.ev(key_node, env)
            self.require_hashable(key)
            out[key] = self.own(self.ev(value_node, env))
        return out

    # ---- comprehensions
    def comp_loop(
        self, generators: list[ast.comprehension], index: int, env: _Env, emit: Callable[[], None]
    ) -> None:
        gen = generators[index]
        if gen.is_async:
            raise self.error("ForbiddenSyntax", "async comprehensions are not allowed")
        iterable = self.ev(gen.iter, env)
        for item in self.iter_values(iterable):
            self.tick()
            self.assign_target(gen.target, item, env)
            keep = True
            for cond in gen.ifs:
                if not self.truth(self.ev(cond, env)):
                    keep = False
                    break
            if not keep:
                continue
            if index + 1 < len(generators):
                self.comp_loop(generators, index + 1, env, emit)
            else:
                emit()

    def _e_listcomp(self, node: ast.ListComp, env: _Env) -> object:
        inner = _Env(env)
        out: list[object] = []

        def emit() -> None:
            self.check_len(len(out) + 1)
            out.append(self.own(self.ev(node.elt, inner)))

        self.comp_loop(node.generators, 0, inner, emit)
        return out

    def _e_setcomp(self, node: ast.SetComp, env: _Env) -> object:
        inner = _Env(env)
        out: set[object] = set()

        def emit() -> None:
            value = self.own(self.ev(node.elt, inner))
            self.require_hashable(value)
            self.check_len(len(out) + 1)
            out.add(value)

        self.comp_loop(node.generators, 0, inner, emit)
        return out

    def _e_dictcomp(self, node: ast.DictComp, env: _Env) -> object:
        inner = _Env(env)
        out: dict[object, object] = {}

        def emit() -> None:
            key = self.ev(node.key, inner)
            self.require_hashable(key)
            self.check_len(len(out) + 1)
            out[key] = self.own(self.ev(node.value, inner))

        self.comp_loop(node.generators, 0, inner, emit)
        return out

    # ---- strings
    def to_text(self, value: Any, depth: int = 0) -> str:
        kind = kind_of(value)
        if kind is str:
            return value
        if value is None or kind is bool:
            return str(value)
        if kind is int:
            return str(value)
        if kind is float:
            return repr(value)
        if kind is list or kind is tuple or kind is dict or kind is set:
            parts: list[str] = []
            room = [self.limits.max_string_len]
            self.render_into(value, depth, parts, room)
            text = "".join(parts)
            self.charge(len(text) // 1024 + 1)
            return text
        raise self.error("InvalidValue", f"a {self.type_name(value)} cannot be turned into text")

    def emit_text(self, piece: str, parts: list[str], room: list[int]) -> None:
        """Append ``piece`` after taking its length from the remaining text budget ``room``."""
        room[0] -= len(piece)
        if room[0] < 0:
            raise self.budget("container_size", "text would exceed the string length cap")
        parts.append(piece)

    def render_into(self, value: Any, depth: int, parts: list[str], room: list[int]) -> None:
        """Render ``value`` into ``parts`` with a running size total: the cap is enforced as soon
        as the total passes it, so no oversized string or join is ever built."""
        if depth > 32:
            raise self.error("InvalidValue", "a value is nested too deeply to turn into text")
        kind = kind_of(value)
        if kind is str:
            if len(value) > room[0]:  # repr is never shorter than the string itself
                raise self.budget("container_size", "text would exceed the string length cap")
            self.emit_text(repr(value), parts, room)
            return
        if kind is not list and kind is not tuple and kind is not set and kind is not dict:
            self.emit_text(self.to_text(value, depth), parts, room)
            return
        self.charge(len(value))
        if kind is set and not value:
            self.emit_text("set()", parts, room)
            return
        opening, closing = {list: "[]", tuple: "()", set: "{}", dict: "{}"}[kind]
        self.emit_text(opening, parts, room)
        members: Any = self.ordered_set(value) if kind is set else value
        first = True
        if kind is dict:
            for k, v in members.items():
                if not first:
                    self.emit_text(", ", parts, room)
                first = False
                self.render_into(k, depth + 1, parts, room)
                self.emit_text(": ", parts, room)
                self.render_into(v, depth + 1, parts, room)
        else:
            for item in members:
                if not first:
                    self.emit_text(", ", parts, room)
                first = False
                self.render_into(item, depth + 1, parts, room)
            if kind is tuple and len(value) == 1:
                self.emit_text(",", parts, room)
        self.emit_text(closing, parts, room)

    def _e_joinedstr(self, node: ast.JoinedStr, env: _Env) -> object:
        parts: list[str] = []
        total = 0
        for part in node.values:
            if type(part) is ast.Constant and type(part.value) is str:
                text = part.value
            elif type(part) is ast.FormattedValue:
                if part.conversion != -1 or part.format_spec is not None:
                    raise self.error(
                        "ForbiddenFormat", "f-string conversions and format specs are not allowed"
                    )
                text = self.to_text(self.ev(part.value, env))
            else:
                raise self.error(
                    "ForbiddenSyntax", f"{type(part).__name__} is not part of PolicyPy"
                )
            total += len(text)
            if total > self.limits.max_string_len:
                raise self.budget("container_size", "a string would exceed the string length cap")
            parts.append(text)
        self.charge(total // 1024 + 1)
        return "".join(parts)

    # ---- lambda
    def _e_lambda(self, node: ast.Lambda, env: _Env) -> object:
        a = node.args
        if a.posonlyargs or a.kwonlyargs or a.vararg is not None or a.kwarg is not None:
            raise self.error("ForbiddenSyntax", "only plain parameters are allowed")
        defaults = tuple(self.own(self.ev(d, env)) for d in a.defaults)
        return _Closure(node, env, defaults)

    # ------------------------------------------------------------------ calls
    def bind_arguments(
        self,
        env: _Env,
        params: list[ast.arg],
        defaults: tuple[object, ...],
        args: list[object],
        kwargs: dict[str, object],
        label: str,
        *,
        entry: bool = False,
    ) -> None:
        names = [p.arg for p in params]
        if len(args) > len(names):
            raise self.error(
                "ArityMismatch",
                f"{label}() takes {len(names)} arguments but {len(args)} were given",
            )
        values: dict[str, object] = {}
        for name, value in zip(names, args, strict=False):
            values[name] = value
        for name, value in kwargs.items():
            if name not in names:
                raise self.error("ArityMismatch", f"{label}() has no parameter {name!r}")
            if name in values:
                raise self.error("ArityMismatch", f"{label}() got {name!r} twice")
            values[name] = value
        first_default = len(names) - len(defaults)
        for index, name in enumerate(names):
            if name in values:
                value = values[name]
            elif index >= first_default:
                value = defaults[index - first_default]
            else:
                raise self.error("ArityMismatch", f"{label}() is missing the argument {name!r}")
            if entry and name == _CTX:
                continue
            self.bind(env, name, value)

    def enter_call(self) -> None:
        self.call_depth += 1
        if self.call_depth > self.limits.max_call_depth:
            raise self.budget(
                "call_depth", f"calls are nested deeper than {self.limits.max_call_depth}"
            )

    def call_function(
        self, fn: _Function, args: list[Any], kwargs: dict[str, Any], *, entry: bool = False
    ) -> object:
        self.enter_call()
        env = _Env(fn.env)
        self.bind_arguments(
            env, fn.node.args.args, fn.defaults, args, kwargs, fn.node.name, entry=entry
        )
        signal = self.exec_block(fn.node.body, env)
        result = self.ret if signal == _RETURN else None
        self.ret = None
        self.call_depth -= 1
        return result

    def call_closure(self, fn: _Closure, args: list[object]) -> object:
        self.enter_call()
        env = _Env(fn.env)
        self.bind_arguments(env, fn.node.args.args, fn.defaults, args, {}, "lambda")
        result = self.ev(fn.node.body, env)
        self.call_depth -= 1
        return result

    def call_callable(self, fn: object, args: list[object]) -> object:
        if type(fn) is _Closure:
            return self.call_closure(fn, args)
        if type(fn) is _Function:
            return self.call_function(fn, args, {})
        raise self.error("TypeMismatch", f"{self.type_name(fn)} is not callable here")

    def _e_call(self, node: ast.Call, env: _Env) -> object:
        func = node.func
        if isinstance(func, ast.Attribute):
            attr = func.attr
            if attr.startswith("_"):
                raise self.error(
                    "ForbiddenAttribute", f"attribute {attr!r} starts with an underscore"
                )
            base = func.value
            if isinstance(base, ast.Name) and base.id == _CTX:
                return self.call_primitive(attr, node, env)
            receiver = self.ev(base, env)
            args, kwargs = self.arguments(node, env)
            self.line = node.lineno
            return self.call_method(receiver, attr, args, kwargs)
        if isinstance(func, ast.Name):
            name = func.id
            if name.startswith("_"):
                raise self.error("ForbiddenName", f"name {name!r} starts with an underscore")
            scope: _Env | None = env
            target: object = None
            found = False
            while scope is not None:
                if name in scope.vars:
                    target = scope.vars[name]
                    found = True
                    break
                scope = scope.parent
            if found:
                if type(target) is not _Function:
                    raise self.error(
                        "ComputedCallee", f"{name!r} is a variable, not a function of the policy"
                    )
            elif name not in ALLOWED_BUILTINS:
                raise self.error("UnknownPrimitive", f"unknown name {name!r}")
            args, kwargs = self.arguments(node, env)
            self.line = node.lineno
            if isinstance(target, _Function):
                return self.call_function(target, args, kwargs)
            return self.builtin_table[name](args, kwargs)
        raise self.error(
            "ComputedCallee",
            "the call target must be ctx.<primitive>, a function, a builtin or a method",
        )

    def arguments(self, node: ast.Call, env: _Env) -> tuple[list[object], dict[str, object]]:
        args = [self.ev(a, env) for a in node.args]
        kwargs: dict[str, object] = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise self.error("ForbiddenSyntax", "** in a call is not allowed")
            if kw.arg.startswith("_"):
                raise self.error("ForbiddenName", f"keyword {kw.arg!r} starts with an underscore")
            kwargs[kw.arg] = self.ev(kw.value, env)
        return args, kwargs

    def call_primitive(self, name: str, node: ast.Call, env: _Env) -> object:
        fn = self.primitives.get(name)
        if fn is None:
            raise self.error("UnknownPrimitive", f"ctx has no primitive {name!r}")
        args, kwargs = self.arguments(node, env)
        self.line = node.lineno
        self.check_deadline()  # before every primitive call
        hook = self.hooks.on_primitive_call
        if hook is not None:
            try:
                hook(name)
            except Exception as exc:
                self.host_error = exc
                raise
        out_args = [self.own(a, foreign=True, internal=False) for a in args]
        out_kwargs = {k: self.own(v, foreign=True, internal=False) for k, v in kwargs.items()}
        self.primitive_calls += 1
        try:
            result = fn(*out_args, **out_kwargs)
        except (BudgetExceeded, PolicyRuntimeError):
            raise
        except PrimitiveFailure as exc:
            raise PolicyRuntimeError(
                exc.code or "PrimitiveError",
                self.line,
                scrub_text(exc.message or "the primitive refused the call", 300),
                scrub_text(exc.hint, 200) if exc.hint else None,
            ) from None
        except Exception as exc:
            raise PolicyRuntimeError(
                "PrimitiveFailed", self.line, f"primitive {name} failed ({type(exc).__name__})"
            ) from None
        self.check_deadline()  # a late result is discarded
        return self.own(result, foreign=True)

    # ------------------------------------------------------------------ methods
    def arity(
        self,
        name: str,
        args: list[object],
        kwargs: dict[str, object],
        low: int,
        high: int,
        kw: tuple[str, ...] = (),
    ) -> None:
        extra = [k for k in kwargs if k not in kw]
        if extra:
            raise self.error("ArityMismatch", f"{name}() has no argument {extra[0]!r}")
        if not low <= len(args) <= high:
            expected = f"{low}" if low == high else f"{low} to {high}"
            raise self.error(
                "ArityMismatch", f"{name}() takes {expected} arguments but {len(args)} were given"
            )

    def call_method(
        self, receiver: Any, name: str, args: list[Any], kwargs: dict[str, Any]
    ) -> object:
        kind = kind_of(receiver)
        allowed = METHODS.get(kind)
        if allowed is None or name not in allowed:
            raise self.error(
                "ForbiddenAttribute",
                f"{kind.__name__} has no callable method {name!r}",
                "handles and rows are read-only values; use ctx primitives",
            )
        try:
            if kind is str:
                return self.str_method(receiver, name, args, kwargs)
            if kind is list:
                return self.list_method(receiver, name, args, kwargs)
            if kind is dict:
                return self.dict_method(receiver, name, args, kwargs)
            if kind is set:
                return self.set_method(receiver, name, args, kwargs)
            return self.tuple_method(receiver, name, args, kwargs)
        except TypeError:
            raise self.error("TypeMismatch", f"bad argument for {kind.__name__}.{name}()") from None

    def str_method(self, s: str, name: str, args: list[Any], kwargs: dict[str, Any]) -> object:
        if name in ("lower", "upper"):
            self.arity(name, args, kwargs, 0, 0)
            self.charge(len(s) // 1024 + 1)
            return s.lower() if name == "lower" else s.upper()
        if name in ("startswith", "endswith"):
            self.arity(name, args, kwargs, 1, 1)
            if type(args[0]) is not str:
                raise self.error("TypeMismatch", f"{name}() requires a string argument")
            return s.startswith(args[0]) if name == "startswith" else s.endswith(args[0])
        if name == "strip":
            self.arity(name, args, kwargs, 0, 1)
            if args and args[0] is not None and type(args[0]) is not str:
                raise self.error("TypeMismatch", "strip() requires a string argument")
            self.charge(len(s) // 1024 + 1)
            return s.strip(args[0] if args else None)
        if name == "split":
            self.arity(name, args, kwargs, 0, 2, ("sep", "maxsplit"))
            sep = kwargs.get("sep", args[0] if args else None)
            maxsplit = kwargs.get("maxsplit", args[1] if len(args) > 1 else -1)
            if sep is not None and (type(sep) is not str or sep == ""):
                raise self.error("InvalidValue", "split() needs a non-empty string separator")
            if type(maxsplit) is not int:
                raise self.error("TypeMismatch", "maxsplit must be an integer")
            self.charge(len(s) // 8 + 1)
            parts = s.split(sep, maxsplit)
            self.check_len(len(parts))
            return parts
        # join
        self.arity(name, args, kwargs, 1, 1)
        items = self.elements(args[0])
        total = len(s) * max(0, len(items) - 1)
        for item in items:
            if type(item) is not str:
                raise self.error("TypeMismatch", "join() needs a sequence of strings")
            total += len(item)
            if total > self.limits.max_string_len:
                raise self.budget("container_size", "a string would exceed the string length cap")
        return s.join(items)

    def list_method(
        self, xs: list[Any], name: str, args: list[Any], kwargs: dict[str, Any]
    ) -> object:
        if name == "append":
            self.arity(name, args, kwargs, 1, 1)
            self.check_len(len(xs) + 1)
            xs.append(self.own(args[0]))
            return None
        if name == "extend":
            self.arity(name, args, kwargs, 1, 1)
            items = self.elements(args[0])
            self.check_len(len(xs) + len(items))
            xs.extend([self.own(i) for i in items])
            return None
        self.arity(name, args, kwargs, 1, 1)
        self.charge(len(xs) // 4 + 1)
        if name == "index":
            try:
                return xs.index(args[0])
            except ValueError:
                raise self.error("InvalidValue", "the value is not in the list") from None
        return xs.count(args[0])

    def tuple_method(
        self, xs: tuple[Any, ...], name: str, args: list[Any], kwargs: dict[str, Any]
    ) -> object:
        self.arity(name, args, kwargs, 1, 1)
        self.charge(len(xs) // 4 + 1)
        if name == "index":
            try:
                return xs.index(args[0])
            except ValueError:
                raise self.error("InvalidValue", "the value is not in the tuple") from None
        return xs.count(args[0])

    def dict_method(
        self, d: dict[Any, Any], name: str, args: list[Any], kwargs: dict[str, Any]
    ) -> object:
        if name == "get":
            self.arity(name, args, kwargs, 1, 2)
            self.require_hashable(args[0])
            return d.get(args[0], args[1] if len(args) > 1 else None)
        self.arity(name, args, kwargs, 0, 0)
        self.charge(len(d))
        if name == "keys":
            return list(d)
        if name == "values":
            return [self.own(v) for v in d.values()]
        return [(k, self.own(v)) for k, v in d.items()]

    def set_method(self, s: set[Any], name: str, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity(name, args, kwargs, 1, 1)
        if name == "add":
            self.require_hashable(args[0])
            self.check_len(len(s) + 1)
            s.add(args[0])
            return None
        other: Any = args[0]
        members: Any
        other_kind = kind_of(other)
        if other_kind is set:
            members = other
        elif other_kind is list or other_kind is tuple:
            members = set(other)
        else:
            raise self.error("TypeMismatch", f"{name}() needs a set, list or tuple")
        self.charge(len(s) + len(members))
        if name == "union":
            result = s | members
            self.check_len(len(result))
            return result
        if name == "intersection":
            return s & members
        return s - members

    # ------------------------------------------------------------------ builtins
    def number(self, value: object, what: str) -> Any:
        if type(value) not in _NUMBERS:
            raise self.error("TypeMismatch", f"{what} needs numbers, got a {self.type_name(value)}")
        return value

    def _b_len(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("len", args, kwargs, 1, 1)
        value = args[0]
        kind = kind_of(value)
        if kind in (str, list, tuple, dict, set, range) or kind in self.handle_types:
            try:
                return len(value)
            except TypeError:
                pass
        raise self.error("TypeMismatch", f"object of type {kind.__name__} has no len()")

    def key_function(self, kwargs: dict[str, object]) -> object:
        key = kwargs.get("key")
        if key is not None and type(key) not in (_Closure, _Function):
            raise self.error("TypeMismatch", "key must be a lambda or a function of the policy")
        return key

    def less(self, left: Any, right: Any) -> bool:
        return self.order(ast.Lt, left, right)

    def _minmax(self, name: str, args: list[Any], kwargs: dict[str, Any], want_max: bool) -> object:
        extra = [k for k in kwargs if k not in ("key", "default")]
        if extra:
            raise self.error("ArityMismatch", f"{name}() has no argument {extra[0]!r}")
        key = self.key_function(kwargs)
        if len(args) == 1:
            items = list(self.elements(args[0]))
        elif len(args) > 1:
            self.charge(len(args))
            items = list(args)
        else:
            raise self.error("ArityMismatch", f"{name}() needs at least one argument")
        if not items:
            if "default" in kwargs:
                return kwargs["default"]
            raise self.error("InvalidValue", f"{name}() of an empty sequence")
        best = items[0]
        best_key = self.call_callable(key, [best]) if key is not None else best
        for item in items[1:]:
            current = self.call_callable(key, [item]) if key is not None else item
            if (self.less(best_key, current)) if want_max else (self.less(current, best_key)):
                best, best_key = item, current
        return best

    def _b_min(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        return self._minmax("min", args, kwargs, False)

    def _b_max(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        return self._minmax("max", args, kwargs, True)

    def _b_sum(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("sum", args, kwargs, 1, 2, ("start",))
        start: object = kwargs.get("start", args[1] if len(args) > 1 else 0)
        total: Any = self.number(start, "sum()")
        for item in self.elements(args[0]):
            total = total + self.number(item, "sum()")
        return self.check_number(total)

    def _b_sorted(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        extra = [k for k in kwargs if k not in ("key", "reverse")]
        if extra or len(args) != 1:
            raise self.error("ArityMismatch", "sorted() takes one iterable, key= and reverse=")
        key = self.key_function(kwargs)
        reverse = kwargs.get("reverse", False)
        if type(reverse) is not bool:
            raise self.error("TypeMismatch", "reverse must be True or False")
        items = list(self.elements(args[0]))
        n = len(items)
        self.charge((n * max(1, n.bit_length())) // 4)
        keys: list[Any] = (
            [self.call_callable(key, [i]) for i in items] if key is not None else items
        )
        if n > 1:
            kinds = {self.sort_kind(k) for k in keys}
            if len(kinds) != 1 or None in kinds:
                raise self.error("TypeMismatch", "the values cannot be sorted together")
        try:
            order = sorted(range(n), key=lambda i: keys[i], reverse=reverse)
        except TypeError:
            raise self.error("TypeMismatch", "the values cannot be sorted together") from None
        return self.own([items[i] for i in order])

    def _b_range(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("range", args, kwargs, 1, 3)
        for a in args:
            if type(a) is not int:
                raise self.error("TypeMismatch", "range() arguments must be integers")
        ints: list[int] = [a for a in args if type(a) is int]
        start, stop, step = (
            (0, ints[0], 1)
            if len(ints) == 1
            else (ints[0], ints[1], ints[2] if len(ints) == 3 else 1)
        )
        if step == 0:
            raise self.error("InvalidValue", "range() step cannot be zero")
        count = max(0, (stop - start + (step - (1 if step > 0 else -1))) // step)
        if count > self.limits.max_range_len:
            raise self.budget(
                "range_cap",
                f"range() of {count} elements exceeds the cap of {self.limits.max_range_len}",
            )
        return range(start, stop, step)

    def _b_enumerate(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("enumerate", args, kwargs, 1, 2, ("start",))
        start = kwargs.get("start", args[1] if len(args) > 1 else 0)
        if type(start) is not int:
            raise self.error("TypeMismatch", "enumerate() start must be an integer")
        items = list(self.elements(args[0]))
        return [(i, self.own(v)) for i, v in enumerate(items, start)]

    def _b_zip(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("zip", args, kwargs, 0, 16)
        columns = [list(self.elements(a)) for a in args]
        return (
            [tuple(self.own(v) for v in row) for row in zip(*columns, strict=False)]
            if columns
            else []
        )

    def _b_abs(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("abs", args, kwargs, 1, 1)
        return self.check_number(abs(self.number(args[0], "abs()")))

    def _b_round(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("round", args, kwargs, 1, 2, ("ndigits",))
        value = self.number(args[0], "round()")
        digits = kwargs.get("ndigits", args[1] if len(args) > 1 else None)
        if digits is None:
            if type(value) is float and abs(value) >= self.int_cap:
                raise self.budget("int_magnitude", "round() result exceeds 2**63")
            return self.check_number(round(value))
        if type(digits) is not int or not -18 <= digits <= 18:
            raise self.error("InvalidValue", "round() digits must be an integer between -18 and 18")
        return self.check_number(round(value, digits))

    def _b_any(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("any", args, kwargs, 1, 1)
        return any(self.truth(x) for x in self.elements(args[0]))

    def _b_all(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("all", args, kwargs, 1, 1)
        return all(self.truth(x) for x in self.elements(args[0]))

    def _b_int(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("int", args, kwargs, 0, 1)
        if not args:
            return 0
        value = args[0]
        kind = kind_of(value)
        if kind is bool or kind is int:
            return int(value)
        if kind is float:
            if abs(value) >= self.int_cap:
                raise self.budget("int_magnitude", "int() result exceeds 2**63")
            return int(value)
        if kind is str:
            text: str = value.strip()
            if len(text.lstrip("+-")) > 24:
                raise self.budget("int_magnitude", "int() of a long digit string exceeds 2**63")
            try:
                return self.check_number(int(text))
            except ValueError:
                raise self.error("InvalidValue", "the string is not an integer") from None
        raise self.error("TypeMismatch", f"int() cannot convert a {kind.__name__}")

    def _b_float(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("float", args, kwargs, 0, 1)
        if not args:
            return 0.0
        value = args[0]
        kind = kind_of(value)
        if kind in _NUMBERS:
            return self.check_number(float(value))
        if kind is str:
            text = value.strip()
            if len(text) > 64:
                raise self.error("InvalidValue", "the string is too long for float()")
            try:
                number = float(text)
            except ValueError:
                raise self.error("InvalidValue", "the string is not a number") from None
            return self.check_number(number)
        raise self.error("TypeMismatch", f"float() cannot convert a {kind.__name__}")

    def _b_str(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("str", args, kwargs, 0, 1)
        return self.to_text(args[0]) if args else ""

    def _b_bool(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("bool", args, kwargs, 0, 1)
        return self.truth(args[0]) if args else False

    def _b_list(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("list", args, kwargs, 0, 1)
        if not args:
            return []
        items = list(self.elements(args[0]))
        self.check_len(len(items))
        return self.own(items)

    def _b_tuple(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("tuple", args, kwargs, 0, 1)
        if not args:
            return ()
        items = list(self.elements(args[0]))
        self.check_len(len(items))
        return self.own(tuple(items))

    def _b_set(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("set", args, kwargs, 0, 1)
        out: set[object] = set()
        if args:
            for item in self.elements(args[0]):
                value = self.own(item)
                self.require_hashable(value)
                out.add(value)
        self.check_len(len(out))
        return out

    def _b_dict(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("dict", args, kwargs, 0, 1)
        if not args:
            return {}
        source: Any = args[0]
        out: dict[object, object] = {}
        source_kind = kind_of(source)
        if source_kind is dict or (source_kind in self.iterable_types and is_mapping(source)):
            self.charge(len(source))
            pairs: Any = list(source.items())
        else:
            pairs = list(self.elements(source))
        for pair in pairs:
            if type(pair) not in (list, tuple) or len(pair) != 2:
                raise self.error("InvalidValue", "dict() needs a mapping or pairs")
            key = self.own(pair[0], foreign=True)
            self.require_hashable(key)
            out[key] = self.own(pair[1], foreign=True)
        self.check_len(len(out))
        return out

    def _b_reversed(self, args: list[Any], kwargs: dict[str, Any]) -> object:
        self.arity("reversed", args, kwargs, 1, 1)
        items = list(self.elements(args[0]))
        items.reverse()
        return self.own(items)


def line_of(node: object) -> int | None:
    """The line of an AST node when it has one (named so; this module never calls ``getattr``)."""
    if isinstance(node, (ast.stmt, ast.expr)):
        return node.lineno
    return None
