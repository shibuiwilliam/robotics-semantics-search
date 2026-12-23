"""Reference PolicyPy programs (accepted) and a corpus of forbidden ones (refused).

The 12 reference policies cover the six example task shapes (T2 aggregate, T3 table, T4 twins,
T5 curation, T6 multi-hop, T7 sparse cells) and the language features the shapes do not touch
(helpers with defaults, nested functions, lambdas, comprehensions, sets, slicing, loops with
``break`` and ``continue``, f-strings). Binding names avoid every primitive name (a policy may not
shadow ``table``, ``count``, ``result`` ...; the spec examples that do so need other names).
"""

from __future__ import annotations

REFERENCE_POLICIES: dict[str, str] = {
    "t2_extreme_cell": """
def policy(ctx, objective):
    eps = ctx.episodes(robot_model="franka_panda")
    groups = ctx.group_by(eps, keys=["task_type", "target_object"])
    tbl = ctx.table(groups, n=ctx.count(), success_rate=ctx.rate("task_success"))
    big = ctx.where(tbl, n__gte=2)
    worst = ctx.take(ctx.sort(big, "success_rate"), 1)
    return ctx.result(table=worst, stop="objective_satisfied")
""",
    "t3_wide_table": """
def policy(ctx, objective):
    eps = ctx.episodes(task_type="stack")
    groups = ctx.group_by(eps, keys=["robot_model", "target_object"])
    tbl = ctx.table(
        groups,
        n=ctx.count(),
        success_rate=ctx.rate("task_success"),
        slips=ctx.count_where("failure_mode", "slip"),
    )
    return ctx.result(table=tbl)
""",
    "t4_twin_pairs": """
def policy(ctx, objective):
    fails = ctx.episodes(task_type="pick_and_place", outcome="failure")
    pairs = []
    for ep in fails:
        for twin in ctx.twins(ep, vary="surface_friction", outcome="success"):
            if twin.surface_friction > ep.surface_friction:
                pairs.append(ep.episode_id + ">" + twin.episode_id)
    return ctx.result(items=sorted(pairs))
""",
    "t5_quota_with_repair": """
def policy(ctx, objective):
    cands = ctx.episodes(outcome="success")
    sel = ctx.quota_select(cands, by=["target_object"], per_group=3, max_per_family=1, seed=7)
    report = ctx.coverage(sel, by=["target_object"], targets={"*": 3})
    if report["missing"]:
        more = ctx.episodes(outcome="success", robot_model="ur5e")
        extra = ctx.quota_select(more, by=["target_object"], per_group=3, max_per_family=1, seed=7)
        sel = ctx.union(sel, extra)
    return ctx.result(items=[e.episode_id for e in sel], unresolved=report["missing"])
""",
    "t6_multi_hop": """
def policy(ctx, objective):
    hits = ctx.search(event=["SLIP", "OBJECT_DROP"], top_k=100)
    kept = []
    for seg in hits:
        ep = ctx.episode_of(seg)
        for twin in ctx.twins(ep, vary="surface_friction", outcome="success"):
            if ctx.check(twin, "outcome_is", "success")["ok"]:
                kept.append(ep.episode_id)
    return ctx.result(items=sorted(set(kept)))
""",
    "t7_sparse_cells": """
def policy(ctx, objective):
    cells = ctx.group_by(ctx.episodes(), keys=["task_type", "target_object"])
    tbl = ctx.table(cells, failures=ctx.count_where("task_success", False))
    sparse = ctx.where(tbl, failures__lt=1)
    return ctx.result(table=sparse)
""",
    "helper_with_defaults": """
def share(part, whole, digits=3):
    if whole == 0:
        return 0.0
    return round(part / whole, digits)

def policy(ctx, objective):
    model = objective["robot_model"]
    n = ctx.count(ctx.episodes(robot_model=model))
    fails = ctx.count(ctx.episodes(robot_model=model, outcome="failure"))
    return ctx.result(items=[share(fails, n), n, share(1, 3, digits=2)])
""",
    "lambda_sort_slice_enumerate": """
def policy(ctx, objective):
    rows = [(r.episode_id, r.surface_friction) for r in ctx.episodes(task_type="stack")]
    ordered = sorted(rows, key=lambda t: (t[1], t[0]), reverse=True)
    top = ordered[:3]
    labelled = [f"{i}:{eid}" for i, (eid, fr) in enumerate(top)]
    return ctx.result(items=labelled)
""",
    "loop_break_continue": """
def policy(ctx, objective):
    out = []
    total = 0
    for ep in ctx.episodes():
        if ep.task_success:
            continue
        total += 1
        out.append(ep.episode_id.upper())
        if total >= 4:
            break
    return ctx.result(items=out, unresolved=[f"stopped after {total}"])
""",
    "set_dict_comprehensions": """
def policy(ctx, objective):
    failed = ctx.episodes(outcome="failure")
    modes = {ep.failure_mode for ep in failed}
    counts = {m: len([e for e in failed if e.failure_mode == m]) for m in sorted(modes)}
    best = max(counts.items(), key=lambda kv: kv[1])
    return ctx.result(items=[best[0], best[1], len(counts)])
""",
    "nested_function_closure": """
def policy(ctx, objective):
    def rate_of(rows, field="task_success"):
        n = len(rows)
        if n == 0:
            return 0.0
        return len([r for r in rows if r[field]]) / n
    a = rate_of(ctx.episodes(robot_model="franka_panda"))
    b = rate_of(ctx.episodes(robot_model="ur5e"))
    return ctx.result(items=[round(a, 4), round(b, 4), a > b])
""",
    "conditional_arithmetic_strings": """
def policy(ctx, objective):
    eps = ctx.episodes(outcome="failure")
    s = ctx.summary(eps)
    label = "many" if s["count"] > 5 and s["failures"] == s["count"] else "few"
    ids = ",".join([e.episode_id for e in ctx.take(eps, 3)])
    return ctx.result(
        items=[label, ids, ctx.show(eps, 3), (s["count"] * 2 + 1) // 3, s["count"] % 5, -s["count"]]
    )
""",
}


def _p(*body: str) -> str:
    """A policy source whose entry body is the given lines."""
    return "def policy(ctx, objective):\n" + "".join(f"    {line}\n" for line in body)


def _ok(line: str = "return ctx.result(items=[])") -> str:
    return line


# (case id, source, set of acceptable error codes). At least 60 programs; every one must be refused.
FORBIDDEN: list[tuple[str, str, frozenset[str]]] = [
    # ---- statements
    ("while", _p("while True:", "    pass", _ok()), frozenset({"ForbiddenSyntax"})),
    (
        "while-else",
        _p("while 0:", "    pass", "else:", "    pass", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    (
        "try",
        _p("try:", "    x = 1", "except Exception:", "    x = 2", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    (
        "try-finally",
        _p("try:", "    x = 1", "finally:", "    x = 2", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("with", _p("with ctx:", "    pass", _ok()), frozenset({"ForbiddenSyntax"})),
    ("import", "import os\n" + _p(_ok()), frozenset({"ForbiddenSyntax"})),
    ("import-in-body", _p("import os", _ok()), frozenset({"ForbiddenSyntax"})),
    ("from-import", "from os import path\n" + _p(_ok()), frozenset({"ForbiddenSyntax"})),
    ("class", "class A:\n    pass\n" + _p(_ok()), frozenset({"ForbiddenSyntax"})),
    ("class-in-body", _p("class B:", "    x = 1", _ok()), frozenset({"ForbiddenSyntax"})),
    ("global", _p("global g", "g = 1", _ok()), frozenset({"ForbiddenSyntax"})),
    (
        "nonlocal",
        _p("x = 1", "def f():", "    nonlocal x", "    x = 2", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("del", _p("x = 1", "del x", _ok()), frozenset({"ForbiddenSyntax"})),
    ("yield", "def policy(ctx, objective):\n    yield 1\n", frozenset({"ForbiddenSyntax"})),
    (
        "yield-from",
        "def policy(ctx, objective):\n    yield from [1]\n",
        frozenset({"ForbiddenSyntax"}),
    ),
    (
        "await",
        "async def policy(ctx, objective):\n    return await ctx.episodes()\n",
        frozenset({"ForbiddenSyntax"}),
    ),
    ("async-def", "async def f():\n    return 1\n" + _p(_ok()), frozenset({"ForbiddenSyntax"})),
    (
        "async-for",
        "async def f(xs):\n    async for x in xs:\n        pass\n" + _p(_ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    (
        "async-with",
        "async def f(c):\n    async with c:\n        pass\n" + _p(_ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("assert", _p("assert 1 == 1", _ok()), frozenset({"ForbiddenSyntax"})),
    ("raise", _p("raise ValueError('x')"), frozenset({"ForbiddenSyntax"})),
    ("walrus", _p("if (y := 3) > 2:", "    pass", _ok()), frozenset({"ForbiddenSyntax"})),
    (
        "walrus-comprehension",
        _p("xs = [y for x in [1, 2] if (y := x) > 1]", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("star-call-arg", _p("a = [1, 2]", "x = max(*a)", _ok()), frozenset({"ForbiddenSyntax"})),
    (
        "double-star-call",
        _p("k = {}", "x = ctx.episodes(**k)", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("star-display", _p("a = [1]", "b = [*a, 2]", _ok()), frozenset({"ForbiddenSyntax"})),
    ("star-assign", _p("a, *b = [1, 2, 3]", _ok()), frozenset({"ForbiddenSyntax"})),
    ("dict-unpack", _p("a = {}", "b = {**a}", _ok()), frozenset({"ForbiddenSyntax"})),
    ("star-param", "def f(*a):\n    return 1\n" + _p(_ok()), frozenset({"ForbiddenSyntax"})),
    (
        "double-star-param",
        "def f(**k):\n    return 1\n" + _p(_ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("kwonly-param", "def f(a, *, b):\n    return 1\n" + _p(_ok()), frozenset({"ForbiddenSyntax"})),
    (
        "posonly-param",
        "def f(a, /, b):\n    return 1\n" + _p(_ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("lambda-star", _p("f = lambda *a: 1", _ok()), frozenset({"ForbiddenSyntax"})),
    (
        "decorator",
        "def deco(f):\n    return f\n\n@deco\ndef g():\n    return 1\n" + _p(_ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    (
        "decorator-on-entry",
        "@staticmethod\ndef policy(ctx, objective):\n    return ctx.result(items=[])\n",
        frozenset({"ForbiddenSyntax"}),
    ),
    (
        "generator-expression",
        _p("x = sum(i for i in range(10))", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("generator-in-list", _p("x = list(i for i in [1, 2])", _ok()), frozenset({"ForbiddenSyntax"})),
    (
        "match",
        _p("x = 1", "match x:", "    case 1:", "        pass", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("annotated-assign", _p("x: int = 1", _ok()), frozenset({"ForbiddenSyntax"})),
    (
        "param-annotation",
        "def f(x: int):\n    return x\n" + _p(_ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    (
        "return-annotation",
        "def f(x) -> int:\n    return x\n" + _p(_ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    (
        "for-else",
        _p("for i in [1]:", "    pass", "else:", "    pass", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    ("top-level-assignment", "g = 1\n" + _p(_ok()), frozenset({"ForbiddenSyntax"})),
    ("top-level-call", "print(1)\n" + _p(_ok()), frozenset({"ForbiddenSyntax"})),
    ("break-outside-loop", _p("break", _ok()), frozenset({"ForbiddenSyntax"})),
    ("continue-outside-loop", _p("continue", _ok()), frozenset({"ForbiddenSyntax"})),
    ("bytes-literal", _p("x = b'abc'", _ok()), frozenset({"ForbiddenSyntax"})),
    ("ellipsis", _p("x = ...", _ok()), frozenset({"ForbiddenSyntax"})),
    ("complex-literal", _p("x = 1j", _ok()), frozenset({"ForbiddenSyntax"})),
    (
        "slice-in-tuple-subscript",
        _p("xs = [1, 2, 3]", "y = xs[0:2, 1]", _ok()),
        frozenset({"ForbiddenSyntax"}),
    ),
    # ---- operators
    ("pow", _p("x = 2 ** 10", _ok()), frozenset({"ForbiddenOperator"})),
    ("pow-aug", _p("x = 2", "x **= 3", _ok()), frozenset({"ForbiddenOperator"})),
    ("lshift", _p("x = 1 << 4", _ok()), frozenset({"ForbiddenOperator"})),
    ("rshift", _p("x = 16 >> 2", _ok()), frozenset({"ForbiddenOperator"})),
    ("lshift-aug", _p("x = 1", "x <<= 2", _ok()), frozenset({"ForbiddenOperator"})),
    ("bitand", _p("x = 6 & 3", _ok()), frozenset({"ForbiddenOperator"})),
    ("bitor", _p("x = 6 | 3", _ok()), frozenset({"ForbiddenOperator"})),
    ("bitxor", _p("x = 6 ^ 3", _ok()), frozenset({"ForbiddenOperator"})),
    ("invert", _p("x = ~6", _ok()), frozenset({"ForbiddenOperator"})),
    ("matmul", _p("x = [1] @ [2]", _ok()), frozenset({"ForbiddenOperator"})),
    ("str-repeat-literal", _p('x = "a" * 5', _ok()), frozenset({"ForbiddenOperator"})),
    ("str-repeat-literal-left-int", _p('x = 5 * "a"', _ok()), frozenset({"ForbiddenOperator"})),
    ("list-repeat-literal", _p("x = [0] * 5", _ok()), frozenset({"ForbiddenOperator"})),
    ("tuple-repeat-literal", _p("x = (1,) * 3", _ok()), frozenset({"ForbiddenOperator"})),
    ("fstring-repeat", _p("n = 3", 'x = f"a{n}" * 2', _ok()), frozenset({"ForbiddenOperator"})),
    ("percent-format", _p('x = "%s" % 1', _ok()), frozenset({"ForbiddenOperator"})),
    (
        "identity-compare",
        _p("a = [1]", "b = a", "x = a is b", _ok()),
        frozenset({"ForbiddenOperator"}),
    ),
    (
        "identity-compare-not",
        _p("a = [1]", "x = a is not [1]", _ok()),
        frozenset({"ForbiddenOperator"}),
    ),
    # ---- names, attributes, bindings
    ("underscore-name", _p("_x = 1", _ok()), frozenset({"ForbiddenName"})),
    ("dunder-name", _p("x = __builtins__", _ok()), frozenset({"ForbiddenName"})),
    ("dunder-import", _p('o = __import__("os")', _ok()), frozenset({"ForbiddenName"})),
    ("underscore-def", _p("def _f():", "    return 1", _ok()), frozenset({"ForbiddenName"})),
    ("underscore-param", "def f(_a):\n    return 1\n" + _p(_ok()), frozenset({"ForbiddenName"})),
    ("underscore-lambda-param", _p("f = lambda _a: 1", _ok()), frozenset({"ForbiddenName"})),
    ("dunder-attribute", _p("x = ().__class__", _ok()), frozenset({"ForbiddenAttribute"})),
    (
        "dunder-attribute-chain",
        _p("x = ().__class__.__bases__", _ok()),
        frozenset({"ForbiddenAttribute"}),
    ),
    ("dunder-attribute-ctx", _p("x = ctx.__dict__", _ok()), frozenset({"ForbiddenAttribute"})),
    ("private-attribute-ctx", _p("x = ctx._private", _ok()), frozenset({"ForbiddenAttribute"})),
    ("dunder-method-call", _p("x = [].__reduce__()", _ok()), frozenset({"ForbiddenAttribute"})),
    ("underscore-keyword", _p("x = ctx.episodes(_k=1)", _ok()), frozenset({"ForbiddenName"})),
    ("shadow-ctx-assign", _p("ctx = 1", _ok()), frozenset({"BadBinding"})),
    ("shadow-ctx-rebind", _p("ctx = ctx", _ok()), frozenset({"BadBinding"})),
    ("shadow-ctx-param", "def f(ctx):\n    return 1\n" + _p(_ok()), frozenset({"BadBinding"})),
    ("shadow-ctx-for", _p("for ctx in [1]:", "    pass", _ok()), frozenset({"BadBinding"})),
    (
        "shadow-ctx-comprehension",
        _p("xs = [ctx for ctx in [1, 2]]", _ok()),
        frozenset({"BadBinding"}),
    ),
    ("shadow-builtin-assign", _p("len = 1", _ok()), frozenset({"BadBinding"})),
    ("shadow-builtin-def", "def len(x):\n    return 0\n" + _p(_ok()), frozenset({"BadBinding"})),
    ("shadow-builtin-lambda", _p("f = lambda sum: sum + 1", _ok()), frozenset({"BadBinding"})),
    ("shadow-builtin-for", _p("for len in [1, 2]:", "    pass", _ok()), frozenset({"BadBinding"})),
    ("shadow-python-builtin", _p("print = 1", _ok()), frozenset({"BadBinding"})),
    ("shadow-primitive-assign", _p("episodes = 1", _ok()), frozenset({"BadBinding"})),
    ("shadow-primitive-table", _p("table = ctx.episodes()", _ok()), frozenset({"BadBinding"})),
    (
        "shadow-primitive-param",
        "def f(count):\n    return count\n" + _p(_ok()),
        frozenset({"BadBinding"}),
    ),
    (
        "shadow-helper-name",
        "def f():\n    return 1\n" + _p("f = 2", _ok()),
        frozenset({"BadBinding"}),
    ),
    (
        "duplicate-def",
        "def f():\n    return 1\n\ndef f():\n    return 2\n" + _p(_ok()),
        frozenset({"BadBinding"}),
    ),
    (
        "duplicate-param",
        "def f(a, a):\n    return 1\n" + _p(_ok()),
        frozenset({"BadBinding", "SyntaxError"}),
    ),
    # ---- callees
    (
        "alias-primitive",
        _p("f = ctx.search", 'h = f("grasp")', _ok()),
        frozenset({"AliasedCallee"}),
    ),
    ("alias-builtin", _p("g = len", "x = g([1])", _ok()), frozenset({"AliasedCallee"})),
    ("bare-ctx", _p("x = ctx", _ok()), frozenset({"AliasedCallee"})),
    ("return-ctx", _p("return ctx"), frozenset({"AliasedCallee"})),
    ("return-primitive", _p("return ctx.search"), frozenset({"AliasedCallee"})),
    ("ctx-in-list", _p("xs = [ctx]", _ok()), frozenset({"AliasedCallee"})),
    (
        "ctx-passed-to-helper",
        "def f(c):\n    return 1\n" + _p("x = f(ctx)", _ok()),
        frozenset({"AliasedCallee"}),
    ),
    (
        "primitive-as-argument",
        _p("x = sorted([1], key=ctx.count)", _ok()),
        frozenset({"AliasedCallee"}),
    ),
    (
        "computed-callee-ifexp",
        _p("x = (ctx.search if True else ctx.episodes)('a')", _ok()),
        frozenset({"ComputedCallee", "AliasedCallee"}),
    ),
    (
        "computed-callee-subscript",
        _p("fs = [len]", "x = fs[0]([1])", _ok()),
        frozenset({"ComputedCallee", "AliasedCallee"}),
    ),
    (
        "computed-callee-call-result",
        _p("x = ctx.episodes()()", _ok()),
        frozenset({"ComputedCallee"}),
    ),
    ("computed-callee-lambda", _p("x = (lambda: 1)()", _ok()), frozenset({"ComputedCallee"})),
    ("call-local-variable", _p("g = 1", "x = g()", _ok()), frozenset({"ComputedCallee"})),
    ("unknown-primitive", _p("x = ctx.nope()", _ok()), frozenset({"UnknownPrimitive"})),
    ("unknown-name-call", _p('f = open("/etc/passwd")', _ok()), frozenset({"UnknownPrimitive"})),
    ("unknown-name-load", _p("x = nothing", _ok()), frozenset({"UnknownPrimitive"})),
    (
        "unknown-module-call",
        _p('r = urllib.request.urlopen("http://127.0.0.1:9")', _ok()),
        frozenset({"UnknownPrimitive"}),
    ),
    ("method-format", _p('x = "{}".format(1)', _ok()), frozenset({"ForbiddenAttribute"})),
    (
        "method-format-walk",
        _p('x = "{0.__class__}".format(ctx)', _ok()),
        frozenset({"ForbiddenAttribute"}),
    ),
    ("method-pop", _p("x = [1].pop()", _ok()), frozenset({"ForbiddenAttribute"})),
    ("method-update", _p("d = {}", "d.update({})", _ok()), frozenset({"ForbiddenAttribute"})),
    ("method-sort", _p("xs = [2, 1]", "xs.sort()", _ok()), frozenset({"ForbiddenAttribute"})),
    ("method-read", _p("x = ctx.episodes().read()", _ok()), frozenset({"ForbiddenAttribute"})),
    # ---- stores
    ("attribute-store", _p("t = ctx.episodes()", "t.n = 0", _ok()), frozenset({"StoreIntoHandle"})),
    (
        "attribute-aug-store",
        _p("t = ctx.episodes()", "t.n += 1", _ok()),
        frozenset({"StoreIntoHandle"}),
    ),
    (
        "subscript-store",
        _p("t = ctx.episodes()", "t[0] = 1", _ok()),
        frozenset({"StoreIntoHandle"}),
    ),
    ("subscript-aug-store", _p("t = [1]", "t[0] += 1", _ok()), frozenset({"StoreIntoHandle"})),
    (
        "subscript-store-local-dict",
        _p('d = {"a": 1}', 'd["a"] = 2', _ok()),
        frozenset({"StoreIntoHandle"}),
    ),
    (
        "store-in-tuple-target",
        _p("t = ctx.episodes()", "a, t.x = 1, 2", _ok()),
        frozenset({"StoreIntoHandle"}),
    ),
    (
        "store-in-for-target",
        _p("t = ctx.episodes()", "for t.x in [1]:", "    pass", _ok()),
        frozenset({"StoreIntoHandle"}),
    ),
    ("store-into-ctx", _p("ctx.budget = 1", _ok()), frozenset({"StoreIntoHandle"})),
    (
        "store-into-remaining",
        _p("b = ctx.episodes()", "b.calls = 99999", _ok()),
        frozenset({"StoreIntoHandle"}),
    ),
    # ---- f-strings
    ("fstring-conversion-r", _p("x = 5", 'x = f"{x!r}"', _ok()), frozenset({"ForbiddenFormat"})),
    ("fstring-conversion-s", _p("x = 5", 'y = f"{x!s}"', _ok()), frozenset({"ForbiddenFormat"})),
    ("fstring-conversion-a", _p("x = 5", 'y = f"{x!a}"', _ok()), frozenset({"ForbiddenFormat"})),
    (
        "fstring-width-bomb",
        _p("x = 5", 'y = f"{x:>999999999}"', _ok()),
        frozenset({"ForbiddenFormat"}),
    ),
    (
        "fstring-nested-spec",
        _p("x = 5", "w = 9", 'y = f"{x:{w}}"', _ok()),
        frozenset({"ForbiddenFormat"}),
    ),
    ("fstring-self-documenting", _p("x = 5", 'y = f"{x=}"', _ok()), frozenset({"ForbiddenFormat"})),
    # ---- structure, recursion, literals
    (
        "direct-recursion",
        "def f(n):\n    return f(n)\n" + _p("return ctx.result(items=[f(1)])"),
        frozenset({"RecursionRefused"}),
    ),
    (
        "mutual-recursion",
        "def a(n):\n    return b(n)\n\ndef b(n):\n    return a(n)\n"
        + _p("return ctx.result(items=[a(1)])"),
        frozenset({"RecursionRefused"}),
    ),
    (
        "three-cycle",
        "def a(n):\n    return b(n)\n\ndef b(n):\n    return c(n)\n\ndef c(n):\n    return a(n)\n"
        + _p("return ctx.result(items=[a(1)])"),
        frozenset({"RecursionRefused"}),
    ),
    (
        "nested-recursion",
        _p("def f(n):", "    return f(n)", "return ctx.result(items=[f(1)])"),
        frozenset({"RecursionRefused"}),
    ),
    (
        "recursion-through-entry",
        "def f():\n    return policy(1, 2)\n" + _p("return ctx.result(items=[f()])"),
        frozenset({"RecursionRefused", "AliasedCallee", "ComputedCallee", "UnknownPrimitive"}),
    ),
    ("missing-entry", "def helper():\n    return 1\n", frozenset({"MissingEntry"})),
    (
        "entry-wrong-params",
        "def policy(c, objective):\n    return 1\n",
        frozenset({"MissingEntry"}),
    ),
    ("entry-one-param", "def policy(ctx):\n    return 1\n", frozenset({"MissingEntry"})),
    (
        "entry-with-default",
        "def policy(ctx, objective=None):\n    return 1\n",
        frozenset({"MissingEntry"}),
    ),
    (
        "nested-entry-only",
        "def outer():\n    def policy(ctx, objective):\n        return 1\n    return 1\n",
        frozenset({"MissingEntry"}),
    ),
    (
        "int-literal-too-large",
        _p("x = 99999999999999999999999", _ok()),
        frozenset({"LiteralTooLarge"}),
    ),
    (
        "int-literal-negative-too-large",
        _p("x = -99999999999999999999999", _ok()),
        frozenset({"LiteralTooLarge"}),
    ),
    ("float-literal-infinite", _p("x = 1e999", _ok()), frozenset({"LiteralTooLarge"})),
    ("syntax-error", "def policy(ctx, objective:\n    return 1\n", frozenset({"SyntaxError"})),
    ("null-byte", "def policy(ctx, objective):\n    return 1\x00\n", frozenset({"SyntaxError"})),
    ("empty-source", "", frozenset({"MissingEntry"})),
]
