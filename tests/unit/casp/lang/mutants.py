"""Hand-written mutants of the PolicyPy validator and interpreter (P8-L1, P8-L2).

Each mutant replaces ONE exact snippet of one module and must be killed (at least one test of
``tests/unit/casp/lang`` fails). ``mutation_runner.py`` applies them to a temporary copy of the
package; ``test_mutants.py`` checks that every snippet still occurs exactly once, so a mutant
cannot silently rot when the source changes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    module: str
    old: str
    new: str
    what: str


MUTANTS: tuple[Mutant, ...] = (
    # ------------------------------------------------------------------ validator visitor
    Mutant(
        "V01",
        "validator.py",
        "            ast.Pass: self._nothing,\n",
        "            ast.Pass: self._nothing,\n            ast.While: self._nothing,\n",
        "accept `while`",
    ),
    Mutant(
        "V02",
        "validator.py",
        '            self.add(\n                "StoreIntoHandle",\n                node,\n                "subscript stores are not allowed",',  # noqa: E501
        '            (lambda *a, **k: None)(\n                "StoreIntoHandle",\n                node,\n                "subscript stores are not allowed",',  # noqa: E501
        "remove the subscript-store check",
    ),
    Mutant(
        "V03",
        "validator.py",
        '            self.add(\n                "StoreIntoHandle",\n                node,\n                "attribute stores are not allowed",',  # noqa: E501
        '            (lambda *a, **k: None)(\n                "StoreIntoHandle",\n                node,\n                "attribute stores are not allowed",',  # noqa: E501
        "remove the attribute-store check",
    ),
    Mutant(
        "V04",
        "validator.py",
        "    if size > limits.max_source_bytes:  # BEFORE ast.parse",
        "    if False:  # BEFORE ast.parse",
        "skip the byte cap before ast.parse",
    ),
    Mutant(
        "V05",
        "validator.py",
        '        if name.startswith("_"):\n            self.add("ForbiddenName", node, f"name {name!r} starts with an underscore")\n        elif name == CTX_NAME:',  # noqa: E501
        '        if False:\n            self.add("ForbiddenName", node, f"name {name!r} starts with an underscore")\n        elif name == CTX_NAME:',  # noqa: E501
        "accept names starting with an underscore on load",
    ),
    Mutant(
        "V06",
        "tables.py",
        "    ast.Mod,\n)\nALLOWED_UNARYOPS",
        "    ast.Mod,\n    ast.Pow,\n)\nALLOWED_UNARYOPS",
        "allow `**`",
    ),
    Mutant(
        "V07",
        "validator.py",
        "        if name in self.reserved:\n",
        "        if False:\n",
        "drop the shadowing check (ctx, builtins, primitives, helpers)",
    ),
    Mutant(
        "V08",
        "validator.py",
        '            if isinstance(node.ctx, ast.Load) and not node.attr.startswith("_"):',
        "            if False:",
        "allow aliasing `ctx.<primitive>`",
    ),
    Mutant(
        "V09",
        "validator.py",
        "    for cycle in _find_cycles(walker.records):",
        "    for cycle in []:",
        "no recursion detection",
    ),
    Mutant(
        "V10",
        "validator.py",
        "        if node.conversion != -1:",
        "        if False:",
        "allow f-string conversions (!r !s !a =)",
    ),
    Mutant(
        "V11",
        "validator.py",
        "        if node.format_spec is not None:",
        "        if False:",
        "allow f-string format specs (width bombs)",
    ),
    Mutant(
        "V12",
        "validator.py",
        "            handler = self.dispatch.get(type(item.node))",
        "            handler = self.dispatch.get(type(item.node), self._nothing)",
        "allow unknown node types (no default deny)",
    ),
    Mutant(
        "V13",
        "validator.py",
        "            if item.depth > self.limits.max_depth:",
        "            if False:",
        "no depth cap",
    ),
    Mutant(
        "V14",
        "validator.py",
        "            ast.ListComp: self._comprehension,\n",
        "            ast.ListComp: self._comprehension,\n            ast.GeneratorExp: self._comprehension,\n",  # noqa: E501
        "accept generator expressions",
    ),
    Mutant(
        "V15",
        "validator.py",
        "                elif func.attr not in ALLOWED_METHOD_NAMES:",
        "                elif False:",
        "allow any method name (str.format ...)",
    ),
    Mutant(
        "V16",
        "validator.py",
        '        elif scope.has(name):\n            self.add(\n                "ComputedCallee",',
        '        elif False:\n            self.add(\n                "ComputedCallee",',
        "allow calling a variable",
    ),
    Mutant(
        "V17",
        "validator.py",
        "        if node.decorator_list:",
        "        if False:",
        "allow decorators",
    ),
    Mutant(
        "V18",
        "validator.py",
        "        if not item.in_loop:",
        "        if False:",
        "allow break/continue outside a loop",
    ),
    Mutant(
        "V19",
        "validator.py",
        "        if entry and (params != ENTRY_PARAMS or node.args.defaults):",
        "        if False:",
        "do not check the entry signature",
    ),
    Mutant(
        "V20",
        "validator.py",
        "            if abs(value) > MAX_LITERAL_INT:",
        "            if False:",
        "accept huge integer literals",
    ),
    Mutant(
        "V21",
        "validator.py",
        "        elif isinstance(op, ast.Mult) and (",
        "        elif False and (",
        "allow sequence repetition on literals",
    ),
    Mutant(
        "V22",
        "validator.py",
        "            elif isinstance(op, (ast.Is, ast.IsNot)) and not (",
        "            elif False and not (",
        "allow identity comparison of arbitrary values",
    ),
    # ------------------------------------------------------------------ interpreter metering
    Mutant(
        "I01",
        "interpreter.py",
        "            if value > self.int_cap or value < -self.int_cap:",
        "            if False:",
        "skip the |int| cap on arithmetic results",
    ),
    Mutant(
        "I02",
        "interpreter.py",
        "        elif type(value) is float and not math.isfinite(value):",
        "        elif False:",
        "skip the finite-float check",
    ),
    Mutant(
        "I03",
        "interpreter.py",
        "        if count > self.limits.max_range_len:",
        "        if False:",
        "unbounded range()",
    ),
    Mutant(
        "I04",
        "interpreter.py",
        "        self.steps += count\n",
        "        self.steps += 0\n",
        "builtins are not charged by element count",
    ),
    Mutant(
        "I05",
        "interpreter.py",
        "    def ev(self, node: ast.expr, env: _Env) -> object:\n        self.steps += 1\n",
        "    def ev(self, node: ast.expr, env: _Env) -> object:\n        self.steps += 0\n",
        "expression nodes are not counted as steps",
    ),
    Mutant(
        "I06",
        "interpreter.py",
        "        self.check_deadline()  # before every primitive call",
        "        pass",
        "no deadline check before a primitive call",
    ),
    Mutant(
        "I07",
        "interpreter.py",
        "        self.check_deadline()  # a late result is discarded",
        "        pass",
        "no deadline check after a primitive returns",
    ),
    Mutant(
        "I08",
        "interpreter.py",
        "            self.check_len(len(xs) + 1)\n",
        "            pass\n",
        "list.append is not capped",
    ),
    Mutant(
        "I09",
        "interpreter.py",
        "        if len(sequence) * count > cap:",
        "        if False:",
        "sequence repetition is not capped",
    ),
    Mutant(
        "I10",
        "interpreter.py",
        "        if kind is list or kind is tuple or kind is dict or kind is set:\n            if nest >= self.limits.max_nesting:",  # noqa: E501
        "        if False:\n            if nest >= self.limits.max_nesting:",
        "containers are not copied on store or on read",
    ),
    Mutant(
        "I11",
        "interpreter.py",
        "            if attr not in names:",
        "            if False:",
        "attribute allow-list ignores the names",
    ),
    Mutant(
        "I12",
        "interpreter.py",
        "        if allowed is None or name not in allowed:",
        "        if allowed is None:",
        "method table ignores the names",
    ),
    Mutant(
        "I13",
        "interpreter.py",
        "        if n <= 1:\n",
        "        if True:\n",
        "sets are iterated unsorted",
    ),
    Mutant(
        "I14",
        "interpreter.py",
        "        if self.call_depth > self.limits.max_call_depth:",
        "        if False:",
        "no call-depth cap",
    ),
    Mutant(
        "I15",
        "interpreter.py",
        "            if not (self.singleton(left) or self.singleton(right)):",
        "            if False:",
        "identity comparison allowed at run time",
    ),
    Mutant(
        "I16",
        "interpreter.py",
        "        return self.own(result, foreign=True)\n\n    # ----",
        "        return result\n\n    # ----",
        "primitive results are neither validated nor copied",
    ),
    Mutant(
        "I17",
        "interpreter.py",
        "        out_args = [self.own(a, foreign=True, internal=False) for a in args]",
        "        out_args = args",
        "primitive arguments are not copied or checked",
    ),
    Mutant(
        "I18",
        "interpreter.py",
        '                scrub_text(exc.message or "the primitive refused the call", 300),',
        '                exc.message or "the primitive refused the call",',
        "primitive error text is not scrubbed",
    ),
    Mutant(
        "I19",
        "interpreter.py",
        '            if len(text.lstrip("+-")) > 24:',
        "            if False:",
        "int() of a long digit string is not refused",
    ),
    Mutant(
        "I20",
        "interpreter.py",
        '        attr = node.attr\n        if attr.startswith("_"):\n            raise self.error("ForbiddenAttribute", f"attribute {attr!r} starts with an underscore")\n        base = node.value',  # noqa: E501
        "        attr = node.attr\n        base = node.value",
        "underscore attributes reach the attribute reader",
    ),
)
