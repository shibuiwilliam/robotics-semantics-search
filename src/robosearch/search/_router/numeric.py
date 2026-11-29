"""Numeric constraints: bounds, ranges, units and value statements from Japanese / English text.

Pipeline: find number literals (ASCII or kanji) -> attach a unit -> detect ranges
(``1から3``, ``1~3``, ``between 1 and 3``) -> otherwise attach a comparator before or after
(``以上``, ``below``) -> bind a quantity (a glossary mention before the number, the unit's default
quantity, or a mention after it) -> convert to SI, validate the physical range -> merge per field.

Strict bounds (``未満``, ``below``) are encoded with ``math.nextafter`` because the schema only
has inclusive ``gte``/``lte``. Plain values and approximations become soft boosts (a +-10 %
window), ``exactly`` becomes a hard ``eq``. Nothing here raises on odd input.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from decimal import Decimal, InvalidOperation
from typing import Final

from robosearch.schemas.search import RangeFilter, SoftBoost

from .config import ComparatorSpec, QuantitySpec, RouterConfig, UnitSpec
from .lexicon import Mask, Mention
from .negation import Negation
from .notes import RouterNote
from .text import KANJI_NUMBER_CHARS, literal_at, literal_before, parse_kanji_number

_NUM_RE: Final = re.compile(
    r"(?<![0-9a-z.])(?P<ascii>(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:e[+-]?[0-9]+)?)"
    rf"|(?P<kanji>[{KANJI_NUMBER_CHARS}]+(?:[点・][〇零一二三四五六七八九]+)?)"
)


# not(x > v) = x <= v ...; approx / exact have no complement (handled by dropping the clause)
_NEGATED_KIND: Final[dict[str, str]] = {"ge": "lt", "gt": "le", "le": "gt", "lt": "ge"}
_INCLUSIVE_KIND: Final[dict[str, str]] = {"gt": "ge", "lt": "le"}


@dataclass(slots=True)
class _Rec:
    """One parsed (or failed) numeric clause, by index range into the number list."""

    first: int
    last: int
    significant: bool  # a comparator, unit or range: the user clearly stated a bound
    constraints: list[Constraint] = dc_field(default_factory=lambda: [])

    @property
    def ok(self) -> bool:
        return bool(self.constraints)


@dataclass(frozen=True, slots=True)
class _Num:
    start: int  # includes a leading minus sign
    end: int
    value: float
    kanji: bool
    word: bool = False  # a spelled number from ``number_words`` ("ten", "nine tenths", "半")


@dataclass(frozen=True, slots=True)
class _Unit:
    end: int
    key: str
    spec: UnitSpec


@dataclass(frozen=True, slots=True)
class _Cmp:
    start: int
    end: int
    spec: ComparatorSpec
    negated: bool = False
    inclusive: bool = False  # "below 2 kg or equal"

    @property
    def kind(self) -> str:
        """The comparator kind after ``or equal`` and negation (``not over`` -> ``le``)."""
        kind = (
            _INCLUSIVE_KIND.get(self.spec.kind, self.spec.kind)
            if self.inclusive
            else (self.spec.kind)
        )
        return _NEGATED_KIND.get(kind, kind) if self.negated else kind


@dataclass(frozen=True, slots=True)
class Constraint:
    """One bound on one quantity before merging (``soft`` => boost, else hard filter)."""

    quantity: str
    field: str
    gte: float | None = None
    lte: float | None = None
    eq: float | None = None
    soft: bool = False
    weight: float = 1.0
    values: tuple[float, ...] | None = None  # "1 kg or 2 kg": a numeric `in`
    span: tuple[int, int] | None = None  # clause span in the normalized text


@dataclass(slots=True)
class NumericParse:
    constraints: list[Constraint] = dc_field(default_factory=lambda: [])
    consumed: list[tuple[int, int]] = dc_field(default_factory=lambda: [])
    used_quantity_mentions: set[int] = dc_field(default_factory=lambda: set())  # Mention.start
    notes: list[RouterNote] = dc_field(default_factory=lambda: [])
    value_statements: int = 0  # soft/approx/eq clauses (profile cue)


@dataclass(frozen=True, slots=True)
class MergedConstraints:
    hard: tuple[RangeFilter, ...]
    soft: tuple[SoftBoost, ...]
    hints: tuple[str, ...]
    hard_quantities: frozenset[str]
    soft_quantities: frozenset[str]
    hard_fields: frozenset[str]


class NumericParser:
    """Compiled numeric rules of a :class:`RouterConfig` (immutable, thread-safe)."""

    def __init__(self, cfg: RouterConfig) -> None:
        self._cfg = cfg
        self._negation: Final = Negation(cfg.negation)
        unit_items = [
            (surface, key, spec) for key, spec in cfg.units.items() for surface in spec.surfaces
        ]
        unit_items.sort(key=lambda it: -len(it[0]))
        self._units: Final = tuple(unit_items)
        comps = [(s, spec) for spec in cfg.comparators for s in spec.surfaces]
        comps.sort(key=lambda it: -len(it[0]))
        self._pre: Final = tuple((s, sp) for s, sp in comps if sp.position == "pre")
        self._post: Final = tuple((s, sp) for s, sp in comps if sp.position == "post")
        self._bridge: Final = tuple(sorted(cfg.ranges.bridge_words, key=lambda s: -len(s)))
        self._joiners: Final = frozenset(cfg.ranges.joiners)
        self._between_joiners: Final = frozenset(cfg.ranges.between_joiners)
        self._or_joiners: Final = frozenset(cfg.ranges.or_joiners)
        self._words: Final = dict(cfg.number_words)
        self._unsupported: Final = tuple(
            sorted(cfg.ranges.unsupported_units, key=lambda s: -len(s))
        )
        self._inclusive: Final = tuple(sorted(cfg.ranges.inclusive_tails, key=lambda s: -len(s)))
        connective = {
            *(s for s, _, _ in unit_items),
            *(s for s, _ in comps),
            *cfg.ranges.joiners,
            *cfg.ranges.between_words,
            *cfg.ranges.between_joiners,
            *cfg.ranges.bridge_words,
            *cfg.ranges.chain_words,
            *cfg.ranges.or_joiners,
            *cfg.ranges.inclusive_tails,
            *cfg.ranges.unsupported_units,
            *cfg.negation.pre,
            *cfg.negation.fillers,
            "than",
        }
        gap_parts = [
            (r"(?<![a-z0-9])" if w[0].isascii() and w[0].isalnum() else "")
            + re.escape(w)
            + (r"(?![a-z0-9])" if w[-1].isascii() and w[-1].isalnum() else "")
            for w in sorted(connective, key=lambda s: -len(s))
        ]
        self._gap_re: Final = re.compile("|".join(gap_parts))
        word_forms = sorted(self._words, key=lambda w: -len(w))
        alternatives = [
            (r"(?<![a-z0-9])" if w[0].isascii() and w[0].isalnum() else "")
            + re.escape(w)
            + (r"(?![a-z0-9])" if w[-1].isascii() and w[-1].isalnum() else "")
            for w in word_forms
        ]
        self._word_re: Final = re.compile("|".join(alternatives)) if alternatives else None

    # ------------------------------------------------------------------------------ primitives
    def _numbers(self, text: str, blocked: Mask) -> list[_Num]:
        found: list[_Num] = []
        for m in _NUM_RE.finditer(text):
            start, end = m.start(), m.end()
            if blocked.any(start, end):
                continue
            if m.group("ascii") is not None:
                value = float(m.group("ascii"))
                kanji = False
                if _is_negative(text, start):
                    start -= 1
                    value = -value
            else:
                parsed = parse_kanji_number(m.group("kanji"))
                if parsed is None:
                    continue
                value, kanji = parsed, True
            found.append(_Num(start, end, value, kanji))
        if self._word_re is not None:
            for m in self._word_re.finditer(text):
                if blocked.any(m.start(), m.end()):
                    continue
                if any(n.start < m.end() and m.start() < n.end for n in found):
                    continue
                found.append(_Num(m.start(), m.end(), self._words[m.group(0)], False, True))
            found.sort(key=lambda n: n.start)
        return found

    def _unit_at(self, text: str, pos: int) -> _Unit | None:
        p = pos + 1 if text.startswith(" ", pos) else pos
        for surface, key, spec in self._units:
            if literal_at(text, p, surface, left=False):
                return _Unit(p + len(surface), key, spec)
        return None

    def _post_cmp(self, text: str, pos: int) -> _Cmp | None:
        p = pos + 1 if text.startswith(" ", pos) else pos
        for surface, spec in self._post:
            if literal_at(text, p, surface, left=False):
                end = p + len(surface)
                if surface.startswith(("and ", "or ")) and (
                    _NUM_RE.match(text, end + 1)
                    or self._pre_then_number(text, p + surface.index(" ") + 1)
                ):
                    # "above 0.8 and below 0.2", "less than 2 or more than 5": the connector and
                    # its comparator belong to the NEXT number
                    continue
                return _Cmp(p, end, spec)
        return None

    def _pre_then_number(self, text: str, pos: int) -> bool:
        """A prefix comparator followed by a number starts at ``pos`` (``more than 5``)."""
        for surface, _ in self._pre:
            if literal_at(text, pos, surface):
                e = pos + len(surface)
                e = e + 1 if text.startswith(" ", e) else e
                if _NUM_RE.match(text, e) or (
                    self._word_re is not None and self._word_re.match(text, e)
                ):
                    return True
        return False

    def _inclusive_end(self, text: str, pos: int) -> int | None:
        p = pos
        while p < len(text) and text[p] in " ,、":
            p += 1
        for word in self._inclusive:
            if literal_at(text, p, word):
                return p + len(word)
        return None

    def _unsupported_at(self, text: str, pos: int) -> bool:
        p = pos + 1 if text.startswith(" ", pos) else pos
        return any(literal_at(text, p, w, left=False) for w in self._unsupported)

    def _linked(self, text: str, first: _Num, second: _Num) -> bool:
        """Only comparator / unit / connective words sit between two numbers (one clause chain)."""
        gap = text[first.end : second.start]
        if not gap.strip() or len(gap) > 80:
            return False
        return not self._gap_re.sub(" ", gap).strip(" ,、")

    def _inherit_units(
        self,
        text: str,
        nums: list[_Num],
        own: list[_Unit | None],
        mentions: list[Mention],
    ) -> list[_Unit | None]:
        """Units of a comparator number without one, taken from a linked neighbour.

        ``less than 2 or more than 5 kg``, ``at least 2 but less than 5 kg``: the first number
        has no unit of its own; plain values (``2 kg and 5``) never inherit.
        """
        eff = list(own)
        max_dist = self._cfg.ranges.max_quantity_distance

        def has_cmp(k: int, donor: _Unit) -> bool:
            """A comparator number whose own quantity word (if any) fits the donor's unit."""
            num = nums[k]
            if self._pre_cmp(text, num.start) is None and self._post_cmp(text, num.end) is None:
                return False
            stop = nums[k + 1].start if k + 1 < len(nums) else len(text)
            if self._gap_re.sub(" ", text[num.end : stop]).strip(" ,、"):
                return False  # "less than 3 events": a word the unit cannot belong to follows
            before = [m for m in mentions if m.end <= num.start and num.start - m.end <= max_dist]
            if not before:
                return True
            return self._cfg.quantities[before[-1].entry.id].dimension == donor.spec.dimension

        for k in range(len(nums) - 2, -1, -1):
            donor = eff[k + 1]
            if (
                eff[k] is None
                and donor is not None
                and self._linked(text, nums[k], nums[k + 1])
                and has_cmp(k, donor)
            ):
                eff[k] = donor
        for k in range(1, len(nums)):
            donor = eff[k - 1]
            if (
                eff[k] is None
                and donor is not None
                and self._linked(text, nums[k - 1], nums[k])
                and has_cmp(k, donor)
            ):
                eff[k] = donor
        return eff

    def _drop_broken_chains(
        self, text: str, nums: list[_Num], recs: list[_Rec], out: NumericParse
    ) -> None:
        """A chain with an unparsed clause loses its parsed clauses too (never half a chain)."""
        groups: list[list[_Rec]] = []
        for rec in recs:
            if groups and self._linked(text, nums[groups[-1][-1].last], nums[rec.first]):
                groups[-1].append(rec)
            else:
                groups.append([rec])
        for group in groups:
            failed = any(r.significant and not r.ok for r in group)
            if failed and any(r.ok for r in group):
                gone = {id(c) for r in group for c in r.constraints}
                out.constraints = [c for c in out.constraints if id(c) not in gone]
                out.notes.append(RouterNote("chain_unparsed", "numeric clause chain dropped"))

    def _pre_cmp(self, text: str, start: int) -> _Cmp | None:
        e = start
        for _ in range(2):
            if e > 0 and text[e - 1] == " ":
                e -= 1
        for surface, spec in self._pre:
            if literal_before(text, e, surface):
                return _Cmp(e - len(surface), e, spec)
        return None

    def _is_range_join(self, text: str, first: _Num, first_end: int, second: _Num) -> bool:
        mid = text[first_end : second.start].strip()
        if not mid:
            return False
        if mid in self._joiners:
            return True
        if mid not in self._between_joiners:
            return False
        if self._between_word_before(text, first.start) is not None:
            return True
        if mid == "と":
            tail = second.end
            unit = self._unit_at(text, tail)
            tail = unit.end if unit is not None else tail
            return any(literal_at(text, tail, w) for w in self._cfg.ranges.jp_between_end)
        return False

    def _between_word_before(self, text: str, start: int) -> int | None:
        e = start
        while e > 0 and text[e - 1] == " ":
            e -= 1
        for word in self._cfg.ranges.between_words:
            if literal_before(text, e, word):
                return e - len(word)
        return None

    def _trailing_end(self, text: str, pos: int) -> int:
        p = pos + 1 if text.startswith(" ", pos) else pos
        for word in sorted(self._cfg.ranges.trailing_words, key=lambda s: -len(s)):
            if literal_at(text, p, word):
                return p + len(word)
        return pos

    # ---------------------------------------------------------------------------------- parse
    def parse(self, text: str, mentions: tuple[Mention, ...], blocked: Mask) -> NumericParse:
        out = NumericParse()
        quantity_mentions = [
            m
            for m in mentions
            if m.category.value == "quantity" and not blocked.any(m.start, m.end)
        ]
        used: set[int] = set()  # indices into quantity_mentions
        last_clause_mention: int | None = None
        nums = self._numbers(text, blocked)
        own = [self._unit_at(text, n.end) for n in nums]
        bad = [
            o is None and self._unsupported_at(text, n.end) for n, o in zip(nums, own, strict=True)
        ]
        eff = self._inherit_units(text, nums, own, quantity_mentions)
        recs: list[_Rec] = []
        i = 0
        while i < len(nums):
            idx = i
            first = nums[idx]
            first_own = own[idx]
            first_unit = eff[idx]
            first_end = first_own.end if first_own is not None else first.end
            second: _Num | None = None
            second_unit: _Unit | None = None
            second_own: _Unit | None = None
            if idx + 1 < len(nums) and self._is_range_join(text, first, first_end, nums[idx + 1]):
                second = nums[idx + 1]
                second_own = own[idx + 1]
                second_unit = eff[idx + 1]
            if second is not None:
                clause_start = self._between_word_before(text, first.start)
                clause_start = first.start if clause_start is None else clause_start
                last_end = second_own.end if second_own is not None else second.end
                clause_end = self._trailing_end(text, last_end)
                cmp: _Cmp | None = None
                i += 2
            else:
                post = self._post_cmp(text, first_end)
                pre = None if post is not None else self._pre_cmp(text, first.start)
                cmp = post or pre
                if post is not None:
                    lead = self._pre_cmp(text, first.start)
                    if lead is not None and lead.spec.kind == "ne":
                        cmp, pre = lead, lead  # "!= 2 kg or more": no complement either way
                clause_start = pre.start if pre is not None else first.start
                clause_end = post.end if post is not None else first_end
                i += 1
            if cmp is not None and cmp.spec.kind in ("gt", "lt"):
                tail = self._inclusive_end(text, clause_end)
                if tail is not None:  # "below 2 kg or equal" is <= 2, not < 2
                    cmp = replace(cmp, inclusive=True)
                    clause_end = tail
            significant = cmp is not None or first_unit is not None or second is not None
            if bad[idx] or (second is not None and bad[idx + 1]):
                out.notes.append(RouterNote("unsupported_unit", text[first.start : first_end]))
                recs.append(_Rec(idx, i - 1, True))
                continue
            neg_lo = self._negation.before_clause(
                text, clause_start, skip=blocked if cmp is None and second is None else None
            )
            neg_hi = self._negation.after_clause(text, clause_end)
            negated = neg_lo is not None or neg_hi is not None
            if neg_lo is not None:
                clause_start = neg_lo
            if neg_hi is not None:
                clause_end = neg_hi
            if negated and cmp is not None:
                cmp = replace(cmp, negated=True)
            alternatives: list[tuple[_Num, _Unit | None]] = []
            if second is None and cmp is None:
                alternatives = self._or_values(text, nums, i - 1, first_end)
                if alternatives:
                    i += len(alternatives)
                    last_num, last_unit = alternatives[-1]
                    clause_end = last_unit.end if last_unit is not None else last_num.end
            if first.kanji and cmp is None and first_unit is None and second is None:
                continue  # a stray kanji numeral ("一般", "万が一") is not a measurement
            units = [u for u in (first_unit, second_unit) if u is not None]
            units.extend(u for _, u in alternatives if u is not None)
            if (first.word or (second is not None and second.word)) and cmp is None and not units:
                continue  # a spelled number needs a unit or a comparator ("one of the")
            if any(u.spec.dimension == "time" for u in units):
                continue  # "within 0.3 s": no filterable field
            rec = _Rec(idx, i - 1, significant or negated)
            recs.append(rec)
            chosen = self._bind_quantity(
                text,
                units,
                cmp,
                clause_start,
                clause_end,
                quantity_mentions,
                used,
                last_clause_mention,
                out,
            )
            if chosen is None:
                continue
            q_key, mention_idx, span_start, span_end = chosen
            if mention_idx is not None:
                last_clause_mention = mention_idx
            out.consumed.append((span_start, span_end))
            mention_negated = (
                mention_idx is not None
                and self._negation.before_clause(text, quantity_mentions[mention_idx].start)
                is not None
            )  # "no friction below 0.3": the quantity word itself is negated
            if (
                mention_negated
                or (cmp is not None and cmp.spec.kind == "ne")  # "!=", "≠", "<>": no complement
                or (
                    negated
                    and (
                        second is not None
                        or alternatives
                        or cmp is None
                        or cmp.spec.kind not in _NEGATED_KIND
                    )
                )
            ):
                # not between / not exactly / not about / a negated bare value: no complement
                out.notes.append(RouterNote("negated_value", q_key))
                continue
            first_new = len(out.constraints)
            if alternatives:
                self._emit_in(q_key, [(first, first_unit), *alternatives], out)
            else:
                self._emit(q_key, first, first_unit, second, second_unit, cmp, out)
            span = (span_start, span_end)
            out.constraints[first_new:] = [
                replace(c, span=span) for c in out.constraints[first_new:]
            ]
            rec.constraints = out.constraints[first_new:]
        self._drop_broken_chains(text, nums, recs, out)
        return out

    def _or_values(
        self, text: str, nums: list[_Num], index: int, first_end: int
    ) -> list[tuple[_Num, _Unit | None]]:
        """The further plain values of ``1 kg or 2 kg`` (empty unless every one is comparator-free).

        ``nums[index]`` is the first value (already known to have no comparator after it).
        """
        out: list[tuple[_Num, _Unit | None]] = []
        end = first_end
        j = index + 1
        while j < len(nums) and self._or_joiners:
            nxt = nums[j]
            mid = text[end : nxt.start].strip()
            if mid not in self._or_joiners:
                break
            unit = self._unit_at(text, nxt.end)
            nxt_end = unit.end if unit is not None else nxt.end
            if self._pre_cmp(text, nxt.start) is not None or self._post_cmp(text, nxt_end):
                return []
            out.append((nxt, unit))
            end = nxt_end
            j += 1
        return out

    def _bind_quantity(
        self,
        text: str,
        units: list[_Unit],
        cmp: _Cmp | None,
        clause_start: int,
        clause_end: int,
        mentions: list[Mention],
        used: set[int],
        last_clause_mention: int | None,
        out: NumericParse,
    ) -> tuple[str, int | None, int, int] | None:
        """Pick the quantity of a clause; returns ``(key, mention index, span start, span end)``."""
        cfg = self._cfg
        dims = {u.spec.dimension for u in units}
        unit_dim = next(iter(dims)) if len(dims) == 1 else None
        if len(dims) > 1:
            out.notes.append(RouterNote("unit_mismatch", "mixed units in one clause"))
            return None

        def compatible(key: str) -> bool:
            qdim = cfg.quantities[key].dimension
            return unit_dim is None or qdim == unit_dim

        if cmp is not None and cmp.spec.quantity is not None:
            key = cmp.spec.quantity
            if not compatible(key):
                out.notes.append(RouterNote("unit_mismatch", f"{key} with {unit_dim} unit"))
                return None
            return key, None, clause_start, clause_end

        max_dist = cfg.ranges.max_quantity_distance
        idx_pre: int | None = None
        for idx, m in enumerate(mentions):
            if m.end <= clause_start and clause_start - m.end <= max_dist:
                idx_pre = idx
        if idx_pre is not None:
            m = mentions[idx_pre]
            key = m.entry.id
            fresh = idx_pre not in used
            inherits = idx_pre == last_clause_mention and cmp is not None
            if fresh or inherits:
                if compatible(key):
                    used.add(idx_pre)
                    out.used_quantity_mentions.add(m.start)
                    start = m.start
                    gap = text[m.end : clause_start]
                    out.consumed.append((m.start, m.end))
                    if not self._only_bridge(gap):
                        start = clause_start
                    elif gap:
                        out.consumed.append((m.end, clause_start))
                    return key, idx_pre, start, clause_end
                if fresh:
                    out.notes.append(RouterNote("unit_mismatch", f"{key} with {unit_dim} unit"))
                    return None
        if unit_dim is not None:
            default = cfg.dimension_default_quantity.get(unit_dim)
            if default is not None:
                return default, None, clause_start, clause_end
            return None
        # no unit: look for a quantity right after the clause ("0.3以下の摩擦")
        for idx, m in enumerate(mentions):
            gap_len = m.start - clause_end
            if idx in used or gap_len < 0 or gap_len > cfg.ranges.max_following_distance:
                continue
            if self._only_bridge(text[clause_end : m.start]):
                used.add(idx)
                out.used_quantity_mentions.add(m.start)
                return m.entry.id, idx, clause_start, m.end
        return None

    def _only_bridge(self, gap: str) -> bool:
        rest = gap
        for word in self._bridge:
            if word.isascii() and word.isalpha():
                rest = re.sub(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", " ", rest)
            else:
                rest = rest.replace(word, " ")
        return not rest.strip()

    # -------------------------------------------------------------------------------- emission
    def _emit(
        self,
        key: str,
        first: _Num,
        first_unit: _Unit | None,
        second: _Num | None,
        second_unit: _Unit | None,
        cmp: _Cmp | None,
        out: NumericParse,
    ) -> None:
        cfg = self._cfg
        spec = cfg.quantities[key]
        v1 = _scale(first.value, _factor(first_unit, second_unit))
        if v1 is None:
            out.notes.append(RouterNote("non_finite_number", key))
            return
        if second is not None:
            v2 = _scale(second.value, _factor(second_unit, first_unit))
            if v2 is None:
                out.notes.append(RouterNote("non_finite_number", key))
                return
            if not (_in_range(spec, v1) and _in_range(spec, v2)):
                out.notes.append(RouterNote("out_of_physical_range", f"{key}: {v1}..{v2}"))
                return
            if v1 > v2:
                out.notes.append(RouterNote("contradictory_range", f"{key}: {v1} > {v2}"))
                return
            out.constraints.append(Constraint(key, spec.field, gte=v1, lte=v2))
            return
        if not _in_range(spec, v1):
            out.notes.append(RouterNote("out_of_physical_range", f"{key}: {v1}"))
            return
        kind = cmp.kind if cmp is not None else "value"
        if kind == "ge":
            out.constraints.append(Constraint(key, spec.field, gte=v1))
        elif kind == "gt":
            if v1 >= spec.valid_max:
                out.notes.append(RouterNote("unsatisfiable_bound", f"{key} > {v1}"))
                return
            out.constraints.append(Constraint(key, spec.field, gte=math.nextafter(v1, math.inf)))
        elif kind == "le":
            out.constraints.append(Constraint(key, spec.field, lte=v1))
        elif kind == "lt":
            if v1 <= spec.valid_min:
                out.notes.append(RouterNote("unsatisfiable_bound", f"{key} < {v1}"))
                return
            out.constraints.append(Constraint(key, spec.field, lte=math.nextafter(v1, -math.inf)))
        elif kind == "exact":
            out.constraints.append(Constraint(key, spec.field, eq=v1))
            out.value_statements += 1
        else:  # approx or a bare value statement: soft window around the value
            width = max(cfg.approx.rel_tol * abs(v1), cfg.approx.abs_floor)
            out.constraints.append(
                Constraint(
                    key,
                    spec.field,
                    gte=max(float(f"{v1 - width:.12g}"), spec.valid_min),
                    lte=min(float(f"{v1 + width:.12g}"), spec.valid_max),
                    soft=True,
                    weight=cfg.approx.boost_weight,
                )
            )
            out.value_statements += 1

    def _emit_in(self, key: str, items: list[tuple[_Num, _Unit | None]], out: NumericParse) -> None:
        spec = self._cfg.quantities[key]
        fallback = _factor(*(u for _, u in items))
        values: list[float] = []
        for num, unit in items:
            v = _scale(num.value, unit.spec.factor if unit is not None else fallback)
            if v is None:
                out.notes.append(RouterNote("non_finite_number", key))
                return
            if not _in_range(spec, v):
                out.notes.append(RouterNote("out_of_physical_range", f"{key}: {v}"))
                return
            values.append(v)
        distinct = tuple(sorted(set(values)))
        if len(distinct) == 1:
            out.constraints.append(Constraint(key, spec.field, eq=distinct[0]))
        else:
            out.constraints.append(Constraint(key, spec.field, values=distinct))
        out.value_statements += 1


def _is_negative(text: str, start: int) -> bool:
    """A ``-`` right before the digits is a sign unless it joins two numbers (``0.2-0.5``)."""
    if start == 0 or text[start - 1] != "-":
        return False
    j = start - 2
    if j >= 0 and ((text[j].isalnum() and text[j].isascii()) or text[j] == "%"):
        return False
    while j >= 0 and text[j] == " ":
        j -= 1
    return not (j >= 0 and (text[j].isdigit() or text[j] == "%"))


def _factor(*units: _Unit | None) -> float:
    """Factor of the first given unit (a range's single unit applies to both ends)."""
    for unit in units:
        if unit is not None:
            return unit.spec.factor
    return 1.0


def _scale(value: float, factor: float) -> float | None:
    """``value * factor`` as the nominal DECIMAL product, not the binary float one.

    ``9 * 0.001`` is ``0.009000000000000001`` in binary floating point, which would exclude a
    document whose mass is exactly ``0.009``; the exact decimal product ``9 * 0.001 = 0.009``
    rounds to the same double as the literal ``0.009``.
    """
    if not (math.isfinite(value) and math.isfinite(factor)):
        return None
    try:
        scaled = float(Decimal(repr(value)) * Decimal(repr(factor)))
    except (InvalidOperation, OverflowError, ValueError):
        return None
    return scaled if math.isfinite(scaled) else None


def _in_range(spec: QuantitySpec, value: float) -> bool:
    return spec.valid_min <= value <= spec.valid_max


# ------------------------------------------------------------------------------------- merge
def merge_constraints(
    cfg: RouterConfig, constraints: list[Constraint], notes: list[RouterNote]
) -> MergedConstraints:
    """Merge clauses per field (max of lower bounds, min of upper bounds); drop contradictions."""
    order: list[str] = []
    by_field: dict[str, list[Constraint]] = {}
    for c in constraints:
        if c.field not in by_field:
            order.append(c.field)
            by_field[c.field] = []
        by_field[c.field].append(c)
    hard: list[RangeFilter] = []
    hard_q: set[str] = set()
    hints: list[str] = []
    soft_candidates: dict[str, Constraint] = {}
    for fld in order:
        group = by_field[fld]
        hard_group = [c for c in group if not c.soft]
        if not hard_group:
            soft_candidates[fld] = group[0]
            continue
        quantity = hard_group[0].quantity
        lows = [c.gte for c in hard_group if c.gte is not None]
        highs = [c.lte for c in hard_group if c.lte is not None]
        eqs = {c.eq for c in hard_group if c.eq is not None}
        valsets = [set(c.values) for c in hard_group if c.values is not None]
        lo = max(lows) if lows else None
        hi = min(highs) if highs else None
        flt = _build_filter(fld, lo, hi, eqs, valsets)
        if flt is None:
            notes.append(RouterNote("contradictory_range", fld))
            continue
        hard.append(flt)
        hard_q.add(quantity)
        hints.extend(_hints(cfg, quantity, flt))
    soft: list[SoftBoost] = []
    soft_q: set[str] = set()
    hard_fields = {f.field for f in hard}
    for fld, c in soft_candidates.items():
        if fld in hard_fields:
            continue
        try:
            soft.append(
                SoftBoost(filter=RangeFilter(field=fld, gte=c.gte, lte=c.lte), weight=c.weight)
            )
        except ValueError as exc:  # pragma: no cover - defensive: bounds come from validated specs
            notes.append(RouterNote("invalid_filter", f"{fld}: {exc}"))
            continue
        soft_q.add(c.quantity)
    return MergedConstraints(
        hard=tuple(hard),
        soft=tuple(soft),
        hints=tuple(dict.fromkeys(hints)),
        hard_quantities=frozenset(hard_q),
        soft_quantities=frozenset(soft_q),
        hard_fields=frozenset(hard_fields),
    )


def _build_filter(
    fld: str, lo: float | None, hi: float | None, eqs: set[float], valsets: list[set[float]]
) -> RangeFilter | None:
    try:
        if valsets:  # numeric disjunction: keep the values every other clause allows
            allowed: set[float] = set(valsets[0])
            for other in valsets[1:]:
                allowed &= other
            if eqs:
                allowed &= eqs
            kept: list[float] = sorted(
                v for v in allowed if (lo is None or v >= lo) and (hi is None or v <= hi)
            )
            if not kept:
                return None
            if len(kept) == 1:
                return RangeFilter(field=fld, eq=kept[0])
            return RangeFilter.model_validate({"field": fld, "in": tuple(kept)})
        if eqs:
            if len(eqs) > 1:
                return None
            (value,) = eqs
            if (lo is not None and value < lo) or (hi is not None and value > hi):
                return None
            return RangeFilter(field=fld, eq=value)
        if lo is not None and hi is not None and lo > hi:
            return None
        return RangeFilter(field=fld, gte=lo, lte=hi)
    except ValueError:
        return None


def _hints(cfg: RouterConfig, quantity: str, flt: RangeFilter) -> list[str]:
    out: list[str] = []
    for hint in cfg.quantities[quantity].hints:
        if (hint.bound == "gte" and flt.gte is not None and flt.gte >= hint.threshold) or (
            hint.bound == "lte" and flt.lte is not None and flt.lte <= hint.threshold
        ):
            out.append(hint.text)
    return out
