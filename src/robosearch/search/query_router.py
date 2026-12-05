"""Rule-based query router (L4, CLAUDE.md 3.2 step 1; task P2-12).

``route(text)`` turns a Japanese / English query into a :class:`ParsedSearchPlan` using rules
only: numeric bounds / ranges / units, enumerations (robot, task type, control mode, failure
mode, outcome), object words with MJCF entities (shapes and environment parts -> exact
``mjcf_entities`` filters appended after all other filters; ADR-0021 D-11), event phrases with
order and proximity, a lexical remainder expanded through the JA -> EN glossary
(``configs/search/glossary_ja_en.yaml``, Japanese tokenized with sudachipy), the query vectors
the plan needs, and the ranking profile. The router never embeds anything and
never calls a model: ``vector_queries`` carry ``embed_text`` for the orchestrator to embed.

Guarantees: the output always validates against ``ParsedSearchPlan``; invalid, empty,
over-long, control-character or injection-like input gets the SAFE DEFAULT plan (lexical +
text vector, no filters); the function never raises; contradictory or physically impossible
numbers are dropped and recorded in :class:`RouterDiagnostics` (the schema has no notes field).
It is deterministic and uses no network and no global RNG. Rule configuration lives in
``configs/search/router.yaml``.

``fallback`` (optional, used by the later LLM task P2-13) is called only when the rules found no
structure (no filter, boost or event query) in a non-trivial query; an invalid or failing
fallback is ignored and the rule plan is kept.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from typing import Final

from robosearch.schemas.channels import QueryVectorKey
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.ltr import RankingProfile
from robosearch.schemas.search import (
    EventQuery,
    ParsedSearchPlan,
    RangeFilter,
    SoftBoost,
    VectorQuery,
    Waveform,
)

from ._router.config import (
    Glossary,
    GlossaryCategory,
    QualifierSpec,
    RouterConfig,
    load_glossary,
    load_router_config,
)
from ._router.embed_text import compose_embed_text
from ._router.events import EventLike, EventRules
from ._router.lexical import ResidueTokenizer
from ._router.lexicon import Lexicon, Mask, Mention
from ._router.negation import Negation
from ._router.notes import RouterNote
from ._router.numeric import Constraint, NumericParser, merge_constraints
from ._router.prep import TextPrep
from ._router.profile import ProfileSignals, choose_profile
from ._router.text import normalize_text

__all__ = [
    "Fallback",
    "QueryRouter",
    "RouterDiagnostics",
    "RouterNote",
    "default_router",
    "route",
    "route_with_diagnostics",
    "safe_default_plan",
]

Fallback = Callable[[str], ParsedSearchPlan | None]
"""Optional plan source for queries the rules cannot structure (P2-13 plugs an LLM in here)."""

_C = GlossaryCategory
_WORD_CHAR: Final = re.compile(r"\w")
_WS: Final = re.compile(r"\s+")
_ALLOWED_CONTROLS: Final = frozenset("\t\n\r")
_OUTCOME_FIELDS: Final = frozenset({"params.task_success", "params.failure_mode"})
# numeric quantity words are bound by the numeric parser, never negated as mentions
_NEGATION_EXEMPT: Final = frozenset({_C.quantity})
_ENUM_FIELD: Final[dict[GlossaryCategory, str]] = {
    _C.robot: "params.robot_model",
    _C.task: "params.task_type",
    _C.ctrl_mode: "params.ctrl_mode",
    _C.failure_mode: "params.failure_mode",
    _C.outcome: "params.task_success",
}
_OR_FILLER: Final = re.compile(r" (?:a|an|the)$")
_ENTITY_FIELD: Final = "mjcf_entities"  # list field (ADR-0021 D-8); object words filter it (D-11)


@dataclass(frozen=True, slots=True)
class _Orphan:
    """A mention whose filter was dropped; its English word stays in the lexical query."""

    start: int
    end: int
    en: str


@dataclass(frozen=True, slots=True)
class _OrItem:
    start: int
    end: int
    field: str
    numeric: bool
    mention: Mention | None = None
    constraint: Constraint | None = None


@dataclass(frozen=True, slots=True)
class RouterDiagnostics:
    """What the router decided besides the plan (never part of the schema)."""

    notes: tuple[RouterNote, ...] = ()
    safe_default: bool = False
    used_fallback: bool = False
    normalized_query: str = ""
    profile_scores: dict[str, float] = field(default_factory=lambda: {})

    def codes(self) -> tuple[str, ...]:
        return tuple(n.code for n in self.notes)


@dataclass(slots=True)
class _Enums:
    robots: list[str] = field(default_factory=lambda: [])
    tasks: list[str] = field(default_factory=lambda: [])
    ctrl_modes: list[str] = field(default_factory=lambda: [])
    failure_modes: list[str] = field(default_factory=lambda: [])
    outcomes: list[bool] = field(default_factory=lambda: [])
    # entity filter group -> entity names in mention order (one mjcf_entities filter per group)
    entities: dict[str, list[str]] = field(default_factory=lambda: {})
    wrist: bool = False
    third: bool = False
    visual: bool = False


def _strip_text(raw: str, limit: int) -> str:
    """Control and format characters removed, whitespace collapsed, truncated to ``limit``."""
    chars: list[str] = []
    for ch in raw[: limit * 4]:
        category = unicodedata.category(ch)
        if category == "Cf":
            continue
        chars.append(" " if category in ("Cc", "Cs", "Zl", "Zp") or ch in _ALLOWED_CONTROLS else ch)
    return _WS.sub(" ", "".join(chars)).strip()[:limit]


class QueryRouter:
    """Compiled router: build once (loads two YAML files, scans no models), call many times.

    Thread-safe: all state is immutable after construction (sudachi access is serialized).
    """

    def __init__(
        self,
        config: RouterConfig | None = None,
        glossary: Glossary | None = None,
        *,
        fallback: Fallback | None = None,
    ) -> None:
        self._cfg: Final = config if config is not None else load_router_config()
        self._glossary: Final = glossary if glossary is not None else load_glossary()
        self._lexicon: Final = Lexicon(self._glossary)
        self._numeric: Final = NumericParser(self._cfg)
        self._events: Final = EventRules(self._cfg.events)
        self._negation: Final = Negation(self._cfg.negation)
        self._residue: Final = ResidueTokenizer(self._cfg.lexical)
        self._reject: Final = tuple(re.compile(p) for p in self._cfg.reject_patterns)
        self._prep: Final = TextPrep(self._cfg, self._glossary)
        self._event_en: Final = {
            entry.id: entry.en for entry in self._glossary.categories[GlossaryCategory.event]
        }
        self._promotions: Final = {(p.category, p.id): p.token for p in self._cfg.events.promotions}
        self._lexical_categories: Final = frozenset(self._cfg.lexical.categories)
        self._or_joiners: Final = frozenset(self._cfg.ranges.or_joiners)
        self._fallback = fallback

    @property
    def config(self) -> RouterConfig:
        return self._cfg

    @property
    def glossary(self) -> Glossary:
        return self._glossary

    def with_fallback(self, fallback: Fallback | None) -> QueryRouter:
        """A router sharing all compiled rules but using ``fallback`` (cheap: no recompilation)."""
        clone = copy.copy(self)
        clone._fallback = fallback
        return clone

    # ------------------------------------------------------------------------------ public API
    def route(self, text: str, *, waveform: Waveform | None = None) -> ParsedSearchPlan:
        """The plan for ``text`` (see :meth:`route_with_diagnostics`)."""
        return self.route_with_diagnostics(text, waveform=waveform)[0]

    def route_with_diagnostics(
        self, text: str, *, waveform: Waveform | None = None
    ) -> tuple[ParsedSearchPlan, RouterDiagnostics]:
        """Route ``text``; ``waveform`` (optional 50 Hz canonical rows) is attached unchanged.

        Never raises: any internal failure yields the safe default plan and an
        ``internal_error`` note.
        """
        try:
            return self._route(text, waveform)
        except Exception as exc:  # the router must never take a request down
            notes = (RouterNote("internal_error", type(exc).__name__),)
            plan = self._finalize(safe_plan(self._cfg, text), waveform, [])
            return plan, RouterDiagnostics(notes=notes, safe_default=True)

    # ------------------------------------------------------------------------------- internals
    def _finalize(
        self, plan: ParsedSearchPlan, waveform: Waveform | None, notes: list[RouterNote]
    ) -> ParsedSearchPlan:
        if waveform is None:
            return plan
        try:
            data = plan.model_dump(mode="python")
            data["ts_query_waveform"] = waveform
            if plan.ranking_profile is self._cfg.default_profile:
                data["ranking_profile"] = RankingProfile.sensor_anomaly_debug
            return ParsedSearchPlan.model_validate(data)
        except ValueError:
            notes.append(RouterNote("invalid_waveform", "waveform dropped"))
            return plan

    def _route(
        self, raw: str, waveform: Waveform | None
    ) -> tuple[ParsedSearchPlan, RouterDiagnostics]:
        cfg = self._cfg
        notes: list[RouterNote] = []
        verdict = self._screen(raw, notes)
        if verdict is not None:
            plan = self._finalize(verdict, waveform, notes)
            return plan, RouterDiagnostics(notes=tuple(notes), safe_default=True)
        text = self._prep.apply(normalize_text(_strip_text(raw, cfg.limits.max_chars)), notes)
        plan, scores, residue_count = self._rules(raw, text, notes)
        used_fallback = False
        if plan is None or not _has_structure(plan):
            fb = self._try_fallback(text, residue_count, notes)
            if fb is not None:
                plan, used_fallback = fb, True
        safe = False
        if plan is None:
            plan = safe_plan(cfg, raw)
            notes.append(RouterNote("nothing_extracted"))
            safe = True
        plan = self._finalize(plan, waveform, notes)
        diag = RouterDiagnostics(
            notes=tuple(notes),
            safe_default=safe,
            used_fallback=used_fallback,
            normalized_query=text,
            profile_scores={p.value: s for p, s in scores.items()},
        )
        return plan, diag

    def _screen(self, raw: str, notes: list[RouterNote]) -> ParsedSearchPlan | None:
        """None if ``raw`` may be parsed, else the plan to return instead."""
        cfg = self._cfg
        if len(raw) > cfg.limits.max_chars:
            notes.append(RouterNote("too_long", str(len(raw))))
            return safe_plan(cfg, raw)
        if any(unicodedata.category(c) in ("Cc", "Cs") and c not in _ALLOWED_CONTROLS for c in raw):
            notes.append(RouterNote("control_chars"))
            return safe_plan(cfg, raw)
        stripped = _strip_text(raw, cfg.limits.max_chars)
        normalized = normalize_text(stripped)
        if not normalized or _WORD_CHAR.search(normalized) is None:
            notes.append(RouterNote("empty_query"))
            return ParsedSearchPlan(ranking_profile=cfg.default_profile)
        if any(p.search(normalized) for p in self._reject):
            notes.append(RouterNote("injection_like"))
            return safe_plan(cfg, raw)
        return None

    def _try_fallback(
        self, text: str, residue_count: int, notes: list[RouterNote]
    ) -> ParsedSearchPlan | None:
        limits = self._cfg.limits
        if self._fallback is None:
            return None
        if (
            len(text) < limits.fallback_min_chars
            or residue_count < limits.fallback_min_residue_tokens
        ):
            return None
        try:
            candidate = self._fallback(text)
        except Exception as exc:  # a failing fallback must not break routing
            notes.append(RouterNote("fallback_failed", type(exc).__name__))
            return None
        if candidate is None:
            return None
        if not isinstance(candidate, ParsedSearchPlan):  # pyright: ignore[reportUnnecessaryIsInstance]
            notes.append(RouterNote("fallback_invalid", type(candidate).__name__))
            return None
        notes.append(RouterNote("fallback_used"))
        return candidate

    # ---------------------------------------------------------------------------------- rules
    def _rules(
        self, raw: str, text: str, notes: list[RouterNote]
    ) -> tuple[ParsedSearchPlan | None, dict[RankingProfile, float], int]:
        cfg = self._cfg
        mentions = self._lexicon.scan(text)
        blocked = Mask(len(text))
        consumed = Mask(len(text))
        gap_hit = self._events.explicit_gap(text)
        explicit_gap: int | None = None
        if gap_hit is not None:
            explicit_gap = gap_hit[0]
            blocked.set(*gap_hit[1])
            consumed.set(*gap_hit[1])
        for m in mentions:
            if m.category not in (_C.quantity, _C.qualifier):
                blocked.set(m.start, m.end)

        numeric = self._numeric.parse(text, mentions, blocked)
        notes.extend(numeric.notes)
        for span in numeric.consumed:
            consumed.set(*span)
        live = [m for m in mentions if not consumed.any(m.start, m.end)]

        # negation: outcome words flip; every other mention is dropped (the schema has no
        # negated filter, so "not franka" / "slip-free" must never become the positive one)
        active: list[Mention] = []
        flipped: set[int] = set()
        scoped = [m for m in live if m.category not in _NEGATION_EXEMPT]
        negated = self._negation.scope(text, scoped)
        for m in live:
            span = negated.get(m.start)
            if span is not None:
                consumed.set(*span)
                if m.category is _C.outcome and self._negated_head_noun(text, m, scoped, negated):
                    # "no slip failures": the negation covers the failure kind, so the head
                    # noun "failures" is dropped too (flipping it would filter task_success)
                    notes.append(RouterNote("negated_mention", f"outcome:{m.entry.id}"))
                    continue
                if m.category is _C.outcome:
                    flipped.add(m.start)
                    active.append(m)
                else:
                    notes.append(RouterNote("negated_mention", f"{m.category.value}:{m.entry.id}"))
                continue
            active.append(m)

        # "A or B" across different fields cannot be a conjunction of hard filters
        constraints = list(numeric.constraints)
        active, constraints, orphans = self._split_disjunctions(
            text, active, constraints, notes, flipped
        )
        for orphan in orphans:
            consumed.set(orphan.start, orphan.end)

        # events
        event_likes: list[EventLike] = []
        link = cfg.events.failure_events
        for idx, m in enumerate(active):
            if m.category is _C.event:
                like, span = self._events.refine(
                    text, EventLike(idx, m, PhysicsEventType(m.entry.id), False)
                )
                if span is not None:
                    consumed.set(*span)
                event_likes.append(like)
            elif m.category is _C.failure_mode and m.entry.id in link:
                event_likes.append(EventLike(idx, m, link[m.entry.id], True))
            else:
                promoted = self._promotions.get((m.category.value, m.entry.id))
                if promoted is not None:
                    event_likes.append(EventLike(idx, m, promoted, False, True))
        ev = self._events.build(text, event_likes, explicit_gap)
        notes.extend(ev.notes)
        for span in ev.consumed:
            consumed.set(*span)
        in_chain = {e.index for e in ev.chain}
        # a failure word whose event is already in an event sequence adds no failure_mode filter
        # (the sequence states it; hard-set convention C3b)
        chain_tokens = (
            {e.token for e in ev.chain} if len(ev.chain) >= 2 else set[PhysicsEventType]()
        )
        standalone_failures = [
            m
            for i, m in enumerate(active)
            if m.category is _C.failure_mode
            and i not in in_chain
            and link.get(m.entry.id) not in chain_tokens
        ]
        event_query: EventQuery | None = ev.query
        token_en: dict[PhysicsEventType, str] = {
            e.token: self._event_en.get(e.token.value, e.mention.entry.en)
            if e.promoted
            else e.mention.entry.en
            for e in event_likes
        }
        if event_query is None:
            derived = {link[m.entry.id] for m in standalone_failures if m.entry.id in link}
            if len(derived) == 1:
                (token,) = derived
                event_query = EventQuery(
                    tokens=(token,), max_gap=cfg.events.single_gap, ordered=True
                )

        # enumerations, outcomes, viewpoints, qualifiers
        enums = _Enums()
        qualifiers: list[Mention] = []
        generic_terms: list[tuple[int, str]] = []
        for m in active:
            self._collect(m, enums, qualifiers, generic_terms, flipped)
        for m in standalone_failures:
            if m.entry.id not in enums.failure_modes:
                enums.failure_modes.append(m.entry.id)

        generic_terms.extend((o.start, o.en) for o in orphans)
        numeric_quantities = {c.quantity for c in constraints}
        for m in qualifiers:
            qspec = cfg.qualifiers[m.entry.id]
            if qspec.quantity in numeric_quantities:
                continue
            field_name = cfg.quantities[qspec.quantity].field
            notes.append(RouterNote("qualifier_band", _band_detail(m.entry.id, field_name, qspec)))
            constraints.append(
                Constraint(
                    qspec.quantity,
                    field_name,
                    gte=qspec.gte,
                    lte=qspec.lte,
                    soft=qspec.mode == "soft",
                    weight=qspec.weight,
                )
            )
        merged = merge_constraints(cfg, constraints, notes)
        boosts: list[SoftBoost] = list(merged.soft)
        if event_query is not None:
            for spec in cfg.events.boosts:
                if set(event_query.tokens) & set(spec.tokens) and spec.field not in {
                    b.filter.field for b in boosts
                } | set(merged.hard_fields):
                    boosts.append(
                        SoftBoost(
                            filter=RangeFilter(field=spec.field, gte=spec.gte), weight=spec.weight
                        )
                    )

        filters = list(merged.hard)
        self._enum_filters(enums, filters, notes)

        # lexical remainder ---------------------------------------------------------------
        for m in active:
            consumed.set(m.start, m.end)
        residue = self._residue.terms(text, list(consumed.free_segments()))
        lexical_terms, descriptive = self._lexical(
            active,
            standalone_failures,
            token_en,
            event_query,
            qualifiers,
            merged.hints,
            numeric.used_quantity_mentions,
            residue,
            generic_terms,
        )
        lexical_query = " ".join(lexical_terms[: cfg.limits.max_lexical_terms]) or None

        # profile -------------------------------------------------------------------------
        constrained_fields = frozenset(
            [f.field for f in filters] + [b.filter.field for b in boosts]
        )
        outcome_filters = any(
            f.field in ("params.task_success", "params.failure_mode") for f in filters
        )
        signals = ProfileSignals(
            text=text,
            event_tokens=event_query.tokens if event_query else (),
            ordered_chain_len=len(event_query.tokens) if event_query else 0,
            constrained_quantities=merged.hard_quantities | merged.soft_quantities,
            constrained_fields=constrained_fields,
            value_statements=numeric.value_statements,
            has_descriptive=bool(descriptive),
            has_failure=bool(standalone_failures or enums.outcomes),
            has_visual=enums.visual or enums.wrist or enums.third,
            has_non_param_filter=outcome_filters,
            has_param_structure=any(
                f.field.startswith("params.") and f.field not in _OUTCOME_FIELDS for f in filters
            )
            or any(b.filter.field.startswith("params.") for b in boosts),
        )
        profile, scores = choose_profile(cfg.profiles, cfg.default_profile, signals)

        # vectors -------------------------------------------------------------------------
        vectors: list[VectorQuery] = []
        clean = _strip_text(raw, cfg.limits.max_embed_chars)
        english = lexical_query or clean
        if descriptive or (profile is RankingProfile.scene_discovery and lexical_query):
            embed = compose_embed_text(
                clean, lexical_query, cfg.cjk_embed_text, limit=cfg.limits.max_embed_chars
            )
            vectors.append(VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text=embed))
        if enums.wrist or (enums.visual and not enums.third):
            vectors.append(VectorQuery(key=QueryVectorKey.text_to_video_wrist, embed_text=english))
        if enums.third or (enums.visual and not enums.wrist):
            vectors.append(VectorQuery(key=QueryVectorKey.text_to_video_third, embed_text=english))

        has_anything = bool(filters or boosts or event_query or lexical_query)
        if not has_anything:
            return None, scores, len(residue)
        plan = ParsedSearchPlan(
            hard_filters=tuple(filters),
            soft_boosts=tuple(boosts),
            lexical_query=lexical_query,
            event_query=event_query,
            vector_queries=tuple(vectors),
            ranking_profile=profile,
        )
        return plan, scores, len(residue)

    @staticmethod
    def _negated_head_noun(
        text: str,
        outcome: Mention,
        scoped: list[Mention],
        negated: dict[int, tuple[int, int]],
    ) -> bool:
        """The failure outcome directly follows a negated event / failure-kind mention."""
        if outcome.entry.id != "failure":
            return False
        before = [m for m in scoped if m.end <= outcome.start]
        if not before:
            return False
        prev = before[-1]
        return (
            prev.category in (_C.event, _C.failure_mode)
            and prev.start in negated
            and Negation.head_gap_ok(text[prev.end : outcome.start])
        )

    def _item_field(self, m: Mention) -> str | None:
        """The filter field a mention would constrain (None: it is not a filter source)."""
        if m.category is _C.qualifier:
            return self._cfg.quantities[self._cfg.qualifiers[m.entry.id].quantity].field
        if m.category is _C.task and not m.entry.filter:
            return None
        if m.category is _C.object:
            # one pseudo field per entity group: "box or cylinder" stays one `in`, while "box or
            # bin" (two different filters) is a disjunction the plan cannot express
            group = m.entry.entity_group
            return None if group is None else f"{_ENTITY_FIELD}:{group}"
        return _ENUM_FIELD.get(m.category)

    def _is_or(self, gap: str) -> bool:
        stripped = _OR_FILLER.sub("", gap.strip(" ,、"))
        return stripped in self._or_joiners

    def _split_disjunctions(
        self,
        text: str,
        active: list[Mention],
        constraints: list[Constraint],
        notes: list[RouterNote],
        flipped: set[int],
    ) -> tuple[list[Mention], list[Constraint], list[_Orphan]]:
        """Drop the filters of an ``A or B`` chain that spans different fields.

        ``franka or position control`` / ``ur5e or heavy`` / ``mass over 2 kg or friction below
        0.3`` would otherwise become BOTH hard filters (an AND). The same-field enumeration
        (``franka or ur5e``) stays an ``in``; two separate numeric bounds of one field joined by
        ``or`` are dropped too (merging them as an AND would be stricter than asked). Dropped
        mentions return as orphans (their English word stays in the lexical query).
        """
        items: list[_OrItem] = []
        for m in active:
            field_name = self._item_field(m)
            if field_name is not None and m.start not in flipped:
                items.append(
                    _OrItem(m.start, m.end, field_name, m.category is _C.qualifier, mention=m)
                )
        items.extend(
            _OrItem(c.span[0], c.span[1], c.field, True, constraint=c)
            for c in constraints
            if c.span is not None
        )
        if len(items) < 2:
            return active, constraints, []
        items.sort(key=lambda it: it.start)
        chains: list[list[_OrItem]] = [[items[0]]]
        for prev, nxt in pairwise(items):
            if self._is_or(text[prev.end : nxt.start]):
                chains[-1].append(nxt)
            else:
                chains.append([nxt])
        drop: list[_OrItem] = []
        for chain in chains:
            fields = {it.field for it in chain}
            numeric_pairs = sum(1 for it in chain if it.numeric)
            if len(fields) > 1 or (len(fields) == 1 and numeric_pairs > 1):
                notes.append(RouterNote("or_dropped", "|".join(sorted(fields))))
                drop.extend(chain)
        if not drop:
            return active, constraints, []
        gone_m = {it.mention.start for it in drop if it.mention is not None}
        gone_c = {id(it.constraint) for it in drop if it.constraint is not None}
        orphans = [
            _Orphan(it.mention.start, it.mention.end, it.mention.entry.en)
            for it in drop
            if it.mention is not None
        ]
        return (
            [m for m in active if m.start not in gone_m],
            [c for c in constraints if id(c) not in gone_c],
            orphans,
        )

    def _collect(
        self,
        m: Mention,
        enums: _Enums,
        qualifiers: list[Mention],
        generic_terms: list[tuple[int, str]],
        flipped: set[int],
    ) -> None:
        cat, ident = m.category, m.entry.id
        if cat is _C.robot:
            _add_unique(enums.robots, ident)
        elif cat is _C.task:
            if m.entry.filter:
                _add_unique(enums.tasks, ident)
            elif "task_generic" in self._lexical_categories:
                generic_terms.append((m.start, m.entry.en))
        elif cat is _C.ctrl_mode:
            _add_unique(enums.ctrl_modes, ident)
        elif cat is _C.outcome:
            success = ident == "success"
            enums.outcomes.append(success != (m.start in flipped))
        elif cat is _C.viewpoint:
            if ident == "wrist":
                enums.wrist = True
            else:
                enums.third = True
        elif cat is _C.visual_cue:
            enums.visual = True
        elif cat is _C.object:
            group = m.entry.entity_group
            if group is not None:
                names = enums.entities.setdefault(group, [])
                for name in m.entry.entities:
                    _add_unique(names, name)
        elif cat is _C.qualifier:
            qualifiers.append(m)

    def _enum_filters(
        self, enums: _Enums, filters: list[RangeFilter], notes: list[RouterNote]
    ) -> None:
        def add(field_name: str, values: list[str] | list[bool]) -> None:
            if not values:
                return
            try:
                payload: dict[str, object] = {"field": field_name}
                if len(values) == 1:
                    payload["eq"] = values[0]
                else:
                    payload["in"] = tuple(values)
                filters.append(RangeFilter.model_validate(payload))
            except ValueError as exc:
                notes.append(RouterNote("invalid_filter", f"{field_name}: {exc}"))

        add("params.robot_model", enums.robots)
        add("params.task_type", enums.tasks)
        add("params.ctrl_mode", enums.ctrl_modes)
        add("params.failure_mode", enums.failure_modes)
        outcome: list[bool] = []
        if enums.outcomes and len(set(enums.outcomes)) > 1:
            notes.append(RouterNote("contradictory_outcome", "success and failure both asked"))
        elif enums.outcomes:
            outcome = [enums.outcomes[0]]
        elif enums.failure_modes:
            outcome = [False]  # a failure mode implies an unsuccessful episode
        if outcome and outcome[0] and enums.failure_modes:
            notes.append(RouterNote("contradictory_outcome", "success with a failure mode"))
            filters[:] = [f for f in filters if f.field != "params.failure_mode"]
            outcome = []
        add("params.task_success", outcome)
        # object words (ADR-0021 D-11): shapes share one filter, each environment part has its own;
        # appended last so plans without them keep their exact filter order
        for names in enums.entities.values():
            add(_ENTITY_FIELD, names)

    def _lexical(
        self,
        active: list[Mention],
        standalone_failures: list[Mention],
        token_en: dict[PhysicsEventType, str],
        event_query: EventQuery | None,
        qualifiers: list[Mention],
        hints: tuple[str, ...],
        used_quantities: set[int],
        residue: list[tuple[int, str]],
        generic_terms: list[tuple[int, str]],
    ) -> tuple[list[str], list[str]]:
        """``(all terms, descriptive terms)``; groups: events, content, qualifiers, hints."""
        allowed = self._lexical_categories
        events_group: list[str] = []
        if event_query is not None:
            events_group.extend(token_en[t] for t in event_query.tokens if t in token_en)
        for m in active:
            if (m.category is _C.event and "event" in allowed) or (
                m.category is _C.failure_mode and "failure_mode" in allowed
            ):
                events_group.append(m.entry.en)
        content: list[tuple[int, str]] = list(generic_terms) + list(residue)
        for m in active:
            if (m.category in (_C.object, _C.descriptor) and m.category.value in allowed) or (
                m.category is _C.quantity
                and "quantity" in allowed
                and m.start not in used_quantities
            ):
                content.append((m.start, m.entry.en))
        content.sort(key=lambda it: it[0])
        descriptive = [term for _, term in content]
        qual_group = [m.entry.en for m in qualifiers if "qualifier" in allowed]
        base = [*events_group, *descriptive, *qual_group]
        merged = [*base, *hints] if base else base  # hints only decorate a descriptive query
        return list(dict.fromkeys(merged)), list(dict.fromkeys(descriptive))


def _add_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _band_detail(qualifier: str, field_name: str, spec: QualifierSpec) -> str:
    """``band:heavy=params.object_mass_kg>=0.65 (hard)``: why a qualitative word became a filter."""
    bounds = [f"{field_name}>={spec.gte:g}"] if spec.gte is not None else []
    if spec.lte is not None:
        bounds.append(f"{field_name}<={spec.lte:g}")
    return f"band:{qualifier}={' and '.join(bounds)} ({spec.mode})"


def _has_structure(plan: ParsedSearchPlan) -> bool:
    return bool(plan.hard_filters or plan.soft_boosts or plan.event_query is not None)


def safe_plan(cfg: RouterConfig, raw: str) -> ParsedSearchPlan:
    """Lexical + text-vector plan over the sanitized text; empty plan if there is no content."""
    clean = _strip_text(raw, cfg.limits.max_default_chars)
    if not clean or _WORD_CHAR.search(clean) is None:
        return ParsedSearchPlan(ranking_profile=cfg.default_profile)
    return ParsedSearchPlan(
        lexical_query=clean,
        vector_queries=(VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text=clean),),
        ranking_profile=cfg.default_profile,
    )


# ------------------------------------------------------------------------- module-level API
@lru_cache(maxsize=1)
def default_router() -> QueryRouter:
    """Process-wide router built from the repository's ``configs/search`` (cached)."""
    return QueryRouter()


def safe_default_plan(text: str) -> ParsedSearchPlan:
    """The safe default plan for ``text`` (lexical + vector, no filters)."""
    return safe_plan(default_router().config, text)


def route(text: str, *, fallback: Fallback | None = None) -> ParsedSearchPlan:
    """Route ``text`` with the default router (``fallback``: see the module docstring)."""
    return route_with_diagnostics(text, fallback=fallback)[0]


def route_with_diagnostics(
    text: str, *, fallback: Fallback | None = None, waveform: Waveform | None = None
) -> tuple[ParsedSearchPlan, RouterDiagnostics]:
    """Like :func:`route` but also returns the recorded decisions and drops."""
    router = default_router()
    if fallback is not None:
        router = router.with_fallback(fallback)
    return router.route_with_diagnostics(text, waveform=waveform)
