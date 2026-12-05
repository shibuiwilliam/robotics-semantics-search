"""Typed loaders for ``configs/search/router.yaml`` and ``configs/search/glossary_ja_en.yaml``."""

from __future__ import annotations

import re
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Final, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from robosearch.schemas.episode import CtrlMode, FailureMode
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.ltr import RankingProfile
from robosearch.schemas.search import ENTITY_NAME_PATTERN, FILTERABLE_FIELDS, FilterKind
from robosearch.schemas.usecase import OBJECT_ENTITY_PREFIX

from .embed_text import CJK_EMBED_TEXT_DEFAULT, CjkEmbedText
from .text import normalize_text

ENTITY_GROUP_TARGET: Final[str] = "target_object"
"""Filter group shared by every glossary entry whose entities are target-object bodies."""
_ENTITY_NAME_RE: Final[re.Pattern[str]] = re.compile(ENTITY_NAME_PATTERN)


class RouterConfigError(ValueError):
    """``router.yaml`` / the glossary is missing, unparsable or inconsistent."""


def _check_regexes(patterns: tuple[str, ...]) -> tuple[str, ...]:
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid regular expression {pattern!r}: {exc}") from exc
    return patterns


def _norm_surface(value: str) -> str:
    normalized = normalize_text(value)
    if not normalized:
        raise ValueError("surface forms must be non-empty after normalization")
    return normalized


Surface = Annotated[str, AfterValidator(_norm_surface)]
Surfaces = tuple[Surface, ...]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ------------------------------------------------------------------------------- router.yaml
class LimitsConfig(_Frozen):
    max_chars: int = Field(gt=0)
    max_default_chars: int = Field(gt=0)
    max_embed_chars: int = Field(gt=0)
    max_lexical_terms: int = Field(gt=0)
    fallback_min_chars: int = Field(ge=0)
    fallback_min_residue_tokens: int = Field(ge=0)


class ApproxConfig(_Frozen):
    rel_tol: FiniteFloat = Field(gt=0.0)
    abs_floor: FiniteFloat = Field(ge=0.0)
    boost_weight: FiniteFloat = Field(gt=0.0)


class UnitSpec(_Frozen):
    dimension: str
    factor: FiniteFloat = Field(gt=0.0)
    surfaces: Surfaces = Field(min_length=1)


class QuantityHint(_Frozen):
    bound: Literal["gte", "lte"]
    threshold: FiniteFloat
    text: str = Field(min_length=1)


class QuantitySpec(_Frozen):
    field: str
    dimension: str
    valid_min: FiniteFloat
    valid_max: FiniteFloat
    hints: tuple[QuantityHint, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> QuantitySpec:
        if self.valid_min > self.valid_max:
            raise ValueError("valid_min must be <= valid_max")
        if FILTERABLE_FIELDS.get(self.field) is not FilterKind.numeric:
            raise ValueError(f"{self.field!r} is not a numeric filterable field")
        return self


class QualifierSpec(_Frozen):
    quantity: str
    gte: FiniteFloat | None = None
    lte: FiniteFloat | None = None
    mode: Literal["hard", "soft"] = "hard"
    weight: FiniteFloat = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _bound(self) -> QualifierSpec:
        if self.gte is None and self.lte is None:
            raise ValueError("a qualifier needs gte and/or lte")
        return self


ComparatorKind = Literal["ge", "gt", "le", "lt", "approx", "exact", "ne"]


class ComparatorSpec(_Frozen):
    position: Literal["pre", "post"]
    kind: ComparatorKind
    surfaces: Surfaces = Field(min_length=1)
    quantity: str | None = None


class RangesConfig(_Frozen):
    joiners: Surfaces
    between_words: Surfaces
    between_joiners: Surfaces
    jp_between_end: Surfaces
    trailing_words: Surfaces
    max_quantity_distance: int = Field(gt=0)
    max_following_distance: int = Field(ge=0)
    bridge_words: Surfaces
    or_joiners: Surfaces = ()  # "1 kg or 2 kg", "1kgか2kg": plain values joined -> numeric `in`
    # words that connect numeric clauses of one chain ("at least 2 but less than 5 kg"); every
    # comparator, unit and joiner word is connective too
    chain_words: Surfaces = ()
    # unit words the router knows it cannot convert ("2 oz", "40 mN"): the clause is dropped
    unsupported_units: Surfaces = ()
    # "below 2 kg or equal": turns a strict comparator into an inclusive one
    inclusive_tails: Surfaces = ()


class NegationConfig(_Frozen):
    pre: Surfaces
    fillers: Surfaces
    post: Surfaces
    # a Japanese negator may follow the mention after a particle and a short verb stem:
    # "滑りはない", "滑りが起きていない" = mention + particle? + verb? + negator
    post_particles: Surfaces = ()
    post_verbs: Surfaces = ()
    # English negators AFTER the mention, separated by a space ("slip free", "collision free")
    post_words: Surfaces = ()
    # negators after a numeric clause ("2 kg以上ではない"): they flip its comparator
    numeric_post: Surfaces = ()
    # words that continue a negation scope across mentions ("no slip OR drop", "滑りや落下がない")
    chain_joiners: Surfaces = ()
    # false-like literals after a mention that count as a negator only behind ``:`` ``=`` or
    # ``is`` and at the end of the clause ("success: no", "success = 0")
    post_literals: Surfaces = ()


class ConnectorSpec(_Frozen):
    direction: Literal["forward", "backward", "unordered"]
    immediate: bool
    surfaces: Surfaces = Field(min_length=1)


class AxisRefineSpec(_Frozen):
    """Retarget a generic event to an axis-specific one from the words around the mention."""

    base: PhysicsEventType
    tokens: dict[str, PhysicsEventType]  # axis letter -> token
    before: tuple[str, ...] = ()  # regexes anchored at the END of the text before the mention
    after: tuple[str, ...] = ()  # regexes anchored at the START of the text after the mention

    @field_validator("before", "after")
    @classmethod
    def _axis_group(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        _check_regexes(patterns)
        for pattern in patterns:
            if "(?P<axis>" not in pattern:
                raise ValueError(f"axis pattern needs a named group 'axis': {pattern!r}")
        return patterns


class PromotionSpec(_Frozen):
    """A glossary mention that is an event only inside an explicit multi-event sequence."""

    category: Literal["task", "object", "descriptor", "quantity"]
    id: str
    token: PhysicsEventType


class EventBoostSpec(_Frozen):
    tokens: tuple[PhysicsEventType, ...] = Field(min_length=1)
    field: str
    gte: FiniteFloat
    weight: FiniteFloat = Field(gt=0.0)

    @model_validator(mode="after")
    def _numeric(self) -> EventBoostSpec:
        if FILTERABLE_FIELDS.get(self.field) is not FilterKind.numeric:
            raise ValueError(f"{self.field!r} is not a numeric filterable field")
        return self


class EventsConfig(_Frozen):
    single_gap: int = Field(ge=0)
    immediate_gap: int = Field(ge=0)
    sequence_gap: int = Field(ge=0)
    unordered_gap: int = Field(ge=0)
    max_explicit_gap: int = Field(ge=0)
    max_connector_chars: int = Field(gt=0)
    max_unordered_chars: int = Field(gt=0)
    explicit_gap_patterns: tuple[str, ...]
    connectors: tuple[ConnectorSpec, ...]
    leading_forward_patterns: tuple[str, ...]
    boosts: tuple[EventBoostSpec, ...] = ()
    failure_events: dict[str, PhysicsEventType]
    order_markers: Surfaces = ()  # "in that order": an enumerated chain is ordered, slop = sequence
    axis_refine: tuple[AxisRefineSpec, ...] = ()
    promotions: tuple[PromotionSpec, ...] = ()

    @field_validator("explicit_gap_patterns", "leading_forward_patterns")
    @classmethod
    def _compile(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        return _check_regexes(patterns)

    @field_validator("explicit_gap_patterns")
    @classmethod
    def _named_group(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in patterns:
            if "(?P<n>" not in pattern:
                raise ValueError(f"explicit gap pattern needs a named group 'n': {pattern!r}")
        return patterns

    @field_validator("failure_events")
    @classmethod
    def _failure_ids(cls, mapping: dict[str, PhysicsEventType]) -> dict[str, PhysicsEventType]:
        valid = {m.value for m in FailureMode}
        for key in mapping:
            if key not in valid:
                raise ValueError(f"failure_events key {key!r} is not a FailureMode")
        return mapping


class ProfileCues(_Frozen):
    sensor: Surfaces
    training_explicit: Surfaces
    training_soft: Surfaces
    config_explicit: Surfaces


_PROFILE_WEIGHT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "sequence_events",
        "sensor_event_token",
        "sensor_cue",
        "sensor_cue_cap",
        "sensor_stats_filter",
        "sensor_stats_cap",
        "train_explicit",
        "train_soft",
        "train_stability",
        "config_explicit",
        "config_value_statement",
        "config_pure_params",
        "scene_visual",
        "scene_descriptive",
        "scene_failure",
    }
)


class ProfilesConfig(_Frozen):
    priority: tuple[RankingProfile, ...]
    scene_baseline: FiniteFloat = Field(ge=0.0)
    weights: dict[str, FiniteFloat]
    sensor_event_tokens: tuple[PhysicsEventType, ...]
    cues: ProfileCues

    @model_validator(mode="after")
    def _check(self) -> ProfilesConfig:
        if set(self.priority) != set(RankingProfile) or len(self.priority) != len(RankingProfile):
            raise ValueError("priority must list every RankingProfile exactly once")
        if set(self.weights) != set(_PROFILE_WEIGHT_KEYS):
            raise ValueError(f"weights keys must be exactly {sorted(_PROFILE_WEIGHT_KEYS)}")
        return self


class LexicalConfig(_Frozen):
    categories: tuple[str, ...]
    ja_pos_keep: tuple[str, ...]
    ja_pos_skip_second: tuple[str, ...]
    ja_stopwords: tuple[str, ...]
    en_stopwords: tuple[str, ...]


class RewriteSpec(_Frozen):
    """Regex rewrite of the normalized query (``pattern`` -> ``replace``, ``\\1`` groups)."""

    pattern: str
    replace: str

    @field_validator("pattern")
    @classmethod
    def _compile(cls, pattern: str) -> str:
        _check_regexes((pattern,))
        return pattern


class TyposConfig(_Frozen):
    """Conservative spelling repair over the closed domain vocabulary (words, never numbers)."""

    enabled: bool = False
    min_length: int = Field(default=5, ge=3)  # shorter words are never corrected
    max_distance: int = Field(default=1, ge=1, le=2)  # Damerau-Levenshtein (adjacent swaps = 1)
    # a letter substitution counts as an edit only for words at least this long ("impedence");
    # shorter words are repaired only by a missing / extra / swapped letter ("plcae", "torqe")
    substitution_length: int = Field(default=8, ge=3)
    long_length: int = Field(default=10, ge=3)  # words at least this long may be 2 edits away
    long_max_distance: int = Field(default=2, ge=1, le=2)
    same_first_letter: bool = True
    protected: Surfaces = ()  # words that are never rewritten (besides every known word)


class RouterConfig(_Frozen):
    version: Literal[1]
    default_profile: RankingProfile
    limits: LimitsConfig
    reject_patterns: tuple[str, ...]
    approx: ApproxConfig
    units: dict[str, UnitSpec]
    dimension_default_quantity: dict[str, str]
    quantities: dict[str, QuantitySpec]
    qualifiers: dict[str, QualifierSpec]
    comparators: tuple[ComparatorSpec, ...]
    ranges: RangesConfig
    negation: NegationConfig
    events: EventsConfig
    profiles: ProfilesConfig
    lexical: LexicalConfig
    rewrites: tuple[RewriteSpec, ...] = ()
    number_words: dict[Surface, FiniteFloat] = {}  # spelled numbers ("ten", "nine tenths", "半")
    typos: TyposConfig = TyposConfig()
    cjk_embed_text: CjkEmbedText = CJK_EMBED_TEXT_DEFAULT
    """Source text of ``text_to_text_emb`` for query text that contains Japanese (ADR-0019 D-5):
    ``original_with_lexical`` (C0, default) embeds ``"<original> (<lexical_query>)"``, ``original``
    (J1) the cleaned original only, ``lexical_or_original`` (J2) the lexical query when it is
    non-empty, else the original. Text without CJK characters is never affected."""

    @field_validator("reject_patterns")
    @classmethod
    def _compile_reject(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        return _check_regexes(patterns)

    @model_validator(mode="after")
    def _cross_references(self) -> RouterConfig:
        for q, spec in self.qualifiers.items():
            if spec.quantity not in self.quantities:
                raise ValueError(f"qualifier {q!r}: unknown quantity {spec.quantity!r}")
        for dim, q in self.dimension_default_quantity.items():
            if q not in self.quantities:
                raise ValueError(f"dimension_default_quantity[{dim!r}]: unknown quantity {q!r}")
        for comp in self.comparators:
            if comp.quantity is not None and comp.quantity not in self.quantities:
                raise ValueError(f"comparator: unknown quantity {comp.quantity!r}")
        unit_dims = {u.dimension for u in self.units.values()}
        for q, qspec in self.quantities.items():
            if qspec.dimension != "none" and qspec.dimension not in unit_dims:
                raise ValueError(f"quantity {q!r}: no unit has dimension {qspec.dimension!r}")
        seen: dict[str, str] = {}
        for name, unit in self.units.items():
            for surface in unit.surfaces:
                if surface in seen and seen[surface] != name:
                    raise ValueError(f"unit surface {surface!r} in both {seen[surface]!r}/{name!r}")
                seen[surface] = name
        return self


# ---------------------------------------------------------------------------------- glossary
class GlossaryCategory(StrEnum):
    robot = "robot"
    task = "task"
    failure_mode = "failure_mode"
    outcome = "outcome"
    ctrl_mode = "ctrl_mode"
    event = "event"
    quantity = "quantity"
    qualifier = "qualifier"
    viewpoint = "viewpoint"
    visual_cue = "visual_cue"
    object = "object"
    descriptor = "descriptor"


_AUTO_ID_ALIAS: Final[frozenset[GlossaryCategory]] = frozenset(
    {
        GlossaryCategory.event,
        GlossaryCategory.robot,
        GlossaryCategory.task,
        GlossaryCategory.failure_mode,
        GlossaryCategory.quantity,
    }
)


def _check_entity_name(value: str) -> str:
    if _ENTITY_NAME_RE.fullmatch(value) is None:
        raise ValueError(f"entity name {value!r} does not match {ENTITY_NAME_PATTERN}")
    return value


EntityName = Annotated[str, AfterValidator(_check_entity_name)]


def _extends_beyond_overlap(context: str, surface: str) -> bool:
    """``context`` shares a non-empty aligned overlap with ``surface`` and is not inside it.

    Covers a context containing the surface (``押す力`` / ``押す``), ending in its head
    (``外乱で押`` / ``押して``) or starting with its tail. A partial overlap is accepted only over
    non-ASCII text (an English context must contain the whole word). A context equal to or inside a
    surface would silence the surface everywhere and is rejected.
    """
    lc, ls = len(context), len(surface)
    for offset in range(-ls + 1, lc):  # surface starts at ``offset`` within the context
        lo, hi = max(0, offset), min(lc, offset + ls)
        if offset <= 0 and offset + ls >= lc:
            continue  # the context lies inside the surface
        part = context[lo:hi]
        if part != surface[lo - offset : hi - offset]:
            continue
        if hi - lo == ls or not any(c.isascii() and c.isalnum() for c in part):
            return True
    return False


class GlossaryEntry(_Frozen):
    id: str = Field(min_length=1)
    en: Surface
    ja: Surfaces = ()
    en_aliases: Surfaces = ()
    filter: bool = True
    # object only (ADR-0021 D-11): the MJCF entity names a mention of this entry filters on
    # (``mjcf_entities``); empty = lexical only. Entries whose entities are all target-object
    # bodies (``object_*``) share ONE filter (several shape words -> one ``in``); any other entry
    # (an environment part) gets a filter of its own.
    entities: tuple[EntityName, ...] = ()
    # compound phrases in which a surface of this entry is NOT a mention (task P6-RV): a hit whose
    # span overlaps an occurrence of one of them is ignored and its words stay free text, exactly
    # as if the surface did not exist ("押す力" / "pushed by a disturbance" are not push_slide).
    # Each phrase must overlap a surface and reach beyond it (see ``_check_stop_contexts``).
    stop_contexts: Surfaces = ()

    @field_validator("entities")
    @classmethod
    def _unique_entities(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError(f"duplicate entity names in {list(value)}")
        return value

    @model_validator(mode="after")
    def _check_stop_contexts(self) -> GlossaryEntry:
        own = (*self.ja, *self.en_aliases, self.en)
        for context in self.stop_contexts:
            if not any(_extends_beyond_overlap(context, s) for s in own):
                raise ValueError(
                    f"{self.id!r}: stop context {context!r} must overlap one of its surfaces and"
                    " extend beyond it"
                )
        return self

    @property
    def entity_group(self) -> str | None:
        """Filter group of the entry's entities (``None``: the entry is not an entity filter)."""
        if not self.entities:
            return None
        if all(e.startswith(OBJECT_ENTITY_PREFIX) for e in self.entities):
            return ENTITY_GROUP_TARGET
        return self.id

    def surfaces(self, category: GlossaryCategory) -> tuple[str, ...]:
        """Normalized, de-duplicated surface forms (ja, aliases, en, auto id alias)."""
        found = [*self.ja, *self.en_aliases, self.en]
        if category in _AUTO_ID_ALIAS:
            found.append(normalize_text(self.id))
        return tuple(dict.fromkeys(found))


class Glossary(_Frozen):
    version: Literal[1]
    categories: dict[GlossaryCategory, tuple[GlossaryEntry, ...]]

    @model_validator(mode="after")
    def _check(self) -> Glossary:
        missing = [c.value for c in GlossaryCategory if not self.categories.get(c)]
        if missing:
            raise ValueError(f"glossary categories missing or empty: {missing}")
        valid_ids: dict[GlossaryCategory, set[str]] = {
            GlossaryCategory.event: {m.value for m in PhysicsEventType},
            GlossaryCategory.failure_mode: {m.value for m in FailureMode if m.value != "none"},
            GlossaryCategory.ctrl_mode: {m.value for m in CtrlMode},
            GlossaryCategory.outcome: {"success", "failure"},
            GlossaryCategory.viewpoint: {"wrist", "third"},
        }
        # surface -> (category, id, en); a surface may only recur with the same expansion
        owner: dict[str, tuple[GlossaryCategory, str, str]] = {}
        for category, entries in self.categories.items():
            ids = [e.id for e in entries]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{category.value}: duplicate ids")
            allowed = valid_ids.get(category)
            for entry in entries:
                if allowed is not None and entry.id not in allowed:
                    raise ValueError(f"{category.value}: id {entry.id!r} not in {sorted(allowed)}")
                if entry.entities and category is not GlossaryCategory.object:
                    raise ValueError(
                        f"{category.value}: {entry.id!r} has entities; only object entries may"
                    )
                for surface in entry.surfaces(category):
                    prev = owner.get(surface)
                    if prev is None:
                        owner[surface] = (category, entry.id, entry.en)
                    elif prev[0] is category and prev[1] != entry.id:
                        raise ValueError(
                            f"{category.value}: surface {surface!r} maps to both"
                            f" {prev[1]!r} and {entry.id!r}"
                        )
                    elif prev[2] != entry.en:
                        raise ValueError(
                            f"surface {surface!r} expands to {prev[2]!r} in {prev[0].value} but to"
                            f" {entry.en!r} in {category.value}"
                        )
        return self

    def items(self) -> Iterator[tuple[GlossaryCategory, GlossaryEntry]]:
        for category, entries in self.categories.items():
            for entry in entries:
                yield category, entry


# ------------------------------------------------------------------------------------ loading
def default_config_dir() -> Path:
    """``configs/search`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "search"
        if (candidate / "router.yaml").is_file():
            return candidate
    raise RouterConfigError("configs/search/router.yaml not found above " + str(Path(__file__)))


def _read_yaml(path: Path) -> object:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise RouterConfigError(f"cannot read {path.name}: {exc}") from exc


def load_router_config(path: Path | str | None = None) -> RouterConfig:
    """Parse and validate ``router.yaml`` (default: the repository's ``configs/search``)."""
    target = Path(path) if path is not None else default_config_dir() / "router.yaml"
    try:
        return RouterConfig.model_validate(_read_yaml(target))
    except ValueError as exc:
        raise RouterConfigError(f"invalid {target.name}: {exc}") from exc


def load_glossary(path: Path | str | None = None) -> Glossary:
    """Parse and validate ``glossary_ja_en.yaml`` (conflicting expansions are rejected)."""
    target = Path(path) if path is not None else default_config_dir() / "glossary_ja_en.yaml"
    try:
        return Glossary.model_validate(_read_yaml(target))
    except ValueError as exc:
        raise RouterConfigError(f"invalid {target.name}: {exc}") from exc
