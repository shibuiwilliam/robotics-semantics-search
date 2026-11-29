"""Deterministic template captions, English and Japanese (CLAUDE.md 2.2, 4.1, 4.4 item 3).

L3 (``pipeline``): imports ``schemas``, ``pydantic`` and ``yaml`` only (``providers`` types are
referenced for type checking only). Every segment gets a caption from this module (the VLM runs
later, on eligible rendered segments only), so it must be cheap, pure and never empty.

Input: :class:`CaptionFacts`, a flat, optional-everything view of the physics facts of one segment
(robot, task, phase, MJCF entities, ordered events with optional magnitudes, sensor statistics,
outcome, parameters). Build it with :meth:`CaptionFacts.from_segment` (a ``SegmentDocument``; pass
the timed events when the detector output is at hand, otherwise the events come from
``event_sequence_tokens`` and carry no magnitude) or :meth:`CaptionFacts.from_physics_facts` (the
reduced ``providers.base.PhysicsFacts`` the VLM captioner receives).

Output (:func:`caption_segment`, :func:`caption_pair`)::

    Franka Panda pick-and-place of a box (0.8 kg) on the table (contact phase). Contact starts,
    then a vertical (Z) force spike of 46.1 N occurs, then the object slips at 0.095 m/s. Peak
    contact force 46.1 N. The episode fails due to object slip.

Contract (all property-tested):

* **Deterministic**: same facts and config give the same string; no RNG, locale or clock; numbers
  are formatted with ``round`` plus a fixed-point ``f``-string (``configs/pipeline/
  caption_templates.yaml`` ``quantities``), never with locale-dependent formatting.
* **Never empty, single line, no control characters, bounded** (``max_chars`` per language).
  Over-long captions drop the least important sentences first (path length, friction, torque,
  slip speed, stability, peak force), then shorten the event narration, then the outcome, and
  finally cut at a sentence boundary (or a word boundary with ``...`` as the last resort).
* **Faithful**: a caption claims only what the facts contain. :func:`caption_claims` parses a
  template caption back into a set of claim strings and :func:`facts_claims` lists what the facts
  allow; ``caption_claims(c, lang) <= facts_claims(f)`` is the acceptance test. The VLM
  contradiction post-check (P2-06) reuses the same claim vocabulary.

Claim vocabulary (strings): ``robot:<key>``, ``task:<key>``, ``phase:<LABEL>``, ``entity:<kind>``,
``event:<TOKEN>``, ``no_events``, ``outcome:success``, ``outcome:failure:<mode|unspecified>``,
``stability:low``, ``friction:low|high``, ``stat:<name>``, ``more_events`` and numbers as
``num:<digits><unit>`` (unit ``N``, ``kg``, ``m/s``, ``m``, ``%`` or empty). Robots, tasks and
objects that are not in the vocabulary are named by their sanitized identifier and are not
recognized by the claim extractor (a documented limitation of the round trip).

Event narration: events are ordered by ``(t_sec, vocabulary order)`` when every event has a time
(else the given order is kept); adjacent duplicates of one token collapse into one clause
(largest magnitude kept); at most ``max_events`` clauses are narrated, the rest become
"and N more events follow". A magnitude is printed only when known, positive and not rounding to
zero. Event times are used for ordering only, never printed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from string import Formatter
from typing import TYPE_CHECKING, Final, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, model_validator

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.segment import PhaseLabel

if TYPE_CHECKING:
    from robosearch.providers.base import PhysicsFacts
    from robosearch.schemas.segment import SegmentDocument

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "CaptionEvent",
    "CaptionFacts",
    "CaptionTemplateConfig",
    "Language",
    "caption_claims",
    "caption_pair",
    "caption_segment",
    "default_caption_templates",
    "facts_claims",
    "load_caption_templates",
]

Language = Literal["en", "ja"]
_LANGS: Final[tuple[Language, Language]] = ("en", "ja")
_VOCAB_ORDER: Final[dict[PhysicsEventType, int]] = {t: i for i, t in enumerate(PhysicsEventType)}


# ----------------------------------------------------------------------------------- config
class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PerLang(_Cfg):
    en: str
    ja: str

    def get(self, lang: Language) -> str:
        return self.en if lang == "en" else self.ja


class PerLangInt(_Cfg):
    en: StrictInt = Field(gt=0)
    ja: StrictInt = Field(gt=0)

    def get(self, lang: Language) -> int:
        return self.en if lang == "en" else self.ja


class Quantity(_Cfg):
    decimals: int = Field(ge=0, le=9)
    unit: str
    space: bool


class Thresholds(_Cfg):
    min_peak_force_n: FiniteFloat = Field(ge=0.0)
    min_slip_speed_mps: FiniteFloat = Field(ge=0.0)
    torque_load_notable: FiniteFloat = Field(ge=0.0)
    min_torque_sat_ratio: FiniteFloat = Field(ge=0.0, le=1.0)
    min_path_length_m: FiniteFloat = Field(ge=0.0)
    min_disturbance_n: FiniteFloat = Field(ge=0.0)
    stability_low: FiniteFloat = Field(ge=0.0, le=1.0)
    friction_low: FiniteFloat = Field(ge=0.0)
    friction_high: FiniteFloat = Field(ge=0.0)


class RobotVocab(_Cfg):
    key: str = Field(min_length=1)
    match: tuple[str, ...] = Field(min_length=1)
    en: str = Field(min_length=1)
    ja: str = Field(min_length=1)


class EntityVocab(_Cfg):
    match: tuple[str, ...] = Field(min_length=1)
    role: Literal["object", "surface"]
    en: str = Field(min_length=1)
    ja: str = Field(min_length=1)


class EventVocab(_Cfg):
    quantity: str | None = None
    en: str = Field(min_length=1)
    en_mag: str | None = None
    ja: tuple[str, str]
    ja_mag: tuple[str, str] | None = None

    @model_validator(mode="after")
    def _mag_consistent(self) -> EventVocab:
        has = (self.quantity, self.en_mag, self.ja_mag)
        if any(v is None for v in has) and any(v is not None for v in has):
            raise ValueError("quantity, en_mag and ja_mag must be set together")
        for tpl in (self.en_mag, *(self.ja_mag or ())):
            if tpl is not None and "{mag}" not in tpl:
                raise ValueError("every *_mag template needs a {mag} placeholder")
        return self


class OutcomeText(_Cfg):
    success: str
    failure: str
    failure_unspecified: str


class Outcome(_Cfg):
    en: OutcomeText
    ja: OutcomeText


class Texts(_Cfg):
    """Sentence and piece templates of one language (placeholders documented in the YAML)."""

    header: str
    task_default: str
    pieces_wrap: str
    pieces_sep: str
    object_single: str
    object_single_mass: str
    object_multi: str
    object_multi_mass: str
    object_none_mass: str
    surface: str
    disturbance: str
    phase: str
    no_events: str
    events: str
    more_events: str
    peak_force: str
    peak_force_mean: str
    slip_speed: str
    torque_load: str
    torque_sat: str
    path_length: str
    stability_low: str
    friction_low: str
    friction_high: str


class TextsByLang(_Cfg):
    en: Texts
    ja: Texts


class CaptionTemplateConfig(_Cfg):
    """All vocabulary, templates, number formats and bounds (``caption_templates.yaml``)."""

    max_chars: PerLangInt
    max_events: int = Field(gt=0, le=64)
    sentence_sep: PerLang
    list_sep: PerLang
    list_last: PerLang
    clause_sep: PerLang
    strip_trailing_zeros: bool
    quantities: dict[str, Quantity]
    thresholds: Thresholds
    robots: tuple[RobotVocab, ...]
    tasks: dict[str, PerLang]
    phases: dict[PhaseLabel, PerLang]
    entities: dict[str, EntityVocab]
    events: dict[PhysicsEventType, EventVocab]
    outcome: Outcome
    failures: dict[FailureMode, PerLang]
    text: TextsByLang

    @model_validator(mode="after")
    def _complete(self) -> CaptionTemplateConfig:
        missing_events = set(PhysicsEventType) - set(self.events)
        if missing_events:
            raise ValueError(
                f"events missing a template: {sorted(m.value for m in missing_events)}"
            )
        missing_phases = set(PhaseLabel) - set(self.phases)
        if missing_phases:
            raise ValueError(f"phases missing: {sorted(m.value for m in missing_phases)}")
        missing_failures = (set(FailureMode) - {FailureMode.none}) - set(self.failures)
        if missing_failures:
            raise ValueError(f"failures missing: {sorted(m.value for m in missing_failures)}")
        for name in ("force_n", "slip_mps", "length_m", "mass_kg", "ratio", "percent"):
            if name not in self.quantities:
                raise ValueError(f"quantities.{name} is required")
        for event, vocab in self.events.items():
            if vocab.quantity is not None and vocab.quantity not in self.quantities:
                raise ValueError(f"{event.value}: unknown quantity {vocab.quantity!r}")
        if self.thresholds.friction_low > self.thresholds.friction_high:
            raise ValueError("thresholds.friction_low must not exceed friction_high")
        return self


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above captioner_template")


DEFAULT_CONFIG_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "caption_templates.yaml"


def load_caption_templates(path: str | Path = DEFAULT_CONFIG_PATH) -> CaptionTemplateConfig:
    """Parse and validate a caption-template YAML (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return CaptionTemplateConfig.model_validate(cast("Mapping[str, object]", raw))


@lru_cache(maxsize=1)
def default_caption_templates() -> CaptionTemplateConfig:
    """The shipped ``configs/pipeline/caption_templates.yaml`` (parsed once)."""
    return load_caption_templates(DEFAULT_CONFIG_PATH)


# ------------------------------------------------------------------------------------ facts
class CaptionEvent(BaseModel):
    """One event of the segment; time and magnitude are optional (token-only sources)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: PhysicsEventType
    t_sec: FiniteFloat | None = Field(default=None, ge=0.0)
    magnitude: FiniteFloat | None = None  # unit per token, see pipeline/physics_events.py

    @classmethod
    def from_timed(cls, event: TimedPhysicsEvent) -> CaptionEvent:
        return cls(token=event.token, t_sec=event.t_sec, magnitude=event.magnitude)


class CaptionFacts(BaseModel):
    """Physics facts of one segment; everything but ``robot_model`` is optional.

    A missing value is simply not narrated (never defaulted to a plausible number). Frames and
    units follow ``SegmentDocument`` (SI suffixes; world frame for the force-spike axes).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    robot_model: str = Field(min_length=1)
    task_type: str | None = None
    phase_label: PhaseLabel | None = None
    mjcf_entities: tuple[str, ...] = ()
    events: tuple[CaptionEvent, ...] = ()
    peak_contact_force_n: FiniteFloat | None = Field(default=None, ge=0.0)
    mean_contact_force_n: FiniteFloat | None = Field(default=None, ge=0.0)
    peak_slip_velocity_mps: FiniteFloat | None = Field(default=None, ge=0.0)
    max_joint_torque_ratio: FiniteFloat | None = Field(default=None, ge=0.0)
    torque_sat_ratio: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    ee_path_length_m: FiniteFloat | None = Field(default=None, ge=0.0)
    task_success: bool | None = None
    failure_mode: FailureMode | None = None
    physics_stability_score: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    object_mass_kg: FiniteFloat | None = Field(default=None, gt=0.0)
    surface_friction: FiniteFloat | None = Field(default=None, ge=0.0)
    disturbance_force_n: FiniteFloat | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _success_excludes_failure(self) -> CaptionFacts:
        if self.task_success is True and self.failure_mode not in (None, FailureMode.none):
            raise ValueError("task_success=True requires failure_mode 'none' or None")
        return self

    @classmethod
    def from_segment(
        cls,
        segment: SegmentDocument,
        events: Sequence[TimedPhysicsEvent] | None = None,
    ) -> CaptionFacts:
        """Facts of a ``SegmentDocument``; ``events`` (detector output, with times and
        magnitudes) override the token-only events of ``event_sequence_tokens``."""
        if events is not None:
            cap_events = tuple(CaptionEvent.from_timed(e) for e in events)
        else:
            cap_events = tuple(
                CaptionEvent(token=PhysicsEventType(t))
                for t in segment.event_sequence_tokens.split(" ")
                if t
            )
        p, s = segment.params, segment.sensor_stats
        return cls(
            robot_model=p.robot_model,
            task_type=p.task_type,
            phase_label=segment.phase_label,
            mjcf_entities=segment.mjcf_entities,
            events=cap_events,
            peak_contact_force_n=s.peak_contact_force_n,
            mean_contact_force_n=s.mean_contact_force_n,
            peak_slip_velocity_mps=s.peak_slip_velocity_mps,
            max_joint_torque_ratio=s.max_joint_torque_ratio,
            torque_sat_ratio=s.torque_sat_ratio,
            ee_path_length_m=s.ee_path_length_m,
            task_success=p.task_success,
            failure_mode=p.failure_mode,
            physics_stability_score=p.physics_stability_score,
            object_mass_kg=p.object_mass_kg,
            surface_friction=p.surface_friction,
            disturbance_force_n=p.disturbance_force_n,
        )

    @classmethod
    def from_physics_facts(cls, facts: PhysicsFacts) -> CaptionFacts:
        """Facts of the reduced VLM-prompt view (robot, entities, event tokens, peak force,
        success); a failed run has an unspecified failure mode here."""
        return cls(
            robot_model=facts.robot_model,
            mjcf_entities=facts.mjcf_entities,
            events=tuple(
                CaptionEvent(token=PhysicsEventType(t))
                for t in facts.event_sequence_tokens.split(" ")
                if t
            ),
            peak_contact_force_n=facts.peak_contact_force_n,
            task_success=facts.task_success,
        )


# ------------------------------------------------------------------------------- formatting
def _num(value: float, q: Quantity, strip: bool) -> str:
    """Fixed-point digits (no unit): deterministic, locale independent, no ``-0``."""
    s = f"{round(value, q.decimals):.{q.decimals}f}"
    if strip and "." in s:
        s = s.rstrip("0").rstrip(".")
    if s.lstrip("-").strip("0.") == "":
        s = "0"
    return s


def _fmt(value: float, q: Quantity, lang: Language, cfg: CaptionTemplateConfig) -> str:
    digits = _num(value, q, cfg.strip_trailing_zeros)
    if not q.unit:
        return digits
    return digits + (" " if lang == "en" and q.space else "") + q.unit


def _claim_num(value: float, q: Quantity, cfg: CaptionTemplateConfig) -> str:
    return f"num:{_num(value, q, cfg.strip_trailing_zeros)}{q.unit}"


def _sanitize(name: str) -> str:
    """Identifier-like display text: printable, single spaces, never empty."""
    cleaned = "".join(ch if ch.isprintable() else " " for ch in name)
    return " ".join(cleaned.split()) or "unknown"


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t and not t.isdigit()]


def _resolve_robot(robot_model: str, cfg: CaptionTemplateConfig) -> RobotVocab | None:
    toks = set(_tokens(robot_model))
    for robot in cfg.robots:
        if toks & set(robot.match):
            return robot
    return None


def _resolve_entities(
    names: Sequence[str], cfg: CaptionTemplateConfig
) -> tuple[list[str], list[str]]:
    """(object kinds, surface kinds) in first-appearance order, unique."""
    objects: list[str] = []
    surfaces: list[str] = []
    for name in names:
        toks = _tokens(name)
        for kind, vocab in cfg.entities.items():
            if any(t in vocab.match for t in toks):
                bucket = objects if vocab.role == "object" else surfaces
                if kind not in bucket:
                    bucket.append(kind)
                break
    return objects, surfaces


def _ordered_events(events: Sequence[CaptionEvent]) -> list[CaptionEvent]:
    """Time order when every event has a time, else input order; adjacent duplicates collapse."""
    seq = list(events)
    if seq and all(e.t_sec is not None for e in seq):
        seq.sort(key=lambda e: (cast("float", e.t_sec), _VOCAB_ORDER[e.token]))
    out: list[CaptionEvent] = []
    for ev in seq:
        if out and out[-1].token is ev.token:
            prev = out[-1]
            if ev.magnitude is not None and (
                prev.magnitude is None or ev.magnitude > prev.magnitude
            ):
                out[-1] = ev
            continue
        out.append(ev)
    return out


def _mag_text(ev: CaptionEvent, cfg: CaptionTemplateConfig, lang: Language) -> str | None:
    """Formatted magnitude, or None when it must not be printed."""
    vocab = cfg.events[ev.token]
    if vocab.quantity is None or ev.magnitude is None or ev.magnitude <= 0.0:
        return None
    q = cfg.quantities[vocab.quantity]
    if _num(ev.magnitude, q, cfg.strip_trailing_zeros) == "0":
        return None
    return _fmt(ev.magnitude, q, lang, cfg)


def _event_clause(ev: CaptionEvent, cfg: CaptionTemplateConfig, lang: Language, final: bool) -> str:
    vocab = cfg.events[ev.token]
    mag = _mag_text(ev, cfg, lang)
    if lang == "en":
        if mag is not None and vocab.en_mag is not None:
            return vocab.en_mag.format(mag=mag)
        return vocab.en
    idx = 1 if final else 0
    if mag is not None and vocab.ja_mag is not None:
        return vocab.ja_mag[idx].format(mag=mag)
    return vocab.ja[idx]


def _join_list(items: Sequence[str], lang: Language, cfg: CaptionTemplateConfig) -> str:
    sep, last = cfg.list_sep.get(lang), cfg.list_last.get(lang)
    if len(items) <= 1:
        return "".join(items)
    return sep.join(items[:-1]) + last + items[-1]


def _article(noun: str) -> str:
    return "an" if noun[:1].lower() in "aeiou" else "a"


def _outcome_sentence(
    facts: CaptionFacts, cfg: CaptionTemplateConfig, lang: Language
) -> str | None:
    text = cfg.outcome.en if lang == "en" else cfg.outcome.ja
    mode = facts.failure_mode
    if facts.task_success is True:
        return text.success
    if mode is not None and mode is not FailureMode.none:
        return text.failure.format(reason=cfg.failures[mode].get(lang))
    if facts.task_success is False:
        return text.failure_unspecified
    return None


# ------------------------------------------------------------------------------- assembling
def _header(facts: CaptionFacts, cfg: CaptionTemplateConfig, lang: Language) -> str:
    t = cfg.text.en if lang == "en" else cfg.text.ja
    robot = _resolve_robot(facts.robot_model, cfg)
    robot_name = getattr(robot, lang) if robot else _sanitize(facts.robot_model)
    if facts.task_type is None:
        task_name = t.task_default
    elif facts.task_type in cfg.tasks:
        task_name = cfg.tasks[facts.task_type].get(lang)
    else:
        task_name = _sanitize(facts.task_type.replace("_", "-"))

    mass = (
        _fmt(facts.object_mass_kg, cfg.quantities["mass_kg"], lang, cfg)
        if facts.object_mass_kg is not None
        else None
    )
    objects, surfaces = _resolve_entities(facts.mjcf_entities, cfg)
    nouns = [getattr(cfg.entities[k], lang) for k in objects]
    pieces: list[str] = []
    if len(objects) == 1:
        noun = nouns[0]
        np_ = f"{_article(noun)} {noun}" if lang == "en" else noun
        pieces.append(
            t.object_single_mass.format(np=np_, noun=noun, mass=mass)
            if mass
            else t.object_single.format(np=np_, noun=noun)
        )
    elif len(objects) > 1:
        lst = _join_list(nouns, lang, cfg)
        pieces.append(
            t.object_multi_mass.format(mass=mass, list=lst)
            if mass
            else t.object_multi.format(list=lst)
        )
    elif mass:
        pieces.append(t.object_none_mass.format(mass=mass))
    for kind in surfaces:
        pieces.append(t.surface.format(noun=getattr(cfg.entities[kind], lang)))
    if (
        facts.disturbance_force_n is not None
        and facts.disturbance_force_n >= cfg.thresholds.min_disturbance_n
    ):
        value = _fmt(facts.disturbance_force_n, cfg.quantities["force_n"], lang, cfg)
        pieces.append(t.disturbance.format(value=value))
    if facts.phase_label is not None:
        pieces.append(t.phase.format(phase=cfg.phases[facts.phase_label].get(lang)))
    joined = t.pieces_sep.join(pieces)
    wrapped = t.pieces_wrap.format(pieces=joined) if pieces else ""
    return t.header.format(robot=robot_name, task=task_name, pieces=wrapped)


def _events_sentence(
    events: Sequence[CaptionEvent], shown: int, cfg: CaptionTemplateConfig, lang: Language
) -> str:
    t = cfg.text.en if lang == "en" else cfg.text.ja
    if not events:
        return t.no_events
    head = list(events[:shown])
    more = len(events) - len(head)
    clauses = [
        _event_clause(ev, cfg, lang, final=(i == len(head) - 1 and more == 0))
        for i, ev in enumerate(head)
    ]
    body = cfg.clause_sep.get(lang).join(clauses)
    if more:
        body += t.more_events.format(n=more)
    sentence = t.events.format(clauses=body)
    return sentence[:1].upper() + sentence[1:] if lang == "en" else sentence


def _stat_sentences(
    facts: CaptionFacts, cfg: CaptionTemplateConfig, lang: Language
) -> list[tuple[int, str]]:
    """(drop priority, sentence); a larger priority is dropped first when the caption is long."""
    t = cfg.text.en if lang == "en" else cfg.text.ja
    th, qs = cfg.thresholds, cfg.quantities
    out: list[tuple[int, str]] = []
    if facts.peak_contact_force_n is not None and facts.peak_contact_force_n >= max(
        th.min_peak_force_n, 1e-12
    ):
        peak = _fmt(facts.peak_contact_force_n, qs["force_n"], lang, cfg)
        if facts.mean_contact_force_n is not None and facts.mean_contact_force_n > 0.0:
            mean = _fmt(facts.mean_contact_force_n, qs["force_n"], lang, cfg)
            out.append((2, t.peak_force_mean.format(peak=peak, mean=mean)))
        else:
            out.append((2, t.peak_force.format(peak=peak)))
    if (
        facts.physics_stability_score is not None
        and facts.physics_stability_score < th.stability_low
    ):
        value = _fmt(facts.physics_stability_score, qs["score"], lang, cfg)
        out.append((3, t.stability_low.format(value=value)))
    if facts.peak_slip_velocity_mps is not None and facts.peak_slip_velocity_mps >= max(
        th.min_slip_speed_mps, 1e-12
    ):
        value = _fmt(facts.peak_slip_velocity_mps, qs["slip_mps"], lang, cfg)
        out.append((4, t.slip_speed.format(value=value)))
    if facts.max_joint_torque_ratio is not None and facts.max_joint_torque_ratio >= max(
        th.torque_load_notable, 1e-12
    ):
        value = _fmt(facts.max_joint_torque_ratio, qs["ratio"], lang, cfg)
        out.append((5, t.torque_load.format(value=value)))
    if facts.torque_sat_ratio is not None and facts.torque_sat_ratio >= max(
        th.min_torque_sat_ratio, 1e-12
    ):
        value = _fmt(facts.torque_sat_ratio * 100.0, qs["percent"], lang, cfg)
        if value.rstrip("%") != "0":
            out.append((5, t.torque_sat.format(value=value)))
    if facts.surface_friction is not None:
        key = None
        if facts.surface_friction < th.friction_low:
            key = "friction_low"
        elif facts.surface_friction > th.friction_high:
            key = "friction_high"
        if key is not None:
            value = _fmt(facts.surface_friction, qs["friction"], lang, cfg)
            out.append((6, getattr(t, key).format(value=value)))
    if facts.ee_path_length_m is not None and facts.ee_path_length_m >= max(
        th.min_path_length_m, 1e-12
    ):
        value = _fmt(facts.ee_path_length_m, qs["length_m"], lang, cfg)
        out.append((7, t.path_length.format(value=value)))
    return out


def _finalize(text: str) -> str:
    """Single line, printable characters only."""
    cleaned = "".join(ch if ch.isprintable() else " " for ch in text)
    return " ".join(cleaned.split())


_SENTENCE_END: Final[str] = ".。"


def _hard_cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    window = text[:limit]
    cut = max(window.rfind(c) for c in _SENTENCE_END)
    if cut > 0:
        return window[: cut + 1].rstrip()
    space = window.rfind(" ")
    if space > 0:
        window = window[:space]
    ellipsis = "..."
    return window[: max(limit - len(ellipsis), 1)].rstrip() + ellipsis


def caption_segment(
    facts: CaptionFacts,
    *,
    language: Language,
    config: CaptionTemplateConfig | None = None,
) -> str:
    """Deterministic caption of one segment in ``language`` (``"en"`` or ``"ja"``).

    Never empty, single line, at most ``max_chars[language]`` characters; see the module
    docstring for the narrated content and the truncation order.
    """
    if language not in _LANGS:
        raise ValueError(f"language must be 'en' or 'ja', got {language!r}")
    cfg = config if config is not None else default_caption_templates()
    sep = cfg.sentence_sep.get(language)
    limit = cfg.max_chars.get(language)

    events = _ordered_events(facts.events)
    header = _header(facts, cfg, language)
    outcome = _outcome_sentence(facts, cfg, language)
    stats = _stat_sentences(facts, cfg, language)
    shown = min(cfg.max_events, len(events))

    def build(n_shown: int, with_stats: Sequence[tuple[int, str]], with_outcome: bool) -> str:
        parts = [header, _events_sentence(events, n_shown, cfg, language)]
        parts += [s for _, s in sorted(with_stats, key=lambda p: p[0])]
        if with_outcome and outcome is not None:
            parts.append(outcome)
        return _finalize(sep.join(parts))

    kept = list(stats)
    text = build(shown, kept, True)
    while len(text) > limit and kept:
        worst = max(range(len(kept)), key=lambda i: kept[i][0])
        del kept[worst]
        text = build(shown, kept, True)
    while len(text) > limit and shown > 1:
        shown -= 1
        text = build(shown, kept, True)
    if len(text) > limit:
        text = build(shown, kept, False)
    text = _hard_cut(text, limit)
    return text if text else _finalize(header)[:limit] or "robot episode"


def caption_pair(
    facts: CaptionFacts, *, config: CaptionTemplateConfig | None = None
) -> tuple[str, str]:
    """``(auto_caption_en, auto_caption_ja)`` of one segment."""
    return (
        caption_segment(facts, language="en", config=config),
        caption_segment(facts, language="ja", config=config),
    )


# ---------------------------------------------------------------------------- claim extraction
_UNIT_RE: Final[str] = r"(?:\s?(?P<unit>m/s|kg|rad|N|m|%)(?![A-Za-z/]))?"
_NUM_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_.\-])(?P<digits>\d+(?:\.\d+)?)" + _UNIT_RE
)
_NUM_PATTERN: Final[str] = r"\d+(?:\.\d+)?(?:\s?(?:m/s|kg|rad|N|m|%))?"


def _template_regex(template: str, fields: Mapping[str, str] | None = None) -> str:
    """Regex of a ``str.format`` template: literals escaped, fields a number (or ``fields``)."""
    out: list[str] = []
    for literal, field, _spec, _conv in Formatter().parse(template):
        out.append(re.escape(literal))
        if field is not None:
            out.append((fields or {}).get(field, _NUM_PATTERN))
    return "".join(out)


class _Extractor:
    """Compiled claim patterns of one config (cached per config object)."""

    def __init__(self, cfg: CaptionTemplateConfig) -> None:
        flags = re.IGNORECASE
        self.patterns: list[tuple[str, re.Pattern[str]]] = []

        def add(claim: str, regexes: Sequence[str]) -> None:
            self.patterns.append((claim, re.compile("|".join(regexes), flags)))

        for robot in cfg.robots:
            add(f"robot:{robot.key}", [re.escape(robot.en), re.escape(robot.ja)])
        for key, task in cfg.tasks.items():
            add(f"task:{key}", [re.escape(task.en), re.escape(task.ja)])
        for label, phase in cfg.phases.items():
            add(f"phase:{label.value}", [re.escape(phase.en), re.escape(phase.ja)])
        for kind, ent in cfg.entities.items():
            add(f"entity:{kind}", [rf"\b{re.escape(ent.en)}\b", re.escape(ent.ja)])
        for token, ev in cfg.events.items():
            forms = [ev.en, ev.en_mag, *ev.ja, *(ev.ja_mag or ())]
            add(
                f"event:{token.value}",
                [_template_regex(f, {"mag": _NUM_PATTERN}) for f in forms if f is not None],
            )
        for lang in _LANGS:
            t = cfg.text.en if lang == "en" else cfg.text.ja
            out = cfg.outcome.en if lang == "en" else cfg.outcome.ja
            add("outcome:success", [re.escape(out.success)])
            add("outcome:failure:unspecified", [re.escape(out.failure_unspecified)])
            for mode, reason in cfg.failures.items():
                fail = out.failure.format(reason=reason.get(lang))
                add(f"outcome:failure:{mode.value}", [re.escape(fail)])
            add("no_events", [re.escape(t.no_events)])
            add("more_events", [_template_regex(t.more_events)])
            add(
                "stat:peak_force",
                [_template_regex(t.peak_force), _template_regex(t.peak_force_mean)],
            )
            add("stat:slip_speed", [_template_regex(t.slip_speed)])
            add("stat:torque_load", [_template_regex(t.torque_load)])
            add("stat:torque_sat", [_template_regex(t.torque_sat)])
            add("stat:path_length", [_template_regex(t.path_length)])
            add("stability:low", [_template_regex(t.stability_low)])
            add("friction:low", [_template_regex(t.friction_low)])
            add("friction:high", [_template_regex(t.friction_high)])


_EXTRACTORS: dict[int, tuple[CaptionTemplateConfig, _Extractor]] = {}


def _extractor(cfg: CaptionTemplateConfig) -> _Extractor:
    cached = _EXTRACTORS.get(id(cfg))
    if cached is not None and cached[0] is cfg:
        return cached[1]
    ex = _Extractor(cfg)
    _EXTRACTORS[id(cfg)] = (cfg, ex)
    return ex


def caption_claims(
    text: str, language: Language, *, config: CaptionTemplateConfig | None = None
) -> frozenset[str]:
    """Claims made by a *template-generated* caption (inverse of the templates).

    Vocabulary in the module docstring. Only vocabulary words are recognized (see its
    limitation on unknown robots/tasks/objects). ``language`` selects nothing today (both
    languages' phrases are matched) but is part of the signature so callers state which side
    they parse and future per-language rules stay compatible.
    """
    if language not in _LANGS:
        raise ValueError(f"language must be 'en' or 'ja', got {language!r}")
    cfg = config if config is not None else default_caption_templates()
    ex = _extractor(cfg)
    claims: set[str] = set()
    for claim, pattern in ex.patterns:
        if pattern.search(text):
            claims.add(claim)
    for m in _NUM_RE.finditer(text):
        claims.add(f"num:{m.group('digits')}{m.group('unit') or ''}")
    return frozenset(claims)


def facts_claims(
    facts: CaptionFacts, *, config: CaptionTemplateConfig | None = None
) -> frozenset[str]:
    """Everything a caption of ``facts`` is allowed to claim (events, entities, outcome, numbers).

    Computed from the facts and the notability thresholds, independently of the sentence
    templates: a caption whose claims are not a subset of this set invented something.
    """
    cfg = config if config is not None else default_caption_templates()
    th, qs = cfg.thresholds, cfg.quantities
    claims: set[str] = set()

    robot = _resolve_robot(facts.robot_model, cfg)
    if robot is not None:
        claims.add(f"robot:{robot.key}")
    if facts.task_type in cfg.tasks:
        claims.add(f"task:{facts.task_type}")
    if facts.phase_label is not None:
        claims.add(f"phase:{facts.phase_label.value}")
    objects, surfaces = _resolve_entities(facts.mjcf_entities, cfg)
    claims.update(f"entity:{k}" for k in (*objects, *surfaces))

    events = _ordered_events(facts.events)
    if events:
        claims.add("more_events")
        claims.update(f"num:{n}" for n in range(1, len(events) + 1))
    else:
        claims.add("no_events")
    for ev in events:
        claims.add(f"event:{ev.token.value}")
        vocab = cfg.events[ev.token]
        if vocab.quantity is not None and ev.magnitude is not None and ev.magnitude > 0.0:
            claims.add(_claim_num(ev.magnitude, qs[vocab.quantity], cfg))

    if facts.task_success is True:
        claims.add("outcome:success")
    elif facts.failure_mode not in (None, FailureMode.none):
        assert facts.failure_mode is not None
        claims.add(f"outcome:failure:{facts.failure_mode.value}")
    elif facts.task_success is False:
        claims.add("outcome:failure:unspecified")

    def num(value: float | None, quantity: str) -> None:
        if value is not None:
            claims.add(_claim_num(value, qs[quantity], cfg))

    if facts.peak_contact_force_n is not None and facts.peak_contact_force_n >= th.min_peak_force_n:
        claims.add("stat:peak_force")
        num(facts.peak_contact_force_n, "force_n")
        num(facts.mean_contact_force_n, "force_n")
    if facts.peak_slip_velocity_mps is not None and (
        facts.peak_slip_velocity_mps >= th.min_slip_speed_mps
    ):
        claims.add("stat:slip_speed")
        num(facts.peak_slip_velocity_mps, "slip_mps")
    if facts.max_joint_torque_ratio is not None and (
        facts.max_joint_torque_ratio >= th.torque_load_notable
    ):
        claims.add("stat:torque_load")
        num(facts.max_joint_torque_ratio, "ratio")
    if facts.torque_sat_ratio is not None and facts.torque_sat_ratio >= th.min_torque_sat_ratio:
        claims.add("stat:torque_sat")
        num(facts.torque_sat_ratio * 100.0, "percent")
    if facts.ee_path_length_m is not None and facts.ee_path_length_m >= th.min_path_length_m:
        claims.add("stat:path_length")
        num(facts.ee_path_length_m, "length_m")
    if facts.physics_stability_score is not None and (
        facts.physics_stability_score < th.stability_low
    ):
        claims.add("stability:low")
        num(facts.physics_stability_score, "score")
    if facts.surface_friction is not None:
        if facts.surface_friction < th.friction_low:
            claims.add("friction:low")
            num(facts.surface_friction, "friction")
        elif facts.surface_friction > th.friction_high:
            claims.add("friction:high")
            num(facts.surface_friction, "friction")
    num(facts.object_mass_kg, "mass_kg")
    if facts.disturbance_force_n is not None and facts.disturbance_force_n >= th.min_disturbance_n:
        num(facts.disturbance_force_n, "force_n")
    return frozenset(claims)
