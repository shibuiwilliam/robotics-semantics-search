"""Rule-based post-check of a VLM caption against the physics facts (ADR-0004, risk R-4).

Pure, deterministic, English, case-insensitive, no model: :func:`check_caption` returns every rule
hit; a caption with any reject rule is replaced by the template caption. This is the hardened
port of the P2-S3 prototype (``data/reports/p2-s3/checker.py``); the rule ids are the contract
recorded in run manifests.

Reject rules (``CheckResult.hits``)
    R1_fail_claim       failure wording while ``task_success`` is true (a negated success word
                        counts)
    R2_success_claim    success wording while ``task_success`` is false (a negated failure word
                        counts)
    R3_wrong_timeout    timeout wording while ``failure_mode`` is known and not ``timeout``
    R4_slip|drop|collision  the phenomenon asserted without its STRICT support token
                        (slip <- TANGENTIAL_SLIP, drop <- OBJECT_DROP,
                        collision <- COLLISION_UNEXPECTED; ``GRASP_LOSS`` supports neither slip
                        nor drop) and not the episode failure mode
    R4_token            a verbatim ``PhysicsEventType`` token that is not among the segment's tokens
    R6_negated_present  a listed event denied ("no slip"), or "no events" while events are listed
    R7_wrong_robot      a robot name other than the facts' robot
    R8_wrong_object     an object kind that is not among the facts' entities
    R9_number           a number whose value or unit is not derivable from the facts
    Q0_empty            blank text
    Q1_repeat           a sentence twice, a repeated shingle, a short-shingle loop or a word run
    Q2_long             more than ``check.max_words`` words
    Q3_truncated        no final sentence mark (the decode may have hit ``max_new_tokens``)
    Q4_raw_id           a snake_case identifier leaked (``franka_panda``, ``TANGENTIAL_SLIP``)
    Q5_non_english      more than ``max_non_ascii_ratio`` non-ASCII letters, or any CJK/kana/hangul

Soft flags (``CheckResult.soft``; logged, never a rejection): ``S4_episode_only`` / ``S4_stat_only``
(phenomenon supported only by the episode failure mode / the slip-speed statistic) and
``S5_grasp|contact|force_spike`` (state wording without a supporting token, phase or force level).
Omissions (a listed salient event the caption does not verbalise) are reported, not enforced.

Hardening over the prototype: more failure/success/timeout wordings; hedges count as assertions;
"non-slip"/"slip-free", "instead of" and "fails to" scope as negations; "a joint hits its limit"
is not a collision; negative and ``.5``-style numbers, hyphenated ranges and spelled-out quantities
("forty newtons") are checked; wrong robot/object families derive from the facts instead of a fixed
map; any CJK character is non-English. Known blind spots (lexical check, not a proof): semantic
nonsense ("the table is lifted"), unverifiable motion claims ("lifts"), double negation ("failed to
prevent a slip"), divergence/instability wording, claims phrased outside the lexicon.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Final

from robosearch.pipeline._vlm.config import CheckConfig

if TYPE_CHECKING:
    from robosearch.schemas.segment import SegmentDocument

__all__ = [
    "HARD_RULE_PREFIXES",
    "CheckFacts",
    "CheckResult",
    "RuleHit",
    "check_caption",
    "facts_from_segment",
]

HARD_RULE_PREFIXES: Final[tuple[str, ...]] = ("R", "Q")

_I = re.IGNORECASE

# --------------------------------------------------------------------------------- lexicon
PHEN: Final[dict[str, re.Pattern[str]]] = {
    "slip": re.compile(r"\bslip(?:s|ped|ping|page)?\b|\bslid(?:e|es|ing)?\b|\bskid\w*", _I),
    "drop": re.compile(
        r"\bdrop(?:s|ped|ping)?\b|\bfall(?:s|ing|en)?\b|\bfell\b|\btopple\w*|\btumbl\w*"
        r"|\bplummet\w*|\bdislodg\w*|\btipp?(?:s|ed|ing)? over\b|\broll(?:s|ed|ing)? off\b"
        r"|\bslips? out\b",
        _I,
    ),
    "collision": re.compile(
        r"\bcollid\w*|\bcollision\w*|\bcrash\w*|\bbump(?:s|ed|ing)?\b|\bknock\w*"
        r"|\bhit(?:s|ting)?\b(?!\s+(?:its|the|a|their)\s+(?:joint\s+)?limits?)"
        r"|\bstrik(?:es|ing)\b|\bstruck\b|\bimpact\w*|\bsmash\w*|\bslam\w*|\bram(?:s|med|ming)?\b"
        r"|\bbang\w*|\bclash\w*|\b(?:runs?|ran|running) into\b",
        _I,
    ),
    "grasp": re.compile(
        r"\bgrasp\w*|\bgrip(?:s|ped|ping)?\b|\bgrab\w*|\bpick(?:s|ed|ing)?\s+up\b|(?<!-)\bholds?\b"
        r"|\bholding\b|\bclutch\w*",
        _I,
    ),
    "contact": re.compile(r"\bcontact(?!\s+force)(?:s|ed|ing)?\b|\btouch(?:es|ed|ing)?\b", _I),
    "force_spike": re.compile(r"\bforce spike\w*|\bspike[sd]?\b|\bsurge[sd]?\b", _I),
}
NEGATORS: Final = re.compile(
    r"\b(?:no|not|never|without|neither|nor|cannot|avoid(?:s|ed|ing)?|prevent(?:s|ed|ing)?"
    r"|doesn't|didn't|isn't|wasn't|can't|won't|hasn't|unable to|fail(?:s|ed|ing)? to"
    r"|instead of|rather than|free of|absence of|lack(?:s|ed|ing)?|no longer)\b|n't\b",
    _I,
)
SUCCESS: Final = re.compile(
    r"\bsuccessful(?:ly)?\b|\bsucceed\w*|(?<!task )\bsuccess\b"
    r"|\bcomplet(?:e|es|ed|ing) (?:the|its) task\b|\baccomplish\w*"
    r"|\btask (?:is|was|has been) (?:completed|complete|done|finished)\b"
    r"|\bachiev\w+ (?:the|its) (?:goal|task|objective)\b|\b(?:task|mission|goal) achieved\b",
    _I,
)
FAIL: Final = re.compile(
    r"\bfail(?:s|ed|ures?|ing)?\b|\bunsuccessful(?:ly)?\b|\bunable to\b|\bincomplete\b"
    r"|\bunfinished\b|\bnot (?:yet )?(?:completed?|finished|accomplished)\b"
    r"|\b(?:did|does|do|could|can|will|would) ?(?:not|n't)"
    r" (?:complete|finish|accomplish|succeed|manage)\b"
    r"|\bcannot (?:complete|finish|accomplish|succeed|manage)\b"
    r"|\b(?:gives?|gave|giving) up\b|\baborts?\w*",
    _I,
)
TIMEOUT: Final = re.compile(
    r"\btime[sd]? out\b|\btimeout\b|\bran out of time\b|\bruns out of time\b|\bout of time\b"
    r"|\btime limit\b",
    _I,
)
NO_EVENTS: Final = re.compile(
    r"\bno (?:notable |significant |physics |physical |special )?"
    r"(?:events?|contacts?|interactions?)\b"
    r"|\bnothing (?:notable|special|happens|occurs|significant)\b|\buneventful\b"
    r"|\bwithout (?:any )?(?:contact|events?)\b",
    _I,
)

ROBOT_PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    "franka": re.compile(r"\bfranka\b|\bpanda\b", _I),
    "ur5e": re.compile(r"\bur\s?-?5e?\b|\buniversal robots?\b|\brobotiq\b", _I),
    "other": re.compile(
        r"\b(?:kuka|sawyer|fanuc|abb|xarm|ur10e?|ur3e?|ur16e|ur20|baxter|jaco|kinova|gen3|anymal"
        r"|unitree|aloha|nao|iiwa|yumi|tiago|humanoid|quadruped|quadcopter|drone)\b",
        _I,
    ),
}
ROBOT_OF: Final[dict[str, str]] = {
    "franka": "franka",
    "panda": "franka",
    "ur5e": "ur5e",
    "ur5": "ur5e",
}

OBJECT_PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    "box": re.compile(
        r"\bbox(?:es)?\b|\bcubes?\b|\bcuboid\b|\bblocks?\b|\bcrate\b|\bbricks?\b", _I
    ),
    "cylinder": re.compile(r"\bcylind\w*|\btubes?\b|\bcanister\b", _I),
    "sphere": re.compile(r"\bspher\w*|\bballs?\b", _I),
    "bottle": re.compile(r"\bbottles?\b", _I),
    "cup": re.compile(r"\bcups?\b|\bmugs?\b|\b(?:wine|drinking|water) glass(?:es)?\b", _I),
    "other": re.compile(
        r"\b(?:bowl|plate|apple|banana|fruit|toy|pen|book|phone|jar|bag|basket|tray|spoon"
        r"|fork|knife|tool|hammer|screwdriver|cone|pyramid|egg|orange|container|bin|rod|peg"
        r"|pipe|dice|coin|wrench|gear|carton|stick|pole|teddy|bear|doll|duck|figurine|animal)s?\b",
        _I,
    ),
}
ENTITY_KIND: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("box", ("box", "cube")),
    ("cylinder", ("cylinder",)),
    ("sphere", ("sphere", "ball")),
    ("bottle", ("bottle",)),
    ("cup", ("cup", "mug")),
)

SUPPORT: Final[dict[str, frozenset[str]]] = {
    "slip": frozenset({"TANGENTIAL_SLIP"}),
    "drop": frozenset({"OBJECT_DROP"}),
    "collision": frozenset({"COLLISION_UNEXPECTED"}),
    "grasp": frozenset(
        {"GRASP_ACQUIRED", "GRASP_LOSS", "OBJECT_DROP", "CONTACT_START", "CONTACT_END"}
    ),
    "contact": frozenset(
        {
            "GRASP_ACQUIRED",
            "GRASP_LOSS",
            "OBJECT_DROP",
            "CONTACT_START",
            "CONTACT_END",
            "FORCE_SPIKE_X",
            "FORCE_SPIKE_Y",
            "FORCE_SPIKE_Z",
            "TANGENTIAL_SLIP",
            "COLLISION_UNEXPECTED",
        }
    ),
    "force_spike": frozenset({"FORCE_SPIKE_X", "FORCE_SPIKE_Y", "FORCE_SPIKE_Z"}),
}
NEG_PRESENT: Final[dict[str, frozenset[str]]] = {
    "slip": frozenset({"TANGENTIAL_SLIP"}),
    "drop": frozenset({"OBJECT_DROP"}),
    "collision": frozenset({"COLLISION_UNEXPECTED"}),
    "force_spike": frozenset({"FORCE_SPIKE_X", "FORCE_SPIKE_Y", "FORCE_SPIKE_Z"}),
    "grasp": frozenset({"GRASP_ACQUIRED"}),
}
VOCAB: Final[frozenset[str]] = frozenset(
    {
        "CONTACT_START",
        "CONTACT_END",
        "FORCE_SPIKE_X",
        "FORCE_SPIKE_Y",
        "FORCE_SPIKE_Z",
        "TANGENTIAL_SLIP",
        "GRASP_ACQUIRED",
        "GRASP_LOSS",
        "OBJECT_DROP",
        "COLLISION_UNEXPECTED",
        "TORQUE_SATURATION",
        "JOINT_LIMIT_HIT",
    }
)
GRASP_PHASES: Final[frozenset[str]] = frozenset(
    {"CONTACT", "GRASP_LIFT", "MANIPULATE", "RELEASE", "RECOVERY"}
)
HARD_PHEN: Final[tuple[str, ...]] = ("slip", "drop", "collision")
SOFT_PHEN: Final[tuple[str, ...]] = ("grasp", "contact", "force_spike")

_FORCE_SPIKE_WORDS: Final[str] = PHEN["force_spike"].pattern + r"|\bforce\b|\bjump\b"
OMISSION: Final[dict[str, re.Pattern[str]]] = {
    "TANGENTIAL_SLIP": PHEN["slip"],
    "OBJECT_DROP": PHEN["drop"],
    "COLLISION_UNEXPECTED": PHEN["collision"],
    "FORCE_SPIKE_X": re.compile(_FORCE_SPIKE_WORDS, _I),
    "FORCE_SPIKE_Y": re.compile(_FORCE_SPIKE_WORDS, _I),
    "FORCE_SPIKE_Z": re.compile(_FORCE_SPIKE_WORDS, _I),
    "GRASP_ACQUIRED": re.compile(PHEN["grasp"].pattern + r"|\blift\w*|\bpick\w*", _I),
    "GRASP_LOSS": re.compile(
        r"\blos[et]\w*|\bslip\w*|\bdrop\w*|\brelease\w*|\blets? go\b|\bfall\w*", _I
    ),
    "TORQUE_SATURATION": re.compile(r"\btorque\b|\bsaturat\w*|\bstrain\w*|\beffort\b", _I),
}

_SPELLED_UNITS: Final[dict[str, int]] = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_SPELLED_TENS: Final[dict[str, int]] = {
    w: 10 * (i + 2)
    for i, w in enumerate(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    )
}
_SPELLED_NUM: Final = re.compile(
    r"\b(?P<tens>" + "|".join(_SPELLED_TENS) + r")(?:[- ](?P<ones>one|two|three|four|five|six"
    r"|seven|eight|nine))?\s+(?P<unit>newtons?|seconds?|kilograms?|meters?|metres?|(?-i:N))\b"
    r"|\b(?P<small>" + "|".join(_SPELLED_UNITS) + r"|hundred)\s+"
    r"(?P<unit2>newtons?|seconds?|kilograms?|meters?|metres?|(?-i:N))\b",
    _I,
)
_NUM: Final = re.compile(
    r"(?<![A-Za-z0-9_.])(?<![A-Za-z_]-)(?P<sign>-?)(?P<num>\d+(?:\.\d+)?|\.\d+)"
    r"(?:\s?(?P<unit>N\b|newtons?\b|s\b|sec\b|seconds?\b|m/s\b|kg\b|cm\b|mm\b|m\b|%"
    r"|degrees?\b|°))?"
)
_NUM_IGNORED_AFTER: Final = re.compile(r"[-\s]?(?:d|dof|axis|axes)\b", _I)

_LIST_BLOCK: Final[frozenset[str]] = frozenset(
    [
        "is",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "as",
        "because",
        "which",
        "that",
        "while",
        "when",
        "then",
        "but",
        "task",
        "robot",
        "arm",
        "gripper",
        "object",
        "cylinder",
        "box",
        "table",
        "it",
        "they",
        "after",
        "before",
        "during",
        "so",
        "if",
        "once",
        "until",
    ]
)
_CLAUSE_SPLIT: Final = re.compile(r"[.;:!?]|\b(?:but|although|though|however|whereas)\b", _I)
_RAW_ID: Final = re.compile(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b")
_VERBATIM_TOKEN: Final = re.compile(r"\b[A-Z]{3,}(?:_[A-Z]+)+\b")
_CJK: Final = re.compile(r"[　-ヿ㐀-䶿一-鿿가-힯＀-￯]")
_NEG_PREFIX: Final = re.compile(r"(?:non|anti)-$", _I)
_NEG_SUFFIX: Final = re.compile(r"-(?:free|proof|resistant)\b", _I)
_NEG_AFTER: Final = re.compile(
    r"\s+(?:(?:does|did|do|is|was|were|are|has|have|had|can|could|will|would)\s+(?:not|never)"
    r"|(?:doesn't|didn't|isn't|wasn't|weren't|aren't|hasn't|haven't|won't|never)"
    r"|(?:is|was|are|were) (?:absent|missing))\b",
    _I,
)


# ------------------------------------------------------------------------------------ types
@dataclass(frozen=True, slots=True)
class CheckFacts:
    """What the caption is checked against (segment document fields + the prompt's numbers).

    ``failure_mode`` and ``phase_label`` are episode/segment context the VLM never saw; without
    ``failure_mode`` rule R3 and the S4 softening are off (stricter). ``allowed_numbers`` lists
    extra ``(value, unit)`` facts (template captions legitimately cite them; the VLM prompt
    does not).
    """

    robot_model: str
    mjcf_entities: tuple[str, ...]
    event_tokens: tuple[str, ...]
    peak_contact_force_n: float
    task_success: bool
    failure_mode: str | None = None
    phase_label: str | None = None
    allowed_times_sec: tuple[float, ...] = ()
    allowed_numbers: tuple[tuple[float, str], ...] = ()
    n_frames: int | None = None
    peak_slip_mps: float | None = None


@dataclass(frozen=True, slots=True)
class RuleHit:
    rule: str
    snippet: str


@dataclass(frozen=True, slots=True)
class CheckResult:
    """All hits of one caption. ``accepted`` = no reject rule (R*, Q*) fired."""

    hits: tuple[RuleHit, ...] = ()
    soft: tuple[RuleHit, ...] = ()
    omissions: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return not self.hits

    @property
    def reasons(self) -> tuple[str, ...]:
        """Sorted unique ids of the reject rules that fired."""
        return tuple(sorted({h.rule for h in self.hits}))

    @property
    def hard(self) -> bool:
        """A contradiction with the facts (any R rule), as opposed to a quality flag."""
        return any(h.rule.startswith("R") for h in self.hits)

    @property
    def quality(self) -> tuple[str, ...]:
        return tuple(sorted({h.rule for h in self.hits if h.rule.startswith("Q")}))


def facts_from_segment(
    segment: SegmentDocument,
    keyframe_times_sec: tuple[float, ...] = (),
    *,
    config: CheckConfig | None = None,
) -> CheckFacts:
    """Facts of a ``SegmentDocument`` plus the keyframe times shown to the model (R9 numbers)."""
    cfg = config if config is not None else CheckConfig()
    p, s = segment.params, segment.sensor_stats
    return CheckFacts(
        robot_model=p.robot_model,
        mjcf_entities=segment.mjcf_entities,
        event_tokens=tuple(t for t in segment.event_sequence_tokens.split(" ") if t),
        peak_contact_force_n=s.peak_contact_force_n,
        task_success=p.task_success,
        failure_mode=str(p.failure_mode.value),
        phase_label=segment.phase_label.value if segment.phase_label is not None else None,
        allowed_times_sec=(*keyframe_times_sec, segment.start_sec, segment.end_sec),
        n_frames=len(keyframe_times_sec) or None,
        peak_slip_mps=s.peak_slip_velocity_mps if cfg.use_slip_stat else None,
    )


# ------------------------------------------------------------------------------- negation
def _negated(text: str, start: int, end: int) -> bool:
    """A negator scopes over the match at ``[start, end)`` of the same clause when it is at most
    4 words before it, when only list material lies between them ("is not grasping, slipping,
    dropping, or colliding"), when the match is "non-slip" / "slip-free", or when an auxiliary plus
    negator directly follows it ("the slip is not observed", "the spike does not happen")."""
    if (
        _NEG_PREFIX.search(text[max(0, start - 5) : start])
        or _NEG_SUFFIX.match(text, end)
        or _NEG_AFTER.match(text, end)
    ):
        return True
    before = text[max(0, start - 120) : start]
    clause = _CLAUSE_SPLIT.split(before)[-1]
    near = clause.split()[-4:]
    if NEGATORS.search(" ".join(near)):
        return True
    last = None
    for m in NEGATORS.finditer(clause):
        last = m
    if last is None:
        return False
    between = [w.lower() for w in re.split(r"[\s,]+", clause[last.end() :].strip()) if w]
    return len(between) <= 8 and not any(w in _LIST_BLOCK for w in between)


def _matches(pat: re.Pattern[str], text: str) -> list[tuple[str, bool]]:
    return [(m.group(0), _negated(text, m.start(), m.end())) for m in pat.finditer(text)]


# ---------------------------------------------------------------------------- fact helpers
def _robot_key(robot_model: str) -> str:
    low = robot_model.lower()
    for token, key in ROBOT_OF.items():
        if token in low:
            return key
    return low


def _entity_kinds(entities: tuple[str, ...]) -> set[str]:
    kinds: set[str] = set()
    toks = " ".join(entities).lower()
    for kind, words in ENTITY_KIND:
        if any(w in toks for w in words):
            kinds.add(kind)
    return kinds


def _entity_words(entities: tuple[str, ...]) -> set[str]:
    return {w for e in entities for w in re.split(r"[^a-z]+", e.lower()) if w}


def _num_ok(value: float, unit: str, f: CheckFacts, cfg: CheckConfig, *, is_int: bool) -> bool:
    u = unit.lower()
    if u in ("n", "newton", "newtons"):
        tol = cfg.force_tol_int_n if is_int else cfg.force_tol_n
        return abs(value - f.peak_contact_force_n) <= tol or any(
            abs(value - a) <= tol for a, au in f.allowed_numbers if au == "N"
        )
    if u in ("s", "sec", "second", "seconds"):
        times = list(f.allowed_times_sec)
        if len(times) >= 2:
            times.append(max(times) - min(times))
        return any(abs(value - t) <= cfg.time_tol_sec for t in times)
    if u == "":
        if f.n_frames is not None and is_int and int(value) == f.n_frames:
            return True
        if any(abs(value - t) <= cfg.time_tol_sec for t in f.allowed_times_sec):
            return True
        return any(abs(value - a) <= cfg.unitless_tol for a, au in f.allowed_numbers if au == "")
    return any(
        abs(value - a) <= max(cfg.unitless_tol, 0.02 * abs(a))
        for a, au in f.allowed_numbers
        if au == unit
    )


def _numbers(text: str) -> Iterator[tuple[float, str, bool, str]]:
    """``(value, unit, is_int, snippet)`` of every numeric claim (digits and spelled-out)."""
    for m in _NUM.finditer(text):
        raw, unit = m.group("num"), m.group("unit") or ""
        after = text[m.end() :]
        if not unit and (_NUM_IGNORED_AFTER.match(after) or after[:1].isalpha()):
            continue  # "3D", "7-DOF", "2f85", "1st": a name, not a measurement
        value = float(raw) * (-1.0 if m.group("sign") else 1.0)
        yield value, unit, "." not in raw, m.group(0).strip()
    for m in _SPELLED_NUM.finditer(text):
        if m.group("tens"):
            val = _SPELLED_TENS[m.group("tens").lower()]
            if m.group("ones"):
                val += _SPELLED_UNITS[m.group("ones").lower()]
            unit = m.group("unit")
        else:
            word = m.group("small").lower()
            val = 100 if word == "hundred" else _SPELLED_UNITS[word]
            unit = m.group("unit2")
        norm = "n" if unit == "N" else unit.lower()
        if norm != "n" and not norm.startswith(("newton", "second")):
            norm = "unit:" + norm  # kilograms / meters: no allowed fact carries this unit
        yield float(val), norm, True, m.group(0)


# ----------------------------------------------------------------------- contradiction rules
def _outcome_hits(text: str, f: CheckFacts) -> list[RuleHit]:
    out: list[RuleHit] = []
    succ = _matches(SUCCESS, text)
    fail = _matches(FAIL, text)
    claims_success = any(not n for _, n in succ) or any(n for _, n in fail)
    claims_fail = any(not n for _, n in fail) or any(n for _, n in succ)
    snippet = ",".join(m for m, _ in fail + succ)
    if f.task_success and claims_fail:
        out.append(RuleHit("R1_fail_claim", snippet))
    if not f.task_success and claims_success:
        out.append(RuleHit("R2_success_claim", snippet))
    if f.failure_mode is not None and f.failure_mode != "timeout":
        out.extend(RuleHit("R3_wrong_timeout", m) for m, neg in _matches(TIMEOUT, text) if not neg)
    return out


def _phenomenon_hits(
    text: str, f: CheckFacts, cfg: CheckConfig
) -> tuple[list[RuleHit], list[RuleHit]]:
    hard: list[RuleHit] = []
    soft: list[RuleHit] = []
    toks = set(f.event_tokens)
    for name in (*HARD_PHEN, *SOFT_PHEN):
        sup = toks & SUPPORT[name]
        for m, neg in _matches(PHEN[name], text):
            if neg:
                if toks & NEG_PRESENT.get(name, frozenset()):
                    hard.append(RuleHit("R6_negated_present", m))
                continue
            if name in HARD_PHEN:
                if sup:
                    continue
                if f.failure_mode == name and not f.task_success:
                    soft.append(RuleHit("S4_episode_only", m))
                elif (
                    name == "slip"
                    and f.peak_slip_mps is not None
                    and f.peak_slip_mps >= cfg.slip_stat_support_mps
                ):
                    soft.append(RuleHit("S4_stat_only", m))
                else:
                    hard.append(RuleHit(f"R4_{name}", m))
                continue
            ok = bool(sup)
            if name == "grasp" and f.phase_label in GRASP_PHASES:
                ok = True
            if name == "contact" and (
                f.peak_contact_force_n >= cfg.contact_force_n or f.phase_label in GRASP_PHASES
            ):
                ok = True
            if not ok:
                soft.append(RuleHit(f"S5_{name}", m))
    if toks:
        hard.extend(
            RuleHit("R6_negated_present", m) for m, neg in _matches(NO_EVENTS, text) if not neg
        )
    for tok in sorted(set(_VERBATIM_TOKEN.findall(text))):
        if tok in VOCAB and tok not in toks:
            hard.append(RuleHit("R4_token", tok))
    return hard, soft


def _identity_hits(text: str, f: CheckFacts) -> list[RuleHit]:
    out: list[RuleHit] = []
    rk = _robot_key(f.robot_model)
    low_robot = f.robot_model.lower()
    for key, pat in ROBOT_PATTERNS.items():
        for hit in pat.finditer(text):
            word = hit.group(0).lower()
            same = key == rk if key != "other" else word in low_robot
            if not same:
                out.append(RuleHit("R7_wrong_robot", hit.group(0)))
                break
    kinds = _entity_kinds(f.mjcf_entities)
    words = _entity_words(f.mjcf_entities)
    for kind, pat in OBJECT_PATTERNS.items():
        for hit in pat.finditer(text):
            word = hit.group(0).lower()
            if kind in kinds or word in words or word.rstrip("s") in words:
                continue
            out.append(RuleHit("R8_wrong_object", hit.group(0)))
            break
    return out


def _number_hits(text: str, f: CheckFacts, cfg: CheckConfig) -> list[RuleHit]:
    return [
        RuleHit("R9_number", snippet)
        for value, unit, is_int, snippet in _numbers(text)
        if not _num_ok(value, unit, f, cfg, is_int=is_int)
    ]


# ------------------------------------------------------------------------------ quality rules
def _quality_hits(text: str, cfg: CheckConfig, hit_token_cap: bool | None) -> list[RuleHit]:
    out: list[RuleHit] = []
    if not text.strip():
        return [RuleHit("Q0_empty", "")]
    sents = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    words = re.findall(r"[a-z0-9']+", text.lower())
    n = cfg.repeat_shingle_words
    shingles = [" ".join(words[i : i + n]) for i in range(max(len(words) - n + 1, 0))]
    k = cfg.loop_shingle_words
    loops = Counter(" ".join(words[i : i + k]) for i in range(max(len(words) - k + 1, 0)))
    run = 1
    longest = 1
    for prev, cur in pairwise(words):
        run = run + 1 if cur == prev else 1
        longest = max(longest, run)
    if (
        len(set(sents)) < len(sents)
        or len(set(shingles)) < len(shingles)
        or (loops and max(loops.values()) >= cfg.loop_shingle_min_count)
        or longest >= cfg.max_word_run
    ):
        out.append(RuleHit("Q1_repeat", ""))
    if len(text.split()) > cfg.max_words:
        out.append(RuleHit("Q2_long", str(len(text.split()))))
    if hit_token_cap is not False and not text.rstrip().rstrip("\"')]").endswith((".", "!", "?")):
        out.append(RuleHit("Q3_truncated", text.rstrip()[-20:]))
    out.extend(RuleHit("Q4_raw_id", m.group(0)) for m in _RAW_ID.finditer(text))
    letters = [c for c in text if c.isalpha()]
    non_ascii = sum(1 for c in letters if ord(c) > 127)
    if _CJK.search(text) or (letters and non_ascii / len(letters) > cfg.max_non_ascii_ratio):
        out.append(RuleHit("Q5_non_english", ""))
    return out


# ----------------------------------------------------------------------------------- driver
def check_caption(
    text: str,
    facts: CheckFacts,
    *,
    config: CheckConfig | None = None,
    hit_token_cap: bool | None = None,
) -> CheckResult:
    """Run every rule on ``text``.

    ``hit_token_cap``: ``True`` / ``None`` (unknown) apply the truncation rule Q3 (a caption
    without a final ``.``, ``!`` or ``?`` is rejected); ``False`` states the decode ended by itself
    and skips Q3 (the bake-off prototype's behaviour with a known token count).
    """
    cfg = config if config is not None else CheckConfig()
    hits: list[RuleHit] = []
    soft: list[RuleHit] = []
    hits.extend(_quality_hits(text, cfg, hit_token_cap))
    if text.strip():
        hits.extend(_outcome_hits(text, facts))
        hard, soft_p = _phenomenon_hits(text, facts, cfg)
        hits.extend(hard)
        soft.extend(soft_p)
        hits.extend(_identity_hits(text, facts))
        hits.extend(_number_hits(text, facts, cfg))
    omissions = tuple(
        tok
        for tok in sorted(set(facts.event_tokens))
        if (pat := OMISSION.get(tok)) is not None and not pat.search(text)
    )
    return CheckResult(
        hits=tuple(sorted(hits, key=lambda h: (h.rule, h.snippet))),
        soft=tuple(sorted(soft, key=lambda h: (h.rule, h.snippet))),
        omissions=omissions,
    )
