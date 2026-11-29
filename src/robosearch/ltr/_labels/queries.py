"""Tier 1 query generation: "query = an episode/segment or a mutated variant of it".

L5 (``ltr``). :func:`generate_queries` derives, per ranking profile, a configurable number of typed
:class:`LabeledQuery` records from the ground-truth scenarios of a corpus table. Everything is a
function of ``(table, config, seed)``: an explicit ``np.random.Generator`` per profile
(``default_rng([seed, profile_index])``), no global RNG, no clock.

Query kinds
-----------
* ``scene_discovery`` / ``text``: an English or Japanese request built from the seed segment's
  facts (robot, object shape, outcome, phase, GT events) with wording that deliberately differs
  from ``pipeline/captioner_template`` (paraphrase pools below; the captions say "Contact starts,
  then ...", "The episode succeeds", "fails due to ..."). Optional flavour words (heavy / light,
  slippery / grippy) are consistent with the seed's parameters but never change the label.
* ``sensor_anomaly_debug`` / ``event``, ``waveform``, ``event_waveform``: an event phrase (a
  subsequence of the seed segment's GT event sequence) and / or a 50 Hz canonical waveform cut
  from the seed segment and mutated (time-warp 0.8-1.25x, noise, small amplitude scale; see
  :func:`materialize_waveform`), so an exact-match method (DTW) is needed. The intent always keeps
  the full GT signature (what the label reads), whatever the exposed query shows.
* ``training_data_mining`` / ``demo``: a request for clean, diverse demonstrations with optional
  robot / task / object constraints.
* ``sim_config_match`` / ``params``: parameter targets (mass, friction, robot model, ctrl mode,
  task type) taken from a seed episode and perturbed (log-normal mass, additive friction), keys
  from ``schemas.ltr.PARAM_TARGET_FEATURES``; optionally a hard robot filter and a text rendering.

Seeds are drawn stratified (by scenario family) and without replacement while a stratum has unused
segments, so rare families (timeouts, collisions) are represented. A query inherits the split of its
seed episode (``tier1_splits``).

A query's content hash covers everything but ``query_id`` / ``content_hash``; ``query_id`` is
``t1-<profile abbreviation>-<hash prefix>``, so it is stable across runs and corpus orderings.
``query_hash`` is the project's ``query_hash_of(text)`` for judge-label compatibility.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictFloat,
    StrictStr,
    model_validator,
)

from robosearch.ltr._labels.tier1_config import Tier1Config
from robosearch.ltr._labels.tier1_splits import Split, episode_fold, split_name
from robosearch.ltr._labels.tier1_table import SegmentFacts, SegmentTable
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.feature_log import query_hash_of
from robosearch.schemas.ltr import PARAM_TARGET_FEATURES, RankingProfile
from robosearch.schemas.search import RangeFilter

if TYPE_CHECKING:
    from robosearch.storage.lake_paths import LakePaths

__all__ = [
    "EventPhrase",
    "LabeledQuery",
    "QueryIntent",
    "WaveformSpec",
    "generate_queries",
    "materialize_waveform",
    "read_waveform_source",
]

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
Lang = Literal["en", "ja"]
QueryKind = str

_ABBREV: Final[dict[RankingProfile, str]] = {
    RankingProfile.scene_discovery: "sd",
    RankingProfile.sensor_anomaly_debug: "sa",
    RankingProfile.training_data_mining: "tm",
    RankingProfile.sim_config_match: "sc",
}
_MAX_SEED: Final[int] = 2**31 - 1
_N_CANON: Final[int] = 16


# ----------------------------------------------------------------------------------- records
class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EventPhrase(_Frozen):
    """The exposed event query (maps onto ``schemas.search.EventQuery``)."""

    tokens: tuple[str, ...] = Field(min_length=1)
    max_gap: int = Field(ge=0)
    ordered: bool = True

    @model_validator(mode="after")
    def _valid_tokens(self) -> EventPhrase:
        valid = {e.value for e in PhysicsEventType}
        bad = [t for t in self.tokens if t not in valid]
        if bad:
            raise ValueError(f"unknown event tokens: {bad}")
        return self


class WaveformSpec(_Frozen):
    """A waveform query: the seed segment's 50 Hz canonical cut plus its mutation recipe.

    ``materialize_waveform(spec, source)`` turns it into the array; ``read_waveform_source``
    reads the source cut from the lake. The recipe (not the array) is part of the query identity.
    """

    episode_id: str = Field(min_length=1)
    segment_id: str = Field(min_length=1)
    start_sec: FiniteFloat = Field(ge=0.0)
    end_sec: FiniteFloat
    time_warp: FiniteFloat = Field(gt=0.0)  # resampling factor of the length (0.8-1.25)
    noise_rel: FiniteFloat = Field(ge=0.0)  # noise std / per-channel std of the cut
    amp_scale: FiniteFloat = Field(gt=0.0)
    seed: int = Field(ge=0, le=_MAX_SEED)

    @model_validator(mode="after")
    def _interval(self) -> WaveformSpec:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        return self


class QueryIntent(_Frozen):
    """The ground-truth facts a query asks for: the ONLY query-side input of the label rules.

    ``None`` / empty = not mentioned (never restricts a match). ``event_tokens`` is the GT event
    signature (for ``sensor_anomaly_debug`` always the seed's, even for waveform-only queries).
    """

    robot_model: str | None = None
    task_type: str | None = None
    ctrl_mode: str | None = None
    object_shape: str | None = None
    failure_mode: str | None = None
    phase_label: str | None = None
    event_tokens: tuple[str, ...] = ()
    object_mass_kg: FiniteFloat | None = Field(default=None, gt=0.0)
    surface_friction: FiniteFloat | None = Field(default=None, ge=0.0)


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


class LabeledQuery(_Frozen):
    """One Tier 1 query (see the module docstring); build with :meth:`build`."""

    query_id: str = Field(min_length=1)
    profile: RankingProfile
    kind: str = Field(min_length=1)
    lang: Lang | None = None
    text: str | None = Field(default=None, min_length=1)
    query_hash: str | None = None
    event_query: EventPhrase | None = None
    waveform: WaveformSpec | None = None
    param_targets: dict[str, StrictFloat | StrictStr] = Field(default_factory=lambda: {})
    hard_filters: tuple[RangeFilter, ...] = ()
    intent: QueryIntent
    seed_episode_id: str = Field(min_length=1)
    seed_segment_id: str = Field(min_length=1)
    family_key: str = ""
    split: Split
    fold: int = Field(ge=0)
    ordinal: int = Field(ge=0)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _consistent(self) -> LabeledQuery:
        if self.text is not None and self.query_hash != query_hash_of(self.text):
            raise ValueError("query_hash does not match the text")
        if self.text is None and self.query_hash is not None:
            raise ValueError("query_hash without text")
        for key in self.param_targets:
            if key not in PARAM_TARGET_FEATURES:
                raise ValueError(f"unknown param target {key!r}")
        expected = self.compute_content_hash()
        if self.content_hash != expected:
            raise ValueError("content_hash does not match the query content")
        if self.query_id != f"t1-{_ABBREV[self.profile]}-{expected[:16]}":
            raise ValueError("query_id does not match the content hash")
        return self

    def compute_content_hash(self) -> str:
        """sha256 over the canonical JSON of every field except ``query_id`` / ``content_hash``."""
        payload = self.model_dump(mode="json", exclude={"query_id", "content_hash"})
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    @classmethod
    def build(
        cls,
        *,
        profile: RankingProfile,
        kind: str,
        intent: QueryIntent,
        seed_episode_id: str,
        seed_segment_id: str,
        split: Split,
        fold: int,
        ordinal: int,
        lang: Lang | None = None,
        text: str | None = None,
        event_query: EventPhrase | None = None,
        waveform: WaveformSpec | None = None,
        param_targets: dict[str, float | str] | None = None,
        hard_filters: Sequence[RangeFilter] = (),
        family_key: str = "",
    ) -> LabeledQuery:
        """Construct a query and fill ``query_hash``, ``content_hash`` and ``query_id``."""
        draft: dict[str, Any] = {
            "profile": profile,
            "kind": kind,
            "lang": lang,
            "text": text,
            "query_hash": None if text is None else query_hash_of(text),
            "event_query": event_query,
            "waveform": waveform,
            "param_targets": dict(param_targets or {}),
            "hard_filters": tuple(hard_filters),
            "intent": intent,
            "seed_episode_id": seed_episode_id,
            "seed_segment_id": seed_segment_id,
            "family_key": family_key,
            "split": split,
            "fold": fold,
            "ordinal": ordinal,
        }
        probe = cls.model_construct(query_id="x", content_hash="0" * 64, **draft)
        digest = probe.compute_content_hash()
        return cls(query_id=f"t1-{_ABBREV[profile]}-{digest[:16]}", content_hash=digest, **draft)


# ------------------------------------------------------------------------------- text pools
_ROBOT_EN: Final[dict[str, tuple[str, ...]]] = {
    "franka": ("the Franka arm", "a Panda manipulator", "the 7-axis Franka robot"),
    "ur5e": ("the UR5e arm", "a Universal Robots UR5e", "the UR5e with its two-finger gripper"),
}
_ROBOT_JA: Final[dict[str, tuple[str, ...]]] = {
    "franka": ("Franka製アーム", "パンダ型のロボットアーム", "フランカのマニピュレータ"),
    "ur5e": ("UR5eアーム", "ユニバーサルロボットのUR5e", "UR5eロボット"),
}
_SHAPE_EN: Final[dict[str, tuple[str, ...]]] = {
    "cylinder": ("a cylindrical part", "a round can-like object", "a tube-shaped item"),
    "box": ("a cuboid block", "a rectangular box-like item", "a boxy crate"),
}
_SHAPE_JA: Final[dict[str, tuple[str, ...]]] = {
    "cylinder": ("円筒形の部品", "筒状の物体", "缶のような丸い物体"),
    "box": ("直方体のブロック", "箱型の物体", "四角い箱状の部品"),
}
_OUTCOME_EN: Final[dict[str, tuple[str, ...]]] = {
    "none": ("ends in a clean success", "gets the job done without trouble", "goes through fine"),
    "slip": (
        "lets the object slide out of the fingers",
        "loses the part because it slides away",
        "gives up the item when the grip slides",
    ),
    "drop": (
        "lets the part fall onto the table",
        "ends with the item tumbling down",
        "lets go of the object mid-carry",
    ),
    "collision": (
        "runs into something it should not touch",
        "bumps into an obstacle by accident",
        "ends with an unplanned crash",
    ),
    "timeout": (
        "runs out of time before finishing",
        "never completes within the time limit",
        "stalls until the clock runs out",
    ),
    "divergence": ("blows up numerically", "goes unstable and is aborted"),
}
_OUTCOME_JA: Final[dict[str, tuple[str, ...]]] = {
    "none": ("最後まで問題なく進む", "うまくやり遂げる"),
    "slip": ("物体が指からずれ落ちる", "つかんだ物がすべって抜ける"),
    "drop": ("持ち上げた物を取り落とす", "運搬中に物が机に落ちる"),
    "collision": ("意図しないものにぶつかる", "予期せぬ接触事故を起こす"),
    "timeout": ("制限時間内に終わらない", "時間切れまで動作が完了しない"),
    "divergence": ("計算が破綻して中断される", "不安定になって打ち切られる"),
}
_PHASE_EN: Final[dict[str, tuple[str, ...]]] = {
    "APPROACH": ("while the gripper is reaching toward the object", "during the approach"),
    "CONTACT": ("as the fingers first touch the object", "right at first touch"),
    "GRASP_LIFT": ("while lifting the held item", "as the object gets picked up"),
    "MANIPULATE": ("while carrying the item around", "during the transport"),
    "RELEASE": ("when the hand lets go", "during the letting-go stage"),
    "RECOVERY": ("while trying to recover from trouble", "in the recovery stage"),
}
_PHASE_JA: Final[dict[str, tuple[str, ...]]] = {
    "APPROACH": ("対象へ近づいている最中", "リーチ動作の途中"),
    "CONTACT": ("指が物に触れた瞬間", "最初に接触する場面"),
    "GRASP_LIFT": ("握って持ち上げている間", "物を拾い上げる場面"),
    "MANIPULATE": ("運んでいる最中", "物を動かしている間"),
    "RELEASE": ("手を放す場面", "解放の段階"),
    "RECOVERY": ("トラブルから立て直す場面", "リカバリ動作の途中"),
}
_EVENT_NARR_EN: Final[dict[str, str]] = {
    "CONTACT_START": "the first touch",
    "CONTACT_END": "the touch ending",
    "FORCE_SPIKE_X": "a sudden sideways force jump",
    "FORCE_SPIKE_Y": "a sudden lateral force jump",
    "FORCE_SPIKE_Z": "a sudden vertical force jump",
    "TANGENTIAL_SLIP": "sliding at the contact",
    "GRASP_ACQUIRED": "a secure hold forming",
    "GRASP_LOSS": "the hold being lost",
    "OBJECT_DROP": "the item falling",
    "COLLISION_UNEXPECTED": "an unplanned crash",
    "TORQUE_SATURATION": "motors hitting their torque ceiling",
    "JOINT_LIMIT_HIT": "a joint reaching its end stop",
}
_EVENT_NARR_JA: Final[dict[str, str]] = {
    "CONTACT_START": "最初の接触",
    "CONTACT_END": "接触の終わり",
    "FORCE_SPIKE_X": "横方向の急な力の増加",
    "FORCE_SPIKE_Y": "左右方向の急な力の増加",
    "FORCE_SPIKE_Z": "垂直方向の急な力の増加",
    "TANGENTIAL_SLIP": "接触面での滑り",
    "GRASP_ACQUIRED": "しっかりした把持の成立",
    "GRASP_LOSS": "把持の喪失",
    "OBJECT_DROP": "物の落下",
    "COLLISION_UNEXPECTED": "想定外の衝突",
    "TORQUE_SATURATION": "モータのトルク上限到達",
    "JOINT_LIMIT_HIT": "関節の可動限界到達",
}
# Event phrases of sensor_anomaly_debug queries use the router glossary's wording (gold queries).
_EVENT_PHRASE_EN: Final[dict[str, str]] = {
    "CONTACT_START": "contact start",
    "CONTACT_END": "contact end",
    "FORCE_SPIKE_X": "force spike in x",
    "FORCE_SPIKE_Y": "force spike in y",
    "FORCE_SPIKE_Z": "force spike",
    "TANGENTIAL_SLIP": "slip",
    "GRASP_ACQUIRED": "grasp acquired",
    "GRASP_LOSS": "grasp loss",
    "OBJECT_DROP": "object drop",
    "COLLISION_UNEXPECTED": "unexpected collision",
    "TORQUE_SATURATION": "torque saturation",
    "JOINT_LIMIT_HIT": "joint limit hit",
}
_EVENT_PHRASE_JA: Final[dict[str, str]] = {
    "CONTACT_START": "接触開始",
    "CONTACT_END": "接触終了",
    "FORCE_SPIKE_X": "X方向の力覚スパイク",
    "FORCE_SPIKE_Y": "Y方向の力覚スパイク",
    "FORCE_SPIKE_Z": "力覚スパイク",
    "TANGENTIAL_SLIP": "滑り",
    "GRASP_ACQUIRED": "把持成立",
    "GRASP_LOSS": "把持喪失",
    "OBJECT_DROP": "物体の落下",
    "COLLISION_UNEXPECTED": "予期しない衝突",
    "TORQUE_SATURATION": "トルク飽和",
    "JOINT_LIMIT_HIT": "関節限界",
}
_TASK_EN: Final[dict[str, str]] = {
    "pick_and_place": "pick-and-place",
    "lift_and_hold_with_disturbance": "lift-and-hold-under-disturbance",
}
_TASK_JA: Final[dict[str, str]] = {
    "pick_and_place": "ピックアンドプレース",
    "lift_and_hold_with_disturbance": "外乱下でのリフト保持",
}


def _robot_key(model: str) -> str | None:
    low = model.lower()
    if "franka" in low or "panda" in low:
        return "franka"
    if "ur5e" in low:
        return "ur5e"
    return None


class _Draw:
    """Thin helper over a Generator: indexed choice and Bernoulli draws."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def chance(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def pick[T](self, options: Sequence[T]) -> T:
        return options[int(self.rng.integers(len(options)))]

    def uniform(self, lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * self.rng.random())


def _robot_phrase(d: _Draw, model: str | None, lang: Lang) -> str:
    pools = _ROBOT_EN if lang == "en" else _ROBOT_JA
    if model is None:
        return "a robot arm" if lang == "en" else "ロボットアーム"
    key = _robot_key(model)
    return d.pick(pools[key]) if key is not None else model.replace("_", " ")


def _shape_phrase(d: _Draw, shape: str | None, lang: Lang) -> str:
    pools = _SHAPE_EN if lang == "en" else _SHAPE_JA
    if shape is None:
        return "an object" if lang == "en" else "物体"
    pool = pools.get(shape)
    if pool is not None:
        return d.pick(pool)
    return f"a {shape}" if lang == "en" else shape


def _join_en(parts: Sequence[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _scene_text(d: _Draw, intent: QueryIntent, lang: Lang, flavour: str | None) -> str:
    outcome_pool = (_OUTCOME_EN if lang == "en" else _OUTCOME_JA).get(intent.failure_mode or "")
    robot = _robot_phrase(d, intent.robot_model, lang)
    shape = _shape_phrase(d, intent.object_shape, lang)
    outcome = d.pick(outcome_pool) if outcome_pool else ""
    phase = ""
    if intent.phase_label is not None:
        pool = (_PHASE_EN if lang == "en" else _PHASE_JA).get(intent.phase_label)
        phase = d.pick(pool) if pool else ""
    events = [
        (_EVENT_NARR_EN if lang == "en" else _EVENT_NARR_JA).get(t, t) for t in intent.event_tokens
    ]
    task = ""
    if intent.task_type is not None:
        task = (_TASK_EN if lang == "en" else _TASK_JA).get(
            intent.task_type, intent.task_type.replace("_", " ")
        )
    if lang == "en":
        frame = d.pick(
            (
                "{robot} working with {shape}{task}; the attempt {outcome}",
                "Show me runs where {robot} deals with {shape}{task} and the attempt {outcome}",
                "{shape}{task} handled by {robot}: the attempt {outcome}",
            )
        )
        text = frame.format(
            robot=robot,
            shape=shape,
            task=f" in a {task} job" if task else "",
            outcome=outcome or "plays out",
        )
        if phase:
            text += f", {phase}"
        if events:
            text += f", with {_join_en(events)}"
        if flavour:
            text += f" ({flavour})"
        return text
    frame = d.pick(
        (
            "{robot}が{shape}{task}を扱い、{outcome}場面",
            "{shape}{task}を{robot}で扱って{outcome}シーンを見たい",
        )
    )
    text = frame.format(
        robot=robot, shape=shape, task=f"の{task}" if task else "", outcome=outcome or "進行する"
    )
    if phase:
        text += f"、{phase}"
    if events:
        text += f"、{'と'.join(events)}を伴う"
    if flavour:
        text += f"\uff08{flavour}\uff09"  # full-width parentheses
    return text


def _flavour(d: _Draw, facts: SegmentFacts, cfg: Tier1Config, lang: Lang) -> str | None:
    c = cfg.queries.scene_discovery
    options: list[str] = []
    mass, fr = facts.object_mass_kg, facts.surface_friction
    if mass is not None and mass >= c.heavy_mass_kg:
        options.append("heavy payload" if lang == "en" else "重い対象物")
    if mass is not None and mass <= c.light_mass_kg:
        options.append("light payload" if lang == "en" else "軽い対象物")
    if fr is not None and fr <= c.slippery_friction:
        options.append("slippery surface" if lang == "en" else "滑りやすい面")
    if fr is not None and fr >= c.grippy_friction:
        options.append("grippy surface" if lang == "en" else "摩擦の大きい面")
    return d.pick(options) if options else None


def _anomaly_text(d: _Draw, tokens: Sequence[str], lang: Lang) -> str:
    pool = _EVENT_PHRASE_EN if lang == "en" else _EVENT_PHRASE_JA
    words = [pool.get(t, t) for t in tokens]
    if len(words) == 1:
        return words[0] if lang == "ja" else d.pick((words[0], f"{words[0]} episodes"))
    out = words[0]
    for nxt in words[1:]:
        if lang == "en":
            out += d.pick((f" followed by {nxt}", f" then {nxt}", f" and then {nxt}"))
        else:
            out += d.pick((f"の後に{nxt}", f"の直後に{nxt}"))
    return out


def _mining_text(d: _Draw, intent: QueryIntent, lang: Lang) -> str:
    robot = _robot_phrase(d, intent.robot_model, lang) if intent.robot_model else None
    task = None
    if intent.task_type is not None:
        task = (_TASK_EN if lang == "en" else _TASK_JA).get(
            intent.task_type, intent.task_type.replace("_", " ")
        )
    if lang == "en":
        adj = d.pick(("clean, successful", "diverse and clean", "high-quality, collision-free"))
        subject = f"{task} " if task else ""
        who = f" by {robot}" if robot else ""
        shape = f" of {_shape_phrase(d, intent.object_shape, lang)}" if intent.object_shape else ""
        return f"{adj} {subject}demonstrations{shape}{who} for imitation-learning fine-tuning"
    adj = d.pick(("きれいで成功した", "多様でノイズの少ない", "衝突のない良質な"))
    who = f"{robot}による" if robot else ""
    shape = f"{_shape_phrase(d, intent.object_shape, lang)}の" if intent.object_shape else ""
    sub = f"{task}の" if task else ""
    return f"模倣学習の学習用に、{who}{shape}{sub}{adj}デモ軌道"


def _sim_text(d: _Draw, intent: QueryIntent, lang: Lang) -> str:
    robot = _robot_phrase(d, intent.robot_model, lang)
    if lang == "en":
        parts = [f"setup like {robot}"]
        if intent.object_mass_kg is not None:
            parts.append(f"object mass about {intent.object_mass_kg:.2f} kg")
        if intent.surface_friction is not None:
            parts.append(f"friction near {intent.surface_friction:.2f}")
        return ", ".join(parts)
    parts = [f"{robot}の構成"]
    if intent.object_mass_kg is not None:
        parts.append(f"物体質量は約{intent.object_mass_kg:.2f}kg")
    if intent.surface_friction is not None:
        parts.append(f"摩擦は{intent.surface_friction:.2f}付近")
    return "、".join(parts)


# ------------------------------------------------------------------------- seed sampling
def _strata(keys: NDArray[np.int64], eligible: NDArray[np.bool_]) -> list[NDArray[np.int64]]:
    idx = np.flatnonzero(eligible).astype(np.int64)
    if idx.size == 0:
        return []
    uniq, inverse = np.unique(keys[idx], return_inverse=True)
    return [idx[inverse == k] for k in range(len(uniq))]


def _draw_seeds(
    rng: np.random.Generator,
    strata: list[NDArray[np.int64]],
    weights: NDArray[np.float64],
    n: int,
) -> list[int]:
    """``n`` seed rows: stratum uniform, row by weight, unused rows first (then with reuse)."""
    if not strata or n <= 0:
        return []
    used = np.zeros(weights.shape[0], dtype=np.bool_)
    out: list[int] = []
    for _ in range(n):
        members = strata[int(rng.integers(len(strata)))]
        fresh = members[~used[members]]
        pool = fresh if fresh.size else members
        w = weights[pool]
        total = float(w.sum())
        p = w / total if total > 0 else np.full(pool.shape, 1.0 / pool.size)
        row = int(rng.choice(pool, p=p))
        used[row] = True
        out.append(row)
    return out


def _has_token(table: SegmentTable, tokens: Sequence[str]) -> NDArray[np.bool_]:
    wanted = set(tokens)
    flags = np.array([any(t in wanted for t in s) for s in table.sequences], dtype=np.bool_)
    return flags[table.seq_id]


def _combine(*cols: NDArray[np.int16]) -> NDArray[np.int64]:
    key = np.zeros(cols[0].shape, dtype=np.int64)
    for c in cols:
        key = key * 1000 + (c.astype(np.int64) + 1)
    return key


def _split_of(table: SegmentTable, cfg: Tier1Config, row: int) -> tuple[Split, int]:
    fold = episode_fold(str(table.episode_ids[row]), cfg.splits.n_folds, cfg.splits.seed)
    return split_name(fold, cfg.splits.n_folds), fold


def _family(facts: SegmentFacts) -> str:
    return "|".join(
        str(x) for x in (facts.robot_model, facts.task_type, facts.object_shape, facts.failure_mode)
    )


def _subsequence_indices(rng: np.random.Generator, n: int, k: int) -> list[int]:
    """``k`` distinct positions out of ``n``, in increasing order (an ordered subsequence)."""
    chosen: NDArray[np.int64] = rng.choice(n, size=k, replace=False)
    return sorted(int(i) for i in chosen)


def _round(x: float) -> float:
    return round(float(x), 6)


# --------------------------------------------------------------------------- generators
def _gen_scene(
    table: SegmentTable, cfg: Tier1Config, rng: np.random.Generator, n: int
) -> list[LabeledQuery]:
    c = cfg.queries.scene_discovery
    d = _Draw(rng)
    known = table.failure_mode.codes >= 0
    keys = _combine(table.robot_model.codes, table.object_shape.codes, table.failure_mode.codes)
    has_events = np.array([len(s) > 0 for s in table.sequences], dtype=np.bool_)[table.seq_id]
    is_phase_seg = table.segment_type.equals("event_phase")
    weights = 1.0 + 2.0 * has_events + 1.0 * is_phase_seg
    seeds = _draw_seeds(rng, _strata(keys, known), weights.astype(np.float64), n)
    out: list[LabeledQuery] = []
    for ordinal, row in enumerate(seeds):
        f = table.facts(row)
        lang: Lang = "ja" if d.chance(cfg.queries.p_ja) else "en"
        events: tuple[str, ...] = ()
        if f.event_tokens and d.chance(c.p_events):
            k = int(rng.integers(1, min(len(f.event_tokens), c.max_event_tokens) + 1))
            picks = _subsequence_indices(rng, len(f.event_tokens), k)
            events = tuple(f.event_tokens[i] for i in picks)
        intent = QueryIntent(
            failure_mode=f.failure_mode,
            robot_model=f.robot_model if d.chance(c.p_robot) else None,
            task_type=f.task_type if d.chance(c.p_task) else None,
            object_shape=f.object_shape if d.chance(c.p_shape) else None,
            phase_label=f.phase if (f.phase is not None and d.chance(c.p_phase)) else None,
            event_tokens=events,
        )
        flavour = _flavour(d, f, cfg, lang) if d.chance(c.p_param_words) else None
        text = _scene_text(d, intent, lang, flavour)
        split, fold = _split_of(table, cfg, row)
        out.append(
            LabeledQuery.build(
                profile=RankingProfile.scene_discovery,
                kind="text",
                intent=intent,
                seed_episode_id=f.episode_id,
                seed_segment_id=str(table.segment_ids[row]),
                split=split,
                fold=fold,
                ordinal=ordinal,
                lang=lang,
                text=text,
                family_key=_family(f),
            )
        )
    return out


def _gen_anomaly(
    table: SegmentTable, cfg: Tier1Config, rng: np.random.Generator, n: int
) -> list[LabeledQuery]:
    c = cfg.queries.sensor_anomaly_debug
    d = _Draw(rng)
    eligible = _has_token(table, cfg.anomaly_tokens) & (table.failure_mode.codes >= 0)
    keys = _combine(table.robot_model.codes, table.failure_mode.codes)
    seeds = _draw_seeds(rng, _strata(keys, eligible), np.ones(table.n_segments), n)
    kinds: tuple[Literal["event", "waveform", "event_waveform"], ...] = (
        "event",
        "waveform",
        "event_waveform",
    )
    w = np.array([c.kind_weights[k] for k in kinds], dtype=np.float64)
    w = w / w.sum()
    wf = c.waveform
    out: list[LabeledQuery] = []
    for ordinal, row in enumerate(seeds):
        f = table.facts(row)
        kind = kinds[int(rng.choice(len(kinds), p=w))]
        signature = f.event_tokens[: c.max_signature_len]
        intent = QueryIntent(failure_mode=f.failure_mode, event_tokens=signature)
        lang: Lang = "ja" if d.chance(cfg.queries.p_ja) else "en"
        phrase: EventPhrase | None = None
        text: str | None = None
        if kind != "waveform":
            lo, hi = c.phrase_len_range
            k = (
                int(rng.integers(lo, min(hi, len(signature)) + 1))
                if len(signature) >= lo
                else len(signature)
            )
            picks = _subsequence_indices(rng, len(signature), k)
            tokens = tuple(signature[i] for i in picks)
            phrase = EventPhrase(
                tokens=tokens, max_gap=int(d.pick(c.max_gap_choices)), ordered=True
            )
            text = _anomaly_text(d, tokens, lang)
        waveform: WaveformSpec | None = None
        if kind != "event":
            waveform = WaveformSpec(
                episode_id=f.episode_id,
                segment_id=str(table.segment_ids[row]),
                start_sec=float(table.start_sec[row]),
                end_sec=float(table.end_sec[row]),
                time_warp=_round(
                    math.exp(
                        d.uniform(math.log(wf.time_warp_range[0]), math.log(wf.time_warp_range[1]))
                    )
                ),
                noise_rel=_round(d.uniform(*wf.noise_rel_range)),
                amp_scale=_round(d.uniform(*wf.amp_scale_range)),
                seed=int(rng.integers(0, _MAX_SEED)),
            )
        split, fold = _split_of(table, cfg, row)
        out.append(
            LabeledQuery.build(
                profile=RankingProfile.sensor_anomaly_debug,
                kind=kind,
                intent=intent,
                seed_episode_id=f.episode_id,
                seed_segment_id=str(table.segment_ids[row]),
                split=split,
                fold=fold,
                ordinal=ordinal,
                lang=lang if text is not None else None,
                text=text,
                event_query=phrase,
                waveform=waveform,
                family_key=_family(f),
            )
        )
    return out


def _gen_mining(
    table: SegmentTable, cfg: Tier1Config, rng: np.random.Generator, n: int
) -> list[LabeledQuery]:
    c = cfg.queries.training_data_mining
    d = _Draw(rng)
    r = cfg.rules.training_data_mining
    with np.errstate(invalid="ignore"):
        clean = (table.task_success == 1) & (
            table.physics_stability_score >= r.corrupt_stability_below
        )
    keys = _combine(table.robot_model.codes, table.object_shape.codes)
    seeds = _draw_seeds(rng, _strata(keys, clean), np.ones(table.n_segments), n)
    out: list[LabeledQuery] = []
    for ordinal, row in enumerate(seeds):
        f = table.facts(row)
        lang: Lang = "ja" if d.chance(cfg.queries.p_ja) else "en"
        intent = QueryIntent(
            robot_model=f.robot_model if d.chance(c.p_robot) else None,
            task_type=f.task_type if d.chance(c.p_task) else None,
            object_shape=f.object_shape if d.chance(c.p_shape) else None,
        )
        split, fold = _split_of(table, cfg, row)
        out.append(
            LabeledQuery.build(
                profile=RankingProfile.training_data_mining,
                kind="demo",
                intent=intent,
                seed_episode_id=f.episode_id,
                seed_segment_id=str(table.segment_ids[row]),
                split=split,
                fold=fold,
                ordinal=ordinal,
                lang=lang,
                text=_mining_text(d, intent, lang),
                family_key=_family(f),
            )
        )
    return out


def _gen_sim(
    table: SegmentTable, cfg: Tier1Config, rng: np.random.Generator, n: int
) -> list[LabeledQuery]:
    c = cfg.queries.sim_config_match
    d = _Draw(rng)
    eligible = np.isfinite(table.object_mass_kg) & np.isfinite(table.surface_friction)
    keys = _combine(table.robot_model.codes)
    per_episode = np.bincount(table.episode_index, minlength=table.n_episodes).astype(np.float64)
    weights = 1.0 / per_episode[table.episode_index]  # every episode equally likely
    seeds = _draw_seeds(rng, _strata(keys, eligible), weights, n)
    out: list[LabeledQuery] = []
    for ordinal, row in enumerate(seeds):
        f = table.facts(row)
        assert f.object_mass_kg is not None and f.surface_friction is not None
        lang: Lang = "ja" if d.chance(cfg.queries.p_ja) else "en"
        keep_mass = d.chance(c.p_mass)
        keep_fric = d.chance(c.p_friction)
        if not keep_mass and not keep_fric:
            keep_mass = True
        mass = friction = None
        mlo, mhi = c.mass_bounds_kg
        flo, fhi = c.friction_bounds
        if keep_mass:
            mass = _round(
                min(
                    max(f.object_mass_kg * math.exp(float(rng.normal(0.0, c.mass_sigma_log))), mlo),
                    mhi,
                )
            )
        if keep_fric:
            friction = _round(
                min(max(f.surface_friction + float(rng.normal(0.0, c.friction_sigma)), flo), fhi)
            )
        intent = QueryIntent(
            robot_model=f.robot_model,
            task_type=f.task_type,
            ctrl_mode=f.ctrl_mode if d.chance(c.p_ctrl_mode) else None,
            object_mass_kg=mass,
            surface_friction=friction,
        )
        targets: dict[str, float | str] = {}
        for key, value in (
            ("object_mass_kg", intent.object_mass_kg),
            ("surface_friction", intent.surface_friction),
            ("robot_model", intent.robot_model),
            ("ctrl_mode", intent.ctrl_mode),
            ("task_type", intent.task_type),
        ):
            if value is not None:
                targets[key] = value
        filters: tuple[RangeFilter, ...] = ()
        if f.robot_model is not None and d.chance(c.p_robot_filter):
            filters = (RangeFilter(field="params.robot_model", eq=f.robot_model),)
        text = _sim_text(d, intent, lang) if d.chance(c.p_text) else None
        split, fold = _split_of(table, cfg, row)
        out.append(
            LabeledQuery.build(
                profile=RankingProfile.sim_config_match,
                kind="params",
                intent=intent,
                seed_episode_id=f.episode_id,
                seed_segment_id=str(table.segment_ids[row]),
                split=split,
                fold=fold,
                ordinal=ordinal,
                lang=lang if text is not None else None,
                text=text,
                param_targets=targets,
                hard_filters=filters,
                family_key=_family(f),
            )
        )
    return out


def generate_queries(
    table: SegmentTable,
    cfg: Tier1Config,
    *,
    seed: int,
    per_profile: dict[RankingProfile, int] | None = None,
) -> tuple[LabeledQuery, ...]:
    """Tier 1 queries for every profile, deterministic in ``(table, cfg, seed)``.

    ``per_profile`` overrides ``cfg.queries.per_profile``. Fewer queries than requested are
    returned when a profile has no eligible seed (e.g. no anomaly events in a tiny corpus).
    Order: profile declaration order, then ordinal.
    """
    if seed < 0:
        raise ValueError("seed must be >= 0")
    counts = {p: (per_profile or {}).get(p, cfg.queries.per_profile[p]) for p in RankingProfile}
    generators = {
        RankingProfile.scene_discovery: _gen_scene,
        RankingProfile.sensor_anomaly_debug: _gen_anomaly,
        RankingProfile.training_data_mining: _gen_mining,
        RankingProfile.sim_config_match: _gen_sim,
    }
    out: list[LabeledQuery] = []
    for index, profile in enumerate(RankingProfile):
        rng = np.random.default_rng([seed, index])
        out.extend(generators[profile](table, cfg, rng, counts[profile]))
    return tuple(out)


# ---------------------------------------------------------------------------- waveforms
def materialize_waveform(spec: WaveformSpec, source: F32 | F64) -> F32:
    """The mutated query waveform ``(rows, 16)`` float32 (50 Hz canonical channels).

    ``source`` is the seed segment's ``canonical_50hz`` cut ``(T, 16)``. Order: amplitude scale,
    time-warp (linear resampling to ``max(2, round(T * time_warp))`` rows), then Gaussian noise
    with std ``noise_rel`` times the per-channel std of the cut (so a flat channel stays flat).
    Deterministic in ``(spec, source)``; the output is always finite.
    """
    x = np.asarray(source, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != _N_CANON:
        raise ValueError(f"source must have shape (T, {_N_CANON}), got {x.shape}")
    if x.shape[0] == 0:
        raise ValueError("source must have at least one row")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    rows = x.shape[0]
    sigma = x.std(axis=0)
    new_rows = max(2, round(rows * spec.time_warp))
    grid: F64 = np.arange(new_rows, dtype=np.float64) * ((rows - 1.0) / (new_rows - 1))
    base: F64 = np.arange(rows, dtype=np.float64)
    warped: F64 = np.empty((new_rows, _N_CANON), dtype=np.float64)
    for c in range(_N_CANON):
        warped[:, c] = np.interp(grid, base, x[:, c])
    warped *= spec.amp_scale
    noise: F64 = np.random.default_rng(spec.seed).standard_normal(warped.shape)
    warped += noise * (spec.noise_rel * sigma)
    finite: F64 = np.nan_to_num(warped, nan=0.0, posinf=0.0, neginf=0.0)
    return finite.astype(np.float32)


def read_waveform_source(lake: LakePaths, spec: WaveformSpec) -> F32:
    """The seed segment's ``canonical_50hz`` cut ``(T, 16)`` read from the lake (read only)."""
    from robosearch.storage.zarr_store import read_window_50hz

    window = read_window_50hz(
        str(lake.telemetry_zarr(spec.episode_id)), spec.start_sec, spec.end_sec
    )
    return window.arrays["canonical_50hz"]
