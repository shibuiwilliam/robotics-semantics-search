"""Tier-2 `Segment` document: the primary searchable unit (CLAUDE.md section 4.1).

Changing this file triggers the Schema rule of section 9.2 (index backends, indexer, parity test,
manifest schema-version bump). Vector dimensions are NOT constants here: they come from the
provider config and are recorded in the `IndexManifest`.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
    model_validator,
)

from .episode import CtrlMode, EpisodeRecord, FailureMode, NonEmptyStr, UlidStr
from .events import PhysicsEventType
from .uri import StorageURI

SAX_TOKEN_PATTERN: Final[str] = r"^(FLAT_0|[a-h]{3}( [a-h]{3})*)?$"
"""SAX field format (CLAUDE.md 4.4): ``FLAT_0`` for a flat signal, else space-separated
overlapping 3-grams over the alphabet ``a..h``; empty string = no tokens."""

SaxTokens = Annotated[str, StringConstraints(pattern=SAX_TOKEN_PATTERN)]
CaptionStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class SegmentType(StrEnum):
    sliding_2s = "sliding_2s"
    sliding_6s = "sliding_6s"
    event_phase = "event_phase"


class PhaseLabel(StrEnum):
    APPROACH = "APPROACH"
    CONTACT = "CONTACT"
    GRASP_LIFT = "GRASP_LIFT"
    MANIPULATE = "MANIPULATE"
    RELEASE = "RELEASE"
    RECOVERY = "RECOVERY"


class CaptionSource(StrEnum):
    template = "template"
    vlm = "vlm"


class SegmentParams(BaseModel):
    """Episode context flattened into the segment for zero-join pre-filtering.

    Besides the sampled parameters it carries the episode outcomes (`task_success`,
    `failure_mode`, `physics_stability_score`), which are item-quality features and filters.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    robot_model: NonEmptyStr
    task_type: NonEmptyStr
    object_mass_kg: FiniteFloat = Field(gt=0.0)
    surface_friction: FiniteFloat = Field(ge=0.0)
    gravity_mps2: FiniteFloat = Field(ge=0.0, le=100.0)
    ctrl_mode: CtrlMode
    lighting_preset: NonEmptyStr
    disturbance_force_n: FiniteFloat = Field(ge=0.0)
    task_success: bool
    failure_mode: FailureMode
    physics_stability_score: FiniteFloat = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _success_excludes_failure(self) -> SegmentParams:
        if self.task_success and self.failure_mode is not FailureMode.none:
            raise ValueError("task_success=True requires failure_mode='none'")
        return self

    @classmethod
    def from_episode(cls, episode: EpisodeRecord) -> SegmentParams:
        return cls(
            robot_model=episode.robot_model,
            task_type=episode.task_type,
            object_mass_kg=episode.object_mass_kg,
            surface_friction=episode.surface_friction,
            gravity_mps2=episode.gravity_mps2,
            ctrl_mode=episode.ctrl_mode,
            lighting_preset=episode.lighting_preset,
            disturbance_force_n=episode.disturbance_force_n,
            task_success=episode.task_success,
            failure_mode=episode.failure_mode,
            physics_stability_score=episode.physics_stability_score,
        )


class SensorStats(BaseModel):
    """Canonical per-segment statistics (all finite; frames per `sim/canonical.py`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    peak_contact_force_n: FiniteFloat = Field(ge=0.0)
    mean_contact_force_n: FiniteFloat = Field(ge=0.0)
    max_joint_torque_ratio: FiniteFloat = Field(ge=0.0)  # max_i(|tau_i| / tau_i_max), unitless
    peak_slip_velocity_mps: FiniteFloat = Field(ge=0.0)
    ee_path_length_m: FiniteFloat = Field(ge=0.0)
    jerk_rms_mps3: FiniteFloat = Field(ge=0.0)
    power_mean_w: FiniteFloat = Field(ge=0.0)
    sensor_snr_db: FiniteFloat
    anomaly_score: FiniteFloat
    # Fraction of segment time with max_torque_load_ratio >= 1.
    torque_sat_ratio: FiniteFloat = Field(ge=0.0, le=1.0)
    # Mean normalized Shannon entropy of the SAX-symbol distribution over the 4 SAX channels.
    segment_entropy: FiniteFloat = Field(ge=0.0, le=1.0)


class StorageURIs(BaseModel):
    """Pointers into the data lake. Video pointers are null for unrendered segments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    zarr_uri: StorageURI
    video_wrist_uri: StorageURI | None = None
    video_third_person_uri: StorageURI | None = None
    video_depth_uri: StorageURI | None = None


class SegmentVectors(BaseModel):
    """Dense vectors (stored float16 in the index). Dimensions are provider-config driven.

    ``text_emb`` and ``motion_sensor_emb_canonical`` are required; video and robot-specific
    vectors are ``None`` when the modality is absent (never zeros-as-missing). Every present
    vector must be non-empty and finite.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text_emb: list[FiniteFloat]  # required: every segment has a caption
    video_emb_wrist: list[FiniteFloat] | None = None  # null if not rendered
    video_emb_third_person: list[FiniteFloat] | None = None  # null if not rendered
    motion_sensor_emb_canonical: list[FiniteFloat]  # required: every segment has telemetry
    motion_sensor_emb_robot: list[FiniteFloat] | None = None  # null across embodiments

    @model_validator(mode="after")
    def _non_empty(self) -> SegmentVectors:
        for name in type(self).model_fields:
            vec: list[float] | None = getattr(self, name)
            if vec is not None and len(vec) == 0:
                raise ValueError(f"{name} must be null or non-empty")
        return self


class SegmentDocument(BaseModel):
    """Tier-2 searchable document.

    ``frozen=True`` forbids attribute assignment; instances are NOT hashable because they hold
    ``list``/``dict`` fields, so do not use them as dict keys or set members (use
    ``segment_id``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Keys
    segment_id: NonEmptyStr
    episode_id: UlidStr
    segment_type: SegmentType
    start_sec: FiniteFloat = Field(ge=0.0)
    end_sec: FiniteFloat
    phase_label: PhaseLabel | None = None

    params: SegmentParams
    sensor_stats: SensorStats

    # Lexical / symbolic
    auto_caption_en: CaptionStr
    auto_caption_ja: CaptionStr
    caption_source: CaptionSource
    mjcf_entities: tuple[NonEmptyStr, ...] = ()
    event_sequence_tokens: str = ""  # single-space separated PhysicsEventType values
    sax_tokens_force: SaxTokens
    sax_tokens_slip: SaxTokens
    sax_tokens_torque: SaxTokens
    sax_tokens_ee_vel: SaxTokens

    vectors: SegmentVectors
    uris: StorageURIs

    @field_validator("event_sequence_tokens")
    @classmethod
    def _event_tokens_valid(cls, v: str) -> str:
        if v == "":
            return v
        valid = {e.value for e in PhysicsEventType}
        bad = [t for t in v.split(" ") if t not in valid]
        if bad:
            raise ValueError(
                f"event_sequence_tokens must be single-space separated PhysicsEventType "
                f"values; invalid tokens: {bad!r}"
            )
        return v

    @model_validator(mode="after")
    def _check_interval_and_phase(self) -> SegmentDocument:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        if self.segment_type is SegmentType.event_phase and self.phase_label is None:
            raise ValueError("event_phase segments require a phase_label")
        if self.vectors.video_emb_wrist is not None and self.uris.video_wrist_uri is None:
            raise ValueError("video_emb_wrist is set but uris.video_wrist_uri is null")
        if (
            self.vectors.video_emb_third_person is not None
            and self.uris.video_third_person_uri is None
        ):
            raise ValueError(
                "video_emb_third_person is set but uris.video_third_person_uri is null"
            )
        return self
