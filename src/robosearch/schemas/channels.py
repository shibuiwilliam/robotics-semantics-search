"""Recall channels and query-vector keys (CLAUDE.md 3.2 step 2, 4.6).

``RecallChannel`` names a recall leg; an ANN channel may be queried with several query vectors
(``QueryVectorKey``), e.g. ``ann_text`` from the query text and from an example segment's text
embedding. ``RecallRequest`` lives in ``schemas/recall.py`` (it needs ``ParsedSearchPlan``, whose
module depends on this one).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Final

from pydantic import AfterValidator


class RecallChannel(StrEnum):
    """The nine recall channels. Values are the wire names.

    Result membership (ADR-0010 addendum A3/A4): ``bm25f``, ``event_phrase`` and ``sax_ngram``
    return only documents with a positive match; the ``ann_*`` channels return the top ``k`` of
    all filter-passing documents that have the vector; ``param_only`` returns the filter-passing
    documents ranked by soft-boost score (zero-score documents included, ties by ``segment_id``).
    """

    bm25f = "bm25f"
    event_phrase = "event_phrase"
    sax_ngram = "sax_ngram"
    ann_text = "ann_text"
    ann_video_wrist = "ann_video_wrist"
    ann_video_third = "ann_video_third"
    ann_motion_canonical = "ann_motion_canonical"
    ann_motion_robot = "ann_motion_robot"
    param_only = "param_only"


class QueryVectorKey(StrEnum):
    """Identity of a query vector: (query modality) -> (document vector space)."""

    text_to_text_emb = "text_to_text_emb"
    example_text_to_text_emb = "example_text_to_text_emb"
    text_to_video_wrist = "text_to_video_wrist"
    text_to_video_third = "text_to_video_third"
    example_video_to_video_wrist = "example_video_to_video_wrist"
    example_video_to_video_third = "example_video_to_video_third"
    motion_to_canonical = "motion_to_canonical"
    motion_to_robot = "motion_to_robot"


_K = QueryVectorKey

VECTOR_KEY_TARGET_FIELD: Final[dict[QueryVectorKey, str]] = {
    _K.text_to_text_emb: "text_emb",
    _K.example_text_to_text_emb: "text_emb",
    _K.text_to_video_wrist: "video_emb_wrist",
    _K.text_to_video_third: "video_emb_third_person",
    _K.example_video_to_video_wrist: "video_emb_wrist",
    _K.example_video_to_video_third: "video_emb_third_person",
    _K.motion_to_canonical: "motion_sensor_emb_canonical",
    _K.motion_to_robot: "motion_sensor_emb_robot",
}
"""The ``SegmentVectors`` field each query vector key is compared against."""

CHANNEL_VECTOR_KEYS: Final[dict[RecallChannel, tuple[QueryVectorKey, ...]]] = {
    RecallChannel.ann_text: (_K.text_to_text_emb, _K.example_text_to_text_emb),
    RecallChannel.ann_video_wrist: (_K.text_to_video_wrist, _K.example_video_to_video_wrist),
    RecallChannel.ann_video_third: (_K.text_to_video_third, _K.example_video_to_video_third),
    RecallChannel.ann_motion_canonical: (_K.motion_to_canonical,),
    RecallChannel.ann_motion_robot: (_K.motion_to_robot,),
}
"""ANN channel -> the query vector keys it can be queried with (one recall leg per key)."""


def parse_leg_id(leg_id: str) -> tuple[RecallChannel, QueryVectorKey | None]:
    """Parse a recall-leg id: ``<channel>`` or ``<channel>:<QueryVectorKey>``.

    ANN channels MUST carry a key from ``CHANNEL_VECTOR_KEYS[channel]``; all other channels
    must not. Raises ``ValueError`` on any other form.
    """
    channel_part, sep, key_part = leg_id.partition(":")
    try:
        channel = RecallChannel(channel_part)
    except ValueError:
        raise ValueError(f"unknown recall channel in leg id {leg_id!r}") from None
    allowed = CHANNEL_VECTOR_KEYS.get(channel)
    if not sep:
        if allowed is not None:
            raise ValueError(f"leg id {leg_id!r}: {channel} requires ':<QueryVectorKey>'")
        return channel, None
    try:
        key = QueryVectorKey(key_part)
    except ValueError:
        raise ValueError(f"unknown query vector key in leg id {leg_id!r}") from None
    if allowed is None or key not in allowed:
        raise ValueError(f"leg id {leg_id!r}: {key} is not valid for {channel}")
    return channel, key


def validate_leg_id(leg_id: str) -> str:
    """Return ``leg_id`` if it satisfies :func:`parse_leg_id`, else raise ``ValueError``."""
    parse_leg_id(leg_id)
    return leg_id


LegId = Annotated[str, AfterValidator(validate_leg_id)]
"""A validated recall-leg id string (use for dict keys)."""
