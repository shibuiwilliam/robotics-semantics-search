"""`RecallRequest`: one recall leg's input (CLAUDE.md 3.2 step 2)."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, model_validator

from .channels import CHANNEL_VECTOR_KEYS, QueryVectorKey, RecallChannel
from .raw import SaxField
from .search import ParsedSearchPlan
from .segment import SaxTokens

_SAX_ADAPTER: TypeAdapter[str] = TypeAdapter(SaxTokens)


class RecallRequest(BaseModel):
    """Everything a backend needs to run one recall leg.

    * ANN channels require a non-empty, non-zero-norm ``vector`` and a ``vector_key`` belonging
      to ``CHANNEL_VECTOR_KEYS[channel]``. ANN score semantics: cosine similarity (computed as if
      the stored vectors were L2-normalised; ``fetch`` still returns them as fed; the query
      vector need not be normalised). A vector whose length disagrees with the index manifest
      dims, or an ANN request without a vector (validator bypassed), makes the backend raise
      ``ValueError`` (ADR-0010 addendum A8, A13).
    * ``sax_ngram`` requires non-empty ``sax_tokens`` (per ``SaxField``, each in SAX format);
      ``sax_tokens`` is not allowed on any other channel.
    * ``bm25f`` requires a non-empty ``plan.lexical_query`` (plain words: event tokens belong in
      ``plan.event_query``); ``event_phrase`` requires ``plan.event_query`` (its ``max_gap`` is a
      per-gap bound, see ``EventQuery``).
    * Other channels must carry neither ``vector`` nor ``vector_key``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    channel: RecallChannel
    k: int = Field(ge=1)
    plan: ParsedSearchPlan
    vector_key: QueryVectorKey | None = None
    vector: tuple[FiniteFloat, ...] | None = None
    sax_tokens: Mapping[SaxField, str] = Field(default_factory=lambda: {})

    @model_validator(mode="after")
    def _channel_invariants(self) -> RecallRequest:
        allowed_keys = CHANNEL_VECTOR_KEYS.get(self.channel)
        if allowed_keys is not None:
            if not self.vector:
                raise ValueError(f"{self.channel} requires a non-empty vector")
            if self.vector_key is None or self.vector_key not in allowed_keys:
                raise ValueError(f"{self.channel} requires vector_key in {list(allowed_keys)}")
            if not any(x != 0.0 for x in self.vector):
                raise ValueError("ANN vector must not be zero-norm")
        elif self.vector is not None or self.vector_key is not None:
            raise ValueError(f"{self.channel} must not carry vector or vector_key")
        if self.channel is RecallChannel.bm25f and not (self.plan.lexical_query or "").strip():
            raise ValueError("bm25f requires a non-empty plan.lexical_query")
        if self.channel is RecallChannel.event_phrase and self.plan.event_query is None:
            raise ValueError("event_phrase requires plan.event_query")
        if self.channel is not RecallChannel.sax_ngram and self.sax_tokens:
            raise ValueError("sax_tokens is only allowed for sax_ngram")
        if self.channel is RecallChannel.sax_ngram:
            if not self.sax_tokens:
                raise ValueError("sax_ngram requires non-empty sax_tokens")
            for field, tokens in self.sax_tokens.items():
                if not tokens:
                    raise ValueError(f"sax_tokens[{field}] must be non-empty")
                _SAX_ADAPTER.validate_python(tokens)
        return self

    @property
    def leg_id(self) -> str:
        """Stable id of this leg: ``channel`` or ``channel:vector_key``."""
        if self.vector_key is None:
            return str(self.channel)
        return f"{self.channel}:{self.vector_key}"
