"""Text-to-video query legs for text queries of configured profiles (backlog B-30).

``add_video_legs`` is applied by ``SearchOrchestrator.search`` to the FINAL plan (routed or
caller-supplied, after a ``profile=`` override), so every text entry path serves the same legs that
the LTR collection helper (``ltr/_collect/video_legs.py``) adds: for a ranking profile listed in
``profiles.yaml`` / ``video_legs`` and a request that carries natural-language text, one
``VectorQuery`` per configured key with ``embed_text = lexical_query or the cleaned query text``
(:func:`clean_embed_text`, at most ``max_embed_chars``).

* Pure and idempotent: a key the plan already carries is kept as it is (never replaced, never
  duplicated), so a plan that already has the legs (LTR collection, evaluation) is unchanged.
* Only ``text_to_video_*`` keys are ever added: example-derived, waveform and clip vectors are
  never touched.
* No text (query-by-example, ``similar_to_segment``, waveform-only, a plan alone) means no
  change: the orchestrator does not call it then, even if the plan has a ``lexical_query``.

``clean_embed_text`` is public (re-exported by ``robosearch.search.orchestrator``) so that other
layers can build the same ``embed_text``.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

from robosearch.schemas import ParsedSearchPlan, VectorQuery
from robosearch.search._orchestrator.config import VideoLegsConfig

__all__ = ["add_video_legs", "clean_embed_text"]

_WS: Final = re.compile(r"\s+")


def clean_embed_text(raw: str, limit: int) -> str:
    """The ``embed_text`` form of a natural-language string (public; import it from
    ``robosearch.search.orchestrator``).

    Only the first ``4 * limit`` characters of ``raw`` are examined. Format characters (Unicode
    ``Cf``, e.g. a zero-width space) are removed; control characters, surrogates and line /
    paragraph separators (``Cc``, ``Cs``, ``Zl``, ``Zp``) become a space; whitespace runs are
    collapsed to one space; the result is stripped, cut to ``limit`` characters and stripped
    again. May return ``""`` (nothing to embed). Pure.
    """
    chars: list[str] = []
    for ch in raw[: limit * 4]:
        category = unicodedata.category(ch)
        if category == "Cf":
            continue
        chars.append(" " if category in ("Cc", "Cs", "Zl", "Zp") else ch)
    return _WS.sub(" ", "".join(chars)).strip()[:limit].strip()


def add_video_legs(
    plan: ParsedSearchPlan, text: str | None, cfg: VideoLegsConfig
) -> tuple[ParsedSearchPlan, tuple[str, ...]]:
    """``(plan with the configured text_to_video_* vectors, the keys added)``.

    The plan itself (and ``()``) is returned when ``cfg`` does not apply to
    ``plan.ranking_profile``, there is nothing to embed (no ``plan.lexical_query`` and no ``text``)
    or the plan already has every configured key.
    """
    if not cfg.applies(plan.ranking_profile):
        return plan, ()
    embed = clean_embed_text(plan.lexical_query or text or "", cfg.max_embed_chars)
    if not embed:
        return plan, ()
    have = {vq.key for vq in plan.vector_queries}
    added = tuple(VectorQuery(key=k, embed_text=embed) for k in cfg.keys if k not in have)
    if not added:
        return plan, ()
    new_plan = plan.model_copy(update={"vector_queries": (*plan.vector_queries, *added)})
    return new_plan, tuple(v.key.value for v in added)
