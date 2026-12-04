"""The Japanese-baseline candidates of ADR-0019 D-5 as configuration objects.

C0 is the committed behaviour; J1 and J2 are values of the router switch ``cjk_embed_text``; J3 is
``cjk_rrf_weights: {ann_text: 0.5}`` on every profile. Scratch copies are made with
``model_copy`` on the loaded, frozen configs: the committed YAML files are never edited and the
loaded objects are never modified. Each candidate has a digest over its resulting scratch router
and profiles configuration (what the report records as "the candidate hash").
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Final

from robosearch.schemas import RecallChannel
from robosearch.search._orchestrator.config import ProfilesConfig
from robosearch.search._router.config import RouterConfig
from robosearch.search._router.embed_text import CjkEmbedText

__all__ = [
    "ALL_VARIANTS",
    "VARIANTS",
    "Variant",
    "profiles_config_for",
    "router_config_for",
    "variant_digest",
]


@dataclass(frozen=True, slots=True)
class Variant:
    """One candidate: an override of the router switch and/or of the ``ann_text`` CJK weight."""

    id: str
    cjk_embed_text: CjkEmbedText | None = None
    cjk_ann_text_weight: float | None = None


VARIANTS: Final[dict[str, Variant]] = {
    "C0": Variant("C0"),
    "J1": Variant("J1", cjk_embed_text="original"),
    "J2": Variant("J2", cjk_embed_text="lexical_or_original"),
    "J3": Variant("J3", cjk_ann_text_weight=0.5),
}
ALL_VARIANTS: Final[tuple[str, ...]] = ("C0", "J1", "J2", "J3")


def router_config_for(base: RouterConfig, variant: Variant) -> RouterConfig:
    """``base`` with the candidate's ``cjk_embed_text`` (``base`` itself for C0 and J3)."""
    if variant.cjk_embed_text is None:
        return base
    return base.model_copy(update={"cjk_embed_text": variant.cjk_embed_text})


def profiles_config_for(base: ProfilesConfig, variant: Variant) -> ProfilesConfig:
    """``base`` with the candidate's ``ann_text`` CJK weight on every profile."""
    if variant.cjk_ann_text_weight is None:
        return base
    updated = {
        profile: settings.model_copy(
            update={
                "cjk_rrf_weights": {
                    **dict(settings.cjk_rrf_weights),
                    RecallChannel.ann_text: variant.cjk_ann_text_weight,
                }
            }
        )
        for profile, settings in base.profiles.items()
    }
    return base.model_copy(update={"profiles": updated})


def _sha(obj: object) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def variant_digest(variant: Variant, router: RouterConfig, profiles: ProfilesConfig) -> str:
    """sha256 of the candidate id and of the scratch router / profiles configurations it yields."""
    return _sha(
        {
            "id": variant.id,
            "router": _sha(router.model_dump(mode="json")),
            "profiles": _sha(profiles.model_dump(mode="json")),
        }
    )
