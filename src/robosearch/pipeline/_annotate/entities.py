"""``mjcf_entities`` of an episode, read from its stored ``model.xml`` (CLAUDE.md 4.1).

Rule (the one the P2-S3 bake-off used and ADR-0004's checker expects): the names of the
manipulated object bodies (``<body name="object_...">``, document order, unique), followed by the
surface names that exist in the model (default ``table_top``, matched on any element). A missing
or malformed ``model.xml`` yields ``()`` and a reason (the annotation proceeds; the caption just
names no entity).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from xml.etree import ElementTree as ET

from robosearch.pipeline._annotate.config import MjcfConfig
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists, read_bytes

__all__ = ["entities_from_xml", "read_entities"]

_VALID_NAME = re.compile(r"^\S+$")


def entities_from_xml(xml: bytes | str, cfg: MjcfConfig) -> tuple[str, ...]:
    """Entity names found in an MJCF document (raises ``ValueError`` on malformed XML)."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError("malformed MJCF xml") from exc
    names: list[str] = []
    for body in root.iter("body"):
        name = body.get("name")
        is_object = bool(name) and str(name).startswith(cfg.object_body_prefix)
        if is_object and name is not None and _VALID_NAME.match(name) and name not in names:
            names.append(name)
    present = {el.get("name") for el in root.iter() if el.get("name")}
    for surface in cfg.surface_names:
        if surface in present and surface not in names:
            names.append(surface)
    return tuple(names)


def read_entities(
    lake: LakePaths, episode_id: str, cfg: MjcfConfig, reasons: list[str] | None = None
) -> tuple[str, ...]:
    """Entities of ``episodes/<id>/model.xml``; ``()`` (+ a reason code) when unreadable."""

    def note(code: str) -> tuple[str, ...]:
        if reasons is not None:
            reasons.append(code)
        return ()

    uri = str(lake.mjcf(episode_id))
    if not exists(uri):
        return note("mjcf_missing")
    try:
        return entities_from_xml(read_bytes(uri), cfg)
    except ValueError:
        return note("mjcf_malformed")


def object_names(entities: Sequence[str], cfg: MjcfConfig) -> list[str]:
    """The object bodies among ``entities`` (helper for tests and reports)."""
    return [e for e in entities if e.startswith(cfg.object_body_prefix)]
