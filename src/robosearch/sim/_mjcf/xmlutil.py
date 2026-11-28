"""Small, deterministic XML helpers for MJCF text (stdlib ``ElementTree`` only).

The canonical form is the input of ``mjcf_sha256``: attributes sorted by name, whitespace inside
attribute values collapsed, comments dropped, two-space indentation, ``\\n`` newlines, floats via
:func:`fmt_float` (shortest round-trip ``repr``). Element order is preserved (it carries
meaning: sensor, actuator, joint and keyframe layouts).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path
from typing import Final

__all__ = [
    "PLACEHOLDER",
    "canonicalize_text",
    "find_named",
    "fmt_float",
    "fmt_vec",
    "parent_map",
    "parse_file",
    "parse_text",
    "to_canonical_xml",
    "xml_escape_attr",
]

PLACEHOLDER: Final[str] = "{{MENAGERIE_ROOT}}"
"""Stands for the Menagerie checkout in stored XML, so hashes do not depend on its location."""


def fmt_float(value: float) -> str:
    """Deterministic text of a finite float (``-0.0`` becomes ``0.0``)."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"non-finite value in MJCF: {value!r}")
    if v == 0.0:
        return "0.0"
    return repr(v)


def fmt_vec(values: Iterable[float]) -> str:
    return " ".join(fmt_float(v) for v in values)


def parse_text(text: str) -> ET.Element:
    return ET.fromstring(text)


def parse_file(path: Path) -> ET.Element:
    return parse_text(path.read_text(encoding="utf-8"))


def parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {child: parent for parent in root.iter() for child in parent}


def find_named(root: ET.Element, tag: str, name: str) -> ET.Element:
    """The unique ``<tag name=...>`` below ``root``; raises ``ValueError`` otherwise."""
    hits = [e for e in root.iter(tag) if e.get("name") == name]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one <{tag} name={name!r}>, found {len(hits)}")
    return hits[0]


def xml_escape_attr(value: str) -> str:
    return (
        value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _emit(el: ET.Element, depth: int, out: list[str]) -> None:
    if (el.text or "").strip():
        raise ValueError(f"<{el.tag}> carries text content, unsupported in canonical MJCF")
    pad = "  " * depth
    attrs = "".join(
        f' {key}="{xml_escape_attr(" ".join(value.split()))}"'
        for key, value in sorted(el.attrib.items())
    )
    children = list(el)
    if not children:
        out.append(f"{pad}<{el.tag}{attrs}/>")
        return
    out.append(f"{pad}<{el.tag}{attrs}>")
    for child in children:
        _emit(child, depth + 1, out)
    out.append(f"{pad}</{el.tag}>")


def to_canonical_xml(root: ET.Element) -> str:
    """Canonical text of ``root`` (see the module docstring); ends with a newline."""
    out: list[str] = []
    _emit(root, 0, out)
    return "\n".join(out) + "\n"


def canonicalize_text(text: str) -> str:
    """Canonical form of an XML string (idempotent on canonical input)."""
    return to_canonical_xml(parse_text(text))
