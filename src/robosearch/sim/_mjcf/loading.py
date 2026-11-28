"""Compile stored MJCF text: resolve the ``{{MENAGERIE_ROOT}}`` placeholder, then MuJoCo."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from robosearch.sim import import_mujoco

from .xmlutil import PLACEHOLDER, xml_escape_attr

__all__ = ["compile_xml", "resolve_placeholder"]


def resolve_placeholder(xml_text: str, menagerie_root: Path) -> str:
    """Replace the placeholder by the absolute (XML-escaped, POSIX) checkout path."""
    root = Path(os.path.normpath(menagerie_root.absolute())).as_posix()
    return xml_text.replace(PLACEHOLDER, xml_escape_attr(root))


def compile_xml(xml_text: str, menagerie_root: Path) -> Any:
    """``mujoco.MjModel`` of ``xml_text`` (untyped third-party object, hence ``Any``)."""
    mujoco = import_mujoco()
    return mujoco.MjModel.from_xml_string(resolve_placeholder(xml_text, menagerie_root))
