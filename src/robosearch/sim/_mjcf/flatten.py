"""Flatten a repo scene (``<include>`` + MJCF ``<attach>``) into ONE self-contained MJCF tree.

Why: the text stored as ``model.xml`` in the lake and replayed in Pass 2 must (a) compile without
the repository's relative paths, (b) hash independently of where the repo is checked out, and (c)
let the builder address bodies of the attached sub-models (finger pads, Robotiq pads) to add
touch sites. MuJoCo's ``<attach>`` keeps the sub-model opaque, so the sub-model files from the
Menagerie checkout are inlined here exactly the way ``attach`` instantiates them (prefixed names,
prefixed default classes, sections appended after the parent's). ``tests/unit/sim`` compiles
the flattened text and the hand-written attach scene and compares the models array by array.

Rules
-----
* Every mesh/texture ``file`` becomes ``{{MENAGERIE_ROOT}}/<path inside the checkout>``;
  ``meshdir`` / ``texturedir`` are dropped, ``<asset><model>`` declarations disappear.
* Files outside the Menagerie checkout are an error: the stored text must be reproducible.
* Same-tag top-level sections are merged into one, in a fixed section order.
"""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Final

from .xmlutil import PLACEHOLDER, parent_map, parse_file

__all__ = ["ensure_section", "flatten_scene"]

_SECTION_ORDER: Final[tuple[str, ...]] = (
    "compiler",
    "option",
    "size",
    "statistic",
    "visual",
    "default",
    "asset",
    "worldbody",
    "contact",
    "tendon",
    "equality",
    "actuator",
    "sensor",
    "custom",
    "keyframe",
)
# Attribute names that hold a name or a reference to one: prefixed when a sub-model is attached.
_PREFIXED_ATTRS: Final[tuple[str, ...]] = (
    "name",
    "class",
    "childclass",
    "material",
    "mesh",
    "texture",
    "joint",
    "joint1",
    "joint2",
    "body",
    "body1",
    "body2",
    "geom",
    "geom1",
    "geom2",
    "site",
    "site1",
    "site2",
    "tendon",
    "actuator",
    "target",
    "refsite",
    "slidersite",
    "cranksite",
)
_CHILD_SECTIONS: Final[tuple[str, ...]] = ("contact", "equality", "tendon", "actuator", "sensor")
_CHILD_IGNORED: Final[frozenset[str]] = frozenset(
    {"compiler", "option", "size", "statistic", "visual", "asset", "default", "worldbody"}
)
_FILE_ELEMENTS: Final[frozenset[str]] = frozenset({"mesh", "texture"})


def _norm(path: Path) -> Path:
    return Path(os.path.normpath(path))


def _placeholder_for(abs_path: Path, real_root: Path) -> str:
    """``{{MENAGERIE_ROOT}}/<rel>`` for a file inside the checkout; error for anything else."""
    path, root = _norm(abs_path), _norm(real_root)
    try:
        rel = path.relative_to(root)
    except ValueError:
        raise ValueError(
            f"{abs_path} is outside the Menagerie checkout {real_root}; stored MJCF may only "
            "reference files of the pinned checkout"
        ) from None
    return f"{PLACEHOLDER}/{PurePosixPath(rel).as_posix()}"


def _rel_under(abs_path: Path, real_root: Path) -> Path:
    return _norm(abs_path).relative_to(_norm(real_root))


# ----------------------------------------------------------------------------- includes
def _splice_includes(parent: ET.Element, base_dir: Path) -> None:
    """Replace ``<include file>`` children by the children of the included file (recursive)."""
    spliced: list[ET.Element] = []
    for child in list(parent):
        if child.tag == "include":
            file = child.get("file")
            if not file:
                raise ValueError("<include> without file")
            included = parse_file(base_dir / file)
            _splice_includes(included, base_dir)
            spliced.extend(list(included))
        else:
            spliced.append(child)
    parent[:] = spliced


def _merged_compiler(root: ET.Element) -> dict[str, str]:
    merged: dict[str, str] = {}
    for comp in root.findall("compiler"):
        merged.update(comp.attrib)
    return merged


def _fix_asset_files(
    assets: list[ET.Element], base_dir: Path, compiler: dict[str, str], real_root: Path
) -> None:
    """Point every mesh/texture ``file`` at the placeholder path (see the module docstring)."""
    for asset in assets:
        for el in asset:
            if el.tag == "model":
                continue
            file = el.get("file")
            if file is None:
                continue
            if el.tag not in _FILE_ELEMENTS:
                raise NotImplementedError(f"<{el.tag} file=...> is not supported by the builder")
            dir_attr = "meshdir" if el.tag == "mesh" else "texturedir"
            directory = compiler.get(dir_attr, "")
            el.set("file", _placeholder_for(base_dir / directory / file, real_root))


# ------------------------------------------------------------------------------ attach
def _prefix_attrs(el: ET.Element, prefix: str) -> None:
    for key in _PREFIXED_ATTRS:
        value = el.get(key)
        if value is not None:
            el.set(key, prefix + value)


def _prefix_tree(el: ET.Element, prefix: str) -> None:
    for node in el.iter():
        _prefix_attrs(node, prefix)


def _section(root: ET.Element, tag: str) -> ET.Element:
    """The last top-level ``<tag>`` (created if missing)."""
    found = root.findall(tag)
    return found[-1] if found else ET.SubElement(root, tag)


def _inline_child_assets(
    child: ET.Element,
    child_dir: Path,
    compiler: dict[str, str],
    prefix: str,
    real_root: Path,
    parent_asset: ET.Element,
) -> None:
    for asset in child.findall("asset"):
        for el in asset:
            new = copy.deepcopy(el)
            file = new.get("file")
            if file is not None:
                if new.tag not in _FILE_ELEMENTS:
                    raise NotImplementedError(f"<{new.tag} file=...> in an attached model")
                dir_attr = "meshdir" if new.tag == "mesh" else "texturedir"
                new.set(
                    "file",
                    _placeholder_for(child_dir / compiler.get(dir_attr, "") / file, real_root),
                )
                if new.get("name") is None:
                    # MuJoCo names an unnamed asset after the file stem; keep that, prefixed
                    new.set("name", Path(file).stem)
            _prefix_attrs(new, prefix)
            parent_asset.append(new)


def _inline_attach(
    root: ET.Element,
    attach: ET.Element,
    parent: ET.Element,
    models: dict[str, Path],
    parent_angle: str | None,
    real_root: Path,
    read_root: Path,
) -> None:
    model_name, body_name, prefix = (
        attach.get("model"),
        attach.get("body"),
        attach.get("prefix", ""),
    )
    if model_name is None or body_name is None:
        raise ValueError("<attach> needs model= and body=")
    if model_name not in models:
        raise ValueError(f"<attach model={model_name!r}> has no <asset><model> declaration")
    child_abs = models[model_name]
    child_path = read_root / _rel_under(child_abs, real_root)
    child = parse_file(child_path)

    compiler = _merged_compiler(child)
    if compiler.get("angle", "degree") != (parent_angle or "degree"):
        raise ValueError(f"{child_path.name}: compiler angle differs from the including scene")
    for tag in (t.tag for t in child):
        if tag == "keyframe":
            raise NotImplementedError("attached model with <keyframe>")
        if tag not in _CHILD_IGNORED and tag not in _CHILD_SECTIONS:
            raise NotImplementedError(f"attached model section <{tag}>")

    # asset: appended to the parent's asset section
    _inline_child_assets(
        child, child_abs.parent, compiler, prefix, real_root, _section(root, "asset")
    )

    # default classes: children of the child's (root) <default> join the parent's root <default>
    parent_default = _section(root, "default")
    for default in child.findall("default"):
        for sub in default:
            if sub.tag != "default":
                raise NotImplementedError("attached model sets defaults outside a class")
            new = copy.deepcopy(sub)
            _prefix_tree(new, prefix)
            parent_default.append(new)

    # sections: contact / equality / tendon / actuator / sensor
    for tag in _CHILD_SECTIONS:
        for sec in child.findall(tag):
            target = _section(root, tag)
            for item in sec:
                new = copy.deepcopy(item)
                _prefix_tree(new, prefix)
                target.append(new)

    # the body subtree replaces <attach> in place
    bodies = [b for b in child.iter("body") if b.get("name") == body_name]
    if len(bodies) != 1:
        raise ValueError(f"{child_path.name}: expected one <body name={body_name!r}>")
    subtree = copy.deepcopy(bodies[0])
    _prefix_tree(subtree, prefix)
    index = list(parent).index(attach)
    parent[index] = subtree


# ------------------------------------------------------------------------------- merge
def _merge_sections(root: ET.Element) -> None:
    """One element per section tag, canonical order; later same-tag attributes win."""
    by_tag: dict[str, list[ET.Element]] = {}
    for child in list(root):
        by_tag.setdefault(child.tag, []).append(child)
    ordered: list[ET.Element] = []
    for tag in (*_SECTION_ORDER, *(t for t in by_tag if t not in _SECTION_ORDER)):
        group = by_tag.get(tag)
        if not group:
            continue
        first = group[0]
        for other in group[1:]:
            first.attrib.update(other.attrib)
            first.extend(list(other))
        if tag == "compiler":
            for key in ("meshdir", "texturedir", "assetdir"):
                first.attrib.pop(key, None)
        if first.attrib or len(first) > 0:
            ordered.append(first)
    root[:] = ordered


def ensure_section(root: ET.Element, tag: str) -> ET.Element:
    """The top-level ``<tag>`` of a flattened tree, created at its canonical position if absent."""
    existing = root.find(tag)
    if existing is not None:
        return existing
    rank = _SECTION_ORDER.index(tag)
    index = len(root)
    for i, child in enumerate(root):
        child_rank = _SECTION_ORDER.index(child.tag) if child.tag in _SECTION_ORDER else 99
        if child_rank > rank:
            index = i
            break
    new = ET.Element(tag)
    root.insert(index, new)
    return new


def flatten_scene(
    scene_path: Path, real_menagerie_root: Path, read_root: Path | None = None
) -> ET.Element:
    """Self-contained MJCF tree of ``scene_path`` (see the module docstring).

    Args:
        scene_path: absolute path of the scene XML (``<include>`` and ``<model file>`` paths are
            relative to its directory).
        real_menagerie_root: the checkout the repo files point into (used to turn paths into
            ``{{MENAGERIE_ROOT}}``-relative form).
        read_root: where sub-model XML files are actually read from (default: the real root;
            tests pass a copy).
    """
    read = real_menagerie_root if read_root is None else read_root
    base_dir = scene_path.parent
    root = parse_file(scene_path)
    _splice_includes(root, base_dir)

    compiler = _merged_compiler(root)
    models: dict[str, Path] = {}
    for asset in root.findall("asset"):
        for model in list(asset.findall("model")):
            name, file = model.get("name"), model.get("file")
            if name is None or file is None:
                raise ValueError("<model> asset needs name= and file=")
            models[name] = _norm(base_dir / file)
            asset.remove(model)
    _fix_asset_files(root.findall("asset"), base_dir, compiler, real_menagerie_root)

    angle = compiler.get("angle")
    pmap = parent_map(root)
    for attach in list(root.iter("attach")):
        _inline_attach(root, attach, pmap[attach], models, angle, real_menagerie_root, read)
    if any(True for _ in root.iter("attach")):
        raise ValueError("nested <attach> is not supported")

    _merge_sections(root)
    return root
