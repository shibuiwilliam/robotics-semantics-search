"""Optional Vespa export of a trained LightGBM model (CLAUDE.md 4.5; Phase 5 parity seed).

Vespa imports LightGBM models from the JSON that ``Booster.dump_model()`` returns (rank-profile
expression ``lightgbm("<file>.json")``). This module writes exactly that dump, with ONE change:
the feature names are replaced by Vespa rank-feature names through an explicit mapping function.

What is written (from LightGBM's own dump; nothing is added or dropped):

* top level: ``name``, ``version``, ``num_class``, ``num_tree_per_iteration``, ``label_index``,
  ``max_feature_idx``, ``objective``, ``average_output``, ``feature_names`` (MAPPED),
  ``monotone_constraints``, ``feature_infos`` / ``feature_importances`` (dict keys MAPPED),
  ``tree_info``, ``pandas_categorical``;
* each ``tree_info`` entry: ``tree_index``, ``num_leaves``, ``num_cat``, ``shrinkage`` and
  ``tree_structure``, a nested object. Internal nodes carry ``split_feature`` (an INDEX into
  ``feature_names``), ``threshold``, ``decision_type`` (``"<="``), ``default_left``,
  ``missing_type`` and ``left_child`` / ``right_child``; leaves carry ``leaf_value`` (shrinkage
  already applied). The model score is the SUM of the leaf values reached in all trees (the raw
  ``lambdarank`` score, which is what ``TrainedModel.predict`` returns).

Name mapping: the default maps feature ``f`` to ``attribute(f)``, i.e. the Vespa application is
expected to store each LTR feature as a document attribute (or to define a ranking ``function`` of
the same mapped name). Pass ``name_map`` to use another scheme (``query(f)``, ``f`` for function
names, ...). Mapped names must be distinct and free of JSON-structural characters.

Strictness: features are NaN-free by contract (CLAUDE.md 4.6), so the trained models use
``missing_type == "None"`` on every split, where LightGBM reads NaN as 0.0 and never consults
``default_left``. A model with ``"NaN"``/``"Zero"`` missing handling (default directions) or any
non-``"<="`` split (categorical ``"=="``) is refused unless ``strict=False`` (categorical splits
are always refused), because the default-direction semantics of Vespa's importer could not be
verified offline.

The reference semantics are pinned by the pure-Python tree evaluator in
``tests/unit/ltr/test_exporter_vespa.py``; Phase 5 re-uses it against Vespa's own scores.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from robosearch.ltr._export.fsio import fsync_dir, write_durable

if TYPE_CHECKING:
    from robosearch.ltr._training.model import TrainedModel

__all__ = ["VespaExportError", "export_vespa_json", "vespa_feature_name"]

_IDENT: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BAD_MAPPED: Final[re.Pattern[str]] = re.compile(r"[\s\",:\[\]{}]")
_PLACEHOLDER: Final[str] = "{name}"


class VespaExportError(ValueError):
    """The model cannot be exported to the Vespa LightGBM layout (reason in the message)."""


def vespa_feature_name(name: str, template: str = "attribute({name})") -> str:
    """Vespa rank-feature name of LTR feature ``name`` (default ``attribute(<name>)``)."""
    if not _IDENT.match(name):
        raise VespaExportError(f"feature name {name!r} is not a plain identifier")
    if _PLACEHOLDER not in template:
        raise VespaExportError("name template must contain the '{name}' placeholder")
    return template.replace(_PLACEHOLDER, name)


def _mapped_names(used: tuple[str, ...], name_map: Callable[[str], str]) -> list[str]:
    mapped = [name_map(f) for f in used]
    for src, dst in zip(used, mapped, strict=True):
        if not dst or _BAD_MAPPED.search(dst):
            raise VespaExportError(f"mapped feature name {dst!r} (from {src!r}) is not valid")
    if len(set(mapped)) != len(mapped):
        raise VespaExportError("mapped feature names collide: they must be distinct")
    return mapped


def _check_trees(doc: dict[str, Any], *, strict: bool) -> None:
    """Refuse split kinds whose semantics the export cannot guarantee."""
    for tree in doc["tree_info"]:
        stack: list[dict[str, Any]] = [tree["tree_structure"]]
        while stack:
            node = stack.pop()
            if "split_feature" not in node:
                continue
            if node.get("decision_type") != "<=":
                raise VespaExportError(
                    f"categorical/unsupported decision_type {node.get('decision_type')!r}"
                )
            if strict and node.get("missing_type") != "None":
                raise VespaExportError(
                    f"split uses missing_type {node.get('missing_type')!r} (default direction "
                    "semantics are not guaranteed in Vespa); retrain on NaN-free features or "
                    "pass strict=False"
                )
            stack.append(node["left_child"])
            stack.append(node["right_child"])


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` (temp file in the same directory, fsync, then ``os.replace``).

    An existing ``path`` is replaced atomically; a failure leaves it untouched and removes the
    temp file. The caller names the path explicitly (this module never chooses a location).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex[:12]}"
    try:
        write_durable(tmp, data)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    with contextlib.suppress(OSError):
        fsync_dir(path.parent)


def export_vespa_json(
    model: TrainedModel,
    out_path: Path | str,
    *,
    name_map: Callable[[str], str] = vespa_feature_name,
    strict: bool = True,
) -> str:
    """Write the Vespa-layout LightGBM JSON of ``model`` to ``out_path``; return its sha256.

    Deterministic bytes (sorted keys, compact separators). Only ``out_path`` (and its missing
    parent directories) is touched; an existing file is replaced atomically.
    """
    dump: dict[str, Any] = model.booster.dump_model(num_iteration=-1)  # pyright: ignore[reportUnknownMemberType]
    used = tuple(model.used_features)
    if list(dump.get("feature_names", ())) != list(used):
        raise VespaExportError("booster feature names differ from the model's used features")
    if not dump.get("tree_info"):
        raise VespaExportError("the model has no trees")
    _check_trees(dump, strict=strict)
    mapped = _mapped_names(used, name_map)
    rename = dict(zip(used, mapped, strict=True))
    dump["feature_names"] = mapped
    for key in ("feature_infos", "feature_importances"):
        section = dump.get(key)
        if isinstance(section, dict):
            dump[key] = {rename[k]: v for k, v in section.items()}  # pyright: ignore[reportUnknownVariableType]
    data = json.dumps(dump, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    write_bytes_atomic(Path(out_path), data)
    return hashlib.sha256(data).hexdigest()
