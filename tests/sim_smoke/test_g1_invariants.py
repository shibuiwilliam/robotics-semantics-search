"""G1 bullet 9a: invariant probes that are observable from outside the implementation.

CLAUDE.md 8 invariant 14: persisted records hold URIs only; local operational files "must still
never contain absolute paths or secrets". Invariant 1: the data lake is the source of truth, so
the stored MJCF must be enough to rebuild the model (`load_model`).
"""

from __future__ import annotations

import json
import re
from typing import cast

import pytest

from robosearch.sim.mjcf_builder import load_model
from tests.sim_smoke._g1_corpus import CAMERAS, Corpus, local_path
from tests.sim_smoke._g1_corpus import g1_corpus as g1_corpus

pytestmark = pytest.mark.sim

ABS_POSIX = re.compile(r"^/(?:Users|home|private|tmp|var|opt|etc|usr|mnt|Volumes|root)(?:/|$)")
ABS_WIN = re.compile(r"^[A-Za-z]:[\\/]")
EMBEDDED_ABS = re.compile(r"(?<![\w.{}])/(?:Users|home|private|tmp|var|opt|Volumes)/[\w.-]+")


def _strings(node: object, path: str = "$") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(node, str):
        out.append((path, node))
    elif isinstance(node, dict):
        for k, v in cast("dict[str, object]", node).items():
            out.extend(_strings(k, f"{path}.<key {k}>"))
            out.extend(_strings(v, f"{path}.{k}"))
    elif isinstance(node, list):
        for idx, item in enumerate(cast("list[object]", node)):
            out.extend(_strings(item, f"{path}[{idx}]"))
    return out


def test_ground_truth_json_has_no_absolute_paths(g1_corpus: Corpus) -> None:
    problems: list[str] = []
    data_dir = str(g1_corpus.data_dir)
    for e in g1_corpus.episodes:
        path = local_path(g1_corpus.paths.ground_truth(e.episode_id))
        raw = path.read_text(encoding="utf-8")
        doc = json.loads(raw)
        if data_dir in raw:
            problems.append(f"{e.episode_id}: contains the data dir {data_dir}")
        if "file://" in raw:
            problems.append(f"{e.episode_id}: contains a file:// URI")
        for where, s in _strings(doc):
            if ABS_POSIX.match(s) or ABS_WIN.match(s) or EMBEDDED_ABS.search(s):
                problems.append(f"{e.episode_id}: absolute path at {where}: {s[:80]!r}")
    assert not problems, "\n".join(problems[:20])


def test_ground_truth_json_carries_no_secrets(g1_corpus: Corpus) -> None:
    for e in g1_corpus.episodes[:4]:
        raw = local_path(g1_corpus.paths.ground_truth(e.episode_id)).read_text(encoding="utf-8")
        assert not re.search(r"sk-[A-Za-z0-9]{8,}|AIza[0-9A-Za-z_-]{20,}|api[_-]?key", raw, re.I)


def test_stored_model_xml_is_location_independent(g1_corpus: Corpus) -> None:
    """The persisted MJCF refers to assets through a placeholder, never an absolute path."""
    problems: list[str] = []
    data_dir = str(g1_corpus.data_dir)
    for e in g1_corpus.episodes:
        text = local_path(g1_corpus.paths.mjcf(e.episode_id)).read_text(encoding="utf-8")
        if data_dir in text:
            problems.append(f"{e.episode_id}: model.xml contains the data dir")
        for m in re.finditer(r'(?:file|path|dir)="([^"]*)"', text):
            value = m.group(1)
            if ABS_POSIX.match(value) or ABS_WIN.match(value):
                problems.append(f"{e.episode_id}: absolute asset path {value[:80]!r}")
    assert not problems, "\n".join(problems[:20])


def test_persisted_model_xml_loads_through_load_model(g1_corpus: Corpus) -> None:
    problems: list[str] = []
    for e in g1_corpus.episodes:
        text = local_path(g1_corpus.paths.mjcf(e.episode_id)).read_text(encoding="utf-8")
        model = load_model(text)
        if model.nq <= 0 or model.nu <= 0:
            problems.append(f"{e.episode_id}: nq={model.nq} nu={model.nu}")
        for cam in CAMERAS:
            try:
                model.camera(cam)
            except Exception as exc:
                problems.append(f"{e.episode_id}: camera {cam} missing ({type(exc).__name__})")
        # the compiled model carries the catalog's physical parameters
        if abs(float(-model.opt.gravity[2]) - e.gravity_mps2) > 1e-6:
            problems.append(
                f"{e.episode_id}: model gravity {float(-model.opt.gravity[2])} "
                f"vs catalog {e.gravity_mps2}"
            )
    assert not problems, "\n".join(problems[:20])
