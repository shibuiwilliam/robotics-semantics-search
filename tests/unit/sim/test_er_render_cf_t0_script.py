"""Selection logic of ``scripts/er_render_cf_t0.py`` (fake T0 source and renderer; no GL)."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from robosearch.storage.lake_paths import LakePaths

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "er_render_cf_t0.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("er_render_cf_t0", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load()


class _Unavailable(Exception):
    pass


@dataclass(frozen=True)
class _Member:
    episode_id: str


@dataclass(frozen=True)
class _Pair:
    a: _Member
    b: _Member


class _FakeT0:
    def __init__(self, present: set[str]) -> None:
        self.present = present
        self.calls: list[str] = []

    def t0_frame(self, episode_id: str) -> object:
        self.calls.append(episode_id)
        if episode_id not in self.present:
            raise _Unavailable(episode_id)
        return object()


def _pairs(*ids: tuple[str, str]) -> list[_Pair]:
    return [_Pair(_Member(a), _Member(b)) for a, b in ids]


def test_members_are_deduplicated_and_sorted() -> None:
    pairs = _pairs(("e3", "e1"), ("e1", "e2"), ("e2", "e3"))
    assert script.member_episode_ids(pairs) == ("e1", "e2", "e3")


def test_only_members_lacking_a_frame_are_selected() -> None:
    pairs = _pairs(("e1", "e2"), ("e3", "e4"))
    t0 = _FakeT0({"e1", "e4"})  # e1 rendered by Pass 2, e4 has a published step-0 set
    sel = script.select_missing(pairs, t0, _Unavailable)
    assert sel.members == ("e1", "e2", "e3", "e4")
    assert sel.missing == ("e2", "e3")
    assert sel.n_present == 2


def test_shared_member_is_looked_up_and_selected_once() -> None:
    pairs = _pairs(("e1", "e2"), ("e1", "e3"), ("e2", "e3"))
    t0 = _FakeT0(set())
    sel = script.select_missing(pairs, t0, _Unavailable)
    assert sel.missing == ("e1", "e2", "e3")
    assert sorted(t0.calls) == ["e1", "e2", "e3"]


def test_nothing_missing_selects_nothing() -> None:
    sel = script.select_missing(_pairs(("e1", "e2")), _FakeT0({"e1", "e2"}), _Unavailable)
    assert sel.missing == ()


def test_render_missing_builds_step0_requests_and_maps_failures(tmp_path: Path) -> None:
    lake = LakePaths(root=tmp_path.as_uri())
    seen: list[Any] = []

    @dataclass(frozen=True)
    class _Batch:
        failures: dict[str, str]

    def fake_render(requests: list[Any], lake_paths: LakePaths, **kwargs: Any) -> _Batch:
        seen.extend(requests)
        assert lake_paths is lake
        assert kwargs == {"max_workers": 3}
        return _Batch({requests[1].key: "RuntimeError: boom"})

    failures = script.render_missing(
        ["e2", "e3"],
        lake,
        camera="third_person_cam",
        size=(320, 240),
        max_workers=3,
        render=fake_render,
    )
    assert [(r.episode_id, r.camera, r.width, r.height, r.steps) for r in seen] == [
        ("e2", "third_person_cam", 320, 240, (0,)),
        ("e3", "third_person_cam", 320, 240, (0,)),
    ]
    assert failures == {"e3": "RuntimeError: boom"}


def test_render_missing_with_nothing_does_not_call_the_renderer(tmp_path: Path) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("must not render")

    lake = LakePaths(root=tmp_path.as_uri())
    out = script.render_missing(
        [], lake, camera="third_person_cam", size=(320, 240), max_workers=1, render=boom
    )
    assert out == {}
