"""A collection run takes an EXPLICIT, existing Tier 1 version (ADR-0019 D-6 / D-8).

No development command may follow "the newest version": an unpinned, floating or missing version is
refused before any stack is opened and nothing is written.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from robosearch.ltr._collect.pin import Tier1PinError, load_pinned_tier1, validate_pin
from robosearch.ltr._collect.tier1 import ensure_tier1
from robosearch.ltr._labels.tier1_config import load_tier1_config
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.ltr.collect import collect_frames, load_collect_config, main
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings

from .test_collect_support import make_stack, make_tier1
from .test_labeler_tier1_corpus import make_table

P = RankingProfile


def _two_versions(root: Path) -> tuple[str, str]:
    """Two Tier 1 versions of one corpus; the SECOND (by counts) is the newest on disk."""
    t_old, table = make_tier1(root, per_profile=8, seed=11)
    t_new = ensure_tier1(
        table,
        root,
        seed=12,
        cfg=load_tier1_config(),
        per_profile={p: 8 for p in P},
        with_leakage=False,
    )
    now = time.time()
    os.utime(t_old.location, (now - 100, now - 100))
    os.utime(t_new.location, (now, now))
    assert t_old.version != t_new.version
    return t_old.version, t_new.version


@pytest.mark.parametrize(
    "bad", ["", " ", "latest", "newest", "current", "*", "g2-*", "../x", "a/b", "a\\b", ".", ".."]
)
def test_floating_or_path_like_pins_are_refused(bad: str) -> None:
    with pytest.raises(Tier1PinError):
        validate_pin(bad)


def test_a_concrete_version_name_is_accepted() -> None:
    assert validate_pin("g2-s42-c251d80c1-fdb0bf2b0-q1000-aug0123abcd") == (
        "g2-s42-c251d80c1-fdb0bf2b0-q1000-aug0123abcd"
    )


def test_the_pinned_version_is_loaded_even_when_a_newer_one_exists(tmp_path: Path) -> None:
    old, new = _two_versions(tmp_path / "labels")
    got = load_pinned_tier1(tmp_path / "labels", "synthetic", old)
    assert got.version == old and got.created is False
    assert got.manifest["version"] == old
    assert load_pinned_tier1(tmp_path / "labels", "synthetic", new).version == new


def test_a_missing_version_is_refused_without_creating_it(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    _two_versions(labels)
    before = sorted(labels.rglob("*"))
    with pytest.raises(Tier1PinError, match="does not exist"):
        load_pinned_tier1(labels, "synthetic", "g2-s1-c00000000-f00000000-q1")
    with pytest.raises(Tier1PinError):
        load_pinned_tier1(labels, "another-corpus", "g2-s1-c00000000-f00000000-q1")
    assert sorted(labels.rglob("*")) == before


def test_error_messages_carry_no_filesystem_paths(tmp_path: Path) -> None:
    with pytest.raises(Tier1PinError) as exc:
        load_pinned_tier1(tmp_path / "labels", "synthetic", "g2-nope")
    assert str(tmp_path) not in str(exc.value)


def test_a_version_whose_manifest_names_another_version_is_refused(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    old, _new = _two_versions(labels)
    (labels / "synthetic" / "copy").mkdir()
    for f in (labels / "synthetic" / old).iterdir():
        (labels / "synthetic" / "copy" / f.name).write_bytes(f.read_bytes())
    with pytest.raises(Tier1PinError, match="names version"):
        load_pinned_tier1(labels, "synthetic", "copy")


def test_collect_frames_refuses_an_unpinned_run_before_opening_anything(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels", per_profile=8)
    stack = make_stack(tier1, table, tmp_path / "logs")
    with pytest.raises(Tier1PinError, match="pin"):
        collect_frames(
            cfg=load_collect_config(),
            settings=Settings(data_dir=tmp_path),
            stack=stack,
            frames_root=tmp_path / "frames",
        )
    assert stack.orchestrator.calls == []
    assert not (tmp_path / "frames").exists()


def test_collect_frames_uses_exactly_the_pinned_version_never_the_newest(tmp_path: Path) -> None:
    data = tmp_path / "data"
    labels = data / "labels" / "tier1"
    old, new = _two_versions(labels)
    table = make_table(40)
    cfg = load_collect_config().model_copy(update={"corpus": "synthetic"})
    from robosearch.ltr.collect import load_pinned_tier1 as via_facade

    t1_old = via_facade(Settings(data_dir=data), cfg, old)
    stack = make_stack(t1_old, table, tmp_path / "logs", n_candidates=40)
    result = collect_frames(
        cfg=cfg,
        settings=Settings(data_dir=data),
        tier1_version=old,
        stack=stack,
        frames_root=tmp_path / "frames",
    )
    assert result.manifest["qrels"]["version"] == old != new
    assert result.run_id.startswith(old)
    assert {c["query_id"] for c in stack.orchestrator.calls} == {
        q.query_id for q in t1_old.qrels.queries
    }


def test_collect_frames_refuses_a_missing_pin(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _two_versions(data / "labels" / "tier1")
    cfg = load_collect_config().model_copy(update={"corpus": "synthetic"})
    tier1, table = make_tier1(tmp_path / "other", per_profile=8)
    stack = make_stack(tier1, table, tmp_path / "logs")
    with pytest.raises(Tier1PinError, match="does not exist"):
        collect_frames(
            cfg=cfg,
            settings=Settings(data_dir=data),
            tier1_version="g2-s1-c00000000-f00000000-q1",
            stack=stack,
            frames_root=tmp_path / "frames",
        )
    assert stack.orchestrator.calls == []


def test_cli_run_requires_the_pin_and_refuses_floating_or_missing_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    with pytest.raises(SystemExit) as exc:
        main(["run"], settings=settings)
    assert exc.value.code != 0 and "--tier1-version" in capsys.readouterr().err
    for bad in ("latest", "newest", "*"):
        assert main(["run", "--tier1-version", bad], settings=settings) == 2
    assert main(["run", "--tier1-version", "g2-s1-c0-f0-q1"], settings=settings) == 2
    assert not (tmp_path / "data").exists()  # nothing was created


def test_a_pinned_version_must_match_the_annotated_lake_before_the_real_stack_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import robosearch.ltr.collect as collect_mod

    data = tmp_path / "data"
    old, _new = _two_versions(data / "labels" / "tier1")
    cfg = load_collect_config().model_copy(update={"corpus": "synthetic"})
    settings = Settings(data_dir=data)
    tier1 = collect_mod.load_pinned_tier1(settings, cfg, old)
    table = make_table(40)  # fingerprint "ffff..." like the one the version was made on

    def fake_table(*_args: object, **_kwargs: object) -> SegmentTable:
        return table

    monkeypatch.setattr(collect_mod, "load_corpus_table", fake_table)
    ids = collect_mod._pinned_episode_ids(settings, cfg, tier1)  # pyright: ignore[reportPrivateUsage]
    assert ids == tuple(table.episodes)
    object.__setattr__(table, "fingerprint", "0" * 64)
    with pytest.raises(Tier1PinError, match="another state"):
        collect_mod._pinned_episode_ids(settings, cfg, tier1)  # pyright: ignore[reportPrivateUsage]
