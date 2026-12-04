"""Refusals of the development tool: test split, Tier 2, gate corpora, the original index,
unpinned or floating Tier 1 versions."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from robosearch.ltr._dev import guards
from robosearch.ltr._dev.guards import (
    DevInputError,
    check_corpus,
    check_fold,
    check_index_name,
    check_no_protected_path,
    check_profile,
    check_version,
    protected_roots,
)
from robosearch.schemas import RankingProfile

pytestmark = pytest.mark.unit
BASE = "g2-s42-c251d80c1-fdb0bf2b0-q1000"


def test_a_pinned_base_version_is_accepted() -> None:
    assert check_version(BASE) == BASE
    assert (
        check_version("g2-s42-c251d80c1-fdb0bf2b0-q3a4b5c6d")
        == "g2-s42-c251d80c1-fdb0bf2b0-q3a4b5c6d"
    )


def test_an_augmented_version_is_pinned_but_not_a_base_version() -> None:
    aug = f"{BASE}-aug0123abcd"
    assert check_version(aug) == aug
    with pytest.raises(DevInputError, match="base"):
        check_version(aug, base_only=True)
    with pytest.raises(DevInputError, match="augmented"):
        check_version(BASE, augmented_only=True)
    assert check_version(aug, augmented_only=True) == aug


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "",
        "latest",
        "newest",
        "LATEST",
        "g2-s42",
        "../" + BASE,
        BASE + "/",
        f"x/{BASE}",
        " " + BASE,
    ],
)
def test_unpinned_floating_or_malformed_versions_are_refused(bad: str | None) -> None:
    with pytest.raises(DevInputError, match="version"):
        check_version(bad)


@pytest.mark.parametrize("name", ["bench-medium-i2", "bench-medium-i10"])
def test_clone_index_names_are_accepted(name: str) -> None:
    assert check_index_name(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "bench-medium",
        "bench-gate",
        "bench-gate2",
        "bench-small",
        "",
        "bench-medium-i",
        "../bench-medium-i2",
        "bench-medium-i2/",
        "bench-medium-i2x",
    ],
)
def test_the_original_index_gate_indices_and_other_names_are_refused(name: str) -> None:
    with pytest.raises(DevInputError, match="index"):
        check_index_name(name)


def test_the_original_index_refusal_explains_the_writer_lock() -> None:
    with pytest.raises(DevInputError, match="writer lock"):
        check_index_name("bench-medium")


def test_corpus_is_bench_medium_only_and_gate_corpora_are_refused() -> None:
    assert check_corpus("bench-medium") == "bench-medium"
    for name in ("bench-gate", "bench-gate2", "bench-small"):
        with pytest.raises(DevInputError, match="corpus"):
            check_corpus(name)
    with pytest.raises(DevInputError, match="gate"):
        check_corpus("bench-gate2")


def test_train_and_val_folds_only_the_test_split_is_refused() -> None:
    assert check_fold("train") == "train" and check_fold("val") == "val"
    with pytest.raises(DevInputError, match="test"):
        check_fold("test")
    with pytest.raises(DevInputError, match="fold"):
        check_fold("dev")


@pytest.mark.parametrize(
    "path",
    [
        "data/labels/tier2/queries/v1",
        "/x/data/labels/tier2/qrels/v5/q.json",
        "data/labels/tier2",
        "data/reports/p4-gate/run",
        "data/reports/p3-eval/p3-eval-cf330fdf543c",
        "data/reports/p4-12/x",
        "data/logs/search",
    ],
)
def test_tier2_gate_and_evidence_paths_are_refused(path: str) -> None:
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(Path(path))


def test_ordinary_paths_pass() -> None:
    p = Path("data/reports/p4-iter2")
    assert check_no_protected_path(p) == p
    assert check_no_protected_path(Path("data/labels/tier1")) == Path("data/labels/tier1")


# ------------------------------------------------------------- RV-5 F2 finding 1: resolution
@pytest.mark.parametrize(
    "path",
    [
        "data/reports/p4-iter2/../p3-eval/p3-eval-cf330fdf543c",
        "data/reports/p4-iter2/../p4-gate",
        "data/reports/p4-iter2/x/../../p4-12/y",
        "data/labels/tier1/../tier2/queries",
        "data/reports/../logs/search",
    ],
)
def test_dot_dot_traversal_into_a_protected_directory_is_refused(path: str) -> None:
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(Path(path))


def test_a_symlink_into_the_frozen_evidence_is_refused(tmp_path: Path) -> None:
    evidence = tmp_path / "data" / "reports" / "p3-eval" / "p3-eval-cf330fdf543c"
    evidence.mkdir(parents=True)
    own = tmp_path / "data" / "reports" / "p4-iter2"
    own.mkdir(parents=True)
    link = own / "innocent"
    link.symlink_to(evidence, target_is_directory=True)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(link)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(link / "sub", data_dir=tmp_path / "data")


def test_protected_roots_follow_the_data_dir_whatever_its_name(tmp_path: Path) -> None:
    data_dir = tmp_path / "scratch-store"  # not literally named "data"
    (data_dir / "logs" / "search").mkdir(parents=True)
    (data_dir / "reports" / "p4-iter2").mkdir(parents=True)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(data_dir / "logs" / "search", data_dir=data_dir)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(data_dir / "logs", data_dir=data_dir)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(
            data_dir / "reports" / "p4-iter2" / ".." / ".." / "logs", data_dir=data_dir
        )
    ok = data_dir / "reports" / "p4-iter2"
    assert check_no_protected_path(ok, data_dir=data_dir) == ok


def test_a_symlinked_data_dir_is_compared_after_resolution(tmp_path: Path) -> None:
    real = tmp_path / "real-store"
    (real / "logs").mkdir(parents=True)
    alias = tmp_path / "alias-store"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(real / "logs" / "x", data_dir=alias)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(alias / "logs" / "x", data_dir=real)


# ----------------------------------------- RV-5 F4: case-insensitive volumes, file identity
def _case_insensitive(directory: Path) -> bool:
    """Whether ``directory``'s volume ignores case (the reference machine's APFS volume does)."""
    probe = directory / "case-probe"
    probe.mkdir()
    upper = directory / "CASE-PROBE"
    return upper.exists() and os.path.samefile(probe, upper)


def _no_fold(name: str) -> str:
    """Name folding switched off: only file identity can refuse a case variant."""
    return name


def _store_with_roots(tmp_path: Path, name: str = "store") -> Path:
    """A data directory (not necessarily named ``data``) whose protected roots all exist."""
    data_dir = tmp_path / name
    for root in protected_roots(data_dir):
        root.mkdir(parents=True)
    (data_dir / "reports" / "p3-eval" / "p3-eval-cf330fdf543c").mkdir()
    (data_dir / "reports" / "p4-iter2").mkdir()
    (data_dir / "labels" / "tier1").mkdir(parents=True)
    return data_dir


@pytest.mark.parametrize(
    "path",
    [
        "data/reports/P3-EVAL/p3-eval-cf330fdf543c",
        "data/reports/P3-Eval",
        "data/LOGS",
        "data/Logs/search",
        "DATA/logs/search",
        "data/labels/Tier2/x",
        "data/labels/TIER2",
        "data/Reports/P4-Gate/x",
        "data/REPORTS/p4-12/x",
        "data/reports/P3-06",
        "data/reports/p4-iter2/../P3-EVAL/x",
        f"/x/data/labels/{chr(0xFF54)}ier2/q.json",  # a full-width compatibility spelling
    ],
)
def test_case_variants_of_protected_names_are_refused(path: str) -> None:
    """On a case-insensitive volume each of these addresses the protected directory itself."""
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(Path(path))


@pytest.mark.parametrize(
    "variant",
    [
        ("reports", "P3-EVAL", "p3-eval-cf330fdf543c"),
        ("REPORTS", "P4-Gate", "x"),
        ("LOGS",),
        ("Logs", "search"),
        ("labels", "Tier2", "x"),
        ("Reports", "p4-12"),
    ],
)
def test_a_case_variant_of_a_protected_root_is_refused(
    tmp_path: Path, variant: tuple[str, ...]
) -> None:
    """The data directory is not named ``data`` (so the ``data/logs`` name rule cannot help):
    the protected roots of ``data_dir`` are compared by file identity and by folded name."""
    data_dir = _store_with_roots(tmp_path)
    candidate = data_dir.joinpath(*variant)
    depth = 1 if variant[0].lower() == "logs" else 2  # the components naming the root
    spelled = data_dir.joinpath(*variant[:depth])
    real = data_dir.joinpath(*(p.lower() for p in variant[:depth]))
    if _case_insensitive(tmp_path):
        assert os.path.samefile(spelled, real)  # the very protected directory
    else:
        assert not spelled.exists()  # only the protected spelling exists
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(candidate, data_dir=data_dir)


def test_an_absolute_case_variant_under_a_data_dir_named_data_is_refused(tmp_path: Path) -> None:
    data_dir = _store_with_roots(tmp_path, "data")
    for variant in ("reports/P4-Gate/x", "REPORTS/p3-eval/p3-eval-cf330fdf543c", "LOGS"):
        with pytest.raises(DevInputError, match="protected path"):
            check_no_protected_path(data_dir / variant, data_dir=data_dir)
        with pytest.raises(DevInputError, match="protected path"):
            check_no_protected_path(data_dir / variant)


def test_identity_alone_refuses_a_case_variant_on_a_case_insensitive_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With name folding switched off, file identity still refuses the variant."""
    data_dir = _store_with_roots(tmp_path)
    if not _case_insensitive(tmp_path):
        pytest.skip("tmp_path is on a case-sensitive volume: no case variant is the same file")
    monkeypatch.setattr(guards, "_fold", _no_fold)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(data_dir / "REPORTS" / "P3-EVAL" / "y", data_dir=data_dir)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(data_dir / "LOGS", data_dir=data_dir)


def test_identity_refuses_an_alias_whose_names_differ(tmp_path: Path) -> None:
    """macOS firmlinks: ``/System/Volumes/Data/<p>`` is the same directory as ``<p>`` and no name
    rule or ``resolve()`` maps one to the other; only file identity sees it."""
    data_dir = _store_with_roots(tmp_path).resolve()
    alias = Path("/System/Volumes/Data" + str(data_dir))
    if not (alias.exists() and os.path.samefile(alias, data_dir)):
        pytest.skip("no firmlinked alias of tmp_path on this host")
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(alias / "logs" / "x", data_dir=data_dir)
    with pytest.raises(DevInputError, match="protected path"):
        check_no_protected_path(data_dir / "logs" / "x", data_dir=alias)


def test_legitimate_paths_still_pass_when_the_protected_roots_exist(tmp_path: Path) -> None:
    data_dir = _store_with_roots(tmp_path, "data")
    for ok in (
        data_dir / "reports" / "p4-iter2",
        data_dir / "reports" / "P4-ITER2" / "new",
        data_dir / "reports" / "p3-evaluation",
        data_dir / "labels" / "tier1",
        data_dir / "logs-archive",
        data_dir / "reports",
        data_dir,
        tmp_path / "elsewhere" / "logs",
    ):
        assert check_no_protected_path(ok, data_dir=data_dir) == ok
        assert check_no_protected_path(ok) == ok


@pytest.mark.parametrize(
    "name", ["BENCH-MEDIUM", "Bench-Medium", "BENCH-MEDIUM-I2", f"bench-medium-i{chr(0x0662)}"]
)
def test_case_and_unicode_variants_of_index_names_are_refused(name: str) -> None:
    """``check_index_name`` is an allow-list of the exact lowercase ASCII clone shape."""
    with pytest.raises(DevInputError, match="index"):
        check_index_name(name)


@pytest.mark.parametrize("name", ["BENCH-GATE", "Bench-Gate2", "bench-GATE-x"])
def test_case_variants_of_gate_corpora_are_refused_as_gate_corpora(name: str) -> None:
    with pytest.raises(DevInputError, match="gate corpus"):
        check_corpus(name)
    with pytest.raises(DevInputError, match="corpus"):
        check_corpus("BENCH-MEDIUM")


def test_only_g4_profiles_are_accepted_for_the_model_commands() -> None:
    assert check_profile("sensor_anomaly_debug") is RankingProfile.sensor_anomaly_debug
    with pytest.raises(DevInputError, match="training_data_mining"):
        check_profile("training_data_mining")
    with pytest.raises(DevInputError, match="profile"):
        check_profile("nope")
