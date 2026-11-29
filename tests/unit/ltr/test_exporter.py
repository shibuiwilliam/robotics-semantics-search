"""Model artifact packaging: export -> load round trip, integrity, staleness, atomicity (P3-08)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from robosearch.ltr import exporter
from robosearch.ltr.exporter import (
    ModelExistsError,
    ModelIntegrityError,
    ModelManifest,
    StaleModelError,
    export_model_dir,
    latest_model_dir,
    list_models,
    load_manifest,
    load_model_dir,
)
from robosearch.ltr.trainer import (
    MlflowConfig,
    ModelArtifactError,
    TrainedModel,
    TrainingSet,
    train_profile,
)
from robosearch.schemas.ltr import RankingProfile, feature_names
from robosearch.settings import clear_settings_cache
from tests.unit.ltr.test_trainer_support import make_config, make_training_set

PROFILE = RankingProfile.sensor_anomaly_debug
T0 = datetime(2026, 11, 28, 12, 0, 0, 123456, tzinfo=UTC)
VERSION_RE = re.compile(r"^\d{8}T\d{12}Z-[0-9a-f]{12}$")
FILES = ("manifest.json", "model.json", "model.txt")


@pytest.fixture(scope="module")
def ts() -> TrainingSet:
    return make_training_set(seed=0)


@pytest.fixture(scope="module")
def model(ts: TrainingSet) -> TrainedModel:
    return train_profile(ts, PROFILE, make_config(num_boost_round=25))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _export(model: TrainedModel, tmp_path: Path, name: str = "v1") -> Path:
    out = tmp_path / "models" / PROFILE.value / name
    export_model_dir(model, out, created_at=T0)
    return out


def _read(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _reseal_manifest(out: Path, **changes: Any) -> None:
    """Forge a manifest with a VALID self hash (an attacker who also fixes the manifest)."""
    d = _read(out / "manifest.json")
    d.pop("manifest_sha256")
    d.update(changes)
    (out / "manifest.json").write_text(ModelManifest.sealed(**d).to_json(), encoding="utf-8")


# ----------------------------------------------------------------------------- round trip
def test_round_trip_scores_equal(model: TrainedModel, ts: TrainingSet, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    back = load_model_dir(out)
    assert isinstance(back, TrainedModel)
    rng = np.random.default_rng(11)
    mats = [
        ts.X,  # real-like (the planted synthetic ranking problem)
        make_training_set(seed=5).X,
        rng.normal(size=(500, len(feature_names()))) * 3.0,
        rng.uniform(-1e3, 1e3, size=(200, len(feature_names()))),
        np.zeros((3, len(feature_names()))),
    ]
    for x in mats:
        np.testing.assert_allclose(back.predict(x), model.predict(x), rtol=0, atol=1e-9)
    assert back.sidecar() == model.sidecar()
    assert back.profile == model.profile
    assert back.feature_names == model.feature_names
    assert back.model_text() == model.model_text()


def test_manifest_contents(model: TrainedModel, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    m = load_manifest(out)
    assert m.profile == PROFILE.value
    assert m.feature_names == feature_names()
    assert m.feature_spec_hash == model.spec_hash
    assert m.objective == model.config.objective
    assert m.model_sha256 == _sha(out / "model.txt")
    assert m.sidecar_sha256 == _sha(out / "model.json")
    assert m.trainer_config_sha256 == model.config_sha256
    assert m.dataset_fingerprint == model.dataset_fingerprint
    assert m.seed == model.seed
    assert m.metrics == model.metrics
    assert m.created_at == "2026-11-28T12:00:00.123456Z"
    assert m.version == f"20261128T120000123456Z-{m.model_sha256[:12]}"
    assert VERSION_RE.match(m.version)
    assert m.robosearch_version
    assert sorted(p.name for p in out.iterdir()) == sorted(FILES)
    raw = _read(out / "manifest.json")
    assert list(raw) == sorted(raw)  # deterministic JSON: sorted keys
    assert raw["manifest_sha256"] == m.compute_sha256()


def test_export_is_deterministic(model: TrainedModel, tmp_path: Path) -> None:
    a = _export(model, tmp_path, "a")
    b = _export(model, tmp_path, "b")
    for f in FILES:
        assert (a / f).read_bytes() == (b / f).read_bytes()


def test_default_layout_under_root(model: TrainedModel, tmp_path: Path) -> None:
    m = export_model_dir(model, root=tmp_path, created_at=T0)
    out = tmp_path / PROFILE.value / m.version
    assert out.is_dir()
    assert load_manifest(out) == m
    assert VERSION_RE.match(out.name)


def test_default_root_is_settings_models_dir(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(tmp_path / "data"))
    clear_settings_cache()
    try:
        m = export_model_dir(model, created_at=T0)
        assert (
            tmp_path / "data" / "models" / PROFILE.value / m.version / "manifest.json"
        ).is_file()
        assert latest_model_dir(PROFILE) == tmp_path / "data" / "models" / PROFILE.value / m.version
    finally:
        monkeypatch.undo()
        clear_settings_cache()


def test_created_at_must_be_utc_aware(model: TrainedModel, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="UTC"):
        export_model_dir(model, tmp_path / "x", created_at=datetime(2026, 1, 1))
    # an aware non-UTC time is converted, not rejected
    jst = timezone(timedelta(hours=9))
    m = export_model_dir(model, tmp_path / "y", created_at=datetime(2026, 1, 1, 9, tzinfo=jst))
    assert m.created_at.startswith("2026-01-01T00:00:00")


def test_manifest_fields_are_validated() -> None:
    with pytest.raises(ValueError):
        ModelManifest.sealed(profile="nope")


# -------------------------------------------------------------------------- never overwrite
def test_existing_version_dir_is_never_overwritten(model: TrainedModel, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    before = {f: (out / f).read_bytes() for f in FILES}
    with pytest.raises(ModelExistsError):
        export_model_dir(model, out, created_at=T0 + timedelta(seconds=5))
    assert {f: (out / f).read_bytes() for f in FILES} == before
    assert sorted(p.name for p in out.parent.iterdir()) == ["v1"]  # no temp dir left behind


def test_existing_empty_dir_is_not_replaced_either(model: TrainedModel, tmp_path: Path) -> None:
    out = tmp_path / "m" / "empty"
    out.mkdir(parents=True)
    with pytest.raises(ModelExistsError):
        export_model_dir(model, out, created_at=T0)
    assert list(out.iterdir()) == []


def test_existing_file_at_target_is_refused(model: TrainedModel, tmp_path: Path) -> None:
    out = tmp_path / "m" / "file"
    out.parent.mkdir()
    out.write_text("x")
    with pytest.raises(ModelExistsError):
        export_model_dir(model, out, created_at=T0)
    assert out.read_text() == "x"


# ----------------------------------------------------------------------------- atomicity
def test_failure_before_rename_leaves_nothing_visible(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "m" / "v1"

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("injected failure before rename")

    with monkeypatch.context() as mp:
        mp.setattr(exporter.os, "rename", boom)
        with pytest.raises(OSError, match="injected"):
            export_model_dir(model, out, created_at=T0)
    assert not out.exists()
    assert list(out.parent.iterdir()) == []  # temp dir cleaned up too
    export_model_dir(model, out, created_at=T0)  # and the version is still free
    assert load_manifest(out).version


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4])
def test_failure_during_fsync_leaves_nothing_visible(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: int
) -> None:
    out = tmp_path / "m" / "v1"
    real = os.fsync
    calls = {"n": 0}

    def flaky(fd: int) -> None:
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise OSError("injected fsync failure")
        real(fd)

    with monkeypatch.context() as mp:
        mp.setattr(exporter.os, "fsync", flaky)
        with pytest.raises(OSError, match="injected"):
            export_model_dir(model, out, created_at=T0)
    assert not out.exists()
    assert list(out.parent.iterdir()) == []


def test_keyboard_interrupt_also_cleans_up(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "m" / "v1"

    def stop(*_a: object, **_k: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(exporter.os, "rename", stop)
        with pytest.raises(KeyboardInterrupt):
            export_model_dir(model, out, created_at=T0)
    assert list(out.parent.iterdir()) == []


def test_everything_is_fsynced_before_the_rename(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    real_fsync, real_rename = os.fsync, os.rename

    def fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def rename(src: str | Path, dst: str | Path) -> None:
        events.append("rename")
        real_rename(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(exporter.os, "fsync", fsync)
        mp.setattr(exporter.os, "rename", rename)
        export_model_dir(model, tmp_path / "m" / "v1", created_at=T0)
    # 3 files + the temp directory entry are durable BEFORE the rename publishes them; the parent
    # directory is synced after it.
    assert events.index("rename") == 4
    assert events[:4] == ["fsync"] * 4
    assert events[5:] == ["fsync"]
    assert events.count("rename") == 1


def test_stale_temp_dirs_are_invisible(model: TrainedModel, tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / PROFILE.value / ".v9.tmp-deadbeef").mkdir(parents=True)  # crashed exporter
    (root / PROFILE.value / ".v9.tmp-deadbeef" / "manifest.json").write_text("{}")
    assert latest_model_dir(PROFILE, root) is None
    assert list_models(root) == []
    m = export_model_dir(model, root=root, created_at=T0)
    assert latest_model_dir(PROFILE, root) == root / PROFILE.value / m.version


def test_concurrent_exports_of_the_same_version(model: TrainedModel, tmp_path: Path) -> None:
    out = tmp_path / "m" / "v1"
    n = 8
    barrier = threading.Barrier(n)
    results: list[str] = []
    errors: list[BaseException] = []

    def work() -> None:
        barrier.wait()
        try:
            export_model_dir(model, out, created_at=T0)
            results.append("ok")
        except ModelExistsError:
            results.append("exists")
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert results.count("ok") == 1
    assert results.count("exists") == n - 1
    assert [p.name for p in out.parent.iterdir()] == ["v1"]  # losers left no temp dirs
    back = load_model_dir(out)  # the winner's directory is complete and verifies
    x = make_training_set(seed=2).X
    np.testing.assert_allclose(back.predict(x), model.predict(x), rtol=0, atol=1e-9)


def test_concurrent_exports_of_distinct_versions_all_succeed(
    model: TrainedModel, tmp_path: Path
) -> None:
    root = tmp_path / "root"
    n = 6
    barrier = threading.Barrier(n)
    errors: list[BaseException] = []

    def work(i: int) -> None:
        barrier.wait()
        try:
            export_model_dir(model, root=root, created_at=T0 + timedelta(seconds=i))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    refs = list_models(root)
    assert len(refs) == n
    for ref in refs:
        load_model_dir(ref.path)


# --------------------------------------------------------------------------- integrity
def test_tampered_model_text_is_detected(model: TrainedModel, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    raw = bytearray((out / "model.txt").read_bytes())
    pos = raw.index(b"leaf_value=") + len(b"leaf_value=") + 2
    raw[pos] = ord("7") if raw[pos] != ord("7") else ord("3")  # still valid text, other model
    (out / "model.txt").write_bytes(bytes(raw))
    with pytest.raises(ModelIntegrityError, match=r"model\.txt"):
        load_model_dir(out)
    with pytest.raises(ModelIntegrityError):
        load_manifest(out)


def test_single_bit_flip_anywhere_in_model_text_is_detected(
    model: TrainedModel, tmp_path: Path
) -> None:
    out = _export(model, tmp_path)
    raw = bytearray((out / "model.txt").read_bytes())
    raw[len(raw) // 2] ^= 0x01
    (out / "model.txt").write_bytes(bytes(raw))
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)


def test_edited_sidecar_is_detected(model: TrainedModel, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    side = _read(out / "model.json")
    side["seed"] = side["seed"] + 1
    _write_json(out / "model.json", side)
    with pytest.raises(ModelIntegrityError, match=r"model\.json"):
        load_model_dir(out)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_threads", 99),
        ("baseline_metrics", {}),
        ("search_results", [1]),
        ("trainer_config", {}),
    ],
)
def test_edit_of_sidecar_field_absent_from_manifest_needs_the_sidecar_hash(
    model: TrainedModel, tmp_path: Path, field: str, value: Any
) -> None:
    out = _export(model, tmp_path)
    side = _read(out / "model.json")
    side[field] = value
    _write_json(out / "model.json", side)
    with pytest.raises(ModelIntegrityError, match=r"model\.json"):
        load_model_dir(out)


def test_edited_manifest_hash_is_detected(model: TrainedModel, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    man = _read(out / "manifest.json")
    man["model_sha256"] = "0" * 64
    _write_json(out / "manifest.json", man)
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("created_at", "2000-01-01T00:00:00.000000Z"),
        ("version", "20000101T000000000000Z-aaaaaaaaaaaa"),
        ("robosearch_version", "9.9.9"),
        ("seed", 12345),
        ("profile", RankingProfile.training_data_mining.value),
        ("metrics", {"test": {"ndcg@10": 1.0}}),
    ],
)
def test_edited_manifest_field_is_detected(
    model: TrainedModel, tmp_path: Path, field: str, value: Any
) -> None:
    out = _export(model, tmp_path)
    man = _read(out / "manifest.json")
    man[field] = value
    _write_json(out / "manifest.json", man)
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("profile", RankingProfile.training_data_mining.value),
        ("seed", 999),
        ("metrics", {"test": {"ndcg@10": 1.0}}),
        ("dataset_fingerprint", "f" * 64),
        ("objective", "rank_xendcg"),
        ("best_iteration", 999),
        ("trainer_config_sha256", "e" * 64),
    ],
)
def test_resealed_manifest_disagreeing_with_sidecar_is_detected(
    model: TrainedModel, tmp_path: Path, field: str, value: Any
) -> None:
    out = _export(model, tmp_path)
    _reseal_manifest(out, **{field: value})
    with pytest.raises(ModelIntegrityError, match="disagrees"):
        load_model_dir(out)


def test_resealed_manifest_with_swapped_hashes_is_detected(
    model: TrainedModel, tmp_path: Path
) -> None:
    out = _export(model, tmp_path)
    man = _read(out / "manifest.json")
    _reseal_manifest(out, model_sha256=man["sidecar_sha256"], sidecar_sha256=man["model_sha256"])
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)


def test_edited_sidecar_with_fixed_sidecar_hash_but_stale_manifest_hash(
    model: TrainedModel, tmp_path: Path
) -> None:
    out = _export(model, tmp_path)
    side = _read(out / "model.json")
    side["seed"] = 77
    _write_json(out / "model.json", side)
    man = _read(out / "manifest.json")
    man["sidecar_sha256"] = _sha(out / "model.json")  # forgot to reseal the manifest
    _write_json(out / "manifest.json", man)
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)


@pytest.mark.parametrize("victim", FILES)
def test_missing_file_is_an_integrity_error(
    model: TrainedModel, tmp_path: Path, victim: str
) -> None:
    out = _export(model, tmp_path)
    (out / victim).unlink()
    with pytest.raises(ModelIntegrityError, match=victim.replace(".", r"\.")):
        load_model_dir(out)


def test_missing_directory_and_garbage_manifest(model: TrainedModel, tmp_path: Path) -> None:
    with pytest.raises(ModelIntegrityError):
        load_model_dir(tmp_path / "nope")
    out = _export(model, tmp_path)
    (out / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)
    (out / "manifest.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)


def test_unknown_manifest_key_is_refused(model: TrainedModel, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    man = _read(out / "manifest.json")
    man["extra"] = 1
    _write_json(out / "manifest.json", man)
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)


def test_integrity_errors_are_model_artifact_errors(model: TrainedModel, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    (out / "model.txt").write_text("garbage", encoding="utf-8")
    with pytest.raises(ModelArtifactError):
        load_model_dir(out)


# ------------------------------------------------------------------------------ staleness
def test_stale_feature_spec_hash_is_refused(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _export(model, tmp_path)
    monkeypatch.setattr(exporter, "feature_spec_hash", lambda: "9" * 64)
    with pytest.raises(StaleModelError, match="FEATURE_SPEC"):
        load_model_dir(out)
    # the files themselves are intact: only the running code moved on
    assert load_manifest(out).feature_spec_hash == model.spec_hash


def test_feature_order_is_checked_against_running_code(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _export(model, tmp_path)
    monkeypatch.setattr(exporter, "feature_names", lambda: tuple(reversed(feature_names())))
    with pytest.raises(StaleModelError, match="order"):
        load_model_dir(out)


def test_stale_errors_are_model_artifact_errors(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _export(model, tmp_path)
    monkeypatch.setattr(exporter, "feature_spec_hash", lambda: "9" * 64)
    with pytest.raises(ModelArtifactError):
        load_model_dir(out)


def test_integrity_is_checked_before_staleness(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _export(model, tmp_path)
    (out / "model.txt").write_text("garbage", encoding="utf-8")
    monkeypatch.setattr(exporter, "feature_spec_hash", lambda: "9" * 64)
    with pytest.raises(ModelIntegrityError):
        load_model_dir(out)


# ------------------------------------------------------------------ latest / list ordering
def test_latest_model_dir_picks_the_highest_version(model: TrainedModel, tmp_path: Path) -> None:
    root = tmp_path / "root"
    stamps = [T0, T0 + timedelta(seconds=1), T0 - timedelta(days=400), T0 + timedelta(days=400)]
    made = {export_model_dir(model, root=root, created_at=t).version for t in stamps}
    assert len(made) == len(stamps)
    assert latest_model_dir(PROFILE, root) == root / PROFILE.value / max(made)
    names = [r.version for r in list_models(root)]
    assert names == sorted(made)
    assert all(r.profile == PROFILE.value for r in list_models(root))


def test_latest_is_per_profile_and_accepts_str(model: TrainedModel, tmp_path: Path) -> None:
    root = tmp_path / "root"
    m = export_model_dir(model, root=root, created_at=T0)
    assert latest_model_dir(PROFILE.value, root) == root / PROFILE.value / m.version
    assert latest_model_dir(RankingProfile.training_data_mining, root) is None
    with pytest.raises(ValueError):
        latest_model_dir("not-a-profile", root)


def test_latest_ignores_incomplete_and_foreign_dirs(model: TrainedModel, tmp_path: Path) -> None:
    root = tmp_path / "root"
    m = export_model_dir(model, root=root, created_at=T0)
    pdir = root / PROFILE.value
    (pdir / "99991231T235959999999Z-ffffffffffff").mkdir()  # newer name but no manifest
    (pdir / "junk").mkdir()
    (pdir / "note.txt").write_text("x")
    (root / "not_a_profile" / "20300101T000000000000Z-aaaaaaaaaaaa").mkdir(parents=True)
    assert latest_model_dir(PROFILE, root) == pdir / m.version
    assert [r.version for r in list_models(root)] == [m.version]


def test_list_models_on_missing_root(tmp_path: Path) -> None:
    assert list_models(tmp_path / "nope") == []
    assert latest_model_dir(PROFILE, tmp_path / "nope") is None


# ----------------------------------------------------------------------- no absolute paths
_ABS = re.compile(r"(/Users/|/private/|/var/folders|/tmp/|/home/|file:/|[A-Za-z]:\\)")


def _string_values(obj: object) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in cast(dict[str, object], obj).items() for s in [k, *_string_values(v)]]
    if isinstance(obj, list):
        return [s for v in cast(list[object], obj) for s in _string_values(v)]
    return []


def test_no_absolute_paths_in_any_written_file(model: TrainedModel, tmp_path: Path) -> None:
    out = _export(model, tmp_path)
    for f in FILES:
        text = (out / f).read_text(encoding="utf-8")
        assert str(tmp_path) not in text, f
        assert not _ABS.search(text), f
    for f in ("manifest.json", "model.json"):
        for s in _string_values(_read(out / f)):
            assert not s.startswith(("/", "~", "file:", "sqlite:")), (f, s)


def test_the_mlflow_store_path_never_reaches_the_sidecar(ts: TrainingSet, tmp_path: Path) -> None:
    """The trainer sidecar drops the ``mlflow`` section (a store path is not a training knob),
    so a model trained with an explicit tracking URI exports cleanly and carries no path."""
    store = (tmp_path / "mlruns").as_uri()
    cfg = make_config(num_boost_round=5, mlflow=MlflowConfig(tracking_uri=store))
    model = train_profile(ts, PROFILE, cfg)
    out = tmp_path / "m" / "v1"
    export_model_dir(model, out, created_at=T0)
    for f in out.iterdir():
        assert str(tmp_path) not in f.read_text(encoding="utf-8"), f.name
        assert "mlruns" not in f.read_text(encoding="utf-8"), f.name
    assert load_model_dir(out).sidecar() == model.sidecar()
