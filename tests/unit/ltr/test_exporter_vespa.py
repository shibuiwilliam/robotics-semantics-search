"""Vespa JSON export: layout, name mapping and a pure-Python tree evaluator (Phase 5 parity seed).

The evaluator below re-implements LightGBM's numerical split decision from the exported JSON only
(thresholds, ``decision_type``, ``default_left``, ``missing_type``) and must reproduce
``Booster.predict`` within 1e-9. Row sets include NaN, exact zeros, denormal-scale values and values
sitting exactly on (and one ulp around) split thresholds.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

import lightgbm as lgb
import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.ltr import exporter
from robosearch.ltr._export import vespa
from robosearch.ltr.exporter import VespaExportError, export_vespa_json, vespa_feature_name
from robosearch.ltr.trainer import TrainedModel, TrainingSet, train_profile
from robosearch.schemas.ltr import RankingProfile, feature_names
from tests.unit.ltr.test_trainer_support import make_config, make_training_set

PROFILE = RankingProfile.sensor_anomaly_debug
# LightGBM kZeroThreshold is the FLOAT 1e-35f. Its dense-matrix predict path also snaps every input
# with |x| <= kZeroThreshold to exactly 0.0 before the tree walk (it matters only when a split
# threshold sits at +-kZeroThreshold, which LightGBM uses as the bin boundary around zero).
K_ZERO: Final[float] = float(np.float32(1e-35))
F64 = NDArray[np.float64]


# ------------------------------------------------------------------------- tree evaluator
@dataclasses.dataclass
class Visits:
    missing_taken: int = 0
    nan_to_zero: int = 0
    default_left: int = 0
    default_right: int = 0
    splits: int = 0


def eval_tree(node: Mapping[str, Any], value_of: Callable[[int], float], v: Visits) -> float:
    """Walk one ``tree_structure``; semantics of LightGBM ``Tree::NumericalDecision``."""
    while "split_feature" in node:
        assert node["decision_type"] == "<="
        x = value_of(int(node["split_feature"]))
        if -K_ZERO <= x <= K_ZERO:
            x = 0.0  # input snapping of Booster.predict (see K_ZERO)
        missing = node["missing_type"]
        v.splits += 1
        if np.isnan(x) and missing != "NaN":
            x = 0.0
            v.nan_to_zero += 1
        is_missing = (missing == "Zero" and -K_ZERO <= x <= K_ZERO) or (
            missing == "NaN" and np.isnan(x)
        )
        if is_missing:
            v.missing_taken += 1
            left = bool(node["default_left"])
            v.default_left += int(left)
            v.default_right += int(not left)
        else:
            left = x <= float(node["threshold"])
        node = node["left_child"] if left else node["right_child"]
    return float(node["leaf_value"])


def eval_model(doc: Mapping[str, Any], row: Mapping[str, float], v: Visits) -> float:
    names: list[str] = doc["feature_names"]
    return sum(eval_tree(t["tree_structure"], lambda i: row[names[i]], v) for t in doc["tree_info"])


def eval_matrix(
    doc: Mapping[str, Any], x: F64, used: tuple[str, ...], name_map: Callable[[str], str]
) -> tuple[F64, Visits]:
    v = Visits()
    out = np.empty(x.shape[0])
    mapped = [name_map(f) for f in used]
    for i in range(x.shape[0]):
        out[i] = eval_model(doc, dict(zip(mapped, x[i].tolist(), strict=True)), v)
    return out, v


def _thresholds(doc: Mapping[str, Any]) -> list[tuple[int, float]]:
    found: list[tuple[int, float]] = []

    def walk(node: Mapping[str, Any]) -> None:
        if "split_feature" in node:
            found.append((int(node["split_feature"]), float(node["threshold"])))
            walk(node["left_child"])
            walk(node["right_child"])

    for t in doc["tree_info"]:
        walk(t["tree_structure"])
    return found


def stress_rows(
    doc: Mapping[str, Any], n_features: int, *, seed: int, n: int = 600, with_nan: bool = True
) -> F64:
    """>= 500 rows: normal, zeros, tiny values, NaN cells and exact threshold hits (+-1 ulp)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, n_features)) * 2.0
    x[rng.random(x.shape) < 0.12] = 0.0
    tiny = rng.random(x.shape) < 0.04
    x[tiny] = rng.choice([1e-36, -1e-36, 1e-34, -1e-34, 1e-35, -1e-35], size=int(tiny.sum()))
    if with_nan:
        x[rng.random(x.shape) < 0.12] = np.nan
    ths = _thresholds(doc)
    if ths:
        for i in range(0, n // 3):
            f, t = ths[int(rng.integers(len(ths)))]
            x[i, f] = [t, np.nextafter(t, np.inf), np.nextafter(t, -np.inf)][i % 3]
    return x


def booster_scores(booster: lgb.Booster, x: F64) -> F64:
    out = booster.predict(x)  # pyright: ignore[reportUnknownMemberType]
    return np.asarray(out, dtype=np.float64)


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


# ---------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def ts() -> TrainingSet:
    return make_training_set(seed=0)


@pytest.fixture(scope="module")
def model(ts: TrainingSet) -> TrainedModel:
    return train_profile(ts, PROFILE, make_config(num_boost_round=30))


@pytest.fixture(scope="module")
def masked_model(ts: TrainingSet) -> TrainedModel:
    return train_profile(
        ts,
        PROFILE,
        make_config(num_boost_round=20),
        feature_mask=["rrf_rank_score", "duration_ratio", "channel_hit_count"],
    )


def _raw_model(
    base: TrainedModel, *, seed: int, zero_as_missing: bool
) -> tuple[TrainedModel, tuple[str, ...]]:
    """A booster trained WITH NaN / zeros (missing_type NaN or Zero), wrapped as a TrainedModel."""
    used = tuple(feature_names()[:6])
    rng = np.random.default_rng(seed)
    n = 1000
    x = rng.normal(size=(n, len(used)))
    x[rng.random(n) < 0.25, 0] = np.nan
    x[rng.random(n) < 0.25, 1] = np.nan
    x[rng.random(n) < 0.35, 2] = 0.0
    x[rng.random(n) < 0.35, 3] = 0.0
    signal: F64 = (
        np.nan_to_num(x[:, 0], nan=-1.5)
        + np.nan_to_num(x[:, 1], nan=1.5)
        + (x[:, 2] == 0.0) * 1.2
        - (x[:, 3] == 0.0) * 1.0
        + 0.3 * x[:, 4]
        + 0.3 * rng.normal(size=n)
    )
    ranks = np.argsort(np.argsort(signal))  # 0 .. n-1
    grades = np.asarray((ranks >= int(0.4 * n)).astype(np.int64) + (ranks >= int(0.7 * n)))
    grades = np.asarray(grades + (ranks >= int(0.9 * n)), dtype=np.int64)
    params: dict[str, Any] = {
        "objective": "lambdarank",
        "verbosity": -1,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "use_missing": True,
        "zero_as_missing": zero_as_missing,
        "feature_pre_filter": False,
    }
    booster = lgb.train(  # pyright: ignore[reportUnknownMemberType]
        params,
        lgb.Dataset(
            x, label=grades, group=[20] * (n // 20), feature_name=list(used), params=params
        ),
        num_boost_round=25,
    )
    reloaded = lgb.Booster(model_str=booster.model_to_string())
    return dataclasses.replace(base, booster=reloaded, used_features=used), used


# --------------------------------------------------------------------- name mapping
def test_vespa_feature_name_default_template() -> None:
    assert vespa_feature_name("cos_text_caption") == "attribute(cos_text_caption)"
    assert vespa_feature_name("x", template="query({name})") == "query(x)"


def test_vespa_feature_name_rejects_bad_input() -> None:
    for bad in ("", "a,b", "a:b", 'a"b', "a[0]", "a{b}", "a b"):
        with pytest.raises(VespaExportError):
            vespa_feature_name(bad)
    with pytest.raises(VespaExportError):
        vespa_feature_name("x", template="no_placeholder")


# ------------------------------------------------------------------------------ layout
def test_exported_layout_matches_the_lightgbm_dump(model: TrainedModel, tmp_path: Path) -> None:
    out = tmp_path / "vespa" / "lightgbm_model.json"
    sha = export_vespa_json(model, out)
    assert sha == hashlib.sha256(out.read_bytes()).hexdigest()
    doc = _load(out)
    ref = model.booster.dump_model(num_iteration=-1)  # pyright: ignore[reportUnknownMemberType]
    assert set(doc) == set(ref)  # no keys added, none dropped
    assert doc["feature_names"] == [vespa_feature_name(f) for f in model.used_features]
    assert len(doc["feature_names"]) == len(set(doc["feature_names"]))
    assert len(doc["tree_info"]) == model.booster.num_trees()
    assert doc["tree_info"] == ref["tree_info"]  # trees untouched, only names are mapped
    for key in ("feature_infos", "feature_importances"):  # name-keyed sections follow the mapping
        assert doc[key] == {vespa_feature_name(k): v for k, v in ref[key].items()}
    assert doc["objective"].startswith("lambdarank")
    assert doc["max_feature_idx"] == len(model.used_features) - 1


def test_masked_model_exports_only_used_features(
    masked_model: TrainedModel, tmp_path: Path
) -> None:
    out = tmp_path / "m.json"
    export_vespa_json(masked_model, out)
    doc = _load(out)
    assert doc["feature_names"] == [vespa_feature_name(f) for f in masked_model.used_features]
    assert len(doc["feature_names"]) == len(feature_names()) - 3
    assert "attribute(rrf_rank_score)" not in doc["feature_names"]


def test_output_is_deterministic_and_sorted(model: TrainedModel, tmp_path: Path) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert export_vespa_json(model, a) == export_vespa_json(model, b)
    assert a.read_bytes() == b.read_bytes()
    text = a.read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))


def test_custom_name_map_is_applied(model: TrainedModel, tmp_path: Path) -> None:
    out = tmp_path / "c.json"
    export_vespa_json(model, out, name_map=lambda n: f"query({n})")
    assert _load(out)["feature_names"][0] == f"query({model.used_features[0]})"


def test_colliding_name_map_is_refused(model: TrainedModel, tmp_path: Path) -> None:
    out = tmp_path / "c.json"
    with pytest.raises(VespaExportError, match=r"collide"):
        export_vespa_json(model, out, name_map=lambda _n: "same")
    assert not out.exists()


def test_invalid_mapped_name_is_refused(model: TrainedModel, tmp_path: Path) -> None:
    with pytest.raises(VespaExportError):
        export_vespa_json(model, tmp_path / "c.json", name_map=lambda n: f"a,{n}")


def test_write_is_atomic_and_leaves_no_temp_files(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "v" / "m.json"
    export_vespa_json(model, out)
    before = out.read_bytes()

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("injected")

    with monkeypatch.context() as mp:
        mp.setattr(vespa.os, "replace", boom)
        with pytest.raises(OSError, match="injected"):
            export_vespa_json(model, out, name_map=lambda n: f"query({n})")
    assert out.read_bytes() == before  # the previous file survives a failed rewrite
    assert [p.name for p in out.parent.iterdir()] == ["m.json"]


def test_fsync_before_replace(
    model: TrainedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def replace(a: str | Path, b: str | Path) -> None:
        events.append("replace")
        real_replace(a, b)

    with monkeypatch.context() as mp:
        mp.setattr(vespa.os, "fsync", fsync)
        mp.setattr(vespa.os, "replace", replace)
        export_vespa_json(model, tmp_path / "m.json")
    assert events.index("replace") == 1 and events[0] == "fsync"


def test_only_the_explicit_path_is_written(model: TrainedModel, tmp_path: Path) -> None:
    export_vespa_json(model, tmp_path / "deep" / "er" / "m.json")
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["deep/er/m.json"]


def test_no_absolute_paths_in_export(model: TrainedModel, tmp_path: Path) -> None:
    out = tmp_path / "m.json"
    export_vespa_json(model, out)
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert not re.search(r"(/Users/|/private/|/var/folders|/tmp/|file:/)", text)


# ------------------------------------------------------------------- tree evaluator parity
def test_tree_evaluator_matches_trained_model_on_500_rows(
    model: TrainedModel, tmp_path: Path
) -> None:
    out = tmp_path / "m.json"
    export_vespa_json(model, out)
    doc = _load(out)
    x = stress_rows(doc, len(model.used_features), seed=1, n=600, with_nan=True)
    cols = [model.feature_names.index(f) for f in model.used_features]
    assert cols == list(range(len(model.used_features)))  # unmasked: identity layout
    got, visits = eval_matrix(doc, x, model.used_features, vespa_feature_name)
    ref = booster_scores(model.booster, x)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)
    assert visits.splits > 5000
    assert visits.nan_to_zero > 100  # missing_type None: NaN is read as 0.0 before the compare


def test_tree_evaluator_matches_model_predict_on_finite_rows(
    model: TrainedModel, ts: TrainingSet, tmp_path: Path
) -> None:
    out = tmp_path / "m.json"
    export_vespa_json(model, out)
    doc = _load(out)
    x = np.vstack([ts.X[:300], stress_rows(doc, len(feature_names()), seed=2, with_nan=False)])
    assert x.shape[0] >= 500
    got, _ = eval_matrix(doc, x, model.used_features, vespa_feature_name)
    np.testing.assert_allclose(got, model.predict(x), rtol=0, atol=1e-9)


def test_tree_evaluator_on_masked_model(masked_model: TrainedModel, tmp_path: Path) -> None:
    out = tmp_path / "m.json"
    export_vespa_json(masked_model, out)
    doc = _load(out)
    full = stress_rows(doc, len(feature_names()), seed=3, n=600, with_nan=False)
    cols = [masked_model.feature_names.index(f) for f in masked_model.used_features]
    got, _ = eval_matrix(doc, full[:, cols], masked_model.used_features, vespa_feature_name)
    np.testing.assert_allclose(got, masked_model.predict(full), rtol=0, atol=1e-9)


def test_strict_export_refuses_missing_handling_models(model: TrainedModel, tmp_path: Path) -> None:
    nan_model, _ = _raw_model(model, seed=4, zero_as_missing=False)
    out = tmp_path / "nan.json"
    with pytest.raises(VespaExportError, match="missing"):
        export_vespa_json(nan_model, out)
    assert not out.exists()
    zero_model, _ = _raw_model(model, seed=5, zero_as_missing=True)
    with pytest.raises(VespaExportError, match="missing"):
        export_vespa_json(zero_model, out)


@pytest.mark.parametrize(("seed", "zero_as_missing"), [(4, False), (5, True), (6, False)])
def test_tree_evaluator_missing_value_branches(
    model: TrainedModel, tmp_path: Path, seed: int, zero_as_missing: bool
) -> None:
    raw, used = _raw_model(model, seed=seed, zero_as_missing=zero_as_missing)
    out = tmp_path / "m.json"
    export_vespa_json(raw, out, strict=False)
    doc = _load(out)
    kinds: set[str] = set()

    def collect(node: Mapping[str, Any]) -> None:
        if "split_feature" in node:
            kinds.add(f"{node['missing_type']}/{node['default_left']}")
            collect(node["left_child"])
            collect(node["right_child"])

    for t in doc["tree_info"]:
        collect(t["tree_structure"])
    wanted = "Zero" if zero_as_missing else "NaN"
    assert any(k.startswith(wanted) for k in kinds), kinds

    x = stress_rows(doc, len(used), seed=seed, n=800, with_nan=True)
    got, visits = eval_matrix(doc, x, used, vespa_feature_name)
    ref = booster_scores(raw.booster, x)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)
    assert visits.missing_taken > 200
    assert visits.default_left > 0 and visits.default_right > 0  # both default directions walked


def test_evaluator_is_sensitive_to_a_wrong_default_direction(
    model: TrainedModel, tmp_path: Path
) -> None:
    """Guard of the guard: flipping every default direction must break parity."""
    raw, used = _raw_model(model, seed=4, zero_as_missing=False)
    out = tmp_path / "m.json"
    export_vespa_json(raw, out, strict=False)
    doc = _load(out)

    def flip(node: dict[str, Any]) -> None:
        if "split_feature" in node:
            node["default_left"] = not node["default_left"]
            flip(node["left_child"])
            flip(node["right_child"])

    for t in doc["tree_info"]:
        flip(t["tree_structure"])
    x = stress_rows(doc, len(used), seed=4, n=800, with_nan=True)
    got, _ = eval_matrix(doc, x, used, vespa_feature_name)
    ref = booster_scores(raw.booster, x)
    assert np.abs(got - ref).max() > 1e-3


def test_categorical_splits_are_refused(model: TrainedModel, tmp_path: Path) -> None:
    used = tuple(feature_names()[:3])
    rng = np.random.default_rng(0)
    n = 400
    x = np.column_stack([rng.integers(0, 5, n), rng.normal(size=n), rng.normal(size=n)])
    y = (x[:, 0] % 2 == 0).astype(int) + (x[:, 1] > 0)
    params: dict[str, Any] = {
        "objective": "lambdarank",
        "verbosity": -1,
        "min_data_in_leaf": 5,
        "min_data_per_group": 5,
        "cat_smooth": 1,
        "seed": 0,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "feature_pre_filter": False,
    }
    booster = lgb.train(  # pyright: ignore[reportUnknownMemberType]
        params,
        lgb.Dataset(
            x,
            label=y,
            group=[20] * (n // 20),
            feature_name=list(used),
            categorical_feature=[used[0]],
            params=params,
        ),
        num_boost_round=10,
    )
    cat = dataclasses.replace(
        model, booster=lgb.Booster(model_str=booster.model_to_string()), used_features=used
    )
    with pytest.raises(VespaExportError, match=r"decision_type"):
        export_vespa_json(cat, tmp_path / "cat.json", strict=False)


def test_feature_name_mismatch_between_model_and_dump_is_refused(
    model: TrainedModel, tmp_path: Path
) -> None:
    wrong = dataclasses.replace(model, used_features=tuple(reversed(model.used_features)))
    with pytest.raises(VespaExportError, match="feature"):
        export_vespa_json(wrong, tmp_path / "w.json")


def test_exporter_facade_reexports() -> None:
    assert exporter.export_vespa_json is vespa.export_vespa_json
    assert exporter.vespa_feature_name is vespa.vespa_feature_name
