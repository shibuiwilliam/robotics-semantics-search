"""Export of a trained model for native evaluation in Vespa (``ltr.vespa_native``, ADR-0014).

No server: :func:`vespa_scores` evaluates the exported JSON with Vespa's decision (``x < t`` goes
left, nothing is done to the value) and must reproduce ``TrainedModel.predict``. The same models
and rows are scored by a real server in ``tests/integration/test_vespa_native_parity.py``, which
imports the builders of this module.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal

import lightgbm as lgb
import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.ltr.exporter import VespaExportError, export_vespa_json
from robosearch.ltr.trainer import TrainedModel
from robosearch.ltr.vespa_native import LIGHTGBM_ZERO, export_native_model, native_threshold
from robosearch.schemas import NATIVE_FUNCTION_PREFIX, feature_names, native_model_key

from .test_exporter_vespa import _raw_model  # pyright: ignore[reportPrivateUsage]
from .test_ranker_support import trained_model

F64 = NDArray[np.float64]
NAMES: Final[tuple[str, ...]] = feature_names()
K: Final[float] = float(np.float32(1e-35))
"""LightGBM's ``kZeroThreshold`` (a C ``float``), written out independently of the module."""
MASKED: Final[tuple[str, ...]] = ("rrf_rank_score", "duration_ratio", "channel_hit_count")


# ------------------------------------------------------------------------------ data and models
def realistic_matrix(rng: np.random.Generator, n: int) -> F64:
    """``(n, features)`` with the value kinds of FEATURE_SPEC: flags, counts, signed cosines and
    wide ranges, with many exact zeros (which make LightGBM split at +-1e-35)."""
    x = np.empty((n, len(NAMES)), dtype=np.float64)
    for j, name in enumerate(NAMES):
        if name.startswith("has_") or name.endswith(("_exact", "_flag", "_match")):
            x[:, j] = rng.integers(0, 2, size=n)
            continue
        if name == "channel_hit_count":
            x[:, j] = rng.integers(0, 7, size=n)
            continue
        if name.startswith(("cos_", "cross_modal")):
            x[:, j] = rng.uniform(-1.0, 1.0, size=n)
        elif name == "sensor_snr_db":
            x[:, j] = rng.normal(30.0, 12.0, size=n)
        else:
            x[:, j] = rng.normal(0.0, 3.0, size=n)
        x[rng.random(n) < 0.25, j] = 0.0
    return x


@lru_cache(maxsize=8)
def forest(
    seed: int,
    trees: int,
    mask: tuple[str, ...] = (),
    objective: Literal["lambdarank", "rank_xendcg"] = "lambdarank",
) -> TrainedModel:
    """A fitted LambdaMART model with exactly ``trees`` trees (no early stopping)."""
    rng = np.random.default_rng(seed)
    n, per_query = 6000, 25
    x = realistic_matrix(rng, n)
    z = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-9)
    signs = np.where(x < 0, -1.0, np.where(x > 0, 1.0, 0.0))
    signal = z @ rng.normal(size=len(NAMES)) + signs @ rng.normal(size=len(NAMES))
    signal = signal + 0.5 * rng.normal(size=n)
    grades = np.digitize(signal, np.quantile(signal, [0.35, 0.6, 0.8, 0.92]))
    used = tuple(f for f in NAMES if f not in mask)
    cols = [NAMES.index(f) for f in used]
    params: dict[str, Any] = {
        "objective": objective,
        "verbosity": -1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "feature_pre_filter": False,
    }
    booster = lgb.train(  # pyright: ignore[reportUnknownMemberType]
        params,
        lgb.Dataset(
            x[:, cols],
            label=grades,
            group=[per_query] * (n // per_query),
            feature_name=list(used),
            params=params,
        ),
        num_boost_round=trees,
    )
    return dataclasses.replace(
        trained_model(),
        booster=lgb.Booster(model_str=booster.model_to_string()),
        used_features=used,
        mask=tuple(sorted(mask)),
        seed=seed,
        best_iteration=trees,
    )


# ------------------------------------------------------------------------------ reading dumps
def internal_nodes(
    tree: Mapping[str, Any], path: tuple[tuple[int, float, bool], ...] = ()
) -> Iterator[tuple[Mapping[str, Any], tuple[tuple[int, float, bool], ...]]]:
    """Every split with the ``(feature index, threshold, went left)`` decisions leading to it."""
    if "split_feature" not in tree:
        return
    yield tree, path
    f, t = int(tree["split_feature"]), float(tree["threshold"])
    yield from internal_nodes(tree["left_child"], (*path, (f, t, True)))
    yield from internal_nodes(tree["right_child"], (*path, (f, t, False)))


def plain_dump(model: TrainedModel, directory: Path) -> dict[str, Any]:
    """The existing export with native feature names and UNCHANGED thresholds."""
    out = directory / "plain.json"
    export_vespa_json(model, out, name_map=lambda f: NATIVE_FUNCTION_PREFIX + f)
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return data


def rewritten(dump: Mapping[str, Any], rule: Callable[[float], float]) -> bytes:
    """``dump`` with every threshold replaced by ``rule(threshold)``."""
    copy: dict[str, Any] = json.loads(json.dumps(dump))
    for tree in copy["tree_info"]:
        for node, _ in list(internal_nodes(tree["tree_structure"])):
            node["threshold"] = rule(node["threshold"])  # pyright: ignore[reportIndexIssue]
    return json.dumps(copy, sort_keys=True, separators=(",", ":")).encode()


def adr_literal(threshold: float) -> float:
    """The rule as first written: one ulp up, without the near-zero case."""
    return math.nextafter(threshold, math.inf)


def lightgbm_goes_left(x: float, threshold: float) -> bool:
    """LightGBM's decision on a dense predict row (missing type None)."""
    return bool((0.0 if -K <= x <= K else x) <= threshold)


def threshold_rows(dump: Mapping[str, Any], seed: int) -> tuple[F64, int, int]:
    """Full-spec rows aimed at every split of ``dump`` (original thresholds): for each node three
    rows that satisfy the decisions above it and put the split feature at the threshold, one ulp
    below and one ulp above. Returns ``(rows, nodes, rows that arrive at their node)``, the last
    one counting only rows that still hold the intended value."""
    names = [str(n).removeprefix(NATIVE_FUNCTION_PREFIX) for n in dump["feature_names"]]
    column = [NAMES.index(n) for n in names]
    rng = np.random.default_rng(seed)
    nodes = [
        found for tree in dump["tree_info"] for found in internal_nodes(tree["tree_structure"])
    ]
    base = realistic_matrix(rng, 3 * len(nodes))
    pool: dict[int, list[float]] = {}
    for node, _ in nodes:
        t = float(node["threshold"])
        pool.setdefault(int(node["split_feature"]), [0.0, -1e6, 1e6]).extend(
            (t, math.nextafter(t, -math.inf), math.nextafter(t, math.inf))
        )
    reached = 0
    for k, (node, path) in enumerate(nodes):
        feature, t = int(node["split_feature"]), float(node["threshold"])
        for v, value in enumerate((t, math.nextafter(t, -math.inf), math.nextafter(t, math.inf))):
            row = base[3 * k + v]
            for f in {p[0] for p in path}:
                wanted = [(pt, left) for pf, pt, left in path if pf == f]
                if not all(lightgbm_goes_left(row[column[f]], pt) is lf for pt, lf in wanted):
                    row[column[f]] = next(
                        c
                        for c in pool[f]
                        if all(lightgbm_goes_left(c, pt) is lf for pt, lf in wanted)
                    )
            row[column[feature]] = value
            arrives = all(lightgbm_goes_left(row[column[f]], pt) is lf for f, pt, lf in path)
            reached += int(arrives and row[column[feature]] == value)
    return base, len(nodes), reached


def zero_band_rows(seed: int, n: int = 400) -> F64:
    """Rows full of values in and around LightGBM's zero band."""
    rng = np.random.default_rng(seed)
    x = realistic_matrix(rng, n)
    special = [0.0, -0.0, 5e-324, -5e-324, 1e-36, -1e-36, 1e-34, -1e-34]
    for edge in (-K, K):
        special += [edge, math.nextafter(edge, -math.inf), math.nextafter(edge, math.inf)]
    cells = rng.random(x.shape) < 0.5
    x[cells] = rng.choice(special, size=int(cells.sum()))
    return x


def vespa_scores(data: bytes, x: F64) -> F64:
    """The exported JSON evaluated as the server does it: ``x < threshold`` goes left."""
    doc: dict[str, Any] = json.loads(data)
    column = [NAMES.index(n.removeprefix(NATIVE_FUNCTION_PREFIX)) for n in doc["feature_names"]]
    out = np.empty(len(x), dtype=np.float64)
    for i, row in enumerate(x.tolist()):
        total = 0.0
        for tree in doc["tree_info"]:
            node = tree["tree_structure"]
            while "split_feature" in node:
                left = row[column[node["split_feature"]]] < node["threshold"]
                node = node["left_child"] if left else node["right_child"]
            total += node["leaf_value"]
        out[i] = total
    return out


# ------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def model() -> TrainedModel:
    return forest(11, 40)


@pytest.fixture(scope="module")
def masked() -> TrainedModel:
    return forest(12, 30, MASKED, "rank_xendcg")


# ------------------------------------------------------------------------------ the threshold
def test_the_zero_threshold_is_lightgbms() -> None:
    assert LIGHTGBM_ZERO == K == 1.0000000180025095e-35


ORDINARY: Final[tuple[float, ...]] = (
    0.5,
    -0.5,
    3.0,
    0.1 + 0.2,
    -1234.5678,
    1e-34,
    -1e-34,
    math.nextafter(K, math.inf),
    math.nextafter(-K, -math.inf),
    1e299,
    -1e299,
)
NEAR_ZERO: Final[tuple[float, ...]] = (
    K,
    -K,
    0.0,
    -0.0,
    1e-36,
    -1e-36,
    5e-324,
    -5e-324,
    math.nextafter(K, 0.0),
    math.nextafter(-K, 0.0),
)


@pytest.mark.parametrize("threshold", ORDINARY)
def test_an_ordinary_threshold_is_raised_by_one_ulp(threshold: float) -> None:
    assert native_threshold(threshold) == math.nextafter(threshold, math.inf)


@pytest.mark.parametrize("threshold", ORDINARY + NEAR_ZERO)
def test_the_native_predicate_is_lightgbms_for_every_value(threshold: float) -> None:
    native = native_threshold(threshold)
    probes = [0.0, -0.0, -1e300, 1e300, 0.7, -0.7]
    for center in (threshold, native, -K, K):
        probes += [center, math.nextafter(center, -math.inf), math.nextafter(center, math.inf)]
    for x in probes:
        assert (x < native) is lightgbm_goes_left(x, threshold), (x, threshold, native)


@pytest.mark.parametrize("threshold", [math.inf, -math.inf, math.nan, sys.float_info.max])
def test_a_threshold_without_a_finite_successor_is_refused(threshold: float) -> None:
    with pytest.raises(VespaExportError, match="finite"):
        native_threshold(threshold)


# ------------------------------------------------------------------------------------ export
def test_the_key_names_the_model_and_the_bytes_are_deterministic(model: TrainedModel) -> None:
    key, data = export_native_model(model)
    assert key == native_model_key(model.model_text())
    assert re.fullmatch(r"m_[0-9a-f]{12}", key)
    assert export_native_model(model) == (key, data)
    text = data.decode()
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    assert not re.search(r"(/Users/|/private/|/var/folders|/tmp/|file:/)", text)


def test_only_names_and_thresholds_differ_from_the_lightgbm_dump(
    model: TrainedModel, tmp_path: Path
) -> None:
    before = model.model_text()
    _, data = export_native_model(model)
    doc = json.loads(data)
    assert model.model_text() == before
    plain = plain_dump(model, tmp_path)
    assert set(doc) == set(plain)
    assert {"objective", "tree_info", "pandas_categorical"} <= set(doc)
    assert doc["feature_names"] == [f"ltr_{f}" for f in model.used_features]
    assert len(doc["tree_info"]) == model.booster.num_trees() == 40
    assert doc == json.loads(rewritten(plain, native_threshold))


def test_dumped_thresholds_carry_every_digit_of_the_model(
    model: TrainedModel, tmp_path: Path
) -> None:
    """The rows "exactly at a threshold" are only exact if the dump is: compare it with the text
    form of the model, which LightGBM predicts from."""
    text = [
        float(v)
        for line in model.model_text().splitlines()
        if line.startswith("threshold=")
        for v in line.removeprefix("threshold=").split()
    ]
    dumped: list[float] = []
    for tree in plain_dump(model, tmp_path)["tree_info"]:
        by_index = {
            int(n["split_index"]): float(n["threshold"])
            for n, _ in internal_nodes(tree["tree_structure"])
        }
        dumped += [by_index[i] for i in sorted(by_index)]
    assert text == dumped and len(text) > 300


def test_the_training_data_produces_the_near_zero_thresholds(
    model: TrainedModel, tmp_path: Path
) -> None:
    """Without them the near-zero rule would be untested."""
    found = {
        float(n["threshold"])
        for tree in plain_dump(model, tmp_path)["tree_info"]
        for n, _ in internal_nodes(tree["tree_structure"])
    }
    assert {-K, K} <= found


@pytest.mark.parametrize("which", ["model", "masked"])
def test_vespa_semantics_reproduce_the_model_at_and_around_every_threshold(
    which: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    trained: TrainedModel = request.getfixturevalue(which)
    _, data = export_native_model(trained)
    aimed, nodes, reached = threshold_rows(plain_dump(trained, tmp_path), seed=1)
    assert nodes >= 300 and reached == 3 * nodes
    x = np.vstack([aimed, zero_band_rows(2), realistic_matrix(np.random.default_rng(3), 300)])
    reference = trained.predict(x)
    np.testing.assert_allclose(vespa_scores(data, x), reference, rtol=0, atol=1e-12)
    assert len(np.unique(reference)) > 100


def test_unchanged_thresholds_do_not_reproduce_the_model(
    model: TrainedModel, tmp_path: Path
) -> None:
    """Negative control: the comparison above can fail."""
    plain = plain_dump(model, tmp_path)
    x, _, _ = threshold_rows(plain, seed=1)
    wrong = vespa_scores(rewritten(plain, lambda t: t), x)
    assert np.abs(wrong - model.predict(x)).max() > 1e-3


def test_one_ulp_alone_is_wrong_at_the_negative_zero_threshold(
    model: TrainedModel, tmp_path: Path
) -> None:
    """Why the near-zero rule exists: LightGBM reads -1e-35 as 0.0, which is above -1e-35."""
    plain = plain_dump(model, tmp_path)
    x = zero_band_rows(5, 600)
    got = vespa_scores(rewritten(plain, adr_literal), x)
    differs = np.abs(got - model.predict(x)) > 1e-6
    assert differs.any()
    assert (x[differs] == -K).any(axis=1).all()


# ------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize("zero_as_missing", [False, True])
def test_models_with_missing_value_handling_are_refused(zero_as_missing: bool) -> None:
    raw, _ = _raw_model(trained_model(), seed=4, zero_as_missing=zero_as_missing)
    with pytest.raises(VespaExportError, match="missing"):
        export_native_model(raw)


def _lightgbm_model(params: Mapping[str, Any], *, categorical: bool = False) -> TrainedModel:
    used = NAMES[:3]
    rng = np.random.default_rng(0)
    n = 400
    x = np.column_stack([rng.integers(0, 5, n), rng.normal(size=n), rng.normal(size=n)])
    y = (x[:, 0] % 2 == 0).astype(int) + (x[:, 1] > 0)
    full: dict[str, Any] = {
        "objective": "lambdarank",
        "verbosity": -1,
        "min_data_in_leaf": 5,
        "min_data_per_group": 5,
        "cat_smooth": 1,
        "seed": 0,
        "num_threads": 1,
        "feature_pre_filter": False,
        **params,
    }
    dataset = lgb.Dataset(
        x,
        label=y,
        group=[20] * (n // 20),
        feature_name=list(used),
        categorical_feature=[used[0]] if categorical else [],
        params=full,
    )
    booster = lgb.train(full, dataset, num_boost_round=5)  # pyright: ignore[reportUnknownMemberType]
    return dataclasses.replace(
        trained_model(),
        booster=lgb.Booster(model_str=booster.model_to_string()),
        used_features=used,
    )


def test_categorical_splits_are_refused() -> None:
    with pytest.raises(VespaExportError, match="decision_type"):
        export_native_model(_lightgbm_model({}, categorical=True))


def test_an_averaging_forest_is_refused() -> None:
    """The server sums the trees; a random forest averages them."""
    forest_model = _lightgbm_model(
        {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.7, "feature_fraction": 0.9}
    )
    with pytest.raises(VespaExportError, match="average"):
        export_native_model(forest_model)


def test_another_objective_is_refused() -> None:
    with pytest.raises(VespaExportError, match="objective"):
        export_native_model(_lightgbm_model({"objective": "regression"}))


def test_a_non_finite_threshold_is_refused() -> None:
    """LightGBM's dump writes an infinite threshold as 1e300: refused, not exported."""
    base = _lightgbm_model({})
    lines = base.model_text().split("\n")
    lines = [line for line in lines if not line.startswith("tree_sizes=")]
    at = next(i for i, line in enumerate(lines) if line.startswith("threshold="))
    values = lines[at].removeprefix("threshold=").split()
    lines[at] = "threshold=" + " ".join(["inf", *values[1:]])
    broken = dataclasses.replace(base, booster=lgb.Booster(model_str="\n".join(lines)))
    with pytest.raises(VespaExportError, match="finite"):
        export_native_model(broken)


# ------------------------------------------------------------------ another FEATURE_SPEC
def test_a_model_of_another_feature_spec_hash_is_refused() -> None:
    stale = dataclasses.replace(forest(11, 40), spec_hash="0" * 64)
    with pytest.raises(VespaExportError, match="FEATURE_SPEC"):
        export_native_model(stale)


@pytest.mark.parametrize(
    "names",
    [
        (NAMES[1], NAMES[0], *NAMES[2:]),  # another column order
        NAMES[:-1],
        (*NAMES, "retired_feature"),
    ],
    ids=["order", "missing", "extra"],
)
def test_a_model_with_other_feature_names_is_refused(names: tuple[str, ...]) -> None:
    stale = dataclasses.replace(forest(11, 40), feature_names=names)
    with pytest.raises(VespaExportError, match="FEATURE_SPEC"):
        export_native_model(stale)


@pytest.mark.parametrize(
    "used", [(NAMES[0], NAMES[0], NAMES[1]), (NAMES[0], NAMES[1], "retired_feature")]
)
def test_a_model_with_unusable_used_features_is_refused(used: tuple[str, ...]) -> None:
    stale = dataclasses.replace(_lightgbm_model({}), used_features=used)
    with pytest.raises(VespaExportError, match="used features"):
        export_native_model(stale)


# ------------------------------------------------------------------ linear trees
@pytest.mark.parametrize("rounds", [1, 5])
def test_linear_trees_are_refused(rounds: int) -> None:
    """A linear leaf computes ``const + coefficients . x``; the server would sum ``leaf_value``."""
    used = NAMES[:3]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 3))
    y = (x[:, 0] > 0).astype(int) * 2 + (x[:, 1] > 0)
    params: dict[str, Any] = {
        "objective": "lambdarank",
        "linear_tree": True,
        "verbosity": -1,
        "min_data_in_leaf": 5,
        "seed": 1,
        "num_threads": 1,
    }
    booster = lgb.train(  # pyright: ignore[reportUnknownMemberType]
        params,
        lgb.Dataset(x, label=y, group=[20] * 30, feature_name=list(used), params=params),
        num_boost_round=rounds,
    )
    text = booster.model_to_string()
    assert "is_linear=1" in text
    model = dataclasses.replace(
        trained_model(), booster=lgb.Booster(model_str=text), used_features=used
    )
    with pytest.raises(VespaExportError, match="linear"):
        export_native_model(model)
