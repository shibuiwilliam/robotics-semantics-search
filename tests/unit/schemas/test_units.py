"""Physical-quantity fields carry SI unit suffixes (CLAUDE.md 9.1)."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Final

import pytest
from pydantic import BaseModel

import robosearch.schemas as schemas_pkg

pytestmark = pytest.mark.unit

UNIT_SUFFIXES: Final[tuple[str, ...]] = (
    "_sec",
    "_m",
    "_mps",
    "_mps2",
    "_mps3",
    "_rad",
    "_n",
    "_nm",
    "_kg",
    "_w",
    "_j",
    "_db",
)

# A field "denotes a physical quantity" when one of its underscore-separated words is here.
PHYSICAL_WORDS: Final[frozenset[str]] = frozenset(
    {
        "mass",
        "force",
        "torque",
        "velocity",
        "vel",
        "speed",
        "duration",
        "energy",
        "power",
        "gravity",
        "length",
        "distance",
        "jerk",
        "penetration",
        "timestep",
        "fps",
    }
)

# Documented exceptions (keep short; each must be a real field, see the staleness test).
ALLOW_LIST: Final[dict[str, str]] = {
    "max_joint_torque_ratio": "dimensionless ratio max_i(|tau_i|/tau_i_max); name fixed by 4.1",
    "torque_sat_ratio": "dimensionless fraction of segment time at torque saturation; 4.6 name",
    "sax_tokens_force": "symbolic SAX strings, not a quantity; names fixed by 4.1",
    "sax_tokens_ee_vel": "symbolic SAX strings, not a quantity; names fixed by 4.1",
    "sax_tokens_torque": "symbolic SAX strings, not a quantity; names fixed by 4.1",
    "render_fps": "frame rate in Hz; no _hz suffix exists in the 9.1 list",
    "distance": "TsMatch.distance is the normalized (unitless) DTW distance, not meters",
}


def _all_models() -> list[type[BaseModel]]:
    found: dict[str, type[BaseModel]] = {}
    for info in pkgutil.iter_modules(schemas_pkg.__path__):
        mod = importlib.import_module(f"{schemas_pkg.__name__}.{info.name}")
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, BaseModel) and obj.__module__ == mod.__name__:
                found[f"{obj.__module__}.{obj.__qualname__}"] = obj
    return list(found.values())


def _fields() -> set[str]:
    return {name for m in _all_models() for name in m.model_fields}


def test_models_discovered() -> None:
    names = {m.__name__ for m in _all_models()}
    assert {"EpisodeRecord", "SegmentDocument", "SensorStats", "IndexManifest"} <= names


def test_physical_fields_have_unit_suffix_or_are_allow_listed() -> None:
    offenders: list[str] = []
    for model in _all_models():
        for name in model.model_fields:
            words = set(name.split("_"))
            if not words & PHYSICAL_WORDS:
                continue
            if name.endswith(UNIT_SUFFIXES) or name in ALLOW_LIST:
                continue
            offenders.append(f"{model.__name__}.{name}")
    assert offenders == []


def test_allow_list_has_no_stale_entries_and_stays_short() -> None:
    fields = _fields()
    assert set(ALLOW_LIST) <= fields
    assert len(ALLOW_LIST) <= 8


def test_suffixed_fields_use_exact_spec_names() -> None:
    assert {"object_mass_kg", "gravity_mps2", "disturbance_force_n", "total_energy_j"} <= _fields()
    assert {"duration_sec", "timestep_sec", "start_sec", "end_sec", "t_sec"} <= _fields()
