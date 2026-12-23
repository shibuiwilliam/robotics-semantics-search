"""Pin test of the fresh evaluation corpus config ``bench-gate2`` (ADR-0019 D-10).

``bench-gate2`` is a copy of ``bench-gate`` with run seed 5001 and its own name. This test pins
the config only: it never computes a corpus fingerprint and never builds the corpus (Pass 1 and
Pass 2 run later, after the G3 latency run).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Final, cast

import pytest
import yaml

from robosearch.sim import corpus
from robosearch.sim.corpus import CorpusConfig, load_corpus_config

pytestmark = pytest.mark.unit

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
CONFIG_DIR: Final[Path] = REPO_ROOT / "configs" / "sim"
GATE2_PATH: Final[Path] = CONFIG_DIR / "bench-gate2.yaml"
GATE_PATH: Final[Path] = CONFIG_DIR / "bench-gate.yaml"
RUN_SEED: Final[int] = 5001
# Run seeds of the other corpora (CLAUDE.md status / ADR-0019 D-10): 1001 to 1004 and 4001.
OTHER_CORPUS_SEEDS: Final[frozenset[int]] = frozenset({1001, 1002, 1003, 1004, 4001, 6001, 6101})
# The only fields that may differ from bench-gate.yaml (the name and seed force them).
ALLOWED_DIFFERENCES: Final[frozenset[str]] = frozenset({"name", "description", "pass1.run_seed"})


def _raw(path: Path) -> dict[str, Any]:
    data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return cast(dict[str, Any], data)


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        mapping = cast(dict[object, Any], value)
        out: dict[str, Any] = {}
        for key, item in mapping.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def test_loads_through_the_real_loader() -> None:
    cfg = load_corpus_config("bench-gate2")
    assert isinstance(cfg, CorpusConfig)
    assert load_corpus_config(GATE2_PATH) == cfg


def test_name_seed_and_sizes() -> None:
    cfg = load_corpus_config("bench-gate2")
    assert cfg.name == "bench-gate2"
    assert "bench-gate2" in cfg.description
    assert "bench-gate:" not in cfg.description
    assert cfg.pass1.run_seed == RUN_SEED == 5001
    assert cfg.pass1.n_episodes == 600
    assert cfg.render_budget() == 60


def test_run_seed_differs_from_every_other_corpus() -> None:
    seeds: dict[str, int] = {}
    for path in sorted(CONFIG_DIR.glob("bench-*.yaml")):
        if path.stem.startswith("bench-erplan"):
            # the Phase 7 E2 corpora (seed 7101; the reference run shares it by design: the same
            # slots); pinned by tests/unit/sim/test_er_planned_config.py
            continue
        seeds[path.stem] = load_corpus_config(path).pass1.run_seed
    assert "bench-gate2" in seeds and "bench-gate" in seeds
    others = {name: seed for name, seed in seeds.items() if name != "bench-gate2"}
    assert RUN_SEED not in others.values()
    assert len(set(others.values())) == len(others)  # the other configs do not collide either
    assert RUN_SEED not in OTHER_CORPUS_SEEDS
    # The documented seeds are really the ones in use (the list above does not rot silently).
    assert set(others.values()) <= OTHER_CORPUS_SEEDS


def test_equals_bench_gate_except_the_allowed_fields() -> None:
    gate = _flatten(_raw(GATE_PATH))
    gate2 = _flatten(_raw(GATE2_PATH))
    assert gate.keys() == gate2.keys()
    differing = {key for key in gate if gate[key] != gate2[key]}
    assert differing == set(ALLOWED_DIFFERENCES)
    # Same statement on the validated models, and the identity hashes really do differ.
    cfg_gate = load_corpus_config("bench-gate")
    cfg_gate2 = load_corpus_config("bench-gate2")
    assert cfg_gate.pass2 == cfg_gate2.pass2
    assert cfg_gate.pass1.model_copy(update={"run_seed": RUN_SEED}) == cfg_gate2.pass1
    assert cfg_gate.config_sha256() != cfg_gate2.config_sha256()


def test_the_corpus_is_not_computed_or_built_here(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("bench-gate2 must not be fingerprinted or built by this test")

    monkeypatch.setattr(corpus, "build_corpus", refuse)
    monkeypatch.setattr(corpus, "corpus_fingerprint", refuse)
    monkeypatch.setattr(corpus, "run_pass1", refuse)
    monkeypatch.setattr(corpus, "run_pass2", refuse)
    load_corpus_config("bench-gate2")
    # Static check: this module never references the build / fingerprint entry points.
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    forbidden = {"build_corpus", "corpus_fingerprint", "run_pass1", "run_pass2"}
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            used.add(node.attr)
        elif isinstance(node, ast.Name) and node.id in forbidden:
            used.add(node.id)
    # monkeypatch.setattr takes the names as strings, so none appears as a Name or Attribute.
    assert used == set()
