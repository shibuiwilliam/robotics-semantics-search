"""Legacy corpora are untouched by the scenario layer (ADR-0021 G6-6a, G6-6b; P6-A1).

The pins are the values of ADR-0021 "Measurements / evidence" (read on 2026-12-05 from the
pre-Phase-6 source, commit ``b635854``). A failure here means a legacy corpus identity or its
sample vectors changed: never update a pin to make this pass.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from robosearch.sim._pass1.config import Pass1Config, controller_configs_sha256
from robosearch.sim.corpus import load_corpus_config
from robosearch.sim.episode_ids import episode_id_for
from robosearch.sim.pass1_physics import episode_jobs
from robosearch.sim.sampler import sample

CONFIG_SHA256_PINS = {
    "bench-tiny": "eb8057502d6df04a376917506179122a960187b459a9ac98f96c9e939264bc79",
    "bench-small": "ae1d5d8188e9bb0eca9491fbbcec59a8dae3bbdddca128dca6312d7f95c3f7f1",
    "bench-medium": "43b2e6c039f566cca95c4dc9de614bf6a2237d31f4d0ad29b2347cd366f75413",
    "bench-gate": "78b5add9984b73b633f2c51f70335e3b2261ef14d8fe0bda1f40d667093563e4",
    "bench-gate2": "bd0d2a4140b09cc7132af73ba76737749eb32b2cea9c741480543e6c1c074620",
}
SAMPLE_VECTOR_PINS = {
    "bench-tiny": "2f65ce3cb88ee033c9c3a96079f36a8e3e5c494fa89556bee4addb615c8e13df",
    "bench-small": "8d2a8369a8e8e88adea6cd3aa43876904483b256deba8f72f43d1937ab673593",
    "bench-medium": "6bee8dad9ad6b33f8badfaf76d161069e36a33bcfa848e7146d0240dc8dae55c",
}
CONTROLLER_CONFIGS_PIN = "0eee7f143be9cc1b653361ebdd2ac23b1e96f50b86685c73cfd313938dd37653"
SCENARIO_IDENTITY_KEYS = {"scenario_mix", "families", "scenario_library_sha256"}


@pytest.mark.parametrize("name", sorted(CONFIG_SHA256_PINS))
def test_g6_6a_legacy_config_identity(name: str) -> None:
    cfg = load_corpus_config(name)
    assert cfg.pass1.scenario_mix is None and cfg.pass1.families is None
    assert cfg.config_sha256() == CONFIG_SHA256_PINS[name]


@pytest.mark.parametrize("name", sorted(SAMPLE_VECTOR_PINS))
def test_g6_6b_legacy_sample_vectors(name: str) -> None:
    c = load_corpus_config(name).pass1
    rows = [r.model_dump(mode="json") for r in sample(c.sampler_spec(), c.n_episodes, c.run_seed)]
    text = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SAMPLE_VECTOR_PINS[name]


def test_controller_configs_digest_is_unchanged() -> None:
    assert controller_configs_sha256() == CONTROLLER_CONFIGS_PIN


@pytest.mark.parametrize("name", ["bench-tiny", "bench-small"])
def test_legacy_episode_jobs_are_the_plain_sample(name: str) -> None:
    c = load_corpus_config(name).pass1
    jobs = episode_jobs(c)
    drawn = sample(c.sampler_spec(), c.n_episodes, c.run_seed, "sobol")
    assert [(j.index, j.seed, j.params) for j in jobs] == [
        (s.index, s.episode_seed, s.params) for s in drawn
    ]
    assert [j.episode_id for j in jobs] == [
        episode_id_for(c.run_seed, i, c.effective_episode_epoch_ms) for i in range(c.n_episodes)
    ]


def test_legacy_identity_has_no_scenario_keys() -> None:
    for name in CONFIG_SHA256_PINS:
        identity = load_corpus_config(name).pass1.identity()
        assert not SCENARIO_IDENTITY_KEYS & set(identity), name
    assert not SCENARIO_IDENTITY_KEYS & set(Pass1Config().identity())
