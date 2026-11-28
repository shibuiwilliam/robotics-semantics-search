"""Unit tests for ``robosearch.sim.episode_ids`` (P1-08): deterministic, ordered, valid ULIDs."""

from __future__ import annotations

import random  # noqa: TID251 - these tests inspect the global RNG state
import re

import numpy as np
import pytest

from robosearch.schemas import ULID_PATTERN
from robosearch.sim.episode_ids import (
    DEFAULT_EPISODE_EPOCH_MS,
    episode_id_for,
    ulid_timestamp_ms,
)

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def test_ids_are_valid_ulids() -> None:
    pattern = re.compile(ULID_PATTERN)
    for seed in (0, 1, 42, 2**40):
        for index in (0, 1, 7, 12345):
            assert pattern.fullmatch(episode_id_for(seed, index, DEFAULT_EPISODE_EPOCH_MS))


def test_ids_are_deterministic_and_independent_of_other_state() -> None:
    first = [episode_id_for(42, i, 1_000) for i in range(50)]
    second = [episode_id_for(42, i, 1_000) for i in reversed(range(50))][::-1]
    assert first == second
    assert episode_id_for(42, 3, 1_000) == episode_id_for(42, 3, 1_000)


def test_ids_are_unique_across_indices_and_seeds() -> None:
    ids = {episode_id_for(seed, i, 5_000) for seed in range(5) for i in range(400)}
    assert len(ids) == 5 * 400


def test_ids_sort_by_index() -> None:
    ids = [episode_id_for(7, i, 1_700_000_000_000) for i in range(300)]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)


def test_timestamp_field_is_epoch_plus_index() -> None:
    epoch = 1_764_288_000_000
    for i in (0, 1, 999):
        assert ulid_timestamp_ms(episode_id_for(3, i, epoch)) == epoch + i


def test_randomness_field_depends_on_seed_and_index() -> None:
    a = episode_id_for(1, 5, 0)
    b = episode_id_for(2, 5, 0)
    assert a[:10] == b[:10]  # same timestamp
    assert a[10:] != b[10:]
    assert episode_id_for(1, 5, 0)[10:] != episode_id_for(1, 6, 0)[10:]


def test_alphabet_is_crockford() -> None:
    assert set(episode_id_for(9, 1, 123)) <= set(_CROCKFORD)


@pytest.mark.parametrize(
    ("seed", "index", "epoch"),
    [(-1, 0, 0), (0, -1, 0), (0, 0, -1), (0, 0, 2**48), (0, 5, 2**48 - 5)],
)
def test_out_of_range_inputs_are_rejected(seed: int, index: int, epoch: int) -> None:
    with pytest.raises(ValueError, match="must"):
        episode_id_for(seed, index, epoch)


def test_global_random_state_is_untouched() -> None:
    np_state = np.random.get_state()  # noqa: NPY002
    py_state = random.getstate()
    episode_id_for(1, 2, 3)
    after_np = np.random.get_state()  # noqa: NPY002
    assert after_np[0] == np_state[0]
    assert bool(np.array_equal(after_np[1], np_state[1]))
    assert after_np[2:] == np_state[2:]
    assert random.getstate() == py_state


def test_known_vector_is_stable() -> None:
    """Pinned so an accidental change of the id derivation (which would orphan every lake) fails."""
    assert episode_id_for(42, 0, DEFAULT_EPISODE_EPOCH_MS) == "01KB3W4W0061F0YW5AT946V709"
    assert episode_id_for(42, 1, DEFAULT_EPISODE_EPOCH_MS) == "01KB3W4W011NH5QQQYZGS1WXA7"
    value = episode_id_for(0, 0, 0)
    assert value.startswith("0000000000")
    assert len(value) == 26
