"""Episode-level data splits by stable hash (no episode is ever in two splits).

Assignment: ``fold = int(sha256(f"{seed}|{episode_id}")[:8]) mod n_folds``. It depends only on the
episode id and the seed (never on the rest of the corpus), so growing the corpus never moves an
existing episode, and train / validation / test are disjoint by construction.

``split_name`` maps a fold to a role: the last fold is ``test``, the one before ``val``, every other
fold ``train`` (``n_folds=5`` -> 60 / 20 / 20). The K folds themselves are also usable directly for
cross-validation with ``sklearn``-style ``GroupKFold`` (the group is the episode; see
``Qrels.groups``).

Queries inherit the split of their SEED episode, and the candidate pool of a query is restricted
to the episodes of the same split (``pool_scope: split``), so a (query, candidate) pair never mixes
two splits. Held-out evaluation (trainer, harness) must draw candidates from held-out episodes only;
``label_candidates`` enforces that.
"""

from __future__ import annotations

import hashlib
from typing import Final, Literal

__all__ = ["SPLITS", "Split", "episode_fold", "episode_split", "split_name"]

Split = Literal["train", "val", "test"]
SPLITS: Final[tuple[Split, ...]] = ("train", "val", "test")


def episode_fold(episode_id: str, n_folds: int, seed: int) -> int:
    """Stable fold index in ``[0, n_folds)`` of an episode (``n_folds >= 3``)."""
    if n_folds < 3:
        raise ValueError("n_folds must be >= 3 (train, val and test need a fold each)")
    digest = hashlib.sha256(f"{seed}|{episode_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % n_folds


def split_name(fold: int, n_folds: int) -> Split:
    """Role of a fold: last = ``test``, second to last = ``val``, the rest ``train``."""
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold {fold} outside [0, {n_folds})")
    if fold == n_folds - 1:
        return "test"
    if fold == n_folds - 2:
        return "val"
    return "train"


def episode_split(episode_id: str, n_folds: int = 5, seed: int = 0) -> Split:
    """``train`` / ``val`` / ``test`` of an episode (``split_name(episode_fold(...))``)."""
    return split_name(episode_fold(episode_id, n_folds, seed), n_folds)
