"""The identity of the logged rows a Tier 3 build trained on (ADR-0013 D-10 item 1).

A row is one displayed ``(query_id, segment_id)`` pair of a usable query. Its digest binds the pair
to the LOGGED feature values, so a later parity check can prove that it replays the very rows that
were trained on.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["training_rows_sha256"]


def training_rows_sha256(
    feature_names: Sequence[str],
    rows: Iterable[tuple[str, str, NDArray[np.float64]]],
) -> str:
    """sha256 over the column names and every ``(query_id, segment_id, features)`` row.

    Independent of the input order (rows are sorted by the pair). ``features`` is the float64
    vector in ``feature_names`` order; it enters bit for bit (little-endian). Raises ``ValueError``
    for a repeated pair or a vector of another length.
    """
    width = len(feature_names)
    ordered = sorted(rows, key=lambda r: (r[0], r[1]))
    digest = hashlib.sha256()
    digest.update(json.dumps(list(feature_names)).encode("utf-8"))
    previous: tuple[str, str] | None = None
    for query_id, segment_id, features in ordered:
        if (query_id, segment_id) == previous:
            raise ValueError(f"row ({query_id}, {segment_id}) occurs twice")
        previous = (query_id, segment_id)
        values = np.ascontiguousarray(features, dtype="<f8")
        if values.shape != (width,):
            raise ValueError(f"row ({query_id}, {segment_id}) has {values.size} features")
        digest.update(json.dumps([query_id, segment_id]).encode("utf-8"))
        digest.update(values.tobytes())
    return digest.hexdigest()
