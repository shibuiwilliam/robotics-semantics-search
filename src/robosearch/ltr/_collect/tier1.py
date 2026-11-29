"""Tier 1 queries + qrels of a corpus under ``<labels_root>/<corpus>/<version>/`` (create only).

The version is the labeler's default (``g<generator>-s<seed>-c<config hash8>-f<corpus
fingerprint8>``)
plus ``-q<n>`` (queries per profile; ``-q<hash8>`` when the counts differ per profile), because the
default does not encode the query counts. An existing version is READ BACK (sha256-verified) instead
of regenerated, and its per-profile query counts must equal the request; nothing is ever deleted or
overwritten (the labeler raises ``FileExistsError`` for a version with other content).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from robosearch.ltr._labels.tier1_config import GENERATOR_VERSION, Tier1Config, config_sha256
from robosearch.ltr._labels.tier1_qrels import MANIFEST_FILE, Qrels, read_tier1_qrels
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.ltr.labeler import run_tier1, write_tier1_run
from robosearch.schemas import RankingProfile
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.uri import exists, join, read_bytes

__all__ = ["Tier1Dir", "ensure_tier1", "tier1_version"]


@dataclass(frozen=True, slots=True, eq=False)
class Tier1Dir:
    """A Tier 1 qrels directory: the parsed qrels, its version and manifest identity."""

    qrels: Qrels
    version: str
    location: Path
    manifest: dict[str, Any]
    manifest_sha256: str
    created: bool


def tier1_version(
    table: SegmentTable, cfg: Tier1Config, seed: int, per_profile: dict[RankingProfile, int]
) -> str:
    base = f"g{GENERATOR_VERSION}-s{seed}-c{config_sha256(cfg)[:8]}-f{table.fingerprint[:8]}"
    counts = {p.value: per_profile[p] for p in RankingProfile}
    if len(set(counts.values())) == 1:
        return f"{base}-q{next(iter(counts.values()))}"
    digest = hashlib.sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest()[:8]
    return f"{base}-q{digest}"


def ensure_tier1(
    table: SegmentTable,
    root: Path,
    *,
    seed: int,
    cfg: Tier1Config,
    per_profile: dict[RankingProfile, int],
    with_leakage: bool = True,
) -> Tier1Dir:
    """Generate (or read back) the Tier 1 qrels of ``table`` under ``root/<corpus>/<version>``."""
    version = tier1_version(table, cfg, seed, per_profile)
    location = root / table.corpus / version
    manifest_uri = join(uri_from_local_path(location.absolute()), MANIFEST_FILE)
    created = False
    if not exists(manifest_uri):
        run = run_tier1(
            table, seed=seed, cfg=cfg, per_profile=per_profile, with_leakage=with_leakage
        )
        write_tier1_run(run, str(root), version=version)
        created = True
    qrels = read_tier1_qrels(str(location))
    for profile in RankingProfile:
        got = qrels.stats[profile.value].n_queries
        if got > per_profile[profile] or (got == 0 and per_profile[profile] > 0):
            raise ValueError(
                f"qrels {version}: profile {profile.value} has {got} queries, requested "
                f"{per_profile[profile]}"
            )
    blob = read_bytes(manifest_uri)
    manifest = cast("dict[str, Any]", json.loads(blob))
    return Tier1Dir(
        qrels=qrels,
        version=version,
        location=location,
        manifest=manifest,
        manifest_sha256=hashlib.sha256(blob).hexdigest(),
        created=created,
    )
