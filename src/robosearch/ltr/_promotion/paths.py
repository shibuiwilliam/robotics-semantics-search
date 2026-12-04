"""The directories of the promotion gate under one data directory (ADR-0013 D-6, D-7, D-9).

::

    <data_dir>/models/<profile>/<version>/             published models (what serving may load)
    <data_dir>/models/<profile>/PROMOTED.json          the promoted pointer
    <data_dir>/models/.promotion.lock                  one promotion command at a time
    <data_dir>/models-masked/<profile>/<version>/      published masked twins
    <data_dir>/models-candidates/<profile>/<version>/  retrained candidates (never served)
    <data_dir>/models-candidates-masked/...            their masked twins
    <data_dir>/models-candidates-null/<profile>/<version>/   their label-shuffled null ensembles
                                                       (ADR-0019 D-3, written by ``retrain``)
    <data_dir>/reports/p4-gate/ledger.jsonl            the append-only ledger
    <data_dir>/reports/p4-gate/sets/<eval_set_id>/     registered gate sets
    <data_dir>/reports/p4-gate/<run-id>/report.json    one promotion report per run
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from robosearch.ltr._nulls.ensemble import null_root_of
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings

__all__ = [
    "LEDGER_FILE",
    "LOCK_FILE",
    "MASKED_CANDIDATES_DIR",
    "MASKED_DIR",
    "POINTER_FILE",
    "PromotionPaths",
    "masked_root_of",
    "null_root_of",
]

POINTER_FILE: Final[str] = "PROMOTED.json"
LOCK_FILE: Final[str] = ".promotion.lock"
LEDGER_FILE: Final[str] = "ledger.jsonl"
MASKED_DIR: Final[str] = "models-masked"
MASKED_CANDIDATES_DIR: Final[str] = "models-candidates-masked"


def masked_root_of(models_root: Path) -> Path:
    """The masked-twin root that belongs to a models root: its ``models-masked`` sibling."""
    return Path(models_root).parent / MASKED_DIR


@dataclass(frozen=True, slots=True)
class PromotionPaths:
    """All roots the gate reads or writes."""

    models: Path
    masked: Path
    candidates: Path
    candidates_masked: Path
    gate_reports: Path
    candidates_null: Path

    @classmethod
    def from_settings(cls, settings: Settings) -> PromotionPaths:
        return cls(
            models=settings.models_dir,
            masked=masked_root_of(settings.models_dir),
            candidates=settings.candidate_models_dir,
            candidates_masked=Path(settings.data_dir) / MASKED_CANDIDATES_DIR,
            gate_reports=settings.gate_reports_dir,
            candidates_null=null_root_of(settings.data_dir),
        )

    @property
    def ledger(self) -> Path:
        return self.gate_reports / LEDGER_FILE

    @property
    def sets_dir(self) -> Path:
        return self.gate_reports / "sets"

    @property
    def lock(self) -> Path:
        return self.models / LOCK_FILE

    def pointer(self, profile: RankingProfile) -> Path:
        return self.models / profile.value / POINTER_FILE

    def run_dir(self, run_id: str) -> Path:
        return self.gate_reports / run_id
