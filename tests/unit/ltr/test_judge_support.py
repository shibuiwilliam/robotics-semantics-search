"""Shared helpers of the ``test_judge*`` modules (no tests live here).

``FakeJudge`` implements the ``Judge`` Protocol, is deterministic and counts calls. It never
touches a model, a network or the API tier.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from pathlib import Path

from robosearch.providers.base import (
    ClosableProviderMixin,
    JudgeRequest,
    JudgeVerdict,
    ProviderInfo,
)
from robosearch.schemas import SegmentDocument
from robosearch.settings import Tier

__all__ = ["FakeJudge", "grade_of_text", "segment_items"]

Behaviour = Callable[[JudgeRequest, int], JudgeVerdict]


def grade_of_text(text: str) -> int:
    """Deterministic 0..4 grade of a candidate text (what an honest fake judge answers)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 5


class FakeJudge(ClosableProviderMixin):
    """Counting fake ``Judge``. ``behaviour(request, call_no)`` may raise or return any verdict.

    ``call_no`` is 1-based and global across threads.
    """

    def __init__(
        self,
        *,
        model: str = "fake-judge",
        revision: str | None = "r1",
        tier: Tier = Tier.MOCK,
        provider: str = "mock",
        behaviour: Behaviour | None = None,
    ) -> None:
        self._info = ProviderInfo(
            provider=provider, model=model, revision=revision, tier=tier, task="judge"
        )
        self._behaviour = behaviour
        self._lock = threading.Lock()
        self.requests: list[JudgeRequest] = []

    @property
    def info(self) -> ProviderInfo:
        return self._info

    @property
    def n_calls(self) -> int:
        return len(self.requests)

    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict:
        del timeout_sec
        with self._lock:
            self.requests.append(request)
            call_no = len(self.requests)
        if self._behaviour is not None:
            return self._behaviour(request, call_no)
        return JudgeVerdict(
            grade=grade_of_text(request.candidate_caption), rationale="fake rationale"
        )


def segment_items(
    segments: list[SegmentDocument], *, n: int, query: str = "grasp slip on a metal cylinder"
) -> list[tuple[str, SegmentDocument]]:
    """``n`` (query text, segment) pairs over distinct fixture segments."""
    return [(query, segments[i]) for i in range(n)]


def judgments_file(root: Path) -> Path:
    """The single ``judgments.jsonl`` below ``root`` (exactly one partition expected)."""
    files = sorted(root.rglob("judgments.jsonl"))
    assert len(files) == 1, files
    return files[0]
