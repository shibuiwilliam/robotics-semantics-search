"""A synthetic world for the media-evaluation tests (ADR-0023 D-11, task P7-D3a).

Not a test module. 48 rendered episodes spread over three scenarios, two shapes, two robots and
both outcomes with their ground truth, a keyframe source, a pure-numpy decoder (the route's
``FfmpegMediaDecoder`` needs a binary), an ER mock that records every request, and a fake search
side (embedder and orchestrator) that applies the HARD FILTERS of a plan to the world's episodes,
so the end-to-end pass can be checked without an index or a model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.api.media_eval import (
    E2EEnvironment,
    EpisodeTruth,
    KeyframePng,
    MediaEvalConfig,
    MediaSample,
    draw_media_sample,
    filter_matches,
    media_oracle,
)
from robosearch.pipeline.er_audit import AuditCandidate
from robosearch.providers.base import ERRequest, ProviderInfo, StructuredResult
from robosearch.providers.mock_er import MockEmbodiedReasoner
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Tier
from robosearch.storage.lake_paths import LakePaths
from tests.unit.pipeline.test_er_audit import ulid
from tests.unit.search.test_media_query import FakeDecoder, png_bytes

SCENARIOS = ("pick_and_place", "stack", "bin_place")
ROBOTS = ("franka_panda", "ur5e_2f85")
SHAPES = ("box", "cylinder")
FAILURE_MODES = ("drop", "slip", "collision")
EXTRA_ENTITIES = {"pick_and_place": (), "stack": ("stack_base_1",), "bin_place": ("bin",)}


class MediaWorld:
    """48 episodes: scenario ``i % 3``, robot ``(i // 3) % 2``, shape ``(i // 6) % 2`` and outcome
    ``(i // 12) % 2`` (a success first), so every combination has 2 episodes."""

    def __init__(self, n: int = 48) -> None:
        self.truths: dict[str, EpisodeTruth] = {}
        self.candidates: list[AuditCandidate] = []
        self.missing: set[str] = set()
        self.keyframe_calls: list[str] = []
        self.families: dict[str, frozenset[str]] = {}
        for i in range(n):
            scenario = SCENARIOS[i % 3]
            robot = ROBOTS[(i // 3) % 2]
            shape = SHAPES[(i // 6) % 2]
            success = (i // 12) % 2 == 0
            mode = "none" if success else FAILURE_MODES[(i // 2) % 3]
            tokens = (
                frozenset({"CONTACT_START", "GRASP_ACQUIRED"})
                if success
                else frozenset({"CONTACT_START", "OBJECT_DROP"})
            )
            entities = frozenset({"table_top", f"object_{shape}", *EXTRA_ENTITIES[scenario]})
            eid = ulid(i + 1)
            self.truths[eid] = EpisodeTruth(
                episode_id=eid,
                scenario=scenario,
                robot_model=robot,
                target_shape=shape,
                task_success=success,
                failure_mode=mode,
                event_tokens=tokens,
                entities=entities,
            )
            self.candidates.append(
                AuditCandidate(
                    episode_id=eid,
                    run_id="bench-diverse",
                    scenario=scenario,
                    task_type=scenario,
                    robot_model=robot,
                    target_shape=shape,
                    task_success=success,
                    failure_mode=mode,
                    event_tokens=tokens,
                )
            )

        # episode i and i + 24 are a variation family (same class, so the sibling is a class hit)
        ordered = [c.episode_id for c in self.candidates]
        for i in range(max(0, min(24, n - 24))):
            pair = frozenset({ordered[i], ordered[i + 24]})
            self.families[ordered[i]] = pair
            self.families[ordered[i + 24]] = pair

    # ------------------------------------------------------------------ TruthSource
    def truth(self, episode_id: str) -> EpisodeTruth:
        return self.truths[episode_id]

    # ------------------------------------------------------------------ KeyframeSource
    def keyframe(self, episode_id: str) -> KeyframePng | None:
        self.keyframe_calls.append(episode_id)
        if episode_id in self.missing:
            return None
        seed = int(episode_id[-4:], 36) % 997
        return KeyframePng(
            png=png_bytes(16, 12, seed=seed), frame_index=5, t_sec=0.5, width=320, height=240
        )


def lake_of(tmp_path: Path) -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path / "lake"))


class RecordingMock(MockEmbodiedReasoner):
    """The ER mock (any identity) that keeps every request it was asked."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list[ERRequest] = []

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        self.requests.append(request)
        return super().reason_json(
            request, schema, max_retries=max_retries, timeout_sec=timeout_sec
        )


class Tracker:
    """Which episode the runner is on (the oracle answers from that episode's truth)."""

    def __init__(self) -> None:
        self.episode_id = ""

    def __call__(self, episode_id: str) -> None:
        self.episode_id = episode_id


def oracle_mock(world: MediaWorld, tracker: Tracker, **kw: Any) -> RecordingMock:
    oracle = media_oracle(lambda: world.truth(tracker.episode_id))
    return RecordingMock(oracle, task="media_query", **kw)


def draw(world: MediaWorld, n: int = 12, *, tag: int = 13) -> MediaSample:
    return draw_media_sample(world.candidates, corpus="bench-diverse", n=n, tag=tag)


def config() -> MediaEvalConfig:
    return MediaEvalConfig()


# ------------------------------------------------------------------------------- the search side
class FakeEmbedder:
    """Unit-norm 4-dimensional rows derived from the pixels (an ``ImageTextEmbedder`` double)."""

    def __init__(self, model: str = "fake-siglip", revision: str | None = "r1") -> None:
        self.calls = 0
        self.closed = False
        self._info = ProviderInfo(
            provider="fake", model=model, revision=revision, dims=4, tier=Tier.LOCAL,
            task="video_embed",
        )  # fmt: skip

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
        self.calls += 1
        rows: list[list[float]] = []
        for f in frames:
            h = hashlib.sha256(np.ascontiguousarray(f).tobytes()).digest()
            v = np.array([1.0 + h[i] for i in range(4)], dtype=np.float64)
            rows.append(list(v / np.linalg.norm(v)))
        return np.asarray(rows, dtype=np.float32)

    def embed_texts(self, texts: Sequence[str], *, role: str = "document") -> NDArray[np.float32]:
        raise NotImplementedError("the fake image embedder has no text tower")

    def close(self) -> None:
        self.closed = True


class FakeOrchestrator:
    """``search`` returns the world's episodes that pass every hard filter of the plan, by episode
    id, at most ``top_k``; a plan with no filter, no vector and no words has no leg (nothing)."""

    def __init__(self, world: MediaWorld) -> None:
        self.world = world
        self.plans: list[Any] = []
        self.filters: list[Any] = []  # the candidate_filter of every search (None: not given)

    def search(
        self,
        text: str | None,
        *,
        plan: Any,
        top_k: int | None = None,
        candidate_filter: Callable[[str], bool] | None = None,
        **_: Any,
    ) -> Any:
        self.plans.append(plan)
        self.filters.append(candidate_filter)
        if not plan.hard_filters and not plan.vector_queries and plan.lexical_query is None:
            return SimpleNamespace(candidates=[])
        docs = [
            t
            for t in sorted(self.world.truths.values(), key=lambda t: t.episode_id)
            if all(filter_matches(f, t) for f in plan.hard_filters)
            and (candidate_filter is None or candidate_filter(f"{t.episode_id}:s0"))
        ]  # the filter acts BEFORE the top-k, as the real orchestrator does
        limit = 10 if top_k is None else top_k
        return SimpleNamespace(candidates=[payload(t) for t in docs[:limit]])

    def close(self) -> None:
        return None


def payload(truth: EpisodeTruth) -> Any:
    segment = SimpleNamespace(
        episode_id=truth.episode_id,
        params=SimpleNamespace(
            task_type=truth.scenario,
            robot_model=truth.robot_model,
            task_success=truth.task_success,
        ),
        mjcf_entities=tuple(sorted(truth.entities)),
    )
    return SimpleNamespace(segment=segment)


def environment(
    world: MediaWorld, *, embed: bool = True, embedder: Any = None
) -> tuple[E2EEnvironment, FakeOrchestrator]:
    orch = FakeOrchestrator(world)
    chosen = embedder if embedder is not None else (FakeEmbedder() if embed else None)
    env = E2EEnvironment(
        orchestrator=cast(Any, orch), manifest=None, image_embedder=cast(Any, chosen)
    )
    return env, orch


def decoder() -> FakeDecoder:
    return FakeDecoder()


def const(value: object) -> Callable[..., Any]:
    def seam(*args: object, **kwargs: object) -> object:
        del args, kwargs
        return value

    return seam
