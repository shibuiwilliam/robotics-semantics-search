"""Fakes for the agentic tests: a fake attempt runner with sealed outcomes, a fake search stack.

Nothing here touches ``mujoco``, a renderer, a model or the network. The fake physics decides an
outcome from the attempt key only (deterministic), keeps it in a dict that only the fake vault
reads, and returns frames (small deterministic images) to the loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from robosearch.agentic.base import AgentTask
from robosearch.agentic.fakes import FakePhysics, FakeSim, FakeVault
from robosearch.providers.base import (
    ERAgentRequest,
    ERAgentTurn,
    ERToolCall,
    ProviderInfo,
    Usage,
)
from robosearch.schemas import CandidatePayload, SegmentDocument
from robosearch.schemas.episode import EpisodeRecord
from robosearch.settings import Tier
from robosearch.sim.attempt import AttemptScene
from tests.unit.schemas._examples import episode_data, segment_data

__all__ = ["FakePhysics", "FakeSim", "FakeVault"]  # re-exported from robosearch.agentic.fakes

EPISODE_IDS: tuple[str, ...] = tuple(f"01JD8Z3X6QK4M7N9P2R5T8V0W{c}" for c in "ABCDEFGHJKMN")


def fake_draw(task_type: str, robot_model: str, rng: np.random.Generator) -> AttemptScene:
    shapes = ("box", "cylinder", "sphere", "capsule", "ellipsoid")
    return AttemptScene.model_validate(
        {
            "episode_seed": int(rng.integers(0, 2**31)),
            "params": {
                "robot_model": robot_model,
                "task_type": task_type,
                "target_object": shapes[int(rng.integers(0, len(shapes)))],
                "mass_kg": float(rng.uniform(0.05, 0.5)),
            },
        }
    )


def make_task(index: int = 0, **changes: Any) -> AgentTask:
    scene = fake_draw(
        "pick_and_place",
        "franka_panda",
        np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(10, index))),
    )
    data: dict[str, Any] = {
        "task_id": f"t{index:03d}",
        "instance_index": index,
        "robot_model": scene.robot_model,
        "task_type": scene.task_type,
        "target_shape": scene.target_shape,
        "goal_sentence": "Pick up the box and place it at the marked target position on the table.",
        "params_sha256": scene.params_sha256(),
        "scene": scene.to_json_object(),
    }
    data.update(changes)
    return AgentTask.model_validate(data)


# ------------------------------------------------------------------------- scripted reasoner
@dataclass
class ScriptedTurn:
    text: str = ""
    calls: Sequence[tuple[str, dict[str, Any]]] = ()
    invalid_reason: str | None = None
    signature: str | None = "sig"
    usage: Usage | None = None


class ScriptedReasoner:
    """An ``ERAgentReasoner`` that plays a fixed list of turns and records every request."""

    def __init__(self, turns: Sequence[ScriptedTurn]) -> None:
        self._turns = list(turns)
        self.requests: list[ERAgentRequest] = []
        self._info = ProviderInfo(
            provider="mock", model="scripted", tier=Tier.MOCK, task="er_agent"
        )

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def close(self) -> None:
        return None

    def agent_turn(
        self, request: ERAgentRequest, *, timeout_sec: float | None = None
    ) -> ERAgentTurn:
        del timeout_sec
        index = len(self.requests)
        self.requests.append(request)
        spec = self._turns[index]
        calls = tuple(
            ERToolCall(call_id=f"c{index}-{k}", name=name, arguments=args)
            for k, (name, args) in enumerate(spec.calls)
        )
        text = spec.text
        response = "\n".join(
            [text, *(f"[call {c.name}] {c.arguments_json}" for c in calls)]
        ).strip()
        reason = spec.invalid_reason
        if reason is None and calls and (calls[0].name not in {t.name for t in request.tools}):
            reason = f"unknown tool {calls[0].name!r}"
        if reason is None and not calls:
            reason = "the model made no tool call"
        return ERAgentTurn(
            text=text,
            tool_calls=calls,
            thought_signature=spec.signature,
            usage=spec.usage,
            request_sha256=request.content_sha256,
            response_text=response,
            served_model_version="scripted",
            invalid_reason=reason,
        )


GOOD_KNOBS: dict[str, float] = {
    "grasp_strength": 0.8,
    "approach_speed_mps": 0.3,
    "lift_speed_mps": 0.2,
    "ik_gain_per_sec": 8.0,
}


def attempt_turn(**changes: float) -> ScriptedTurn:
    return ScriptedTurn(calls=[("run_attempt", {**GOOD_KNOBS, **changes})])


def finish_turn(index: int | None) -> ScriptedTurn:
    return ScriptedTurn(calls=[("finish", {"attempt_index": index})])


# ------------------------------------------------------------------------------- fake search
def make_segment_doc(i: int, **params: Any) -> SegmentDocument:
    data = segment_data()
    data["segment_id"] = f"{EPISODE_IDS[i]}:sliding_2s:0000"
    data["episode_id"] = EPISODE_IDS[i]
    data["params"] = {**data["params"], **params}
    if data["params"]["task_success"]:
        data["params"]["failure_mode"] = "none"
    data["mjcf_entities"] = ["franka_emika_panda", "object_box", "table"]
    return SegmentDocument.model_validate(data)


def make_episode(
    i: int, *, success: bool = True, mode: str = "none", **params: Any
) -> EpisodeRecord:
    data = episode_data()
    data["episode_id"] = EPISODE_IDS[i % len(EPISODE_IDS)]
    data["run_id"] = "bench-diverse"
    data["task_success"] = success
    data["failure_mode"] = "none" if success else mode
    data["controller_params"] = {
        "target_object": "box",
        "material_class": "plastic",
        "controller_style": "nominal",
        "grasp_strength": 0.8 + 0.01 * i,
        "approach_speed_mps": 0.3,
        "lift_speed_mps": 0.2,
        "ik_gain_per_sec": 8.0,
        **params,
    }
    return EpisodeRecord.model_validate(data)


class _Response:
    def __init__(self, candidates: Sequence[CandidatePayload]) -> None:
        self.candidates = tuple(candidates)


class FakeSearcher:
    """Records how it was called; returns the candidates it was given."""

    def __init__(self, segments: Sequence[SegmentDocument]) -> None:
        self._segments = list(segments)
        self.search_calls: list[dict[str, Any]] = []
        self.similar_calls: list[dict[str, Any]] = []
        from robosearch.search.usecases import default_usecases

        self._usecases = default_usecases()

    @property
    def usecases(self) -> Any:
        return self._usecases

    def _wrap(self) -> _Response:
        return _Response([CandidatePayload(segment=s) for s in self._segments])

    def search(self, text: str | None = None, **kwargs: Any) -> _Response:
        self.search_calls.append({"text": text, **kwargs})
        return self._wrap()

    def similar_to_segment(self, segment_id: str, **kwargs: Any) -> _Response:
        self.similar_calls.append({"segment_id": segment_id, **kwargs})
        return self._wrap()


class FakeCatalog:
    def __init__(
        self, episodes: Sequence[EpisodeRecord], segments: Sequence[SegmentDocument] = ()
    ) -> None:
        self._episodes = {e.episode_id: e for e in episodes}
        self._segments = list(segments)

    def get_episode(self, episode_id: str) -> EpisodeRecord | None:
        return self._episodes.get(episode_id)

    def query_episodes(
        self,
        filters: Sequence[Any] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> list[EpisodeRecord]:
        del rendered
        out: list[EpisodeRecord] = []
        for e in self._episodes.values():
            if run_id is not None and e.run_id != run_id:
                continue
            ok = True
            for f in filters:
                name = f.field.removeprefix("params.")
                if getattr(e, name) != f.eq:
                    ok = False
            if ok:
                out.append(e)
        return out if limit is None else out[:limit]

    def segments_of(self, episode_id: str) -> list[SegmentDocument]:
        return [s for s in self._segments if s.episode_id == episode_id]


# ------------------------------------------------------------------------------ harness support
def corpus_digest(config_scenarios: Sequence[str], robots: Sequence[str], index: int) -> str:
    """The scene digest that ``fake_draw`` gives instance ``index`` on its first draw."""
    scene = fake_draw(
        config_scenarios[index % len(config_scenarios)],
        robots[index % len(robots)],
        np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(10, index))),
    )
    return scene.params_sha256()
