"""Fakes and builders for the SDK tests: a synthetic corpus, a fake catalog and index backend.

Nothing here touches a lake, an index or the network. The corpus is deterministic: 72 episodes
over two robots, three scenarios, three shapes, two styles and three material values (one is
null), with variation families on the ``surface_friction`` and ``robot_model`` axes.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from robosearch.casp.sdk import SdkEnv, build_primitives
from robosearch.schemas import (
    CandidatePayload,
    EpisodeRecord,
    RangeFilter,
    RecallRequest,
    ScoredId,
    SegmentDocument,
)
from tests.unit.schemas._examples import episode_data, segment_data

RUN_ID = "synthetic-run"
OTHER_RUN = "other-run"

ROBOTS = ("franka_panda", "ur5e_2f85")
TASKS = ("pick_and_place", "push_slide", "stack")
SHAPES = ("box", "sphere", "cylinder")
STYLES = ("nominal", "cautious")
MATERIALS = ("plastic", "metal", None)
FAILURE_MODES = ("slip", "collision", "timeout")


def eid(i: int) -> str:
    """A valid ULID-shaped episode id, sortable by ``i``."""
    return f"01JD8Z3X6QK4M7N9P2R5T8{i:04d}"


def make_episode(
    i: int,
    *,
    run_id: str = RUN_ID,
    robot: str | None = None,
    task: str | None = None,
    success: bool | None = None,
    params: dict[str, Any] | None = None,
    **overrides: Any,
) -> EpisodeRecord:
    data = copy.deepcopy(episode_data())
    ok = (i % 3 != 0) if success is None else success
    cp: dict[str, Any] = {
        "target_object": SHAPES[i % 3],
        "controller_style": STYLES[i % 2],
        "params_sha256": f"{i:064x}",
    }
    material = MATERIALS[i % 3]
    if material is not None:
        cp["material_class"] = material
    cp.update(params or {})
    data.update(
        episode_id=eid(i),
        run_id=run_id,
        robot_model=robot or ROBOTS[i % 2],
        task_type=task or TASKS[(i // 2) % 3],
        controller_params=cp,
        task_success=ok,
        failure_mode="none" if ok else FAILURE_MODES[i % 3],
        surface_friction=0.4 + 0.1 * (i % 5),
        object_mass_kg=0.1 + 0.05 * (i % 4),
        duration_sec=5.0 + (i % 7),
        physics_stability_score=1.0 - 0.01 * (i % 10),
    )
    data.update(overrides)
    return EpisodeRecord.model_validate(data)


def family_params(family: str, axis: str, member: int) -> dict[str, Any]:
    return {"variation_family_id": family, "variation_axis": axis, "variation_member": member}


# (family id, axis, episode indexes). Friction-axis members get distinct friction values below.
FAMILIES: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("fam-f1", "surface_friction", (0, 6, 12)),
    ("fam-f2", "surface_friction", (1, 7)),
    ("fam-r1", "robot_model", (2, 9)),
    ("fam-r2", "robot_model", (4, 11)),
)


def build_family_corpus() -> list[EpisodeRecord]:
    """The corpus with consistent family members (same scenario, differing on the axis only)."""
    records: dict[int, EpisodeRecord] = {}
    for i in range(72):
        records[i] = make_episode(i)
    fam_info = {i: (f, a, m) for f, a, ids in FAMILIES for m, i in enumerate(ids)}
    for i, (family, axis, member) in fam_info.items():
        base = records[FAMILY_BASE[family]]
        extra: dict[str, Any] = {
            "task": base.task_type,
            "robot": base.robot_model,
            "params": {**base.controller_params, **family_params(family, axis, member)},
        }
        over: dict[str, Any] = {}
        if axis == "surface_friction":
            over["surface_friction"] = round(0.3 + 0.2 * member, 3)
        else:
            extra["robot"] = ROBOTS[member % 2]
        records[i] = make_episode(
            i,
            robot=extra["robot"],
            task=extra["task"],
            params=extra["params"],
            success=FAMILY_SUCCESS[i],
            **over,
        )
    return [records[i] for i in range(72)]


FAMILY_BASE: dict[str, int] = {"fam-f1": 0, "fam-f2": 1, "fam-r1": 2, "fam-r2": 4}
FAMILY_SUCCESS: dict[int, bool] = {
    0: False,
    6: True,
    12: False,
    1: False,
    7: False,
    2: True,
    9: False,
    4: False,
    11: True,
}


# --------------------------------------------------------------------------------- segments
def make_segment_doc(
    episode_id: str,
    kind: str,
    ordinal: int,
    start: float,
    end: float,
    tokens: str,
    phase: str | None = None,
    *,
    caption: str | None = None,
) -> SegmentDocument:
    data = copy.deepcopy(segment_data())
    if caption is not None:
        data["auto_caption_en"] = caption
    data.update(
        segment_id=f"{episode_id}:{kind}:{ordinal:03d}",
        episode_id=episode_id,
        segment_type=kind,
        start_sec=start,
        end_sec=end,
        phase_label=phase if kind == "event_phase" else None,
        event_sequence_tokens=tokens,
    )
    data["uris"]["zarr_uri"] = f"file:///data/lake/episodes/{episode_id}/telemetry.zarr"
    return SegmentDocument.model_validate(data)


def make_payload(doc: SegmentDocument) -> CandidatePayload:
    return CandidatePayload(segment=doc)


def default_structure(episode_id: str, tokens_by_phase: Sequence[str]) -> list[SegmentDocument]:
    """Event-phase segments tiling ``[0, 3 n)`` plus one sliding window over the middle."""
    docs = [
        make_segment_doc(episode_id, "event_phase", k, 3.0 * k, 3.0 * (k + 1), t, "APPROACH")
        for k, t in enumerate(tokens_by_phase)
    ]
    docs.append(make_segment_doc(episode_id, "sliding_2s", 0, 1.0, 3.0, "CONTACT_START"))
    return docs


# ------------------------------------------------------------------------------- the fakes
class FakeCatalog:
    """A ``CatalogReader`` over a list of records (all runs); counts the reads."""

    def __init__(self, records: Sequence[EpisodeRecord]) -> None:
        self.records = sorted(records, key=lambda r: r.episode_id)
        self.query_calls = 0
        self.get_calls = 0

    def get_episode(self, episode_id: str) -> EpisodeRecord | None:
        self.get_calls += 1
        return next((r for r in self.records if r.episode_id == episode_id), None)

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> list[EpisodeRecord]:
        self.query_calls += 1
        assert not filters, "the SDK reads the run-scoped snapshot only"
        out = [
            r
            for r in self.records
            if (run_id is None or r.run_id == run_id)
            and (rendered is None or r.rendered is rendered)
        ]
        return out if limit is None else out[:limit]

    def count_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
    ) -> int:
        return len(self.query_episodes(filters, run_id=run_id, rendered=rendered))


class FakeBackend:
    """Recall and fetch over in-memory documents; records every call.

    ``recall`` honours exactly one hard filter ``episode_id == <id>`` on ``param_only`` (anything
    else is a test failure) and returns ids in reverse start order so the reader must sort.
    """

    def __init__(self, docs: Sequence[SegmentDocument]) -> None:
        self.docs = list(docs)
        self.recalls: list[RecallRequest] = []
        self.fetches: list[list[str]] = []

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        self.recalls.append(request)
        assert str(request.channel) == "param_only", request.channel
        filters = request.plan.hard_filters
        assert len(filters) == 1 and filters[0].field == "episode_id" and filters[0].eq is not None
        hits = [d for d in self.docs if d.episode_id == filters[0].eq]
        hits.sort(key=lambda d: (-d.start_sec, d.segment_id))
        return [ScoredId(segment_id=d.segment_id, score=0.0) for d in hits[: request.k]]

    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        self.fetches.append(list(segment_ids))
        by_id = {d.segment_id: d for d in self.docs}
        return [by_id[s] for s in segment_ids if s in by_id]


@dataclass
class RecordingMeter:
    """Records every charge (a ``Meter`` that never raises)."""

    calls: list[str] = field(default_factory=lambda: [])
    rows: int = 0
    deadline_checks: int = 0

    def charge_call(self, cost_class: str) -> None:
        self.calls.append(cost_class)

    def charge_rows(self, n: int) -> None:
        self.rows += n

    def check_deadline(self) -> None:
        self.deadline_checks += 1


EVENTS: dict[int, list[str]] = {
    # episode index -> tokens of its event_phase segments (one string per segment)
    0: ["CONTACT_START GRASP_ACQUIRED", "TANGENTIAL_SLIP", "GRASP_LOSS OBJECT_DROP"],
    3: ["CONTACT_START", "GRASP_ACQUIRED GRASP_LOSS", ""],
    6: ["CONTACT_START GRASP_ACQUIRED", "", "CONTACT_END"],
    5: ["GRASP_LOSS", "GRASP_ACQUIRED", "OBJECT_DROP"],
}


def build_structure(records: Sequence[EpisodeRecord]) -> list[SegmentDocument]:
    docs: list[SegmentDocument] = []
    for rec in records:
        index = int(rec.episode_id[-4:])
        tokens = EVENTS.get(index, ["CONTACT_START", "GRASP_ACQUIRED", ""])
        docs.extend(default_structure(rec.episode_id, tokens))
    return docs


@dataclass
class World:
    records: list[EpisodeRecord]
    catalog: FakeCatalog
    backend: FakeBackend
    meter: RecordingMeter
    env: SdkEnv


def make_world(
    records: Sequence[EpisodeRecord] | None = None, *, extra_run_records: int = 5, **env_kwargs: Any
) -> World:
    """A world with ``records`` in ``RUN_ID`` plus a few episodes of another run (must not leak)."""
    from robosearch.casp.structure import IndexStructureReader

    base = list(records if records is not None else build_family_corpus())
    others = [make_episode(1000 + k, run_id=OTHER_RUN) for k in range(extra_run_records)]
    catalog = FakeCatalog([*base, *others])
    backend = FakeBackend(build_structure([*base, *others]))
    meter = RecordingMeter()
    env = SdkEnv.open(
        catalog,
        IndexStructureReader(backend),
        run_id=RUN_ID,
        meter=meter,
        **env_kwargs,
    )
    return World(base, catalog, backend, meter, env)


def build_ctx(env: SdkEnv) -> dict[str, Any]:
    """``build_primitives`` with ``Any`` results (the tests drive the SDK like a policy would)."""
    return cast("dict[str, Any]", build_primitives(env))
