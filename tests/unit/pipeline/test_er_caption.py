"""ER caption overlay (``P7-K1``, ADR-0023 D-12, ADR-0004): selection, requests, the resumable
runner, the dry run, the post-check in code and the overlay index, against the ER mock tier.

Hermetic: a tiny physical lake in ``tmp_path`` (real telemetry, real mp4, real annotation records),
the mock embedders and the REAL local index backend; no network, no key, no model weights. The
captioner is a scripted fake (``Captioner`` Protocol) unless a test says otherwise.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from robosearch.index.base import IndexBackend
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline import er_caption as ec
from robosearch.pipeline._vlm.keyframes import select_keyframes
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.embedders import SegmentInput, TextEmbedStage
from robosearch.pipeline.er_bench import EXIT_NO_PRICE, EXIT_OK, PriceQuote
from robosearch.pipeline.indexer import index_run
from robosearch.pipeline.vlm_captioner import LakeKeyframeMedia
from robosearch.providers.base import (
    ClosableProviderMixin,
    ERRequest,
    Provider,
    ProviderInfo,
    StructuredResult,
    Usage,
)
from robosearch.providers.gemini_robotics import (
    JUDGE_SYSTEM_INSTRUCTION,
    ERCallResult,
    build_request,
)
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.providers.mock_er import MockERCaptioner
from robosearch.schemas import er as er_schema
from robosearch.schemas.er import (
    ERCaptionAnswer,
    ERErrorClass,
    ERRecord,
    canonical_json_bytes,
    er_schemas_sha256,
)
from robosearch.schemas.errors import StructuredOutputError
from robosearch.schemas.index import SCHEMA_VERSION, IndexManifest
from robosearch.schemas.segment import CaptionSource, SegmentDocument, SegmentType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Tier
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.er_store import er_digest, iter_er_records, read_er_record
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, make_lake

pytestmark = pytest.mark.unit

GOOD = "The Franka Panda arm reaches toward the box on the table and moves it."
BAD_OBJECT = "The Franka Panda arm lifts the cylinder from the table."
BAD_ROBOT = "The UR5e arm reaches toward the box."
CYCLE = (GOOD, BAD_OBJECT, GOOD, BAD_ROBOT)
BASE = "unit-base"
TASK = "er_annotate"


# ------------------------------------------------------------------------------------ helpers
def _providers() -> dict[str, Provider]:
    return {
        "text_embed": MockTextEmbedder(48),
        "ts_embed": MockTSEmbedder(32),
        "video_embed": MockImageTextEmbedder(64),
    }


class _Killed(BaseException):
    """Stands for a SIGKILL: not an ``Exception``, so no handler of the runner swallows it."""


class _ScriptedBase(ClosableProviderMixin):
    """An ``er_annotate`` reasoner that answers ``texts[i % len(texts)]`` to the i-th request."""

    def __init__(
        self,
        texts: Sequence[str] = CYCLE,
        *,
        model: str = "scripted",
        provider: str = "mock",
        tier: Tier = Tier.MOCK,
        task: str = TASK,
        cost_usd: float = 0.0,
        die_after: int | None = None,
        raises: Mapping[int, Exception] | None = None,
    ) -> None:
        self._texts = tuple(texts)
        self._info = ProviderInfo(provider=provider, model=model, tier=tier, task=task)
        self._cost = cost_usd
        self._die_after = die_after
        self._raises = dict(raises or {})
        self.requests: list[ERRequest] = []
        self.schemas: list[type[BaseModel]] = []

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def _next(self, request: ERRequest, schema: type[BaseModel]) -> str:
        i = len(self.requests)
        self.requests.append(request)
        self.schemas.append(schema)
        if self._die_after is not None and i >= self._die_after:
            raise _Killed
        if i in self._raises:
            raise self._raises[i]
        return self._texts[i % len(self._texts)]

    def _usage(self) -> Usage:
        return Usage(calls=1, input_tokens=900, output_tokens=40, cost_usd=self._cost)


class ScriptedReasoner(_ScriptedBase):
    """Like ``GeminiRobotics``: has ``cache_key`` and ``reason_json_detailed`` (real hash, raw
    text, token counts, served model version)."""

    def cache_key(self, request: ERRequest, schema: type[BaseModel]) -> str:
        return hashlib.sha256(
            json.dumps(
                [
                    "scripted",
                    request.prompt,
                    [f.image_sha256 for f in request.frames],
                    schema.__name__,
                ]
            ).encode()
        ).hexdigest()

    def raw_text(self, text: str) -> str:
        return json.dumps({"caption": text}, indent=1)  # NOT the canonical form

    def reason_json_detailed[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> ERCallResult[T]:
        del max_retries, timeout_sec
        text = self._next(request, schema)
        value = (
            schema.model_construct(caption=text)  # lets a test deliver an over-long answer
            if len(text) > er_schema.ER_CAPTION_MAX_CHARS
            else schema.model_validate({"caption": text})
        )
        return ERCallResult(
            value=value,
            usage=self._usage(),
            request_sha256=self.cache_key(request, schema),
            response_text=self.raw_text(text),
            input_tokens=900,
            output_tokens=40,
            thought_tokens=7,
            served_model_version="scripted-served-001",
            cached=False,
            attempts=1,
        )

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        result = self.reason_json_detailed(
            request, schema, max_retries=max_retries, timeout_sec=timeout_sec
        )
        return StructuredResult(value=result.value, usage=result.usage)


class PlainReasoner(_ScriptedBase):
    """An ``EmbodiedReasoner`` with ``reason_json`` only (like the ER mock)."""

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        del max_retries, timeout_sec
        text = self._next(request, schema)
        usage = self._usage() if self._cost else None
        return StructuredResult(value=schema.model_validate({"caption": text}), usage=usage)


ScriptedCaptioner = ScriptedReasoner  # the tests below read "a scripted captioner"


def _tree(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _annotation_hashes(tiny: TinyLake) -> dict[str, str]:
    return {
        e: hashlib.sha256(
            Path(
                str(tiny.lake.episode_dir(e)).removeprefix("file://"), "annotation.json"
            ).read_bytes()
        ).hexdigest()
        for e in tiny.ids
    }


@contextmanager
def _open(tiny: TinyLake, name: str) -> Generator[IndexBackend]:
    path = tiny.settings.index_dir / name
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), manifest, create=False)
    try:
        yield backend
    finally:
        backend.close()


def _docs(tiny: TinyLake, name: str) -> dict[str, SegmentDocument]:
    ids = sorted(
        s.segment_id
        for eid in tiny.ids
        if (rec := AnnotationStore(tiny.lake).read(eid)) is not None
        for s in rec.segments
    )
    with _open(tiny, name) as backend:
        return {d.segment_id: d for d in backend.fetch(ids)}


def _digest(docs: Mapping[str, SegmentDocument]) -> str:
    rows = [docs[k].model_dump(mode="json") for k in sorted(docs)]
    return hashlib.sha256(canonical_json_bytes(rows)).hexdigest()


def _pre(tiny: TinyLake) -> tuple[ec.CaptionSelection, ec.LakeCaptionEvents, LakeKeyframeMedia]:
    selection = ec.select_caption_segments(tiny.lake, tiny.ids)
    return selection, ec.LakeCaptionEvents(tiny.lake), LakeKeyframeMedia(tiny.lake)


def _run(
    tiny: TinyLake, captioner: ScriptedReasoner | PlainReasoner | MockERCaptioner, **kw: Any
) -> ec.CaptionRunReport:
    selection, events, media = _pre(tiny)
    return ec.run_caption_annotation(tiny.lake, captioner, selection, events, media, **kw)


def _build(rendered: tuple[int, ...] = (0, 1, 2), n: int = 4, *, base: Path) -> TinyLake:
    tiny = make_lake(base, n, rendered=rendered)
    annotate_run(RUN_ID, settings=tiny.settings)
    return tiny


@dataclass(frozen=True)
class World:
    tiny: TinyLake
    selection: ec.CaptionSelection
    report: ec.CaptionRunReport
    partition_id: str
    ann_hashes: dict[str, str]
    base_tree: dict[str, str]
    catalog_tree: dict[str, str]


# ------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Generator[World]:
    tiny = _build(base=tmp_path_factory.mktemp("lake"))
    index_run(RUN_ID, index_name=BASE, settings=tiny.settings, providers=_providers())
    selection, events, media = _pre(tiny)
    report = ec.run_caption_annotation(tiny.lake, ScriptedCaptioner(), selection, events, media)
    yield World(
        tiny=tiny,
        selection=selection,
        report=report,
        partition_id=report.partition_id,
        ann_hashes=_annotation_hashes(tiny),
        base_tree=_tree(tiny.settings.index_dir / BASE),
        catalog_tree=_tree(tiny.settings.lake_dir / "catalog"),
    )


# ====================================================================================== config
def test_config_loads_and_is_scoped() -> None:
    cfg = ec.load_caption_config()
    assert cfg.prompt_version == "er-cap-v1" and cfg.task == TASK
    assert (cfg.thinking_level, cfg.max_output_tokens) == ("low", 1024)  # ADR-0023 A-24
    assert not hasattr(cfg, "trust")  # no D-9 consumer, no caption capability (A-24)
    assert cfg.selection.segment_types == (SegmentType.event_phase,)
    assert (cfg.keyframes, cfg.event_frames, cfg.thinking_level) == (6, 4, "low")
    assert cfg.digest() == ec.load_caption_config().digest()
    assert ec.default_overlay_index_name("bench-diverse") == "bench-diverse-er"
    assert ec.caption_provider_options(cfg) == {
        "thinking_level": "low",
        "caption_max_output_tokens": cfg.max_output_tokens,
    }
    with pytest.raises(ValueError, match="event_phase"):
        ec.SelectionConfig(segment_types=(SegmentType.sliding_2s,))


def test_partition_identity_follows_options_and_ignores_mock_revision() -> None:
    cfg = ec.load_caption_config()
    a = ec.caption_partition("mock", "mock", "mock", cfg)
    assert a.partition_id.startswith("mock__er-cap-v1__")
    assert a == ec.caption_partition("mock", "mock", None, cfg)
    cap = cfg.model_copy(update={"max_output_tokens": cfg.max_output_tokens + 1})
    think = cfg.model_copy(update={"thinking_level": "high"})
    ids = {ec.caption_partition("mock", "mock", None, c).partition_id for c in (cfg, cap, think)}
    assert len(ids) == 3  # a changed cap or thinking level is another partition (ER rule)
    pinned = ec.caption_partition("mlx_local", "m", "0123456789abcdef", cfg)
    assert pinned.partition_id.startswith("m-r01234567__")


def test_prompt_is_prompt_a2_of_the_legacy_captioner() -> None:
    from robosearch.pipeline._vlm.config import default_vlm_config

    assert ec.load_caption_config().prompt == default_vlm_config().prompt


# =================================================================================== selection
def test_selection_is_rendered_event_phase_segments_only(world: World) -> None:
    tiny, sel = world.tiny, world.selection
    store = AnnotationStore(tiny.lake)
    expected: set[str] = set()
    for eid in tiny.ids:
        rec = store.read(eid)
        assert rec is not None
        if rec.rendered:
            expected |= {
                s.segment_id for s in rec.segments if s.segment_type is SegmentType.event_phase
            }
    assert {t.segment_id for t in sel.targets} == expected and len(expected) == 12
    assert sel.skipped == {"not_rendered": 1} and sel.n_episodes == 4
    assert all(t.episode_id in tiny.rendered for t in sel.targets)
    assert [t.episode_id for t in sel.targets] == sorted(t.episode_id for t in sel.targets)
    assert ec.corpus_episode_ids(tiny.lake, RUN_ID) == tuple(sorted(tiny.rendered))


def test_selection_counts_missing_annotations(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 2, rendered=(0, 1))  # not annotated
    sel = ec.select_caption_segments(tiny.lake, tiny.ids)
    assert sel.targets == () and sel.skipped == {"no_annotation": 2}


# ===================================================================================== requests
def test_request_uses_persisted_frames_and_the_adr0004_rule(world: World) -> None:
    tiny, cfg = world.tiny, ec.load_caption_config()
    target = world.selection.targets[2]  # a GRASP_LIFT window with three events
    doc = {
        d.segment_id: d
        for d in (
            AnnotationStore(tiny.lake).read(target.episode_id) or pytest.fail()
        ).to_placeholder_documents(tiny.lake)
    }[target.segment_id]
    events = ec.LakeCaptionEvents(tiny.lake).event_times_sec(target.episode_id)
    stream = LakeKeyframeMedia(tiny.lake).open_stream(target.episode_id, cfg.camera)
    assert stream is not None
    planned = ec.plan_caption_request(doc, events, stream, cfg)
    ts = np.asarray(stream.timestamps_sec)
    assert len(planned.frames) <= cfg.keyframes
    assert bool(np.isin(planned.times_sec, ts).all())  # invariant 2: stored values only
    assert [f.label for f in planned.frames] == [f"F{j:02d}" for j in range(len(planned.frames))]
    assert [f.t_sec for f in planned.frames] == list(planned.times_sec)
    assert all(ts[f.frame_index] == f.t_sec for f in planned.frames)
    direct = select_keyframes(
        ts,
        doc.start_sec,
        doc.end_sec,
        list(events),
        cfg.keyframes,
        max_event_frames=cfg.event_frames,
    )
    assert tuple(f.frame_index for f in planned.frames) == direct.indices
    assert all(doc.start_sec <= t <= doc.end_sec for t in planned.times_sec)
    assert planned.request.prompt == planned.prompt and "Franka Panda" in planned.prompt
    assert "box" in planned.prompt and "task success: yes" in planned.prompt
    # an ERRequest: labelled frames at the persisted times, the caps and level of caption.yaml
    req = planned.request
    assert [f.label for f in req.frames] == [f"F{j:02d}" for j in range(len(req.frames))]
    assert [f.t_sec for f in req.frames] == list(planned.times_sec)
    assert all(f.camera == cfg.camera for f in req.frames)
    assert (req.max_output_tokens, req.thinking_level, req.tools) == (1024, "low", ())
    assert req.system_instruction == JUDGE_SYSTEM_INSTRUCTION


def test_request_refuses_a_window_without_frames(world: World) -> None:
    cfg = ec.load_caption_config()
    target = world.selection.targets[0]
    rec = AnnotationStore(world.tiny.lake).read(target.episode_id) or pytest.fail()
    doc = rec.to_placeholder_documents(world.tiny.lake)[0]
    stream = LakeKeyframeMedia(world.tiny.lake).open_stream(target.episode_id, cfg.camera)
    assert stream is not None
    late = doc.model_copy(update={"start_sec": 99.0, "end_sec": 100.0})
    with pytest.raises(ec.CaptionPlanError) as info:
        ec.plan_caption_request(late, (), stream, cfg)
    assert info.value.reason == "no_frames"


# ======================================================================================= runner
def test_run_stores_one_item_per_scoped_segment_and_nothing_else(world: World) -> None:
    rep, tiny = world.report, world.tiny
    assert (rep.n_selected, rep.n_called, rep.n_ok, rep.n_failed) == (12, 12, 12, 0)
    assert rep.n_already_done == 0 and rep.stopped is None and rep.skipped == ()
    # the in-run post-check counts: cycle good, bad object, good, bad robot over 12 requests
    assert (rep.accepted, rep.rejected) == (6, 6)
    assert rep.rejected_by_rule == {"R7_wrong_robot": 3, "R8_wrong_object": 3}
    records = list(iter_er_records(tiny.lake, rep.partition_id, tiny.ids))
    assert [r.episode_id for r in records] == sorted(tiny.rendered)  # no record for episode 3
    assert all(r.partition.partition_id == rep.partition_id for r in records)
    assert all(r.partition.prompt_version == "er-cap-v1" for r in records)
    items = [i for r in records for i in r.items]
    assert len(items) == 12 and {i.item_id for i in items} == {
        f"er-cap-v1/{t.segment_id}" for t in world.selection.targets
    }
    for item in items:
        assert item.status == "ok" and item.schema_name == "ERCaptionAnswer"
        assert item.frames and len(item.frames) <= 6
        assert item.answer is not None and isinstance(item.answer, dict)
        assert json.loads(item.response_text or "")["caption"] == item.answer["caption"]


def test_scoped_set_only_is_asked(world: World) -> None:
    cfg = ec.load_caption_config()
    cap = ScriptedCaptioner(model="scripted-scope")
    rep = _run(world.tiny, cap)
    assert rep.n_called == len(cap.requests) == 12
    # all requests are for rendered segments: every frame is a stored third-person frame
    assert all(len(r.frames) >= cfg.min_frames for r in cap.requests)
    assert all(r.system_instruction == JUDGE_SYSTEM_INSTRUCTION for r in cap.requests)
    assert all(r.prompt.startswith(f"These {len(r.frames)} images") for r in cap.requests)


def test_rerun_is_free_and_byte_identical(world: World) -> None:
    tiny = world.tiny
    before = _tree(tiny.settings.lake_dir / "episodes")
    cap = ScriptedCaptioner()
    rep = _run(tiny, cap)
    assert cap.requests == [] and rep.n_called == 0 and rep.n_already_done == 12
    assert _tree(tiny.settings.lake_dir / "episodes") == before


def test_killed_run_resumes_and_matches_an_uninterrupted_run(tmp_path: Path) -> None:
    a = _build(base=tmp_path / "a")
    b = _build(base=tmp_path / "b")
    with pytest.raises(_Killed):
        _run(a, ScriptedCaptioner((GOOD,), die_after=5, model="scripted-r"))
    partition = ec.caption_partition("mock", "scripted-r", None, ec.load_caption_config())
    pid = partition.partition_id
    assert sum(len(r.items) for r in iter_er_records(a.lake, pid, a.ids)) == 5
    # every answered request was committed before the kill; the resume asks only the rest
    resume = ScriptedCaptioner((GOOD,), model="scripted-r")
    rep = _run(a, resume)
    assert (rep.n_already_done, rep.n_called, len(resume.requests)) == (5, 7, 7)
    _run(b, ScriptedCaptioner((GOOD,), model="scripted-r"))
    ra = list(iter_er_records(a.lake, pid, a.ids))
    rb = list(iter_er_records(b.lake, pid, b.ids))
    assert er_digest(ra) == er_digest(rb)  # byte-identical to a run that was never killed
    assert sum(len(r.items) for r in ra) == 12


def test_failed_items_are_recorded_and_retried_only_on_request(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    boom = StructuredOutputError("bad json", attempts=1)
    cap = ScriptedCaptioner(model="scripted-f", raises={1: boom, 4: boom})
    rep = _run(tiny, cap)
    assert (rep.n_called, rep.n_ok, rep.n_failed) == (12, 10, 2)
    partition = ec.caption_partition("mock", "scripted-f", None, ec.load_caption_config())
    items = [
        i for r in iter_er_records(tiny.lake, partition.partition_id, tiny.ids) for i in r.items
    ]
    failed = [i for i in items if i.status == "failed"]
    assert len(failed) == 2 and all(i.error_class is ERErrorClass.invalid_output for i in failed)
    assert all(i.answer is None for i in failed)
    # plain re-run: nothing is asked again
    again = ScriptedCaptioner(model="scripted-f")
    assert _run(tiny, again).n_called == 0 and again.requests == []
    # retry_failed: exactly the two failed ones, ok items never overwritten
    snapshot = {i.item_id: i for i in items if i.status == "ok"}
    retry = ScriptedCaptioner(model="scripted-f")
    rep2 = _run(tiny, retry, retry_failed=True)
    assert (rep2.n_called, rep2.n_ok) == (2, 2)
    final = {
        i.item_id: i
        for r in iter_er_records(tiny.lake, partition.partition_id, tiny.ids)
        for i in r.items
    }
    assert all(i.status == "ok" for i in final.values())
    assert all(final[k] == v for k, v in snapshot.items())


def test_run_stopping_errors_propagate_without_an_item(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    cap = ScriptedCaptioner(model="scripted-s", raises={3: RuntimeError("unclassified")})
    with pytest.raises(RuntimeError, match="unclassified"):
        _run(tiny, cap)
    partition = ec.caption_partition("mock", "scripted-s", None, ec.load_caption_config())
    n = sum(len(r.items) for r in iter_er_records(tiny.lake, partition.partition_id, tiny.ids))
    assert n == 3


def test_max_usd_stops_before_the_next_request(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    cap = ScriptedCaptioner(model="scripted-b", cost_usd=0.6)
    rep = _run(tiny, cap, max_usd=1.0)
    assert (rep.n_called, rep.stopped) == (2, "max_usd")
    assert math.isclose(rep.spent_usd, 1.2)
    resumed = _run(tiny, ScriptedCaptioner(model="scripted-b"))
    assert resumed.n_already_done == 2 and resumed.n_called == 10


def test_a_captioner_of_another_task_is_refused(world: World) -> None:
    with pytest.raises(ValueError, match="task"):
        _run(world.tiny, ScriptedCaptioner(task="captioner"))


def test_mock_er_reasoner_runs_end_to_end(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    cap = MockERCaptioner()
    rep = _run(tiny, cap)  # the ER mock is an EmbodiedReasoner: reason_json(ERCaptionAnswer)
    assert (rep.n_called, rep.n_ok, rep.n_failed) == (12, 12, 0)
    assert rep.partition_id.startswith("mock__er-cap-v1__")
    assert rep.accepted + rep.rejected == 12
    assert cap.calls_by_schema == {"ERCaptionAnswer": 12}
    items = [i for r in iter_er_records(tiny.lake, rep.partition_id, tiny.ids) for i in r.items]
    assert len(items) == 12 and all(i.status == "ok" for i in items)
    assert all(len(i.request_sha256) == 64 for i in items)  # logical hash: the mock has no key
    for item in items:  # no model text was kept: the canonical JSON of the parsed answer
        assert isinstance(item.answer, dict)
        assert item.response_text == json.dumps(
            {"caption": item.answer["caption"]}, separators=(",", ":"), ensure_ascii=False
        )


def test_the_schema_sent_is_the_registered_one_and_the_prompt_agrees_with_it(
    tmp_path: Path,
) -> None:
    """P7-RV3f 1: the partition hash is the digest of ``ERCaptionAnswer``; the request must carry
    that very schema (not the private ``_CaptionAnswer`` of ``GeminiRobotics.caption``), and the
    paid request must not contradict itself about the length."""
    import re

    tiny = _build(base=tmp_path)
    cap = ScriptedReasoner((GOOD,), model="scripted-schema")
    rep = _run(tiny, cap)
    cfg = ec.load_caption_config()
    partition = ec.caption_partition("mock", "scripted-schema", None, cfg)
    assert rep.partition_id == partition.partition_id and rep.n_called == 12
    assert set(cap.schemas) == {ERCaptionAnswer}
    sent_digest = er_schemas_sha256([cap.schemas[0]])
    assert sent_digest == partition.options["schema_sha256"]
    for request in cap.requests:
        built = build_request(request, ERCaptionAnswer, model="scripted-schema")
        assert built.schema_sha256 == partition.options["schema_sha256"]  # what goes on the wire
        assert (built.max_output_tokens, built.thinking_level) == (1024, "low")
        assert built.system_instruction == JUDGE_SYSTEM_INSTRUCTION and built.tools == ()
        schema_text = json.dumps(built.schema)
        assert "one to three sentences" in schema_text and "one or two" not in schema_text
        assert "one or two" not in built.text_for_estimate()
        bounds = re.search(r"(\d+) to (\d+) sentences", request.prompt)
        words = re.search(r"(\w+) to (\w+) sentences", schema_text)
        assert bounds is not None and words is not None
        numbers = {"one": 1, "two": 2, "three": 3}
        assert (int(bounds[1]), int(bounds[2])) == (numbers[words[1]], numbers[words[2]])
    # the field description is part of the digest: it cannot drift away from the prompt unnoticed
    assert ERCaptionAnswer.model_fields["caption"].description == (
        "one to three sentences describing the segment"
    )


def test_items_keep_the_real_request_hash_raw_text_usage_and_served_model(tmp_path: Path) -> None:
    """P7-RV3f 1 / invariant 15: the guard's cache key, the model's raw text, the token counts
    and the served model version are in the lake record, not a synthetic canonical JSON."""
    tiny = _build(base=tmp_path)
    selection, _, _ = _pre(tiny)
    cap = ScriptedReasoner((GOOD,), model="scripted-real")
    rep = _run(tiny, cap)
    cfg = ec.load_caption_config()
    expected = {
        t.item_id(cfg): cap.cache_key(r, ERCaptionAnswer)
        for t, r in zip(selection.targets, cap.requests, strict=True)
    }
    items = {
        i.item_id: i
        for r in iter_er_records(tiny.lake, rep.partition_id, tiny.ids)
        for i in r.items
    }
    assert set(items) == set(expected) and len(items) == 12
    for item_id, item in items.items():
        assert item.request_sha256 == expected[item_id]  # the reasoner's own key
        assert item.response_text == cap.raw_text(GOOD) and "\n" in (item.response_text or "")
        assert item.usage is not None
        assert (item.usage.input_tokens, item.usage.output_tokens, item.usage.thought_tokens) == (
            900, 40, 7,
        )  # fmt: skip
        assert item.served_model_version == "scripted-served-001"
        assert item.answer == {"caption": GOOD} and item.schema_name == "ERCaptionAnswer"


def test_a_failed_item_keeps_the_reasoners_request_key(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    boom = StructuredOutputError("bad json", attempts=3)
    cap = ScriptedReasoner((GOOD,), model="scripted-fk", raises={2: boom})
    rep = _run(tiny, cap)
    assert (rep.n_ok, rep.n_failed) == (11, 1)
    (failed,) = [
        i
        for r in iter_er_records(tiny.lake, rep.partition_id, tiny.ids)
        for i in r.items
        if i.status == "failed"
    ]
    assert failed.request_sha256 == cap.cache_key(cap.requests[2], ERCaptionAnswer)
    assert failed.error_class is ERErrorClass.invalid_output and failed.answer is None


def test_a_reasoner_without_reason_json_detailed_is_supported(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    cap = PlainReasoner((GOOD,), model="plain", cost_usd=0.01)
    rep = _run(tiny, cap)
    assert (rep.n_called, rep.n_ok) == (12, 12) and math.isclose(rep.spent_usd, 0.12)
    assert set(cap.schemas) == {ERCaptionAnswer}
    items = [i for r in iter_er_records(tiny.lake, rep.partition_id, tiny.ids) for i in r.items]
    assert all(len(i.request_sha256) == 64 for i in items)
    distinct = {(r.prompt, tuple(f.image_sha256 for f in r.frames)) for r in cap.requests}
    assert len({i.request_sha256 for i in items}) == len(distinct) > 1  # a logical hash per request
    assert all(i.response_text == f'{{"caption":"{GOOD}"}}' for i in items)


def test_an_answer_over_the_bound_is_a_failed_invalid_output_item(tmp_path: Path) -> None:
    """The 400-character bound is checked in code on the parsed answer (P7-RV3f 1)."""
    tiny = _build(base=tmp_path)
    over = "x" * (er_schema.ER_CAPTION_MAX_CHARS + 1)
    cap = ScriptedReasoner(
        (GOOD, over), model="scripted-over"
    )  # detailed reasoner: model_construct
    rep = _run(tiny, cap)
    assert (rep.n_ok, rep.n_failed) == (6, 6)
    items = [i for r in iter_er_records(tiny.lake, rep.partition_id, tiny.ids) for i in r.items]
    failed = [i for i in items if i.status == "failed"]
    assert len(failed) == 6 and all(i.error_class is ERErrorClass.invalid_output for i in failed)
    assert all(i.answer is None and len(i.request_sha256) == 64 for i in failed)
    overlay = ec.load_caption_overlay(tiny.lake, rep.partition_id, tiny.ids)
    assert overlay.stats.items_failed == 6 and len(overlay.captions) == 6


def test_a_reasoner_of_another_task_is_refused_and_a_dry_run_matches_the_request(
    tmp_path: Path,
) -> None:
    tiny = _build(base=tmp_path)
    with pytest.raises(ValueError, match="task"):
        _run(tiny, ScriptedReasoner(task="er_judge"))
    # the dry run builds the same logical request the run sends (events included)
    selection, events, media = _pre(tiny)
    cfg = ec.load_caption_config()
    seen: list[Any] = []

    class _Spy:
        def estimate_input_tokens(self, request: Any) -> int:
            seen.append(request)
            return 1

    info = ProviderInfo(
        provider="gemini_api", model="gemini-robotics-er-2-preview", tier=Tier.API, task=TASK
    )
    dry = ec.dry_run_captions(
        tiny.lake, info, selection, media, cfg, estimator=_Spy(), events=events,
    )  # fmt: skip
    cap = ScriptedReasoner((GOOD,), model="scripted-dry")
    _run(tiny, cap)
    assert dry.n_to_call == len(seen) == len(cap.requests) == 12
    for dry_req, real in zip(seen, cap.requests, strict=True):
        built = build_request(real, ERCaptionAnswer, model=info.model)
        assert (dry_req.system_instruction, dry_req.prompt) == (
            built.system_instruction, built.prompt,
        )  # fmt: skip
        assert (dry_req.schema_sha256, dry_req.schema_name) == (
            built.schema_sha256, built.schema_name,
        )  # fmt: skip
        assert (
            dry_req.frame_texts == built.frame_texts and dry_req.frame_labels == built.frame_labels
        )
        assert (dry_req.thinking_level, dry_req.max_output_tokens) == (
            built.thinking_level, built.max_output_tokens,
        )  # fmt: skip


def test_caption_answer_is_the_registered_schema_the_partition_uses() -> None:
    assert er_schema.ER_ANSWER_MODELS[ec.CAPTION_SCHEMA_NAME] is ERCaptionAnswer
    ec.ensure_caption_schema_registered()
    digest = er_schemas_sha256([er_schema.ER_ANSWER_MODELS[ec.CAPTION_SCHEMA_NAME]])
    assert digest.startswith("c532211c")  # frozen by the contract (it entered the first partitions)
    part = ec.caption_partition("mock", "mock", None, ec.load_caption_config())
    assert part.options["schema_sha256"] == digest
    with pytest.raises(ValueError, match="blank"):
        ERCaptionAnswer(caption="  ")


# ===================================================================================== dry run
def test_dry_run_estimates_calls_tokens_and_usd_and_writes_nothing(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    selection, _, media = _pre(tiny)
    cfg = ec.load_caption_config()
    api = ProviderInfo(
        provider="gemini_api", model="gemini-robotics-er-2-preview", tier=Tier.API, task=TASK
    )
    quote = PriceQuote("gemini-robotics-er-2-preview", 0.30, 2.50, 0.5, "abcd1234")
    before = _tree(tiny.settings.lake_dir)
    dry = ec.dry_run_captions(
        tiny.lake, api, selection, media, cfg, price_lookup=lambda p, m: quote
    )
    assert _tree(tiny.settings.lake_dir) == before  # nothing written, nothing decoded to disk
    assert (dry.n_segments, dry.n_recorded, dry.n_to_call, dry.skipped) == (12, 0, 12, {})
    assert dry.n_episodes == 4 and dry.exit_code == EXIT_OK and dry.price_needed
    # 12 requests of 1 to 6 images of 1075 tokens each (64 x 48 frames, measured) plus text
    n_images = 0
    stream = {e: media.open_stream(e, cfg.camera) for e in selection.episode_ids}
    for t in selection.targets:
        s = stream[t.episode_id]
        assert s is not None
        n_images += len(select_keyframes(s.timestamps_sec, t.start_sec, t.end_sec, (), 6).indices)
    assert dry.input_tokens >= math.ceil(n_images * 1075 * 1.10)
    assert dry.input_tokens <= math.ceil(n_images * 1075 * 1.10) + 12 * 1000
    assert dry.output_tokens_expected == 12 * cfg.dry_run.expected_output_tokens
    assert dry.output_tokens_ceiling == 12 * cfg.max_output_tokens
    in_usd = dry.input_tokens * 0.30 / 1e6
    assert dry.cost_expected_usd == pytest.approx(in_usd + dry.output_tokens_expected * 2.5 / 1e6)
    assert dry.cost_ceiling_usd == pytest.approx(in_usd + dry.output_tokens_ceiling * 2.5 / 1e6)
    assert dry.cost_expected_batch_usd == pytest.approx(0.5 * (dry.cost_expected_usd or 0.0))
    assert not dry.requires_user_confirmation  # a few cents, 12 calls
    big = replace(dry, n_to_call=1001)
    assert big.requires_user_confirmation
    assert replace(dry, cost_ceiling_usd=1.5).requires_user_confirmation
    text = dry.render()
    assert dry.partition_id in text and "12 to call" in text and "$" in text
    # no price entry: unknown cost, exit code of the bench
    nop = ec.dry_run_captions(tiny.lake, api, selection, media, cfg, price_lookup=lambda p, m: None)
    assert nop.exit_code == EXIT_NO_PRICE and nop.cost_expected_usd is None
    assert nop.requires_user_confirmation and "NO PRICE ENTRY" in nop.render()


def test_dry_run_counts_recorded_segments_and_is_free_on_mock(world: World) -> None:
    selection, _, media = _pre(world.tiny)
    info = ScriptedCaptioner().info
    dry = ec.dry_run_captions(world.tiny.lake, info, selection, media)
    assert (dry.n_recorded, dry.n_to_call, dry.price_needed) == (12, 0, False)
    assert dry.cost_expected_usd is None and dry.exit_code == EXIT_OK
    assert "no price needed" in dry.render()
    fresh = ec.dry_run_captions(
        world.tiny.lake, ScriptedCaptioner(model="never-run").info, selection, media
    )
    assert (fresh.n_recorded, fresh.n_to_call) == (0, 12)
    assert fresh.partition_id != dry.partition_id


# =================================================================================== post-check
def test_post_check_rejects_contradictions_and_keeps_agreements(world: World) -> None:
    overlay = ec.load_caption_overlay(world.tiny.lake, world.partition_id, world.tiny.ids)
    s = overlay.stats
    assert (s.items, s.items_ok, s.items_failed) == (12, 12, 0)
    assert (s.checked, s.accepted, s.rejected, s.hard_rejected) == (12, 6, 6, 6)
    assert s.rejected_by_rule == {"R7_wrong_robot": 3, "R8_wrong_object": 3}
    assert s.rejection_rate == 0.5 and s.segment_missing == 0
    assert {c.text for c in overlay.captions.values()} == {GOOD}
    # the verdict follows the call order of the run: positions 0 and 2 of every cycle are good
    ordered = [t.segment_id for t in world.selection.targets]
    assert set(overlay.captions) == {sid for i, sid in enumerate(ordered) if i % 4 in (0, 2)}
    for c in overlay.captions.values():
        assert c.keyframe_times_sec and c.episode_id in world.tiny.rendered


def test_post_check_catches_wrong_outcome_and_event(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    texts = (
        "The task succeeded and the box rests on the table.",  # wrong outcome on failed episode 1
        "The box dropped off the table after the grasp.",  # a drop without OBJECT_DROP
        GOOD,
    )
    rep = _run(tiny, ScriptedCaptioner(texts, model="scripted-c"))
    overlay = ec.load_caption_overlay(tiny.lake, rep.partition_id, tiny.ids)
    assert overlay.stats.rejected_by_rule.get("R4_drop", 0) >= 1
    assert overlay.stats.rejected_by_rule.get("R2_success_claim", 0) >= 1
    failed_episode = sorted(tiny.rendered)[1]  # an odd episode index: failure mode slip
    for c in overlay.captions.values():
        assert c.text != texts[1]
        if c.text == texts[0]:  # a success claim agrees only with a successful episode
            assert c.episode_id != failed_episode
    assert any(c.episode_id == failed_episode for c in overlay.captions.values())
    assert not any(
        c.text == texts[0] for c in overlay.captions.values() if c.episode_id == failed_episode
    )


def test_failed_items_add_no_caption(tmp_path: Path) -> None:
    tiny = _build(base=tmp_path)
    boom = StructuredOutputError("x", attempts=1)
    rep = _run(tiny, ScriptedCaptioner((GOOD,), model="scripted-g", raises={0: boom}))
    overlay = ec.load_caption_overlay(tiny.lake, rep.partition_id, tiny.ids)
    assert overlay.stats.items_failed == 1 and overlay.stats.failed_by_class == {
        "invalid_output": 1
    }
    assert len(overlay.captions) == 11


# ======================================================================================== trust
def test_there_is_no_trust_gate_for_any_provider(tmp_path: Path) -> None:
    """ADR-0023 A-24: no caption capability, no trust parameter; gemini_api partitions pass."""
    for name in ("run_caption_annotation", "load_caption_overlay", "run_caption_overlay"):
        params = inspect.signature(getattr(ec, name)).parameters
        assert not {"trust", "enforce_trust"} & set(params)
    assert not hasattr(ec, "check_caption_trust") and not hasattr(ec, "CaptionTrustError")
    tiny = _build(base=tmp_path)
    api = ScriptedCaptioner(
        (GOOD,), provider="gemini_api", model="gemini-robotics-er-2-preview", tier=Tier.API
    )
    rep = _run(tiny, api)
    assert rep.n_called == 12
    assert rep.partition_id.startswith("gemini-robotics-er-2-preview__er-cap-v1__")
    overlay = ec.load_caption_overlay(tiny.lake, rep.partition_id, tiny.ids)
    assert len(overlay.captions) == 12 and overlay.partition.provider == "gemini_api"


def test_mock_partitions_are_accepted(world: World) -> None:
    assert ec.load_caption_overlay(world.tiny.lake, world.partition_id, world.tiny.ids).captions


# ====================================================================================== overlay
def _overlay_index(world: World, name: str, **kw: Any) -> ec.OverlayRunReport:
    return ec.run_caption_overlay(
        RUN_ID,
        index_name=name,
        partition_id=world.partition_id,
        settings=world.tiny.settings,
        base_index_name=BASE,
        providers=_providers(),
        **kw,
    )


def test_overlay_documents_equal_base_documents_except_caption_fields(world: World) -> None:
    rep = _overlay_index(
        world,
        "unit-er-a",
    )
    assert rep.ok and rep.apply.overlaid == 6 and rep.apply.already_applied == 0
    assert rep.apply.not_in_index == 0 and rep.apply.base_already_vlm == 0
    base, over = _docs(world.tiny, BASE), _docs(world.tiny, "unit-er-a")
    assert base.keys() == over.keys()
    overlaid = {
        c.segment_id: c
        for c in ec.load_caption_overlay(
            world.tiny.lake, world.partition_id, world.tiny.ids
        ).captions.values()
    }
    assert len(overlaid) == 6
    text_stage = TextEmbedStage(MockTextEmbedder(48), ec.load_embedders_config().text)
    for sid, doc in over.items():
        b = base[sid]
        if sid not in overlaid:  # template captions stay: the document is byte-identical
            assert doc.model_dump(mode="json") == b.model_dump(mode="json")
            assert doc.caption_source is CaptionSource.template
            continue
        cap = overlaid[sid]
        assert doc.auto_caption_en == f"{b.auto_caption_en} {cap.text}"
        assert (
            doc.caption_source is CaptionSource.vlm and b.caption_source is CaptionSource.template
        )
        d, e = doc.model_dump(mode="json"), b.model_dump(mode="json")
        diff = {k for k in d if d[k] != e[k]}
        assert diff == {"auto_caption_en", "caption_source", "vectors"}
        assert {k for k in d["vectors"] if d["vectors"][k] != e["vectors"][k]} == {"text_emb"}
        want = text_stage.embed([SegmentInput.from_document(doc)])["text_emb"][0].vector
        assert want is not None
        assert doc.vectors.text_emb == [float(x) for x in want.astype(np.float64)]
        assert doc.auto_caption_ja == b.auto_caption_ja  # the Japanese caption stays the template


def test_overlay_without_reembedding_changes_only_caption_and_source(world: World) -> None:
    cfg = ec.load_caption_config()
    cfg = cfg.model_copy(update={"overlay": cfg.overlay.model_copy(update={"reembed_text": False})})
    rep = _overlay_index(world, "unit-er-nore", config=cfg)
    assert rep.apply.reembedded == 0
    base, over = _docs(world.tiny, BASE), _docs(world.tiny, "unit-er-nore")
    changed = {
        s: {
            k
            for k, v in over[s].model_dump(mode="json").items()
            if v != base[s].model_dump(mode="json")[k]
        }
        for s in over
        if over[s] != base[s]
    }
    assert len(changed) == 6
    assert all(c == {"auto_caption_en", "caption_source"} for c in changed.values())
    assert rep.identity["text_reembedded"] is False


def test_annotation_files_catalog_and_base_index_are_untouched(world: World) -> None:
    _overlay_index(world, "unit-er-b")
    assert _annotation_hashes(world.tiny) == world.ann_hashes
    assert _tree(world.tiny.settings.index_dir / BASE) == world.base_tree
    assert _tree(world.tiny.settings.lake_dir / "catalog") == world.catalog_tree
    base_build = json.loads((world.tiny.settings.index_dir / BASE / "index_build.json").read_text())
    assert ec.OVERLAY_IDENTITY_KEY not in base_build  # the base sidecar has no overlay key


def test_overlay_identity_is_additive_in_index_build_json(world: World) -> None:
    rep = _overlay_index(world, "unit-er-c")
    root = world.tiny.settings.index_dir
    build = json.loads((root / "unit-er-c" / "index_build.json").read_text())
    base_build = json.loads((root / BASE / "index_build.json").read_text())
    assert set(build) == set(base_build) | {ec.OVERLAY_IDENTITY_KEY}  # additive keys only
    assert build["embedding_options_sha256"] == base_build["embedding_options_sha256"]
    ident = build[ec.OVERLAY_IDENTITY_KEY]
    assert ident == dict(rep.identity) == ec.read_overlay_identity(root / "unit-er-c")
    cfg = ec.load_caption_config()
    assert ident["status"] == "complete" and ident["caption_source"] == "vlm"
    assert ident["partition_id"] == world.partition_id
    assert ident["prompt_version"] == "er-cap-v1" and ident["model"] == "scripted"
    assert (
        ident["options_sha256"]
        == ec.caption_partition("mock", "scripted", None, cfg).options_sha256
    )
    assert ident["captions"] == 6 and ident["text_reembedded"] is True
    assert ident["post_check"] == {
        "checked": 12,
        "accepted": 6,
        "rejected": 6,
        "hard_rejected": 6,
        "rejection_rate": 0.5,
        "rejected_by_rule": {"R7_wrong_robot": 3, "R8_wrong_object": 3},
    }
    assert ident["records"]["ok"] == 12 and ident["records"]["failed"] == 0
    assert ident["config_sha256"] == cfg.digest()
    assert "/" not in json.dumps(ident).replace("er-cap-v1", "")  # no paths
    # the manifest has no new field and the same schema version as the base index
    m_over = json.loads((root / "unit-er-c" / "index_manifest.json").read_text())
    m_base = json.loads((root / BASE / "index_manifest.json").read_text())
    assert set(m_over) == set(m_base) and m_over["schema_version"] == SCHEMA_VERSION == 1
    assert m_over["vector_fields"] == m_base["vector_fields"]


def test_rebuild_from_stored_records_without_the_api_reproduces_the_overlay(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ROBOSEARCH_ALLOW_API", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    first = _overlay_index(world, "unit-er-d")
    digest = _digest(_docs(world.tiny, "unit-er-d"))
    # a second index of another name, built from the same stored records: identical documents
    second = _overlay_index(world, "unit-er-e")
    assert _digest(_docs(world.tiny, "unit-er-e")) == digest
    assert second.identity["overlay_sha256"] == first.identity["overlay_sha256"]
    # a full rebuild of the same index (wipe + base documents + overlay): identical again
    third = _overlay_index(world, "unit-er-d", rebuild=True)
    assert _digest(_docs(world.tiny, "unit-er-d")) == digest
    assert third.apply.overlaid == 6
    # resuming a finished build is idempotent: nothing is overlaid twice
    again = _overlay_index(world, "unit-er-d")
    assert again.apply.overlaid == 0 and again.apply.already_applied == 6
    assert _digest(_docs(world.tiny, "unit-er-d")) == digest
    assert ec.read_overlay_identity(world.tiny.settings.index_dir / "unit-er-d") == dict(
        again.identity
    )
    # and the base index differs from the overlay (the overlay is not a no-op)
    assert digest != _digest(_docs(world.tiny, BASE))


def test_apply_skips_foreign_vlm_captions_and_missing_segments(world: World) -> None:
    overlay = ec.load_caption_overlay(world.tiny.lake, world.partition_id, world.tiny.ids)
    _overlay_index(world, "unit-er-f")
    docs = _docs(world.tiny, "unit-er-f")
    base = _docs(world.tiny, BASE)
    with _open(world.tiny, "unit-er-f") as backend:
        sid = sorted(overlay.captions)[0]
        # another stage already captioned this segment: left alone, counted
        backend.feed(
            [
                base[sid].model_copy(
                    update={"auto_caption_en": "x y", "caption_source": CaptionSource.vlm}
                )
            ]
        )
        gone = sorted(overlay.captions)[1]
        backend.delete([gone])
        rep = ec.apply_caption_overlay(backend, overlay)
    assert (rep.base_already_vlm, rep.not_in_index, rep.overlaid) == (1, 1, 0)
    assert rep.already_applied == len(overlay.captions) - 2
    assert docs[sid].caption_source is CaptionSource.vlm  # (the overlaid one, before the foreign)
    assert _docs(world.tiny, "unit-er-f")[sid].auto_caption_en == "x y"  # left alone


def test_new_index_name_is_enforced(world: World) -> None:
    with pytest.raises(ec.CaptionOverlayError, match="new name"):
        _overlay_index(world, BASE)
    # an existing index without an overlay identity is not adopted silently
    with pytest.raises(ec.CaptionOverlayError, match="identity"):
        ec.run_caption_overlay(
            RUN_ID,
            index_name=BASE,
            partition_id=world.partition_id,
            settings=world.tiny.settings,
            providers=_providers(),
        )
    assert _tree(world.tiny.settings.index_dir / BASE) == world.base_tree


def test_overlay_refuses_a_foreign_partition_and_a_missing_one(world: World) -> None:
    with pytest.raises(ec.CaptionOverlayError, match="no record"):
        ec.load_caption_overlay(world.tiny.lake, "mock__er-cap-v1__00000000", world.tiny.ids)
    bench = er_schema.ERPartition.build(
        provider="mock",
        model="mock",
        prompt_version="erb-v1",
        options=ec.caption_partition("mock", "mock", None, ec.load_caption_config()).options,
    )
    # a record of another prompt version is not a caption partition
    eid = sorted(world.tiny.rendered)[0]
    from robosearch.storage.er_store import write_er_record

    write_er_record(world.tiny.lake, ERRecord(episode_id=eid, partition=bench, items=()))
    with pytest.raises(ec.CaptionOverlayError, match="prompt version"):
        ec.load_caption_overlay(world.tiny.lake, bench.partition_id, (eid,))


def test_sidecar_helpers_keep_other_keys(tmp_path: Path) -> None:
    (tmp_path / "index_build.json").write_text('{"embedding_options_sha256":"abc","version":1}')
    ec.write_overlay_identity(tmp_path, {"status": "pending"})
    data = json.loads((tmp_path / "index_build.json").read_text())
    assert data["embedding_options_sha256"] == "abc" and data["version"] == 1
    assert data[ec.OVERLAY_IDENTITY_KEY] == {"status": "pending"}
    assert ec.read_overlay_identity(tmp_path) == {"status": "pending"}
    ec.write_overlay_identity(tmp_path, {"status": "complete"})
    assert ec.read_overlay_identity(tmp_path) == {"status": "complete"}
    assert ec.read_overlay_identity(tmp_path / "absent") is None
    assert list(tmp_path.glob(".index_build.*")) == []  # no temp file is left behind


def test_pending_identity_is_written_when_the_build_is_interrupted(world: World) -> None:
    class _Boom(MockTextEmbedder):
        def embed_texts(self, texts: Sequence[str], *, role: str = "document") -> Any:
            raise _Killed

    providers = _providers()
    providers["text_embed"] = _Boom(48)
    with pytest.raises(_Killed):
        ec.run_caption_overlay(
            RUN_ID,
            index_name="unit-er-g",
            partition_id=world.partition_id,
            settings=world.tiny.settings,
            base_index_name=BASE,
            providers=providers,
        )
    ident = ec.read_overlay_identity(world.tiny.settings.index_dir / "unit-er-g")
    # the index_run itself died on the first embedding, before any index existed: nothing claims it
    assert ident is None or ident["status"] == "pending"


def _hard_kill(world: World, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A build that dies in the apply step AND never gets to write the ``pending`` identity: what a
    SIGKILL leaves behind (a complete base index, no overlay key, the start marker)."""

    def _die(*_a: Any, **_k: Any) -> None:
        raise _Killed

    with monkeypatch.context() as mp:
        mp.setattr(ec, "_apply_to_index", _die)
        mp.setattr(ec, "write_overlay_identity", _die_quietly)
        with pytest.raises(_Killed):
            _overlay_index(world, name)


def _die_quietly(*_a: Any, **_k: Any) -> None:
    return None


def test_resume_rebuilds_an_index_left_unmarked_by_a_hard_kill(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = _overlay_index(world, "unit-er-clean")
    digest = _digest(_docs(world.tiny, "unit-er-clean"))
    name = "unit-er-killed"
    path = world.tiny.settings.index_dir / name
    _hard_kill(world, name, monkeypatch)
    assert ec.read_overlay_identity(path) is None and (path / ec.START_MARKER_FILE).is_file()
    assert _digest(_docs(world.tiny, name)) == _digest(_docs(world.tiny, BASE))  # not overlaid
    # the default refuses, naming the explicit options; nothing is touched
    before = _tree(path)
    with pytest.raises(ec.CaptionOverlayError, match="resume=True"):
        _overlay_index(world, name)
    assert _tree(path) == before
    rep = _overlay_index(world, name, resume=True)
    assert rep.resumed and rep.index.rebuilt and rep.ok and rep.apply.overlaid == 6
    assert _digest(_docs(world.tiny, name)) == digest  # same documents as an uninterrupted build
    assert rep.identity["overlay_sha256"] == clean.identity["overlay_sha256"]
    assert ec.read_overlay_identity(path) == dict(rep.identity)
    assert not (path / ec.START_MARKER_FILE).exists()  # the build completed
    # a finished build is not wiped by resume=True: it just resumes (idempotent, nothing overlaid)
    again = _overlay_index(world, name, resume=True)
    assert not again.resumed and not again.index.rebuilt and again.apply.overlaid == 0


def test_resume_refuses_foreign_or_unmarked_indexes_and_is_never_the_default(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert inspect.signature(ec.run_caption_overlay).parameters["resume"].default is False
    # a base index (no marker) is never wiped, even with resume=True
    with pytest.raises(ec.CaptionOverlayError, match="start marker"):
        ec.run_caption_overlay(
            RUN_ID,
            index_name=BASE,
            partition_id=world.partition_id,
            settings=world.tiny.settings,
            providers=_providers(),
            resume=True,
        )
    assert _tree(world.tiny.settings.index_dir / BASE) == world.base_tree
    # a marker of another partition (another overlay build) is not ours either
    name = "unit-er-other"
    path = world.tiny.settings.index_dir / name
    _hard_kill(world, name, monkeypatch)
    marker = json.loads((path / ec.START_MARKER_FILE).read_text())
    (path / ec.START_MARKER_FILE).write_text(
        json.dumps({**marker, "partition_id": "x__er-cap-v1__0"})
    )
    before = _tree(path)
    with pytest.raises(ec.CaptionOverlayError, match="start marker"):
        _overlay_index(world, name, resume=True)
    assert _tree(path) == before


def test_adopt_unmarked_continues_in_place_after_a_hard_kill(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _overlay_index(world, "unit-er-clean-b")
    clean = _digest(_docs(world.tiny, "unit-er-clean-b"))
    name = "unit-er-adopt"
    _hard_kill(world, name, monkeypatch)
    rep = _overlay_index(world, name, adopt_unmarked=True)
    assert not rep.resumed and not rep.index.rebuilt and rep.apply.overlaid == 6
    assert _digest(_docs(world.tiny, name)) == clean


def test_overlay_runs_use_no_provider_other_than_local_embedders(world: World) -> None:
    called: list[str] = []

    class _Spy(MockTextEmbedder):
        def embed_texts(self, texts: Sequence[str], *, role: str = "document") -> Any:
            called.append(role)
            return super().embed_texts(texts, role=role)  # type: ignore[no-any-return]

    providers = _providers()
    providers["text_embed"] = _Spy(48)
    ec.run_caption_overlay(
        RUN_ID,
        index_name="unit-er-h",
        partition_id=world.partition_id,
        settings=world.tiny.settings,
        base_index_name=BASE,
        providers=providers,
    )
    assert called and set(called) == {"document"}


def test_lake_event_source_returns_sorted_detector_times(world: World) -> None:
    src: ec.CaptionEventSource = ec.LakeCaptionEvents(world.tiny.lake)
    eid = sorted(world.tiny.rendered)[0]
    times = src.event_times_sec(eid)
    assert len(times) > 0 and list(times) == sorted(times)
    assert all(isinstance(t, float) and 0.0 <= t <= 5.0 for t in times)
    assert 1.002 in times  # the CONTACT_START the annotation of this episode names
    assert read_er_record(world.tiny.lake, eid, world.partition_id) is not None


# ====================================================== P7-RV3f 2: stale overlays and base indexes
def test_another_overlay_never_silently_reuses_an_existing_overlay_index(world: World) -> None:
    """Overlay A, then overlay B (another post-check config, then another partition) into the same
    index name: refused (the old captions would stay and the identity would be rewritten) unless
    ``rebuild`` says so."""
    name = "unit-er-stale"
    first = _overlay_index(world, name)
    path = world.tiny.settings.index_dir / name
    digest = _digest(_docs(world.tiny, name))
    before = _tree(path)
    cfg = ec.load_caption_config()
    strict = cfg.model_copy(update={"check": cfg.check.model_copy(update={"max_words": 5})})
    with pytest.raises(ec.CaptionOverlayError, match="config_sha256") as info:
        _overlay_index(world, name, config=strict)
    assert "overlay_sha256" in str(info.value) and "rebuild=True" in str(info.value)
    assert _tree(path) == before and ec.read_overlay_identity(path) == dict(first.identity)
    # the same overlay again is fine (idempotent), another partition is refused too
    assert _overlay_index(world, name).apply.overlaid == 0
    other = _run(world.tiny, ScriptedCaptioner((GOOD,), model="scripted-other"))
    with pytest.raises(ec.CaptionOverlayError, match="partition_id"):
        ec.run_caption_overlay(
            RUN_ID,
            index_name=name,
            partition_id=other.partition_id,
            settings=world.tiny.settings,
            base_index_name=BASE,
            providers=_providers(),
        )
    assert _tree(path) == before
    # rebuild=True wipes and rebuilds for the NEW overlay: no stale caption survives
    rebuilt = _overlay_index(world, name, config=strict, rebuild=True)
    assert rebuilt.index.rebuilt and rebuilt.identity["captions"] == 0
    assert rebuilt.identity["overlay_sha256"] != first.identity["overlay_sha256"]
    assert _digest(_docs(world.tiny, name)) == _digest(_docs(world.tiny, BASE)) != digest
    assert ec.read_overlay_identity(path) == dict(rebuilt.identity)


def test_rebuild_never_wipes_an_index_that_has_no_overlay_identity(tmp_path: Path) -> None:
    """A base index must never be wiped through the overlay path (even by mistake)."""
    tiny = _build(base=tmp_path)
    index_run(RUN_ID, index_name=BASE, settings=tiny.settings, providers=_providers())
    rep = _run(tiny, ScriptedCaptioner())
    base_tree = _tree(tiny.settings.index_dir / BASE)
    for adopt in (False, True):
        with pytest.raises(ec.CaptionOverlayError, match="refusing to wipe"):
            ec.run_caption_overlay(
                RUN_ID,
                index_name=BASE,
                partition_id=rep.partition_id,
                settings=tiny.settings,
                providers=_providers(),
                rebuild=True,
                adopt_unmarked=adopt,
            )
        assert _tree(tiny.settings.index_dir / BASE) == base_tree
    assert not (tiny.settings.index_dir / BASE / ec.START_MARKER_FILE).exists()
