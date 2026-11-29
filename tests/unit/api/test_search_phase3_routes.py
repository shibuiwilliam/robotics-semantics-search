"""Phase 3 routes: the profile and model version of a response, the variant header, query by
example.

Default wiring over a real tiny index (mock embedders, real promoted models, fake DTW), plus a
scripted-backend harness for the error mapping of ``POST /v1/search/example``.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, ExampleApiConfig
from robosearch.api.models import SearchResponseBody
from robosearch.ltr.ranker import model_version_of
from robosearch.schemas import RankingProfile
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.query_router import default_router
from robosearch.settings import Settings
from tests.integration.contract_support import make_doc
from tests.unit.api.phase3_support import (
    SCENE,
    SENSOR,
    FakeDtw,
    install_dtw,
    make_settings,
    promote,
    trained_model,
)
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    AlignedTS,
    FakeBackend,
    doc,
    hits,
    make_backend,
)

pytestmark = pytest.mark.unit

FILTERS = {"filters": [{"field": "params.task_success", "eq": True}], "top_k": 10}
SID0 = make_doc(0, episode=0).segment_id
VERSION = model_version_of(trained_model(SENSOR))


def wave_rows(n: int = 40, cols: int = 16) -> list[list[float]]:
    return [[float((i * (c + 1)) % 11) for c in range(cols)] for i in range(n)]


def clip_body(n: int = 2, h: int = 8, w: int = 8) -> dict[str, Any]:
    raw = bytes((i * 7) % 256 for i in range(n * h * w * 3))
    return {"shape": [n, h, w, 3], "data_b64": base64.b64encode(raw).decode("ascii")}


@pytest.fixture
def stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., tuple[TestClient, FakeDtw]]]:
    """``build(config=None, models=(SENSOR,))`` -> (client, fake dtw)."""
    opened: list[TestClient] = []

    def build(
        config: ApiConfig | None = None,
        models: tuple[RankingProfile, ...] = (SENSOR,),
    ) -> tuple[TestClient, FakeDtw]:
        settings: Settings = make_settings(tmp_path / f"s{len(opened)}")
        for profile in models:
            promote(settings, profile)
        fake = FakeDtw()
        install_dtw(monkeypatch, fake)
        app = create_app(settings, media_roots=[], config=config)
        client = TestClient(app)
        client.__enter__()
        opened.append(client)
        return client, fake

    yield build
    for client in opened:
        client.__exit__(None, None, None)


# -------------------------------------------------------------------- ranking_profile is honoured
def test_the_response_reports_the_profile_and_the_model_version_actually_used(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack(models=(SENSOR,))
    with_model = client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value}).json()
    without = client.post("/v1/search", json={**FILTERS, "profile": SCENE.value}).json()
    assert with_model["ranking_profile"] == SENSOR.value and with_model["model_version"] == VERSION
    assert without["ranking_profile"] == SCENE.value and without["model_version"] is None
    ids = [h["segment_id"] for h in with_model["hits"]]
    assert len(ids) == 4  # the model really scored them (all four candidates survive NMS)


def test_an_explicit_profile_beats_the_plan_and_the_router(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack()
    # a filter-only plan: it has candidates, so a served model reports its version
    plan = {
        "hard_filters": [{"field": "params.task_success", "eq": True}],
        "ranking_profile": SCENE.value,
    }
    # no explicit value: the plan's profile is served
    assert client.post("/v1/search", json={"plan": plan}).json()["ranking_profile"] == SCENE.value
    # explicit value: it wins over the plan
    explicit = client.post("/v1/search", json={"plan": plan, "profile": SENSOR.value}).json()
    assert explicit["ranking_profile"] == SENSOR.value and explicit["model_version"] == VERSION
    # ``ranking_profile`` is accepted as the field name too
    alias = client.post("/v1/search", json={"plan": plan, "ranking_profile": SENSOR.value})
    assert alias.status_code == 200 and alias.json()["ranking_profile"] == SENSOR.value
    # text: the router decides, an explicit value overrides it
    text = "force spike then slip above 40 N"
    routed = default_router().route(text).ranking_profile
    other = SCENE if routed is not SCENE else SENSOR
    assert client.post("/v1/search", json={"query": text}).json()["ranking_profile"] == routed.value
    forced = client.post("/v1/search", json={"query": text, "profile": other.value}).json()
    assert forced["ranking_profile"] == other.value
    assert forced["plan"]["ranking_profile"] == other.value


def test_a_query_without_candidates_reports_no_model_version(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    """ADR-0013 D-11: ``model_version`` is per query; nothing scored means ``null``."""
    client, _ = stack(models=(SENSOR,))
    nothing = [{"field": "params.object_mass_kg", "gte": 1.0e6}]
    body = client.post("/v1/search", json={"filters": nothing, "profile": SENSOR.value}).json()
    assert body["hits"] == [] and body["model_version"] is None


@pytest.mark.parametrize("field", ["profile", "ranking_profile"])
def test_an_unknown_profile_is_a_422(
    stack: Callable[..., tuple[TestClient, FakeDtw]], field: str
) -> None:
    client, _ = stack()
    r = client.post("/v1/search", json={"query": "box", field: "not_a_profile"})
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    assert (
        client.post("/v1/search/example", json={"segment_id": SID0, field: "nope"}).status_code
        == 422
    )
    assert client.get(f"/v1/similar/{SID0}", params={"profile": "nope"}).status_code == 422


def test_both_spellings_of_the_profile_at_once_are_refused(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack()
    body = {"query": "box", "profile": SENSOR.value, "ranking_profile": SCENE.value}
    assert client.post("/v1/search", json=body).status_code == 422


def test_similar_reports_profile_and_model_version_and_keeps_its_behaviour(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack()
    r = client.get(f"/v1/similar/{SID0}", params={"profile": SENSOR.value, "top_k": 10})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ranking_profile"] == SENSOR.value and body["model_version"] == VERSION
    assert SID0 not in [h["segment_id"] for h in body["hits"]]  # never the segment itself
    default = client.get(f"/v1/similar/{SID0}").json()
    assert default["ranking_profile"] == RankingProfile.scene_discovery.value
    assert default["model_version"] is None
    assert client.get("/v1/similar/" + "z" * 40).status_code == 404


# ------------------------------------------------------------------------------ variant header
def test_the_variant_header_is_echoed_in_the_debug_block_and_changes_nothing(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack()
    base = {**FILTERS, "profile": SENSOR.value}
    plain = client.post("/v1/search", json=base).json()
    with_header = client.post(
        "/v1/search", json=base, headers={"X-RoboSearch-Variant": "exp-7"}
    ).json()
    assert [h["segment_id"] for h in with_header["hits"]] == [
        h["segment_id"] for h in plain["hits"]
    ]
    assert [h["score"] for h in with_header["hits"]] == [h["score"] for h in plain["hits"]]
    assert with_header["model_version"] == plain["model_version"] == VERSION
    assert with_header["debug"] is None  # the block is a debug-only extra
    assert with_header["experiment"] is None  # no experiment is configured
    dbg = client.post(
        "/v1/search", json={**base, "debug": True}, headers={"x-robosearch-variant": "exp-7"}
    ).json()["debug"]
    assert dbg == {"variant": "exp-7"}
    no_header = client.post("/v1/search", json={**base, "debug": True}).json()["debug"]
    assert no_header == {"variant": None}


@pytest.mark.parametrize("value", ["has space", "x" * 65, "semi;colon", "ünï", "-lead"])
def test_a_malformed_variant_header_is_a_typed_422_that_is_not_echoed(
    stack: Callable[..., tuple[TestClient, FakeDtw]], value: str
) -> None:
    client, _ = stack()
    r = client.post(
        "/v1/search",
        json=FILTERS,
        headers={"X-RoboSearch-Variant": value.encode("utf-8")},  # type: ignore[dict-item]
    )
    assert r.status_code == 422 and r.json()["code"] == "invalid_variant"
    assert value not in r.text


# ---------------------------------------------------------------------------- example: happy paths
def test_example_by_segment_returns_hits_with_the_profile_and_model_version(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack()
    r = client.post("/v1/search/example", json={"segment_id": SID0, "top_k": 10})
    assert r.status_code == 200, r.text
    body = SearchResponseBody.model_validate(r.json())
    assert body.ranking_profile is SENSOR  # the example default (exact DTW) profile
    assert body.model_version == VERSION
    ids = [h.segment_id for h in body.hits]
    assert ids and SID0 in ids  # include_example defaults to true: the self-match is a candidate
    off = client.post(
        "/v1/search/example", json={"segment_id": SID0, "include_example": False, "top_k": 10}
    ).json()
    assert SID0 not in [h["segment_id"] for h in off["hits"]]
    forced = client.post(
        "/v1/search/example", json={"segment_id": SID0, "profile": SCENE.value}
    ).json()
    assert forced["ranking_profile"] == SCENE.value and forced["model_version"] is None


def test_example_by_waveform_runs_dtw_and_embeds_the_waveform(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, fake = stack()
    r = client.post(
        "/v1/search/example", json={"waveform": wave_rows(40), "top_k": 5, "debug": True}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert fake.attach_calls == 1
    assert body["ranking_profile"] == SENSOR.value
    legs = {leg["leg_id"]: leg["status"] for leg in body["diagnostics"]["legs"]}
    assert legs["ann_motion_canonical:motion_to_canonical"] == "ok"
    assert len(body["plan"]["ts_query_waveform"]) == 40  # the debug echo carries it
    assert body["debug"]["variant"] is None


def test_example_by_clip_embeds_the_frames_for_the_requested_camera(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, fake = stack()
    wrist = client.post("/v1/search/example", json={"clip": clip_body()})
    assert wrist.status_code == 200, wrist.text
    body = wrist.json()
    assert body["ranking_profile"] == SCENE.value  # a clip alone is a visual query
    assert fake.attach_calls == 0  # no waveform: nothing for DTW
    legs = {leg["leg_id"]: leg["status"] for leg in body["diagnostics"]["legs"]}
    assert legs["ann_video_wrist:example_video_to_video_wrist"] == "ok"
    assert not any("third" in leg and status == "ok" for leg, status in legs.items())
    both = client.post("/v1/search/example", json={"clip": clip_body(), "camera": "both"}).json()
    both_legs = {leg["leg_id"]: leg["status"] for leg in both["diagnostics"]["legs"]}
    assert both_legs["ann_video_wrist:example_video_to_video_wrist"] == "ok"
    assert both_legs["ann_video_third:example_video_to_video_third"] == "ok"


def test_example_modalities_combine(stack: Callable[..., tuple[TestClient, FakeDtw]]) -> None:
    client, fake = stack()
    r = client.post(
        "/v1/search/example",
        json={"segment_id": SID0, "waveform": wave_rows(30), "clip": clip_body(), "top_k": 10},
    )
    assert r.status_code == 200, r.text
    assert r.json()["hits"] and fake.attach_calls == 1  # the waveform overrides the segment's slice
    legs = {leg["leg_id"]: leg["status"] for leg in r.json()["diagnostics"]["legs"]}
    assert legs["ann_video_wrist:example_video_to_video_wrist"] == "ok"
    assert legs["ann_motion_canonical:motion_to_canonical"] == "ok"


def test_example_filters_are_hard_filters(stack: Callable[..., tuple[TestClient, FakeDtw]]) -> None:
    client, _ = stack()
    flt = {"field": "params.task_success", "eq": False}
    r = client.post("/v1/search/example", json={"segment_id": SID0, "filters": [flt], "top_k": 10})
    assert r.status_code == 200, r.text
    assert r.json()["hits"] == []  # every stored document has task_success true


# ----------------------------------------------------------------------------- example: bad input
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"camera": "wrist"},
        {"segment_id": SID0, "camera": "left"},
        {"segment_id": SID0, "top_k": 0},
        {"segment_id": SID0, "top_k": 10_000},
        {"segment_id": SID0, "surprise": 1},
        {"segment_id": "bad id with spaces"},
        {"waveform": wave_rows(40, cols=15)},
        {"waveform": []},
        {"waveform": [[0.0] * 16, "x"]},
        {"clip": {"shape": [2, 8, 8, 4], "data_b64": "AAAA"}},
        {"clip": {"shape": [0, 8, 8, 3], "data_b64": "AAAA"}},
        {"clip": {"shape": [2, 8, 8], "data_b64": "AAAA"}},
        {"clip": {"shape": [2, 8, 8, 3]}},
        {"clip": {"shape": [2, 8, 8, 3], "data_b64": 5}},
    ],
)
def test_malformed_example_bodies_are_422_typed_problems(
    stack: Callable[..., tuple[TestClient, FakeDtw]], body: dict[str, Any]
) -> None:
    client, _ = stack()
    r = client.post("/v1/search/example", json=body)
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "invalid_request"


def test_non_finite_waveform_numbers_are_422(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack()
    text = json.dumps({"waveform": wave_rows(40)}).replace("0.0", "NaN", 1)
    assert "NaN" in text
    r = client.post(
        "/v1/search/example", content=text, headers={"content-type": "application/json"}
    )
    assert r.status_code == 422


def test_waveform_length_limits_are_422s(stack: Callable[..., tuple[TestClient, FakeDtw]]) -> None:
    client, _ = stack(ApiConfig(max_waveform_rows=100))
    over_api = client.post("/v1/search/example", json={"waveform": wave_rows(101)})
    assert over_api.status_code == 422 and over_api.json()["code"] == "waveform_too_long"
    too_short = client.post("/v1/search/example", json={"waveform": wave_rows(5)})
    assert too_short.status_code == 422 and too_short.json()["code"] == "invalid_search"
    too_long_for_dtw = client.post("/v1/search/example", json={"waveform": wave_rows(100)})
    assert too_long_for_dtw.status_code == 200  # 100 rows = 2 s is inside the DTW limits
    big_client, _ = stack(ApiConfig(max_waveform_rows=5000))
    beyond_dtw = big_client.post("/v1/search/example", json={"waveform": wave_rows(1000)})
    assert beyond_dtw.status_code == 422 and beyond_dtw.json()["code"] == "invalid_search"


def test_clip_caps_are_checked_before_anything_is_decoded(
    stack: Callable[..., tuple[TestClient, FakeDtw]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> bytes:
        raise AssertionError("the clip was decoded although a cap was exceeded")

    monkeypatch.setattr("robosearch.api.routes_search.base64.b64decode", forbidden)
    client, _ = stack(ApiConfig(example=ExampleApiConfig(max_clip_bytes=100)))
    garbage = "!" * 256  # not even base64: only a cap check can explain the error code
    over_bytes = client.post(
        "/v1/search/example", json={"clip": {"shape": [1, 8, 8, 3], "data_b64": garbage}}
    )
    assert over_bytes.status_code == 422 and over_bytes.json()["code"] == "clip_too_large"
    default, _ = stack()
    over_frames = default.post(
        "/v1/search/example", json={"clip": {"shape": [33, 1, 1, 3], "data_b64": garbage}}
    )
    assert over_frames.status_code == 422 and over_frames.json()["code"] == "clip_too_large"
    over_mib = default.post(
        "/v1/search/example", json={"clip": {"shape": [2, 4000, 4000, 3], "data_b64": garbage}}
    )
    assert over_mib.status_code == 422 and over_mib.json()["code"] == "clip_too_large"
    ok_shape = {"shape": [1, 8, 8, 3], "data_b64": "A" * 20}  # within every cap, wrong length
    wrong_length = default.post("/v1/search/example", json={"clip": ok_shape})
    assert wrong_length.status_code == 422 and wrong_length.json()["code"] == "invalid_clip"
    huge = default.post(
        "/v1/search/example",
        json={"clip": {"shape": [2**31, 2**31, 2**31, 3], "data_b64": garbage}},
    )
    assert huge.status_code == 422 and huge.json()["code"] == "clip_too_large"


def test_a_clip_that_does_not_match_its_shape_or_is_not_base64_is_422(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack()
    good = clip_body()
    short = client.post(
        "/v1/search/example", json={"clip": {**good, "data_b64": good["data_b64"][:-4]}}
    )
    assert short.status_code == 422 and short.json()["code"] == "invalid_clip"
    bad_chars = "!" * len(good["data_b64"])
    chars = client.post("/v1/search/example", json={"clip": {**good, "data_b64": bad_chars}})
    assert chars.status_code == 422 and chars.json()["code"] == "invalid_clip"
    wrong_shape = client.post("/v1/search/example", json={"clip": {**good, "shape": [2, 8, 16, 3]}})
    assert wrong_shape.status_code == 422 and wrong_shape.json()["code"] == "invalid_clip"
    newline = good["data_b64"][:8] + "\n" + good["data_b64"][9:]
    assert (
        client.post("/v1/search/example", json={"clip": {**good, "data_b64": newline}}).status_code
        == 422
    )


def test_the_body_limit_applies_to_a_big_clip(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack(ApiConfig(max_body_bytes=2000))
    r = client.post("/v1/search/example", json={"clip": clip_body(n=4, h=16, w=16)})
    assert r.status_code == 413 and r.json()["code"] == "body_too_large"


def test_an_unknown_example_segment_is_404_with_the_stable_code(
    stack: Callable[..., tuple[TestClient, FakeDtw]],
) -> None:
    client, _ = stack()
    r = client.post("/v1/search/example", json={"segment_id": "nope:sliding_2s:0001"})
    assert r.status_code == 404 and r.json()["code"] == "segment_not_found"
    assert "nope" not in r.text  # the id is not echoed


def test_a_degraded_app_answers_503_for_the_example_route(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "empty"), media_roots=[])
    with TestClient(app) as client:
        r = client.post("/v1/search/example", json={"segment_id": SID0})
        assert r.status_code == 503 and r.json()["code"] == "index_unavailable"
        bad = client.post("/v1/search/example", json={})
        assert bad.status_code == 422  # input errors do not need an index


# ------------------------------------------- example: orchestrator failures, scripted backend
def _scripted_app(
    backend: FakeBackend, tmp_path: Path, **orchestrator_kwargs: Any
) -> tuple[FastAPI, SearchOrchestrator]:
    orchestrator = SearchOrchestrator(
        backend,
        text_embedder=AlignedText(),
        image_embedder=AlignedImageText(),
        ts_embedder=AlignedTS(),
        waveform_reader=lambda seg: np.zeros((30, 16), dtype=np.float32),
        **orchestrator_kwargs,
    )
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        orchestrator=orchestrator,
        backend=backend,
        media_roots=[],
    )
    return app, orchestrator


def test_when_every_leg_fails_the_example_route_is_503_like_search(tmp_path: Path) -> None:
    docs = [doc(i, episode=i) for i in range(3)]
    boom = RuntimeError("index exploded at /Users/someone/idx")
    backend = make_backend(
        docs,
        errors={
            "ann_text:example_text_to_text_emb": boom,
            "ann_motion_canonical:example_motion_to_canonical": boom,
            "param_only": boom,
            "ann_motion_canonical:motion_to_canonical": boom,
        },
    )
    app, orchestrator = _scripted_app(backend, tmp_path)
    with TestClient(app) as client:
        r = client.post("/v1/search/example", json={"segment_id": docs[0].segment_id})
        assert r.status_code == 503 and r.json()["code"] == "recall_failed"
        assert "/Users" not in r.text
    orchestrator.close()


def test_the_scripted_example_query_returns_the_scripted_hits(tmp_path: Path) -> None:
    docs = [doc(i, episode=i) for i in range(4)]
    ids = [d.segment_id for d in docs]
    backend = make_backend(
        docs, script={"ann_text:example_text_to_text_emb": hits(ids[1], ids[2], ids[3])}
    )
    app, orchestrator = _scripted_app(backend, tmp_path)
    with TestClient(app) as client:
        r = client.post(
            "/v1/search/example", json={"segment_id": ids[0], "include_example": False, "top_k": 5}
        )
        assert r.status_code == 200, r.text
        assert [h["segment_id"] for h in r.json()["hits"]] == ids[1:]
        assert r.json()["model_version"] is None  # the identity reranker serves the RRF order
    orchestrator.close()
