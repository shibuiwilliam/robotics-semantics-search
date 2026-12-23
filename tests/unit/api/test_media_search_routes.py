"""``POST /v1/search/media`` (ADR-0023 D-11; task P7-D2): the upload route of the media query.

Hermetic: the search runs over a scripted backend, the image embedder is the aligned mock, the
decoder is the deterministic double of the L4 tests, ER is the mock reasoner (or a real Gemini
provider that the guard refuses before anything is sent). No network, no ffmpeg, no model.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, MediaSearchApiConfig
from robosearch.api.media_search import MEDIA_PRIVACY_NOTICE, MediaSearchWiring
from robosearch.api.recording import recording_allowed
from robosearch.providers.base import StructuredOutputError
from robosearch.schemas import ER_MODEL_ID, TrustPolicy
from robosearch.search.media_query import (
    MediaQueryService,
    MediaUndecodableError,
    load_media_config,
)
from robosearch.settings import Settings
from tests.unit.api.feedback_support import MemorySink
from tests.unit.api.phase3_support import PROVIDERS_YAML
from tests.unit.search.test_media_query import (
    ALL_HARD,
    MP4_MAGIC,
    RICH,
    FakeDecoder,
    Raising,
    Spy,
    oracle_of,
    png_bytes,
)
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    FakeBackend,
    doc,
    hits,
    make_backend,
    make_orchestrator,
)

pytestmark = pytest.mark.unit

LOCAL = "http://127.0.0.1:8000"
URL = "/v1/search/media"
N_DOCS = 4
SMALL_IMAGE = 4096
SMALL_VIDEO = 8192
THIRD_LEG = "ann_video_third:example_video_to_video_third"
WRIST_LEG = "ann_video_wrist:example_video_to_video_wrist"


def corpus() -> FakeBackend:
    docs = [doc(i, episode=i) for i in range(N_DOCS)]
    ids = tuple(d.segment_id for d in docs)
    return make_backend(
        docs, script={THIRD_LEG: hits(*ids), WRIST_LEG: hits(*ids), "bm25f": hits(*ids)}
    )


def small_media_config(tmp_path: Path) -> Path:
    """The repository's media configuration with small file limits (so the limit tests are fast)."""
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[3] / "configs" / "search" / "media_query.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw["limits"]["max_image_bytes"] = SMALL_IMAGE
    raw["limits"]["max_video_bytes"] = SMALL_VIDEO
    path = tmp_path / "media_query.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return path


class Rig:
    """The pieces of one app under test."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.backend = corpus()
        self.embedder = AlignedImageText()
        self.decoder = FakeDecoder()
        self.media_config = small_media_config(tmp_path)

    def app(
        self,
        *,
        parser: Any = None,
        policy: TrustPolicy | None = None,
        providers_yaml: str = PROVIDERS_YAML,
        allow_api: bool = False,
        media: MediaSearchApiConfig | None = None,
        wiring: MediaSearchWiring | None = None,
        api_config: ApiConfig | None = None,
        embedder: Any = None,
        sink: MemorySink | None = None,
    ) -> FastAPI:
        providers = self.tmp_path / "providers.yaml"
        providers.write_text(providers_yaml, encoding="utf-8")
        settings = Settings(
            data_dir=self.tmp_path / "data",
            providers_config_path=providers,
            allow_api=allow_api,
        )
        orchestrator = make_orchestrator(
            self.backend, image_embedder=self.embedder, text_embedder=AlignedText()
        )
        media_cfg = media or MediaSearchApiConfig(media_config_path=self.media_config)
        service = MediaQueryService(
            load_media_config(media_cfg.media_config_path), decoder=self.decoder
        )
        wired = wiring or MediaSearchWiring(
            service=service,
            parser_factory=lambda: parser,
            policy=policy if policy is not None else TrustPolicy.fail_closed(),
            image_embedder=embedder or self.embedder,
        )
        config = api_config or ApiConfig(media=media_cfg)
        return create_app(
            settings,
            orchestrator=orchestrator,
            backend=self.backend,
            media_roots=[self.tmp_path / "lake"],
            config=config,
            media_search=wired,
            feedback_sink=sink,
        )


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


@pytest.fixture
def client_of() -> Iterator[Callable[..., TestClient]]:
    opened: list[TestClient] = []

    def build(app: FastAPI, **kwargs: Any) -> TestClient:
        client = TestClient(app, base_url=LOCAL, **kwargs)
        client.__enter__()
        opened.append(client)
        return client

    yield build
    for client in opened:
        client.__exit__(None, None, None)


def post_image(client: TestClient, data: bytes | None = None, **fields: str) -> Any:
    payload = png_bytes() if data is None else data
    return client.post(URL, files={"image": ("secret-name.png", payload, "image/png")}, data=fields)


def post_video(client: TestClient, data: bytes | None = None, **fields: str) -> Any:
    payload = MP4_MAGIC + b"clip-payload" if data is None else data
    return client.post(URL, files={"video": ("secret-clip.mp4", payload, "video/mp4")}, data=fields)


def problem(response: Any, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/problem+json")
    body: dict[str, Any] = response.json()
    assert body["code"] == code, body
    return body


# ----------------------------------------------------------------------------- the happy paths
def test_an_image_with_a_trusted_parse_answers_the_search_shape_plus_the_media_block(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    spy = Spy(oracle_of(RICH))
    client = client_of(rig.app(parser=spy, policy=ALL_HARD))
    response = post_image(client, top_k="3")
    assert response.status_code == 200, response.text
    body = response.json()
    assert response.headers["cache-control"] == "no-store"
    for key in ("query_id", "ranking_profile", "hits", "plan", "diagnostics", "timings_ms"):
        assert key in body, key  # the normal search response shape
    assert len(body["hits"]) == 3 and body["hits"][0]["rank"] == 1  # top_k=3
    media = body["media"]
    assert media["media"]["kind"] == "image" and media["media"]["n_frames"] == 1
    assert media["media"]["frame_labels"] == ["F00"]
    assert media["media"]["sha256"] == hashlib.sha256(png_bytes()).hexdigest()
    assert media["recorded"] is False
    parse = media["parse"]
    assert parse["status"] == "ok" and parse["fallback"] == "none"
    assert parse["fallback_reason"] is None and parse["parse"]["robot_model"] == "franka_panda"
    routes = {(d["element"], d["route"]) for d in parse["decisions"]}
    assert ("robot_model", "hard_filter") in routes
    filters = {(f["field"], f.get("eq")) for f in body["plan"]["hard_filters"]}
    assert ("params.robot_model", "franka_panda") in filters
    assert set(media["timings_ms"]) == {"decode", "embed", "parse", "search", "total"}
    # ER got the labelled frame, never the user's file name; the visual leg was queried
    assert [f.label for f in spy.requests[0].frames] == ["F00"]
    assert any(r.vector_key is not None for r in rig.backend.requests)
    # no query vector is echoed
    assert all("vector" not in q or q["vector"] is None for q in body["plan"]["vector_queries"])


def test_a_video_reports_the_failure_time_of_the_label_in_clip_seconds(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    client = client_of(rig.app(parser=Spy(oracle_of(RICH)), policy=ALL_HARD))
    response = post_video(client)
    assert response.status_code == 200, response.text
    media = response.json()["media"]
    assert media["media"]["kind"] == "video" and media["media"]["n_frames"] == 6
    assert media["media"]["frame_labels"] == [f"F0{i}" for i in range(6)]
    assert media["parse"]["parse"]["failure_frame"] == "F03"
    assert media["parse"]["failure_time_sec"] == pytest.approx(media["media"]["frame_times_sec"][3])
    assert media["parse"]["failure_time_sec"] == pytest.approx(3.0)


def test_the_default_policy_is_audit_only_so_nothing_but_the_visual_legs_filters(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    client = client_of(rig.app(parser=Spy(oracle_of(RICH))))  # fail-closed policy
    response = post_image(client)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["plan"]["hard_filters"] == [] and body["plan"]["soft_boosts"] == []
    assert body["media"]["parse"]["status"] == "ok"
    assert {d["route"] for d in body["media"]["parse"]["decisions"]} <= {"echo", "dropped"}


def test_the_text_and_the_camera_and_the_usecase_are_used(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    client = client_of(rig.app(parser=Spy(oracle_of(RICH))))
    response = post_image(client, text="show me videos", camera="both", usecase="qa_failure_triage")
    assert response.status_code == 200, response.text
    legs = {r.vector_key.value for r in rig.backend.requests if r.vector_key is not None}
    assert {"example_video_to_video_third", "example_video_to_video_wrist"} <= legs
    assert response.json()["media"]["parse"]["status"] == "ok"
    assert rig.backend.requests[0].plan.lexical_query is not None  # the text went to the router


def test_the_mock_tier_media_query_row_builds_the_parser_from_providers_yaml(
    rig: Rig, client_of: Callable[..., TestClient], tmp_path: Path
) -> None:
    yaml_text = PROVIDERS_YAML + "media_query: {tier: mock, provider: mock}\n"
    wiring = MediaSearchWiring(
        service=MediaQueryService(load_media_config(rig.media_config), decoder=rig.decoder),
        image_embedder=rig.embedder,
    )
    client = client_of(rig.app(providers_yaml=yaml_text, wiring=wiring))
    response = post_image(client)
    assert response.status_code == 200, response.text
    parse = response.json()["media"]["parse"]
    assert parse["status"] == "ok" and parse["parse"] is not None
    assert parse["fallback"] == "none"


# ----------------------------------------------------------------------------- fallbacks
def test_without_a_media_query_row_the_documented_safe_plan_runs_and_says_so(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    wiring = MediaSearchWiring(
        service=MediaQueryService(load_media_config(rig.media_config), decoder=rig.decoder),
        image_embedder=rig.embedder,
    )
    client = client_of(rig.app(wiring=wiring))  # no media_query row in providers.yaml
    response = post_image(client)
    assert response.status_code == 200, response.text
    media = response.json()["media"]["parse"]
    assert media["status"] == "unavailable" and media["fallback"] == "safe_plan"
    assert media["fallback_reason"] == "no_parser" and media["parse"] is None
    assert "parse: unavailable (no_parser)" in media["notes"]
    assert response.json()["plan"]["ranking_profile"]
    assert len(response.json()["hits"]) == N_DOCS


def test_the_api_tier_without_the_allow_flag_gives_the_safe_plan_and_no_call_is_sent(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    api_row = (
        f"media_query: {{tier: api, provider: gemini_api, model: {ER_MODEL_ID}, budget_usd: 1}}\n"
    )
    wiring = MediaSearchWiring(
        service=MediaQueryService(load_media_config(rig.media_config), decoder=rig.decoder),
        image_embedder=rig.embedder,
    )
    client = client_of(
        rig.app(providers_yaml=PROVIDERS_YAML + api_row, wiring=wiring, allow_api=False)
    )
    response = post_image(client)
    assert response.status_code == 200, response.text
    parse = response.json()["media"]["parse"]
    assert parse["status"] == "unavailable" and parse["fallback"] == "safe_plan"
    assert parse["fallback_reason"] == "api_not_allowed"
    ledger = rig.tmp_path / "data" / ".cache" / "api_ledger.jsonl"
    assert not ledger.exists() or ledger.read_text(encoding="utf-8").strip() == ""
    assert len(response.json()["hits"]) == N_DOCS


@pytest.mark.parametrize(
    ("parser", "reason"),
    [
        (Raising(StructuredOutputError("bad json", attempts=3)), "invalid_parse"),
        (Raising(RuntimeError("boom")), "parser_error"),
    ],
)
def test_an_invalid_or_failed_parse_falls_back_to_the_safe_plan(
    rig: Rig, client_of: Callable[..., TestClient], parser: Any, reason: str
) -> None:
    client = client_of(rig.app(parser=parser, policy=ALL_HARD))
    response = post_image(client)
    assert response.status_code == 200, response.text
    parse = response.json()["media"]["parse"]
    assert parse["status"] == "unavailable" and parse["fallback_reason"] == reason
    assert response.json()["plan"]["hard_filters"] == []
    assert parser.calls == 1
    assert len(response.json()["hits"]) == N_DOCS


def test_a_parser_that_cannot_be_built_is_the_safe_plan_not_an_error(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    def broken() -> Any:
        raise RuntimeError("no such provider")

    wiring = MediaSearchWiring(
        service=MediaQueryService(load_media_config(rig.media_config), decoder=rig.decoder),
        parser_factory=broken,
        image_embedder=rig.embedder,
    )
    client = client_of(rig.app(wiring=wiring))
    response = post_image(client)
    assert response.status_code == 200, response.text
    assert response.json()["media"]["parse"]["fallback_reason"] == "no_parser"


# ----------------------------------------------------------------------------- 422 / 503 bodies
def test_an_over_limit_image_is_422_media_too_large_before_anything_is_decoded(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    spy = Spy(oracle_of(RICH))
    client = client_of(rig.app(parser=spy, policy=ALL_HARD))
    big = png_bytes() + b"\x00" * SMALL_IMAGE
    body = problem(post_image(client, big), 422, "media_too_large")
    assert "MiB" in body["detail"] and "secret-name" not in json.dumps(body)
    assert rig.decoder.calls == [] and spy.requests == []
    exact = png_bytes() + b"\x00" * (SMALL_IMAGE - len(png_bytes()))
    assert post_image(client, exact).status_code == 200  # exactly at the limit is accepted


def test_an_over_limit_video_is_422_media_too_large(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    client = client_of(rig.app(parser=Spy(oracle_of(RICH))))
    problem(post_video(client, MP4_MAGIC + b"\x00" * SMALL_VIDEO), 422, "media_too_large")
    assert rig.decoder.calls == []


@pytest.mark.parametrize(
    "payload",
    [b"GIF89a" + b"\x00" * 64, b"plain text, not a picture", MP4_MAGIC + b"clip"],
)
def test_a_wrong_image_type_is_422_media_unsupported_type(
    rig: Rig, client_of: Callable[..., TestClient], payload: bytes
) -> None:
    spy = Spy(oracle_of(RICH))
    client = client_of(rig.app(parser=spy))
    # the declared content type says png; the magic bytes decide
    problem(post_image(client, payload), 422, "media_unsupported_type")
    assert spy.requests == [] and rig.decoder.calls == []


def test_a_wrong_video_type_is_422_media_unsupported_type(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    client = client_of(rig.app(parser=Spy(oracle_of(RICH))))
    problem(post_video(client, png_bytes()), 422, "media_unsupported_type")


def test_an_over_long_clip_is_422_media_too_long(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    rig.decoder.duration_sec = 30.5
    spy = Spy(oracle_of(RICH))
    client = client_of(rig.app(parser=spy))
    problem(post_video(client), 422, "media_too_long")
    assert spy.requests == []  # an input error never costs a call


def test_an_empty_file_is_422_media_missing(rig: Rig, client_of: Callable[..., TestClient]) -> None:
    client = client_of(rig.app(parser=Spy(oracle_of(RICH))))
    problem(post_image(client, b""), 422, "media_missing")
    problem(post_video(client, b""), 422, "media_missing")


def test_no_file_and_two_files_are_typed_422s(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    client = client_of(rig.app(parser=Spy(oracle_of(RICH))))
    problem(client.post(URL, files={"text": (None, "only text")}), 422, "media_missing")
    both = client.post(
        URL,
        files={
            "image": ("a.png", png_bytes(), "image/png"),
            "video": ("b.mp4", MP4_MAGIC + b"x", "video/mp4"),
        },
    )
    problem(both, 422, "media_ambiguous")
    two = client.post(
        URL,
        files=[
            ("image", ("a.png", png_bytes(), "image/png")),
            ("image", ("b.png", png_bytes(seed=1), "image/png")),
        ],
    )
    problem(two, 422, "media_ambiguous")


def test_an_undecodable_upload_is_422_media_undecodable(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    class Broken(FakeDecoder):
        def decode_image(self, data: bytes, *, long_side_px: int) -> NDArray[np.uint8]:
            raise MediaUndecodableError("the image cannot be decoded")

    rig.decoder = Broken()
    client = client_of(rig.app(parser=Spy(oracle_of(RICH))))
    problem(post_image(client), 422, "media_undecodable")


def test_request_field_errors_are_typed_422s(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    client = client_of(rig.app(parser=Spy(oracle_of(RICH))))
    problem(post_image(client, usecase="no_such_preset"), 422, "unknown_usecase")
    problem(post_image(client, usecase="Not A Name!"), 422, "unknown_usecase")
    problem(post_image(client, top_k="0"), 422, "top_k_out_of_range")
    problem(post_image(client, top_k="100000"), 422, "top_k_out_of_range")
    problem(post_image(client, top_k="many"), 422, "invalid_request")
    problem(post_image(client, camera="side"), 422, "invalid_request")
    problem(post_image(client, rank="scene_discovery"), 422, "invalid_request")
    problem(post_image(client, text="x" * 5000), 422, "query_too_long")


def test_a_failing_embedder_is_503_media_embed_unavailable(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    class Failing(AlignedImageText):
        def embed_images(self, frames: Any) -> Any:
            raise RuntimeError("weights missing")

    rig.embedder = Failing()
    spy = Spy(oracle_of(RICH))
    client = client_of(rig.app(parser=spy))
    body = problem(post_image(client), 503, "media_embed_unavailable")
    assert "weights missing" not in json.dumps(body)
    assert spy.requests == []


def test_the_route_can_be_switched_off(rig: Rig, client_of: Callable[..., TestClient]) -> None:
    off = MediaSearchApiConfig(enabled=False, media_config_path=rig.media_config)
    client = client_of(rig.app(parser=Spy(oracle_of(RICH)), media=off))
    problem(post_image(client), 503, "media_search_unavailable")


def test_a_degraded_app_answers_the_index_code_of_the_other_search_routes(
    rig: Rig, tmp_path: Path, client_of: Callable[..., TestClient]
) -> None:
    def failing() -> Any:
        raise FileNotFoundError("no index")

    providers = tmp_path / "p2.yaml"
    providers.write_text(PROVIDERS_YAML, encoding="utf-8")
    app = create_app(
        Settings(data_dir=tmp_path / "data2", providers_config_path=providers),
        orchestrator_factory=failing,
        media_roots=[tmp_path / "lake"],
        config=ApiConfig(media=MediaSearchApiConfig(media_config_path=rig.media_config)),
        media_search=MediaSearchWiring(image_embedder=rig.embedder),
    )
    client = client_of(app)
    problem(post_image(client), 503, "index_unavailable")


# ----------------------------------------------------------------------------- guards and limits
def test_a_non_multipart_body_is_415_and_a_foreign_origin_or_host_is_403(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    spy = Spy(oracle_of(RICH))
    client = client_of(rig.app(parser=spy))
    problem(client.post(URL, json={"image": "x"}), 415, "unsupported_media_type")
    files = {"image": ("a.png", png_bytes(), "image/png")}
    problem(
        client.post(URL, files=files, headers={"Origin": "http://evil.example"}),
        403,
        "forbidden_origin",
    )
    problem(client.post(URL, files=files, headers={"Host": "evil.example"}), 403, "forbidden_host")
    assert spy.requests == [] and rig.decoder.calls == []


def test_the_body_limit_of_the_upload_path_is_its_own_and_the_others_keep_theirs(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    config = ApiConfig(
        max_body_bytes=2048,
        media=MediaSearchApiConfig(media_config_path=rig.media_config, max_body_bytes=64 * 1024),
    )
    client = client_of(rig.app(parser=Spy(oracle_of(RICH)), api_config=config))
    # 3 KiB of JSON is over the ordinary limit and still answered by the typed 413 as before
    big = {"query": "x" * 3000}
    problem(client.post("/v1/search", json=big), 413, "body_too_large")
    # the same size on the upload path is under ITS limit: it reaches the typed media check
    wide = png_bytes() + b"\x00" * (SMALL_IMAGE + 1000)
    problem(post_image(client, wide), 422, "media_too_large")
    # beyond the upload path's own limit it is the generic 413
    huge = png_bytes() + b"\x00" * (70 * 1024)
    problem(post_image(client, huge), 413, "body_too_large")


def test_the_derived_body_limit_follows_the_media_limits(rig: Rig) -> None:
    app = rig.app(parser=None)
    runtime = app.state.media_search
    assert runtime.body_limit() == 2 * SMALL_VIDEO + 1024 * 1024


# ----------------------------------------------------------------------------- privacy
def test_the_upload_is_not_recorded_logged_stored_or_echoed(
    rig: Rig,
    client_of: Callable[..., TestClient],
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    seen: list[bool] = []

    class Probe(AlignedImageText):
        def embed_images(self, frames: Any) -> Any:
            seen.append(recording_allowed())  # the query log is OFF while the upload is embedded
            return super().embed_images(frames)

    sink = MemorySink()

    rig.embedder = Probe()
    app = rig.app(parser=Raising(RuntimeError("boom")), policy=ALL_HARD, sink=sink)
    before = {p for p in tmp_path.rglob("*") if p.is_file()}
    with caplog.at_level(logging.DEBUG):
        client = client_of(app)
        data = png_bytes(seed=7)
        response = post_image(client, data, text="franka")
    assert response.status_code == 200, response.text
    assert seen == [False]
    assert sink.impression_calls == []  # no impression: a media query is not recorded
    control = client.post("/v1/search", json={"query": "show me videos", "top_k": 2})
    assert control.status_code == 200 and len(sink.impression_calls) == 1  # the sink is live
    after = {p for p in tmp_path.rglob("*") if p.is_file()}
    assert after - before == set()  # nothing was stored
    sha = hashlib.sha256(data).hexdigest()
    assert "secret-name" not in response.text and "secret-name" not in caplog.text
    assert data.hex()[:40] not in caplog.text and sha not in caplog.text
    assert response.json()["media"]["recorded"] is False


def test_the_privacy_notice_is_the_one_the_ui_shows() -> None:
    from robosearch.api.routes_ui import UI_INDEX, read_asset

    page = read_asset(UI_INDEX)
    assert page is not None
    assert MEDIA_PRIVACY_NOTICE in page.decode("utf-8")
    assert "Gemini API terms" in MEDIA_PRIVACY_NOTICE and "Google" in MEDIA_PRIVACY_NOTICE


def test_a_forced_profile_wins_and_an_unknown_one_is_a_typed_422_before_any_work(
    rig: Rig, client_of: Callable[..., TestClient]
) -> None:
    spy = Spy(oracle_of(RICH))
    client = client_of(rig.app(parser=spy, policy=ALL_HARD))
    default = post_image(client)
    assert default.status_code == 200, default.text
    assert default.json()["ranking_profile"] == "scene_discovery"
    forced = post_image(client, profile="sim_config_match")
    assert forced.status_code == 200, forced.text
    assert forced.json()["ranking_profile"] == "sim_config_match"
    # a forced profile beats a preset's profile (precedence: profile > preset > router > default)
    alone = post_image(client, usecase="dataset_curation")
    assert alone.status_code == 200, alone.text
    assert alone.json()["ranking_profile"] == "training_data_mining"
    both = post_image(client, usecase="dataset_curation", profile="sim_config_match")
    assert both.status_code == 200, both.text
    assert both.json()["ranking_profile"] == "sim_config_match"

    calls_before = len(spy.requests)
    decoded_before = len(rig.decoder.calls)
    for bad in ("no_such_profile", "", "x" * 200):
        body = problem(post_image(client, profile=bad), 422, "unknown_profile")
        assert "secret-name" not in json.dumps(body)
    assert len(spy.requests) == calls_before  # no ER call
    assert len(rig.decoder.calls) == decoded_before  # no decode, hence no embedding
