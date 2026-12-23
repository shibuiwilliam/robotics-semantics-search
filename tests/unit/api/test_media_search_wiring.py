"""Wiring of the media query (ADR-0023 D-11; task P7-D2): the lazily built parts, the trust-policy
loader, the parser builder, the default services bundle and the guarantee that no existing route
changed (digests of the OpenAPI document of every pre-existing path and schema)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Final

import pytest
import yaml
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, MediaSearchApiConfig
from robosearch.api.media_search import (
    MediaSearch,
    MediaSearchWiring,
    build_media_parser,
    default_trust_policy_path,
    load_trust_policy,
    read_media_file,
)
from robosearch.providers.gemini_robotics import GeminiRobotics
from robosearch.providers.mock_er import MockEmbodiedReasoner
from robosearch.schemas import ER_MODEL_ID, TrustPolicy
from robosearch.search.media_query import (
    MediaMissingError,
    MediaQueryService,
    MediaTooLargeError,
    MediaUnsupportedTypeError,
    load_media_config,
)
from robosearch.settings import Settings, load_providers_config
from tests.unit.api.phase3_support import PROVIDERS_YAML, make_settings
from tests.unit.api.test_media_search_routes import small_media_config
from tests.unit.search.test_media_query import MP4_MAGIC, FakeDecoder, png_bytes

pytestmark = pytest.mark.unit

REPO: Final[Path] = Path(__file__).resolve().parents[3]
BASELINE: Final[Path] = Path(__file__).with_name("openapi_baseline.json")
MEDIA_PATH: Final[str] = "/v1/search/media"
ER_FIXTURES: Final[Path] = REPO / "tests" / "fixtures" / "er"
LOCAL: Final[str] = "http://127.0.0.1:8000"


def digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


# ----------------------------------------------------------------------------- no regression
def test_every_existing_path_and_schema_of_the_openapi_document_is_unchanged(
    tmp_path: Path,
) -> None:
    """The baseline (generated before the media route existed) pins one digest per pre-existing
    path item and per component schema: the new route may add its own and nothing else."""
    baseline: dict[str, dict[str, str]] = json.loads(BASELINE.read_text(encoding="utf-8"))
    app = create_app(Settings(data_dir=tmp_path / "data"), media_roots=[tmp_path])
    doc: dict[str, Any] = app.openapi()
    paths: dict[str, Any] = doc["paths"]
    schemas: dict[str, Any] = doc.get("components", {}).get("schemas", {})
    assert {p: digest(paths[p]) for p in baseline["paths"]} == baseline["paths"]
    assert {n: digest(schemas[n]) for n in baseline["schemas"]} == baseline["schemas"]
    assert set(paths) - set(baseline["paths"]) == {MEDIA_PATH}
    added = set(schemas) - set(baseline["schemas"])
    assert "MediaSearchResponseBody" in added
    assert all(name.startswith(("Media", "Body_")) for name in added), added


def test_the_new_path_documents_a_multipart_upload_and_the_typed_errors(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "data"), media_roots=[tmp_path])
    op: dict[str, Any] = app.openapi()["paths"][MEDIA_PATH]["post"]
    schema = op["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert set(schema["properties"]) == {
        "image",
        "video",
        "text",
        "usecase",
        "profile",
        "top_k",
        "camera",
    }
    assert {"413", "415", "422", "503"} <= set(op["responses"])
    ref = op["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert ref.endswith("/MediaSearchResponseBody")


def test_importing_the_media_route_loads_no_renderer_model_or_google_package() -> None:
    forbidden = ("mujoco", "torch", "transformers", "google.genai", "cv2")
    code = (
        "import sys\n"
        "import robosearch.api.app, robosearch.api.routes_media_search\n"
        f"bad = [m for m in {forbidden!r} if m in sys.modules]\n"
        "print(bad)\n"
    )
    import subprocess

    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    ).stdout.strip()
    assert out == "[]"


# ----------------------------------------------------------------------------- trust policy
def test_a_missing_policy_file_is_none_the_fail_closed_state(tmp_path: Path) -> None:
    assert load_trust_policy(tmp_path / "absent.yaml") is None
    assert default_trust_policy_path().name == "trust_policy.yaml"


def test_an_invalid_or_unreadable_policy_is_none(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 1\nmodel: x\n", encoding="utf-8")
    assert load_trust_policy(bad) is None
    junk = tmp_path / "junk.yaml"
    junk.write_text("::: [not yaml", encoding="utf-8")
    assert load_trust_policy(junk) is None
    assert load_trust_policy(tmp_path) is None  # a directory is an OSError


def test_a_valid_policy_loads_and_one_measured_on_another_model_does_not() -> None:
    sample = ER_FIXTURES / "trust_policy.yaml"
    policy = load_trust_policy(sample)
    assert isinstance(policy, TrustPolicy) and policy.version == 1
    assert load_trust_policy(sample, model=policy.model) == policy
    assert load_trust_policy(sample, model="some-other-model") is None
    closed = load_trust_policy(ER_FIXTURES / "trust_policy_fail_closed.yaml")
    assert closed is not None and closed.version == 0


# ----------------------------------------------------------------------------- parser builder
def providers_with(tmp_path: Path, row: str) -> Settings:
    path = tmp_path / "providers.yaml"
    path.write_text(PROVIDERS_YAML + row, encoding="utf-8")
    return Settings(data_dir=tmp_path / "data", providers_config_path=path)


def test_no_row_means_no_parser_a_mock_row_the_mock_and_an_api_row_the_guarded_gemini(
    tmp_path: Path,
) -> None:
    none = providers_with(tmp_path, "")
    assert build_media_parser(none) is None
    mock = providers_with(tmp_path, "media_query: {tier: mock, provider: mock}\n")
    parser = build_media_parser(mock)
    assert isinstance(parser, MockEmbodiedReasoner) and parser.info.task == "media_query"
    api = providers_with(
        tmp_path,
        f"media_query: {{tier: api, provider: gemini_api, model: {ER_MODEL_ID}, budget_usd: 1}}\n",
    )
    built = build_media_parser(api, load_providers_config(api.providers_config_path))
    assert isinstance(built, GeminiRobotics)  # nothing was sent: no key, no network, no SDK
    assert not api.api_ledger_path.exists()


def test_the_runtime_builds_everything_lazily_and_once(tmp_path: Path) -> None:
    runtime = MediaSearch(providers_with(tmp_path, "media_query: {tier: mock, provider: mock}\n"))
    assert runtime._service is None and not runtime._parser_built  # pyright: ignore[reportPrivateUsage]
    assert runtime.service() is runtime.service()
    parser = runtime._get_parser()  # pyright: ignore[reportPrivateUsage]
    assert parser is runtime._get_parser()  # pyright: ignore[reportPrivateUsage]
    runtime.close()
    assert runtime._parser is None  # pyright: ignore[reportPrivateUsage]


def test_the_body_limit_falls_back_to_none_when_the_media_config_is_unreadable(
    tmp_path: Path,
) -> None:
    config = MediaSearchApiConfig(media_config_path=tmp_path / "missing.yaml")
    assert MediaSearch(Settings(data_dir=tmp_path), config).body_limit() is None
    explicit = MediaSearchApiConfig(max_body_bytes=123, media_config_path=tmp_path / "missing.yaml")
    assert MediaSearch(Settings(data_dir=tmp_path), explicit).body_limit() == 123
    with pytest.raises(ValueError, match="max_body_bytes"):
        MediaSearchApiConfig(max_body_bytes=0)


# ----------------------------------------------------------------------------- default services
def test_the_default_services_carry_the_embedder_the_orchestrator_was_built_with(
    tmp_path: Path,
) -> None:
    """The route embeds with ``Services.image_embedder`` (mock ``video_embed``, dims 8) and the
    index manifest accepts it: a media search over the real local backend works end to end."""
    settings = make_settings(tmp_path)
    media_cfg = MediaSearchApiConfig(media_config_path=small_media_config(tmp_path))
    service = MediaQueryService(
        load_media_config(media_cfg.media_config_path), decoder=FakeDecoder()
    )
    app = create_app(
        settings,
        media_roots=[],
        config=ApiConfig(media=media_cfg),
        media_search=MediaSearchWiring(service=service, parser_factory=lambda: None),
    )
    with TestClient(app, base_url=LOCAL) as client:
        state = app.state.robosearch
        assert state.services.image_embedder is not None
        response = client.post(
            MEDIA_PATH, files={"image": ("x.png", png_bytes(), "image/png")}, data={"top_k": "2"}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["media"]["parse"]["fallback_reason"] == "no_parser"
        # the visual leg ran against the real local backend with the manifest-checked embedder
        legs = {leg["leg_id"]: leg["status"] for leg in body["diagnostics"]["legs"]}
        assert legs == {"ann_video_third:example_video_to_video_third": "ok"}


# ----------------------------------------------------------------------------- the CLI's reader
def test_read_media_file_sniffs_the_kind_and_limits_before_reading_all(tmp_path: Path) -> None:
    config = load_media_config(small_media_config(tmp_path))
    image = tmp_path / "a.bin"
    image.write_bytes(png_bytes())
    assert read_media_file(image, config).image == png_bytes()
    clip = tmp_path / "c.bin"
    clip.write_bytes(MP4_MAGIC + b"clip")
    assert read_media_file(clip, config).video == MP4_MAGIC + b"clip"
    assert read_media_file(clip, config).image is None
    huge = tmp_path / "huge.png"
    huge.write_bytes(png_bytes() + b"\x00" * 10_000)
    with pytest.raises(MediaTooLargeError):
        read_media_file(huge, config)
    unknown = tmp_path / "t.txt"
    unknown.write_bytes(b"hello")
    with pytest.raises(MediaUnsupportedTypeError):
        read_media_file(unknown, config)
    empty = tmp_path / "e.bin"
    empty.write_bytes(b"")
    with pytest.raises(MediaMissingError):
        read_media_file(empty, config)
    with pytest.raises(OSError):
        read_media_file(tmp_path, config)


def test_the_small_media_config_is_only_the_limits_of_the_repository_one(tmp_path: Path) -> None:
    ours = yaml.safe_load(small_media_config(tmp_path).read_text(encoding="utf-8"))
    repo = yaml.safe_load(
        (REPO / "configs" / "search" / "media_query.yaml").read_text(encoding="utf-8")
    )
    ours["limits"] = repo["limits"]
    assert ours == repo
