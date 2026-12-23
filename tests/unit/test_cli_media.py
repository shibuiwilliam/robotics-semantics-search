"""``robosearch search --media PATH`` (ADR-0023 D-11; task P7-D2).

Hermetic: ``build_default_services`` is replaced by services over a scripted backend with the
aligned mock image embedder; the decoder is the deterministic double of the L4 tests and ER is the
mock reasoner (patched into the runtime). No network, no ffmpeg, no model, no index on disk.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.api import media_search as ms
from robosearch.api.state import Services
from robosearch.cli import app
from robosearch.schemas import TrustPolicy
from robosearch.search.media_query import MediaConfig, MediaQueryService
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
    doc,
    hits,
    make_backend,
    make_orchestrator,
)

pytestmark = pytest.mark.unit

runner = CliRunner()
N_DOCS = 4


class Wiring:
    """What the patched pieces handed out."""

    def __init__(self) -> None:
        docs = [doc(i, episode=i) for i in range(N_DOCS)]
        ids = tuple(d.segment_id for d in docs)
        self.backend = make_backend(
            docs,
            script={
                "ann_video_third:example_video_to_video_third": hits(*ids),
                "ann_video_wrist:example_video_to_video_wrist": hits(*ids),
                "bm25f": hits(*ids),
            },
        )
        self.decoder = FakeDecoder()
        self.parser: Any = Spy(oracle_of(RICH))
        self.built: list[str] = []
        self.closed = 0

    def build(self, _settings: object, *, index_name: str, **_kwargs: object) -> Services:
        self.built.append(index_name)
        orchestrator = make_orchestrator(
            self.backend, image_embedder=AlignedImageText(), text_embedder=AlignedText()
        )

        def closed() -> None:
            self.closed += 1

        return Services(
            orchestrator, self.backend, closers=[closed], image_embedder=AlignedImageText()
        )


@pytest.fixture
def wiring(monkeypatch: pytest.MonkeyPatch) -> Iterator[Wiring]:
    wired = Wiring()
    real_service = MediaQueryService

    def service(config: MediaConfig) -> MediaQueryService:
        return real_service(config, decoder=wired.decoder)

    monkeypatch.setattr("robosearch.api.state.build_default_services", wired.build)
    monkeypatch.setattr(ms, "MediaQueryService", service)

    def parser(_settings: object, _providers: object = None) -> Any:
        return wired.parser

    def policy(*_args: object, **_kwargs: object) -> TrustPolicy:
        return ALL_HARD

    monkeypatch.setattr(ms, "build_media_parser", parser)
    monkeypatch.setattr(ms, "load_trust_policy", policy)
    yield wired


def run(*argv: str) -> Any:
    return runner.invoke(app, list(argv), env={"COLUMNS": "200"})


def image_file(tmp_path: Path, data: bytes | None = None) -> Path:
    path = tmp_path / "upload.bin"
    path.write_bytes(png_bytes() if data is None else data)
    return path


def error_lines(stderr: str) -> list[str]:
    return [ln for ln in stderr.splitlines() if ln.startswith("error:")]


def test_help_lists_the_media_options() -> None:
    result = run("search", "--help")
    assert result.exit_code == 0
    for option in ("--media", "--camera", "--usecase", "--profile", "--json"):
        assert option in result.stdout, option


def test_search_help_lists_the_profile_choices_and_a_bad_one_names_them() -> None:
    # --profile became a plain string (so --media can forward it): the choices stay in the help
    from robosearch.schemas.ltr import RankingProfile

    result = run("search", "--help")
    assert result.exit_code == 0
    for profile in RankingProfile:
        assert profile.value in result.stdout, profile.value
    bad = run("search", "alpha", "--profile", "no_such_profile")
    assert bad.exit_code == 2
    assert "invalid value for --profile" in bad.stderr
    for profile in RankingProfile:
        assert profile.value in bad.stderr


def test_a_media_search_prints_the_table_and_the_parsed_plan_summary(
    wiring: Wiring, tmp_path: Path
) -> None:
    result = run("search", "--media", str(image_file(tmp_path)), "--top-k", "3")
    assert result.exit_code == 0, result.output
    out = result.stdout
    assert "segment_id" in out and "legs:" in out  # the usual table
    assert "media: image" in out and "frames=1" in out
    assert "parse: ok (no fallback)" in out
    assert "robot_model=franka_panda" in out
    assert "robot_model=franka_panda: hard_filter -> hard_filter" in out
    assert wiring.built == ["default"] and wiring.closed == 1
    assert len(wiring.parser.requests) == 1
    assert [f.label for f in wiring.parser.requests[0].frames] == ["F00"]


def test_the_json_output_is_the_search_payload_plus_the_media_block(
    wiring: Wiring, tmp_path: Path
) -> None:
    result = run("search", "--media", str(image_file(tmp_path)), "--json", "--camera", "both")
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert {"query_id", "hits", "plan", "legs", "timings_ms", "media"} <= set(data)
    media = data["media"]
    assert media["media"]["kind"] == "image" and media["recorded"] is False
    assert media["parse"]["status"] == "ok" and media["parse"]["fallback"] == "none"
    assert all(q.get("vector") is None for q in data["plan"]["vector_queries"])
    legs = {r.vector_key.value for r in wiring.backend.requests if r.vector_key is not None}
    assert {"example_video_to_video_third", "example_video_to_video_wrist"} <= legs


def test_a_clip_and_optional_text_use_the_same_service(wiring: Wiring, tmp_path: Path) -> None:
    clip = image_file(tmp_path, MP4_MAGIC + b"clip-payload")
    result = run("search", "show me videos", "--media", str(clip), "--json")
    assert result.exit_code == 0, result.output
    media = json.loads(result.stdout)["media"]
    assert media["media"]["kind"] == "video" and media["media"]["n_frames"] == 6
    assert media["parse"]["failure_time_sec"] == pytest.approx(3.0)
    assert "show me videos" not in wiring.parser.requests[0].prompt  # the text never goes to ER


def test_a_failed_parse_prints_the_safe_plan_and_its_reason(wiring: Wiring, tmp_path: Path) -> None:
    wiring.parser = Raising(RuntimeError("boom"))
    result = run("search", "--media", str(image_file(tmp_path)))
    assert result.exit_code == 0, result.output
    assert "parse: unavailable, fallback=safe_plan reason=parser_error" in result.stdout


def test_without_a_parser_the_summary_says_no_parser(wiring: Wiring, tmp_path: Path) -> None:
    wiring.parser = None
    result = run("search", "--media", str(image_file(tmp_path)))
    assert result.exit_code == 0, result.output
    assert "reason=no_parser" in result.stdout


def test_input_errors_exit_1_with_the_typed_code_before_the_index_is_opened(
    wiring: Wiring, tmp_path: Path
) -> None:
    gif = image_file(tmp_path, b"GIF89a" + b"\x00" * 64)
    result = run("search", "--media", str(gif))
    assert error_lines(result.stderr) == [
        "error: media_unsupported_type: an image must be jpeg/png/webp, a video an mp4"
    ]
    assert result.exit_code == 1
    assert wiring.built == [] and wiring.parser.requests == []
    empty = run("search", "--media", str(image_file(tmp_path, b"")))
    assert empty.exit_code == 1 and error_lines(empty.stderr)[0].startswith("error: media_missing:")
    missing = run("search", "--media", str(tmp_path / "nope.png"))
    assert missing.exit_code == 1
    assert error_lines(missing.stderr) == ["error: cannot read the media file: FileNotFoundError"]
    assert str(tmp_path) not in missing.stderr


def test_an_oversize_file_is_refused_with_media_too_large(
    wiring: Wiring, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = image_file(tmp_path, png_bytes() + b"\x00" * (11 * 1024 * 1024))
    result = run("search", "--media", str(big))
    assert result.exit_code == 1
    assert error_lines(result.stderr)[0].startswith("error: media_too_large:")
    assert wiring.built == []


def test_an_unknown_usecase_is_one_error_line(wiring: Wiring, tmp_path: Path) -> None:
    result = run("search", "--media", str(image_file(tmp_path)), "--usecase", "no_such_preset")
    assert result.exit_code == 1
    assert error_lines(result.stderr)[0].startswith("error: unknown usecase 'no_such_preset'")
    assert wiring.closed == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--max-per-episode", "1"],
        ["--exclude-same-episode"],
        ["--camera", "side"],
    ],
)
def test_incompatible_or_invalid_options_are_usage_errors(
    wiring: Wiring, tmp_path: Path, extra: list[str]
) -> None:
    result = run("search", "--media", str(image_file(tmp_path)), *extra)
    assert result.exit_code == 2
    assert wiring.built == []


def test_a_forced_profile_is_passed_to_the_media_search(wiring: Wiring, tmp_path: Path) -> None:
    upload = str(image_file(tmp_path))
    plain = run("search", "--media", upload, "--json")
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.stdout)["ranking_profile"] == "scene_discovery"
    forced = run("search", "--media", upload, "--json", "--profile", "Sim_Config_Match")
    assert forced.exit_code == 0, forced.output
    assert json.loads(forced.stdout)["ranking_profile"] == "sim_config_match"
    both = run(
        "search", "--media", upload, "--json", "--usecase", "dataset_curation",
        "--profile", "sim_config_match",
    )  # fmt: skip
    assert both.exit_code == 0, both.output
    assert json.loads(both.stdout)["ranking_profile"] == "sim_config_match"


def test_an_unknown_profile_with_media_exits_1_before_any_parse(
    wiring: Wiring, tmp_path: Path
) -> None:
    result = run("search", "--media", str(image_file(tmp_path)), "--profile", "no_such_profile")
    assert result.exit_code == 1
    assert error_lines(result.stderr)[0].startswith("error: unknown_profile: ")
    assert wiring.parser.requests == [] and wiring.decoder.calls == []
    assert wiring.closed == 1


def test_an_invalid_profile_without_media_is_still_a_usage_error() -> None:
    result = run("search", "some query", "--profile", "no_such_profile")
    assert result.exit_code == 2
    assert "invalid value for --profile" in result.stderr


def test_search_without_a_query_or_media_is_still_a_usage_error() -> None:
    assert run("search").exit_code == 2
