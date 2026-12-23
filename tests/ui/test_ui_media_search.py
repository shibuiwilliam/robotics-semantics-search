"""Browser test of the media upload control (ADR-0023 D-11; PLAN P7-D2): a real Chromium against a
real server on 127.0.0.1 over the planted two-episode corpus of ``tests/ui/support.py``.

The page shows the privacy notice next to the upload control; a chosen file turns the search into a
multipart ``POST /v1/search/media`` (and "Clear file" back into the JSON ``POST /v1/search``); an
oversize file or a parameter filter is refused on the page before anything is sent. The decoder and
ER are test doubles (no ffmpeg, no network); the embedder and the index are the planted ones.

SKIPS when Playwright or its browser binaries are not installed (nothing is downloaded here);
``RS_UI_BROWSER_EXECUTABLE`` names another already installed Chromium. The browser resolves no
host name, so the page cannot reach the network (invariant 13).
"""

from __future__ import annotations

import os
import re
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, DtwServingConfig, LtrServingConfig
from robosearch.api.media_search import MEDIA_PRIVACY_NOTICE, MediaSearchWiring
from robosearch.search.media_query import MediaQueryService
from tests.ui.support import plant_corpus, running
from tests.unit.search.test_media_query import (
    MP4_MAGIC,
    RICH,
    FakeDecoder,
    Spy,
    oracle_of,
    png_bytes,
)

if TYPE_CHECKING:
    from playwright.sync_api import Browser, FilePayload

pytestmark = pytest.mark.ui

EXECUTABLE_ENV: Final[str] = "RS_UI_BROWSER_EXECUTABLE"
_NOT_INSTALLED: Final[str] = "Executable doesn't exist"
_SLOW_MS: Final[float] = 20_000


@pytest.fixture(scope="module")
def chromium() -> Generator[Browser]:
    sync_api = pytest.importorskip("playwright.sync_api")
    executable = os.environ.get(EXECUTABLE_ENV) or None
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(
                executable_path=executable,
                args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"],
            )
        except sync_api.Error as exc:
            if executable is None and _NOT_INSTALLED in str(exc):
                pytest.skip(
                    "Playwright's browser binaries are not installed "
                    "(`uv run playwright install chromium`; the tests download nothing)"
                )
            raise
        try:
            yield browser
        finally:
            browser.close()


def test_the_upload_control_sends_a_multipart_media_search_and_shows_the_notice(
    chromium: Browser, tmp_path: Path
) -> None:
    from playwright.sync_api import expect

    settings = plant_corpus(tmp_path)
    spy = Spy(oracle_of(RICH))
    config = ApiConfig(ltr=LtrServingConfig(enabled=False), dtw=DtwServingConfig(enabled=False))
    app = create_app(
        settings,
        config=config,
        media_search=MediaSearchWiring(
            service=MediaQueryService(decoder=FakeDecoder()), parser_factory=lambda: spy
        ),
    )
    done = re.compile(r"(\d+ results|No results)\.")
    context = chromium.new_context()
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    image: FilePayload = {
        "name": "secret-name.png",
        "mimeType": "image/png",
        "buffer": png_bytes(),
    }
    try:
        with running(app) as port:
            page.goto(f"http://127.0.0.1:{port}/ui/")
            expect(page.locator("#media-notice")).to_have_text(MEDIA_PRIVACY_NOTICE)
            expect(page.locator("#media-clear")).to_be_hidden()

            # a chosen image: multipart POST /v1/search/media, the result list and the summary
            page.set_input_files("#media-file", image)
            expect(page.locator("#media-clear")).to_be_visible()
            page.select_option("#media-camera", "both")
            with page.expect_request(
                lambda r: r.method == "POST" and r.url.endswith("/v1/search/media"),
                timeout=_SLOW_MS,
            ) as info:
                page.click("#search-button")
            sent = info.value
            assert (sent.headers.get("content-type") or "").startswith("multipart/form-data")
            expect(page.locator("#status")).to_have_text(done, timeout=_SLOW_MS)
            summary = page.locator("#summary")
            expect(summary).to_contain_text("media: image (1 frame)")
            expect(summary).to_contain_text("not recorded for feedback")
            assert len(spy.requests) == 1 and [f.label for f in spy.requests[0].frames] == ["F00"]

            # a chosen ranking profile is sent with the upload as the form field `profile`
            page.select_option("#profile", "sim_config_match")
            with page.expect_request(
                lambda r: r.method == "POST" and r.url.endswith("/v1/search/media"),
                timeout=_SLOW_MS,
            ):
                page.click("#search-button")
            expect(page.locator("#status")).to_have_text(done, timeout=_SLOW_MS)
            # the server's answer proves the field arrived (the default would be another profile)
            expect(page.locator("#summary")).to_contain_text("profile sim_config_match")
            page.select_option("#profile", "")

            # an oversize file is refused on the page, before any upload
            big: FilePayload = {
                "name": "big.png",
                "mimeType": "image/png",
                "buffer": b"\x00" * (11 * 2**20),
            }
            page.set_input_files("#media-file", big)
            page.click("#search-button")
            expect(page.locator("#status")).to_contain_text("larger than 10 MiB")
            assert len(spy.requests) == 2

            # clearing the file returns to the ordinary JSON search
            page.click("#media-clear")
            expect(page.locator("#media-clear")).to_be_hidden()
            page.fill("#query", "alpha")
            with page.expect_request(
                lambda r: r.method == "POST" and r.url.endswith("/v1/search"), timeout=_SLOW_MS
            ) as plain:
                page.click("#search-button")
            assert plain.value.post_data_json == {"query": "alpha", "top_k": 10}
            expect(page.locator("#status")).to_have_text(done, timeout=_SLOW_MS)
    finally:
        context.close()
    assert errors == []


@pytest.mark.parametrize(
    ("name", "mime_type", "field"),
    [
        ("clip.mp4", "video/mp4", "video"),
        ("clip.MP4", "", "video"),  # a valid MP4 whose type the browser does not report
        ("clip.m4v", "application/octet-stream", "video"),
        ("Clip.MOV", "", "video"),
        ("photo.png", "image/png", "image"),
        ("photo.png", "", "image"),
        ("looks-like.mp4", "image/png", "image"),  # an image type is never overridden by the name
    ],
)
def test_the_multipart_field_follows_the_type_or_the_video_extension(
    chromium: Browser, tmp_path: Path, name: str, mime_type: str, field: str
) -> None:
    from playwright.sync_api import expect

    settings = plant_corpus(tmp_path)
    spy = Spy(oracle_of(RICH))
    decoder = FakeDecoder()
    config = ApiConfig(ltr=LtrServingConfig(enabled=False), dtw=DtwServingConfig(enabled=False))
    app = create_app(
        settings,
        config=config,
        media_search=MediaSearchWiring(
            service=MediaQueryService(decoder=decoder), parser_factory=lambda: spy
        ),
    )
    payload: FilePayload = {
        "name": name,
        "mimeType": mime_type,
        "buffer": MP4_MAGIC + b"\x00" * 64 if field == "video" else png_bytes(),
    }
    context = chromium.new_context()
    page = context.new_page()
    try:
        with running(app) as port:
            page.goto(f"http://127.0.0.1:{port}/ui/")
            page.set_input_files("#media-file", payload)
            page.click("#search-button")
            # a video sent in the `image` field (or the reverse) is refused with a 422 by the server
            expect(page.locator("#status")).to_have_text(
                re.compile(r"(\d+ results|No results)\."), timeout=_SLOW_MS
            )
    finally:
        context.close()
    assert decoder.calls == ["clip" if field == "video" else "image"], (name, mime_type)
