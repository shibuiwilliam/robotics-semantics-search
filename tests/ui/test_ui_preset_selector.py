"""Browser test of the use-case preset selector (ADR-0021 D-10; PLAN P6-D1): a real Chromium
against a real server on 127.0.0.1 over the planted two-episode corpus of ``tests/ui/support.py``.

The selector is filled from ``GET /v1/usecases`` (the repository presets, in name order) after
the default "none"; a search with a preset sends ``usecase`` and shows the applied preset in the
summary; back on "none" the request carries no ``usecase`` (today's behaviour) and the Results
field shows its value from before the first preset again, unless the user edited it after a
preset wrote its ``top_k``.

SKIPS when Playwright or its browser binaries are not installed (nothing is downloaded here);
``RS_UI_BROWSER_EXECUTABLE`` names another already installed Chromium. The browser resolves no
host name, so the page cannot reach the network (invariant 13).
"""

from __future__ import annotations

import os
import re
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pytest

from robosearch.search.usecases import default_usecases
from tests.ui.support import make_app, plant_corpus, running

if TYPE_CHECKING:
    from playwright.sync_api import Browser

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


def test_the_preset_selector_sends_the_usecase(chromium: Browser, tmp_path: Path) -> None:
    from playwright.sync_api import expect

    settings = plant_corpus(tmp_path)
    done = re.compile(r"(\d+ results|No results)\.")
    names = list(default_usecases().names)
    context = chromium.new_context()
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

    def search_body(click: str) -> dict[str, Any]:
        """Click ``click`` and return the JSON body of the ``POST /v1/search`` it sends."""
        with page.expect_request(
            lambda r: r.method == "POST" and r.url.endswith("/v1/search"), timeout=_SLOW_MS
        ) as info:
            page.click(click)
        body = info.value.post_data_json
        assert isinstance(body, dict)
        return body  # pyright: ignore[reportUnknownVariableType]

    try:
        with running(make_app(settings)) as port:
            page.goto(f"http://127.0.0.1:{port}/ui/")
            options = page.locator("#usecase option")
            expect(options).to_have_count(1 + len(names), timeout=_SLOW_MS)
            assert options.evaluate_all("(nodes) => nodes.map((n) => n.value)") == ["", *names]
            assert page.input_value("#usecase") == ""  # default: none, today's behaviour
            initial_top_k = page.input_value("#top-k")
            assert initial_top_k == "10"

            preset = default_usecases().get("scene_browse")
            page.select_option("#usecase", preset.name)
            expect(page.locator("#usecase-description")).to_have_text(preset.description)
            assert page.input_value("#top-k") == str(preset.top_k)
            page.fill("#query", "alpha")
            sent = search_body("#search-button")
            assert sent == {"query": "alpha", "top_k": preset.top_k, "usecase": "scene_browse"}
            expect(page.locator("#status")).to_have_text(done, timeout=_SLOW_MS)
            expect(page.locator("#summary")).to_contain_text("usecase applied: scene_browse")

            page.select_option("#usecase", "")
            expect(page.locator("#usecase-description")).to_have_text("")
            assert page.input_value("#top-k") == initial_top_k  # restored on "none"
            sent = search_body("#search-button")
            assert sent == {"query": "alpha", "top_k": int(initial_top_k)}  # no usecase: as before
            expect(page.locator("#status")).to_have_text(done, timeout=_SLOW_MS)
            expect(page.locator("#summary")).to_contain_text("query id")
            expect(page.locator("#summary")).not_to_contain_text("usecase")

            # preset -> preset -> none restores the value from before the FIRST preset
            page.fill("#top-k", "7")
            page.select_option("#usecase", "scene_browse")
            page.select_option("#usecase", "device_recall")
            device = default_usecases().get("device_recall")
            assert page.input_value("#top-k") == str(device.top_k)
            page.select_option("#usecase", "")
            assert page.input_value("#top-k") == "7"

            # a value the user typed after a preset wrote its own is kept on "none"
            page.select_option("#usecase", "scene_browse")
            page.fill("#top-k", "12")
            page.select_option("#usecase", "")
            assert page.input_value("#top-k") == "12"
            page.select_option("#usecase", "scene_browse")  # and it is the one restored later
            page.select_option("#usecase", "")
            assert page.input_value("#top-k") == "12"
    finally:
        context.close()
    assert errors == []
