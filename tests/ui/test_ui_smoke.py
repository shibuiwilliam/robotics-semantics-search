"""Browser smoke tests of the web UI (PLAN P4-05): a real Chromium against a real server on
127.0.0.1 with a planted corpus and the real feedback log.

They SKIP when Playwright or its browser binaries are not installed; nothing is ever downloaded
here (``uv run playwright install chromium`` does that, on the developer's decision).
``RS_UI_BROWSER_EXECUTABLE`` names another already installed Chromium to run them with.

The browser resolves no host name except ``foreign.test`` (mapped to 127.0.0.1, to meet the
loopback ``Host`` guard), so the page cannot reach the network (invariant 13).
"""

from __future__ import annotations

import os
import re
import zipfile
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

from robosearch.settings import Settings
from tests.ui.support import (
    HOSTILE_EN,
    HOSTILE_JA,
    SEGMENT_BARE,
    SEGMENT_VIDEO,
    logged_events,
    make_app,
    plant_corpus,
    running,
)

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Route

pytestmark = pytest.mark.ui

EXECUTABLE_ENV: Final[str] = "RS_UI_BROWSER_EXECUTABLE"
_NOT_INSTALLED: Final[str] = "Executable doesn't exist"
_SLOW_MS: Final[float] = 20_000
_H264: Final[str] = 'video/mp4; codecs="avc1.42E01E"'
_WATCH_CSP: Final[str] = (
    "document.addEventListener('securitypolicyviolation',"
    " (e) => console.error('CSP violation ' + e.violatedDirective + ' ' + e.blockedURI));"
)


@pytest.fixture(scope="module")
def chromium() -> Generator[Browser]:
    sync_api = pytest.importorskip("playwright.sync_api")
    executable = os.environ.get(EXECUTABLE_ENV) or None
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(
                executable_path=executable,
                args=[
                    "--host-resolver-rules=MAP foreign.test 127.0.0.1, MAP * ~NOTFOUND, "
                    "EXCLUDE 127.0.0.1"
                ],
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


class Watched:
    """A fresh page that remembers its errors and every URL it asked for."""

    def __init__(self, browser: Browser) -> None:
        self.context = browser.new_context()
        self.context.add_init_script(_WATCH_CSP)
        self.page: Page = self.context.new_page()
        self.errors: list[str] = []
        self.requests: list[str] = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on(
            "console",
            lambda message: self.errors.append(message.text) if message.type == "error" else None,
        )
        self.context.on("request", lambda request: self.requests.append(request.url))


@pytest.fixture
def watched(chromium: Browser) -> Generator[Watched]:
    one = Watched(chromium)
    try:
        yield one
    finally:
        one.context.close()


@pytest.fixture
def corpus(tmp_path: Path) -> Settings:
    return plant_corpus(tmp_path)


def search(page: Page, query: str) -> None:
    from playwright.sync_api import expect

    page.fill("#query", query)
    page.click("#search-button")
    expect(page.locator("#status")).to_have_text(re.compile(r"\d+ results\."), timeout=_SLOW_MS)


def test_search_play_bookmark_export_reach_the_feedback_log(
    watched: Watched, corpus: Settings
) -> None:
    from playwright.sync_api import expect

    page = watched.page
    with running(make_app(corpus)) as port:
        base = f"http://127.0.0.1:{port}"
        page.goto(f"{base}/ui")
        expect(page).to_have_url(f"{base}/ui/")
        expect(page.locator("#feedback-banner")).to_contain_text(
            "cannot be used for training", timeout=_SLOW_MS
        )
        expect(page.locator("#server-banner")).to_be_hidden()

        search(page, "alpha")
        expect(page.locator("#results > li")).to_have_count(2)
        expect(page.locator("#summary")).to_contain_text("RRF order")
        card = page.locator(f'li[data-segment-id="{SEGMENT_VIDEO}"]')
        bare = page.locator(f'li[data-segment-id="{SEGMENT_BARE}"]')
        query_id = card.get_attribute("data-query-id")

        # server strings are text, never markup
        expect(card).to_contain_text(HOSTILE_EN, timeout=_SLOW_MS)
        expect(card).to_contain_text(HOSTILE_JA)
        expect(page.locator("#results img, #results script, #results b, #results a")).to_have_count(
            0
        )
        assert page.evaluate("() => window.injected === undefined")

        # a segment without video: telemetry and ratings only
        expect(bare).to_contain_text("not rendered", timeout=_SLOW_MS)
        expect(bare.locator('button[data-action="play"]')).to_have_count(0)
        bare.get_by_role("button", name="Telemetry").click()
        plot = page.locator("#plot")
        expect(plot).to_have_attribute("data-state", "ready", timeout=_SLOW_MS)
        expect(plot).to_have_attribute("data-samples", "100")
        expect(page.locator("#video")).to_be_hidden()

        # play: the byte-range media route, dwell of at least 2 s inside the segment
        assert page.evaluate("(type) => document.createElement('video').canPlayType(type)", _H264)
        assert logged_events(corpus) == []
        with page.expect_response(re.compile(r"/video/wrist_cam$")) as video_response:
            card.get_by_role("button", name="Play (wrist)").click()
        assert video_response.value.status == 206
        expect(plot).to_have_attribute("data-state", "ready", timeout=_SLOW_MS)
        played = card.locator('.feedback-line[data-action="play"]')
        expect(played).to_have_attribute("data-state", "done", timeout=_SLOW_MS)
        expect(page.locator("#loop")).not_to_be_checked()  # ADR-0008: looping inflates plays
        wait_until(page, f"{VIDEO}.paused")  # it stops at the end of [1.0, 3.0]
        position = page.evaluate("() => document.getElementById('video').currentTime")
        assert 3.0 <= position < 3.5, position

        card.get_by_role("button", name="Bookmark").click()
        bookmarked = card.locator('.feedback-line[data-action="bookmark"]')
        expect(bookmarked).to_have_attribute("data-state", "done", timeout=_SLOW_MS)
        expect(card.get_by_role("button", name="Bookmarked")).to_be_disabled()
        card.get_by_role("button", name="Mark for export").click()
        exported = card.locator('.feedback-line[data-action="export"]')
        expect(exported).to_have_attribute("data-state", "done", timeout=_SLOW_MS)
        expect(exported).to_contain_text("recorded")

        events = logged_events(corpus)  # durable before the response
        assert sorted(e.action.value for e in events) == ["bookmark", "export", "play"]
        assert {(e.query_id, e.segment_id) for e in events} == {(query_id, SEGMENT_VIDEO)}
        assert len({e.event_id for e in events}) == 3
        [play] = [e for e in events if e.action.value == "play"]
        assert play.watched_sec is not None and 2.0 <= play.watched_sec < 4.0
        assert all(e.client_timestamp is not None for e in events)

        # a Japanese query: a new result list with its own query id
        search(page, "ベータ")
        expect(page.locator("#results > li")).to_have_count(2)
        assert card.get_attribute("data-query-id") != query_id
        expect(page.locator("#viewer")).to_be_hidden()

        assert all(url.startswith((f"{base}/", "data:")) for url in watched.requests), (
            watched.requests
        )
    assert watched.errors == []


VIDEO: Final[str] = "document.getElementById('video')"
_PAUSE_EARLY: Final[str] = (
    "() => { const video = document.getElementById('video');"
    " const timer = setInterval(() => {"
    " if (!video.paused && video.currentTime >= 1.4) { video.pause(); clearInterval(timer); }"
    " }, 10); }"
)
"""Pause from inside the page, so a slow host cannot overshoot between two polls of the test."""


def wait_until(page: Page, condition: str) -> None:
    """Poll a JavaScript condition (``wait_for_function`` would need ``eval``, which the page's
    policy forbids)."""
    for _ in range(int(_SLOW_MS / 50)):
        if page.evaluate(f"() => Boolean({condition})"):
            return
        page.wait_for_timeout(50)
    raise AssertionError(f"timed out waiting for {condition}")


def watched_sec(page: Page) -> float:
    return float(page.evaluate(f"() => {VIDEO}.dataset.watchedSec"))


def test_dwell_counts_only_playback_inside_the_segment(watched: Watched, corpus: Settings) -> None:
    from playwright.sync_api import expect

    page = watched.page
    with running(make_app(corpus)) as port:
        page.goto(f"http://127.0.0.1:{port}/ui/")
        search(page, "alpha")
        card = page.locator(f'li[data-segment-id="{SEGMENT_VIDEO}"]')  # [1.0, 3.0] of 4 s
        card.get_by_role("button", name="Telemetry").click()  # opens the viewer
        expect(page.locator("#loop")).not_to_be_checked()  # off unless the user asks

        # a short look, then a long pause: paused time does not count
        page.evaluate(_PAUSE_EARLY)
        card.get_by_role("button", name="Play (wrist)").click()
        wait_until(page, f"{VIDEO}.paused && {VIDEO}.currentTime >= 1.4")
        page.wait_for_timeout(200)
        short = watched_sec(page)
        assert 0.2 <= short < 1.5, short
        page.wait_for_timeout(2300)
        assert watched_sec(page) == short
        assert logged_events(corpus) == []

        # playing the rest of the episode, outside the segment, does not count either
        page.evaluate(f"() => {{ {VIDEO}.currentTime = 3.4; return {VIDEO}.play(); }}")
        wait_until(page, f"{VIDEO}.ended")
        assert watched_sec(page) == short
        assert logged_events(corpus) == []

        # one uninterrupted view of a 2.0 s segment is a play, and it stops at the segment end
        search(page, "alpha")
        card.get_by_role("button", name="Play (wrist)").click()
        played = card.locator('.feedback-line[data-action="play"]')
        expect(played).to_have_attribute("data-state", "done", timeout=_SLOW_MS)
        wait_until(page, f"{VIDEO}.paused")
        position = page.evaluate(f"() => {VIDEO}.currentTime")
        assert 3.0 <= position < 3.5, position
        [event] = logged_events(corpus)
        assert event.watched_sec == 2.0

        # watching it again sends no second play event
        card.get_by_role("button", name="Play (wrist)").click()
        wait_until(page, f"!{VIDEO}.paused")
        wait_until(page, f"{VIDEO}.paused")
        assert len(logged_events(corpus)) == 1
    assert watched.errors == []


def test_the_segment_loops_only_when_the_user_asks(watched: Watched, corpus: Settings) -> None:
    from playwright.sync_api import expect

    page = watched.page
    with running(make_app(corpus)) as port:
        page.goto(f"http://127.0.0.1:{port}/ui/")
        search(page, "alpha")
        card = page.locator(f'li[data-segment-id="{SEGMENT_VIDEO}"]')  # [1.0, 3.0] of 4 s
        card.get_by_role("button", name="Telemetry").click()
        page.check("#loop")
        card.get_by_role("button", name="Play (wrist)").click()
        played = card.locator('.feedback-line[data-action="play"]')
        expect(played).to_have_attribute("data-state", "done", timeout=_SLOW_MS)
        page.wait_for_timeout(1200)  # well past the first end of the segment
        assert page.evaluate(f"() => !{VIDEO}.paused")
        position = page.evaluate(f"() => {VIDEO}.currentTime")
        assert 0.9 <= position <= 3.5, position
        assert len(logged_events(corpus)) == 1  # looping sends no second play
    assert watched.errors == []


def test_download_builds_a_dataset_and_records_one_export_event(
    watched: Watched, corpus: Settings, tmp_path: Path
) -> None:
    from playwright.sync_api import expect

    page = watched.page
    with running(make_app(corpus)) as port:
        base = f"http://127.0.0.1:{port}"
        page.goto(f"{base}/ui/")
        search(page, "alpha")
        card = page.locator(f'li[data-segment-id="{SEGMENT_VIDEO}"]')
        line = card.locator(".download-line")
        query_id = card.get_attribute("data-query-id")
        for number, (fmt, member) in enumerate(
            (("parquet", "episodes.parquet"), ("lerobot_v3", "meta/info.json"))
        ):
            page.select_option("#export-format", fmt)
            with page.expect_request(re.compile(r"/v1/export$")) as sent:
                card.get_by_role("button", name="Download dataset").click()
            assert sent.value.post_data_json == {"format": fmt, "segment_ids": [SEGMENT_VIDEO]}
            expect(line).to_have_attribute("data-state", "ready", timeout=_SLOW_MS)
            expect(line).to_contain_text(f"{fmt}, 60 frames")
            with page.expect_download(timeout=_SLOW_MS) as download:
                line.get_by_role("link", name="Save the archive").click()
            target = tmp_path / f"saved-{number}.zip"
            download.value.save_as(target)
            with zipfile.ZipFile(target) as bundle:
                assert {member, "robosearch_export.json"} <= set(bundle.namelist())

        # one export event per result, however often it is downloaded or marked
        exported = card.locator('.feedback-line[data-action="export"]')
        expect(exported).to_have_attribute("data-state", "done", timeout=_SLOW_MS)
        [event] = logged_events(corpus)
        assert event.action.value == "export" and event.query_id == query_id
        expect(card.get_by_role("button", name="Marked for export")).to_be_disabled()
        assert all(url.startswith((f"{base}/", "data:")) for url in watched.requests)
    assert watched.errors == []


def test_a_refused_download_is_shown_and_records_nothing(
    watched: Watched, corpus: Settings
) -> None:
    from playwright.sync_api import expect

    page = watched.page
    with running(make_app(corpus)) as port:
        # the REAL guard: a page opened under a foreign name cannot export
        page.goto(f"http://foreign.test:{port}/ui/")
        search(page, "alpha")
        card = page.locator(f'li[data-segment-id="{SEGMENT_VIDEO}"]')
        card.get_by_role("button", name="Download dataset").click()
        line = card.locator(".download-line")
        expect(line).to_have_attribute("data-state", "failed", timeout=_SLOW_MS)
        expect(line).to_contain_text("403 forbidden_host")
        expect(line.get_by_role("link")).to_have_count(0)
        expect(card.get_by_role("button", name="Download dataset")).to_be_enabled()
        assert logged_events(corpus) == []
    assert [e for e in watched.errors if "CSP" in e] == []


def test_filters_are_sent_exactly(watched: Watched, corpus: Settings) -> None:
    from playwright.sync_api import expect

    page = watched.page
    with running(make_app(corpus)) as port:
        page.goto(f"http://127.0.0.1:{port}/ui/")
        page.click("#search-button")
        expect(page.locator("#status")).to_contain_text("Enter a query or set at least one")
        page.click("#filters summary")
        low = page.locator('[data-filter="params.object_mass_kg"][data-bound="gte"]')
        high = page.locator('[data-filter="params.object_mass_kg"][data-bound="lte"]')
        low.fill("2")
        high.fill("1")
        page.click("#search-button")
        expect(page.locator("#status")).to_contain_text("min is larger than max")
        low.fill("0.5")
        high.fill("1.5")
        page.select_option('[data-filter="params.task_success"]', "true")
        page.select_option("#profile", "training_data_mining")
        with page.expect_request(re.compile(r"/v1/search$")) as sent:
            search(page, "alpha")
        assert sent.value.post_data_json == {
            "top_k": 10,
            "query": "alpha",
            "profile": "training_data_mining",
            "filters": [
                {"field": "params.task_success", "eq": True},
                {"field": "params.object_mass_kg", "gte": 0.5, "lte": 1.5},
            ],
        }
        expect(page.locator("#summary")).to_contain_text("profile training_data_mining")
        low.fill("50")
        high.fill("60")
        page.click("#search-button")
        expect(page.locator("#status")).to_have_text("No results.", timeout=_SLOW_MS)
    assert watched.errors == []


def test_a_retry_sends_the_same_event_and_never_a_second_one(
    watched: Watched, corpus: Settings
) -> None:
    """Two failure shapes: a refused write (503) and an answer lost AFTER the server stored it."""
    from playwright.sync_api import expect

    page = watched.page
    bodies: list[str] = []
    mode = ["refuse"]

    def feedback(route: Route) -> None:
        bodies.append(route.request.post_data or "")
        if mode[0] == "refuse":
            route.fulfill(
                status=503,
                content_type="application/problem+json",
                body='{"code": "feedback_write_failed", "status": 503}',
            )
        elif mode[0] == "lose":
            mode[0] = "pass"
            route.fetch()  # the server stores the event ...
            route.abort("connectionreset")  # ... and the page never hears about it
        else:
            route.continue_()

    with running(make_app(corpus)) as port:
        page.goto(f"http://127.0.0.1:{port}/ui/")
        page.route("**/v1/feedback", feedback)
        search(page, "alpha")
        card = page.locator(f'li[data-segment-id="{SEGMENT_VIDEO}"]')

        card.get_by_role("button", name="Bookmark").click()
        line = card.locator('.feedback-line[data-action="bookmark"]')
        expect(line).to_have_attribute("data-state", "failed", timeout=_SLOW_MS)
        expect(line).to_contain_text("feedback_write_failed")
        expect(card.get_by_role("button", name="Bookmark")).to_be_disabled()
        assert len(bodies) == 3  # the first attempt and the two automatic retries
        assert logged_events(corpus) == []

        mode[0] = "pass"
        line.get_by_role("button", name="Retry").click()
        expect(line).to_have_attribute("data-state", "done", timeout=_SLOW_MS)
        assert len(bodies) == 4 and len(set(bodies)) == 1
        assert [e.action.value for e in logged_events(corpus)] == ["bookmark"]

        bodies.clear()
        mode[0] = "lose"
        card.get_by_role("button", name="Mark for export").click()
        lost = card.locator('.feedback-line[data-action="export"]')
        expect(lost).to_have_attribute("data-state", "done", timeout=_SLOW_MS)
        expect(lost).to_contain_text("already recorded")
        assert len(bodies) == 2 and len(set(bodies)) == 1
        assert sorted(e.action.value for e in logged_events(corpus)) == ["bookmark", "export"]


def test_feedback_off_and_a_refused_host_are_shown(watched: Watched, corpus: Settings) -> None:
    from playwright.sync_api import expect

    page = watched.page
    with running(make_app(corpus)) as port:
        # the REAL guard: the page is opened under a name that is not a loopback host
        page.goto(f"http://foreign.test:{port}/ui/")
        expect(page.locator("#feedback-banner")).to_contain_text("it answers 403")
        search(page, "alpha")
        card = page.locator(f'li[data-segment-id="{SEGMENT_VIDEO}"]')
        card.get_by_role("button", name="Bookmark").click()
        line = card.locator('.feedback-line[data-action="bookmark"]')
        expect(line).to_have_attribute("data-state", "rejected", timeout=_SLOW_MS)
        expect(line).to_contain_text("403 forbidden_host")
        expect(page.locator("#feedback-banner")).to_contain_text("refused feedback")
        expect(line.get_by_role("button", name="Retry")).to_have_count(0)
        assert logged_events(corpus) == []

        # the server stops recording while the page is open
        page.goto(f"http://127.0.0.1:{port}/ui/")
        search(page, "alpha")
        page.route(
            "**/v1/feedback",
            lambda route: route.fulfill(
                status=503,
                content_type="application/problem+json",
                body='{"code": "feedback_unavailable", "status": 503}',
            ),
        )
        card.get_by_role("button", name="Bookmark").click()
        expect(line).to_have_attribute("data-state", "rejected", timeout=_SLOW_MS)
        expect(line).to_contain_text("feedback is off on this server")
        expect(page.locator("#feedback-banner")).to_contain_text("Feedback is off")
        expect(line.get_by_role("button", name="Retry")).to_have_count(0)
        for other in page.locator('#results button[data-action="export"]').all():
            expect(other).to_be_disabled()
    assert [e for e in watched.errors if "CSP" in e] == []


def test_feedback_disabled_by_configuration_and_a_degraded_server(
    watched: Watched, tmp_path: Path
) -> None:
    from playwright.sync_api import expect

    from robosearch.api.app import create_app
    from robosearch.api.config import ApiConfig, FeedbackServingConfig, LtrServingConfig

    page = watched.page
    settings = plant_corpus(tmp_path)
    config = ApiConfig(
        ltr=LtrServingConfig(enabled=False), feedback=FeedbackServingConfig(enabled=False)
    )
    with running(create_app(settings, config=config)) as port:
        page.goto(f"http://127.0.0.1:{port}/ui/")
        expect(page.locator("#feedback-banner")).to_contain_text(
            "Feedback is off on this server", timeout=_SLOW_MS
        )
        search(page, "alpha")
        card = page.locator(f'li[data-segment-id="{SEGMENT_VIDEO}"]')
        expect(card.get_by_role("button", name="Bookmark")).to_be_disabled()
        expect(card.get_by_role("button", name="Mark for export")).to_be_disabled()
    with running(create_app(settings, index_name="absent", config=config)) as port:
        page.goto(f"http://127.0.0.1:{port}/ui/")
        expect(page.locator("#server-banner")).to_contain_text(
            "index_unavailable", timeout=_SLOW_MS
        )
        page.fill("#query", "alpha")
        page.click("#search-button")
        expect(page.locator("#status")).to_contain_text(
            "Search failed: 503 index_unavailable", timeout=_SLOW_MS
        )
