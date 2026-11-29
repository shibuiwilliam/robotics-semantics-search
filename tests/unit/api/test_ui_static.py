"""Static checks of the UI files: CSP-compatible markup, no HTML sinks, no other origin, the
constants the script copies from the contracts, and that the files ship in the built package."""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from collections.abc import Mapping
from html.parser import HTMLParser
from importlib import resources
from pathlib import Path
from typing import Any, Final

import pytest
import yaml

from robosearch.api.config import DEFAULT_CAMERAS, MAX_TOP_K
from robosearch.api.routes_ui import UI_ASSET_DIR, UI_ASSETS, UI_INDEX, read_asset
from robosearch.schemas import (
    FeedbackAction,
    FeedbackStatus,
    FeedbackSubmission,
    RankingProfile,
)
from robosearch.schemas.raw import CANONICAL_CHANNELS
from robosearch.schemas.search import FILTER_ENUM_VALUES, FILTERABLE_FIELDS, FilterKind
from robosearch.schemas.segment import StorageURIs
from robosearch.storage.export import ExportFormat

pytestmark = pytest.mark.unit

REPO: Final[Path] = Path(__file__).resolve().parents[3]
UI_DIR: Final[Path] = REPO / "src" / "robosearch" / "api" / UI_ASSET_DIR


def asset(name: str) -> str:
    data = read_asset(name)
    assert data is not None, name
    return data.decode("utf-8")


class Page(HTMLParser):
    """The tags of ``index.html`` with their attributes, script bodies and select options."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.script_text: list[str] = []
        self.selects: list[tuple[dict[str, str], list[str]]] = []
        self._open: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        self.tags.append((tag, values))
        self._open = tag
        if tag == "select":
            self.selects.append((values, []))
        if tag == "option":
            self.selects[-1][1].append(values.get("value", ""))

    def handle_endtag(self, tag: str) -> None:
        self._open = None

    def handle_data(self, data: str) -> None:
        if self._open == "script" and data.strip():
            self.script_text.append(data)

    def of(self, tag: str) -> list[dict[str, str]]:
        return [attrs for name, attrs in self.tags if name == tag]


@pytest.fixture(scope="module")
def page() -> Page:
    parser = Page()
    parser.feed(asset(UI_INDEX))
    parser.close()
    return parser


# ------------------------------------------------------------------------------- CSP and safety
def test_the_markup_has_nothing_the_policy_would_block(page: Page) -> None:
    assert page.script_text == []
    scripts = page.of("script")
    assert scripts and all(s["src"] in UI_ASSETS for s in scripts)
    assert page.of("style") == []
    for tag, attrs in page.tags:
        for name, value in attrs.items():
            assert not name.startswith("on"), (tag, name)
            assert name not in ("style", "srcdoc", "formaction", "action"), (tag, name)
            assert not value.strip().lower().startswith("javascript:"), (tag, name)
    assert page.of("iframe") == [] and page.of("base") == []


def test_every_referenced_file_is_served(page: Page) -> None:
    refs = [s["src"] for s in page.of("script")]
    refs += [link["href"] for link in page.of("link") if link["href"] != "data:,"]
    assert sorted(refs) == ["app.js", "style.css"]
    assert all(ref in UI_ASSETS for ref in refs)


@pytest.mark.parametrize("name", sorted(UI_ASSETS))
def test_no_file_pulls_anything_from_another_origin(name: str) -> None:
    text = asset(name)
    # protocol-relative references in markup, strings or style sheets
    assert re.search(r"""(?:["'`(=]\s*)//[A-Za-z0-9]""", text) is None
    assert "@import" not in text and "url(" not in text


def test_the_only_addresses_in_the_script_are_prose_about_loopback() -> None:
    found = re.findall(r"(?i)\b(?:https?|wss?|ftp)://[^\s\"'`]*", asset("app.js"))
    assert set(found) <= {"http://127.0.0.1", "http://localhost"}
    assert re.findall(r"(?i)\b(?:https?|wss?|ftp)://", asset("style.css")) == []
    assert re.findall(r"(?i)\b(?:https?|wss?|ftp)://", asset(UI_INDEX)) == []


@pytest.mark.parametrize(
    "sink",
    [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "createContextualFragment",
        "DOMParser",
        "setHTMLUnsafe",
        "parseHTMLUnsafe",
        "srcdoc",
        "eval(",
        "new Function",
        "createPolicy",
        'createElement("script")',
        "importScripts",
        "XMLHttpRequest",
        "WebSocket",
        "EventSource",
        "sendBeacon",
        "window.open",
        "localStorage",
        "document.cookie",
    ],
)
def test_the_script_uses_no_markup_or_code_sink(sink: str) -> None:
    assert sink not in asset("app.js")


def test_the_script_has_one_network_call_site() -> None:
    script = asset("app.js")
    assert len(re.findall(r"(?<![\w.])fetch\(", script)) == 1
    assert 'new URL("../v1/", document.baseURI)' in script


def test_the_script_parses() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: the script syntax is only checked by the ui tests")
    result = subprocess.run(
        [node, "--check", str(UI_DIR / "app.js")], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


# ------------------------------------------------------------------- constants vs. contracts
def select_options(page: Page, **match: str) -> list[str]:
    [options] = [
        opts
        for attrs, opts in page.selects
        if all(attrs.get(k.replace("_", "-")) == v for k, v in match.items())
    ]
    return [o for o in options if o != ""]


def test_the_profile_selector_lists_every_ranking_profile(page: Page) -> None:
    assert sorted(select_options(page, id="profile")) == sorted(p.value for p in RankingProfile)


def test_the_download_formats_are_the_export_formats(page: Page) -> None:
    assert select_options(page, id="export-format") == [f.value for f in ExportFormat]


def test_looping_is_off_by_default(page: Page) -> None:
    """ADR-0008: a looping segment would reach the "play >= 2 s" label without being watched."""
    [loop] = [a for a in page.of("input") if a.get("id") == "loop"]
    assert loop["type"] == "checkbox" and "checked" not in loop


def test_the_filters_are_filterable_fields_with_matching_kinds(page: Page) -> None:
    controls = [
        (tag, attrs) for tag, attrs in page.tags if "data-filter" in attrs and tag != "option"
    ]
    assert controls
    for tag, attrs in controls:
        field, bound = attrs["data-filter"], attrs["data-bound"]
        kind = FILTERABLE_FIELDS[field]
        if bound in ("gte", "lte"):
            assert kind is FilterKind.numeric and tag == "input" and attrs["type"] == "number"
        else:
            assert bound == "eq" and kind is not FilterKind.numeric
        assert (attrs.get("data-kind") == "boolean") == (kind is FilterKind.boolean), field
        if kind is FilterKind.enum:
            assert sorted(select_options(page, data_filter=field)) == sorted(
                FILTER_ENUM_VALUES[field]
            )
        if kind is FilterKind.boolean:
            assert select_options(page, data_filter=field) == ["true", "false"]


def test_the_result_count_bound_is_within_the_api_limit(page: Page) -> None:
    [top_k] = [a for a in page.of("input") if a.get("id") == "top-k"]
    match = re.search(r"const MAX_UI_TOP_K = (\d+);", asset("app.js"))
    assert match is not None
    assert top_k["max"] == match.group(1) and int(match.group(1)) <= MAX_TOP_K


def test_the_channel_columns_match_the_canonical_layout() -> None:
    block = re.search(r"const CHANNEL = Object\.freeze\(\{(.*?)\}\);", asset("app.js"), re.S)
    assert block is not None
    columns = {k: int(v) for k, v in re.findall(r"(\w+): (\d+),", block.group(1))}
    assert len(columns) >= 6
    for name, column in columns.items():
        assert CANONICAL_CHANNELS[column] == name


def test_the_cameras_match_the_media_route_and_the_document_uris() -> None:
    found = re.findall(r'\{ uriField: "(\w+)", name: "(\w+)"', asset("app.js"))
    assert tuple(name for _, name in found) == DEFAULT_CAMERAS
    assert [field for field, _ in found] == ["video_wrist_uri", "video_third_person_uri"]
    assert all(field in StorageURIs.model_fields for field, _ in found)


def test_the_play_threshold_is_the_one_the_labels_use() -> None:
    match = re.search(r"const PLAY_THRESHOLD_SEC = ([\d.]+);", asset("app.js"))
    assert match is not None
    config: Mapping[str, Any] = yaml.safe_load(
        (REPO / "configs" / "ltr" / "tier3.yaml").read_text(encoding="utf-8")
    )
    assert float(match.group(1)) == float(config["min_play_sec"]) == 2.0


def test_the_feedback_vocabulary_matches_the_contract() -> None:
    script = asset("app.js")
    block = re.search(r"const REFUSED_OUTCOMES = Object\.freeze\(\{(.*?)\}\);", script, re.S)
    assert block is not None
    refused = set(re.findall(r"^\s*(\w+):", block.group(1), re.M))
    assert refused == {s.value for s in FeedbackStatus} - {"accepted", "duplicate"}
    labels = re.search(r"const ACTION_LABELS = Object\.freeze\(\{(.*?)\}\);", script, re.S)
    assert labels is not None
    assert set(re.findall(r"^\s*(\w+):", labels.group(1), re.M)) == {
        a.value for a in FeedbackAction
    }
    event = re.search(r"event: Object\.freeze\(\{(.*?)\}\),", script, re.S)
    assert event is not None
    sent = set(re.findall(r"^\s*(\w+)\b", event.group(1), re.M))
    assert sent == set(FeedbackSubmission.model_fields)


# ------------------------------------------------------------------------------- packaging
def test_the_package_directory_holds_exactly_the_served_files() -> None:
    names = {p.name for p in UI_DIR.iterdir() if p.name != ".DS_Store"}
    assert names == set(UI_ASSETS)
    packaged = resources.files("robosearch.api").joinpath(UI_ASSET_DIR)
    assert all(packaged.joinpath(name).is_file() for name in UI_ASSETS)


def test_the_wheel_configuration_includes_the_ui_files() -> None:
    """Read-only check of ``pyproject.toml``: hatchling ships every non-ignored file of the listed
    package, so the files must be inside it and neither excluded nor ignored."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["build-system"]["build-backend"] == "hatchling.build"
    hatch = project["tool"]["hatch"]["build"]
    assert hatch["targets"]["wheel"]["packages"] == ["src/robosearch"]
    for table in (hatch, hatch["targets"]["wheel"]):
        for key in ("exclude", "only-include", "include"):
            assert key not in table, f"check that [tool.hatch.build] {key} keeps {UI_ASSET_DIR}"
    assert UI_DIR.is_relative_to(REPO / "src" / "robosearch")


def test_the_ui_files_are_not_git_ignored() -> None:
    """Hatchling leaves ignored files out of a build."""
    git = shutil.which("git")
    if git is None or not (REPO / ".git").exists():
        pytest.skip("no git checkout")
    paths = [str(UI_DIR / name) for name in UI_ASSETS]
    result = subprocess.run(
        [git, "-C", str(REPO), "check-ignore", "--no-index", *paths],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1, f"ignored UI files: {result.stdout}{result.stderr}"
