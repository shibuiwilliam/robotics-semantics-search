"""Docs hygiene (P0-29): relative links resolve, the ADR registry matches the files, PLAN parses."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DECISIONS = REPO_ROOT / "docs" / "decisions"
TOP_LEVEL_DOCS = (
    "README.md",
    "README.ja.md",
    "DEVELOPMENT.md",
    "PLAN.md",
    "CLAUDE.md",
    "IDEATION.md",
)

LINK_RE = re.compile(r"(?<!\!)\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
IMAGE_RE = re.compile(r"!\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
FENCE_RE = re.compile(r"^\s*(```+|~~~+)")
INLINE_CODE_RE = re.compile(r"`+[^`\n]*`+")
EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "#", "tel:", "ftp://")


def _doc_files() -> list[Path]:
    files = [REPO_ROOT / name for name in TOP_LEVEL_DOCS]
    files += sorted((REPO_ROOT / "docs").rglob("*.md"))
    return files


def _link_targets(text: str) -> list[str]:
    """Link/image targets outside fenced code blocks and inline code spans."""
    targets: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(1)[0]
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            continue
        if fence is not None:
            continue
        line = INLINE_CODE_RE.sub("", line)
        targets += LINK_RE.findall(line)
        targets += IMAGE_RE.findall(line)
    return targets


def _is_relative(target: str) -> bool:
    return not target.startswith(EXTERNAL_PREFIXES) and "://" not in target


def test_link_extractor_ignores_code_external_and_anchors() -> None:
    text = (
        "[a](x.md) [b](https://e.com) [c](#frag) [d](y.md#sec)\n"
        "`[e](inline.md)`\n"
        "```\n[f](fenced.md)\n```\n"
        "![img](pic.png)\n"
    )
    assert _link_targets(text) == ["x.md", "https://e.com", "#frag", "y.md#sec", "pic.png"]
    assert [t for t in _link_targets(text) if _is_relative(t)] == ["x.md", "y.md#sec", "pic.png"]


def test_doc_files_exist() -> None:
    files = _doc_files()
    missing = [str(f) for f in files if not f.is_file()]
    assert not missing, f"documentation files missing: {missing}"
    assert len(files) >= 7


def test_relative_markdown_links_resolve() -> None:
    broken: list[str] = []
    checked = 0
    for doc in _doc_files():
        for target in _link_targets(doc.read_text(encoding="utf-8")):
            if not _is_relative(target):
                continue
            path_part = unquote(target.split("#", 1)[0])
            if not path_part:
                continue
            checked += 1
            resolved = (
                (REPO_ROOT / path_part.lstrip("/"))
                if path_part.startswith("/")
                else (doc.parent / path_part)
            )
            if not resolved.exists():
                broken.append(f"{doc.relative_to(REPO_ROOT)} -> {target}")
    assert checked > 0, "no relative links found: link extraction is broken"
    assert not broken, "broken relative links:\n" + "\n".join(broken)


# ---------------------------------------------------------------- ADR registry

ROW_RE = re.compile(r"^\|\s*(\d{4})\s*\|(.*)\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*$")
ROW_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
STATUS_RE = re.compile(r"^\s*-\s*\*\*Status:\*\*\s*(\S+)", re.MULTILINE)


def _registry_rows() -> list[tuple[str, str, str]]:
    """(number, title cell, status) for each registry table row."""
    text = (DECISIONS / "README.md").read_text(encoding="utf-8")
    rows: list[tuple[str, str, str]] = []
    for line in text.splitlines():
        m = ROW_RE.match(line)
        if m:
            rows.append((m.group(1), m.group(2), m.group(4).strip().lower()))
    return rows


def _adr_files() -> list[Path]:
    return sorted(p for p in DECISIONS.glob("[0-9][0-9][0-9][0-9]-*.md"))


def test_registry_is_parsed() -> None:
    rows = _registry_rows()
    assert len(rows) >= 10, f"registry parsed only {len(rows)} rows"
    numbers = [n for n, _, _ in rows]
    assert len(set(numbers)) == len(numbers), "duplicate ADR numbers in the registry"


def test_core_adrs_exist() -> None:
    names = {p.name[:4] for p in _adr_files()}
    assert {"0001", "0010"} <= names, f"ADR-0001 and ADR-0010 must exist, found {sorted(names)}"


def test_accepted_registry_rows_link_to_accepted_adrs() -> None:
    problems: list[str] = []
    accepted = 0
    for number, title_cell, status in _registry_rows():
        if status != "accepted":
            continue
        accepted += 1
        link = ROW_LINK_RE.search(title_cell)
        if link is None:
            problems.append(f"{number}: accepted but the registry row has no link")
            continue
        path = DECISIONS / link.group(1)
        if not path.is_file():
            problems.append(f"{number}: linked file {link.group(1)} does not exist")
            continue
        if not path.name.startswith(number):
            problems.append(f"{number}: linked file {path.name} has a different number")
        m = STATUS_RE.search(path.read_text(encoding="utf-8"))
        if m is None or m.group(1).lower() != "accepted":
            found = m.group(1) if m else "no Status line"
            problems.append(f"{number}: {path.name} Status is {found!r}, registry says accepted")
    assert accepted >= 2
    assert not problems, "\n".join(problems)


def test_every_adr_file_is_in_the_registry() -> None:
    rows = {n: t for n, t, _ in _registry_rows()}
    problems: list[str] = []
    for path in _adr_files():
        number = path.name[:4]
        cell = rows.get(number)
        if cell is None:
            problems.append(f"{path.name}: number {number} missing from the registry")
        elif path.name not in cell:
            problems.append(f"{path.name}: registry row {number} does not link to it")
    assert not problems, "\n".join(problems)


def test_plan_adr_registry_line_mentions_every_adr() -> None:
    plan = (REPO_ROOT / "PLAN.md").read_text(encoding="utf-8")
    lines = [ln for ln in plan.splitlines() if ln.startswith("**ADR registry:**")]
    assert len(lines) == 1, "PLAN.md must have exactly one '**ADR registry:**' line"
    line = lines[0]
    missing = [p.name for p in _adr_files() if p.name[:4] not in line]
    assert not missing, f"PLAN.md ADR registry line lacks: {missing}"


# ------------------------------------------------------------------- PLAN.md


def test_plan_status_check_passes() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/plan_status.py", "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
