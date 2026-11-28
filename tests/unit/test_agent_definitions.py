"""Unit tests for the 13 roster subagent definitions (P0-11, CLAUDE.md section 10.3).

Hermetic: stdlib + pytest only, reads ``.claude/agents/*.md`` and the roster table in ``CLAUDE.md``
so the definitions and the table cannot drift apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
AGENTS_DIR = ROOT / ".claude" / "agents"
CLAUDE_MD = ROOT / "CLAUDE.md"

ROSTER = (
    "architect",
    "dev-sim",
    "dev-ml",
    "dev-pipeline",
    "dev-search",
    "dev-ltr",
    "dev-api",
    "reviewer",
    "evaluator",
    "debugger",
    "test-runner",
    "log-collector",
    "doc-writer",
)
DEV_AGENTS = ("dev-sim", "dev-ml", "dev-pipeline", "dev-search", "dev-ltr", "dev-api")
HAIKU_AGENTS = ("test-runner", "log-collector", "doc-writer")
FRONTMATTER_KEYS = {"name", "description", "model", "tools"}
HOTSPOTS = (
    "pyproject.toml",
    "uv.lock",
    "schemas/",
    "FEATURE_SPEC",
    "configs/providers.yaml",
    ".claude/agents",
    "CLAUDE.md",
    "PLAN.md",
)
REPORT_KEYS = (
    "status:",
    "files_changed:",
    "commands_run:",
    "not_done / skipped:",
    "assumptions:",
    "risks_or_questions:",
)
# Fixed marker phrases every body must contain.
MARKERS = ("Never commit", "ROBOSEARCH_ALLOW_API", "heavy_lock", "`status: blocked`")
VALID_TOOLS = {"Read", "Grep", "Glob", "Edit", "Write", "Bash"}


@dataclass(frozen=True)
class AgentDef:
    path: Path
    meta: dict[str, str]
    body: str

    @property
    def tools(self) -> tuple[str, ...]:
        return tuple(t.strip() for t in self.meta["tools"].split(","))

    @property
    def may_write(self) -> str:
        lines = [ln for ln in self.body.splitlines() if ln.startswith("May write:")]
        assert len(lines) == 1, f"{self.path.name}: need exactly one 'May write:' line"
        return lines[0][len("May write:") :].strip()


def parse_agent(path: Path) -> AgentDef:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path.name}: missing frontmatter"
    head, sep, body = text[4:].partition("\n---\n")
    assert sep, f"{path.name}: unterminated frontmatter"
    meta: dict[str, str] = {}
    for line in head.splitlines():
        key, colon, value = line.partition(": ")
        assert colon and key not in meta, f"{path.name}: bad frontmatter line {line!r}"
        meta[key] = value.strip()
    return AgentDef(path=path, meta=meta, body=body)


def load_all() -> dict[str, AgentDef]:
    return {p.stem: parse_agent(p) for p in sorted(AGENTS_DIR.glob("*.md"))}


@dataclass(frozen=True)
class TableRow:
    model: str
    tools: tuple[str, ...]
    may_write: str


def parse_roster_table() -> dict[str, TableRow]:
    text = CLAUDE_MD.read_text(encoding="utf-8")
    start = text.index("### 10.3")
    end = text.index("### 10.4")
    rows: dict[str, tuple[str, str, str]] = {}
    for line in text[start:end].splitlines():
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        assert len(cells) == 4, f"unexpected roster row: {line}"
        rows[cells[0].strip("`")] = (cells[1], cells[2], cells[3])

    def tool_list(cell: str) -> tuple[str, ...]:
        cell = re.sub(r"\(.*\)", "", cell)  # qualifiers like "(git diff/log/show, read-only)"
        return tuple(t.strip() for t in cell.split(",") if t.strip())

    result: dict[str, TableRow] = {}
    for name, (model, tools, may_write) in rows.items():
        if tools == "same":
            tools = rows["dev-sim"][1]
        result[name] = TableRow(model=model, tools=tool_list(tools), may_write=may_write)
    return result


@pytest.fixture(scope="module")
def agents() -> dict[str, AgentDef]:
    return load_all()


@pytest.fixture(scope="module")
def table() -> dict[str, TableRow]:
    return parse_roster_table()


def test_exactly_the_thirteen_roster_files() -> None:
    names = sorted(p.name for p in AGENTS_DIR.iterdir())
    assert names == sorted(f"{n}.md" for n in ROSTER)
    assert len(ROSTER) == 13


def test_names_unique_and_match_filenames(agents: dict[str, AgentDef]) -> None:
    declared = [a.meta["name"] for a in agents.values()]
    assert len(set(declared)) == len(declared) == 13
    for stem, agent in agents.items():
        assert agent.meta["name"] == stem


def test_frontmatter_has_exactly_four_keys(agents: dict[str, AgentDef]) -> None:
    for name, agent in agents.items():
        assert set(agent.meta) == FRONTMATTER_KEYS, name


def test_models_by_role(agents: dict[str, AgentDef]) -> None:
    for name in ROSTER:
        expected = "haiku" if name in HAIKU_AGENTS else "sonnet"
        assert agents[name].meta["model"] == expected, name


def test_tool_names_are_valid_and_unique(agents: dict[str, AgentDef]) -> None:
    for name, agent in agents.items():
        assert set(agent.tools) <= VALID_TOOLS, name
        assert len(set(agent.tools)) == len(agent.tools), name


def test_tool_restrictions(agents: dict[str, AgentDef]) -> None:
    reviewer = set(agents["reviewer"].tools)
    assert "Edit" not in reviewer and "Write" not in reviewer
    assert "Bash" in reviewer
    assert set(agents["test-runner"].tools) == {"Read", "Bash"}
    assert set(agents["log-collector"].tools) == {"Read", "Grep", "Bash"}
    assert set(agents["doc-writer"].tools) == {"Read", "Grep", "Glob", "Edit", "Write"}
    for name in ("architect", *DEV_AGENTS):
        assert {"Edit", "Write", "Bash"} <= set(agents[name].tools), name
    assert {"Edit", "Write", "Bash"} <= set(agents["debugger"].tools)
    assert "Edit" not in agents["evaluator"].tools and "Write" in agents["evaluator"].tools
    assert "Bash" not in agents["doc-writer"].tools


def test_definitions_match_roster_table(
    agents: dict[str, AgentDef], table: dict[str, TableRow]
) -> None:
    assert set(table) == set(ROSTER)
    for name, row in table.items():
        agent = agents[name]
        assert agent.meta["model"] == row.model, name
        assert agent.tools == row.tools, f"{name}: tools differ from CLAUDE.md 10.3"
        cell = re.sub(r"`\*", "`", row.may_write)  # drop footnote stars after a path
        tokens = re.findall(r"`([^`]+)`", cell)
        line = agent.may_write
        if not tokens:
            # prose cells ("nothing", "only the files named in its brief")
            assert cell.lower() in line.lower(), f"{name}: write scope differs from table"
            continue
        for token in tokens:
            if token == "configs/providers.yaml" and name != "architect":
                # hotspot footnote: proposed by dev-ml, applied by the orchestrator
                assert token not in line, f"{name}: hotspot listed as writable"
            else:
                assert token in line, f"{name}: table path {token!r} missing from May write"


def test_report_format_and_marker_phrases(agents: dict[str, AgentDef]) -> None:
    for name, agent in agents.items():
        for key in REPORT_KEYS:
            assert key in agent.body, f"{name}: report key {key!r} missing"
        for marker in MARKERS:
            assert marker in agent.body, f"{name}: marker {marker!r} missing"
        assert "single-writer hotspots" in agent.body.lower(), name
        assert "Everything else is forbidden" in agent.body, name
        assert agent.body.count("\n") < 80, f"{name}: body too long"


def test_hotspots_not_in_may_write_except_architect(agents: dict[str, AgentDef]) -> None:
    for name, agent in agents.items():
        for hotspot in HOTSPOTS:
            if name == "architect" and hotspot == "schemas/":
                continue
            assert hotspot not in agent.may_write, f"{name}: {hotspot} in May write"


def test_every_body_names_hotspot_owners(agents: dict[str, AgentDef]) -> None:
    for name, agent in agents.items():
        for hotspot in ("pyproject.toml", "uv.lock", "FEATURE_SPEC", "PLAN.md", ".claude/agents/*"):
            assert hotspot in agent.body, f"{name}: hotspot {hotspot} not listed"
        assert "orchestrator" in agent.body, name


def test_sonnet_agents_forbid_sync_and_require_scoped_checks(agents: dict[str, AgentDef]) -> None:
    for name, agent in agents.items():
        assert "uv sync" in agent.body, name
        if agent.meta["model"] == "sonnet":
            assert "uv run --no-sync" in agent.body, name


def test_reviewer_is_read_only(agents: dict[str, AgentDef]) -> None:
    body = agents["reviewer"].body
    assert agents["reviewer"].may_write == "nothing"
    assert "READ-ONLY" in body
    assert "[severity] file:line" in body
    assert "not the implementer's conclusions" in body


def test_role_specific_rules(agents: dict[str, AgentDef]) -> None:
    assert agents["evaluator"].may_write == "`data/reports/` only"
    assert "Write tool" in agents["evaluator"].body
    debugger = agents["debugger"].body
    assert "Root cause first" in debugger and "regression test" in debugger
    runner = agents["test-runner"].body
    assert "last 80 lines" in runner and "exit code" in runner
    assert "Do not interpret" in runner
    assert "verbatim" in agents["log-collector"].body
    doc = agents["doc-writer"].body
    assert "Never invent" in doc and "NNNN-*.md" in doc


def test_descriptions_non_empty_and_short(agents: dict[str, AgentDef]) -> None:
    for name, agent in agents.items():
        description = agent.meta["description"]
        assert description, name
        assert len(description) < 400, name
    for name in HAIKU_AGENTS:
        assert "NOT" in agents[name].meta["description"], f"{name}: must say what it must NOT do"


def test_src_prefix_note_in_dev_and_architect(agents: dict[str, AgentDef]) -> None:
    for name in ("architect", *DEV_AGENTS):
        body = agents[name].body
        assert "are under `src/robosearch/` unless prefixed with" in body, name
        for prefix in ("`configs/`", "`tests/`", "`docs/`", "`data/`", "`scripts/`"):
            assert prefix in body, f"{name}: {prefix}"


def test_dev_agents_name_their_layer_paths(agents: dict[str, AgentDef]) -> None:
    for name in DEV_AGENTS:
        assert "/" in agents[name].meta["description"] or ".py" in agents[name].meta["description"]
