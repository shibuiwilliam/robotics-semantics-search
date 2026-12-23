#!/usr/bin/env python3
"""Plan task-board helper (stdlib only; orchestrator use).

The plan is split: the hub PLAN.md (dashboard, roadmap, ADR registry) plus the plan files under
docs/plans/ (see docs/plans/README.md). Task rows are read from PLAN.md and from every
docs/plans/tasks-*.md together; --log appends to the newest docs/plans/log-phase-N.md.

    python3 scripts/plan_status.py            # print dashboard + ready queue
    python3 scripts/plan_status.py --check    # validate plan files (exit 1 on errors)
    python3 scripts/plan_status.py --update   # rewrite the DASHBOARD block in PLAN.md
    python3 scripts/plan_status.py --set P0-01 DOING [ID STATUS ...]   # set status + dashboard
    python3 scripts/plan_status.py --log "P0-01 | dispatched | architect"   # dated log line

Task rows are 7-column markdown tables:
    | ID | Task | Agent | Deps | Size | Acceptance | Status |
Cells must not contain a pipe character. Phase = the nearest preceding "## Phase N" or
"### Phase N" header in the same file (reset at the start of each file).
--check also enforces MAX_PLAN_FILE_BYTES on PLAN.md and docs/plans/*.md, and that every
docs/plans/tasks-phase-N.md has at least one task row.
"""

from __future__ import annotations

import datetime as dt
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "PLAN.md"
PLANS_DIR = ROOT / "docs" / "plans"
ID_PAT = r"(?:P\d-[0-9A-Za-z]+|CP-\d+|RV-\d+[A-Za-z]?|G\d)"
ID_RE = re.compile(rf"^{ID_PAT}$")
DEP_RE = re.compile(ID_PAT)
PHASE_RE = re.compile(r"^#{2,3} Phase (\d)")
# log-phase-7.md, then log-phase-7-2.md (size split): ordered by (phase, part)
LOG_RE = re.compile(r"log-phase-(\d+)(?:-(\d+))?\.md")
STATUSES = ("TODO", "DOING", "DONE", "BLOCKED", "DROPPED")
START, END = "<!-- DASHBOARD:START -->", "<!-- DASHBOARD:END -->"
MAX_DOING = 7  # CLAUDE.md section 10.6: <=4 writers + <=3 helpers
MAX_PLAN_FILE_BYTES = 32768  # docs/plans/README.md size policy
FINISHED = ("DONE", "DROPPED")


@dataclass
class Task:
    tid: str
    phase: str
    title: str
    agent: str
    size: str
    deps: list[str]
    status: str
    line: int  # 1-based line number in the file that holds the row
    path: Path  # file that holds the row


Tasks = dict[str, Task]


def rel(path: Path) -> str:
    """Repo-relative path for messages (absolute if outside the repo)."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def parse(text: str, path: Path = PLAN) -> tuple[Tasks, list[str]]:
    tasks: Tasks = {}
    errors: list[str] = []
    phase = "-"
    for n, line in enumerate(text.splitlines(), 1):
        where = f"{rel(path)}:{n}"
        m = PHASE_RE.match(line)
        if m:
            phase = m.group(1)
            continue
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if not cells or not ID_RE.match(cells[0]):
            continue
        if len(cells) != 7:
            errors.append(f"{where}: {cells[0]} has {len(cells)} cells (need 7; no pipes in cells)")
            continue
        tid, title, agent, deps, size, _acceptance, raw_status = cells
        if ".." in deps:
            errors.append(f"{where}: {tid} deps use a range ('..'); list IDs explicitly")
        status = raw_status.strip("`* ").upper()
        if tid in tasks:
            errors.append(f"{where}: duplicate id {tid}")
        if status not in STATUSES:
            errors.append(f"{where}: {tid} bad status {status!r}")
        tasks[tid] = Task(tid, phase, title, agent, size, DEP_RE.findall(deps), status, n, path)
    return tasks, errors


def plan_files() -> list[Path]:
    """PLAN.md (hub) followed by every docs/plans/tasks-*.md, sorted."""
    return [PLAN, *sorted(PLANS_DIR.glob("tasks-*.md"))]


def parse_all(texts: dict[Path, str]) -> tuple[Tasks, list[str]]:
    tasks: Tasks = {}
    errors: list[str] = []
    for path, text in texts.items():
        file_tasks, file_errors = parse(text, path)
        errors += file_errors
        for tid, task in file_tasks.items():
            if tid in tasks:
                first = tasks[tid]
                errors.append(
                    f"{rel(path)}:{task.line}: duplicate id {tid} "
                    f"(first defined at {rel(first.path)}:{first.line})"
                )
                continue
            tasks[tid] = task
    return tasks, errors


def load() -> tuple[dict[Path, str], Tasks, list[str]]:
    texts = {path: path.read_text(encoding="utf-8") for path in plan_files()}
    tasks, errors = parse_all(texts)
    return texts, tasks, errors


def validate(tasks: Tasks) -> list[str]:
    errs: list[str] = []
    for t in tasks.values():
        for d in t.deps:
            if d not in tasks:
                errs.append(f"{t.tid}: unknown dependency {d}")
            elif t.status in ("DOING", "DONE") and tasks[d].status not in FINISHED:
                errs.append(f"{t.tid} is {t.status} but dependency {d} is {tasks[d].status}")
    state: dict[str, int] = {}

    def dfs(x: str, path: list[str]) -> None:
        state[x] = 1
        for d in tasks[x].deps:
            if d not in tasks:
                continue
            if state.get(d) == 1:
                errs.append("dependency cycle: " + " -> ".join([*path, x, d]))
            elif d not in state:
                dfs(d, [*path, x])
        state[x] = 2

    for tid in tasks:
        if tid not in state:
            dfs(tid, [])
    doing = [k for k, t in tasks.items() if t.status == "DOING"]
    if len(doing) > MAX_DOING:
        errs.append(f"{len(doing)} tasks DOING exceeds the concurrency cap {MAX_DOING}: {doing}")
    return errs


def layout_errors(tasks: Tasks) -> list[str]:
    """--check only: size limit for PLAN.md and docs/plans/*.md; a task row in each phase file."""
    errs: list[str] = []
    for path in [PLAN, *sorted(PLANS_DIR.glob("*.md"))]:
        size = path.stat().st_size
        if size > MAX_PLAN_FILE_BYTES:
            errs.append(
                f"{rel(path)}: {size} bytes exceeds MAX_PLAN_FILE_BYTES ({MAX_PLAN_FILE_BYTES})"
            )
    for path in sorted(PLANS_DIR.glob("tasks-phase-*.md")):
        if not any(t.path == path for t in tasks.values()):
            errs.append(f"{rel(path)}: no task rows")
    return errs


def ready(tasks: Tasks) -> list[str]:
    return [
        tid
        for tid, t in tasks.items()
        if t.status == "TODO" and all(d in tasks and tasks[d].status in FINISHED for d in t.deps)
    ]


def render(tasks: Tasks) -> str:
    phases = sorted({t.phase for t in tasks.values()})
    today = dt.date.today().isoformat()
    lines = [
        f"_Auto-generated by `scripts/plan_status.py --update` on {today}; do not edit by hand._",
        "",
        "| Phase | Total | DONE | DOING | BLOCKED | TODO | Progress |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    keys = ("DONE", "DOING", "BLOCKED", "TODO")
    total = dict.fromkeys(keys, 0)
    total_n = 0
    for p in phases:
        ts = [t for t in tasks.values() if t.phase == p and t.status != "DROPPED"]
        c = {s: sum(1 for t in ts if t.status == s) for s in keys}
        n = len(ts)
        pct = f"{100 * c['DONE'] // n}%" if n else "-"
        row = " | ".join(str(c[s]) for s in keys)
        lines.append(f"| {p} | {n} | {row} | {pct} |")
        total_n += n
        for s in keys:
            total[s] += c[s]
    pct = f"{100 * total['DONE'] // total_n}%" if total_n else "-"
    row = " | ".join(str(total[s]) for s in keys)
    lines.append(f"| **all** | {total_n} | {row} | {pct} |")
    doing = ", ".join(k for k, t in tasks.items() if t.status == "DOING") or "none"
    blocked = ", ".join(k for k, t in tasks.items() if t.status == "BLOCKED") or "none"
    lines += ["", f"**DOING:** {doing}", "", f"**BLOCKED:** {blocked}"]
    rq = ready(tasks)
    lines += ["", f"**Ready queue ({len(rq)}):** all dependencies DONE, status TODO", ""]
    for tid in rq[:40]:
        t = tasks[tid]
        lines.append(f"- `{tid}` ({t.agent}, {t.size}) {t.title}")
    if len(rq) > 40:
        lines.append(f"- ... and {len(rq) - 40} more")
    return "\n".join(lines)


def set_status(text: str, tid: str, status: str) -> str:
    """Return the text of one plan file with task `tid` set to `status` (row edited in place)."""
    status = status.upper()
    if status not in STATUSES:
        raise SystemExit(f"bad status {status!r}; use one of {STATUSES}")
    tasks, _ = parse(text)
    if tid not in tasks:
        raise SystemExit(f"unknown task id {tid}")
    lines = text.split("\n")
    idx = tasks[tid].line - 1
    cells = lines[idx].rstrip().strip("|").split("|")
    cells[-1] = f" {status} "
    lines[idx] = "|" + "|".join(cells) + "|"
    return "\n".join(lines)


def apply_set(args: list[str]) -> None:
    """--set ID STATUS [ID STATUS ...]: edit each row in the file that contains it."""
    if len(args) < 2 or len(args) % 2:
        raise SystemExit("usage: --set ID STATUS [ID STATUS ...]")
    texts, tasks, _ = load()
    touched: list[Path] = []
    for tid, st in zip(args[::2], args[1::2], strict=True):
        if tid not in tasks:
            raise SystemExit(f"unknown task id {tid}")
        path = tasks[tid].path
        texts[path] = set_status(texts[path], tid, st)
        if path not in touched:
            touched.append(path)
    for path in touched:
        path.write_text(texts[path], encoding="utf-8")


def latest_log() -> Path:
    """Newest docs/plans/log-phase-N[-K].md (the file --log appends to).

    ``log-phase-7.md`` is part 1 and ``log-phase-7-2.md`` part 2 of the same phase log (split at the
    32 KB size policy); ordering is by phase number, then part number.
    """
    logs: list[tuple[tuple[int, int], Path]] = []
    for path in PLANS_DIR.glob("log-phase-*.md"):
        m = LOG_RE.fullmatch(path.name)
        if m:
            logs.append(((int(m.group(1)), int(m.group(2) or 1)), path))
    if not logs:
        raise SystemExit("no docs/plans/log-phase-N.md found; create the phase log first")
    return max(logs, key=lambda item: item[0])[1]


def append_log(entry: str) -> int:
    """--log "IDs | event | evidence": append a dated line to the newest log-phase-N.md."""
    if not entry:
        raise SystemExit('usage: --log "IDs | event | evidence"')
    path = latest_log()
    text = path.read_text(encoding="utf-8")
    stamp = dt.date.today().isoformat()
    path.write_text(text.rstrip("\n") + f"\n- {stamp} | {entry}\n", encoding="utf-8")
    return 0


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--log":  # --log "IDs | event | evidence"
        return append_log(" ".join(sys.argv[2:]).strip())
    if mode == "--set":  # --set ID STATUS [ID STATUS ...]
        apply_set(sys.argv[2:])
        mode = "--update"
    texts, tasks, errs = load()
    errs += validate(tasks)
    if mode == "--check":
        errs += layout_errors(tasks)
        for e in errs:
            print("ERROR:", e)
        print(f"{len(tasks)} tasks parsed, {len(errs)} error(s)")
        return 1 if errs else 0
    block = render(tasks)
    if mode == "--update":
        text = texts[PLAN]
        if START not in text or END not in text:
            print("ERROR: dashboard markers missing in PLAN.md")
            return 1
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        PLAN.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")
        print(f"dashboard updated ({len(tasks)} tasks, {len(errs)} error(s))")
    else:
        print(block)
    for e in errs:
        print("WARNING:", e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
