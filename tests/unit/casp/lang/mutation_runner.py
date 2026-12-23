"""Apply each hand-written mutant to a temporary copy of ``casp/lang`` and run the tests on it.

Usage (from the repository root)::

    uv run --no-sync python -m tests.unit.casp.lang.mutation_runner [--jobs 4] [--only V01,I03]

A mutant is KILLED when the suite fails with at least one failing test (an import or collection
error alone does not count). The control run (no mutation) must pass, which proves the harness
(``conftest.py`` aliasing the package) does not itself break the tests.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from tests.unit.casp.lang.mutants import MUTANTS, Mutant

ROOT = Path(__file__).resolve().parents[4]
LANG = ROOT / "src" / "robosearch" / "casp" / "lang"
SUITE = "tests/unit/casp/lang"
IGNORED = ("test_mutants.py", "test_properties.py")  # the harness itself; slow subprocess tests


@dataclass(frozen=True)
class Outcome:
    mutant_id: str
    what: str
    killed: bool
    failed_tests: tuple[str, ...]
    note: str = ""


def occurrences(mutant: Mutant) -> int:
    return (LANG / mutant.module).read_text(encoding="utf-8").count(mutant.old)


def _run_suite(directory: Path) -> tuple[int, str]:
    env = {**os.environ, "CASP_LANG_MUTANT_DIR": str(directory), "HF_HUB_OFFLINE": "1"}
    args = [
        sys.executable,
        "-m",
        "pytest",
        SUITE,
        "-q",
        "-x",
        "--tb=no",
        "-p",
        "no:cacheprovider",
        "-rf",
        "-W",
        "ignore",
    ]
    for name in IGNORED:
        args.extend(["--ignore", f"{SUITE}/{name}"])
    done = subprocess.run(
        args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, check=False
    )
    return done.returncode, done.stdout + done.stderr


def run_mutant(mutant: Mutant | None) -> Outcome:
    """Run the suite on a copy with ``mutant`` applied (``None`` = the control)."""
    with tempfile.TemporaryDirectory(prefix="casp-mutant-") as tmp:
        target = Path(tmp) / "lang"
        shutil.copytree(LANG, target, ignore=shutil.ignore_patterns("__pycache__"))
        if mutant is not None:
            path = target / mutant.module
            text = path.read_text(encoding="utf-8")
            if text.count(mutant.old) != 1:
                return Outcome(mutant.mutant_id, mutant.what, False, (), "snippet not found once")
            path.write_text(text.replace(mutant.old, mutant.new), encoding="utf-8")
        code, output = _run_suite(target)
    failed = tuple(
        line.split(" ", 1)[1].split(" - ")[0].strip()
        for line in output.splitlines()
        if line.startswith("FAILED ")
    )
    if mutant is None:
        return Outcome(
            "control", "no mutation", code == 0, failed, "" if code == 0 else output[-400:]
        )
    return Outcome(mutant.mutant_id, mutant.what, bool(failed), failed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    wanted = {m for m in args.only.split(",") if m}
    mutants = [m for m in MUTANTS if not wanted or m.mutant_id in wanted]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        control = pool.submit(run_mutant, None)
        results = list(pool.map(run_mutant, mutants))
    base = control.result()
    print(f"control (no mutation): {'PASS' if base.killed else 'FAIL'} {base.note}")
    survivors = 0
    for outcome in results:
        status = "KILLED " if outcome.killed else "SURVIVED"
        first = outcome.failed_tests[0] if outcome.failed_tests else outcome.note
        print(f"{outcome.mutant_id:5} {status} {outcome.what} | {first}")
        survivors += 0 if outcome.killed else 1
    print(f"{len(results) - survivors}/{len(results)} mutants killed")
    return 0 if base.killed and survivors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
