"""Subprocess entry point of the orphan / signal tests: a tiny ``run_shards`` parent.

``python -m tests.unit.sim._signal_parent <pids-file> [<parent-watch-sec>]`` runs one hanging fake
worker (which starts a ``sleep`` grandchild, like ffmpeg), writes ``parent worker grandchild``
pids to ``<pids-file>`` and blocks inside ``run_shards`` until killed or signalled.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from robosearch.sim._pass2.shards import ShardJob, run_shards
from tests.unit.sim import _fake_shard_workers as fw


def main() -> int:
    pids_file = Path(sys.argv[1])
    watch = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2

    def on_message(shard_id: str, message: object) -> None:
        if isinstance(message, tuple) and message and message[0] == "pids":
            pids_file.write_text(f"{os.getpid()} {message[1]} {message[2]}\n", encoding="utf-8")

    run_shards(
        [ShardJob("s0", None, 600.0)],
        fw.hang_with_grandchild,
        max_workers=1,
        on_message=on_message,
        parent_watch_sec=watch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
