"""Child process of the kill -9 recovery tests (run as ``python -m tests.unit.index.crash_child``).

Usage: ``crash_child <index dir> stage <fault stage>`` feeds a clean batch, announces ``READY`` and
feeds a second (upserting) batch that kills the process with SIGKILL at the given stage of the
write protocol; ``crash_child <index dir> loop`` feeds batches forever, printing ``BATCH <i>``
after each durable feed, until the parent kills it.
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from robosearch.index.local_backend import make_local_backend
from robosearch.schemas import SegmentDocument, uri_from_local_path
from tests.integration.contract_support import base_manifest, make_doc

BATCH = 20


def batch_docs(i: int) -> list[SegmentDocument]:
    tag = f"batchtag{i}"
    return [
        make_doc(i * BATCH + j, overrides={"auto_caption_en": f"alpha beta {tag}"})
        for j in range(BATCH)
    ]


def main(argv: list[str]) -> None:
    path, mode = Path(argv[1]), argv[2]
    backend = make_local_backend(uri_from_local_path(path), base_manifest(), create=True)
    if mode == "stage":
        stage = argv[3]
        v1 = [make_doc(i, overrides={"auto_caption_en": "alpha beta gamma"}) for i in range(50)]
        backend.feed(v1)
        v2 = [
            make_doc(i, overrides={"auto_caption_en": "zorblax beta gamma"}) for i in range(25, 75)
        ]

        def kill(at: str) -> None:
            if at == stage:
                os.kill(os.getpid(), signal.SIGKILL)

        backend._fault_hook = kill  # pyright: ignore[reportPrivateUsage]
        print("READY", flush=True)
        backend.feed(v2)
        print("SURVIVED", flush=True)  # must never be reached
    else:
        print("STARTED", flush=True)
        i = 0
        while True:
            backend.feed(batch_docs(i))
            print(f"BATCH {i}", flush=True)
            i += 1


if __name__ == "__main__":
    main(sys.argv)
