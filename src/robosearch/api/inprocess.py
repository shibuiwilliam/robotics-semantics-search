"""The API as an in-process transport (PLAN.md P4-08): the real app without a network port.

:func:`open_transport` builds ``create_app`` with LTR serving enabled and yields a Starlette
``TestClient`` over it, with a loopback ``base_url`` so the write routes accept it (ADR-0013
D-12). The caller of the simulator (``robosearch simulate``) passes it to
``robosearch.ltr.simulation.main(argv, open_transport=...)``; this module itself imports nothing of
L5 (only ``api/serving.py`` does), so the transport is typed by its concrete class.

Nothing listens on a socket. Entering runs the application startup (index, embedders, DTW cache,
models, feature log, feedback sink); leaving runs the shutdown, which flushes the logs. A server
error answers its status (``raise_server_exceptions=False``) like a real server, so the caller sees
a failed request instead of an exception. The caller pins ``OMP_NUM_THREADS=1`` BEFORE importing
this module (torch and LightGBM share the process).
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Final

from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import DEFAULT_HOST, ApiConfig, LtrServingConfig
from robosearch.settings import Settings

__all__ = ["BASE_URL", "open_transport"]

BASE_URL: Final[str] = f"http://{DEFAULT_HOST}:8000"


@contextmanager
def open_transport(settings: Settings, index_name: str) -> Generator[TestClient]:
    """The real API over ``<data_dir>/index/<index_name>`` as an HTTP client.

    A missing or refused index leaves the app degraded (``/v1/health`` answers 503 with the
    reason); it is the caller's preflight that reports it.
    """
    config = ApiConfig(ltr=LtrServingConfig(enabled=True))
    app = create_app(settings, config=config, index_name=index_name)
    with TestClient(app, base_url=BASE_URL, raise_server_exceptions=False) as client:
        yield client
