"""One dedicated worker thread for all MLX work of a provider instance (private).

MLX streams are thread-local: arrays created and evaluated on different Python threads can fail
with "no Stream(gpu, 0) in current thread". Loading, generating and freeing therefore all run on
ONE worker thread owned by the provider, so any caller thread may use the provider (the Provider
contract requires thread safety) and calls are serialised for free.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

__all__ = ["SingleThreadRunner"]


class SingleThreadRunner:
    def __init__(self, name: str) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"mlx-{name}")

    def run[T](self, fn: Callable[[], T]) -> T:
        """Run ``fn`` on the worker thread and return its result (exceptions propagate)."""
        return self._pool.submit(fn).result()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)
