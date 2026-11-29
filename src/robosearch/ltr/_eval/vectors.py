"""Persisted query vectors and the replaying embedders (ADR-0009 D7.2).

The first run of a harness embeds every evaluation query on ``device=cpu`` and writes the keyed
vectors under the run directory; the baseline and every model of the run use the STORED vectors and
a rerun replays them, which removes embedder device nondeterminism from the baseline. The cache sits
BELOW the orchestrator: the three query-side embedders are wrapped, so the orchestrator, the router
and the reranker see exactly what production sees, only the numbers come from the cache.

Keys: text embedders ``"<space>|<embedder>|<role>|<text>"`` (``space`` = ``text`` /
``image_text``), the time-series embedder ``"ts|<embedder>|<sha256 of the window bytes>"`` (one
row per window). ``<embedder>`` is the identity of the provider that produced the rows (provider,
model, revision, dims; for time series also the window spec), so vectors of one embedder can never
be served for another. The identities are also stored in the cache file and a reused run directory
whose stored identity differs from the embedder now attached is REFUSED
(:class:`VectorCacheMismatch`).
Files::

    <dir>/query_vectors.npz   arrays named by sha256(key)
    <dir>/query_vectors.json  {"keys": {sha256(key): key}, "embedders": {space: identity},
                               "vectors_sha256": ...}

``vectors_sha256`` is the sha256 over the sorted ``(key, sha256 of the row bytes)`` lines, so it
is a function of the content only.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._eval.fsio import atomic_write_bytes
from robosearch.providers.base import (
    EmbedRole,
    ImageTextEmbedder,
    ProviderInfo,
    TextEmbedder,
    TSEmbedder,
    TSEmbedderSpec,
)

__all__ = [
    "ReplayImageText",
    "ReplayTS",
    "ReplayText",
    "VectorCache",
    "VectorCacheMismatch",
    "VectorMissError",
    "embedder_identity",
]

F32 = NDArray[np.float32]
NPZ_FILE: Final[str] = "query_vectors.npz"
INDEX_FILE: Final[str] = "query_vectors.json"


class VectorMissError(KeyError):
    """A vector is not in the cache and no embedder is attached to compute it."""


class VectorCacheMismatch(ValueError):
    """The cache holds vectors of another embedder than the one now attached."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def embedder_identity(info: ProviderInfo, spec: TSEmbedderSpec | None = None) -> str:
    """Stable identity string of an embedder: provider, model, revision, dims (+ window spec)."""
    parts = [info.provider, info.model, info.revision or "-", str(info.dims)]
    if spec is not None:
        parts += [f"win{spec.window_len}", f"hz{spec.sample_rate_hz:g}", f"c{spec.channels}"]
    return "/".join(parts)


class VectorCache:
    """Thread-safe ``key -> float32 vector`` store with deterministic persistence."""

    def __init__(
        self, entries: dict[str, F32] | None = None, embedders: dict[str, str] | None = None
    ) -> None:
        self._entries: dict[str, F32] = dict(entries or {})
        self._embedders: dict[str, str] = dict(embedders or {})
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def embedders(self) -> dict[str, str]:
        """``{space: embedder identity}`` of the vectors held (stored in the cache file)."""
        with self._lock:
            return dict(self._embedders)

    def bind(self, space: str, identity: str) -> None:
        """Record that ``space`` is served by ``identity``; refuse a different stored identity."""
        with self._lock:
            known = self._embedders.setdefault(space, identity)
        if known != identity:
            raise VectorCacheMismatch(
                f"the vector cache holds {space!r} vectors of embedder {known!r} but the "
                f"embedder now attached is {identity!r}; use a new run directory or "
                "--fresh-vectors instead of replaying vectors of another embedder"
            )

    def identity(self, space: str) -> str:
        """Identity bound to ``space`` (``unbound`` for a cache without that space)."""
        with self._lock:
            return self._embedders.get(space, "unbound")

    def get(self, key: str) -> F32 | None:
        with self._lock:
            vec = self._entries.get(key)
            if vec is None:
                self._misses += 1
            else:
                self._hits += 1
            return vec

    def put(self, key: str, vec: F32) -> None:
        arr = np.array(vec, dtype=np.float32, copy=True)
        arr.setflags(write=False)
        with self._lock:
            self._entries[key] = arr

    def sha256(self) -> str:
        with self._lock:
            lines = [
                f"{k}\t{_sha(np.ascontiguousarray(v, dtype=np.float32).tobytes())}"
                for k, v in sorted(self._entries.items())
            ]
        return _sha("\n".join(lines).encode("utf-8"))

    def save(self, directory: Path) -> str:
        """Atomically write the cache into ``directory``; returns :meth:`sha256`."""
        with self._lock:
            items = sorted(self._entries.items())
        names = {_sha(k.encode("utf-8")): k for k, _ in items}
        buf = io.BytesIO()
        arrays: dict[str, Any] = {_sha(k.encode("utf-8")): v for k, v in items}
        np.savez(buf, **arrays)
        digest = self.sha256()
        atomic_write_bytes(directory / NPZ_FILE, buf.getvalue())
        meta = json.dumps(
            {"keys": names, "embedders": self.embedders, "vectors_sha256": digest},
            sort_keys=True,
            indent=1,
        )
        atomic_write_bytes(directory / INDEX_FILE, (meta + "\n").encode("utf-8"))
        return digest

    @classmethod
    def load(cls, directory: Path) -> VectorCache:
        """Read a saved cache (none gives an empty one); verifies the recorded sha256."""
        index = directory / INDEX_FILE
        if not index.is_file() or not (directory / NPZ_FILE).is_file():
            return cls()
        meta = json.loads(index.read_text(encoding="utf-8"))
        names: dict[str, str] = meta["keys"]
        entries: dict[str, F32] = {}
        with np.load(directory / NPZ_FILE) as npz:
            for name, key in names.items():
                entries[key] = np.asarray(npz[name], dtype=np.float32)
        cache = cls(entries, dict(meta.get("embedders", {})))
        if cache.sha256() != meta["vectors_sha256"]:
            raise ValueError("query_vectors.npz does not match its recorded sha256")
        return cache


class ReplayText:
    """``TextEmbedder`` that serves cached rows and embeds (and stores) only the misses."""

    def __init__(self, inner: TextEmbedder | None, cache: VectorCache, space: str = "text") -> None:
        self._inner = inner
        self._cache = cache
        self._space = space
        if inner is not None:
            cache.bind(space, embedder_identity(inner.info))

    def key_of(self, text: str, role: EmbedRole) -> str:
        """The cache key of ``text``: space, embedder identity, role and text."""
        return f"{self._space}|{self._cache.identity(self._space)}|{role}|{text}"

    @property
    def info(self) -> ProviderInfo:
        if self._inner is None:
            raise VectorMissError("a replay-only embedder has no provider info")
        return self._inner.info

    def close(self) -> None:
        return None

    def embed_texts(self, texts: Sequence[str], *, role: EmbedRole = "document") -> F32:
        keys = [self.key_of(t, role) for t in texts]
        rows: list[F32 | None] = [self._cache.get(k) for k in keys]
        todo = [i for i, r in enumerate(rows) if r is None]
        if todo:
            if self._inner is None:
                raise VectorMissError(f"no cached vector for {keys[todo[0]][:80]!r}")
            fresh = np.asarray(
                self._inner.embed_texts([texts[i] for i in todo], role=role), dtype=np.float32
            )
            for slot, i in enumerate(todo):
                self._cache.put(keys[i], fresh[slot])
                rows[i] = fresh[slot]
        if not rows:
            assert self._inner is not None
            return self._inner.embed_texts([], role=role)
        return np.stack([r for r in rows if r is not None]).astype(np.float32, copy=False)


class ReplayImageText(ReplayText):
    """Image-text embedder: cached text rows, frames pass through (never used by text queries)."""

    def __init__(self, inner: ImageTextEmbedder | None, cache: VectorCache) -> None:
        super().__init__(inner, cache, "image_text")
        self._image_inner = inner

    def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> F32:
        if self._image_inner is None:
            raise VectorMissError("a replay-only image-text embedder cannot embed frames")
        return self._image_inner.embed_images(frames)


class ReplayTS:
    """``TSEmbedder`` caching one row per window (key = sha256 of the float32 window bytes)."""

    def __init__(
        self, inner: TSEmbedder | None, cache: VectorCache, spec: TSEmbedderSpec | None = None
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._spec = spec
        if inner is not None:
            cache.bind("ts", embedder_identity(inner.info, inner.spec))

    @property
    def info(self) -> ProviderInfo:
        if self._inner is None:
            raise VectorMissError("a replay-only embedder has no provider info")
        return self._inner.info

    @property
    def spec(self) -> TSEmbedderSpec:
        if self._inner is not None:
            return self._inner.spec
        if self._spec is None:
            raise VectorMissError("a replay-only TS embedder needs an explicit spec")
        return self._spec

    def close(self) -> None:
        return None

    def embed_windows(self, windows: NDArray[np.float32]) -> F32:
        arr = np.ascontiguousarray(windows, dtype=np.float32)
        ident = self._cache.identity("ts")
        keys = [f"ts|{ident}|{_sha(arr[i].tobytes())}" for i in range(arr.shape[0])]
        rows: list[F32 | None] = [self._cache.get(k) for k in keys]
        todo = [i for i, r in enumerate(rows) if r is None]
        if todo:
            if self._inner is None:
                raise VectorMissError("no cached time-series vector for a window")
            fresh = np.asarray(self._inner.embed_windows(arr[todo]), dtype=np.float32)
            for slot, i in enumerate(todo):
                self._cache.put(keys[i], fresh[slot])
                rows[i] = fresh[slot]
        return np.stack([r for r in rows if r is not None]).astype(np.float32, copy=False)
