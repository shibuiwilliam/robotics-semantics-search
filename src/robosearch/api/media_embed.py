"""Cached image embeddings of the media evaluation (ADR-0023 D-11, task P7-D3a).

DuckDB or tantivy plus torch in ONE process can segfault on the reference machine, and the
end-to-end pass needs both an index and a SigLIP2 vector for every keyframe. The evaluation
therefore runs in two processes:

1. ``er media-eval embed`` loads ONLY the image embedder (no index, no catalog), embeds the
   keyframes of the sample exactly as the media route would see them (stored frame, PNG, the
   route's ffmpeg decode, then ``embed_images``) and stores the vectors in the run directory
   (:data:`CACHE_FILE`, a local operational file: no absolute path, no pixel);
2. ``er media-eval e2e`` opens the index in a process that never imports torch and hands a
   :class:`CachedImageEmbedder` to the REAL
   :class:`~robosearch.search.media_query.MediaQueryService`.

The cache is keyed by the sha256 of the decoded pixels the service passes to the embedder (the
identity of :attr:`ERFrame.image_sha256`) and carries the pins of the embedder (provider, model,
revision, dims) and a sha256 per vector. :class:`CachedImageEmbedder` FAILS CLOSED: a frame
without a vector, a vector whose digest or width is wrong, or a pin that differs from the index
manifest (the service checks :attr:`CachedImageEmbedder.info` against it) is an error, never a
silent zero.

This module imports numpy and the provider Protocols only (a test asserts that importing it pulls
in neither ``duckdb``, ``tantivy`` nor ``torch``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.api.media_frames import KeyframeSource, MediaEvalConfig
from robosearch.providers.base import EmbedRole, ImageTextEmbedder, ProviderInfo
from robosearch.schemas.er import canonical_json_bytes
from robosearch.search.media_query import MediaConfig, MediaDecoder
from robosearch.settings import Tier

__all__ = [
    "CACHE_FILE",
    "CACHE_SCHEMA",
    "CachedImageEmbedder",
    "EmbedReport",
    "EmbeddingCache",
    "EmbeddingCacheError",
    "EmbeddingPins",
    "embed_sample",
    "pixel_key",
    "read_sample_ids",
]

CACHE_FILE: Final[str] = "embeddings.json"
CACHE_SCHEMA: Final[str] = "er-media-eval-embeddings-v1"
_UNIT_TOL: Final[float] = 1e-3
_BATCH: Final[int] = 8


class EmbeddingCacheError(RuntimeError):
    """The cache is missing, malformed, mismatched or lacks a vector (fail closed)."""


def pixel_key(pixels: NDArray[np.uint8]) -> str:
    """sha256 of ``b"RGB" || H (4 bytes) || W (4 bytes) || pixel bytes``: the identity of
    :attr:`robosearch.providers.base.ERFrame.image_sha256`, so a frame is the same key whoever
    holds it."""
    arr = np.ascontiguousarray(pixels, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise EmbeddingCacheError(f"a frame must be (H, W, 3) uint8, got {arr.shape}")
    digest = hashlib.sha256()
    digest.update(b"RGB")
    digest.update(int(arr.shape[0]).to_bytes(4, "big"))
    digest.update(int(arr.shape[1]).to_bytes(4, "big"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class EmbeddingPins:
    """The identity of the embedding space of a cache (what the index manifest is checked with)."""

    provider: str
    model: str
    revision: str | None
    dims: int

    @classmethod
    def from_info(cls, info: ProviderInfo, dims: int | None = None) -> EmbeddingPins:
        width = info.dims if info.dims is not None else dims
        if width is None:
            raise EmbeddingCacheError("the embedder reports no dims")
        return cls(info.provider, info.model, info.revision, int(width))

    def to_info(self) -> ProviderInfo:
        return ProviderInfo(
            provider=self.provider,
            model=self.model,
            revision=self.revision,
            dims=self.dims,
            tier=Tier.LOCAL,
            task="video_embed",
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "dims": self.dims,
        }


class EmbeddingCache:
    """Unit vectors by :func:`pixel_key`, the pins of the embedder and the preprocessing record.

    Canonical file bytes (sorted keys, compact, float32 little-endian base64 with a sha256 per
    vector, one trailing newline): the same vectors give the same bytes and :attr:`sha256`.
    """

    def __init__(
        self,
        pins: EmbeddingPins,
        vectors: Mapping[str, NDArray[np.float32]],
        preprocessing: Mapping[str, Any],
    ) -> None:
        self.pins = pins
        self.preprocessing = dict(preprocessing)
        self.vectors: dict[str, NDArray[np.float32]] = {}
        for key, vec in vectors.items():
            self.vectors[key] = self._checked(vec)

    def _checked(self, vec: NDArray[np.float32]) -> NDArray[np.float32]:
        arr = np.asarray(vec, dtype="<f4")
        if arr.shape != (self.pins.dims,):
            raise EmbeddingCacheError(f"a vector has shape {arr.shape}, pins say {self.pins.dims}")
        if not bool(np.isfinite(arr).all()):
            raise EmbeddingCacheError("a vector is not finite")
        if abs(float(np.linalg.norm(arr)) - 1.0) > _UNIT_TOL:
            raise EmbeddingCacheError("a vector is not L2-normalised")
        return np.ascontiguousarray(arr, dtype=np.float32)

    def with_vectors(self, extra: Mapping[str, NDArray[np.float32]]) -> EmbeddingCache:
        return EmbeddingCache(self.pins, {**self.vectors, **extra}, self.preprocessing)

    def to_bytes(self) -> bytes:
        body: dict[str, Any] = {
            "schema": CACHE_SCHEMA,
            "pins": self.pins.to_json(),
            "preprocessing": self.preprocessing,
            "vectors": {
                key: {
                    "sha256": hashlib.sha256(vec.astype("<f4").tobytes()).hexdigest(),
                    "f32_b64": base64.b64encode(vec.astype("<f4").tobytes()).decode("ascii"),
                }
                for key, vec in sorted(self.vectors.items())
            },
        }
        return canonical_json_bytes(body) + b"\n"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def save(self, path: Path) -> None:
        """Atomic write (temp file, fsync, rename)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(self.to_bytes())
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> EmbeddingCache:
        """Read and verify a cache file; every defect is an :class:`EmbeddingCacheError`."""
        try:
            raw: object = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise EmbeddingCacheError(
                "no embeddings cache in the run directory: run `er media-eval embed` first"
            ) from None
        except (OSError, ValueError):
            raise EmbeddingCacheError("the embeddings cache is unreadable") from None
        if not isinstance(raw, dict):
            raise EmbeddingCacheError("the embeddings cache is not a JSON object")
        doc = cast("dict[str, Any]", raw)
        if doc.get("schema") != CACHE_SCHEMA:
            raise EmbeddingCacheError(f"the embeddings cache is not {CACHE_SCHEMA}")
        try:
            p = doc["pins"]
            pins = EmbeddingPins(
                str(p["provider"]),
                str(p["model"]),
                None if p["revision"] is None else str(p["revision"]),
                int(p["dims"]),
            )
            vectors: dict[str, NDArray[np.float32]] = {}
            for key, entry in cast("dict[str, Any]", doc["vectors"]).items():
                data = base64.b64decode(str(entry["f32_b64"]), validate=True)
                if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                    raise EmbeddingCacheError("a cached vector does not match its sha256")
                vectors[str(key)] = np.frombuffer(data, dtype="<f4").astype(np.float32)
            cache = cls(pins, vectors, cast("dict[str, Any]", doc.get("preprocessing", {})))
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingCacheError(
                f"the embeddings cache is malformed ({type(exc).__name__})"
            ) from None
        return cache


class CachedImageEmbedder:
    """An :class:`ImageTextEmbedder` that answers from an :class:`EmbeddingCache` (no model).

    ``info`` carries the pins of the cache, so the service's manifest check (invariant 12) compares
    the REAL embedding space with the index. ``embed_images`` raises for a frame without a vector
    and ``embed_texts`` always raises: nothing is ever invented.
    """

    def __init__(self, cache: EmbeddingCache) -> None:
        self._cache = cache
        self._info = cache.pins.to_info()

    @property
    def info(self) -> ProviderInfo:
        return self._info

    @property
    def cache_sha256(self) -> str:
        return self._cache.sha256

    def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
        rows: list[NDArray[np.float32]] = []
        for frame in frames:
            key = pixel_key(frame)
            vec = self._cache.vectors.get(key)
            if vec is None:
                raise EmbeddingCacheError(
                    f"no cached vector for the frame {key[:12]}: run `er media-eval embed` "
                    "for this sample (frame fraction, camera and decoder must be the same)"
                )
            rows.append(vec)
        return (
            np.stack(rows).astype(np.float32)
            if rows
            else np.zeros((0, self._cache.pins.dims), np.float32)
        )

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        del texts, role
        raise EmbeddingCacheError("the cached embedder cannot embed text")

    def close(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class EmbedReport:
    """What :func:`embed_sample` did."""

    n_episodes: int
    n_cached_before: int
    n_embedded: int
    skipped: tuple[tuple[str, str], ...]
    cache_sha256: str


def read_sample_ids(run_path: Path) -> tuple[str, ...]:
    """The episode ids of ``sample.json`` of a run directory (no catalog, no lake)."""
    try:
        doc = json.loads((run_path / "sample.json").read_text(encoding="utf-8"))
        return tuple(str(e["episode_id"]) for e in doc["episodes"])
    except FileNotFoundError:
        raise EmbeddingCacheError(
            "the run directory has no sample.json: run `er media-eval run` first"
        ) from None
    except (OSError, ValueError, KeyError, TypeError):
        raise EmbeddingCacheError("sample.json is unreadable") from None


def embed_sample(
    episode_ids: Sequence[str],
    keyframes: KeyframeSource,
    embedder: ImageTextEmbedder,
    decoder: MediaDecoder,
    media: MediaConfig,
    config: MediaEvalConfig,
    cache_path: Path,
    *,
    on_batch: Callable[[int], None] | None = None,
) -> EmbedReport:
    """Embed the keyframe of every sampled episode into ``cache_path`` (resumable).

    Each frame is the stored keyframe, PNG-encoded, decoded by the route's decoder
    (``decoder.decode_image`` with the media long side) and then embedded with ``embed_images`` in
    batches; the key is the hash of the decoded pixels, which is what the media service hands to its
    embedder. A cache written by another embedder (different pins) is an error. The file is
    rewritten after every batch. An episode without a rendered camera is skipped with a reason.
    """
    info = embedder.info
    existing = EmbeddingCache.load(cache_path) if cache_path.is_file() else None
    preprocessing: dict[str, Any] = {
        "frame_fraction": config.frame_fraction,
        "camera": config.camera,
        "route_decode_long_side_px": media.limits.long_side_px,
        "pooling": media.video_pooling,
    }
    if existing is not None:
        want = EmbeddingPins.from_info(info, existing.pins.dims)
        if existing.pins != want:
            raise EmbeddingCacheError(
                "the cache was written by another embedder (pins differ): move it aside"
            )
        if existing.preprocessing != preprocessing:
            raise EmbeddingCacheError(
                "the cache was written with another preprocessing (frame fraction or camera)"
            )
    vectors: dict[str, NDArray[np.float32]] = {} if existing is None else dict(existing.vectors)
    before = len(vectors)
    skipped: list[tuple[str, str]] = []
    todo: dict[str, NDArray[np.uint8]] = {}
    for eid in episode_ids:
        kf = keyframes.keyframe(eid)
        if kf is None:
            skipped.append((eid, "no_rendered_frames"))
            continue
        pixels = np.asarray(
            decoder.decode_image(kf.png, long_side_px=media.limits.long_side_px), dtype=np.uint8
        )
        key = pixel_key(pixels)
        if key not in vectors and key not in todo:
            todo[key] = pixels
    pins: EmbeddingPins | None = None if existing is None else existing.pins
    keys = list(todo)
    for start in range(0, len(keys), _BATCH):
        chunk = keys[start : start + _BATCH]
        rows = np.asarray(embedder.embed_images([todo[k] for k in chunk]), dtype=np.float32)
        if rows.ndim != 2 or rows.shape[0] != len(chunk):
            raise EmbeddingCacheError(f"the embedder returned shape {rows.shape} for {len(chunk)}")
        if pins is None:
            pins = EmbeddingPins.from_info(info, int(rows.shape[1]))
        for k, row in zip(chunk, rows, strict=True):
            vectors[k] = row
        EmbeddingCache(pins, vectors, preprocessing).save(cache_path)  # validates every vector
        if on_batch is not None:
            on_batch(len(vectors))
    if pins is None:  # nothing to embed and no cache: an empty sample
        raise EmbeddingCacheError("no keyframe could be embedded")
    cache = EmbeddingCache(pins, vectors, preprocessing)
    if len(keys) == 0 and existing is None:
        raise EmbeddingCacheError("no keyframe could be embedded")
    if len(keys) > 0 or existing is None:
        cache.save(cache_path)
    return EmbedReport(
        n_episodes=len(episode_ids),
        n_cached_before=before,
        n_embedded=len(keys),
        skipped=tuple(skipped),
        cache_sha256=cache.sha256,
    )
