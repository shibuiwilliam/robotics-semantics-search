"""Query-vector resolution (CLAUDE.md 3.2 step 2): embed ONCE per query, keyed by the vector key.

Sources of a vector, by ``QueryVectorKey``:

* ``vector_queries`` of the plan: an explicit ``vector`` is used as given, ``embed_text`` is
  embedded here with ``role="query"`` (``text_to_text_emb`` by the text embedder,
  ``text_to_video_*`` by the image-text embedder; ONE batch per embedder). Backends never embed.
* an example segment: its STORED vectors (``example_text_to_text_emb``,
  ``example_video_to_video_wrist/third``, ``motion_to_canonical``, ``motion_to_robot``), as
  fetched, never re-encoded; a null stored vector (unrendered example, no robot embedding) simply
  yields no key.
* a query waveform: embedded by the time-series embedder into ``motion_to_canonical``;
* an example video clip (``ExampleMedia``): every frame embedded by the image-text embedder, the
  unit rows mean-pooled exactly like indexing (:func:`pool_unit_rows`) into the requested
  ``example_video_to_video_*`` keys.

Precedence of one key: an explicit plan vector, then the clip, then (``waveform_wins``) the
waveform, then the example's stored vector, then (default) the waveform. So a user clip or waveform
overrides the stored vector of the example it is combined with, and a waveform that was only CUT
from the example segment (the default) never re-encodes what the index already stores.

Nothing here raises for a missing embedder or a degenerate vector: the key is dropped and the
reason is recorded (``Unresolved``) so the orchestrator can report the skipped leg.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.index.base import IndexBackend
from robosearch.providers.base import ImageTextEmbedder, ProviderInfo, TextEmbedder, TSEmbedder
from robosearch.schemas import (
    CHANNEL_VECTOR_KEYS,
    VECTOR_KEY_TARGET_FIELD,
    IndexManifest,
    ManifestMismatchError,
    ParsedSearchPlan,
    QueryVectorKey,
    RecallChannel,
    SegmentDocument,
)
from robosearch.schemas.raw import C_CANON

__all__ = [
    "KEY_CHANNEL",
    "ExampleMedia",
    "QueryVectorResolver",
    "ResolvedVectors",
    "Unresolved",
    "check_embedders_match_manifest",
    "embed_waveform",
    "pool_unit_rows",
]

KEY_CHANNEL: Final[dict[QueryVectorKey, RecallChannel]] = {
    key: channel for channel, keys in CHANNEL_VECTOR_KEYS.items() for key in keys
}
"""The ANN channel each query vector key is served by (every key belongs to exactly one)."""

_TEXT_KEYS: Final = frozenset({QueryVectorKey.text_to_text_emb})
_IMAGE_TEXT_KEYS: Final = frozenset(
    {QueryVectorKey.text_to_video_wrist, QueryVectorKey.text_to_video_third}
)
_SERVED_FIELDS: Final[dict[str, tuple[str, ...]]] = {
    "text embedder": ("text_emb",),
    "image-text embedder": ("video_emb_wrist", "video_emb_third_person"),
    "time-series embedder": ("motion_sensor_emb_canonical", "motion_sensor_emb_robot"),
}
_MAX_WINDOWS: Final[int] = 256
_ZERO_NORM_EPS: Final[float] = 1e-12


# ----------------------------------------------------------------------------- manifest check
def _compare(info: ProviderInfo, label: str, manifest: IndexManifest) -> list[str]:
    diffs: list[str] = []
    wanted = _SERVED_FIELDS[label]
    for vf in manifest.vector_fields:
        if vf.field not in wanted:
            continue
        if info.provider != vf.provider:
            diffs.append(
                f"{vf.field}: provider {vf.provider!r} (index) != {info.provider!r} ({label})"
            )
        if info.model != vf.model:
            diffs.append(f"{vf.field}: model {vf.model!r} (index) != {info.model!r} ({label})")
        if info.revision != vf.revision:
            diffs.append(
                f"{vf.field}: revision {vf.revision!r} (index) != {info.revision!r} ({label})"
            )
        if info.dims != vf.dims:
            diffs.append(f"{vf.field}: dims {vf.dims} (index) != {info.dims} ({label})")
    return diffs


def check_embedders_match_manifest(
    manifest: IndexManifest,
    *,
    text_embedder: TextEmbedder | None = None,
    image_embedder: ImageTextEmbedder | None = None,
    ts_embedder: TSEmbedder | None = None,
) -> None:
    """Refuse query-side embedders that are not the index's embedding spaces (invariant 12).

    For every embedder present, each manifest vector field it serves must agree on provider,
    model, revision and dims. Fields the manifest does not declare are not checked (their legs
    are skipped at query time). Raises :class:`ManifestMismatchError` listing every difference.
    """
    diffs: list[str] = []
    for label, embedder in (
        ("text embedder", text_embedder),
        ("image-text embedder", image_embedder),
        ("time-series embedder", ts_embedder),
    ):
        if embedder is not None:
            diffs.extend(_compare(embedder.info, label, manifest))
    if diffs:
        raise ManifestMismatchError(diffs)


# ----------------------------------------------------------------------------- waveform
def embed_waveform(ts_embedder: TSEmbedder, waveform: NDArray[np.float32]) -> NDArray[np.float32]:
    """Embed a ``(T, C)`` 50 Hz canonical waveform into one unit vector (zero vector if degenerate).

    The waveform is resampled (linear) when the embedder expects another rate, then cut into
    windows of ``spec.window_len`` rows with 50% overlap (a shorter waveform is edge-padded to one
    window; at most 256 evenly spread windows are used) and the window embeddings are averaged and
    re-normalised.
    """
    spec = ts_embedder.spec
    wave = np.asarray(waveform, dtype=np.float32)  # shape: (T, C)
    if wave.ndim != 2 or wave.shape[0] == 0 or wave.shape[1] != spec.channels:
        raise ValueError(f"waveform must be (T, {spec.channels}), got {wave.shape}")
    if not bool(np.isfinite(wave).all()):
        raise ValueError("waveform must be finite")
    if not math.isclose(spec.sample_rate_hz, 50.0):
        n_out = max(1, round(wave.shape[0] * spec.sample_rate_hz / 50.0))
        src = np.linspace(0.0, 1.0, wave.shape[0])
        dst = np.linspace(0.0, 1.0, n_out)
        wave = np.stack(
            [np.interp(dst, src, wave[:, c]) for c in range(wave.shape[1])], axis=1
        ).astype(np.float32)
    length = spec.window_len
    if wave.shape[0] < length:
        wave = np.pad(wave, ((0, length - wave.shape[0]), (0, 0)), mode="edge")
    last = wave.shape[0] - length
    starts: list[int] = list(range(0, last + 1, max(1, length // 2)))
    if starts[-1] != last:
        starts.append(last)
    if len(starts) > _MAX_WINDOWS:
        starts = sorted({round(last * i / (_MAX_WINDOWS - 1)) for i in range(_MAX_WINDOWS)})
    start_idx = np.asarray(starts, dtype=np.int64)  # shape: (N,)
    windows = wave[start_idx[:, None] + np.arange(length)[None, :]]  # shape: (N, window_len, C)
    rows = np.asarray(ts_embedder.embed_windows(windows), dtype=np.float64)  # shape: (N, D)
    mean = rows.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if not math.isfinite(norm) or norm < _ZERO_NORM_EPS:
        return np.zeros(mean.shape, dtype=np.float32)
    return (mean / norm).astype(np.float32)


def pool_unit_rows(rows: NDArray[np.floating]) -> NDArray[np.float32] | None:
    """Mean of the non-zero unit rows, re-normalised; ``None`` when every row is degenerate.

    The same arithmetic as the indexing stage (``pipeline/embedders.py`` ``_unit_f64`` + ``_pool``,
    float64): each frame embedding is L2-normalised (a sub-1e-12 row becomes zero and is left out),
    the survivors are averaged and the mean is re-normalised. For one frame this is that frame's
    unit vector, i.e. the indexed ``centre`` pooling; for N frames it is the ``mean4`` pooling
    generalised to N. (Re-implemented here because the pipeline helpers are private and L4 does not
    reach into L3 internals.)
    """
    x = np.asarray(rows, dtype=np.float64)  # shape: (N, D)
    if x.ndim != 2 or x.shape[0] == 0:
        return None
    if not bool(np.isfinite(x).all()):
        return None
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    ok = (norms > _ZERO_NORM_EPS).ravel()
    if not bool(ok.any()):
        return None
    unit = x[ok] / norms[ok]
    mean = unit.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if not math.isfinite(norm) or norm < _ZERO_NORM_EPS:
        return None
    return (mean / norm).astype(np.float32)


# ----------------------------------------------------------------------------- resolver
@dataclass(frozen=True, slots=True, eq=False)
class ExampleMedia:
    """User-supplied example inputs of a query-by-example (besides the stored example segment).

    ``clip`` is ``(N, H, W, 3)`` uint8 and ``clip_keys`` the ``example_video_to_video_*`` keys
    its pooled embedding fills; ``waveform_wins`` makes the plan's waveform (embedded by the
    time-series embedder) override the example's stored ``motion_to_canonical``.
    """

    clip: NDArray[np.uint8] | None = None
    clip_keys: tuple[QueryVectorKey, ...] = ()
    waveform_wins: bool = False


@dataclass(frozen=True, slots=True)
class Unresolved:
    """A query vector that could not be produced, and why (the leg is reported as skipped)."""

    key: QueryVectorKey
    reason: str

    @property
    def leg_id(self) -> str:
        return f"{KEY_CHANNEL[self.key]}:{self.key}"


@dataclass(slots=True)
class ResolvedVectors:
    vectors: dict[QueryVectorKey, NDArray[np.float32]] = field(default_factory=lambda: {})
    unresolved: list[Unresolved] = field(default_factory=lambda: [])


class QueryVectorResolver:
    """Resolves the query vectors of one query. Stateless apart from its embedders (thread-safe
    as far as the injected providers are)."""

    def __init__(
        self,
        dims: Mapping[str, int],
        *,
        text_embedder: TextEmbedder | None = None,
        image_embedder: ImageTextEmbedder | None = None,
        ts_embedder: TSEmbedder | None = None,
    ) -> None:
        self._dims = dict(dims)  # vector field -> manifest dims
        self._text = text_embedder
        self._image = image_embedder
        self._ts = ts_embedder

    # ------------------------------------------------------------------ helpers
    def _accept(
        self, out: ResolvedVectors, key: QueryVectorKey, raw: Sequence[float] | NDArray[np.floating]
    ) -> None:
        field_name = VECTOR_KEY_TARGET_FIELD[key]
        want = self._dims.get(field_name)
        if want is None:
            out.unresolved.append(Unresolved(key, f"the index has no {field_name} vector field"))
            return
        with np.errstate(
            over="ignore"
        ):  # a float64 beyond float32 range becomes inf: rejected below
            vec = np.asarray(raw, dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != want:
            out.unresolved.append(
                Unresolved(key, f"vector shape {tuple(vec.shape)} != ({want},) of the index")
            )
            return
        if not bool(np.isfinite(vec).all()):
            out.unresolved.append(Unresolved(key, "query vector is not finite"))
            return
        if float(np.linalg.norm(vec)) < _ZERO_NORM_EPS:
            out.unresolved.append(Unresolved(key, "zero-norm query vector"))
            return
        out.vectors[key] = np.array(vec, dtype=np.float32, copy=True)

    def _embed_batch(
        self,
        out: ResolvedVectors,
        embedder: TextEmbedder | ImageTextEmbedder | None,
        label: str,
        jobs: Mapping[QueryVectorKey, str],
    ) -> None:
        if not jobs:
            return
        if embedder is None:
            for key in jobs:
                out.unresolved.append(Unresolved(key, f"no {label} configured"))
            return
        texts = list(dict.fromkeys(jobs.values()))  # unique, in first-seen order: ONE batch
        try:
            rows = np.asarray(embedder.embed_texts(texts, role="query"), dtype=np.float32)
        except Exception as exc:  # a failing local model must not take the query down
            for key in jobs:
                out.unresolved.append(Unresolved(key, f"{label} failed: {type(exc).__name__}"))
            return
        if rows.ndim != 2 or rows.shape[0] != len(texts):
            for key in jobs:
                out.unresolved.append(
                    Unresolved(
                        key, f"{label} returned shape {tuple(rows.shape)} for {len(texts)} texts"
                    )
                )
            return
        index = {text: i for i, text in enumerate(texts)}
        for key, text in jobs.items():
            self._accept(out, key, rows[index[text]])

    # ------------------------------------------------------------------ public
    def resolve(
        self,
        plan: ParsedSearchPlan,
        *,
        example: SegmentDocument | None = None,
        media: ExampleMedia | None = None,
    ) -> ResolvedVectors:
        """All query vectors of ``plan`` (+ the example's stored vectors, clip and waveform)."""
        out = ResolvedVectors()
        text_jobs: dict[QueryVectorKey, str] = {}
        image_jobs: dict[QueryVectorKey, str] = {}
        for vq in plan.vector_queries:
            if vq.vector is not None:
                self._accept(out, vq.key, vq.vector)
            elif vq.embed_text is not None:
                (image_jobs if vq.key in _IMAGE_TEXT_KEYS else text_jobs)[vq.key] = vq.embed_text
        self._embed_batch(out, self._text, "text embedder", text_jobs)
        self._embed_batch(out, self._image, "image-text embedder", image_jobs)
        if media is not None and media.clip is not None:
            self._from_clip(out, media.clip, media.clip_keys)
        wave_first = media is not None and media.waveform_wins
        if wave_first and plan.ts_query_waveform is not None:
            self._from_waveform(out, plan.ts_query_waveform)
        if example is not None:
            self._from_example(out, example)
        if plan.ts_query_waveform is not None and not wave_first:
            self._from_waveform(out, plan.ts_query_waveform)
        return out

    def _from_clip(
        self, out: ResolvedVectors, clip: NDArray[np.uint8], keys: Sequence[QueryVectorKey]
    ) -> None:
        todo = [k for k in dict.fromkeys(keys) if k not in out.vectors]
        if not todo:
            return
        if self._image is None:
            for key in todo:
                out.unresolved.append(Unresolved(key, "no image-text embedder configured"))
            return
        try:
            rows = np.asarray(self._image.embed_images(list(clip)), dtype=np.float32)
            if rows.ndim != 2 or rows.shape[0] != clip.shape[0]:
                raise ValueError(f"image embedder returned shape {tuple(rows.shape)}")
        except Exception as exc:  # a failing local model must not take the query down
            for key in todo:
                out.unresolved.append(
                    Unresolved(key, f"image-text embedder failed: {type(exc).__name__}")
                )
            return
        pooled = pool_unit_rows(rows)
        for key in todo:
            if pooled is None:
                out.unresolved.append(Unresolved(key, "degenerate clip (zero frame embeddings)"))
            else:
                self._accept(out, key, pooled)

    def _from_example(self, out: ResolvedVectors, example: SegmentDocument) -> None:
        v = example.vectors
        stored: tuple[tuple[QueryVectorKey, Sequence[float] | None], ...] = (
            (QueryVectorKey.example_text_to_text_emb, v.text_emb),
            (QueryVectorKey.example_video_to_video_wrist, v.video_emb_wrist),
            (QueryVectorKey.example_video_to_video_third, v.video_emb_third_person),
            (QueryVectorKey.motion_to_canonical, v.motion_sensor_emb_canonical),
            (QueryVectorKey.motion_to_robot, v.motion_sensor_emb_robot),
        )
        for key, vec in stored:
            if key in out.vectors or any(u.key == key for u in out.unresolved):
                continue  # an explicit plan vector for the same key wins
            if vec is None:
                out.unresolved.append(Unresolved(key, "the example segment has no such vector"))
            else:
                self._accept(out, key, vec)

    def _from_waveform(self, out: ResolvedVectors, waveform: Sequence[Sequence[float]]) -> None:
        key = QueryVectorKey.motion_to_canonical
        if key in out.vectors:
            return
        if self._ts is None:
            out.unresolved.append(Unresolved(key, "no time-series embedder configured"))
            return
        try:
            wave = np.asarray(waveform, dtype=np.float32)
            if wave.ndim != 2 or wave.shape[1] != C_CANON:
                raise ValueError("bad waveform shape")
            vec = embed_waveform(self._ts, wave)
        except Exception as exc:
            out.unresolved.append(
                Unresolved(key, f"time-series embedder failed: {type(exc).__name__}")
            )
            return
        self._accept(out, key, vec)


def fetch_example(backend: IndexBackend, segment_id: str) -> SegmentDocument | None:
    """The stored example document, or ``None`` when the index does not know it."""
    docs = backend.fetch([segment_id])
    return docs[0] if docs else None
