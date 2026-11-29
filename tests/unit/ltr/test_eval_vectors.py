"""Persisted query vectors and the replaying embedders (ADR-0009 D7.2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from robosearch.ltr._eval.vectors import (
    ReplayImageText,
    ReplayText,
    ReplayTS,
    VectorCache,
    VectorCacheMismatch,
    VectorMissError,
    embedder_identity,
)
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder

pytestmark = pytest.mark.unit


class CountingText(MockTextEmbedder):
    def __init__(self) -> None:
        super().__init__(16)
        self.seen: list[tuple[str, ...]] = []

    def embed_texts(self, texts, *, role="document"):  # type: ignore[no-untyped-def]
        self.seen.append(tuple(texts))
        return super().embed_texts(texts, role=role)


class CountingTextWithRevision(CountingText):
    @property
    def info(self):  # type: ignore[no-untyped-def]
        return super().info.model_copy(update={"revision": "another-revision"})


def test_misses_are_embedded_once_and_then_replayed() -> None:
    inner = CountingText()
    cache = VectorCache()
    emb = ReplayText(inner, cache)
    first = emb.embed_texts(["a b", "c d"], role="query")
    again = emb.embed_texts(["c d", "a b"], role="query")
    assert inner.seen == [("a b", "c d")]  # the second call never reached the model
    np.testing.assert_array_equal(again, first[::-1])
    assert cache.hits == 2 and len(cache) == 2


def test_the_role_is_part_of_the_key() -> None:
    inner = CountingText()
    emb = ReplayText(inner, VectorCache())
    emb.embed_texts(["x"], role="query")
    emb.embed_texts(["x"], role="document")
    assert len(inner.seen) == 2


def test_partial_hits_embed_only_the_missing_rows() -> None:
    inner = CountingText()
    emb = ReplayText(inner, VectorCache())
    emb.embed_texts(["a"], role="query")
    out = emb.embed_texts(["a", "b", "c"], role="query")
    assert inner.seen[-1] == ("b", "c") and out.shape == (3, 16)


def test_save_load_roundtrip_is_bit_exact_and_hash_stable(tmp_path: Path) -> None:
    cache = VectorCache()
    ReplayText(CountingText(), cache).embed_texts(["alpha", "ベータ"], role="query")
    sha = cache.save(tmp_path)
    loaded = VectorCache.load(tmp_path)
    assert loaded.sha256() == sha == cache.sha256()
    emb = ReplayText(None, loaded)
    for key in (emb.key_of("alpha", "query"), emb.key_of("ベータ", "query")):
        a, b = cache.get(key), loaded.get(key)
        assert a is not None and b is not None and a.tobytes() == b.tobytes()
    # saving twice writes the same content hash
    assert VectorCache.load(tmp_path).save(tmp_path) == sha


def test_replay_only_mode_serves_from_disk_and_refuses_unknown_text(tmp_path: Path) -> None:
    cache = VectorCache()
    original = ReplayText(CountingText(), cache).embed_texts(["known"], role="query")
    cache.save(tmp_path)
    replay = ReplayText(None, VectorCache.load(tmp_path))
    np.testing.assert_array_equal(replay.embed_texts(["known"], role="query"), original)
    with pytest.raises(VectorMissError):
        replay.embed_texts(["unknown"], role="query")


def test_a_corrupted_cache_file_is_detected(tmp_path: Path) -> None:
    cache = VectorCache()
    ReplayText(CountingText(), cache).embed_texts(["x"], role="query")
    cache.save(tmp_path)
    blob = tmp_path / "query_vectors.json"
    blob.write_text(blob.read_text().replace('"vectors_sha256": "', '"vectors_sha256": "0'))
    with pytest.raises(ValueError, match="sha256"):
        VectorCache.load(tmp_path)


def test_an_absent_cache_directory_is_empty(tmp_path: Path) -> None:
    assert len(VectorCache.load(tmp_path / "nowhere")) == 0


def test_the_time_series_embedder_is_cached_per_window() -> None:
    inner = MockTSEmbedder(8)
    cache = VectorCache()
    emb = ReplayTS(inner, cache)
    rng = np.random.default_rng(0)
    windows = rng.normal(size=(3, 100, 16)).astype(np.float32)
    first = emb.embed_windows(windows)
    assert emb.spec == inner.spec and len(cache) == 3
    again = ReplayTS(None, cache, inner.spec).embed_windows(windows[::-1])
    np.testing.assert_array_equal(again, first[::-1])
    with pytest.raises(VectorMissError):
        ReplayTS(None, cache, inner.spec).embed_windows(windows + 1.0)


def test_image_text_embedder_caches_text_and_passes_frames_through() -> None:
    inner = MockImageTextEmbedder(8)
    emb = ReplayImageText(inner, VectorCache())
    a = emb.embed_texts(["hello"], role="query")
    b = emb.embed_texts(["hello"], role="query")
    np.testing.assert_array_equal(a, b)
    frames = [np.full((8, 8, 3), 120, dtype=np.uint8)]
    np.testing.assert_array_equal(emb.embed_images(frames), inner.embed_images(frames))
    with pytest.raises(VectorMissError):
        ReplayImageText(None, VectorCache()).embed_images(frames)


def test_the_embedder_identity_is_in_the_key_and_in_the_cache_file(tmp_path: Path) -> None:
    inner = CountingText()
    cache = VectorCache()
    emb = ReplayText(inner, cache)
    emb.embed_texts(["alpha"], role="query")
    ident = embedder_identity(inner.info)
    assert ident in emb.key_of("alpha", "query")
    assert cache.embedders == {"text": ident}
    cache.save(tmp_path)
    meta = json.loads((tmp_path / "query_vectors.json").read_text(encoding="utf-8"))
    assert meta["embedders"] == {"text": ident}
    assert VectorCache.load(tmp_path).embedders == {"text": ident}
    # replay-only mode serves under the stored identity
    replay = ReplayText(None, VectorCache.load(tmp_path))
    assert replay.embed_texts(["alpha"], role="query").shape == (1, 16)


def test_a_reused_run_directory_refuses_another_embedder(tmp_path: Path) -> None:
    cache = VectorCache()
    ReplayText(MockTextEmbedder(16), cache).embed_texts(["alpha"], role="query")
    cache.save(tmp_path)
    for other in (MockTextEmbedder(24), CountingTextWithRevision()):
        reloaded = VectorCache.load(tmp_path)
        with pytest.raises(VectorCacheMismatch, match="embedder now attached"):
            ReplayText(other, reloaded)
    # the SAME embedder is accepted and its vector is replayed without re-embedding
    again = CountingText()
    out = ReplayText(again, VectorCache.load(tmp_path)).embed_texts(["alpha"], role="query")
    assert again.seen == [] and out.shape == (1, 16)


def test_vectors_of_one_embedder_are_never_served_for_another() -> None:
    first = VectorCache()
    ReplayText(MockTextEmbedder(16), first).embed_texts(["alpha"], role="query")
    # the entries survive but the identity binding does not (e.g. a legacy file): the other
    # embedder gets a different key, so it misses and embeds for itself
    entries = {k: v for k, v in first._entries.items()}  # pyright: ignore[reportPrivateUsage]
    other = CountingTextWithRevision()
    out = ReplayText(other, VectorCache(entries)).embed_texts(["alpha"], role="query")
    assert other.seen == [("alpha",)] and out.shape == (1, 16)
    assert ReplayText(None, VectorCache()).key_of("alpha", "query").startswith("text|unbound|")


def test_the_time_series_identity_includes_the_window_spec(tmp_path: Path) -> None:
    inner = MockTSEmbedder(8)
    cache = VectorCache()
    ReplayTS(inner, cache)
    assert cache.embedders["ts"] == embedder_identity(inner.info, inner.spec)
    cache.save(tmp_path)
    with pytest.raises(VectorCacheMismatch):
        ReplayTS(MockTSEmbedder(12), VectorCache.load(tmp_path))
