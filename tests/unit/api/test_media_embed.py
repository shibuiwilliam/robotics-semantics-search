"""The embeddings cache of the media evaluation (ADR-0023 D-11, task P7-D3a): pins, fail-closed
lookups, determinism, and the two-process guarantee (the ``embed`` process holds no index, the
``e2e`` process holds no model). Hermetic: fake embedders, a numpy decoder, no model."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.api.media_embed import (
    CACHE_FILE,
    CachedImageEmbedder,
    EmbeddingCache,
    EmbeddingCacheError,
    EmbeddingPins,
    embed_sample,
    pixel_key,
    read_sample_ids,
)
from robosearch.api.media_frames import MediaEvalConfig
from robosearch.providers.base import ERFrame
from robosearch.schemas import ManifestMismatchError
from robosearch.search._orchestrator.vectors import check_embedders_match_manifest
from robosearch.search.media_query import (
    MediaEmbedUnavailableError,
    MediaInput,
    MediaQueryService,
    default_media_config,
)
from tests.integration.contract_support import base_manifest, replace_vector_field
from tests.unit.api.media_eval_support import FakeEmbedder, MediaWorld, decoder, environment

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
MEDIA = default_media_config()
EV = MediaEvalConfig()


@pytest.fixture
def world() -> MediaWorld:
    return MediaWorld()


def ids(world: MediaWorld, n: int = 6) -> list[str]:
    return [c.episode_id for c in world.candidates[:n]]


def build(world: MediaWorld, path: Path, embedder: FakeEmbedder | None = None, n: int = 6) -> Any:
    return embed_sample(
        ids(world, n), world, embedder or FakeEmbedder(), decoder(), MEDIA, EV, path
    )


# ============================================================================== the key and file
def test_the_pixel_key_is_the_image_identity_of_an_er_frame() -> None:
    pixels = np.random.default_rng(3).integers(0, 255, size=(12, 16, 3), dtype=np.uint8)
    frame = ERFrame(image=pixels, t_sec=0.0, camera="upload", label="F00")
    assert pixel_key(pixels) == frame.image_sha256
    assert pixel_key(pixels) != pixel_key(pixels[:, ::-1].copy())
    with pytest.raises(EmbeddingCacheError):
        pixel_key(np.zeros((4, 4), dtype=np.uint8))


def test_the_cache_is_deterministic_and_round_trips(world: MediaWorld, tmp_path: Path) -> None:
    a, b = tmp_path / "a" / CACHE_FILE, tmp_path / "b" / CACHE_FILE
    ra, rb = build(world, a), build(world, b)
    assert a.read_bytes() == b.read_bytes() and ra.cache_sha256 == rb.cache_sha256
    assert hashlib.sha256(a.read_bytes()).hexdigest() == ra.cache_sha256
    assert ra.n_embedded == 6 and ra.n_cached_before == 0
    loaded = EmbeddingCache.load(a)
    assert loaded.to_bytes() == a.read_bytes() and len(loaded.vectors) == 6
    assert loaded.pins == EmbeddingPins("fake", "fake-siglip", "r1", 4)
    text = a.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "file://" not in text  # no absolute path, no pixel
    assert json.loads(text)["preprocessing"] == {
        "frame_fraction": 0.5,
        "camera": "third_person_cam",
        "route_decode_long_side_px": 640,
        "pooling": "centre",
    }


def test_the_embedding_run_resumes_and_skips_episodes_without_frames(
    world: MediaWorld, tmp_path: Path
) -> None:
    path = tmp_path / CACHE_FILE
    world.missing.add(ids(world)[0])
    first = build(world, path, n=3)
    assert (first.n_embedded, first.skipped) == (2, ((ids(world)[0], "no_rendered_frames"),))
    embedder = FakeEmbedder()
    second = build(world, path, embedder, n=6)
    assert (second.n_cached_before, second.n_embedded) == (2, 3) and embedder.calls == 1
    third = build(world, path, FakeEmbedder(), n=6)
    assert third.n_embedded == 0 and third.cache_sha256 == second.cache_sha256


def test_a_cache_of_another_embedder_or_preprocessing_is_refused(
    world: MediaWorld, tmp_path: Path
) -> None:
    path = tmp_path / CACHE_FILE
    build(world, path)
    for other in (FakeEmbedder(revision="r2"), FakeEmbedder(model="another")):
        with pytest.raises(EmbeddingCacheError, match="pins differ"):
            build(world, path, other)
    with pytest.raises(EmbeddingCacheError, match="preprocessing"):
        embed_sample(
            ids(world),
            world,
            FakeEmbedder(),
            decoder(),
            MEDIA,
            MediaEvalConfig(frame_fraction=0.25),
            path,
        )


def test_a_damaged_cache_is_refused_when_it_is_read(world: MediaWorld, tmp_path: Path) -> None:
    path = tmp_path / CACHE_FILE
    build(world, path)
    good = json.loads(path.read_text(encoding="utf-8"))

    def write(doc: dict[str, Any]) -> Path:
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    first = sorted(good["vectors"])[0]
    bad = json.loads(json.dumps(good))
    bad["vectors"][first]["sha256"] = "0" * 64
    with pytest.raises(EmbeddingCacheError, match="sha256"):
        EmbeddingCache.load(write(bad))
    bad = json.loads(json.dumps(good))
    bad["pins"]["dims"] = 5  # the width no longer matches the vectors
    with pytest.raises(EmbeddingCacheError):
        EmbeddingCache.load(write(bad))
    bad = json.loads(json.dumps(good))
    bad["schema"] = "other"
    with pytest.raises(EmbeddingCacheError, match="not er-media-eval"):
        EmbeddingCache.load(write(bad))
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(EmbeddingCacheError, match="unreadable"):
        EmbeddingCache.load(path)
    with pytest.raises(EmbeddingCacheError, match="run `er media-eval embed` first"):
        EmbeddingCache.load(tmp_path / "absent.json")


def test_a_vector_that_is_not_a_finite_unit_vector_is_refused() -> None:
    pins = EmbeddingPins("fake", "m", "r", 4)
    with pytest.raises(EmbeddingCacheError, match="L2"):
        EmbeddingCache(pins, {"k": np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)}, {})
    with pytest.raises(EmbeddingCacheError, match="finite"):
        EmbeddingCache(pins, {"k": np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32)}, {})
    with pytest.raises(EmbeddingCacheError, match="shape"):
        EmbeddingCache(pins, {"k": np.ones(3, dtype=np.float32) / np.sqrt(3)}, {})


# ===================================================================== the cached embedder
def cached(world: MediaWorld, tmp_path: Path) -> CachedImageEmbedder:
    path = tmp_path / CACHE_FILE
    build(world, path)
    return CachedImageEmbedder(EmbeddingCache.load(path))


def test_the_cached_embedder_returns_the_stored_vectors_and_never_invents_one(
    world: MediaWorld, tmp_path: Path
) -> None:
    emb = cached(world, tmp_path)
    live = FakeEmbedder()
    kf = world.keyframe(ids(world)[2])
    assert kf is not None
    pixels = decoder().decode_image(kf.png, long_side_px=640)
    assert np.array_equal(emb.embed_images([pixels]), live.embed_images([pixels]))
    unknown = np.zeros((12, 16, 3), dtype=np.uint8)
    with pytest.raises(EmbeddingCacheError, match="no cached vector"):
        emb.embed_images([pixels, unknown])
    with pytest.raises(EmbeddingCacheError, match="cannot embed text"):
        emb.embed_texts(["a box"])
    assert emb.info.dims == 4 and emb.info.revision == "r1" and emb.cache_sha256


def test_the_pins_are_checked_against_the_index_manifest_through_the_info(
    world: MediaWorld, tmp_path: Path
) -> None:
    emb = cached(world, tmp_path)
    manifest = base_manifest()
    for field in ("video_emb_wrist", "video_emb_third_person"):
        manifest = replace_vector_field(
            manifest, field, provider="fake", model="fake-siglip", revision="r1", dims=4
        )
    check_embedders_match_manifest(manifest, image_embedder=emb)  # the same space: fine
    other = replace_vector_field(manifest, "video_emb_wrist", revision="r2")
    with pytest.raises(ManifestMismatchError, match="revision"):
        check_embedders_match_manifest(other, image_embedder=emb)


def test_a_missing_vector_stops_the_real_service_instead_of_searching_blind(
    world: MediaWorld, tmp_path: Path
) -> None:
    emb = cached(world, tmp_path)
    env, orch = environment(world, embedder=emb)
    service = MediaQueryService(MEDIA, decoder=decoder())
    ok = world.keyframe(ids(world)[0])
    assert ok is not None
    service.search_media(
        MediaInput(image=ok.png), image_embedder=emb, orchestrator=env.orchestrator
    )  # a sampled keyframe: its vector is there
    n_searches = len(orch.plans)
    other = world.keyframe(world.candidates[40].episode_id)  # not in the cache
    assert other is not None
    with pytest.raises(MediaEmbedUnavailableError) as caught:
        service.search_media(
            MediaInput(image=other.png), image_embedder=emb, orchestrator=env.orchestrator
        )
    assert isinstance(caught.value.__cause__, EmbeddingCacheError)
    assert len(orch.plans) == n_searches  # nothing was searched


def test_read_sample_ids(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingCacheError, match="run `er media-eval run` first"):
        read_sample_ids(tmp_path)
    (tmp_path / "sample.json").write_text(
        json.dumps({"episodes": [{"episode_id": "a"}, {"episode_id": "b"}]}), encoding="utf-8"
    )
    assert read_sample_ids(tmp_path) == ("a", "b")
    (tmp_path / "sample.json").write_text("{}", encoding="utf-8")
    with pytest.raises(EmbeddingCacheError, match="unreadable"):
        read_sample_ids(tmp_path)


# ================================================================== the two-process guarantee
def run_script(body: str, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    import os

    full = {**os.environ, "HF_HUB_OFFLINE": "1", **(env or {})}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
        cwd=REPO,
        env=full,
    )


def test_the_embed_process_never_imports_an_index_library_or_a_catalog(tmp_path: Path) -> None:
    """Importing the two light modules and running the whole ``embed`` command (with a fake
    embedder standing in for the model) leaves duckdb, tantivy and torch out of the process."""
    run = tmp_path / "data" / "runs" / "er-media-eval-bench-diverse-n2-t13"
    run.mkdir(parents=True)
    (run / "sample.json").write_text(
        json.dumps({"episodes": [{"episode_id": "e1"}, {"episode_id": "e2"}]}), encoding="utf-8"
    )
    script = """
        import sys
        import numpy as np
        from typer.testing import CliRunner
        from robosearch import cli_er
        from robosearch.api.media_frames import KeyframePng
        from robosearch.providers._images import encode_png
        from robosearch.providers.base import ProviderInfo
        from robosearch.settings import Tier

        class Emb:
            info = ProviderInfo(provider="fake", model="m", revision="r", dims=2, tier=Tier.LOCAL)
            def embed_images(self, frames):
                return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(frames), 1))
            def close(self): pass

        class Frames:
            def keyframe(self, eid):
                img = np.full((12, 16, 3), 7 if eid == "e1" else 9, dtype=np.uint8)
                png = encode_png(img)
                return KeyframePng(png=png, frame_index=0, t_sec=0.0, width=16, height=12)

        class Dec:
            def decode_image(self, data, *, long_side_px):
                return np.full((12, 16, 3), 7 if len(data) % 2 else 9, dtype=np.uint8)

        cli_er._open_lake = lambda settings: object()
        cli_er._media_keyframes = lambda lake, ev: Frames()
        cli_er._media_embedder = lambda settings: Emb()
        cli_er._media_decoder = lambda: Dec()
        out = CliRunner().invoke(cli_er.er_app, ["media-eval", "embed", "--n", "2"])
        print(out.output)
        heavy = ("duckdb", "tantivy", "torch", "transformers", "pyarrow")
        bad = [m for m in heavy if m in sys.modules]
        print("HEAVY", bad)
        sys.exit(out.exit_code)
        """
    done = run_script(script, env={"ROBOSEARCH_DATA_DIR": str(tmp_path / "data")})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "HEAVY []" in done.stdout, done.stdout
    assert "embedded" in done.stdout and (run / CACHE_FILE).is_file()


def test_the_e2e_process_loads_no_model_and_the_real_embedder_builds_without_torch(
    tmp_path: Path,
) -> None:
    """The index is opened with the cache reader as the image embedder: torch (and transformers)
    are not imported. The pinned local providers of the repository config also construct without
    torch, so the only place a model loads is the first ``embed_images`` of the ``embed`` run."""
    script = f"""
        import sys
        from pathlib import Path
        sys.path.insert(0, {str(REPO)!r})
        import numpy as np
        from robosearch import cli_er
        from robosearch.api.media_embed import CachedImageEmbedder, EmbeddingCache, EmbeddingPins
        from robosearch.index.local_backend import LocalIndexBackendFactory
        from robosearch.schemas import uri_from_local_path
        from robosearch.search._orchestrator.vectors import check_embedders_match_manifest
        from robosearch.settings import Settings
        from tests.integration.contract_support import base_manifest, make_doc, replace_vector_field

        tmp = Path({str(tmp_path)!r})
        providers = tmp / "providers.yaml"
        providers.write_text(
            "text_embed: {{tier: mock, provider: mock, dims: 16}}\\n"
            "video_embed: {{tier: mock, provider: mock, dims: 8}}\\n"
            "ts_embed: {{tier: mock, provider: mock, dims: 8}}\\n"
            "captioner: {{tier: mock, provider: mock}}\\n"
            "router_llm: {{tier: mock, provider: mock}}\\n"
            "judge: {{tier: mock, provider: mock}}\\n", encoding="utf-8")
        manifest = base_manifest()
        for vf in manifest.vector_fields:
            manifest = replace_vector_field(manifest, vf.field, model="mock", revision="mock")
        data = tmp / "data"
        backend = LocalIndexBackendFactory()(
            uri_from_local_path(data / "index" / "default"), manifest, create=True)
        backend.feed([make_doc(i, episode=i) for i in range(3)])
        backend.close()
        settings = Settings(data_dir=data, providers_config_path=providers)
        vec = np.zeros(8, dtype=np.float32); vec[0] = 1.0
        cache = EmbeddingCache(EmbeddingPins("mock", "mock", "mock", 8), {{"k": vec}}, {{}})
        embedder = CachedImageEmbedder(cache)
        env, close = cli_er._media_env(settings, "default", image_embedder=embedder)
        assert env.image_embedder is embedder and env.manifest is not None
        check_embedders_match_manifest(env.manifest, image_embedder=embedder)
        close()
        print("TORCH", "torch" in sys.modules, "transformers" in sys.modules)

        # the repository's pinned LOCAL providers construct without importing torch as well
        from robosearch.providers.factory import build_provider
        from robosearch.settings import load_providers_config
        repo = load_providers_config(Path({str(REPO)!r}) / "configs" / "providers.yaml")
        for task in ("text_embed", "video_embed", "ts_embed"):
            p = build_provider(task, repo.get(task), device="cpu")
            assert p.info.tier.value == "local", task
        print("TORCH_AFTER_LOCAL", "torch" in sys.modules, "transformers" in sys.modules)
        """
    done = run_script(script)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "TORCH False False" in done.stdout, done.stdout
    assert "TORCH_AFTER_LOCAL False False" in done.stdout, done.stdout
