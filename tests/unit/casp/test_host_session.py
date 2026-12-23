"""``open_session`` / ``CaspSession``: the corpus wiring over the real tiny local index.

The index is a real ``LocalIndexBackend`` (mock manifest, mock-tier embedders), the catalog a real
``Catalog`` in the hermetic lake; ``cli_casp`` supplies the index opener and the reranker builder
exactly as in a run. Covers the single-owner rule (the real ``flock``), the release of the lock on
every path, the pins, the read-only facade and the replay factory.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from robosearch.casp.base import CatalogReader, SearchPrimitiveHost
from robosearch.casp.runtime_dir import diff_pins
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.session import (
    CORPUS_FINGERPRINT_NOT_COMPUTED,
    CaspSession,
    IndexBusyError,
    ReadOnlyCatalog,
    RerankerChoice,
    SessionError,
    open_session,
)
from robosearch.cli_casp import (
    _build_reranker,  # pyright: ignore[reportPrivateUsage]
    _make_open_index,  # pyright: ignore[reportPrivateUsage]
)
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.schemas import (
    Budget,
    CallLimits,
    ManifestMismatchError,
    uri_from_local_path,
)
from robosearch.settings import Settings, clear_settings_cache, get_settings, load_providers_config
from tests.unit.casp.test_cli_casp import (
    CORPUS,
    INDEX,
    N_EPISODES,
    PROVIDERS_YAML,
    World,
    _mock_manifest,  # pyright: ignore[reportPrivateUsage]
    build_world,
)

pytestmark = pytest.mark.unit

BUDGET = Budget(
    wall_sec=30.0,
    steps=100_000,
    calls=CallLimits(free=100, cheap=100, moderate=100, expensive=10),
    rows=10_000,
    output_rows=100,
    output_bytes=100_000,
    generation_attempts=3,
    generated_tokens=3_000,
)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return build_world(tmp_path, monkeypatch)


def open_tiny(w: World, *, with_embedders: bool = False, **kwargs: Any) -> CaspSession:
    settings = w.settings
    providers = load_providers_config(settings.providers_config_path)
    return open_session(
        settings,
        index_name=INDEX,
        run_id=CORPUS,
        budget=BUDGET,
        seed=5,
        open_index=_make_open_index(settings, INDEX, providers if with_embedders else None),
        build_reranker=_build_reranker(settings),
        with_embedders=with_embedders,
        providers=providers,
        **kwargs,
    )


def index_is_free(w: World) -> bool:
    try:
        backend = LocalIndexBackendFactory()(uri_from_local_path(w.index_path), _mock_manifest())
    except Exception:
        return False
    backend.close()
    return True


def test_the_session_wires_the_corpus_and_pins_it(world: World) -> None:
    with open_tiny(world) as session:
        assert session.index_name == INDEX and session.corpus_run_id == CORPUS
        assert session.snapshot_count == N_EPISODES
        assert len(session.snapshot_sha256) == 64
        assert session.embedders is False and session.host.embedders_available is False
        assert session.reranker.fallback is True and session.reranker.reranker_id == "identity"
        assert session.reranker.note is not None and "/" not in session.reranker.note
        pins = session.evidence_pins
        assert pins.catalog_run_id == CORPUS and len(pins.index_manifest_hash) == 64
        assert pins.corpus_fingerprint == CORPUS_FINGERPRINT_NOT_COMPUTED
        assert isinstance(session.host, SearchPrimitiveHost)
        assert session.host.pins() == pins
        env = session.new_env(BudgetMeter(BUDGET), trace_id="t:1")
        assert env.host is session.host and env.trace_id == "t:1" and env.seed == 5
        assert env.snapshot.count == N_EPISODES and env.snapshot.sha256 == session.snapshot_sha256
        assert env.nms is not None  # invariant 7 hook is always installed
        assert session.new_env(seed=9).seed == 9
    with pytest.raises(SessionError, match="closed"):
        session.new_env()


def test_the_catalog_handed_to_the_sdk_is_read_only(world: World) -> None:
    with open_tiny(world) as session:
        assert isinstance(session.catalog, ReadOnlyCatalog)
        assert isinstance(session.catalog, CatalogReader)
        for name in (
            "append_episodes",
            "append_segments",
            "delete_episode",
            "segments_of",
            "paths",
        ):
            assert not hasattr(session.catalog, name), name
        with pytest.raises(AttributeError):
            session.catalog.extra = 1  # type: ignore[attr-defined]  # __slots__: nothing to hang
        assert session.catalog.count_episodes(run_id=CORPUS) == N_EPISODES
        assert len(session.catalog.query_episodes(run_id=CORPUS)) == N_EPISODES
        first = session.catalog.query_episodes(run_id=CORPUS, limit=1)[0]
        assert session.catalog.get_episode(first.episode_id) == first
        env = session.new_env()
        assert not hasattr(env.catalog, "append_episodes")


def test_a_second_owner_is_refused_and_the_first_keeps_the_lock(world: World) -> None:
    with open_tiny(world) as first:
        with pytest.raises(
            IndexBusyError, match="index busy: stop the API server or the agent run"
        ):
            open_tiny(world)
        assert first.new_env().snapshot.count == N_EPISODES  # the holder still works
    assert index_is_free(world)  # the lock is released when the first session closes


def test_every_failure_after_the_index_opened_releases_the_lock(world: World) -> None:
    def boom(_backend: Any) -> RerankerChoice:
        raise RuntimeError("reranker wiring failed")

    settings = world.settings
    with pytest.raises(RuntimeError, match="reranker wiring failed"):
        open_session(
            settings,
            index_name=INDEX,
            run_id=CORPUS,
            budget=BUDGET,
            seed=0,
            open_index=_make_open_index(settings, INDEX, None),
            build_reranker=boom,
            with_embedders=False,
        )
    assert index_is_free(world)

    # a catalog without the run: the probe snapshot fails and the index is released as well
    class EmptyCatalog:
        def get_episode(self, episode_id: str) -> None:
            return None

        def query_episodes(self, *_a: object, **_k: object) -> list[Any]:
            raise OSError("catalog unreadable")

        def count_episodes(self, *_a: object, **_k: object) -> int:
            return 0

    with pytest.raises(OSError, match="unreadable"):
        open_tiny(world, catalog=EmptyCatalog())
    assert index_is_free(world)


def test_a_vector_space_mismatch_is_a_hard_error_and_releases_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = build_world(tmp_path, monkeypatch)
    wrong = PROVIDERS_YAML.replace("dims: 16", "dims: 32")
    (tmp_path / "providers.yaml").write_text(wrong, encoding="utf-8")
    clear_settings_cache()
    with pytest.raises(ManifestMismatchError):
        open_tiny(w, with_embedders=True)
    assert index_is_free(w)


def test_with_embedders_builds_the_three_mock_embedders_on_cpu(world: World) -> None:
    with open_tiny(world, with_embedders=True) as session:
        assert session.embedders is True and session.device == "cpu"
        assert session.host.embedders_available is True
    with pytest.raises(SessionError, match="CPU"):
        open_tiny(world, device="cuda")
    assert index_is_free(world)


def test_close_is_idempotent_and_survives_a_failing_closer(world: World) -> None:
    session = open_tiny(world)
    calls: list[str] = []

    def bad() -> None:
        calls.append("bad")
        raise RuntimeError("cannot close")

    session._closers.append(bad)  # pyright: ignore[reportPrivateUsage]
    session.close()
    session.close()
    assert calls == ["bad"]
    assert index_is_free(world)  # the failing closer did not leak the index lock


def test_the_corpus_fingerprint_comes_from_the_stored_build_report(world: World) -> None:
    corpora = world.settings.data_dir / "corpora"
    corpora.mkdir(parents=True)
    (corpora / f"{CORPUS}.json").write_text(
        json.dumps({"report": {"fingerprint": "abc123fingerprint"}}), encoding="utf-8"
    )
    with open_tiny(world) as session:
        assert session.evidence_pins.corpus_fingerprint == "abc123fingerprint"
    (corpora / f"{CORPUS}.json").write_text("{not json", encoding="utf-8")
    with open_tiny(world) as session:
        assert session.evidence_pins.corpus_fingerprint == CORPUS_FINGERPRINT_NOT_COMPUTED
    with open_tiny(world, corpus_fingerprint="given") as session:
        assert session.evidence_pins.corpus_fingerprint == "given"


def test_manifest_pins_and_the_replay_factory_name_a_differing_pin(world: World) -> None:
    with open_tiny(world) as session:
        stored = session.manifest_pins(
            registry_sha256="b" * 64,
            prompt_version="oracle-hand-written",
            model_id="oracle-hand-written",
            options_sha256="c" * 64,
            partition_id="oracle__oracle-hand-written__aaaaaaaa__bbbbbbbb",
        )
        assert stored.seed == 5 and stored.embedder_device == "cpu"
        assert stored.episode_snapshot_count == N_EPISODES
        assert stored.interpreter_version.startswith("policypy-")
        meter = BudgetMeter(BUDGET)
        same = session.replay_factory({"registry_sha256": "b" * 64})(stored, meter)
        assert diff_pins(stored, same.pins) is None
        assert same.env.meter is meter and same.env.seed == stored.seed
        other = session.replay_factory({"registry_sha256": "d" * 64})(stored, BudgetMeter(BUDGET))
        assert diff_pins(stored, other.pins) == "registry_sha256"
        changed = session.replay_factory({"options_sha256": "e" * 64})(stored, BudgetMeter(BUDGET))
        assert diff_pins(stored, changed.pins) == "options_sha256"


def test_the_stored_seed_reaches_the_replay_env(world: World) -> None:
    with open_tiny(world) as session:
        stored = session.manifest_pins(
            registry_sha256="b" * 64,
            prompt_version="p",
            model_id="m",
            options_sha256="c" * 64,
            partition_id="m__p__aaaaaaaa__bbbbbbbb",
        ).model_copy(update={"seed": 77})
        replay = session.replay_factory()(stored, BudgetMeter(BUDGET))
        assert replay.env.seed == 77 and replay.pins.seed == 77


def test_importing_the_cli_and_opening_a_session_without_embedders_loads_no_torch(
    world: World,
) -> None:
    code = textwrap.dedent(
        """
        import sys
        from robosearch import cli_casp
        from robosearch.casp.session import open_session
        from robosearch.schemas import Budget, CallLimits
        from robosearch.settings import get_settings, load_providers_config
        s = get_settings()
        providers = load_providers_config(s.providers_config_path)
        b = Budget(wall_sec=30.0, steps=1000, calls=CallLimits(free=9, cheap=9, moderate=9,
                   expensive=9), rows=100, output_rows=10, output_bytes=1000,
                   generation_attempts=1, generated_tokens=10)
        session = open_session(
            s, index_name="tiny", run_id="synthetic-run", budget=b, seed=0,
            open_index=cli_casp._make_open_index(s, "tiny", None),
            build_reranker=cli_casp._build_reranker(s), with_embedders=False, providers=providers)
        session.close()
        bad = sorted(m for m in sys.modules if m.split(".")[0] in
                     {"torch", "transformers", "mlx", "mujoco", "openai", "httpx"})
        assert not bad, bad
        print("ok")
        """
    )
    import os

    env = {
        **os.environ,
        "ROBOSEARCH_DATA_DIR": str(world.settings.data_dir),
        "ROBOSEARCH_PROVIDERS_CONFIG_PATH": str(world.settings.providers_config_path),
        "ROBOSEARCH_ENV_FILE": "",
        "HF_HUB_OFFLINE": "1",
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip().endswith("ok")


def test_settings_are_the_hermetic_ones(world: World) -> None:
    assert isinstance(world.settings, Settings)
    assert get_settings().data_dir == world.settings.data_dir
