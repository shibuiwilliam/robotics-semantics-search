"""Gate-set registration, verification and the lake-backed sources (ADR-0013 D-9)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._labels.tier1_table import load_corpus_table
from robosearch.ltr._promotion.errors import (
    GateSetError,
    LedgerUnreadableError,
    LedgerWriteError,
    PromotionRefusedError,
)
from robosearch.ltr._promotion.gate_sets import (
    LakeGateSources,
    eval_set_id_of,
    load_gate_set,
    load_gate_tier2,
    register_gate_set,
    registered_gate_data,
    reproducibility_key,
    verify_gate_set,
)
from robosearch.ltr._promotion.ledger import Ledger
from robosearch.ltr.labeler import load_tier1_config, run_tier1, write_tier1_run
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings
from robosearch.storage.catalog import Catalog

from .test_labeler_tier1_lake import CORPUS, _lake  # pyright: ignore[reportPrivateUsage]
from .test_promotion_support import GateWorld, key_of

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _register(world: GateWorld, number: int = 1, **over: Any) -> Any:
    return register_gate_set(
        world.request(number, **over),
        paths=world.paths,
        sources=world.sources,
        config=world.config,
    )


def _refused(world: GateWorld, needle: str, number: int = 1, **over: Any) -> None:
    before = len(world.ledger().records)
    with pytest.raises(PromotionRefusedError) as info:
        _register(world, number, **over)
    assert any(needle in r for r in info.value.reasons), info.value.reasons
    assert len(world.ledger().records) == before


def test_registration_records_the_identity_and_is_idempotent(world: GateWorld) -> None:
    record = _register(world)
    assert record.eval_set_id == eval_set_id_of(record.identity)
    assert len(record.identity.episode_ids) == 400 == len(record.reproducibility_keys)
    assert record.identity.tier2_counts == {p.value: 40 for p in RankingProfile}
    assert world.kinds() == ["registration"]
    assert _register(world) == record and world.kinds() == ["registration"]
    view = world.ledger()
    assert load_gate_set(world.paths, view, record.eval_set_id) == record
    assert verify_gate_set(record, world.sources) == []
    assert len(load_gate_tier2(world.sources, record)) == 160
    corpora, episodes = registered_gate_data(world.paths)
    assert corpora == {"gate-1"} and episodes == set(record.identity.episode_ids)
    text = (world.paths.sets_dir / record.eval_set_id / "gate_set.json").read_text()
    assert str(world.data) not in text


def test_the_id_ignores_names_and_times(world: GateWorld) -> None:
    record = _register(world)
    renamed = record.model_copy(update={"corpus_name": "other", "registered_at": "later"})
    assert eval_set_id_of(renamed.identity) == record.eval_set_id
    changed = record.identity.model_copy(update={"run_seed": 1})
    assert eval_set_id_of(changed) != record.eval_set_id


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"run_seed": 1003}, "training corpus"),
        ({"judge_partition_id": "other"}, "ADR-0011"),
        ({"corpus_name": "bench-medium"}, "burned"),
    ],
)
def test_request_rules(world: GateWorld, over: dict[str, Any], needle: str) -> None:
    _refused(world, needle, **over)


@pytest.mark.parametrize(
    ("tier1", "needle"),
    [
        ({"seed": 42}, "collection seed"),
        ({"pool_scope": "split"}, "pool_scope"),
        ({"corpus": "gate-9"}, "another corpus"),
        ({"corpus_fingerprint": "x"}, "another corpus"),
        ({"config_sha256": "d" * 64}, "labels.yaml"),
    ],
)
def test_tier1_rules(world: GateWorld, tier1: dict[str, Any], needle: str) -> None:
    world.sources.tier1_over.update(tier1)
    _refused(world, needle)


def test_the_index_must_hold_the_corpus_of_the_set(world: GateWorld) -> None:
    world.sources.index_corpora["gate-1"] = "bench-medium"
    _refused(world, "index 'gate-1' holds corpus 'bench-medium', not 'gate-1'")
    assert not world.paths.sets_dir.exists()  # the fresh corpus is not burned
    world.sources.index_corpora.clear()
    record = _register(world)
    world.sources.index_corpora["gate-1"] = "other"
    assert any("does not hold the corpus" in p for p in verify_gate_set(record, world.sources))


def test_an_interrupted_first_registration_can_be_repeated(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(self: Ledger, body: Any, **kwargs: Any) -> Any:
        raise LedgerWriteError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(Ledger, "append", crash)
        with pytest.raises(LedgerWriteError):
            _register(world)
    # the record is there and the ledger is EMPTY, not missing
    assert any(world.paths.sets_dir.iterdir()) and world.paths.ledger.read_bytes() == b""
    record = _register(world)
    assert world.kinds() == ["registration"]
    assert load_gate_set(world.paths, world.ledger(), record.eval_set_id) == record


def test_registration_refuses_a_lost_ledger(world: GateWorld) -> None:
    _register(world)
    world.paths.ledger.unlink()
    with pytest.raises(LedgerUnreadableError, match="missing although"):
        _register(world, 2)
    with pytest.raises(LedgerUnreadableError, match="sets/ is not empty"):
        registered_gate_data(world.paths)
    assert not world.paths.ledger.exists()


def test_episode_rules(world: GateWorld) -> None:
    world.sources.corpora["gate-1"] = [f"01JDK3M9Q2R7T5V8X1ZB4C{i:04d}" for i in range(1000, 1399)]
    _refused(world, "399 episodes")
    del world.sources.corpora["gate-1"]
    shared = world.sources.corpus_episodes("gate-1")
    first = next(iter(shared))
    world.sources.keys[first] = key_of("01JDK3M9Q2R7T5V8X1ZB4C0003")  # same keys as bench-medium
    _refused(world, "shared with 'bench-medium'")
    world.sources.keys.clear()
    world.sources.corpora["bench-medium"] = []
    _refused(world, "cannot be read")
    world.sources.corpora.pop("bench-medium")
    world.sources.seeds["gate-1"] = 9
    _refused(world, "corpus config's run_seed 9")


def test_a_later_set_must_share_nothing_with_an_earlier_one(world: GateWorld) -> None:
    first = _register(world)
    second = _register(world, 2)
    assert second.eval_set_id != first.eval_set_id
    _refused(world, "run seed already used", 3, run_seed=2001)
    world.sources.corpora["gate-3"] = list(first.identity.episode_ids)
    _refused(world, "episodes are shared", 3)
    del world.sources.corpora["gate-3"]
    queries = f"labels/tier2/queries/gate{1}/queries.yaml"
    _refused(world, "Tier 2 queries are shared", 3, tier2_queries=queries)


def test_tier2_rules(world: GateWorld) -> None:
    short = "labels/tier2/queries/short/queries.yaml"
    world._write_queries("short", "short", 19)  # pyright: ignore[reportPrivateUsage]
    _refused(world, "38 Tier 2 queries", tier2_queries=short)
    _refused(world, "twin pairs", tier2_queries=short)
    # 40 queries that include the v1 ones
    mixed = world.data / "labels" / "tier2" / "queries" / "mixed" / "queries.yaml"
    mixed.parent.mkdir(parents=True)
    world._write_queries("gate7", "gate7", 20)  # pyright: ignore[reportPrivateUsage]
    text = (world.data / "labels/tier2/queries/gate7/queries.yaml").read_text()
    text = text.replace("gate7 scene_discovery query 0 en", "burned scene_discovery query 0 en")
    mixed.write_text(text)
    _refused(world, "already in the v1", tier2_queries="labels/tier2/queries/mixed/queries.yaml")
    v1 = world.data / "labels" / "tier2" / "queries" / "v1" / "queries.yaml"
    v1.write_text(v1.read_text() + "\n")
    _refused(world, "pinned sha256")
    with pytest.raises(GateSetError, match="relative"):
        _register(world, tier2_queries="/etc/hosts")


def _edited_request(world: GateWorld, edit: Callable[[list[dict[str, Any]]], None]) -> Any:
    """The request of gate set 1 after ``edit`` changed the entries of its query file."""
    request = world.request(1)
    path = world.data / request.tier2_queries
    document: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    edit(document["queries"])
    text = yaml.safe_dump(document, allow_unicode=True)  # pyright: ignore[reportUnknownMemberType]
    path.write_text(text, encoding="utf-8")
    return request


def _first(**fields: Any) -> Callable[[list[dict[str, Any]]], None]:
    def edit(items: list[dict[str, Any]]) -> None:
        items[0].update(fields)

    return edit


def _bad_ranges(value: Any) -> Callable[[list[dict[str, Any]]], None]:
    return _first(intended={"ranges": value})


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (_bad_ranges([0.1, 0.2]), "intended.ranges must be a mapping"),
        (_bad_ranges({"colour": [0, 1]}), "unknown range field"),
        (_bad_ranges({"object_mass_kg": [1]}), "must be [low, high]"),
        (_bad_ranges({"object_mass_kg": [2, 1]}), "must be [low, high]"),
        (_bad_ranges({"object_mass_kg": ["a", "b"]}), "must be [low, high]"),
        (_bad_ranges({"object_mass_kg": [0, float("inf")]}), "must be [low, high]"),
        (_bad_ranges({"params.surface_friction": 3}), "must be [low, high]"),
        (_first(intended=["x"]), "intended must be a mapping"),
        (_first(intented={}), "unknown key(s) intented"),
        (_first(id="sd00"), "exactly one '-en-'"),
        (_first(lang="fr"), "lang must be en or ja"),
        (_first(text="日本語の文"), "contains Japanese script"),
    ],
)
def test_a_structurally_bad_file_is_refused_before_any_look(
    world: GateWorld, edit: Callable[[list[dict[str, Any]]], None], needle: str
) -> None:
    request = _edited_request(world, edit)
    with pytest.raises(PromotionRefusedError) as info:
        register_gate_set(request, paths=world.paths, sources=world.sources, config=world.config)
    assert any(needle in r and r.startswith("Tier 2 query file: ") for r in info.value.reasons), (
        info.value.reasons
    )
    assert world.kinds() == [] and not world.paths.ledger.exists()
    assert not world.paths.sets_dir.exists()
    # no set exists to look at: a gate run is rejected, and the rejection is all that is recorded
    out = world.promote(world.candidate("strong"), "0" * 16)
    assert (out.kind, out.exit_code) == ("rejected", 4), out.reasons
    assert world.kinds() == ["run_rejected"]
    assert world.evaluator.calls == [] and world.judge.asked == []


def test_a_refused_file_lists_structure_and_count_problems_together(world: GateWorld) -> None:
    def edit(items: list[dict[str, Any]]) -> None:
        items[0]["intended"] = {"ranges": {"object_mass_kg": 3}}
        del items[1:40]

    request = _edited_request(world, edit)
    with pytest.raises(PromotionRefusedError) as info:
        register_gate_set(request, paths=world.paths, sources=world.sources, config=world.config)
    reasons = "\n".join(info.value.reasons)
    assert "must be [low, high]" in reasons and "Tier 2 queries (need 40)" in reasons


def test_well_formed_ranges_register(world: GateWorld) -> None:
    ranges = {"object_mass_kg": [0.1, 0.2], "params.disturbance_force_n": [8, 15]}
    request = _edited_request(world, _first(intended={"ranges": ranges, "outcome": "success"}))
    record = register_gate_set(
        request, paths=world.paths, sources=world.sources, config=world.config
    )
    assert world.kinds() == ["registration"] and record.eval_set_id


def test_an_altered_record_or_changed_data_is_detected(world: GateWorld) -> None:
    record = _register(world)
    path = world.paths.sets_dir / record.eval_set_id / "gate_set.json"
    world.sources.corpora["gate-1"] = world.sources.corpora["gate-1"][:-1]
    assert any("episodes differ" in p for p in verify_gate_set(record, world.sources))
    queries = world.data / record.tier2_queries
    queries.write_text(queries.read_text() + "\n")
    assert any("Tier 2" in p for p in verify_gate_set(record, world.sources))
    with pytest.raises(GateSetError, match="changed since"):
        load_gate_tier2(world.sources, record)
    path.write_text(path.read_text().replace("gate-1", "gate-2"))
    with pytest.raises(GateSetError, match="altered"):
        load_gate_set(world.paths, world.ledger(), record.eval_set_id)
    with pytest.raises(GateSetError):
        registered_gate_data(world.paths)


# ------------------------------------------------------------------------------- the lake
def test_lake_sources_read_the_catalog_the_annotations_and_the_qrels(tmp_path: Path) -> None:
    lake, episodes = _lake(tmp_path, n=30)
    settings = Settings(data_dir=tmp_path / "data")
    sources = LakeGateSources(settings)
    keys = sources.corpus_episodes(CORPUS)
    assert keys == {e.episode_id: reproducibility_key(e) for e in episodes}
    assert sources.corpus_episodes("nothing") == {}
    some = [episodes[0].episode_id, "01JDK3M9Q2R7T5V8X1ZB4C9999"]
    assert sources.episode_keys(some) == {some[0]: keys[some[0]]}
    changed = episodes[0].model_copy(update={"controller_params": {"gain": 2.0}})
    assert reproducibility_key(changed) != keys[some[0]]
    same = episodes[0].model_copy(update={"episode_id": some[1], "run_id": "x"})
    assert reproducibility_key(same) == keys[some[0]]  # identity does not enter the key

    table = load_corpus_table(lake, CORPUS)
    assert sources.corpus_fingerprint(CORPUS) == table.fingerprint
    cfg = load_tier1_config().model_copy(update={"pool_scope": "corpus"})
    run = run_tier1(
        table, seed=7, cfg=cfg, per_profile={p: 4 for p in RankingProfile}, with_leakage=False
    )
    location = Path(write_tier1_run(run, str(settings.labels_dir / "tier1")))
    info = sources.tier1(CORPUS, location.name)
    assert (info.seed, info.pool_scope, info.corpus) == (7, "corpus", CORPUS)
    assert info.corpus_fingerprint == table.fingerprint
    assert info.config_sha256 == sources.expected_tier1_config_sha256()
    assert info.query_hashes
    with pytest.raises(GateSetError):
        sources.tier1(CORPUS, "absent")
    with pytest.raises(GateSetError):
        sources.index_manifest_sha256("absent")
    with pytest.raises(GateSetError, match="no index"):
        sources.index_corpus_name("absent")
    broken = settings.index_dir / "broken"
    broken.mkdir(parents=True)
    (broken / "index_manifest.json").write_text('{"corpus_name": "x"}', encoding="utf-8")
    with pytest.raises(GateSetError, match="malformed"):
        sources.index_corpus_name("broken")
    assert sources.corpus_run_seed("bench-medium") == 1003
    assert sources.corpus_run_seed(CORPUS) is None or isinstance(
        sources.corpus_run_seed(CORPUS), int
    )
    assert Catalog(lake).count_episodes() >= 30
