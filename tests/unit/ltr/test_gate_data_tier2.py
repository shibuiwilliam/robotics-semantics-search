"""The validator of a gate set's Tier 2 query file (ADR-0013 D-9 rule 4)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.errors import PromotionError
from robosearch.ltr._promotion.gate_sets import register_gate_set
from robosearch.ltr.feature_logger import FeatureLogger
from robosearch.ltr.gate_data import Tier2CheckReport, check_gate_tier2, main
from robosearch.schemas import RankingProfile, query_hash_of
from robosearch.settings import Settings

from .test_promotion_support import ANOMALY, GateWorld
from .test_tier3_support import logged_query, segment

pytestmark = pytest.mark.unit

CANDIDATE = "labels/tier2/queries/gate-v2/queries.yaml"  # gate_data.yaml: ADR-0019 D-10
V1 = "labels/tier2/queries/v1/queries.yaml"
TRAINING_TEXT = "a training query of bench-medium"
BURNED_GATE_TEXT = "a query of the closed set bench-gate"
Items = list[dict[str, Any]]


def _items(tag: str, pairs: int = 20) -> Items:
    out: Items = []
    for profile in RankingProfile:
        for i in range(pairs):
            for lang in ("en", "ja"):
                text = (
                    f"{tag} {profile.value} request number {i}"
                    if lang == "en"
                    else f"{tag} {profile.value} の検索依頼 {i} 番"
                )
                out.append(
                    {
                        "id": f"{profile.value}-{lang}-{i:02d}",
                        "lang": lang,
                        "profile": profile.value,
                        "text": text,
                    }
                )
    return out


def _write(path: Path, items: Items) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"version": 1, "queries": items}
    text = yaml.safe_dump(document, allow_unicode=True)  # pyright: ignore[reportUnknownMemberType]
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class World:
    """A data directory with a v1 file, training Tier 1 queries and a candidate file."""

    def __init__(self, root: Path) -> None:
        self.settings = Settings(data_dir=root / "data")
        self.data = Path(self.settings.data_dir)
        v1 = _write(self.data / V1, _items("old", 1))
        base = load_promotion_config()
        self.config: PromotionConfig = base.model_copy(
            update={
                "gate_set": base.gate_set.model_copy(
                    update={"tier2_v1_queries": V1, "tier2_v1_queries_sha256": v1}
                )
            }
        )
        self.tier1("bench-medium", [TRAINING_TEXT])
        # bench-gate is burned too (ADR-0019 D-10): its Tier 1 queries are training-side now
        self.tier1("bench-gate", [BURNED_GATE_TEXT])

    def tier1(self, corpus: str, texts: list[str]) -> Path:
        path = self.settings.labels_dir / "tier1" / corpus / "v" / "queries.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"query_hash": query_hash_of(t)} for t in texts] + [{"query_hash": None}]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def check(self, items: Items | None = None, queries: str | None = None) -> Tier2CheckReport:
        if items is not None:
            _write(self.data / CANDIDATE, items)
        return check_gate_tier2(self.settings, queries, promotion=self.config)


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def _has(report: Tier2CheckReport, *needles: str) -> None:
    assert not report.ok
    assert any(all(n in p for n in needles) for p in report.problems), report.problems


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# ----------------------------------------------------------------------------- accepted
def test_a_valid_file_passes_and_nothing_is_written(world: World) -> None:
    items = _items("new")
    items[0]["intended"] = {"ranges": {"object_mass_kg": [0.1, 0.2]}}
    items[1]["intended"] = {"ranges": {"params.disturbance_force_n": [8, 15]}}
    items[2]["intended"] = {}
    _write(world.data / CANDIDATE, items)
    before = _snapshot(world.data)
    report = world.check()
    assert report.ok, report.problems
    assert report.path == CANDIDATE and report.n_queries == 160
    assert report.sha256 == hashlib.sha256(before[CANDIDATE]).hexdigest()
    for profile in RankingProfile:
        count = report.profiles[profile.value]
        assert (count.queries, count.en, count.ja, count.twin_pairs) == (40, 20, 20, 20)
    assert report.compared["the v1 Tier 2 file"] == 8
    # bench-medium and (ADR-0019 D-10) bench-gate: one query each
    assert report.compared["the Tier 1 queries of the training corpora"] == 2
    assert report.compared["the lineage of a candidate or published model"] == 0
    assert report.compared["the search log (feedback training queries)"] == 0
    assert any("model outputs" in n for n in report.notices)
    assert _snapshot(world.data) == before
    json.dumps(report.to_json())


def test_extra_unpaired_queries_are_allowed_and_noted(world: World) -> None:
    items = _items("new")
    items.append(
        {"id": "x-en-01", "lang": "en", "profile": ANOMALY.value, "text": "one more request"}
    )
    report = world.check(items)
    assert report.ok, report.problems
    assert any("without a twin" in n and "x-en-01" in n for n in report.notices)


def test_the_gate_corpus_own_tier1_queries_are_not_training_queries(world: World) -> None:
    items = _items("new")
    world.tier1("bench-gate2", [items[0]["text"]])  # the gate corpus of gate_data.yaml
    assert world.check(items).ok


# ------------------------------------------------------------------------------- counts
def test_too_few_queries_and_pairs(world: World) -> None:
    report = world.check(_items("new", 19))
    _has(report, "scene_discovery: 38 queries", "at least 40")
    _has(report, "sim_config_match: 19 EN/JA twin pairs", "at least 20")
    assert sum("twin pairs" in p for p in report.problems) == 4


def test_forty_queries_without_twenty_pairs(world: World) -> None:
    items = _items("new")
    # one Japanese twin gets an unrelated id: 40 queries, 19 pairs
    target = next(i for i in items if i["id"] == f"{ANOMALY.value}-ja-07")
    target["id"] = f"{ANOMALY.value}-ja-99"
    report = world.check(items)
    assert report.profiles[ANOMALY.value].queries == 40
    assert report.problems == (f"{ANOMALY.value}: 19 EN/JA twin pairs (need at least 20)",)


# ----------------------------------------------------------------------------- per item
def _set(index: int, **fields: Any) -> Callable[[Items], None]:
    def edit(items: Items) -> None:
        items[index].update(fields)

    return edit


def _ranges(value: Any) -> Callable[[Items], None]:
    return _set(0, intended={"ranges": value})


@pytest.mark.parametrize(
    ("edit", "needles"),
    [
        (_set(0, lang="fr"), ("lang must be en or ja",)),
        (_set(0, profile="nope"), ("unknown profile",)),
        (_set(0, id="scene-ja-00"), ("exactly one '-en-'",)),
        (_set(0, id="scene00"), ("exactly one '-en-'",)),
        (_set(0, id="a-en-b-ja-c"), ("exactly one '-en-'",)),
        (_set(0, text="  "), ("missing or empty", "text")),
        (_set(0, text=7), ("missing or empty", "text")),
        (_set(0, intented={}), ("unknown key", "intented")),
        (_set(1, text="english only text"), ("no Japanese script",)),
        (_set(0, text="日本語の文"), ("contains Japanese script",)),
        (_set(0, intended=["x"]), ("intended must be a mapping",)),
        (_ranges([1, 2]), ("intended.ranges must be a mapping",)),
        (_ranges({"colour": [0, 1]}), ("unknown range field", "colour")),
        (_ranges({"object_mass_kg": [1]}), ("must be [low, high]",)),
        (_ranges({"object_mass_kg": [2, 1]}), ("must be [low, high]",)),
        (_ranges({"object_mass_kg": ["a", "b"]}), ("must be [low, high]",)),
        (_ranges({"object_mass_kg": [0, float("nan")]}), ("must be [low, high]",)),
        (_ranges({"object_mass_kg": 3}), ("must be [low, high]",)),
    ],
)
def test_item_problems(
    tmp_path: Path, edit: Callable[[Items], None], needles: tuple[str, ...]
) -> None:
    """``check-tier2`` finds it, and registration refuses the same file without writing."""
    gate = GateWorld(tmp_path)
    _burned_tier1(gate.settings)
    request = replace(gate.request(1), tier2_queries=CANDIDATE)
    items = _items("new")
    edit(items)
    _write(gate.data / CANDIDATE, items)
    _has(check_gate_tier2(gate.settings, promotion=gate.config), *needles)
    with pytest.raises(PromotionError):
        register_gate_set(request, paths=gate.paths, sources=gate.sources, config=gate.config)
    assert not gate.paths.ledger.exists() and not gate.paths.sets_dir.exists()


def test_every_problem_is_reported_not_only_the_first(world: World) -> None:
    items = _items("new")
    items[0]["profile"] = "nope"
    items[5]["text"] = "english only text"
    report = world.check(items)
    _has(report, "unknown profile")
    _has(report, "no Japanese script")


def test_duplicates_and_broken_pairs(world: World) -> None:
    items = _items("new")
    items[2]["text"] = "  " + items[0]["text"].upper()  # equal after normalisation
    _has(world.check(items), "same query text", items[0]["id"], items[2]["id"])
    items = _items("new")
    items[2]["id"] = items[0]["id"]
    _has(world.check(items), "same query id")
    items = _items("new")
    items.append({**items[1], "id": "scene_discovery-ja-00", "text": "別の依頼です"})
    _has(world.check(items), "two queries of one language")
    items = _items("new")
    items[1]["profile"] = ANOMALY.value
    _has(world.check(items), "spans two profiles")


# ------------------------------------------------------------------------------ overlap
def test_overlap_with_the_v1_file(world: World) -> None:
    items = _items("new")
    old = _items("old", 1)
    items[0]["text"] = old[0]["text"]
    _has(world.check(items), "1 query hash(es) in common with the v1 Tier 2 file", items[0]["id"])
    (world.data / V1).write_bytes((world.data / V1).read_bytes() + b"\n")
    _has(world.check(_items("new")), "differs from its pinned sha256")
    (world.data / V1).rename(world.data / "v1.moved")
    _has(world.check(_items("new")), "v1 Tier 2 query file cannot be checked")


def test_overlap_with_training_tier1_queries(world: World) -> None:
    items = _items("new")
    items[4]["text"] = TRAINING_TEXT.upper()
    _has(world.check(items), "Tier 1 queries of the training corpora", items[4]["id"])
    other = _items("new")
    world.tier1("bench-small", [other[6]["text"]])
    _has(world.check(other), "Tier 1 queries of the training corpora", other[6]["id"])


def test_missing_or_broken_training_queries_fail_closed(tmp_path: Path) -> None:
    world = World(tmp_path)
    path = world.tier1("bench-medium", [])
    path.write_text("not json\n", encoding="utf-8")
    _has(world.check(_items("new")), "training corpora cannot be checked")
    path.rename(path.with_name("moved"))
    report = world.check(_items("new"))
    _has(report, "cannot be checked", "no Tier 1 queries of the training corpus 'bench-medium'")
    assert all(str(tmp_path) not in p for p in report.problems)


def test_overlap_with_the_search_log(world: World) -> None:
    logged = logged_query("q-feedback", [segment("01JDK3M9Q2R7T5V8X1ZB4C0001")])
    root = world.settings.search_logs_dir
    with FeatureLogger(root) as logger:
        assert logger.log_query(logged.record)
    items = _items("new")
    items[8]["text"] = "text of q-feedback"
    report = world.check(items)
    _has(report, "search log", items[8]["id"])
    assert report.compared["the search log (feedback training queries)"] == 1
    partitions = sorted(root.rglob("*.parquet"))
    assert partitions
    for partition in partitions:
        partition.write_bytes(b"not parquet")
    report = world.check(_items("new"))
    _has(report, "search log (feedback training queries) cannot be checked")
    assert all(str(world.data) not in p for p in report.problems)


def test_overlap_with_a_candidate_lineage_and_a_registered_set(tmp_path: Path) -> None:
    gate = GateWorld(tmp_path)
    _burned_tier1(gate.settings)
    items = _items("new")
    gate.candidate("strong", lineage={"query_hashes": [query_hash_of(items[3]["text"])]})
    _write(gate.data / CANDIDATE, items)
    report = check_gate_tier2(gate.settings, promotion=gate.config)
    _has(report, "lineage of a candidate or published model", items[3]["id"])

    eval_set_id = gate.register(1)
    registered = yaml.safe_load(
        (gate.data / "labels/tier2/queries/gate1/queries.yaml").read_text()
    )["queries"]
    items = _items("new")
    items[0]["text"] = registered[0]["text"]
    _write(gate.data / CANDIDATE, items)
    report = check_gate_tier2(gate.settings, promotion=gate.config)
    _has(report, f"gate set {eval_set_id}", items[0]["id"])

    gate.paths.ledger.write_bytes(b"garbage\n")
    report = check_gate_tier2(gate.settings, promotion=gate.config)
    _has(report, "registered gate sets cannot be checked")


class _Holder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings


def _burned_tier1(settings: Settings) -> None:
    """Tier 1 queries of both burned corpora (bench-gate too since ADR-0019 D-10)."""
    World.tier1(_Holder(settings), "bench-medium", [TRAINING_TEXT])  # type: ignore[arg-type]
    World.tier1(_Holder(settings), "bench-gate", [BURNED_GATE_TEXT])  # type: ignore[arg-type]


def test_a_broken_lineage_fails_closed(tmp_path: Path) -> None:
    gate = GateWorld(tmp_path)
    _burned_tier1(gate.settings)
    version = gate.candidate("strong")
    (gate.paths.candidates / ANOMALY.value / version / "lineage.json").write_text("{}")
    _write(gate.data / CANDIDATE, _items("new"))
    _has(
        check_gate_tier2(gate.settings, promotion=gate.config),
        "lineage of a candidate or published model cannot be checked",
    )


def test_a_checked_file_registers_and_stays_acceptable_afterwards(tmp_path: Path) -> None:
    gate = GateWorld(tmp_path)
    _burned_tier1(gate.settings)
    request = gate.request(1)
    _write(gate.data / CANDIDATE, _items("new"))
    assert check_gate_tier2(gate.settings, promotion=gate.config).ok
    record = register_gate_set(
        replace(request, tier2_queries=CANDIDATE),
        paths=gate.paths,
        sources=gate.sources,
        config=gate.config,
    )
    again = check_gate_tier2(gate.settings, promotion=gate.config)
    assert again.ok, again.problems
    assert again.sha256 == record.identity.tier2_queries_sha256
    assert any(f"already registered as gate set {record.eval_set_id}" in n for n in again.notices)


# --------------------------------------------------------------------------------- files
@pytest.mark.parametrize(
    ("content", "needle"),
    [
        (None, "cannot be read"),
        (b"queries: [", "not valid UTF-8 YAML"),
        (b"\xff\xfe", "not valid UTF-8 YAML"),
        (b"- a\n- b\n", "non-empty top-level list"),
        (b"queries: []\n", "non-empty top-level list"),
        (b"queries: [3]\n", "not a mapping"),
    ],
)
def test_unusable_files(tmp_path: Path, content: bytes | None, needle: str) -> None:
    world = World(tmp_path)
    if content is not None:
        path = world.data / CANDIDATE
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
    report = world.check()
    _has(report, needle)
    assert str(tmp_path) not in json.dumps(report.to_json())


@pytest.mark.parametrize("queries", ["/etc/hosts", "../outside.yaml"])
def test_the_path_must_be_inside_the_data_directory(world: World, queries: str) -> None:
    report = world.check(queries=queries)
    _has(report, "relative to the data directory")
    assert report.sha256 is None and "/etc/" not in report.path


def test_the_command_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command uses the committed promotion config, so the v1 pin cannot match here."""
    world = World(tmp_path)
    _write(world.data / CANDIDATE, _items("new"))
    assert main(["check-tier2", "--json"], settings=world.settings) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["n_queries"] == 160
    assert any("v1 Tier 2 query file" in p for p in out["problems"])
    assert main(["check-tier2", "--queries", "nope.yaml"], settings=world.settings) == 1
    text = capsys.readouterr().out
    assert "NOT ACCEPTABLE" in text and str(tmp_path) not in text
