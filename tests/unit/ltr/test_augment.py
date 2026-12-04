"""Anomaly training-query augmentation (ADR-0019 D-6): generator, acceptance, version, CLI.

Everything runs on the synthetic corpus of ``test_labeler_tier1_corpus`` with the PRODUCTION router
(rules only, no model, no network) or a stub router where the acceptance logic itself is tested.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.ltr._collect.tier1 import ensure_tier1
from robosearch.ltr._labels import augment as aug
from robosearch.ltr._labels.augment import (
    AugmentConfig,
    AugmentConfigError,
    AugmentError,
    LanguagePools,
    augmentation_hash,
    augmented_version,
    generate_description_queries,
    load_augment_config,
    main,
    plan_augmentation,
    router_config_sha256,
    write_augmentation,
)
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_config import Tier1Config, config_sha256, load_tier1_config
from robosearch.ltr._labels.tier1_qrels import (
    QUERIES_FILE,
    build_tier1_qrels,
    read_tier1_qrels,
)
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.schemas import (
    ParsedSearchPlan,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    VectorQuery,
)
from robosearch.search.query_router import RouterDiagnostics, default_router
from robosearch.settings import Settings

from .test_labeler_tier1_corpus import make_table

P = RankingProfile
TABLE: SegmentTable = make_table(40)
T1: Tier1Config = load_tier1_config()
SMALL = {"train": 12, "val": 6}


def small_cfg(**over: Any) -> AugmentConfig:
    """The shipped config with a volume the 40-episode synthetic corpus can serve."""
    base = load_augment_config()
    return base.model_copy(
        update={"volume": base.volume.model_copy(update=SMALL), "corpus": "synthetic", **over}
    )


class StubRouter:
    """Router stand-in with a scripted verdict per call."""

    def __init__(
        self,
        *,
        event_after: int = 0,
        no_vector: bool = False,
        filters: bool = False,
    ) -> None:
        self.event_after = event_after  # first N calls of each query carry an event query
        self.no_vector = no_vector
        self.filters = filters
        self.calls = 0

    def route_with_diagnostics(
        self, text: str, *, waveform: object | None = None
    ) -> tuple[ParsedSearchPlan, RouterDiagnostics]:
        from robosearch.schemas import EventQuery, PhysicsEventType

        self.calls += 1
        event = (
            EventQuery(tokens=(PhysicsEventType.TANGENTIAL_SLIP,), max_gap=1, ordered=True)
            if self.calls <= self.event_after
            else None
        )
        vectors = (
            ()
            if self.no_vector
            else (VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text=text),)
        )
        flt = (RangeFilter(field="params.robot_model", eq="franka_panda"),) if self.filters else ()
        plan = ParsedSearchPlan(
            lexical_query=text, event_query=event, vector_queries=vectors, hard_filters=flt
        )
        return plan, RouterDiagnostics()


def generate(router: Any = None, cfg: AugmentConfig | None = None) -> Any:
    return generate_description_queries(
        TABLE, T1, cfg or small_cfg(), router if router is not None else default_router()
    )


# ------------------------------------------------------------------------------- config
def test_shipped_config_pins_the_adr_values() -> None:
    cfg = load_augment_config()
    assert cfg.profile is P.sensor_anomaly_debug
    assert cfg.kind == "description"
    assert cfg.generator_seed == 52
    assert (cfg.volume.train, cfg.volume.val) == (300, 100)
    assert cfg.max_attempts == 20
    assert cfg.p_ja == 0.5
    assert set(cfg.languages) == {"en", "ja"}


def test_config_rejects_unknown_keys_and_incomplete_pools(tmp_path: Path) -> None:
    src = (Path(aug.__file__).parents[4] / "configs" / "ltr" / "augment.yaml").read_text("utf-8")
    bad = tmp_path / "a.yaml"
    bad.write_text(src + "\nsurprise: 1\n", encoding="utf-8")
    with pytest.raises(AugmentConfigError):
        load_augment_config(bad)
    en: dict[str, Any] = load_augment_config().languages["en"].model_dump()
    outcomes: dict[str, Any] = en["outcomes"]
    narration: dict[str, Any] = en["narration"]
    broken_variants: list[dict[str, Any]] = [
        {"frames": ["{outcome} but no signature slot"]},
        {"frames": ["{outcome}{signature_part}{unknown}"]},
        {"robot_parts": [" with nobody"]},
        {"outcomes": {k: v for k, v in outcomes.items() if k != "slip"}},
        {"narration": {**narration, "OBJECT_DROP": []}},
    ]
    for broken in broken_variants:
        with pytest.raises(ValidationError):
            LanguagePools.model_validate({**en, **broken})
    with pytest.raises(AugmentConfigError):
        load_augment_config(tmp_path / "missing.yaml")


# ----------------------------------------------------------------------------- generator
def test_generation_is_deterministic_and_seeded_by_the_config_only() -> None:
    a = generate().queries
    b = generate().queries
    assert a == b and len(a) > 0
    assert generate(cfg=small_cfg(generator_seed=53)).queries != a
    # each split has its own generator: changing the val volume leaves the train queries alone
    more_val = small_cfg()
    more_val = more_val.model_copy(
        update={"volume": more_val.volume.model_copy(update={"val": SMALL["val"] + 3})}
    )
    train = [q for q in generate().queries if q.split == "train"]
    assert train == [q for q in generate(cfg=more_val).queries if q.split == "train"]


def test_the_module_uses_no_global_rng() -> None:
    tree = ast.parse(Path(aug.__file__).read_text(encoding="utf-8"))
    names = {
        f"{ast.unparse(n.value)}.{n.attr}"
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and ast.unparse(n.value) in ("np.random", "random")
    }
    assert names <= {"np.random.Generator", "np.random.default_rng"}
    imported = {
        alias.name
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
        for alias in n.names
    }
    assert "random" not in imported


def test_split_discipline_train_rows_train_seeds_val_rows_val_seeds_never_test() -> None:
    res = generate()
    seg_split = {
        str(s): str(p)
        for s, p in zip(
            TABLE.segment_ids,
            TABLE.split_of_segments(T1.splits.n_folds, T1.splits.seed),
            strict=True,
        )
    }
    assert {q.split for q in res.queries} == {"train", "val"}
    for q in res.queries:
        assert seg_split[q.seed_segment_id] == q.split != "test"
    n_train = sum(q.split == "train" for q in res.queries)
    n_val = sum(q.split == "val" for q in res.queries)
    assert (n_train, n_val) == (SMALL["train"], SMALL["val"])
    assert res.stats.requested == {"train": SMALL["train"], "val": SMALL["val"]}


def test_every_accepted_query_is_a_plain_description_with_a_text_vector() -> None:
    router = default_router()
    res = generate(router)
    anomaly_tokens = set(T1.anomaly_tokens)
    for q in res.queries:
        assert q.profile is P.sensor_anomaly_debug and q.kind == "description"
        assert q.text and q.lang in ("en", "ja")
        assert q.event_query is None and q.waveform is None
        assert q.param_targets == {} and q.hard_filters == ()
        plan, _ = router.route_with_diagnostics(q.text)
        plan = plan.model_copy(update={"ranking_profile": P.sensor_anomaly_debug})
        assert plan.event_query is None
        assert any(v.key is QueryVectorKey.text_to_text_emb for v in plan.vector_queries)
        # intent: failure mode plus the full signature, exactly as for the other anomaly kinds
        row = next(i for i, s in enumerate(TABLE.segment_ids) if str(s) == q.seed_segment_id)
        facts = TABLE.facts(row)
        cap = T1.queries.sensor_anomaly_debug.max_signature_len
        assert q.intent.failure_mode == facts.failure_mode
        assert q.intent.event_tokens == facts.event_tokens[:cap]
        assert q.intent.robot_model is None and q.intent.task_type is None
        assert set(facts.event_tokens) & anomaly_tokens


def test_half_of_each_split_is_japanese() -> None:
    res = generate()
    for split, n in SMALL.items():
        langs = [q.lang for q in res.queries if q.split == split]
        assert langs.count("ja") == n // 2 and langs.count("en") == n - n // 2
    assert any(ord(ch) > 0x3000 for q in res.queries if q.lang == "ja" for ch in str(q.text))


def test_acceptance_redraws_then_skips_and_counts() -> None:
    cfg = small_cfg()
    never = StubRouter(event_after=10**9)
    res = generate(never, cfg)
    assert res.queries == ()
    assert res.stats.skipped == {"train": SMALL["train"], "val": SMALL["val"]}
    assert never.calls == (SMALL["train"] + SMALL["val"]) * cfg.max_attempts
    assert res.stats.rejections == {"event_query": never.calls}

    late = StubRouter(event_after=3)  # the first three attempts of the run are rejected
    res = generate(late, cfg)
    assert len(res.queries) == SMALL["train"] + SMALL["val"]
    assert res.stats.attempts_histogram.get(4, 0) == 1 and res.stats.rejections["event_query"] == 3

    novec = StubRouter(no_vector=True)
    res = generate(novec, cfg)
    assert res.queries == () and res.stats.rejections == {"no_text_vector": novec.calls}


def test_a_filter_the_router_derives_stays_and_none_is_added() -> None:
    res = generate(StubRouter(filters=True))
    assert len(res.queries) == SMALL["train"] + SMALL["val"]
    assert all(q.hard_filters == () for q in res.queries)
    assert res.stats.router_filters_kept == len(res.queries)


def test_ordinals_continue_after_the_base_and_ids_are_unique() -> None:
    res = generate_description_queries(TABLE, T1, small_cfg(), default_router(), first_ordinal=1000)
    ordinals = [q.ordinal for q in res.queries]
    assert ordinals == list(range(1000, 1000 + len(ordinals)))
    assert len({q.query_id for q in res.queries}) == len(res.queries)


# ---------------------------------------------------------------------- version and files
@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("aug-labels")
    t1 = ensure_tier1(
        TABLE, root, seed=11, cfg=T1, per_profile={p: 8 for p in P}, with_leakage=False
    )
    return {"root": root, "base": t1}


def _plan(world: dict[str, Any], cfg: AugmentConfig | None = None) -> aug.AugmentPlan:
    return plan_augmentation(
        world["base"].location, TABLE, T1, cfg or small_cfg(), default_router()
    )


def test_version_name_is_derived_from_the_hash(world: dict[str, Any]) -> None:
    plan = _plan(world)
    base = world["base"]
    digest = augmentation_hash(
        base_version=base.version,
        base_manifest_sha256=base.manifest_sha256,
        augment_config_sha256=aug.augment_config_sha256(small_cfg()),
        labels_config_sha256=config_sha256(T1),
        router_config_sha256=router_config_sha256(default_router()),
        glossary_sha256=aug.glossary_sha256(default_router()),
        corpus_fingerprint=TABLE.fingerprint,
    )
    assert plan.version == augmented_version(base.version, digest)
    assert plan.version == f"{base.version}-aug{digest[:8]}"
    assert _plan(world, small_cfg(generator_seed=99)).version != plan.version
    assert _plan(world).version == plan.version


def test_base_queries_and_qrels_are_carried_over_unchanged(
    world: dict[str, Any], tmp_path: Path
) -> None:
    base = world["base"]
    plan = _plan(world)
    target = write_augmentation(plan, tmp_path)
    assert target == tmp_path / TABLE.corpus / plan.version
    new = read_tier1_qrels(str(target))
    old = base.qrels
    base_lines = (base.location / QUERIES_FILE).read_bytes().splitlines()
    new_lines = set((target / QUERIES_FILE).read_bytes().splitlines())
    assert set(base_lines) <= new_lines  # byte-identical canonical JSON lines
    assert len(new_lines) == len(base_lines) + len(plan.queries)
    for q in old.queries:
        assert new.query(q.query_id) == q
        assert new.positives_of(q.query_id) == old.positives_of(q.query_id)
    for profile in P:
        if profile is not P.sensor_anomaly_debug:
            assert new.stats[profile.value] == old.stats[profile.value]
    sa_new, sa_old = (
        new.stats[P.sensor_anomaly_debug.value],
        old.stats[P.sensor_anomaly_debug.value],
    )
    assert sa_new.n_queries == sa_old.n_queries + len(plan.queries)
    # the new queries' qrels are exactly what the unchanged label rule gives them
    ref = build_tier1_qrels(TABLE, plan.queries, T1, seed=old.seed)
    for q in plan.queries:
        assert new.positives_of(q.query_id) == ref.positives_of(q.query_id)
    assert new.config_sha256 == old.config_sha256 and new.seed == old.seed
    assert new.fingerprint == old.fingerprint


def test_manifest_records_both_config_hashes_and_the_router_hash(
    world: dict[str, Any], tmp_path: Path
) -> None:
    plan = _plan(world)
    target = write_augmentation(plan, tmp_path)
    manifest = json.loads((target / "manifest.json").read_text("utf-8"))
    a = manifest["augmentation"]
    assert manifest["version"] == plan.version
    assert a["base_version"] == world["base"].version
    assert a["base_manifest_sha256"] == world["base"].manifest_sha256
    assert a["labels_config_sha256"] == config_sha256(T1) == manifest["config_sha256"]
    assert a["augment_config_sha256"] == aug.augment_config_sha256(small_cfg())
    assert a["router_config_sha256"] == router_config_sha256(default_router())
    assert len(a["glossary_sha256"]) == 64
    assert a["generator_seed"] == 52 and a["kind"] == "description"
    assert a["counts"]["accepted"] == len(plan.queries)
    assert a["counts"]["requested"] == {"train": SMALL["train"], "val": SMALL["val"]}
    assert plan.version.endswith("-aug" + a["version_hash"][:8])
    sha = hashlib.sha256((target / QUERIES_FILE).read_bytes()).hexdigest()
    assert manifest["files"][QUERIES_FILE]["sha256"] == sha


def test_the_new_version_is_create_only(world: dict[str, Any], tmp_path: Path) -> None:
    plan = _plan(world)
    target = write_augmentation(plan, tmp_path)
    before = {p: p.read_bytes() for p in target.iterdir()}
    with pytest.raises(FileExistsError):
        write_augmentation(plan, tmp_path)
    assert {p: p.read_bytes() for p in target.iterdir()} == before
    # a half-written directory (no manifest) is refused as well, and left alone
    other = _plan(world, small_cfg(generator_seed=7))
    partial = tmp_path / TABLE.corpus / other.version
    partial.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        write_augmentation(other, tmp_path)
    assert list(partial.iterdir()) == []


def test_a_base_made_under_other_label_rules_or_corpus_is_refused(
    world: dict[str, Any],
) -> None:
    other_cfg = T1.model_copy(update={"phase_min_overlap_frac": 0.4})
    with pytest.raises(AugmentError, match="label"):
        plan_augmentation(world["base"].location, TABLE, other_cfg, small_cfg(), default_router())
    other_table = make_table(40)
    object.__setattr__(other_table, "fingerprint", "0" * 64)
    with pytest.raises(AugmentError, match="corpus"):
        plan_augmentation(world["base"].location, other_table, T1, small_cfg(), default_router())


def test_planning_never_writes(world: dict[str, Any], tmp_path: Path) -> None:
    before = sorted(p for p in world["root"].rglob("*"))
    _plan(world)
    assert sorted(p for p in world["root"].rglob("*")) == before


# ------------------------------------------------------------------------------------ CLI
def test_cli_dry_run_writes_nothing_under_data(
    world: dict[str, Any],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "data"
    labels = data / "labels" / "tier1" / TABLE.corpus
    labels.mkdir(parents=True)
    base = world["base"]
    for f in base.location.iterdir():
        (labels / base.version).mkdir(exist_ok=True)
        (labels / base.version / f.name).write_bytes(f.read_bytes())

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("dry-run must not write")

    monkeypatch.setattr(aug, "_write_file", boom)
    monkeypatch.setattr(aug, "write_augmentation", boom)
    snapshot = sorted(p for p in data.rglob("*"))
    cfg_path = tmp_path / "augment.yaml"
    cfg_path.write_text(
        (Path(aug.__file__).parents[4] / "configs" / "ltr" / "augment.yaml")
        .read_text("utf-8")
        .replace("corpus: bench-medium", f"corpus: {TABLE.corpus}")
        .replace("train: 300", f"train: {SMALL['train']}")
        .replace("val: 100", f"val: {SMALL['val']}"),
        encoding="utf-8",
    )
    code = main(
        ["--base-version", base.version, "--config", str(cfg_path), "--dry-run"],
        settings=Settings(data_dir=data),
        table=TABLE,
    )
    out = capsys.readouterr().out
    assert code == 0 and "dry run" in out.lower() and "-aug" in out
    assert sorted(p for p in data.rglob("*")) == snapshot


def test_cli_requires_an_explicit_base_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--dry-run"], settings=Settings(data_dir=Path("/nonexistent-data")))
    assert exc.value.code != 0
    assert "--base-version" in capsys.readouterr().err


def test_cli_refuses_a_missing_or_floating_base_version(tmp_path: Path) -> None:
    for bad in ("latest", "newest", "*", "", "../x", "a/b"):
        assert (
            main(
                ["--base-version", bad, "--dry-run"],
                settings=Settings(data_dir=tmp_path),
                table=TABLE,
            )
            == 2
        )
    assert (
        main(
            ["--base-version", "g2-s1-c00000000-f00000000-q1", "--dry-run"],
            settings=Settings(data_dir=tmp_path),
            table=TABLE,
        )
        == 2
    )


def test_the_query_encoder_reproduces_the_base_lines_byte_for_byte(world: dict[str, Any]) -> None:
    for line in (world["base"].location / QUERIES_FILE).read_bytes().splitlines():
        assert aug._line(LabeledQuery.model_validate_json(line)) == line + b"\n"  # pyright: ignore[reportPrivateUsage]


# ------------------------------------------------- RV-5 F2 finding 7: atomic version directory
def _siblings(tmp_path: Path) -> list[str]:
    parent = tmp_path / TABLE.corpus
    return sorted(p.name for p in parent.iterdir()) if parent.is_dir() else []


def test_the_version_is_published_by_one_rename_with_the_planned_bytes(
    world: dict[str, Any], tmp_path: Path
) -> None:
    plan = _plan(world)
    target = write_augmentation(plan, tmp_path)
    assert _siblings(tmp_path) == [plan.version]  # no hidden temporary directory is left
    assert {p.name: p.read_bytes() for p in target.iterdir()} == dict(plan.files)


def test_a_crash_while_writing_leaves_no_version_and_no_temporary_directory(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(world)
    calls: list[str] = []
    real = getattr(aug, "_write_file", None)

    def crash_on_second(path: Path, data: bytes) -> None:
        calls.append(Path(path).name)
        if len(calls) == 2:
            raise OSError("disk full")
        assert real is not None
        real(path, data)

    monkeypatch.setattr(aug, "_write_file", crash_on_second, raising=False)
    with pytest.raises(OSError, match="disk full"):
        write_augmentation(plan, tmp_path)
    assert calls  # the files go through the durable writer
    assert _siblings(tmp_path) == []  # neither the final name nor a hidden temporary sibling
    monkeypatch.undo()
    target = write_augmentation(plan, tmp_path)  # a clean retry publishes the same bytes
    assert {p.name: p.read_bytes() for p in target.iterdir()} == dict(plan.files)


def test_a_version_created_concurrently_is_not_replaced(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(world)
    final = tmp_path / TABLE.corpus / plan.version
    real = getattr(aug, "_write_file", None)

    def racer(path: Path, data: bytes) -> None:
        final.mkdir(parents=True, exist_ok=True)
        (final / "other-writer").write_bytes(b"x")  # someone else won the name meanwhile
        assert real is not None
        real(path, data)

    monkeypatch.setattr(aug, "_write_file", racer, raising=False)
    with pytest.raises(FileExistsError):
        write_augmentation(plan, tmp_path)
    assert sorted(p.name for p in final.iterdir()) == ["other-writer"]
    assert _siblings(tmp_path) == [plan.version]  # the temporary directory was removed
