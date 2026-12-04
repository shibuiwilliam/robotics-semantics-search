"""``configs/ltr/gate_data.yaml`` and the Tier 1 build of a gate corpus (ADR-0013 D-8, D-9)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._eval.config import repo_root
from robosearch.ltr._labels.tier1_table import SegmentTable, table_from_rows
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.errors import PromotionConfigError, PromotionRefusedError
from robosearch.ltr._promotion.gate_data_config import (
    GateDataConfig,
    default_gate_data_config_path,
    load_gate_data_config,
)
from robosearch.ltr._promotion.gate_sets import (
    GateSetRequest,
    LakeGateSources,
    register_gate_set,
)
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr.gate_data import build_gate_tier1, gate_labels_config, main
from robosearch.ltr.labeler import (
    config_sha256,
    episode_split,
    load_tier1_config,
    read_tier1_qrels,
    run_tier1,
    write_tier1_run,
)
from robosearch.schemas import (
    SCHEMA_VERSION,
    IndexManifest,
    RankingProfile,
    feature_spec_hash,
)
from robosearch.settings import Settings
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths

from .test_labeler_tier1_corpus import make_rows
from .test_labeler_tier1_lake import (
    CORPUS,
    _annotation,  # pyright: ignore[reportPrivateUsage]
    _episode,  # pyright: ignore[reportPrivateUsage]
    _lake,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.unit

ANOMALY = RankingProfile.sensor_anomaly_debug
MINING = RankingProfile.training_data_mining
GATE = "gate-unit"
_FOUR_HUNDRED = 401  # _lake reuses one id for its "other-run" episode: 400 corpus episodes


def _config(corpus: str = GATE, *, queries: int = 60, required: int = 50, **tier1: Any) -> Any:
    base = load_gate_data_config()
    t1 = base.tier1.model_copy(
        update={
            "queries_per_profile": {p: queries for p in RankingProfile},
            "required_with_positive": {p: required for p in RankingProfile},
            **tier1,
        }
    )
    return base.model_copy(update={"corpus": corpus, "index_name": corpus, "tier1": t1})


def _small_promotion(min_episodes: int = 20, **gate: Any) -> PromotionConfig:
    base = load_promotion_config()
    return base.model_copy(
        update={"gate_set": base.gate_set.model_copy(update={"min_episodes": min_episodes, **gate})}
    )


def _table(n: int = 400, corpus: str = GATE) -> SegmentTable:
    return table_from_rows(make_rows(n), corpus=corpus, fingerprint="e" * 64)


def _snapshot(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# -------------------------------------------------------------------------------- config
def test_the_committed_config_is_pinned() -> None:
    cfg = load_gate_data_config()
    rules = load_promotion_config().gate_set
    # ADR-0019 D-10: the second fresh set; bench-gate (set 96a199396138c6d9) is burned
    assert (cfg.corpus, cfg.index_name) == ("bench-gate2", "bench-gate2")
    assert cfg.corpus not in rules.burned_corpora
    assert "bench-gate" in rules.burned_corpora
    assert cfg.tier1.seed == 5101 != rules.collection_seed
    assert cfg.tier1.queries_per_profile == {p: 300 for p in RankingProfile}
    # ADR-0013 Consequences: at least the Phase 3 test sets for the shipped profiles
    assert cfg.tier1.required_with_positive[ANOMALY] == 163
    assert cfg.tier1.required_with_positive[MINING] == 199
    assert all(v >= 50 for v in cfg.tier1.required_with_positive.values())
    assert cfg.tier2.queries == "labels/tier2/queries/gate-v2/queries.yaml"
    assert cfg.tier2.queries != rules.tier2_v1_queries
    # the runtime smoke test runs on burned data only, through the CLONE of the frozen index
    assert (cfg.smoke.corpus, cfg.smoke.index_name) == ("bench-medium", "bench-medium-i2")
    assert cfg.smoke.index_name != "bench-medium"
    assert cfg.smoke.corpus in rules.burned_corpora
    assert (
        cfg.smoke.tier1_queries_per_profile,
        cfg.smoke.tier2_queries_per_profile,
        cfg.smoke.judge_pairs,
    ) == (2, 2, 2)
    corpus = yaml.safe_load((repo_root() / "configs/sim/bench-gate2.yaml").read_text())
    assert corpus["name"] == cfg.corpus
    assert corpus["pass1"]["run_seed"] == 5001 not in rules.training_run_seeds
    assert corpus["pass1"]["n_episodes"] >= rules.min_episodes


_CONFIG_EDITS: list[tuple[Callable[[dict[str, Any]], object], str]] = [
    (lambda d: d.update({"extra": 1}), "extra"),
    (lambda d: d["tier1"]["required_with_positive"].update({ANOMALY.value: 49}), "at least"),
    (lambda d: d["tier1"]["queries_per_profile"].update({MINING.value: 100}), "below"),
    (lambda d: d["tier1"]["queries_per_profile"].pop(MINING.value), "every ranking profile"),
    (lambda d: d["tier2"].update({"queries": "/abs/queries.yaml"}), "relative"),
    (lambda d: d["tier2"].update({"queries": "../x.yaml"}), "relative"),
    (lambda d: d.update({"corpus": "a/b"}), "corpus"),
    (lambda d: d["smoke"].update({"corpus": "bench-gate2"}), "neither the gate corpus"),
    (lambda d: d["smoke"].update({"index_name": "bench-gate2"}), "neither the gate corpus"),
    (lambda d: d["smoke"].update({"judge_pairs": 11}), "judge_pairs"),
    (lambda d: d.pop("smoke"), "smoke"),
]


@pytest.mark.parametrize(("edit", "needle"), _CONFIG_EDITS)
def test_config_rules(
    tmp_path: Path, edit: Callable[[dict[str, Any]], object], needle: str
) -> None:
    raw = yaml.safe_load(default_gate_data_config_path().read_text(encoding="utf-8"))
    edit(raw)
    path = tmp_path / "gate_data.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    with pytest.raises(PromotionConfigError, match=needle) as info:
        load_gate_data_config(path)
    assert str(tmp_path) not in str(info.value)


# ------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize(
    ("config", "table", "needle"),
    [
        (lambda: _config("bench-medium"), None, "burned"),
        (lambda: _config(seed=42), None, "collection seed"),
        (lambda: _config(), lambda: _table(399), "399 episodes"),
        (lambda: _config("bench-gate"), None, "burned"),  # ADR-0019 D-10: the closed first set
        (lambda: _config("bench-gate2"), lambda: _table(400, "bench-gate2"), "asks for 600"),
        (lambda: _config(), lambda: _table(400, "other"), "belongs to corpus"),
    ],
)
def test_preconditions_refuse_and_write_nothing(
    tmp_path: Path, config: Any, table: Any, needle: str
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    with pytest.raises(PromotionRefusedError) as info:
        build_gate_tier1(settings, config(), table=None if table is None else table())
    assert any(needle in r for r in info.value.reasons), info.value.reasons
    assert not (settings.labels_dir / "tier1").exists()


# -------------------------------------------------------------------------------- build
def test_build_holds_out_the_whole_corpus_and_keeps_other_versions(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    root = settings.labels_dir / "tier1"
    table = _table()
    counts = {p: 5 for p in RankingProfile}
    # versions that exist already: of the training corpus and (seed 42) of the gate corpus
    for corpus_table in (_table(30, "bench-medium"), table):
        run = run_tier1(corpus_table, seed=42, per_profile=counts, with_leakage=False)
        write_tier1_run(run, str(root))
    before = _snapshot(root)

    result = build_gate_tier1(settings, _config(), table=table)
    assert result.ok and result.created and result.problems == ()
    assert result.seed == 5101 and result.n_episodes == 400  # gate_data.yaml (ADR-0019 D-10)
    assert result.config_sha256 == config_sha256(gate_labels_config())
    assert result.config_sha256 != config_sha256(load_tier1_config())
    assert result.version.startswith("g") and "-s5101-" in result.version
    assert result.location == f"labels/tier1/{GATE}/{result.version}"
    after = _snapshot(root)
    assert {k: after[k] for k in before} == before  # nothing existing changed
    assert {Path(k).parent.name for k in set(after) - set(before)} == {result.version}

    location = settings.data_dir / result.location
    qrels = read_tier1_qrels(str(location))
    assert qrels.pool_scope == "corpus" and qrels.exclude_seed_episode
    assert qrels.seed == 5101 and qrels.fingerprint == table.fingerprint
    splits = {q.split for q in qrels.queries}
    assert splits == {"train", "val", "test"}  # no query is dropped for its split
    for profile in RankingProfile:
        found = result.profiles[profile.value]
        mine = [q for q in qrels.queries if q.profile is profile]
        assert found.queries == len(mine) == 60
        assert found.with_positive == sum(1 for q in mine if qrels.positives_of(q.query_id))
        assert found.with_positive >= found.required == 50
    # candidates come from every split of the corpus, never from the seed episode
    query = next(q for q in qrels.queries if q.profile is MINING)
    episodes = {s.split(":")[0] for s in qrels.positives_of(query.query_id)}
    assert {episode_split(e, 5, 0) for e in episodes} == {"train", "val", "test"}
    for q in qrels.queries:
        assert all(
            not s.startswith(q.seed_episode_id + ":") for s in qrels.positives_of(q.query_id)
        )

    again = build_gate_tier1(settings, _config(), table=table)
    assert again.ok and not again.created
    assert (again.version, again.manifest_sha256) == (result.version, result.manifest_sha256)
    assert _snapshot(root) == after
    json.dumps(result.to_json())
    assert str(tmp_path) not in "\n".join(result.lines()) + json.dumps(result.to_json())


def test_too_few_usable_queries_is_a_problem(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    required = {p: 50 for p in RankingProfile} | {ANOMALY: 61}
    result = build_gate_tier1(settings, _config(required_with_positive=required), table=_table())
    assert not result.ok
    assert len(result.problems) == 1 and result.problems[0].startswith(ANOMALY.value)
    assert "do not register" in result.problems[0]
    assert any("problem:" in line for line in result.lines())


def test_the_built_version_passes_registration_over_a_real_lake(tmp_path: Path) -> None:
    """The command's output satisfies the real ``LakeGateSources`` and ``register_gate_set``."""
    lake = _anomalous_lake(tmp_path, n=30)
    settings = Settings(data_dir=tmp_path / "data")
    burned = [_episode(lake, 500 + i, "bench-medium", _none(), 0.5) for i in range(3)]
    # bench-gate is burned too (ADR-0019 D-10): its catalog rows must be readable
    burned += [_episode(lake, 600 + i, "bench-gate", _none(), 0.5) for i in range(3)]
    Catalog(lake).append_episodes(burned)
    for episode in burned:
        AnnotationStore(lake).write(_annotation(episode))
    cfg = _config(CORPUS, queries=50, required=50)
    # nothing is lowered but the registration minimum of episodes
    rules = _small_promotion()
    result = build_gate_tier1(settings, cfg, promotion=rules)
    sources = LakeGateSources(settings)
    info = sources.tier1(CORPUS, result.version)
    assert (info.seed, info.pool_scope, info.corpus) == (5101, "corpus", CORPUS)
    assert info.config_sha256 == sources.expected_tier1_config_sha256()
    assert info.corpus_fingerprint == sources.corpus_fingerprint(CORPUS)
    assert info.manifest_sha256 == result.manifest_sha256

    v1 = _queries(settings.data_dir / "labels/tier2/queries/v1/queries.yaml", "old", 1)
    new = "labels/tier2/queries/gate-v2/queries.yaml"
    _queries(settings.data_dir / new, "new", 20)
    index = settings.index_dir / CORPUS
    index.mkdir(parents=True)
    manifest = IndexManifest(
        schema_version=SCHEMA_VERSION,
        feature_spec_hash=feature_spec_hash(),
        vector_fields=(),
        created_at=datetime(2026, 11, 29, tzinfo=UTC),
        corpus_name=CORPUS,
    )
    (index / "index_manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    assert sources.index_corpus_name(CORPUS) == CORPUS
    rules = _small_promotion(
        tier2_v1_queries="labels/tier2/queries/v1/queries.yaml", tier2_v1_queries_sha256=v1
    )
    record = register_gate_set(
        GateSetRequest(
            CORPUS, 4001, CORPUS, result.version, new, rules.gate_set.judge_partition_id
        ),
        paths=PromotionPaths.from_settings(settings),
        sources=sources,
        config=rules,
    )
    assert record.identity.tier1_seed == 5101
    assert record.identity.tier1_manifest_sha256 == result.manifest_sha256


def _anomalous_lake(tmp_path: Path, n: int) -> LakePaths:
    """The tiny real lake with an anomaly token, so every profile has eligible query seeds."""
    lake, episodes = _lake(tmp_path, n=n)
    store = AnnotationStore(lake)
    for episode in episodes:
        store.write(_annotation(episode, tokens="GRASP_LOSS"))
    return lake


def _none() -> Any:
    from robosearch.schemas.episode import FailureMode

    return FailureMode.none


def _queries(path: Path, tag: str, pairs: int) -> str:
    items = [
        {
            "id": f"{p.value}-{lang}-{i:02d}",
            "lang": lang,
            "profile": p.value,
            "text": f"{tag} {p.value} {lang} {i}" + (" の依頼" if lang == "ja" else ""),
        }
        for p in RankingProfile
        for i in range(pairs)
        for lang in ("en", "ja")
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"queries": items}), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_profile_without_any_query_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _lake(tmp_path, n=_FOUR_HUNDRED)  # no anomaly token anywhere
    settings = Settings(data_dir=tmp_path / "data")
    path = tmp_path / "gate_data.yaml"
    cfg = _config(CORPUS, queries=50, required=50)
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    assert main(["tier1", "--config", str(path)], settings=settings) == 1
    err = capsys.readouterr().err
    assert ANOMALY.value in err and "0 queries" in err and str(tmp_path) not in err


# ---------------------------------------------------------------------------------- CLI
def test_the_command_reports_a_refusal_without_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    # the repository config on an empty data directory: the gate corpus is not built
    assert main(["tier1"], settings=settings) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "bench-gate" in err and str(tmp_path) not in err
    assert not (settings.labels_dir / "tier1").exists()
    with pytest.raises(SystemExit) as info:
        main(["register"], settings=settings)
    assert info.value.code == 2


def test_the_command_builds_and_prints_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _anomalous_lake(tmp_path, n=_FOUR_HUNDRED)
    settings = Settings(data_dir=tmp_path / "data")
    cfg: GateDataConfig = _config(CORPUS, queries=50, required=50)
    path = tmp_path / "gate_data.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    code = main(["tier1", "--config", str(path), "--json"], settings=settings)
    out = json.loads(capsys.readouterr().out)
    assert out["pool_scope"] == "corpus" and out["n_episodes"] == 400 and out["created"]
    assert code == (0 if out["ok"] else 1)
    assert (settings.data_dir / out["location"] / "manifest.json").is_file()
