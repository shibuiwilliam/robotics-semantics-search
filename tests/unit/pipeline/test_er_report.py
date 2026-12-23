"""ER-Sim-Bench report (ADR-0023 D-5, D-7; G7-3, G7-4): digest, offline rerun, refusals, hygiene."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from robosearch.pipeline._er import ConfigMismatchError, GroundTruthReader, GtUnavailableError
from robosearch.pipeline._er import report as report_mod
from robosearch.pipeline._er.report import (
    REPORT_SCHEMA,
    BenchReport,
    ReportError,
    build_report,
    generate_report,
    lake_truth_factory,
    read_report_digest,
    report_directory,
    write_report,
)
from robosearch.pipeline._er.scoring import (
    BENCH_CAPABILITIES,
    MeasuredCapability,
    MeasuredCell,
    MixedPartitionError,
    Summary,
    build_trust_policy,
    load_scoring_config,
    score_records,
    summarise,
)
from robosearch.schemas.er import ERRecord, TrustPolicy, canonical_json_bytes
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.er_store import ERStoreError, er_digest, write_er_record
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import local_store_path
from tests.unit.pipeline.test_er_scoring import (
    World,
    build_records,
    oracle_reasoner,
    partition,
)

pytestmark = pytest.mark.unit

N_EPISODES = 25


@pytest.fixture(scope="module")
def world() -> World:
    return World(N_EPISODES, n_counterfactual=20)


@pytest.fixture
def lake(tmp_path: Path) -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path / "lake"))


@pytest.fixture(scope="module")
def records(world: World) -> list[ERRecord]:
    return build_records(world, oracle_reasoner(world))


def _fill(lake: LakePaths, recs: list[ERRecord]) -> dict[str, str]:
    """Write ``recs`` to the lake; return the sha256 of every record file."""
    out: dict[str, str] = {}
    for r in recs:
        write_er_record(lake, r)
        path = local_store_path(lake.er_record(r.episode_id, r.partition.partition_id))
        assert path is not None
        out[r.episode_id] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _generate(world: World, lake: LakePaths, pid: str, **kw: Any) -> BenchReport:
    return generate_report(
        lake,
        pid,
        truth_factory=world.factory,
        strata=world.strata,
        cf_truth=world.cf,
        **kw,
    )


# ==================================================================== (c) offline and identical
def test_report_regenerates_byte_identically_with_the_api_disabled(
    world: World,
    records: list[ERRecord],
    lake: LakePaths,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = records[0].partition.partition_id
    before = _fill(lake, records)

    def no_network(*_a: object, **_k: object) -> None:
        raise AssertionError("the report touched the network")

    def no_provider(*_a: object, **_k: object) -> None:
        raise AssertionError("the report constructed a provider")

    monkeypatch.delenv("ROBOSEARCH_ALLOW_API", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr("robosearch.providers.factory.build_provider", no_provider)
    monkeypatch.setattr("robosearch.providers.factory.build_providers", no_provider)

    first = _generate(world, lake, pid)
    second = _generate(world, lake, pid)
    assert first.digest == second.digest == hashlib.sha256(first.json_bytes).hexdigest()
    assert first.json_bytes == second.json_bytes and first.markdown == second.markdown
    assert "google.genai" not in sys.modules

    directory = report_directory(tmp_path / "reports", pid)
    assert directory.parts[-3:] == ("p7", "er-bench", pid)
    json_path, md_path = write_report(first, directory)
    written = json_path.read_bytes()
    assert hashlib.sha256(written).hexdigest() == first.digest == read_report_digest(directory)
    # a rewrite of the identical report is byte-identical; a different digest is refused
    write_report(second, directory)
    assert (
        json_path.read_bytes() == written and md_path.read_text(encoding="utf-8") == first.markdown
    )
    assert sorted(p.name for p in directory.iterdir()) == ["report.json", "report.md"]
    other = build_report(
        score_records(records[:10], world.factory, strata=world.strata, cf_truth=world.cf)
    )
    assert other.digest != first.digest
    with pytest.raises(ReportError, match="another digest"):
        write_report(other, directory)
    assert json_path.read_bytes() == written  # the refusal left the report untouched

    # reading the records never changed them (G7-3: the record files are inputs only)
    assert _fill_digest(lake, records) == before


def _fill_digest(lake: LakePaths, recs: list[ERRecord]) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in recs:
        path = local_store_path(lake.er_record(r.episode_id, r.partition.partition_id))
        assert path is not None
        out[r.episode_id] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


# ================================================================================ the content
def test_report_content_cells_and_canonical_bytes(
    world: World, records: list[ERRecord], lake: LakePaths, tmp_path: Path
) -> None:
    pid = records[0].partition.partition_id
    _fill(lake, records)
    rep = _generate(world, lake, pid)
    data = rep.data
    assert data["schema"] == REPORT_SCHEMA and data["partition"]["partition_id"] == pid
    assert data["inputs"]["episodes"] == N_EPISODES
    assert data["inputs"]["records_digest"] == er_digest(records)
    # canonical bytes: sorted keys, compact, one newline, parses back to the same data
    assert rep.json_bytes == canonical_json_bytes(json.loads(rep.json_bytes)) + b"\n"
    assert rep.json_bytes.endswith(b"\n") and not rep.json_bytes.endswith(b"\n\n")
    # no timestamps, no absolute paths, no secrets, no URIs
    text = rep.json_bytes.decode("utf-8")
    assert re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", text) is None
    assert str(tmp_path) not in text and "file://" not in text and "/Users/" not in text
    assert rep.markdown.isascii() and rep.digest in rep.markdown
    # G7-4: every capability of D-9 (media rows excluded) and every stratum present has a cell
    caps = data["capabilities"]
    assert set(BENCH_CAPABILITIES) <= set(caps) and "moment_mp4" in caps
    present = {
        (c["dimension"], c["value"]) for c in caps["point_named"]["metrics"]["primary"]["strata"]
    }
    assert {d for d, _ in present} == {
        "scenario",
        "shape",
        "material",
        "controller_style",
        "robot",
        "lighting_preset",
        "outcome",
    }
    for name in BENCH_CAPABILITIES:
        cells = caps[name]["metrics"]["primary"]["strata"]
        pairs = {(c["dimension"], c["value"]) for c in cells}
        assert present <= pairs
        assert all("insufficient" in c and "n_units" in c for c in cells)
        assert data["trust"]["capabilities"][name]["default"]["tier"] in {
            "hard_filter",
            "pseudo_label",
            "soft_boost",
            "audit_only",
            "none",
        }
    # the trust block states how far a stratum could ever reach (ADR F10)
    stack = next(
        s
        for s in data["trust"]["capabilities"]["point_named"]["strata"]
        if s["dimension"] == "outcome" and s["value"] == "success"
    )
    assert stack["n"] == 5 and stack["max_lower_bound"] == pytest.approx(0.565, abs=1e-3)
    assert stack["tier"] == "audit_only" and stack["reason"] == "insufficient_n"
    assert data["trust"]["policy_conflicts"] is None
    # only the records of the named partition were read, the episodes are the sample's
    sub = _generate(world, lake, pid, episode_ids=[records[0].episode_id, records[1].episode_id])
    assert sub.data["inputs"]["episodes"] == 2 and sub.digest != rep.digest
    # markdown: one section per capability and the strata table
    for name in (*BENCH_CAPABILITIES, "moment_mp4"):
        assert f"### {name}" in rep.markdown
    assert "Primary metric by stratum" in rep.markdown and "Confusion matrix" in rep.markdown
    assert "insufficient (n_below_min)" in rep.markdown
    assert "## Diagnostics" in rep.markdown and "| cuts | ambiguous |" in rep.markdown
    assert (
        data["data_quality"]["outcome_binary_diagnostic"]["failed_episodes_goal_true_at_end"] == 20
    )


# ============================================================================ (d) no mixtures
def test_report_refuses_mixed_partitions(
    world: World, records: list[ERRecord], lake: LakePaths
) -> None:
    pid_a = records[0].partition.partition_id
    eps = [r.episode_id for r in records]
    other = build_records(world, oracle_reasoner(world), partition("erb-v2"), episodes=eps[:3])
    pid_b = other[0].partition.partition_id
    _fill(lake, records)
    _fill(lake, other)
    # partitions side by side in one lake are fine; each report reads exactly one
    only_a = _generate(world, lake, pid_a)
    only_b = _generate(world, lake, pid_b)
    assert (only_a.data["inputs"]["episodes"], only_b.data["inputs"]["episodes"]) == (N_EPISODES, 3)
    assert only_a.data["partition"]["prompt_version"] == "erb-v1"
    assert only_b.data["partition"]["prompt_version"] == "erb-v2"
    # the builder refuses a mixture handed to it directly, naming both partitions
    with pytest.raises(MixedPartitionError, match="mixed partitions") as err:
        build_report(score_records([*records[:2], *other[:1]], world.factory))
    assert pid_a in str(err.value) and pid_b in str(err.value)
    # a record of partition B stored under the file name of partition A is refused by the reader
    src = local_store_path(lake.er_record(other[0].episode_id, pid_b))
    dst = local_store_path(lake.er_record(other[0].episode_id, pid_a))
    assert src is not None and dst is not None
    dst.write_bytes(src.read_bytes())
    with pytest.raises(ERStoreError, match="never mix"):
        _generate(world, lake, pid_a)


def test_report_without_records_is_an_error(world: World, lake: LakePaths) -> None:
    with pytest.raises(ReportError, match="no ER records"):
        _generate(world, lake, partition().partition_id)
    with pytest.raises(ValueError):
        _generate(world, lake, "not-a-partition")
    with pytest.raises(ValueError):
        report_directory(Path("x"), "../escape")


# ======================================================================= hygiene, NaN, warnings
@pytest.mark.parametrize(
    "bad",
    [
        "/etc/passwd",
        "~/data",
        "C:\\data\\x",
        "file:///tmp/x",
        "sk-abcdefgh12345",
        "AIza" + "x" * 30,
    ],
)
def test_paths_and_secrets_never_reach_the_report(
    world: World, records: list[ERRecord], bad: str
) -> None:
    ep = records[0].episode_id
    strata: Mapping[str, Mapping[str, str]] = {**world.strata, ep: {"material": bad}}
    with pytest.raises(ReportError, match="absolute path, a URI or a secret"):
        build_report(score_records(records[:3], world.factory, strata=strata, cf_truth=world.cf))


def test_a_non_finite_number_is_an_error_never_a_silent_null(
    world: World, records: list[ERRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = summarise

    def poisoned(*args: Any, **kwargs: Any) -> Summary:
        out = real(*args, **kwargs)
        out.capabilities["count"]["metrics"]["primary"]["overall"]["rate"] = float("nan")
        return out

    monkeypatch.setattr(report_mod, "summarise", poisoned)
    with pytest.raises(ReportError, match="non-finite"):
        build_report(score_records(records[:3], world.factory, strata=world.strata))


# ===================================================== sample versus scored episodes (P7-A2f)
def _cf_cells(rep: BenchReport) -> list[tuple[str, str, int]]:
    cells = rep.data["capabilities"]["counterfactual"]["metrics"]["primary"]["strata"]
    return [(c["dimension"], c["value"], c["n_units"]) for c in cells]


def test_counterfactual_hosts_outside_the_sample_get_catalog_strata(
    world: World, records: list[ERRecord], lake: LakePaths
) -> None:
    """The first 5 episodes host counterfactual pairs but are not in the sample: their strata come
    from the catalog reader, so every scored episode has every dimension and the cf cells match a
    report built with the complete strata; the report states sample size and scored count."""
    pid = records[0].partition.partition_id
    _fill(lake, records)
    ids = [r.episode_id for r in records]
    sample, hosts = ids[5:], ids[:5]
    sample_strata = {e: world.strata[e] for e in sample}
    asked: list[list[str]] = []

    def reader(episode_ids: Sequence[str]) -> Mapping[str, Mapping[str, str]]:
        asked.append(list(episode_ids))
        return {e: world.strata[e] for e in episode_ids}

    full = _generate(world, lake, pid)
    part = generate_report(
        lake,
        pid,
        truth_factory=world.factory,
        strata=sample_strata,
        strata_reader=reader,
        sample_ids=sample,
        cf_truth=world.cf,
    )
    assert asked == [sorted(hosts)]  # only the episodes outside the given strata are read
    inputs = part.data["inputs"]
    assert inputs["sample_size"] == len(sample) == 20
    assert inputs["episodes_scored"] == N_EPISODES == 25
    assert (
        inputs["episodes_scored_in_sample"] == 20 and inputs["episodes_scored_outside_sample"] == 5
    )
    assert inputs["episodes_missing_strata"] == []
    assert any(f"{len(hosts)} counterfactual hosts" in line for line in part.markdown.splitlines())
    assert _cf_cells(part) == _cf_cells(full)
    assert {d for d, _, _ in _cf_cells(part)} >= {"material", "controller_style", "lighting_preset"}
    assert part.digest != full.digest  # the sample fields are new inputs, nothing else differs
    assert part.data["capabilities"] == full.data["capabilities"]
    assert part.data["trust"] == full.data["trust"]


def test_records_of_other_episodes_in_the_partition_never_enter_the_report(
    world: World, records: list[ERRecord], lake: LakePaths, tmp_path: Path
) -> None:
    """The annotation audit stores records of suspicion-selected episodes in the bench partition
    (ADR-0023 D-10). With a sample, the report scores the sample plus the counterfactual hosts of
    ``cf_truth`` only, so those extra episodes leave every byte of the report unchanged."""
    pid = records[0].partition.partition_id
    ids = [r.episode_id for r in records]
    hosts, sample, audit_only = ids[:5], ids[5:20], ids[20:]  # cf covers the first 20
    assert {e for e, _ in world.cf} == set(hosts) | set(sample[:15])
    by_id = {r.episode_id: r for r in records}
    _fill(lake, [by_id[e] for e in (*hosts, *sample)])
    other = LakePaths(root=uri_from_local_path(tmp_path / "lake_with_audit"))
    _fill(other, records)

    def build(root: LakePaths) -> BenchReport:
        return generate_report(
            root,
            pid,
            truth_factory=world.factory,
            strata=world.strata,
            sample_ids=iter(sample),  # a one-shot iterable must still reach the scorer
            cf_truth=world.cf,
        )

    clean, with_audit = build(lake), build(other)
    assert with_audit.json_bytes == clean.json_bytes and with_audit.digest == clean.digest
    inputs = with_audit.data["inputs"]
    assert inputs["episodes_scored"] == len(hosts) + len(sample) == 20
    assert inputs["sample_size"] == len(sample) and inputs["episodes_scored_outside_sample"] == 5
    # without a sample nothing can be told apart: every record of the partition is scored
    everything = generate_report(
        other, pid, truth_factory=world.factory, strata=world.strata, cf_truth=world.cf
    )
    assert everything.data["inputs"]["episodes_scored"] == N_EPISODES
    assert audit_only and set(audit_only).isdisjoint({e for e, _ in world.cf})


def test_hosts_without_catalog_strata_are_listed_and_warned(
    world: World, records: list[ERRecord], lake: LakePaths
) -> None:
    pid = records[0].partition.partition_id
    _fill(lake, records)
    ids = [r.episode_id for r in records]
    rep = generate_report(
        lake,
        pid,
        truth_factory=world.factory,
        strata={e: world.strata[e] for e in ids[5:]},
        sample_ids=ids[5:],
        cf_truth=world.cf,
    )
    missing = rep.data["inputs"]["episodes_missing_strata"]
    assert [m["episode_id"] for m in missing] == sorted(ids[:5])
    assert missing[0]["missing"] == ["material", "controller_style", "lighting_preset"]
    assert any("lack a stratum dimension" in w for w in rep.data["warnings"])


def test_a_report_without_a_sample_states_no_sample_size(
    world: World, records: list[ERRecord]
) -> None:
    rep = build_report(
        score_records(records, world.factory, strata=world.strata, cf_truth=world.cf)
    )
    inputs = rep.data["inputs"]
    assert inputs["sample_size"] is None and inputs["episodes_scored"] == N_EPISODES
    assert inputs["episodes_scored_outside_sample"] is None
    assert not any("counterfactual hosts" in line for line in rep.markdown.splitlines())


def test_warnings_for_versions_failures_and_missing_ground_truth(
    world: World, records: list[ERRecord]
) -> None:
    first = records[0]
    items = list(first.items)
    items[0] = items[0].model_copy(update={"served_model_version": "mock-001"})
    items[1] = items[1].model_copy(update={"served_model_version": "mock-002"})
    mixed_versions = [
        ERRecord(episode_id=first.episode_id, partition=first.partition, items=tuple(items)),
        *records[1:4],
    ]
    rep = build_report(score_records(mixed_versions, world.factory, strata=world.strata))
    assert any("more than one served_model_version" in w for w in rep.data["warnings"])
    assert rep.data["inputs"]["served_model_versions"] == ["mock-001", "mock-002"]

    def unavailable(episode_id: str) -> GroundTruthReader:
        if episode_id == records[1].episode_id:
            raise GtUnavailableError("no_rendered_camera", episode_id)
        return world.make_reader(episode_id)

    rep2 = build_report(score_records(records[:4], unavailable, strata=world.strata))
    assert rep2.data["inputs"]["episodes_excluded"] == [
        {"episode_id": records[1].episode_id, "reason": "no_rendered_camera"}
    ]
    assert rep2.data["inputs"]["episodes_scored"] == 3
    assert any("excluded: no ground truth" in w for w in rep2.data["warnings"])
    assert rep2.data["warnings"] == sorted(rep2.data["warnings"])

    def mismatch(episode_id: str) -> GroundTruthReader:
        raise ConfigMismatchError("controller_configs_sha256 differs")

    # the simulator used other goal files: no report is better than a report against the wrong goal
    with pytest.raises(ConfigMismatchError):
        build_report(score_records(records[:2], mismatch))


# ================================================================================= trust block
def test_trust_policy_conflicts_are_listed_in_the_report(
    world: World, records: list[ERRecord]
) -> None:
    cfg = load_scoring_config()
    score_set = score_records(records, world.factory, strata=world.strata, cf_truth=world.cf)
    summary = summarise(score_set, cfg, world.cfg)
    pid = score_set.partition.partition_id
    honest = build_trust_policy(summary.measured, partitions=[pid], model="mock-er")
    assert build_report(score_set, trust_policy=honest).data["trust"]["policy_conflicts"] == []
    big = {
        k: MeasuredCapability(v.capability, v.metric, MeasuredCell(200, 200), ())
        for k, v in summary.measured.items()
    }
    greedy = build_trust_policy(big, partitions=[pid], model="mock-er")
    rep = build_report(score_set, trust_policy=greedy)
    conflicts = rep.data["trust"]["policy_conflicts"]
    assert conflicts and {c["reason"] for c in conflicts} == {"default_not_supported"}
    assert all(c["granted"] == "hard_filter" for c in conflicts)
    assert "Policy conflicts" in rep.markdown
    closed = build_report(score_set, trust_policy=TrustPolicy.fail_closed())
    assert closed.data["trust"]["policy_conflicts"] == []
    # the policy thresholds drive the tiers of the report
    assert closed.data["trust"]["thresholds"]["min_n"] == 20


# ================================================================================== truth factory
def test_lake_truth_factory_opens_the_episode_read_only(
    monkeypatch: pytest.MonkeyPatch, lake: LakePaths, world: World
) -> None:
    seen: list[tuple[object, str, object]] = []

    def fake_open(
        cls: type[GroundTruthReader], root: object, episode_id: str, **kwargs: Any
    ) -> GroundTruthReader:
        seen.append((root, episode_id, kwargs.get("config")))
        return world.make_reader(episode_id)

    monkeypatch.setattr(GroundTruthReader, "open", classmethod(fake_open))
    factory: Callable[[str], GroundTruthReader] = lake_truth_factory(lake, world.cfg)
    ep = next(iter(world.specs))
    reader = factory(ep)
    assert reader.episode_id == ep and seen == [(lake, ep, world.cfg)]
    # the report module itself never writes into the lake: it has no write call on a lake path
    assert "write_er_record" not in Path(report_mod.__file__).read_text(encoding="utf-8")
