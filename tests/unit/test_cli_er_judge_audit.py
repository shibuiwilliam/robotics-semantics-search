# ruff: noqa: F811
"""``robosearch er judge``, ``er audit`` and ``er batch collect`` for them (ADR-0023 D-8, D-10).

Task P7-B5.

Hermetic like ``test_cli_er.py``: the segments, the frames and the labels are the fakes of
``tests/unit/ltr/test_er_judge.py`` and ``tests/unit/pipeline/test_er_audit.py`` (``FakeMedia``,
``_World``), the paid providers are the ER mocks wearing the identity of ``GeminiRobotics``, the
batch runner is scripted, and the price table is a file under ``tmp_path``. No network, no key, no
model. The refusal tests assert that NO reasoner, batch runner call or guard call happened.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from robosearch import cli_er
from robosearch.ltr._labels.er_judge import (
    ERJudgePair,
    load_er_qrels_view,
    prepare_er_input,
    read_skipped,
)
from robosearch.ltr._labels.judge_cache import JudgeIdentity, Tier2Qrels
from robosearch.pipeline.er_audit import audit_partition, load_audit_config, pending_episodes
from robosearch.providers.api_guard import ApiGuard
from robosearch.providers.base import ProviderInfo
from robosearch.providers.mock_er import MockEmbodiedReasoner, MockERJudge
from robosearch.schemas import SegmentDocument
from robosearch.schemas.feature_log import query_hash_of
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Tier, clear_settings_cache, get_settings
from robosearch.storage.lake_paths import LakePaths
from tests.unit.ltr.test_er_judge import FakeMedia
from tests.unit.pipeline.test_er_audit import (
    _cases,  # pyright: ignore[reportPrivateUsage]
    _World,  # pyright: ignore[reportPrivateUsage]
    ulid,
)
from tests.unit.pipeline.test_er_bench import GPT
from tests.unit.test_cli_er import (
    Calls,
    FakeBatchClient,
    FakeRunner,
    Ledger,
    api_row,
    calls,  # noqa: F401  (the fixture)  # pyright: ignore[reportUnusedImport]
    const,
    dump,
    enable_rows,
    er,
    last_line,
    use_runner,
    write_manifest,
    write_prices,
)

pytestmark = pytest.mark.unit

DATA = "ROBOSEARCH_DATA_DIR"


def cheap(tmp_path: Path) -> Path:
    """A price file whose estimates stay far below $1."""
    return write_prices(tmp_path, input_usd=0.0001, output_usd=0.0001)


def dear(tmp_path: Path) -> Path:
    """A price file whose estimates are above $1 (the user must approve them)."""
    return write_prices(tmp_path, input_usd=1000.0, output_usd=5000.0)


def data_dir() -> Path:
    return Path(os.environ[DATA])


# ================================================================================ the judge world
class ApiLikeJudge(MockERJudge):
    """The ER mock judge wearing the identity of the paid provider (partition of the real run)."""

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="gemini_api", model=GPT, revision=None, tier=Tier.API, task="er_judge"
        )


class JudgeWorld:
    """Query files, pools and segment seams of one test (a ``visual-v1``-shaped set)."""

    def __init__(self, segments: list[SegmentDocument]) -> None:
        self.by_id = {s.segment_id: s for s in segments}
        rendered = [s for s in segments if s.uris.video_third_person_uri is not None]
        self.rendered = rendered[:4]
        self.unrendered = [s for s in segments if s.uris.video_third_person_uri is None]
        self.queries = {
            "v1-en-001": "the arm lifts the cylinder and it slips from the grip",
            "v1-en-002": "a box is placed gently into the bin",
            "v1-ja-001": "金属の円柱が滑り落ちる",
        }
        self.ghost = "01JZZZZZZZZZZZZZZZZZZZZZZZ:event_phase:0000"  # in no annotation record

    def pool_rows(self) -> list[dict[str, Any]]:
        sources = ["rrf_video", "rrf_video", "rrf_no_video", "hard_negative"]
        rows: list[dict[str, Any]] = []
        for qid in self.queries:
            for seg, source in zip(self.rendered, sources, strict=True):
                rows.append({"query_id": qid, "segment_id": seg.segment_id, "source": source})
            rows.append(
                {
                    "query_id": qid,
                    "segment_id": self.unrendered[0].segment_id,
                    "source": "hard_negative",
                }
            )
            rows.append({"query_id": qid, "segment_id": self.ghost, "source": "rrf_video"})
        rows.append({"query_id": "v1-zzz-999", "segment_id": self.rendered[0].segment_id,
                     "source": "rrf_video"})  # fmt: skip
        return rows

    def write_visual_set(self) -> Path:
        root = data_dir() / "reports" / "p7" / "queries" / "visual-v1"
        root.mkdir(parents=True)
        (root / "queries.jsonl").write_text(
            "\n".join(
                json.dumps({"id": q, "language": "en", "text": t, "intended_gates": {}})
                for q, t in self.queries.items()
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "pools.jsonl").write_text(
            "\n".join(json.dumps(r) for r in self.pool_rows()) + "\n", encoding="utf-8"
        )
        return root

    def write_overlap_sets(self, view: str = "v3") -> dict[tuple[str, str], int]:
        """A 7B-style qrels view and its query set ``v1`` (ids and texts; hashes in the qrels)."""
        labels = data_dir() / "labels" / "tier2"
        (labels / "queries" / "v1").mkdir(parents=True)
        (labels / "queries" / "v1" / "queries.yaml").write_text(
            dump(
                {"version": 1, "queries": [{"id": q, "text": t} for q, t in self.queries.items()]}
            ),
            encoding="utf-8",
        )
        grades: dict[tuple[str, str], int] = {}
        for i, text in enumerate(self.queries.values()):
            for j, seg in enumerate([*self.rendered, self.unrendered[0]]):
                grades[(query_hash_of(text), seg.segment_id)] = (i + j) % 5
        grades[("f" * 64, self.rendered[0].segment_id)] = 3  # a query hash of no set
        identity = JudgeIdentity(
            provider="mlx_local",
            model="mlx-community/Qwen2.5-7B-Instruct-4bit",
            revision="c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed",
            prompt_version="tier2-judge-v2s",
            options_hash="aff82cd2",
        )
        qrels = Tier2Qrels(
            identity=identity,
            grades=grades,
            strata={k: "top" for k in grades},
            failed=frozenset(),
        )
        qrels.write(labels / "qrels" / view / "qrels.jsonl")
        return grades


@pytest.fixture
def jw(fixture_segments: list[SegmentDocument], monkeypatch: pytest.MonkeyPatch) -> JudgeWorld:
    """The judge seams pointed at the fixture segments and a fake frame source (no lake)."""
    world = JudgeWorld(fixture_segments)
    media = FakeMedia()
    monkeypatch.setattr(cli_er, "_segment_lookup", const(world.by_id.get))
    monkeypatch.setattr(cli_er, "_make_media", const(media))
    monkeypatch.setattr(cli_er, "_event_times", const(()))
    world.write_visual_set()
    return world


def judge(*extra: str, variant: str = "er-v", queries: str = "visual-v1") -> Any:
    return er("judge", "run", "--variant", variant, "--queries", queries, *extra)


def mock_judge(*extra: str, **kw: str) -> Any:
    return judge("--mock", *extra, **kw)


# ================================================================================== judge --mock
def test_mock_judge_grades_rendered_pairs_and_never_unrendered_ones(jw: JudgeWorld) -> None:
    result = mock_judge()
    assert result.exit_code == 0, result.output
    partition = last_line(result, "partition:")
    pdir = data_dir() / "labels" / "tier2" / partition
    assert partition.startswith("mock__mock__er-v-v1__") and (pdir / "judgments.jsonl").is_file()
    rows = [json.loads(x) for x in (pdir / "judgments.jsonl").read_text().splitlines()]
    graded = {(r["query_hash"], r["segment_id"]) for r in rows if r["status"] == "ok"}
    n_rendered_pairs = len(jw.queries) * len(jw.rendered)
    assert 0 < len(graded) <= n_rendered_pairs
    unrendered = {s.segment_id for s in jw.unrendered}
    assert not {seg for _, seg in graded} & unrendered  # never graded from text
    skipped = read_skipped(pdir)
    assert {r.reason for r in skipped} >= {"not_rendered"}
    assert sum(r.reason == "not_rendered" for r in skipped) == len(jw.queries)
    assert {r.segment_id for r in skipped if r.reason == "not_rendered"} == {
        jw.unrendered[0].segment_id
    }
    assert "segment_not_in_lake" in result.output and "unknown_query" in result.output
    assert "no key, no ledger, no network" in result.output
    assert not (data_dir() / ".cache" / "api_ledger.jsonl").exists()


def test_mock_judge_run_is_resumable_and_the_report_digest_is_stable(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = mock_judge()
    partition = last_line(first, "partition:")
    digest = last_line(first, "qrels digest:")
    manifest_sha = last_line(first, "manifest sha256:")
    again = mock_judge()
    assert again.exit_code == 0 and "judged 0, failed 0, calls 0" in again.output
    assert last_line(again, "qrels digest:") == digest  # nothing was asked twice
    report = er("judge", "report", "--partition", partition)
    assert report.exit_code == 0, report.output
    assert last_line(report, "qrels digest:") == digest
    as_json = json.loads(er("judge", "report", "--partition", partition, "--json").output)
    assert as_json["qrels_digest"] == digest and as_json["graded"] > 0
    assert sum(as_json["grades"].values()) == as_json["graded"]
    # a second data directory (another machine, another day) gives the same digest and manifest
    other = tmp_path / "other-data"
    monkeypatch.setenv(DATA, str(other))
    clear_settings_cache()
    jw.write_visual_set()
    rerun = mock_judge()
    assert last_line(rerun, "qrels digest:") == digest
    assert last_line(rerun, "manifest sha256:") == manifest_sha
    assert last_line(rerun, "partition:") == partition


def test_mock_judge_variants_are_their_own_partitions(jw: JudgeWorld) -> None:
    v = last_line(mock_judge(), "partition:")
    vf = mock_judge(variant="er-vf")
    assert vf.exit_code == 0, vf.output
    assert "er-vf-v2" in last_line(vf, "partition:") and v != last_line(vf, "partition:")
    pdir = data_dir() / "labels" / "tier2"
    assert {p.name for p in pdir.iterdir() if p.is_dir()} == {v, last_line(vf, "partition:")}


def test_mock_judge_dry_run_writes_nothing(jw: JudgeWorld) -> None:
    result = mock_judge("--dry-run")
    assert result.exit_code == 0, result.output
    assert "ER judge:" in result.output and "dry run: no request was sent" in result.output
    assert not (data_dir() / "labels").exists()


def test_judge_sample_is_seeded_stratified_and_rendered_only(jw: JudgeWorld) -> None:
    a = mock_judge("--sample", "6")
    assert a.exit_code == 0, a.output
    partition = last_line(a, "partition:")
    pdir = data_dir() / "labels" / "tier2" / partition
    rows = [json.loads(x) for x in (pdir / "judgments.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and {r["segment_id"] for r in rows} <= {s.segment_id for s in jw.rendered}
    strata = sorted(r["stratum"] for r in rows)
    assert (
        strata == ["hard_negative"] * 2 + ["rrf_no_video"] + ["rrf_video"] * 3
    )  # largest remainder
    assert not read_skipped(pdir)  # unrendered candidates are not in a rendered sample
    # the unrendered pairs are dropped before the draw: the note counts them (not_rendered)
    assert f"'not_rendered': {len(jw.queries)}" in a.output
    again = mock_judge("--sample", "6")
    assert "judged 0" in again.output  # the same seeded draw: the same pairs, all cached
    wider = mock_judge("--sample", "100")  # more than there are: every rendered pair
    assert (
        wider.exit_code == 0 and "pairs visual-v1, sample 100: 12 candidate pair(s)" in wider.output
    )


def test_judge_overlap_pairs_come_from_the_tier2_qrels_view(jw: JudgeWorld) -> None:
    grades = jw.write_overlap_sets()
    result = mock_judge("--pairs", "overlap", queries="v1")
    assert result.exit_code == 0, result.output
    partition = last_line(result, "partition:")
    pdir = data_dir() / "labels" / "tier2" / partition
    rows = [json.loads(x) for x in (pdir / "judgments.jsonl").read_text().splitlines()]
    assert {r["stratum"] for r in rows} <= {
        f"g{g}" for g in range(5)
    }  # the 7B grade is the stratum
    known = {k for k in grades if k[0] != "f" * 64}
    assert {(r["query_hash"], r["segment_id"]) for r in rows} <= known
    assert "unknown_query" in result.output  # the hash of no query of the set is left out
    other_view = mock_judge("--pairs", "overlap", "--overlap-view", "v9", queries="v1")
    assert other_view.exit_code == 1 and "no Tier 2 qrels view 'v9'" in other_view.output


def test_judge_pairs_default_to_visual_when_the_set_has_pools(jw: JudgeWorld) -> None:
    assert "pairs visual-v1" in mock_judge("--dry-run").output
    jw.write_overlap_sets()
    assert "pairs overlap" in mock_judge("--dry-run", queries="v1").output


def test_judge_report_writes_a_read_only_qrels_view_once(jw: JudgeWorld) -> None:
    partition = last_line(mock_judge(), "partition:")
    done = er("judge", "report", "--partition", partition, "--view", "er-v-visual-v1-12")
    assert done.exit_code == 0, done.output
    view_dir = data_dir() / "labels" / "tier2" / "qrels" / "er-v-visual-v1-12"
    loaded = load_er_qrels_view(view_dir)
    assert loaded.manifest["partition_id"] == partition and loaded.qrels.n_graded > 0
    again = er("judge", "report", "--partition", partition, "--view", "er-v-visual-v1-12")
    assert again.exit_code == 1 and "exists" in again.output  # a view is never rewritten
    wrong = er("judge", "report", "--partition", partition, "--view", "er-vf-visual-v1-12")
    assert wrong.exit_code == 1 and "variant" in wrong.output
    assert not (data_dir() / "labels" / "tier2" / "qrels" / "v3").exists()  # the 7B views untouched


def test_judge_report_errors(jw: JudgeWorld) -> None:
    assert er("judge", "report").exit_code == 2
    missing = er("judge", "report", "--partition", "nope")
    assert missing.exit_code == 1 and "no manifest.json" in missing.output
    assert er("judge", "report", "--partition", "bad name!").exit_code == 2


@pytest.mark.parametrize(
    "argv, code",
    [
        (["--mock", "--batch"], 2),
        (["--mock", "--max-usd", "0"], 2),
        (["--mock", "--max-usd", "-1"], 2),
        (["--mock", "--max-usd", "nan"], 2),  # nan <= 0 is False: it used to never cap
        (["--mock", "--max-usd", "inf"], 2),
        (["--mock", "--max-polls", "3"], 2),
        (["--mock", "--sample", "0"], 2),
        (["--mock", "--pairs", "nonsense"], 2),
        (["--mock", "--run-id", "x", "--queries", "no such set!"], 2),
        (["--mock", "--queries", "unknown-set"], 1),
    ],
)
def test_judge_run_usage_and_input_errors(jw: JudgeWorld, argv: list[str], code: int) -> None:
    base = ["judge", "run", "--variant", "er-v", "--queries", "visual-v1"]
    if "--queries" in argv:
        base = ["judge", "run", "--variant", "er-v"]
    assert er(*base, *argv).exit_code == code
    assert er("judge", "run", "--queries", "visual-v1", "--mock").exit_code == 2  # --variant
    assert er("judge", "run", "--variant", "er-v", "--mock").exit_code == 2  # --queries
    assert er("judge", "run", "--variant", "er-vf-v1", "--queries", "visual-v1").exit_code == 2


# ================================================================================== judge, paid
def enable_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: Any) -> None:
    enable_rows(tmp_path, monkeypatch, {"er_judge": {**api_row(), **extra}})


def paid(*extra: str, prices: Path, variant: str = "er-v") -> Any:
    return judge("--allow-api", "--prices", str(prices), *extra, variant=variant)


def test_a_paid_judge_run_is_refused_without_allow_api(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_judge(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    for extra in ([], ["--batch"], ["--dry-run"]):
        result = judge("--prices", str(prices), *extra)
        assert result.exit_code == 5 == cli_er.EXIT_REFUSED, result.output
        assert "refused" in result.output and "api" in result.output.lower()
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "labels").exists() and not (data_dir() / "runs").exists()


def test_a_paid_judge_run_without_the_row_or_with_a_mock_row_is_refused(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    prices = cheap(tmp_path)
    enable_rows(tmp_path, monkeypatch, {}, drop=("er_judge",), name="no-judge.yaml")
    result = paid(prices=prices)
    assert result.exit_code == 5
    assert "er_judge row is not enabled in configs/providers.yaml (P7-03c)" in result.output
    assert "ROBOSEARCH_ALLOW_API" not in os.environ  # --allow-api was scoped to the command
    enable_rows(tmp_path, monkeypatch, {"er_judge": {"tier": "mock", "provider": "mock"}})
    mock_row = paid(prices=prices)
    assert mock_row.exit_code == 5 and "needs tier api" in mock_row.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_a_paid_judge_run_without_a_price_entry_exits_3_after_the_dry_run(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_judge(tmp_path, monkeypatch)
    result = paid(prices=write_prices(tmp_path, input_usd=None))
    assert result.exit_code == 3 == cli_er.EXIT_NO_PRICE, result.output
    assert "ER judge:" in result.output and "NO PRICE ENTRY" in result.output  # dry run came first
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "labels").exists()


def test_the_judge_dry_run_prints_the_estimate_and_the_confirm_value(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_judge(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    result = paid("--dry-run", prices=prices)
    assert result.exit_code == 0, result.output
    assert "estimated cost $" in result.output and "calls needed" in result.output
    assert f"prices sha256 {hashlib.sha256(prices.read_bytes()).hexdigest()[:8]}" in result.output
    assert "confirm value: --confirm-estimate" in result.output
    assert "no request was sent and nothing was written" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "labels").exists() and not (data_dir() / "runs").exists()


def dear_judge_setup(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, str]:
    enable_judge(tmp_path, monkeypatch)
    prices = dear(tmp_path)
    value = last_line(paid("--dry-run", prices=prices), "confirm value: --confirm-estimate")
    assert float(value) > 1.0
    return prices, value


def test_above_one_dollar_a_judge_run_needs_the_matching_confirmation(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    prices, value = dear_judge_setup(jw, tmp_path, monkeypatch)
    refused = paid(prices=prices)
    assert refused.exit_code == 4 == cli_er.EXIT_NEEDS_CONFIRMATION, refused.output
    assert "above $1 or 1,000 calls" in refused.output and "must approve" in refused.output
    assert "ER judge:" in refused.output  # the dry run was printed before the refusal
    asked = refused.output.strip().rsplit("--confirm-estimate", 1)[1].strip()
    assert asked == value  # the refusal names the figure the dry run prints
    wrong = paid("--confirm-estimate", "0.5", prices=prices)
    assert wrong.exit_code == 4
    assert not calls.reasoner and not calls.batch and not calls.guard_calls  # NOTHING was built
    assert not (data_dir() / "labels").exists()


def test_the_confirmed_judge_run_builds_the_reasoner_then_grades_and_resumes(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices, value = dear_judge_setup(jw, tmp_path, monkeypatch)
    mock = ApiLikeJudge()
    built: list[dict[str, Any]] = []

    def make(settings: object, row: object, guard: object, task: str = "er_bench") -> Any:
        built.append({"task": task})
        return mock

    monkeypatch.setattr(cli_er, "_make_reasoner", make)
    result = paid("--confirm-estimate", value, prices=prices)
    assert result.exit_code == 0, result.output
    assert built == [{"task": "er_judge"}]
    assert (
        "confirmed by --confirm-estimate" in result.output
        and "spend limit --max-usd" in result.output
    )
    partition = last_line(result, "partition:")
    assert partition.startswith(f"{GPT}__norev__er-v-v1__")
    assert mock.call_count > 0 and "spent this run: $0.0000" in result.output
    calls_made = mock.call_count
    again = paid(prices=prices)
    assert again.exit_code == 0 and "nothing to ask" in again.output  # no confirmation needed now
    assert mock.call_count == calls_made
    # the partition is the one `judge report` reads
    assert er("judge", "report", "--partition", partition).exit_code == 0


def test_a_paid_run_of_only_unrendered_pairs_records_the_skips_and_builds_nothing(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_judge(tmp_path, monkeypatch)
    pools = data_dir() / "reports" / "p7" / "queries" / "visual-v1" / "pools.jsonl"
    rows = [
        {"query_id": "v1-en-001", "segment_id": s.segment_id, "source": "hard_negative"}
        for s in jw.unrendered[:3]
    ]
    pools.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    result = paid(prices=cheap(tmp_path))
    assert result.exit_code == 0, result.output
    assert "nothing to ask" in result.output and "3 skipped (3 not_rendered)" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    pdir = data_dir() / "labels" / "tier2" / last_line(result, "partition:")
    assert [r.reason for r in read_skipped(pdir)] == [
        "not_rendered"
    ] * 3  # never graded, never lost
    assert not (pdir / "judgments.jsonl").exists() and (pdir / "manifest.json").is_file()


def test_a_cheap_judge_run_needs_no_confirmation_and_obeys_max_usd(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_judge(tmp_path, monkeypatch)
    mock = ApiLikeJudge()
    monkeypatch.setattr(cli_er, "_make_reasoner", const(mock))
    total = {"v": 0.0}

    def spent(self: ApiGuard, task: str | None = None) -> float:
        total["v"] += 1.0  # each probe reads one dollar more than the last
        return total["v"]

    monkeypatch.setattr(ApiGuard, "spent_usd", spent)
    result = paid("--max-usd", "3", prices=cheap(tmp_path))
    assert result.exit_code == 6 == cli_er.EXIT_INCOMPLETE, result.output
    assert "STOPPED: max_usd" in result.output and "spend limit --max-usd $3.0000" in result.output
    assert 0 < mock.call_count < len(jw.queries) * len(jw.rendered)
    assert "above $1" not in result.output
    done = paid("--max-usd", "1000", prices=cheap(tmp_path))
    assert done.exit_code == 0, done.output  # the resumed run finishes the rest


def test_a_judge_failure_is_recorded_with_its_class_and_has_no_grade(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.providers.mock_er import NoiseSpec

    enable_judge(tmp_path, monkeypatch)

    class Failing(ApiLikeJudge):
        pass

    mock = Failing(noise=NoiseSpec(fail_prob=1.0))
    monkeypatch.setattr(cli_er, "_make_reasoner", const(mock))
    result = paid(prices=cheap(tmp_path))
    # ten consecutive failures abort the run (the judge looks unusable): recorded, never graded
    assert result.exit_code == 1 and "consecutive" in result.output.lower()
    partition = next((data_dir() / "labels" / "tier2").iterdir())
    rows = [json.loads(x) for x in (partition / "judgments.jsonl").read_text().splitlines()]
    assert rows and all(r["status"] == "failed" and r["grade"] is None for r in rows)
    assert all("invalid_output" in r["error"] for r in rows)


# ================================================================================ judge, batch
def test_the_judge_batch_estimate_is_checked_before_anything_is_submitted(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_judge(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    fake = FakeBatchClient(cost=5.0)
    monkeypatch.setattr(cli_er, "_make_batch", const(fake))
    argv = ["--batch"]
    refused = paid(*argv, prices=prices)
    assert refused.exit_code == 4 and fake.ran == [] and "judge batch" in refused.output
    assert er("judge", "run", "--help").output  # exit codes are documented in the help
    assert paid(*argv, "--confirm-estimate", "1.0", prices=prices).exit_code == 4
    small = paid(*argv, "--confirm-estimate", "5.0", "--max-usd", "2", prices=prices)
    assert small.exit_code == 4 and "above --max-usd" in small.output and fake.ran == []
    assert not calls.reasoner and not calls.guard_calls  # NO reasoner before the confirmation


def test_the_judge_batch_submits_then_grades_from_the_cache(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_judge(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    order: list[str] = []

    class Ordered(FakeBatchClient):
        def run(self, items: Sequence[Any], *, max_polls: int | None = None) -> Any:
            order.append("batch.run")
            return super().run(items, max_polls=max_polls)

    fake = Ordered()
    mock = ApiLikeJudge()

    def make(settings: object, row: object, guard: object, task: str = "er_bench") -> Any:
        order.append("reasoner")
        return mock

    monkeypatch.setattr(cli_er, "_make_reasoner", make)
    monkeypatch.setattr(cli_er, "_make_batch", const(fake))
    result = paid("--batch", prices=prices)
    assert result.exit_code == 0, result.output
    assert order == ["batch.run", "reasoner"]  # the paid reasoner only after the batch
    n_items = fake.ran[0]
    assert 0 < n_items <= len(jw.queries) * len(jw.rendered) and mock.call_count == n_items
    events = [
        json.loads(x)
        for x in (data_dir() / "runs" / "er-judge-er-v-visual-v1" / "manifest.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [e for e in events if e["event"] == "batch_context"] == [
        {"event": "batch_context", "kind": "judge", "variant": "er-v", "queries": "visual-v1",
         "pairs": None, "overlap_view": "v3", "sample": None, "retry_failed": False}
    ]  # fmt: skip


def test_the_judge_batch_with_a_pending_job_or_unanswered_requests_is_incomplete(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.providers.gemini_batch import BatchRunReport

    enable_judge(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    monkeypatch.setattr(cli_er, "_make_reasoner", const(ApiLikeJudge()))
    pending = FakeBatchClient(report=BatchRunReport(pending=SimpleNamespace(job="batches/j1")))  # type: ignore[arg-type]
    monkeypatch.setattr(cli_er, "_make_batch", const(pending))
    held = paid("--batch", prices=prices)
    assert held.exit_code == 6 and "batches/j1 is still running" in held.output
    assert "er batch collect --job" in held.output
    left = FakeBatchClient(uncached_after_run=2)
    monkeypatch.setattr(cli_er, "_make_batch", const(left))
    after = paid("--batch", prices=prices)
    assert after.exit_code == 6 and "2 request(s) are not cached after the import" in after.output


@pytest.mark.parametrize("variant", ["er-v", "er-vf"])
def test_the_batch_request_of_a_judge_pair_is_the_one_the_provider_builds(
    jw: JudgeWorld, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """The interactive pass after a batch import is a $0 cache hit only if both build one key."""
    from robosearch.providers.gemini_robotics import GeminiRobotics, request_cache_key

    class Stop(Exception):
        pass

    captured: list[Any] = []

    def fake_run(self: object, request: Any, schema: object, retries: int, timeout: object) -> Any:
        captured.append(request)
        raise Stop

    monkeypatch.setattr(GeminiRobotics, "_run", fake_run)
    provider = GeminiRobotics(
        task="er_judge", model=GPT, guard=cast("Any", object()), settings=get_settings()
    )
    pair = ERJudgePair(query_text=jw.queries["v1-en-001"], segment=jw.rendered[0], stratum="x")
    prepared = prepare_er_input(pair, cast("Any", variant), FakeMedia())
    assert hasattr(prepared, "prompt")  # an ERJudgeInput, not an ERSkip
    with pytest.raises(Stop):
        provider.judge(cast("Any", prepared).to_request())
    mine = cli_er._judge_gemini_request(  # pyright: ignore[reportPrivateUsage]
        prepared, model=GPT, thinking_level="low", max_output_tokens=1024
    )
    assert request_cache_key(mine) == request_cache_key(captured[0])
    assert mine.prompt == captured[0].prompt and mine.frame_labels == captured[0].frame_labels


def test_the_judge_config_follows_the_row_extras(jw: JudgeWorld) -> None:
    from robosearch.settings import ProviderTaskConfig

    row = ProviderTaskConfig(
        tier=Tier.API,
        provider="gemini_api",
        model=GPT,
        budget_usd=5,
        extra={"thinking_level": "medium", "judge_max_output_tokens": 2048},
    )
    config = cli_er._judge_config(row, retry_failed=True)  # pyright: ignore[reportPrivateUsage]
    assert (config.thinking_level, config.max_output_tokens, config.retry_failed) == (
        "medium",
        2048,
        True,
    )
    default = cli_er._judge_config(None, retry_failed=False)  # pyright: ignore[reportPrivateUsage]
    assert (default.thinking_level, default.max_output_tokens) == ("low", 1024)


# ================================================================================ audit world
class ApiLikeAudit(MockEmbodiedReasoner):
    """The ER mock wearing the identity of the paid provider for ``er_annotate``."""

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="gemini_api", model=GPT, revision=None, tier=Tier.API, task="er_annotate"
        )


@pytest.fixture
def aw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _World:
    """The audit seams pointed at the fake labels, frames and oracle of ``test_er_audit``."""
    world = _World(_cases())
    lake = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    candidates = tuple(c.cand for c in world.cases.values())
    monkeypatch.setattr(cli_er, "_open_lake", const(lake))
    monkeypatch.setattr(cli_er, "_audit_candidates", const((candidates, 0)))
    monkeypatch.setattr(cli_er, "_audit_source", const(world))
    monkeypatch.setattr(cli_er, "_make_media", const(world))
    monkeypatch.setattr(cli_er, "_audit_mock_oracle", const(world.oracle))
    return world


def audit(*extra: str) -> Any:
    return er("audit", "run", *extra)


def audit_lake(world: _World) -> LakePaths:
    del world
    return cli_er._open_lake(get_settings())  # pyright: ignore[reportPrivateUsage]


def lake_partition() -> str:
    cfg = load_audit_config()
    return audit_partition("mock", "mock", "mock", cfg).partition_id


# ================================================================================= audit --mock
def test_mock_audit_runs_then_the_offline_report_has_a_stable_digest(aw: _World) -> None:
    result = audit("--mock")
    assert result.exit_code == 0, result.output
    assert "6 episode(s) selected" in result.output and "called 6 (ok 6, failed 0)" in result.output
    assert "ground-truth oracle" in result.output
    partition = last_line(result, "partition:")
    assert partition == lake_partition()
    first = er("audit", "report", "--partition", partition)
    assert first.exit_code == 0, first.output
    assert "disagreements 3" in first.output and "unevaluated 0" in first.output
    digest = last_line(first, "report digest:")
    folder = data_dir() / "reports" / "p7" / "er-audit" / partition
    assert hashlib.sha256((folder / "summary.json").read_bytes()).hexdigest() == digest
    rows = [json.loads(x) for x in (folder / "disagreements.jsonl").read_text().splitlines()]
    assert [r["episode_id"] for r in rows] == [ulid(3), ulid(5), ulid(6)]
    assert [r["rules"] for r in rows] == [["a", "b"], ["c"], ["c_gap"]]
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    again = er("audit", "report", "--partition", partition)
    assert last_line(again, "report digest:") == digest
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before  # byte-identical
    as_json = json.loads(er("audit", "report", "--partition", partition, "--json").output)
    assert as_json["digest"] == digest and as_json["n_disagreements"] == 3
    assert as_json["files"]["summary.json"] == f"p7/er-audit/{partition}/summary.json"
    text = "".join(p.read_text() for p in folder.iterdir())
    assert str(data_dir()) not in text and "file://" not in text  # no absolute paths


def test_mock_audit_is_resumable_and_never_touches_the_ledger(aw: _World) -> None:
    first = audit("--mock")
    again = audit("--mock")
    assert first.exit_code == again.exit_code == 0
    assert "6 done before, called 0 (ok 0, failed 0)" in again.output
    assert not (data_dir() / ".cache" / "api_ledger.jsonl").exists()
    lake = audit_lake(aw)
    sel = cli_er._audit_selection(lake, load_audit_config(), "bench-diverse")  # pyright: ignore[reportPrivateUsage]
    assert pending_episodes(lake, sel, lake_partition()) == ()


def test_mock_audit_dry_run_writes_nothing_and_blind_mode_is_a_valid_run(aw: _World) -> None:
    dry = audit("--mock", "--dry-run")
    assert dry.exit_code == 0 and "6 episode(s) to ask" in dry.output
    assert "dry run: no request was sent" in dry.output
    lake = audit_lake(aw)
    assert not list((Path(str(lake.root).removeprefix("file://"))).rglob("*.json"))
    blind = audit("--mock", "--mock-blind")
    assert blind.exit_code == 0 and "blind hash-seeded answers" in blind.output
    assert er("audit", "report", "--partition", last_line(blind, "partition:")).exit_code == 0


def test_audit_report_refuses_other_bytes_and_can_skip_writing(aw: _World) -> None:
    partition = last_line(audit("--mock"), "partition:")
    assert er("audit", "report", "--partition", partition, "--no-write").exit_code == 0
    folder = data_dir() / "reports" / "p7" / "er-audit" / partition
    assert not folder.exists()  # --no-write wrote nothing
    assert er("audit", "report", "--partition", partition).exit_code == 0
    (folder / "disagreements.jsonl").write_text('{"changed":true}\n', encoding="utf-8")
    refused = er("audit", "report", "--partition", partition)
    assert refused.exit_code == 1 and "another digest" in " ".join(refused.output.split())


def test_audit_report_errors(aw: _World) -> None:
    assert er("audit", "report").exit_code == 2
    assert er("audit", "report", "--partition", "not-a-partition").exit_code == 2
    unknown = er("audit", "report", "--partition", f"{GPT}__erb-v1__0123abcd")
    assert unknown.exit_code == 1 and "no ER records" in unknown.output


def test_audit_report_never_builds_a_provider_or_a_guard(
    aw: _World, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    partition = last_line(audit("--mock"), "partition:")

    def no_guard(*args: object, **kwargs: object) -> Any:
        raise AssertionError("er audit report must not build a guard")

    monkeypatch.setattr(cli_er, "_make_guard", no_guard)
    assert er("audit", "report", "--partition", partition).exit_code == 0
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_audit_selection_errors(aw: _World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_er, "_audit_candidates", const(((), 4)))
    empty = audit("--mock")
    assert (
        empty.exit_code == 1
        and "no rendered episode" in empty.output
        and "4 without" in empty.output
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["--mock", "--batch"],
        ["--mock-blind"],
        ["--mock", "--max-usd", "0"],
        ["--mock", "--max-usd", "-1"],
        ["--mock", "--max-usd", "nan"],
        ["--mock", "--max-usd", "inf"],
        ["--mock", "--max-polls", "2"],
        ["--index-name", "bad name!"],
    ],
)
def test_audit_run_usage_errors_exit_2(aw: _World, argv: list[str]) -> None:
    assert audit(*argv).exit_code == 2


# ================================================================================== audit, paid
def enable_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enable_rows(tmp_path, monkeypatch, {"er_annotate": api_row(budget=10.0)})


def paid_audit(*extra: str, prices: Path) -> Any:
    return audit("--allow-api", "--prices", str(prices), *extra)


def test_a_paid_audit_is_refused_without_allow_api_or_without_its_row(
    aw: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    prices = cheap(tmp_path)
    enable_audit(tmp_path, monkeypatch)
    for extra in ([], ["--batch"], ["--dry-run"]):
        result = audit("--prices", str(prices), *extra)
        assert result.exit_code == 5, result.output
        assert "refused" in result.output and "api" in result.output.lower()
    enable_rows(
        tmp_path, monkeypatch, {"er_bench": api_row()}, name="no-annotate.yaml",
        drop=("er_annotate",),
    )  # fmt: skip
    absent = paid_audit(prices=prices)
    assert absent.exit_code == 5
    assert "er_annotate row is not enabled in configs/providers.yaml (P7-03c)" in absent.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "runs").exists() and not (data_dir() / "reports").exists()


def test_a_paid_audit_without_a_price_entry_exits_3_after_the_dry_run(
    aw: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_audit(tmp_path, monkeypatch)
    result = paid_audit(prices=write_prices(tmp_path, input_usd=None))
    assert result.exit_code == 3, result.output
    assert "NO PRICE ENTRY" in result.output and "6 to call" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_the_audit_dry_run_counts_the_pending_episodes_and_prints_the_confirm_value(
    aw: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_audit(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    result = paid_audit("--dry-run", prices=prices)
    assert result.exit_code == 0, result.output
    assert "6 episode(s): 6 request(s), 0 already in the lake, 6 to call" in result.output
    assert "by prompt: erb-temporal-v1 6" in result.output
    assert (
        "tokens (estimate, tokens.yaml)" in result.output and "estimated cost: $" in result.output
    )
    assert f"{GPT}__erb-v1__" in result.output
    assert "confirm value: --confirm-estimate" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    lake = audit_lake(aw)
    sel = cli_er._audit_selection(lake, load_audit_config(), "bench-diverse")  # pyright: ignore[reportPrivateUsage]
    assert (
        len(
            pending_episodes(
                lake,
                sel,
                audit_partition("gemini_api", GPT, None, load_audit_config()).partition_id,
            )
        )
        == 6
    )
    # a request the audit cannot build is counted, not hidden
    aw.missing_frames.add(ulid(2))
    skipped = paid_audit("--dry-run", prices=prices)
    assert "5 to call" in skipped.output and "no_rendered_frames 1" in skipped.output


def dear_audit_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    enable_audit(tmp_path, monkeypatch)
    prices = dear(tmp_path)
    value = last_line(paid_audit("--dry-run", prices=prices), "confirm value: --confirm-estimate")
    assert float(value) > 1.0
    return prices, value


def test_above_one_dollar_an_audit_needs_the_matching_confirmation(
    aw: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    prices, value = dear_audit_setup(tmp_path, monkeypatch)
    refused = paid_audit(prices=prices)
    assert refused.exit_code == 4, refused.output
    assert "above $1 or 1,000 calls" in refused.output and "6 to call" in refused.output
    assert refused.output.strip().rsplit("--confirm-estimate", 1)[1].strip() == value
    assert paid_audit("--confirm-estimate", "0.5", prices=prices).exit_code == 4
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "runs").exists()


def test_the_confirmed_audit_builds_the_reasoner_then_stores_records(
    aw: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices, value = dear_audit_setup(tmp_path, monkeypatch)
    mock = ApiLikeAudit(aw.oracle, task="er_annotate")
    built: list[str] = []

    def make(settings: object, row: object, guard: object, task: str = "er_bench") -> Any:
        built.append(task)
        return mock

    monkeypatch.setattr(cli_er, "_make_reasoner", make)
    result = paid_audit("--confirm-estimate", value, prices=prices)
    assert result.exit_code == 0, result.output
    assert built == ["er_annotate"] and mock.call_count == 6
    assert (
        "confirmed by --confirm-estimate" in result.output
        and "spent this run: $0.0000" in result.output
    )
    partition = last_line(result, "partition:")
    assert partition.startswith(f"{GPT}__erb-v1__")
    again = paid_audit(prices=prices)
    assert again.exit_code == 0 and "nothing to ask" in again.output and mock.call_count == 6
    report = er("audit", "report", "--partition", partition)
    assert report.exit_code == 0 and "disagreements 3" in report.output


def test_a_cheap_audit_obeys_max_usd_and_resumes(
    aw: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_audit(tmp_path, monkeypatch)
    mock = ApiLikeAudit(aw.oracle, task="er_annotate")
    monkeypatch.setattr(cli_er, "_make_reasoner", const(mock))
    total = {"v": 0.0}

    def spent(self: ApiGuard, task: str | None = None) -> float:
        total["v"] += 1.0
        return total["v"]

    monkeypatch.setattr(ApiGuard, "spent_usd", spent)
    prices = cheap(tmp_path)
    result = paid_audit("--max-usd", "3", prices=prices)
    assert result.exit_code == 6, result.output
    assert "STOPPED: max_usd" in result.output and 0 < mock.call_count < 6
    done = paid_audit("--max-usd", "1000", prices=prices)
    assert (
        done.exit_code == 0 and mock.call_count == 6
    )  # the finished episodes were not asked again


def test_the_audit_batch_is_checked_before_the_submit_then_runs_from_the_cache(
    aw: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_audit(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    fake = FakeBatchClient(cost=5.0)
    monkeypatch.setattr(cli_er, "_make_batch", const(fake))
    refused = paid_audit("--batch", prices=prices)
    assert refused.exit_code == 4 and fake.ran == [] and "audit batch" in refused.output
    assert not calls.reasoner and not calls.guard_calls
    order: list[str] = []

    class Ordered(FakeBatchClient):
        def run(self, items: Sequence[Any], *, max_polls: int | None = None) -> Any:
            order.append("batch.run")
            return super().run(items, max_polls=max_polls)

    ok = Ordered()
    mock = ApiLikeAudit(aw.oracle, task="er_annotate")

    def make(settings: object, row: object, guard: object, task: str = "er_bench") -> Any:
        order.append("reasoner")
        return mock

    monkeypatch.setattr(cli_er, "_make_reasoner", make)
    monkeypatch.setattr(cli_er, "_make_batch", const(ok))
    done = paid_audit("--batch", prices=prices)
    assert done.exit_code == 0, done.output
    assert order == ["batch.run", "reasoner"] and ok.ran == [6] and mock.call_count == 6
    events = [
        json.loads(x)
        for x in (data_dir() / "runs" / "er-audit-bench-diverse" / "manifest.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [e for e in events if e["event"] == "batch_context"] == [
        {"event": "batch_context", "kind": "audit", "index_name": "bench-diverse",
         "retry_failed": False}
    ]  # fmt: skip


# ============================================================================ batch collect (B5)
def test_collect_rebuilds_the_items_of_a_judge_job_from_its_context(
    jw: JudgeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch, task="er_judge")
    token = ledger.reserve("batches/jj")
    context = {
        "kind": "judge", "variant": "er-v", "queries": "visual-v1", "pairs": None,
        "overlap_view": "v3", "sample": None, "retry_failed": False,
    }  # fmt: skip
    write_manifest("er-judge-r1", token.rid, "batches/jj", context)
    runner = FakeRunner()
    built = use_runner(monkeypatch, runner)
    result = er("batch", "collect", "--job", "batches/jj", "--allow-api")
    assert result.exit_code == 0, result.output
    assert built[0][0] == "er_judge" and runner.calls[:4] == ["plan", "resume", "wait:1", "import"]
    fake = FakeBatchClient()
    enable_judge(tmp_path, monkeypatch)
    cfg_items = runner.resumed[0][1]
    assert 0 < cfg_items <= len(jw.queries) * len(jw.rendered) and fake.estimates == []


def test_collect_rebuilds_the_items_of_an_audit_job_from_its_context(
    aw: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch, task="er_annotate")
    token = ledger.reserve("batches/ja")
    context = {"kind": "audit", "index_name": "bench-diverse", "retry_failed": False}
    write_manifest("er-audit-r1", token.rid, "batches/ja", context)
    runner = FakeRunner()
    built = use_runner(monkeypatch, runner)
    result = er("batch", "collect", "--job", token.rid, "--allow-api")
    assert result.exit_code == 0, result.output
    assert built[0][0] == "er_annotate" and runner.resumed[0][:2] == ("batches/ja", 6)


def test_batch_status_lists_the_jobs_of_judge_and_audit_runs(tmp_path: Path) -> None:
    write_manifest("er-judge-a", "r1", "batches/j1", None)
    write_manifest("er-audit-b", "r2", "batches/j2", None)
    status = json.loads(er("batch", "status", "--json").output)
    assert sorted(j["job"] for j in status["manifest_jobs"]) == ["batches/j1", "batches/j2"]


def test_the_module_still_documents_every_exit_code() -> None:
    doc = cli_er.__doc__ or ""
    for code in "0123456":
        assert f"\n    {code}  " in doc
    for name in ("judge run", "judge report", "audit run", "audit report", "batch collect"):
        assert name in doc
    for argv in (("judge", "run"), ("audit", "run"), ("judge", "report"), ("audit", "report")):
        out = er(*argv, "--help").output
        assert "Exit codes" in out, argv
    run_help = er("judge", "run", "--help").output
    for flag in ("--variant", "--queries", "--pairs", "--batch", "--mock", "--max-usd",
                 "--confirm-estimate", "--allow-api", "--dry-run", "--sample"):  # fmt: skip
        assert flag in run_help
    audit_help = er("audit", "run", "--help").output
    for flag in ("--batch", "--mock", "--max-usd", "--confirm-estimate", "--allow-api",
                 "--retry-failed", "--dry-run"):  # fmt: skip
        assert flag in audit_help


def test_largest_remainder_seats_follow_the_adr_rule() -> None:
    # ADR-0023 D-8: 500 pairs over the grade counts of the 677 rendered pairs, largest remainder
    counts = {"g0": 124, "g1": 19, "g2": 142, "g3": 269, "g4": 123}
    seats = cli_er._largest_remainder(counts, 500)  # pyright: ignore[reportPrivateUsage]
    assert sum(seats.values()) == 500 and all(0 <= seats[k] <= counts[k] for k in counts)
    quota = {k: 500 * v / 677 for k, v in counts.items()}
    assert all(abs(seats[k] - quota[k]) < 1.0 for k in counts)
    # ties go to the stratum that comes first by name
    assert cli_er._largest_remainder({"x": 3, "y": 3}, 3) == {"x": 2, "y": 1}  # pyright: ignore[reportPrivateUsage]
