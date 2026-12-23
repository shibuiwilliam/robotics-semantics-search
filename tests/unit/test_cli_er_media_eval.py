# ruff: noqa: F811
"""``robosearch er media-eval`` (ADR-0023 D-11, task P7-D3a): run, e2e and report.

Hermetic like ``test_cli_er_judge_audit.py``: the lake, the keyframes, the labels and the search
side are the synthetic world of ``tests/unit/api/media_eval_support.py`` (the module's seams are
replaced); the paid provider is the ER mock wearing the identity of ``GeminiRobotics``; the price
table is a file under ``tmp_path``; no network, no key, no model, no ffmpeg. The refusal tests
assert that NO reasoner, guard call or batch was built.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from robosearch import cli_er
from robosearch.api.media_eval import media_partition
from robosearch.providers.api_guard import ApiGuard
from robosearch.providers.base import ProviderInfo
from robosearch.settings import Tier
from tests.unit.api.media_eval_support import (
    FakeEmbedder,
    MediaWorld,
    RecordingMock,
    Tracker,
    decoder,
    environment,
    lake_of,
)
from tests.unit.pipeline.test_er_bench import GPT
from tests.unit.test_cli_er import (
    Calls,
    api_row,
    calls,  # noqa: F401  (the fixture)  # pyright: ignore[reportUnusedImport]
    const,
    enable_rows,
    er,
    last_line,
    write_prices,
)

pytestmark = pytest.mark.unit

DATA = "ROBOSEARCH_DATA_DIR"
N = "12"


def data_dir() -> Path:
    return Path(os.environ[DATA])


def cheap(tmp_path: Path) -> Path:
    return write_prices(tmp_path, input_usd=0.0001, output_usd=0.0001)


def dear(tmp_path: Path) -> Path:
    return write_prices(tmp_path, input_usd=1000.0, output_usd=5000.0)


@pytest.fixture
def mw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MediaWorld:
    """The seams of the media evaluation pointed at the synthetic world."""
    world = MediaWorld()
    monkeypatch.setattr(cli_er, "_open_lake", const(lake_of(tmp_path)))
    monkeypatch.setattr(cli_er, "_audit_candidates", const((tuple(world.candidates), 0)))
    monkeypatch.setattr(cli_er, "_media_keyframes", const(world))
    monkeypatch.setattr(cli_er, "_media_truth_source", const(world))
    monkeypatch.setattr(cli_er, "_media_decoder", const(decoder()))
    monkeypatch.setattr(cli_er, "_media_current_policy", const(None))

    def env(settings: object, corpus: str, *, image_embedder: Any) -> Any:
        del settings, corpus
        return environment(world, embedder=image_embedder, embed=False)[0], lambda: None

    monkeypatch.setattr(cli_er, "_media_env", env)
    monkeypatch.setattr(cli_er, "_media_embedder", const(FakeEmbedder()))
    monkeypatch.setattr(cli_er, "_media_families", const(world.families))
    return world


def media(*extra: str) -> Result:
    return er("media-eval", "run", "--n", N, *extra)


def mock_media(*extra: str) -> Result:
    return media("--mock", *extra)


def report(partition: str, *extra: str) -> Result:
    return er("media-eval", "report", "--partition", partition, "--n", N, *extra)


def mock_partition() -> str:
    return media_partition("mock", "mock", "mock").partition_id


def report_dir(partition: str) -> Path:
    return data_dir() / "reports" / "p7" / "media" / partition


# ================================================================================== the module
def test_help_lists_the_group_and_every_command_documents_its_exit_codes() -> None:
    assert "media-eval" in er("--help").output
    top = er("media-eval", "--help").output
    for name in ("run", "e2e", "report"):
        assert name in top
    for sub in ("run", "e2e", "report"):
        assert "Exit codes" in er("media-eval", sub, "--help").output, sub
    run_help = er("media-eval", "run", "--help").output
    for flag in ("--index-name", "--n", "--dry-run", "--mock", "--max-usd", "--confirm-estimate",
                 "--allow-api", "--retry-failed", "--end-to-end", "--no-image-embedding",
                 "--seed-tag", "--frame-fraction", "--prices", "--run-id"):  # fmt: skip
        assert flag in run_help, flag
    doc = cli_er.__doc__ or ""
    assert "media-eval run" in doc and "media-eval report" in doc and "media-eval e2e" in doc


# =================================================================================== mock runs
def test_mock_run_then_report_scores_perfectly_with_a_stable_digest(mw: MediaWorld) -> None:
    run = mock_media()
    assert run.exit_code == 0, run.output
    assert "sample of 12 of 48 rendered episode(s), seed 7001 tag 13" in run.output
    assert "ground-truth oracle" in run.output and "called 12 (ok 12, failed 0)" in run.output
    partition = last_line(run, "partition:")
    assert partition == mock_partition()
    first = report(partition)
    assert first.exit_code == 0, first.output
    assert "sampled 12, parsed 12, failed 0, no record 0" in first.output
    digest = last_line(first, "report digest:")
    folder = report_dir(partition)
    assert hashlib.sha256((folder / "report.json").read_bytes()).hexdigest() == digest
    data = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert all(v["overall"]["accuracy"] == 1.0 for v in data["fields"].values())
    assert data["sample"]["tag"] == 13 and data["partition"]["partition_id"] == partition
    assert "Media-query evaluation" in (folder / "report.md").read_text(encoding="utf-8")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    again = report(partition)
    assert last_line(again, "report digest:") == digest
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before  # byte-identical
    as_json = report(partition, "--json").output
    assert hashlib.sha256(as_json.encode("utf-8")).hexdigest() == digest
    text = "".join(p.read_text(encoding="utf-8") for p in folder.iterdir())
    assert str(data_dir()) not in text and "file://" not in text and "/Users/" not in text


def test_the_report_refuses_to_replace_a_different_digest_and_can_skip_writing(
    mw: MediaWorld,
) -> None:
    partition = last_line(mock_media(), "partition:")
    assert report(partition, "--no-write").exit_code == 0
    assert not report_dir(partition).exists()  # --no-write wrote nothing
    assert report(partition).exit_code == 0
    path = report_dir(partition) / "report.json"
    path.write_text('{"changed":true}\n', encoding="utf-8")
    refused = report(partition)
    assert refused.exit_code == 1 and "refusing to replace report.json" in refused.output
    assert path.read_text(encoding="utf-8") == '{"changed":true}\n'  # untouched
    md = report_dir(partition) / "report.md"
    md.write_text("changed\n", encoding="utf-8")
    path.unlink()
    assert report(partition).exit_code == 1 and md.read_text(encoding="utf-8") == "changed\n"


def test_mock_run_is_resumable_never_builds_a_provider_and_never_touches_the_ledger(
    mw: MediaWorld, calls: Calls
) -> None:
    first = mock_media()
    again = mock_media()
    assert first.exit_code == again.exit_code == 0
    assert "12 done before, called 0 (ok 0, failed 0)" in again.output
    assert not (data_dir() / ".cache" / "api_ledger.jsonl").exists()
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert len(mw.keyframe_calls) == 12  # the second run did not even read a keyframe


def test_mock_dry_run_writes_nothing_and_blind_mode_is_a_valid_run(mw: MediaWorld) -> None:
    dry = mock_media("--dry-run")
    assert dry.exit_code == 0 and "12 episode(s) to ask" in dry.output
    assert "dry run: no request was sent" in dry.output
    assert not (data_dir() / "runs").exists() and not (data_dir() / "reports").exists()
    assert not list((data_dir().parent / "lake").rglob("*.json"))
    blind = mock_media("--mock-blind")
    assert blind.exit_code == 0 and "blind hash-seeded answers" in blind.output
    partition = last_line(blind, "partition:")
    out = report(partition, "--json").output
    data = json.loads(out)
    accuracy = data["fields"]["robot_model"]["overall"]["accuracy"]
    assert accuracy < 1.0  # a blind reader is not the oracle
    assert data["fallbacks"]["n_parsed"] + data["fallbacks"]["n_failed"] == 12


def test_the_run_directory_holds_the_sample_and_events_without_paths(mw: MediaWorld) -> None:
    assert mock_media().exit_code == 0
    folder = data_dir() / "runs" / "er-media-eval-bench-diverse-n12-t13"
    sample = json.loads((folder / "sample.json").read_text(encoding="utf-8"))
    assert sample["tag"] == 13 and sample["seed"] == 7001 and len(sample["episodes"]) == 12
    assert sample["dimensions"] == ["scenario", "shape", "robot", "outcome"]
    events = [json.loads(x) for x in (folder / "manifest.jsonl").read_text().splitlines()]
    assert len(events) == 12 and {e["event"] for e in events} == {"media_item"}
    assert all(e["partition_id"] == mock_partition() for e in events)
    assert str(data_dir()) not in "".join(p.read_text(encoding="utf-8") for p in folder.iterdir())
    other = er("media-eval", "run", "--n", "6", "--mock", "--run-id", "bench-diverse-n12-t13")
    assert other.exit_code == 1 and "another sample" in other.output


def embed(*extra: str) -> Result:
    return er("media-eval", "embed", "--n", N, *extra)


def cache_file() -> Path:
    return data_dir() / "runs" / "er-media-eval-bench-diverse-n12-t13" / "embeddings.json"


def test_the_end_to_end_pass_fails_closed_without_the_embeddings_cache(mw: MediaWorld) -> None:
    partition = last_line(mock_media(), "partition:")
    refused = er("media-eval", "e2e", "--partition", partition, "--n", N)
    assert refused.exit_code == 1, refused.output
    assert "run `er media-eval embed` first" in refused.output
    assert "--no-image-embedding" in refused.output
    again = mock_media("--end-to-end")  # the parse is resumed, the pass refuses
    assert again.exit_code == 1 and "run `er media-eval embed` first" in again.output
    assert not [
        e for e in (data_dir() / "runs").rglob("manifest.jsonl") if "media_e2e" in e.read_text()
    ]


def test_embed_caches_the_vectors_then_the_end_to_end_pass_answers_from_the_cache(
    mw: MediaWorld,
) -> None:
    partition = last_line(mock_media(), "partition:")
    first = embed()
    assert first.exit_code == 0, first.output
    assert "embedded 12 new, 0 cached before" in first.output
    assert "fake/fake-siglip@r1 dims 4" in first.output
    digest = last_line(first, "embeddings cache sha256:")
    assert hashlib.sha256(cache_file().read_bytes()).hexdigest() == digest
    doc = json.loads(cache_file().read_text(encoding="utf-8"))
    assert doc["pins"] == {"provider": "fake", "model": "fake-siglip", "revision": "r1", "dims": 4}
    assert len(doc["vectors"]) == 12 and str(data_dir()) not in cache_file().read_text()
    again = embed()  # resumable and byte-identical
    assert "embedded 0 new, 12 cached before" in again.output
    assert last_line(again, "embeddings cache sha256:") == digest
    run = er("media-eval", "e2e", "--partition", partition, "--n", N)
    assert run.exit_code == 0, run.output
    assert f"embedding cached (cache {digest[:12]}), searched 12" in run.output
    data = json.loads(report(partition, "--json").output)
    e2e = data["end_to_end"]
    assert e2e["embedding"] == "cached" and e2e["embedding_cache_sha256"] == digest
    assert e2e["embedding_model"] == "fake/fake-siglip@r1"
    assert e2e["real_embeddings"] is False  # a fake embedder is not the real one
    hard = e2e["policies"]["all_hard"]["variants"]
    assert hard["plain"]["hit_source"]["rate"] == 1.0 and hard["loo"]["hit_class"]["rate"] == 1.0
    assert hard["loo_family"]["n_with_family_excluded"] == 12  # the family seam below
    assert "leave-one-out" in e2e["headline"]
    assert set(e2e["policies"]) == {"current", "all_soft", "all_hard"}
    assert data["latency"]["total_sec"]["n"] == 12
    md = report(partition)  # a report is written once; the markdown names the embedding source
    assert md.exit_code == 0
    assert (
        "cached vectors of `er media-eval embed`"
        in (report_dir(partition) / "report.md").read_text()
    )
    resumed = mock_media("--end-to-end")
    assert "searched 0, done before 12" in resumed.output


def test_embed_needs_the_run_directory_and_refuses_another_embedder(mw: MediaWorld) -> None:
    missing = embed()
    assert missing.exit_code == 1 and "run `er media-eval run` first" in missing.output
    mock_media()
    assert embed().exit_code == 0
    other = FakeEmbedder(revision="r2")
    import pytest as _pt

    mp = _pt.MonkeyPatch()
    try:
        mp.setattr(cli_er, "_media_embedder", const(other))
        refused = embed()
    finally:
        mp.undo()
    assert refused.exit_code == 1 and "pins differ" in refused.output
    assert other.closed  # the embedder is released on every path


def test_a_missing_or_damaged_vector_stops_the_end_to_end_pass(mw: MediaWorld) -> None:
    partition = last_line(mock_media(), "partition:")
    assert embed().exit_code == 0
    doc = json.loads(cache_file().read_text(encoding="utf-8"))
    dropped = sorted(doc["vectors"])[0]
    del doc["vectors"][dropped]
    cache_file().write_text(json.dumps(doc), encoding="utf-8")
    missing = er("media-eval", "e2e", "--partition", partition, "--n", N)
    assert missing.exit_code == 1 and "failed closed" in missing.output
    assert "no cached vector" in missing.output
    doc["vectors"][sorted(doc["vectors"])[0]]["sha256"] = "0" * 64
    cache_file().write_text(json.dumps(doc), encoding="utf-8")
    damaged = er("media-eval", "e2e", "--partition", partition, "--n", N)
    assert damaged.exit_code == 1 and "sha256" in damaged.output


def test_the_e2e_command_replays_the_stored_parses_without_the_embedder(mw: MediaWorld) -> None:
    partition = last_line(mock_media(), "partition:")
    result = er("media-eval", "e2e", "--partition", partition, "--n", N, "--no-image-embedding")
    assert result.exit_code == 0, result.output
    assert "embedding none, searched 12" in result.output
    assert "the visual leg is absent" in result.output
    data = json.loads(report(partition, "--json").output)
    assert data["end_to_end"]["embedding"] == "none"
    policies = data["end_to_end"]["policies"]
    assert policies["current"]["variants"]["plain"]["no_results"] == 12  # no leg at all
    assert policies["all_hard"]["variants"]["loo"]["hit_class"]["rate"] == 1.0


@pytest.mark.parametrize(
    "argv",
    [
        ["--mock-blind"],
        ["--no-image-embedding"],
        ["--mock", "--end-to-end", "--dry-run"],
        ["--max-usd", "0"],
        ["--max-usd", "nan"],
        ["--frame-fraction", "1.5"],
        ["--run-id", "../x"],
        ["--index-name", "a/b"],
        ["--n", "0"],
    ],
)
def test_run_usage_errors_exit_2(mw: MediaWorld, argv: list[str]) -> None:
    result = er("media-eval", "run", *argv)
    assert result.exit_code == 2, (argv, result.output)


def test_an_oversize_sample_is_an_error_not_a_crash(mw: MediaWorld) -> None:
    result = er("media-eval", "run", "--n", "49", "--mock")
    assert result.exit_code == 1 and "more than the 48" in result.output


def test_report_and_e2e_errors(mw: MediaWorld) -> None:
    assert er("media-eval", "report").exit_code == 2
    assert er("media-eval", "report", "--partition", "nonsense").exit_code == 2
    assert er("media-eval", "e2e").exit_code == 2
    unknown = report(mock_partition())  # nothing was run
    assert unknown.exit_code == 1 and "no ER records of partition" in unknown.output


def test_report_never_builds_a_provider_or_a_guard(mw: MediaWorld, calls: Calls) -> None:
    partition = last_line(mock_media(), "partition:")
    assert report(partition).exit_code == 0
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


# ================================================================================== paid mode
class ApiLikeMedia(RecordingMock):
    """The ER mock wearing the identity of the paid provider for ``media_query``."""

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="gemini_api", model=GPT, revision=None, tier=Tier.API, task="media_query"
        )


def enable_media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enable_rows(tmp_path, monkeypatch, {"media_query": api_row(budget=5.0)})


def paid(*extra: str, prices: Path) -> Result:
    return media("--allow-api", "--prices", str(prices), *extra)


def api_partition() -> str:
    return media_partition("gemini_api", GPT, None).partition_id


def test_a_paid_run_is_refused_without_allow_api_or_without_its_row(
    mw: MediaWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    prices = cheap(tmp_path)
    enable_media(tmp_path, monkeypatch)
    for extra in ([], ["--dry-run"], ["--end-to-end"]):
        result = media("--prices", str(prices), *extra)
        assert result.exit_code == 5, result.output
        assert "refused" in result.output and "api" in result.output.lower()
    enable_rows(
        tmp_path, monkeypatch, {"er_bench": api_row()}, name="no-media.yaml", drop=("media_query",)
    )
    absent = paid(prices=prices)
    assert absent.exit_code == 5
    assert "media_query row is not enabled in configs/providers.yaml (P7-03c)" in absent.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "runs").exists() and not (data_dir() / "reports").exists()
    assert not mw.keyframe_calls  # nothing was read either


def test_a_paid_run_of_a_mock_tier_row_is_refused(
    mw: MediaWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    mock_row = {"tier": "mock", "provider": "mock", "model": "mock"}
    enable_rows(tmp_path, monkeypatch, {"media_query": mock_row})
    result = paid(prices=cheap(tmp_path))
    assert result.exit_code == 5, result.output
    assert not calls.reasoner and not calls.guard_calls


def test_a_paid_run_without_a_price_entry_exits_3_after_the_dry_run(
    mw: MediaWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_media(tmp_path, monkeypatch)
    result = paid(prices=write_prices(tmp_path, input_usd=None))
    assert result.exit_code == 3, result.output
    assert "NO PRICE ENTRY" in result.output and "12 to call" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "runs").exists()


def test_the_dry_run_prints_calls_tokens_usd_and_the_confirm_value(
    mw: MediaWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_media(tmp_path, monkeypatch)
    result = paid("--dry-run", prices=cheap(tmp_path))
    assert result.exit_code == 0, result.output
    assert "12 episode(s): 12 request(s), 0 already in the lake, 12 to call" in result.output
    assert "by prompt: media-parse-v1 12" in result.output
    assert (
        "tokens (estimate, tokens.yaml)" in result.output and "estimated cost: $" in result.output
    )
    assert api_partition() in result.output
    assert "confirm value: --confirm-estimate" in result.output
    assert "dry run: no request was sent and nothing was written" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "runs").exists() and not (data_dir() / "reports").exists()


def dear_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    enable_media(tmp_path, monkeypatch)
    prices = dear(tmp_path)
    value = last_line(paid("--dry-run", prices=prices), "confirm value: --confirm-estimate")
    assert float(value) > 1.0
    return prices, value


def test_above_one_dollar_the_run_needs_the_matching_confirmation(
    mw: MediaWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    prices, value = dear_setup(tmp_path, monkeypatch)
    refused = paid(prices=prices)
    assert refused.exit_code == 4, refused.output
    assert "above $1 or 1,000 calls" in refused.output and "12 call(s)" in refused.output
    assert refused.output.strip().rsplit("--confirm-estimate", 1)[1].strip() == value
    assert paid("--confirm-estimate", "0.5", prices=prices).exit_code == 4
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "runs").exists()  # nothing was written before the approval
    assert not mw.keyframe_calls  # and no keyframe was read


def test_the_confirmed_run_builds_the_reasoner_then_stores_records_and_resumes(
    mw: MediaWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices, value = dear_setup(tmp_path, monkeypatch)
    tracker = Tracker()
    from robosearch.api.media_eval import media_oracle

    mock = ApiLikeMedia(media_oracle(lambda: mw.truth(tracker.episode_id)), task="media_query")
    built: list[str] = []

    def make(settings: object, row: object, guard: object, task: str = "er_bench") -> Any:
        built.append(task)
        return mock

    monkeypatch.setattr(cli_er, "_make_reasoner", make)
    # the oracle needs to know the episode: the runner tells the tracker through the request order
    original = cli_er._media_keyframes  # pyright: ignore[reportPrivateUsage]

    class Tracked:
        def keyframe(self, episode_id: str) -> Any:
            tracker(episode_id)
            return mw.keyframe(episode_id)

    monkeypatch.setattr(cli_er, "_media_keyframes", const(Tracked()))
    del original
    result = paid("--confirm-estimate", value, prices=prices)
    assert result.exit_code == 0, result.output
    assert built == ["media_query"] and mock.call_count == 12
    assert "confirmed by --confirm-estimate" in result.output
    assert "spent this run: $0.0000" in result.output
    partition = last_line(result, "partition:")
    assert partition == api_partition() and partition.startswith(f"{GPT}__media-parse-v1__")
    again = paid(prices=prices)
    assert again.exit_code == 0 and "nothing to ask" in again.output and mock.call_count == 12
    rep = report(partition)
    assert rep.exit_code == 0 and "parsed 12" in rep.output
    data = json.loads(report(partition, "--json").output)
    assert (
        data["partition"]["model"] == GPT
        and data["partition"]["prompt_version"] == "media-parse-v1"
    )
    assert all(v["overall"]["accuracy"] == 1.0 for v in data["fields"].values())


def test_a_cheap_run_needs_no_confirmation_and_obeys_max_usd(
    mw: MediaWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_media(tmp_path, monkeypatch)
    mock = ApiLikeMedia(None, task="media_query")
    monkeypatch.setattr(cli_er, "_make_reasoner", const(mock))
    total = {"v": 0.0}

    def spent(self: ApiGuard, task: str | None = None) -> float:
        total["v"] += 1.0
        return total["v"]

    monkeypatch.setattr(ApiGuard, "spent_usd", spent)
    prices = cheap(tmp_path)
    stopped = paid("--max-usd", "3", prices=prices)
    assert stopped.exit_code == 6, stopped.output
    assert "STOPPED: max_usd" in stopped.output and 0 < mock.call_count < 12
    done = paid("--max-usd", "1000", prices=prices)
    assert done.exit_code == 0 and mock.call_count == 12  # finished episodes were not asked again


def test_the_paid_requests_hold_no_truth_of_the_source_episode(
    mw: MediaWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_media(tmp_path, monkeypatch)
    mock = ApiLikeMedia(None, task="media_query")
    monkeypatch.setattr(cli_er, "_make_reasoner", const(mock))
    assert paid(prices=cheap(tmp_path)).exit_code == 0
    assert len(mock.requests) == 12
    ids = [e.episode_id for e in mw.candidates]
    for request in mock.requests:
        text = " ".join(
            (request.prompt, request.system_instruction or "", *(f.text for f in request.frames))
        )
        assert not any(i in text for i in ids)
        assert (request.frames[0].label, request.frames[0].t_sec) == ("F00", 0.0)
    assert len({r.prompt for r in mock.requests}) == 1


def test_the_paid_reasoner_is_built_only_after_the_confirmation_and_goes_through_the_budget() -> (
    None
):
    source = inspect.getsource(cli_er._media_paid)  # pyright: ignore[reportPrivateUsage]
    assert source.index("_confirmation(") < source.index("_make_reasoner(")
    assert source.index("_make_guard(") < source.index("media_dry_run(")
    assert source.index("media_dry_run(") < source.index("_confirmation(")
    assert "_BudgetedReasoner(reasoner, budget)" in source  # the spend cap wraps every request
    mock_source = inspect.getsource(cli_er._media_mock)  # pyright: ignore[reportPrivateUsage]
    assert "_make_reasoner" not in mock_source and "_make_guard" not in mock_source
    # the paid row check is the first step of the command (before any sampling or guard)
    run_source = inspect.getsource(cli_er.media_eval_run)
    assert run_source.index("_paid_row(") < run_source.index("_media_paid(")
