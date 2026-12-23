"""``robosearch casp``: the commands end to end on a synthetic corpus with mock providers.

The world (:func:`build_world`) is a REAL local index (``LocalIndexBackend`` with mock-tier
embedders and a mock manifest), a REAL catalog in the hermetic lake, a tiny frozen task set with
its pins and hand-written policies. Nothing loads a model or touches the network. The real
``bench-diverse`` lake is exercised by hand (task report), not here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.cli_casp import (
    EXIT_INCOMPLETE,
    EXIT_INDEX_BUSY,
    EXIT_PREREG_REFUSED,
    EXIT_REFUSED,
    EXIT_USAGE,
    SYSTEM_DRIVERS,
    SYSTEM_PREPARE,
    casp_app,
    load_tasks,
)
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.schemas import (
    IndexManifest,
    ParsedSearchPlan,
    RecallChannel,
    RecallRequest,
    canonical_json_bytes,
    uri_from_local_path,
)
from robosearch.settings import Settings, clear_settings_cache, get_settings
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from tests.integration.contract_support import (
    base_manifest,
    episode_id_of,
    make_doc,
    replace_vector_field,
)
from tests.unit.casp.sdk._fakes import make_episode

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS = "synthetic-run"
INDEX = "tiny"
N_EPISODES = 6
runner = CliRunner()

PROVIDERS_YAML = """\
text_embed: {tier: mock, provider: mock, dims: 16}
video_embed: {tier: mock, provider: mock, dims: 8}
ts_embed: {tier: mock, provider: mock, dims: 8}
captioner: {tier: mock, provider: mock}
router_llm: {tier: mock, provider: mock}
judge: {tier: mock, provider: mock}
"""
LOCAL_PROVIDERS_YAML = PROVIDERS_YAML.replace(
    "text_embed: {tier: mock, provider: mock, dims: 16}",
    "text_embed: {tier: local, provider: hf_local, model: some/model, revision: abc1234def, "
    "dims: 16}",
)

SEARCH_POLICY = """def policy(ctx, objective):
    hits = ctx.search(text="alpha beta", top_k=3)
    return ctx.result(items=hits)
"""
CATALOG_POLICY = """def policy(ctx, objective):
    eps = ctx.episodes()
    cells = ctx.table(ctx.group_by(eps, keys=["task_type"]), n=ctx.count())
    return ctx.result(table=cells)
"""
BROKEN_POLICY = "def policy(ctx, objective):\n    return ctx.nonexistent_primitive()\n"

TASKS: dict[str, list[tuple[str, str]]] = {
    "casp-dev": [("casp-dev-01", "T1"), ("casp-dev-02", "T2")],
    "casp-v1": [("casp-v1-01", "T1"), ("casp-v1-02", "T2")],
}


@dataclass
class World:
    settings: Settings
    p8_dir: Path
    policies_dir: Path
    index_path: Path

    def args(self, *extra: str) -> list[str]:
        """Options shared by every ``run``/``replay`` of the synthetic world."""
        return ["--index-name", INDEX, "--corpus-run-id", CORPUS, *extra]


def _task_line(task_id: str, task_class: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "set": task_id.rsplit("-", 1)[0],
        "template_id": f"{task_class}.synthetic",
        "class": task_class,
        "text_en": f"Synthetic question for {task_id}.",
        "text_ja": f"{task_id} の合成質問です。",
        "params": {"filters": {"robot_model": "franka_panda"}},
        "answer_shape": {"kind": "episode_ids", "result_field": "items"},
        "budget": {"exec_wall_sec": 60, "llm_calls_max": 4, "primitive_calls": 30},
        "scorer": {"id": "recall_precision", "options": {}},
        "difficulty": "easy",
        "gold_ref": None,
    }


def _write_p8(root: Path) -> Path:
    p8 = root / "p8"
    (p8 / "tasks").mkdir(parents=True)
    (p8 / "gold").mkdir()
    files: dict[str, Any] = {}
    gold_by_task: dict[str, Any] = {}
    for name, rows in TASKS.items():
        data = "".join(json.dumps(_task_line(i, c)) + "\n" for i, c in rows)
        (p8 / "tasks" / f"{name}.jsonl").write_text(data, encoding="utf-8")
        files[f"{name}.jsonl"] = {"sha256": hashlib.sha256(data.encode()).hexdigest()}
        for i, _c in rows:
            gold_by_task[i] = {"gold_sha256": hashlib.sha256(i.encode()).hexdigest()}
        # the gold file itself exists but must never be opened by run, status or report
        gold_file = p8 / "gold" / f"gold-{name.split('-')[1]}.jsonl"
        gold_file.write_text('{"gold": "secret"}\n', encoding="utf-8")
        gold_file.chmod(0)
    (p8 / "tasks" / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    (p8 / "gold" / "manifest.json").write_text(
        json.dumps({"gold_by_task": gold_by_task}), encoding="utf-8"
    )
    return p8


def _mock_manifest() -> IndexManifest:
    manifest = base_manifest()
    for vf in manifest.vector_fields:
        manifest = replace_vector_field(manifest, vf.field, model="mock", revision="mock")
    return manifest.model_copy(update={"corpus_name": CORPUS})


def build_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, providers: str = "") -> World:
    providers_file = tmp_path / "providers.yaml"
    providers_file.write_text(providers or PROVIDERS_YAML, encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(providers_file))
    clear_settings_cache()
    settings = get_settings()
    index_path = settings.index_dir / INDEX
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(index_path), _mock_manifest(), create=True
    )
    try:
        report = backend.feed([make_doc(i, episode=i) for i in range(N_EPISODES)])
        assert report.n_failed == 0, report.errors
    finally:
        backend.close()
    catalog = Catalog(LakePaths(root=settings.lake_root_uri))
    catalog.append_episodes(
        [make_episode(i, run_id=CORPUS, episode_id=episode_id_of(i)) for i in range(N_EPISODES)]
    )
    policies = tmp_path / "policies"
    policies.mkdir()
    for task_id, _c in [*TASKS["casp-dev"], *TASKS["casp-v1"]]:
        body = SEARCH_POLICY if task_id.endswith("01") else CATALOG_POLICY
        (policies / f"{task_id}.policy").write_text(body, encoding="utf-8")
    return World(settings, _write_p8(tmp_path), policies, index_path)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return build_world(tmp_path, monkeypatch)


def run_args(w: World, tasks: str, run_id: str, *extra: str) -> list[str]:
    return [
        "run",
        "--tasks",
        tasks,
        "--system",
        "O",
        "--policies-dir",
        str(w.policies_dir),
        "--run-id",
        run_id,
        "--p8-dir",
        str(w.p8_dir),
        "--mock",
        *w.args(),
        *extra,
    ]


def invoke(args: Sequence[str]) -> Any:
    return runner.invoke(casp_app, list(args))


def run_dir(w: World, run_id: str) -> Path:
    return w.settings.runs_dir / f"casp-{run_id}"


def dir_digest(root: Path) -> str:
    """sha256 over the relative path and BYTES of every file under ``root`` (empty dir: fixed)."""
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def logical_digest(w: World) -> str:
    """The logical identity of the index: manifest file hash, count and the ordered documents."""
    backend = LocalIndexBackendFactory()(uri_from_local_path(w.index_path), _mock_manifest())
    try:
        hits = backend.recall(
            RecallRequest(channel=RecallChannel.param_only, k=1000, plan=ParsedSearchPlan())
        )
        docs = sorted(backend.fetch([h.segment_id for h in hits]), key=lambda d: d.segment_id)
        h = hashlib.sha256()
        h.update((w.index_path / "index_manifest.json").read_bytes())
        h.update(str(backend.count()).encode())
        for doc in docs:
            h.update(canonical_json_bytes(doc.model_dump(mode="json")))
        return h.hexdigest()
    finally:
        backend.close()


# ----------------------------------------------------------------------------- registration
def test_the_casp_group_is_registered_in_the_main_app() -> None:
    from robosearch.cli import app

    result = runner.invoke(app, ["casp", "--help"])
    assert result.exit_code == 0, result.output
    for command in ("prompts", "dry-run", "run", "status", "replay", "report"):
        assert command in result.stdout


def test_system_registries_have_the_same_keys_and_no_system_is_a_stub() -> None:
    assert set(SYSTEM_PREPARE) == set(SYSTEM_DRIVERS) == {"B1", "B4", "P", "O"}


@pytest.mark.parametrize("system", ["P", "B1", "B4"])
def test_the_later_systems_run_in_the_mock_tier_instead_of_exiting_2(
    world: World, system: str
) -> None:
    result = invoke(
        [
            "run",
            "--tasks",
            "casp-dev",
            "--system",
            system,
            "--run-id",
            f"x-{system}",
            "--p8-dir",
            str(world.p8_dir),
            "--mock",
            *world.args(),
        ]
    )
    assert result.exit_code == 0, result.output + result.stderr
    assert "not implemented" not in result.stderr
    assert f"system: {system}" in result.stdout and "results stored: 2/2" in result.stdout


# ----------------------------------------------------------------------------- prompts, dry run
def test_prompts_prints_the_pins_and_json_matches() -> None:
    plain = invoke(["prompts"])
    assert plain.exit_code == 0, plain.output
    for key in ("registry_sha256", "reference_sha256", "prompt_sha256", "interpreter_version"):
        assert re.search(rf"^{key}: \S+", plain.stdout, re.MULTILINE)
    as_json = invoke(["prompts", "--json"])
    payload = json.loads(as_json.stdout)
    assert payload["prompt_version"] == "casp-gen-v3"
    assert re.fullmatch(r"[0-9a-f]{64}", payload["prompt_sha256"])
    assert payload["prompt_tokens_estimate"] > payload["reference_tokens_estimate"] > 0
    assert f"prompt_sha256: {payload['prompt_sha256']}" in plain.stdout


def test_dry_run_estimates_without_a_model(world: World) -> None:
    base = ["dry-run", "--tasks", "casp-dev", "--p8-dir", str(world.p8_dir), "--json"]
    oracle = json.loads(invoke([*base, "--system", "O"]).stdout)
    assert oracle["generation_calls_max"] == 0 and oracle["api_cost_usd"] == 0.0
    p = json.loads(invoke([*base, "--system", "P"]).stdout)
    assert p["n_tasks"] == 2 and p["generation_calls_min"] == 2 and p["generation_calls_max"] == 6
    assert p["generated_tokens_max"] == 6 * 1024
    slower = json.loads(invoke([*base, "--system", "P", "--assume-gen-tps", "10"]).stdout)
    assert slower["seconds_max_estimate"] > p["seconds_max_estimate"]
    b4 = json.loads(invoke([*base, "--system", "B4"]).stdout)
    assert b4["generation_calls_max"] == 2 * 4  # llm_calls_max of each task of the file


def test_a_task_file_that_differs_from_its_pin_is_refused(world: World) -> None:
    path = world.p8_dir / "tasks" / "casp-dev.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    result = invoke(
        ["dry-run", "--tasks", "casp-dev", "--system", "O", "--p8-dir", str(world.p8_dir)]
    )
    assert result.exit_code == 1
    assert "differs from its pin" in result.stderr


def test_load_tasks_reads_the_real_frozen_sets_when_present() -> None:
    from robosearch.casp.registry import load_budgets

    real = REPO_ROOT / "data" / "reports" / "p8"
    if (
        not (real / "tasks" / "manifest.json").is_file()
        or not (real / "gold" / "manifest.json").is_file()
    ):
        pytest.skip("the frozen P8 task sets are not on this machine")
    budgets = load_budgets(REPO_ROOT / "configs" / "casp" / "budgets.yaml")
    dev = load_tasks("casp-dev", real, budgets)
    v1 = load_tasks("casp-v1", real, budgets)
    assert len(dev.tasks) == 20 and len(v1.tasks) == 60
    assert all(re.fullmatch(r"[0-9a-f]{64}", t.gold_ref) for t in dev.tasks + v1.tasks)


# ----------------------------------------------------------------------------- run end to end
def test_run_oracle_on_the_synthetic_corpus_writes_the_run_directory(world: World) -> None:
    before_index = logical_digest(world)
    logs = world.settings.data_dir / "logs" / "collect" / "r1"
    logs.mkdir(parents=True)
    (logs / "feature_log.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    before_logs = dir_digest(world.settings.data_dir / "logs")

    result = invoke(run_args(world, "casp-dev", "dev1"))
    assert result.exit_code == 0, result.output + result.stderr
    out = result.stdout
    assert "system: O" in out and "results stored: 2/2" in out
    assert "task casp-dev-01: objective_satisfied" in out
    assert "reranker: identity (fallback:" in out  # no promoted pointers in the hermetic data dir
    assert "embedders: cpu" in out

    directory = run_dir(world, "dev1")
    for name in ("manifest.json", "tasks.jsonl", "costs.jsonl", "run_info.json"):
        assert (directory / name).is_file(), name
    assert sorted(p.name for p in (directory / "cells").iterdir()) == [
        "casp-dev-01__c0.policy",
        "casp-dev-02__c0.policy",
    ]
    assert sorted(p.name for p in (directory / "results").iterdir()) == [
        "casp-dev-01.json",
        "casp-dev-02.json",
    ]
    assert len(list((directory / "traces").iterdir())) == 2
    assert not (directory / "prereg.json").exists()  # casp-dev has no ledger
    manifest = json.loads((directory / "manifest.json").read_text())
    pins = manifest["pins"]
    assert pins["catalog_run_id"] == CORPUS
    assert pins["partition_id"].startswith("oracle__oracle-hand-written__")
    assert pins["episode_snapshot_count"] == N_EPISODES and pins["embedder_device"] == "cpu"
    assert (
        pins["index_manifest_hash"]
        == hashlib.sha256((world.index_path / "index_manifest.json").read_bytes()).hexdigest()
    )
    assert pins["corpus_fingerprint"] == "not computed"
    for path in directory.rglob("*"):  # invariant 14: no absolute path in any record
        if path.is_file() and path.suffix in (".json", ".jsonl"):
            assert str(world.settings.data_dir) not in path.read_text(encoding="utf-8")

    # D-3 side effects: nothing is written to the feature log and the index is logically unchanged
    assert dir_digest(world.settings.data_dir / "logs") == before_logs
    assert logical_digest(world) == before_index


def test_status_prints_counts_and_error_classes_but_never_results(world: World) -> None:
    (world.policies_dir / "casp-dev-02.policy").write_text(BROKEN_POLICY, encoding="utf-8")
    assert invoke(run_args(world, "casp-dev", "dev2")).exit_code == 0
    status = invoke(["status", "--run-id", "dev2"])
    assert status.exit_code == 0, status.output
    assert "tasks: 2  results: 2  remaining: 0" in status.stdout
    assert "error" in status.stdout
    payload = json.loads(invoke(["status", "--run-id", "dev2", "--json"]).stdout)
    assert payload["results_stored"] == 2 and payload["remaining"] == 0
    assert sum(payload["error_classes"].values()) >= 1
    assert payload["cost"]["primitive_calls"] >= 1
    # no result content: no episode id, no table cell, no policy id
    results = [p.read_text() for p in (run_dir(world, "dev2") / "results").iterdir()]
    for episode in range(N_EPISODES):
        assert episode_id_of(episode) not in status.stdout
    for blob in results:
        assert json.loads(blob)["policy_id"] not in status.stdout
    for forbidden in ("items", "table", "gold", "policy_id", "digest", "evidence"):
        assert forbidden not in status.stdout.lower()


def test_report_is_offline_deterministic_and_reads_no_gold(world: World) -> None:
    assert invoke(run_args(world, "casp-dev", "dev3")).exit_code == 0
    first = invoke(["report", "--run-id", "dev3", "--json"])
    second = invoke(["report", "--run-id", "dev3", "--json"])
    assert first.exit_code == 0, first.output
    assert first.stdout == second.stdout
    report = json.loads(first.stdout)
    assert report["funnel"] == {
        "tasks": 2,
        "with_cell": 2,
        "validated": 2,
        "executed_ok": 2,
        "non_empty_result": 2,
    }
    assert report["termination_reasons"] == {"objective_satisfied": 2}
    assert report["cost"]["primitive_calls"] >= 2
    assert re.fullmatch(r"[0-9a-f]{64}", report["report_sha256"])
    written = invoke(["report", "--run-id", "dev3", "--write"])
    assert written.exit_code == 0
    assert (run_dir(world, "dev3") / "report.json").is_file()
    # the gold files were made unreadable (chmod 0) and every command above still worked


def test_report_score_is_refused_on_casp_v1_until_every_system_is_complete(world: World) -> None:
    assert invoke(run_args(world, "casp-v1", "v1a")).exit_code == 0
    refused = invoke(["report", "--run-id", "v1a", "--score"])
    assert refused.exit_code == EXIT_REFUSED, refused.output
    assert "gold stays unread" in refused.stderr
    missing = refused.stderr.split("missing:")[1].split(".")[0].strip()
    assert missing == "B1, B4, P"  # the oracle run is complete; the other three are not


def test_report_score_on_casp_dev_reads_the_gold_of_the_p8_dir_and_fails_closed(
    world: World,
) -> None:
    """The synthetic gold is unreadable (chmod 0): scoring stops with one clear error line."""
    assert invoke(run_args(world, "casp-dev", "dev4")).exit_code == 0
    result = invoke(["report", "--run-id", "dev4", "--score", "--p8-dir", str(world.p8_dir)])
    assert result.exit_code == 1, result.output
    assert "cannot score" in result.stderr


def test_replay_reproduces_every_digest_and_names_a_differing_pin(world: World) -> None:
    assert invoke(run_args(world, "casp-dev", "dev5")).exit_code == 0
    ok = invoke(["replay", "--run-id", "dev5", "--mock"])
    assert ok.exit_code == 0, ok.output + ok.stderr
    assert "digests equal: 2  differ: 0  skipped: 0" in ok.stdout
    # another episode appears in the run's catalog slice: the snapshot pin differs
    Catalog(LakePaths(root=world.settings.lake_root_uri)).append_episodes(
        [make_episode(99, run_id=CORPUS, episode_id=episode_id_of(99))]
    )
    refused = invoke(["replay", "--run-id", "dev5", "--mock"])
    assert refused.exit_code == EXIT_REFUSED, refused.output
    assert "replay refused: pin episode_snapshot" in refused.stderr


def test_a_stop_file_halts_before_the_next_task_and_a_rerun_resumes(world: World) -> None:
    directory = run_dir(world, "dev6")
    first = invoke(run_args(world, "casp-dev", "dev6", "--task-id", "casp-dev-01"))
    assert first.exit_code == 0
    (directory / "STOP").write_text("")
    # same run id, a larger selection is a different task set: the run refuses it by name
    clash = invoke(run_args(world, "casp-dev", "dev6"))
    assert clash.exit_code == 1 and "another" in clash.stderr
    (directory / "STOP").unlink()
    again = invoke(run_args(world, "casp-dev", "dev6", "--task-id", "casp-dev-01"))
    assert again.exit_code == 0 and "resumed (skipped): 1" in again.stdout


def test_stop_halts_a_fresh_run_and_exit_code_is_incomplete(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.casp import runtime_dir

    original = runtime_dir.RunDirectory.create

    def create_with_stop(*args: Any, **kwargs: Any) -> Any:
        directory = original(*args, **kwargs)
        directory.request_stop()
        return directory

    monkeypatch.setattr(runtime_dir.RunDirectory, "create", staticmethod(create_with_stop))
    result = invoke(run_args(world, "casp-dev", "dev7"))
    assert result.exit_code == EXIT_INCOMPLETE, result.output
    assert "results stored: 0/2" in result.stdout
    assert "run again to resume" in result.stdout


def test_usage_errors_unknown_task_missing_policy_bad_run_id(world: World) -> None:
    unknown = invoke(run_args(world, "casp-dev", "u1", "--task-id", "casp-dev-99"))
    assert unknown.exit_code == EXIT_USAGE and "unknown task id" in unknown.stderr
    (world.policies_dir / "casp-dev-02.policy").unlink()
    missing = invoke(run_args(world, "casp-dev", "u2"))
    assert missing.exit_code == EXIT_USAGE and "no policy file for 1 task" in missing.stderr
    bad = invoke(run_args(world, "casp-dev", "../evil"))
    assert bad.exit_code == EXIT_USAGE
    no_dir = invoke(
        [
            "run",
            "--tasks",
            "casp-dev",
            "--system",
            "O",
            "--run-id",
            "u3",
            "--p8-dir",
            str(world.p8_dir),
            *world.args(),
        ]
    )
    assert no_dir.exit_code == EXIT_USAGE and "--policies-dir" in no_dir.stderr


def test_mock_refuses_a_local_tier_embedder_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = build_world(tmp_path, monkeypatch, providers=LOCAL_PROVIDERS_YAML)
    refused = invoke(run_args(world, "casp-dev", "m1"))
    assert refused.exit_code == EXIT_REFUSED, refused.output
    assert "text_embed" in refused.stderr and "--no-embedders" in refused.stderr
    ok = invoke(run_args(world, "casp-dev", "m2", "--no-embedders"))
    assert ok.exit_code == 0, ok.output + ok.stderr
    assert "embedders: none" in ok.stdout


# ----------------------------------------------------------------------------- the one-look rule
def test_casp_v1_writes_the_prereg_and_refuses_a_second_scored_run(world: World) -> None:
    first = invoke(run_args(world, "casp-v1", "v1a"))
    assert first.exit_code == 0, first.output + first.stderr
    assert "look recorded in prereg.json (scored)" in first.stdout
    prereg = json.loads((run_dir(world, "v1a") / "prereg.json").read_text())
    assert prereg["format"] == "casp-prereg-v1" and prereg["tasks"] == "casp-v1"
    assert prereg["primary_system"] == "P" and prereg["required_systems"] == ["B1", "B4", "P", "O"]
    assert prereg["thresholds"]["h1_min_points"] == 10
    for key in (
        "task_set_sha256",
        "task_manifest_sha256",
        "gold_manifest_sha256",
        "registry_sha256",
        "prompt_sha256",
    ):
        assert re.fullmatch(r"[0-9a-f]{64}", prereg[key]), key
    assert prereg["interpreter_version"].startswith("policypy-")
    events = [(look["event"], look["system"], look["dev"]) for look in prereg["looks"]]
    assert events == [("start", "O", False), ("complete", "O", False)]

    again = invoke(run_args(world, "casp-v1", "v1b"))
    assert again.exit_code == EXIT_PREREG_REFUSED, again.output
    assert "second look needs a new partition" in again.stderr
    assert not run_dir(world, "v1b").exists()  # nothing was written
    same_id = invoke(run_args(world, "casp-v1", "v1a"))
    assert same_id.exit_code == EXIT_PREREG_REFUSED and "already complete" in same_id.stderr


def test_dev_flag_allows_a_non_counted_run_and_never_blocks_a_scored_one(world: World) -> None:
    dev = invoke(run_args(world, "casp-v1", "v1dev", "--dev"))
    assert dev.exit_code == 0, dev.output + dev.stderr
    assert "dev, not counted" in dev.stdout
    looks = json.loads((run_dir(world, "v1dev") / "prereg.json").read_text())["looks"]
    assert looks and all(look["dev"] is True for look in looks)
    assert invoke(run_args(world, "casp-v1", "v1a")).exit_code == 0  # the dev look did not count
    assert invoke(run_args(world, "casp-v1", "v1b")).exit_code == EXIT_PREREG_REFUSED
    assert invoke(run_args(world, "casp-v1", "v1c", "--dev")).exit_code == 0  # --dev bypasses


def test_a_counted_look_must_cover_the_whole_set(world: World) -> None:
    subset = invoke(run_args(world, "casp-v1", "v1s", "--task-id", "casp-v1-01"))
    assert subset.exit_code == EXIT_USAGE and "whole casp-v1 set" in subset.stderr
    assert not run_dir(world, "v1s").exists()
    dev = invoke(run_args(world, "casp-v1", "v1s", "--task-id", "casp-v1-01", "--dev"))
    assert dev.exit_code == 0, dev.output + dev.stderr


def test_casp_dev_runs_are_unrestricted(world: World) -> None:
    for run_id in ("d1", "d2", "d3"):
        assert invoke(run_args(world, "casp-dev", run_id)).exit_code == 0
    assert not list(world.settings.runs_dir.glob("casp-*/prereg.json"))


def test_the_ledger_is_append_only(world: World) -> None:
    assert invoke(run_args(world, "casp-v1", "v1a")).exit_code == 0
    path = run_dir(world, "v1a") / "prereg.json"
    before = json.loads(path.read_text())
    from robosearch.casp.runtime_dir import RunDirectory
    from robosearch.cli_casp import _write_prereg  # pyright: ignore[reportPrivateUsage]

    directory = RunDirectory.open(world.settings.runs_dir, "v1a")
    _write_prereg(
        directory,
        config=None,  # type: ignore[arg-type]
        loaded=None,  # type: ignore[arg-type]
        pins_registry="",
        prompt_sha256="",
        interpreter="",
        look={"event": "complete", "system": "X"},
    )
    after = json.loads(path.read_text())
    assert after["looks"][: len(before["looks"])] == before["looks"]
    assert len(after["looks"]) == len(before["looks"]) + 1
    assert {k: v for k, v in after.items() if k != "looks"} == {
        k: v for k, v in before.items() if k != "looks"
    }


# ----------------------------------------------------------------------------- single owner
def test_a_held_index_is_refused_with_exit_7_and_nothing_is_written(world: World) -> None:
    holder = LocalIndexBackendFactory()(uri_from_local_path(world.index_path), _mock_manifest())
    try:
        result = invoke(run_args(world, "casp-dev", "busy1"))
        replay_like = invoke(["replay", "--run-id", "busy1"])
    finally:
        holder.close()
    assert result.exit_code == EXIT_INDEX_BUSY, result.output
    assert "index busy: stop the API server or the agent run" in result.stderr
    assert not run_dir(world, "busy1").exists()
    assert replay_like.exit_code == 1  # no such run: the busy check is for runs that exist
    # once released the same command works
    assert invoke(run_args(world, "casp-dev", "busy1")).exit_code == 0
    busy_replay_holder = LocalIndexBackendFactory()(
        uri_from_local_path(world.index_path), _mock_manifest()
    )
    try:
        replay = invoke(["replay", "--run-id", "busy1", "--mock"])
    finally:
        busy_replay_holder.close()
    assert replay.exit_code == EXIT_INDEX_BUSY


def test_the_environment_of_the_tests_is_hermetic() -> None:
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


def test_an_abandoned_search_that_keeps_running_stops_the_run_with_the_incomplete_exit(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No later task may share the orchestrator with a thread abandoned at a deadline."""
    import dataclasses
    import threading

    from robosearch import cli_casp
    from robosearch.casp import runtime

    release = threading.Event()
    worker = threading.Thread(target=lambda: release.wait(10.0), daemon=True)
    worker.start()
    real = runtime.execute_policy

    def with_live_thread(*args: Any, **kwargs: Any) -> Any:
        run = real(*args, **kwargs)
        return dataclasses.replace(run, abandoned_threads_alive=1, abandoned_threads=(worker,))

    monkeypatch.setattr(runtime, "execute_policy", with_live_thread)
    monkeypatch.setattr(cli_casp, "ABANDONED_WAIT_SEC", 0.05)
    try:
        result = invoke(run_args(world, "casp-dev", "dev-abandon"))
    finally:
        release.set()
        worker.join(2.0)
    assert result.exit_code == EXIT_INCOMPLETE, result.output
    assert "abandoned at the deadline still run" in result.stdout
    assert "results stored: 1/2" in result.stdout  # the second task never started
    # a thread that ended: the run goes on
    done = threading.Thread(target=lambda: None)
    done.start()
    done.join()

    def with_ended_thread(*args: Any, **kwargs: Any) -> Any:
        run = real(*args, **kwargs)
        return dataclasses.replace(run, abandoned_threads_alive=1, abandoned_threads=(done,))

    monkeypatch.setattr(runtime, "execute_policy", with_ended_thread)
    again = invoke(run_args(world, "casp-dev", "dev-abandon"))
    assert again.exit_code == 0, again.output
    assert "resumed (skipped): 1" in again.stdout
