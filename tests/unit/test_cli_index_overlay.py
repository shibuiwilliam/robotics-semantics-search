"""``robosearch index --caption-overlay er:<partition>`` (ADR-0023 A-23, task P7-K1c).

Hermetic: the option parsing and the exit codes run against a recorder that stands for
``pipeline.er_caption.run_caption_overlay``; the end-to-end cases build the tiny physical lake of
``tests/unit/pipeline/test_annotator_support.py`` with the scripted captioner of
``test_er_caption.py`` and mock-tier embedders written to a providers file. No network, no key, no
model weights; ``ApiGuard`` is made unconstructible to prove the command never reaches the API.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.cli import app
from robosearch.pipeline import er_caption as ec
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.indexer import IndexReport
from robosearch.pipeline.vlm_captioner import LakeKeyframeMedia
from robosearch.providers.api_guard import ApiGuard
from robosearch.settings import clear_settings_cache, get_settings
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, make_lake
from tests.unit.pipeline.test_er_caption import ScriptedCaptioner

pytestmark = pytest.mark.unit

runner = CliRunner()
PID = "gemini-robotics-er-2-preview__er-cap-v1__0123abcd"
MOCK_PROVIDERS = """\
text_embed: {tier: mock, provider: mock, dims: 48}
video_embed: {tier: mock, provider: mock, dims: 64}
ts_embed: {tier: mock, provider: mock, dims: 32}
captioner: {tier: mock, provider: mock}
router_llm: {tier: mock, provider: mock}
judge: {tier: mock, provider: mock}
"""


def use_mock_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A providers file with mock-tier embedders (dims of the pipeline tests); no key, no model."""
    path = tmp_path / "providers-mock.yaml"
    path.write_text(MOCK_PROVIDERS, encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(path))
    clear_settings_cache()


def build_lake(tmp_path: Path) -> TinyLake:
    """The tiny lake (4 episodes, 3 rendered, 12 event_phase segments) in the test data dir."""
    tiny = make_lake(tmp_path, 4, rendered=(0, 1, 2))
    assert tiny.settings.data_dir == get_settings().data_dir
    annotate_run(RUN_ID, settings=tiny.settings)
    return tiny


def stage_captions(tiny: TinyLake) -> str:
    """Store the scripted captions (6 good, 6 contradicting) and return the partition id."""
    report = ec.run_caption_annotation(
        tiny.lake,
        ScriptedCaptioner(),
        ec.select_caption_segments(tiny.lake, tiny.ids),
        ec.LakeCaptionEvents(tiny.lake),
        LakeKeyframeMedia(tiny.lake),
    )
    return report.partition_id


def index(*args: str) -> Any:
    return runner.invoke(app, ["index", "--run-id", RUN_ID, *args])


# ============================================================================== option parsing
class Overlay:
    """A recorder standing for ``run_caption_overlay`` (the pipeline function has its own tests)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.kwargs: list[dict[str, Any]] = []
        self.raises: Exception | None = None
        monkeypatch.setattr(ec, "run_caption_overlay", self)

    def __call__(self, run_id: str, **kwargs: Any) -> ec.OverlayRunReport:
        self.kwargs.append({"run_id": run_id, **kwargs})
        if self.raises is not None:
            raise self.raises
        name = kwargs["index_name"]
        return ec.OverlayRunReport(
            index=IndexReport(
                index_name=name,
                run_id=run_id,
                annotation_config_sha256="cd" * 32,
                vector_fields={"text_emb": "m@rev"},
                episodes_total=3,
                episodes_annotated=3,
                indexed=3,
                docs_in_index=12,
                segments_fed=12,
                vectors_by_field={"text_emb": 12},
                index_bytes=2048,
                wall_sec=0.5,
            ),
            apply=ec.ApplyReport(6, 6, 0, 0, 0, 6, 0),
            identity={"kind": "er_caption", "partition_id": kwargs["partition_id"], "captions": 6},
            resumed=bool(kwargs.get("resume")),
        )


@pytest.fixture
def overlay(monkeypatch: pytest.MonkeyPatch) -> Overlay:
    return Overlay(monkeypatch)


def test_the_overlay_is_a_new_index_named_after_the_run_and_prints_the_identity(
    overlay: Overlay,
) -> None:
    result = index("--caption-overlay", f"er:{PID}")
    assert result.exit_code == 0, result.output
    [kw] = overlay.kwargs
    assert kw["run_id"] == RUN_ID and kw["partition_id"] == PID
    assert kw["index_name"] == f"{RUN_ID}-er" and kw["base_index_name"] == RUN_ID
    assert (kw["rebuild"], kw["resume"], kw["adopt_unmarked"]) == (False, False, False)
    assert f"index name={RUN_ID}-er run_id={RUN_ID}" in result.stdout
    assert "caption overlay: 6 of 6 accepted caption(s) applied" in result.stdout
    assert f'"partition_id": "{PID}"' in result.stdout and '"captions": 6' in result.stdout


def test_the_flags_reach_the_driver_and_json_carries_report_apply_and_identity(
    overlay: Overlay,
) -> None:
    result = index(
        "--caption-overlay", f"er:{PID}", "--index-name", "my-er", "--rebuild",
        "--resume-overlay", "--json",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    kw = overlay.kwargs[0]
    assert kw["index_name"] == "my-er" and kw["rebuild"] is True and kw["resume"] is True
    payload = json.loads(result.stdout)
    assert set(payload) == {"index", "apply", "identity", "resumed"}
    assert payload["index"]["index_name"] == "my-er" and payload["apply"]["overlaid"] == 6
    assert payload["identity"]["partition_id"] == PID and payload["resumed"] is True
    adopt = index("--caption-overlay", f"er:{PID}", "--adopt-unmarked")
    assert adopt.exit_code == 0 and overlay.kwargs[1]["adopt_unmarked"] is True


@pytest.mark.parametrize(
    "argv",
    [
        ["--caption-overlay", "abc"],  # no prefix
        ["--caption-overlay", "gemini:abc"],  # another prefix
        ["--caption-overlay", "er:"],  # empty id
        ["--caption-overlay", "er:../../x"],  # a path, never an id
        ["--caption-overlay", "er:not-a-partition"],  # malformed id
        ["--resume-overlay"],  # overlay flags need the overlay
        ["--adopt-unmarked"],
        ["--caption-overlay", f"er:{PID}", "--resume-overlay", "--adopt-unmarked"],
        ["--caption-overlay", f"er:{PID}", "--backend", "vespa"],  # the overlay is local only
        ["--caption-overlay", f"er:{PID}", "--index-name", RUN_ID],  # the base index name
        ["--caption-overlay", f"er:{PID}", "--index-name", "bad name!"],
    ],
)
def test_a_malformed_overlay_request_is_a_usage_error_and_runs_nothing(
    overlay: Overlay, argv: list[str]
) -> None:
    result = index(*argv)
    assert result.exit_code == 2, result.output
    assert overlay.kwargs == []


def test_overlay_and_schema_errors_exit_2_and_other_index_failures_keep_exit_1(
    overlay: Overlay,
) -> None:
    overlay.raises = ec.CaptionOverlayError("partition x has prompt version 'y', not 'er-cap-v1'")
    refused = index("--caption-overlay", f"er:{PID}")
    assert refused.exit_code == 2 and "CaptionOverlayError" in refused.stderr
    assert "prompt version" in refused.stderr and "Traceback" not in refused.output
    overlay.raises = ec.CaptionSchemaError("the registered caption model is not the partition's")
    assert index("--caption-overlay", f"er:{PID}").exit_code == 2
    from robosearch.pipeline.indexer import IndexBuildMismatchError

    overlay.raises = IndexBuildMismatchError("embedding options changed")
    mismatch = index("--caption-overlay", f"er:{PID}")
    assert mismatch.exit_code == 1 and "--rebuild" in mismatch.stderr


def test_the_option_help_says_it_loads_the_embedder_and_never_calls_the_api() -> None:
    out = runner.invoke(app, ["index", "--help"], terminal_width=200).output
    flat = " ".join(out.split())
    for flag in ("--caption-overlay", "--resume-overlay", "--adopt-unmarked"):
        assert flag in flat
    assert "scripts/heavy_lock.py" in flat and "never calls the API" in flat


# ============================================================================ regression
def test_index_without_the_option_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, overlay: Overlay
) -> None:
    seen: list[dict[str, Any]] = []

    def fake_index_run(run_id: str, **kwargs: Any) -> IndexReport:
        seen.append({"run_id": run_id, **kwargs})
        return IndexReport(
            index_name=kwargs["index_name"],
            run_id=run_id,
            annotation_config_sha256="cd" * 32,
            vector_fields={"text_emb": "m@rev"},
            episodes_total=3,
            episodes_annotated=3,
            skipped_done=3,
            docs_in_index=30,
            vectors_by_field={"text_emb": 30},
            index_bytes=2048,
            wall_sec=0.5,
        )

    monkeypatch.setattr("robosearch.pipeline.indexer.index_run", fake_index_run)
    result = index()
    assert result.exit_code == 0, result.output
    assert overlay.kwargs == []  # the overlay driver is not reached
    [kw] = seen
    assert kw["index_name"] == RUN_ID and kw["rebuild"] is False
    assert "caption overlay" not in result.stdout and "overlay identity" not in result.stdout
    as_json = index("--json")
    assert set(json.loads(as_json.stdout)) >= {"index_name", "run_id", "docs_in_index"}
    named = index("--index-name", "plain-name", "--rebuild")
    assert named.exit_code == 0 and seen[-1]["index_name"] == "plain-name"
    assert seen[-1]["rebuild"] is True


# ============================================================================ end to end
@pytest.fixture
def no_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constructing the API guard fails the test: the overlay build never reaches the API."""

    def refuse(self: ApiGuard, *args: object, **kwargs: object) -> None:
        raise AssertionError("the overlay build must not construct an ApiGuard")

    monkeypatch.setattr(ApiGuard, "__init__", refuse)
    assert not get_settings().allow_api


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_overlay_index_is_built_from_the_stored_records_without_any_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_api: None
) -> None:
    tiny = build_lake(tmp_path)
    pid = stage_captions(tiny)
    use_mock_providers(tmp_path, monkeypatch)
    annotations = {
        e: sha(Path(str(tiny.lake.episode_dir(e)).removeprefix("file://"), "annotation.json"))
        for e in tiny.ids
    }
    result = index("--caption-overlay", f"er:{pid}", "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["index"]["index_name"] == f"{RUN_ID}-er"
    assert payload["apply"]["overlaid"] == 6 and payload["apply"]["requested"] == 6
    identity = payload["identity"]
    assert identity["partition_id"] == pid and identity["prompt_version"] == "er-cap-v1"
    assert identity["post_check"]["accepted"] == 6 and identity["post_check"]["rejected"] == 6
    assert identity["status"] == "complete" and identity["text_reembedded"] is True
    settings = get_settings()
    path = settings.index_dir / f"{RUN_ID}-er"
    sidecar = json.loads((path / "index_build.json").read_text(encoding="utf-8"))
    assert sidecar["er_caption_overlay"] == identity
    assert not (settings.index_dir / RUN_ID).exists()  # the base index is never created here
    assert not (path / ec.START_MARKER_FILE).exists()
    for e, digest in annotations.items():  # no annotation file is written
        assert digest == sha(
            Path(str(tiny.lake.episode_dir(e)).removeprefix("file://"), "annotation.json")
        )
    # the same command again changes nothing (idempotent), and prints the identity in text mode
    before = sha(path / "index_build.json")
    again = index("--caption-overlay", f"er:{pid}")
    assert again.exit_code == 0, again.output
    assert "overlay identity:" in again.stdout and "caption overlay: 0 of 6" in again.stdout
    assert sha(path / "index_build.json") == before


def test_an_existing_index_without_an_overlay_identity_is_refused_until_adopted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_api: None
) -> None:
    tiny = build_lake(tmp_path)
    pid = stage_captions(tiny)
    use_mock_providers(tmp_path, monkeypatch)
    assert index("--index-name", "plain-copy").exit_code == 0  # a base index under another name
    refused = index("--caption-overlay", f"er:{pid}", "--index-name", "plain-copy")
    assert refused.exit_code == 2, refused.output
    assert "no ER caption overlay identity" in refused.stderr
    wrong_marker = index(
        "--caption-overlay", f"er:{pid}", "--index-name", "plain-copy", "--resume-overlay"
    )
    assert wrong_marker.exit_code == 2 and "start marker" in wrong_marker.stderr
    adopted = index(
        "--caption-overlay", f"er:{pid}", "--index-name", "plain-copy", "--adopt-unmarked"
    )
    assert adopted.exit_code == 0, adopted.output
    assert "caption overlay: 6 of 6" in adopted.stdout
    rebuilt = index("--caption-overlay", f"er:{pid}", "--index-name", "plain-copy", "--rebuild")
    assert rebuilt.exit_code == 0 and "(rebuilt)" in rebuilt.stdout


def test_a_partition_of_another_prompt_version_or_without_records_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_api: None
) -> None:
    build_lake(tmp_path)
    use_mock_providers(tmp_path, monkeypatch)
    missing = index("--caption-overlay", f"er:{PID}")
    assert missing.exit_code == 2, missing.output
    assert "has no record" in missing.stderr
    assert not (get_settings().index_dir / f"{RUN_ID}-er" / "index_manifest.json").exists()
    other_version = index("--caption-overlay", "m__er-agent-v1__0123abcd")
    assert other_version.exit_code == 2
