"""Embedding-options digest (RV-2 A-M3): prefixes and pooling change the index identity."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from robosearch.pipeline._embed.integrity import EMBEDDING_OPTION_KEYS, embedding_options_digest
from robosearch.pipeline._index.sidecar import (
    SIDECAR_FILE_NAME,
    read_embedding_options_digest,
    write_sidecar,
)
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.embedders import embedding_options_digest as exported_digest
from robosearch.pipeline.indexer import IndexBuildMismatchError, index_run
from robosearch.providers.base import Provider
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.settings import ProvidersConfig
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, make_lake

pytestmark = pytest.mark.unit

BASE: dict[str, dict[str, Any]] = {
    "text_embed": {"query_prefix": "query: ", "document_prefix": "passage: ", "batch_size": 32},
    "video_embed": {"batch_size": 16},
    "ts_embed": {"artifact": "configs/pipeline/ts_summary.json"},
}


def _with(task: str, **extra: Any) -> dict[str, dict[str, Any]]:
    out = {t: dict(v) for t, v in BASE.items()}
    out[task].update(extra)
    return out


def test_digest_is_a_stable_sha256_independent_of_key_order() -> None:
    d = embedding_options_digest(BASE)
    assert len(d) == 64 and int(d, 16) >= 0
    assert d == embedding_options_digest(BASE)
    reordered = {
        "ts_embed": dict(reversed(list(BASE["ts_embed"].items()))),
        "text_embed": dict(reversed(list(BASE["text_embed"].items()))),
        "video_embed": dict(BASE["video_embed"]),
    }
    assert embedding_options_digest(reordered) == d
    # pinned value: the digest must not drift between releases (the query side recomputes it)
    expected = hashlib.sha256(
        json.dumps(
            {"text_embed": {"document_prefix": "passage: ", "query_prefix": "query: "}},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    assert d == expected
    assert exported_digest is embedding_options_digest  # exported by pipeline.embedders too


@pytest.mark.parametrize(
    ("task", "key", "value"),
    [
        ("text_embed", "query_prefix", "q: "),
        ("text_embed", "document_prefix", "p: "),
        ("text_embed", "pooling", "cls"),
        ("text_embed", "backend", "transformers"),
        ("text_embed", "max_seq_length", 128),
        ("video_embed", "query_prefix", "a photo of "),
        ("video_embed", "text_max_length", 64),
        ("video_embed", "text_padding", "max_length"),
        ("ts_embed", "window_len", 50),
        ("ts_embed", "sample_rate_hz", 25.0),
        ("ts_embed", "channels", 8),
    ],
)
def test_changing_an_embedding_affecting_option_changes_the_digest(
    task: str, key: str, value: Any
) -> None:
    assert key in EMBEDDING_OPTION_KEYS[task]
    assert embedding_options_digest(_with(task, **{key: value})) != embedding_options_digest(BASE)


@pytest.mark.parametrize(
    ("task", "key", "value"),
    [
        ("text_embed", "batch_size", 8),
        ("text_embed", "allow_download", True),
        ("text_embed", "device", "mps"),
        ("video_embed", "batch_size", 4),
        ("ts_embed", "artifact", "somewhere/else.json"),
        ("ts_embed", "batch_size", 2),
    ],
)
def test_performance_and_placement_options_do_not_change_the_digest(
    task: str, key: str, value: Any
) -> None:
    assert embedding_options_digest(_with(task, **{key: value})) == embedding_options_digest(BASE)


def test_other_tasks_and_missing_tasks_are_ignored() -> None:
    d = embedding_options_digest(BASE)
    extra = {**BASE, "captioner": {"query_prefix": "ignored"}, "router_llm": {"pooling": "cls"}}
    assert embedding_options_digest(extra) == d
    assert embedding_options_digest({}) == embedding_options_digest({"text_embed": {}})
    assert embedding_options_digest({}) != d
    only_text = {"text_embed": BASE["text_embed"]}
    assert embedding_options_digest(only_text) == d  # the other two have no whitelisted keys


def test_a_providers_config_and_the_equivalent_mapping_agree(tmp_path: Path) -> None:
    cfg = make_lake(tmp_path, 1, rendered=()).settings.load_providers()
    as_mapping = {t: cfg.get(t).extra for t in ("text_embed", "video_embed", "ts_embed")}
    assert embedding_options_digest(cfg) == embedding_options_digest(as_mapping)
    changed = _swap_text_extra(cfg, query_prefix="other: ")
    assert embedding_options_digest(changed) != embedding_options_digest(cfg)
    batch = _swap_text_extra(cfg, batch_size=3)
    assert embedding_options_digest(batch) == embedding_options_digest(cfg)


def test_non_json_values_are_rejected_not_hashed_by_repr() -> None:
    with pytest.raises(TypeError):
        embedding_options_digest({"text_embed": {"query_prefix": object()}})


def _swap_text_extra(cfg: ProvidersConfig, **extra: Any) -> ProvidersConfig:
    row = cfg.text_embed.model_copy(update={"extra": {**cfg.text_embed.extra, **extra}})
    return cfg.model_copy(update={"text_embed": row})


# --------------------------------------------------------------------------------- indexer
def _providers() -> dict[str, Provider]:
    return {
        "text_embed": MockTextEmbedder(48),
        "ts_embed": MockTSEmbedder(32),
        "video_embed": MockImageTextEmbedder(64),
    }


@pytest.fixture
def annotated(tmp_path: Path) -> TinyLake:
    tiny = make_lake(tmp_path, 3, rendered=(0,))
    annotate_run(RUN_ID, settings=tiny.settings)
    return tiny


def _index(tiny: TinyLake, cfg: ProvidersConfig, **kw: Any) -> Any:
    return index_run(
        RUN_ID,
        index_name="opt",
        settings=tiny.settings,
        providers=_providers(),
        providers_config=cfg,
        **kw,
    )


def test_the_sidecar_records_the_digest_beside_the_manifest(annotated: TinyLake) -> None:
    cfg = annotated.settings.load_providers()
    assert _index(annotated, cfg).ok
    path = annotated.settings.index_dir / "opt"
    assert (path / "index_manifest.json").is_file() and (path / SIDECAR_FILE_NAME).is_file()
    assert read_embedding_options_digest(path) == embedding_options_digest(cfg)
    assert not [p for p in path.iterdir() if p.name.endswith(".tmp")]
    manifest = json.loads((path / "index_manifest.json").read_text())
    assert "embedding_options_sha256" not in manifest  # the manifest schema is unchanged


def test_changed_prefix_makes_the_index_stale_but_batch_size_does_not(annotated: TinyLake) -> None:
    cfg = annotated.settings.load_providers()
    first = _index(annotated, cfg)
    assert first.ok and first.indexed == 3
    again = _index(annotated, _swap_text_extra(cfg, batch_size=1))  # performance knob only
    assert again.ok and again.skipped_done == 3 and again.indexed == 0
    prefixed = _swap_text_extra(cfg, query_prefix="other: ")
    with pytest.raises(IndexBuildMismatchError, match="rebuild"):
        _index(annotated, prefixed)
    rebuilt = _index(annotated, prefixed, rebuild=True)  # full re-embed from the lake
    assert rebuilt.ok and rebuilt.indexed == 3 and rebuilt.skipped_done == 0
    path = annotated.settings.index_dir / "opt"
    assert read_embedding_options_digest(path) == embedding_options_digest(prefixed)
    assert _index(annotated, prefixed).skipped_done == 3


def test_a_digest_mismatch_is_caught_even_without_the_ledger(annotated: TinyLake) -> None:
    cfg = annotated.settings.load_providers()
    _index(annotated, cfg)
    shutil.rmtree(annotated.settings.runs_dir / "index-opt")  # ledger lost, index kept
    with pytest.raises(IndexBuildMismatchError, match="embedding options"):
        _index(annotated, _swap_text_extra(cfg, document_prefix="doc: "))


def test_an_index_without_a_sidecar_is_accepted_and_gets_one(annotated: TinyLake) -> None:
    cfg = annotated.settings.load_providers()
    _index(annotated, cfg)
    path = annotated.settings.index_dir / "opt"
    (path / SIDECAR_FILE_NAME).unlink()
    assert read_embedding_options_digest(path) is None
    assert _index(annotated, cfg).skipped_done == 3
    assert read_embedding_options_digest(path) == embedding_options_digest(cfg)


def test_sidecar_reader_and_writer(tmp_path: Path) -> None:
    assert read_embedding_options_digest(tmp_path / "missing") is None
    write_sidecar(tmp_path / "idx", "ab" * 32)
    assert read_embedding_options_digest(tmp_path / "idx") == "ab" * 32
    (tmp_path / "idx" / SIDECAR_FILE_NAME).write_text("[1]", encoding="utf-8")
    assert read_embedding_options_digest(tmp_path / "idx") is None
    (tmp_path / "idx" / SIDECAR_FILE_NAME).write_text("{not json", encoding="utf-8")
    assert read_embedding_options_digest(tmp_path / "idx") is None


def test_the_ledger_identity_alone_also_refuses_changed_options(annotated: TinyLake) -> None:
    """No sidecar (an older index): the ledger identity still carries the digest."""
    cfg = annotated.settings.load_providers()
    _index(annotated, cfg)
    (annotated.settings.index_dir / "opt" / SIDECAR_FILE_NAME).unlink()
    with pytest.raises(IndexBuildMismatchError, match="another configuration"):
        _index(annotated, _swap_text_extra(cfg, query_prefix="other: "))
