"""Vespa application package: layouts, deterministic rendering and deployment (ADR-0014).

Hermetic: the config server is replaced by an in-memory fake behind the single HTTP function of
``index/_vespa/deploy.py``; no socket is opened.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from robosearch.index._vespa import app, deploy, layout
from robosearch.index._vespa.layout import VectorLayout
from robosearch.schemas import IndexUnavailableError, feature_names, native_model_key
from tests.integration.contract_support import (
    base_manifest,
    drop_vector_field,
    replace_vector_field,
)

pytestmark = pytest.mark.unit

TODAY = date(2026, 11, 30)
TEST = VectorLayout(16, 8, 8, 8, 8)
PROD = VectorLayout(768, 768, 768, 80, 0)
KEY = native_model_key("some model")
CFG = "http://127.0.0.1:1"
QRY = "http://127.0.0.1:2"


IMPORTER_KEYS: dict[str, Any] = {
    "objective": "lambdarank",
    "tree_info": [],
    "pandas_categorical": None,
}


def model_json(names: list[str] | None = None) -> bytes:
    used = names if names is not None else [f"ltr_{n}" for n in feature_names()]
    return json.dumps({"feature_names": used, **IMPORTER_KEYS}).encode()


def text(files: dict[str, bytes], path: str) -> str:
    return files[path].decode("utf-8")


# ------------------------------------------------------------------------------------ layout
def test_layout_from_manifest_and_schema_name_roundtrip() -> None:
    assert VectorLayout.from_manifest(base_manifest()) == TEST
    assert TEST.schema_name == "segment_t16_w8_p8_c8_r8"
    assert VectorLayout.from_schema_name(TEST.schema_name) == TEST
    assert PROD.schema_name == "segment_t768_w768_p768_c80_r0"
    assert VectorLayout.from_schema_name(PROD.schema_name) == PROD
    without = drop_vector_field(base_manifest(), "motion_sensor_emb_robot")
    assert VectorLayout.from_manifest(without) == VectorLayout(16, 8, 8, 8, 0)


@pytest.mark.parametrize(
    "name",
    [
        "robosearch_meta",
        "robosearch_placeholder",
        "segment_t016_w8_p8_c8_r8",  # a second spelling of one layout would break the bijection
        "segment_t16_w8_p8_c8",
        "segment_t16_w8_p8_c8_r8_x",
        "segment_t-1_w8_p8_c8_r8",
        "Segment_t16_w8_p8_c8_r8",
        "segment_t16_w8_p8_c8_r8\n",
    ],
)
def test_layout_refuses_foreign_schema_names(name: str) -> None:
    with pytest.raises(ValueError):
        VectorLayout.from_schema_name(name)


def test_layout_parse_command_line_form() -> None:
    assert VectorLayout.parse("16,8,8,8,8") == TEST
    assert VectorLayout.parse("768,768,768,80,0") == PROD
    for bad in ("16,8,8,8", "16,8,8,8,8,8", "16,8,8,8,x", "16,8,8,8,-1", "", "016,8,8,8,8"):
        with pytest.raises(ValueError):
            VectorLayout.parse(bad)
    with pytest.raises(ValueError):
        VectorLayout(-1, 0, 0, 0, 0)


def test_layout_covers_declared_fields_exactly() -> None:
    manifest = base_manifest()
    assert TEST.covers(manifest)
    without = drop_vector_field(manifest, "motion_sensor_emb_robot")
    assert TEST.covers(without)  # undeclared fields may be anything
    assert VectorLayout(16, 8, 8, 8, 0).covers(without)
    assert not VectorLayout(16, 8, 8, 8, 0).covers(manifest)  # declared but absent
    assert not TEST.covers(replace_vector_field(manifest, "video_emb_third_person", dims=9))
    assert TEST.dims_by_field == {
        "text_emb": 16,
        "video_emb_wrist": 8,
        "video_emb_third_person": 8,
        "motion_sensor_emb_canonical": 8,
        "motion_sensor_emb_robot": 8,
    }


# ------------------------------------------------------------------------------------ render
def test_render_is_deterministic_and_complete() -> None:
    models = {KEY: model_json()}
    first = app.render_application([TEST, PROD], models, today=TODAY)
    second = app.render_application([PROD, TEST, TEST], models, today=date(2027, 1, 1))
    assert first == second, "order, duplicates and the date do not matter without an override"
    assert set(first) == {
        "services.xml",
        "hosts.xml",
        "schemas/robosearch_meta.sd",
        f"schemas/{TEST.schema_name}.sd",
        f"schemas/{PROD.schema_name}.sd",
        f"models/{KEY}.json",
        "search/query-profiles/default.xml",
    }
    assert first[f"models/{KEY}.json"] == models[KEY]
    for path, data in first.items():
        assert "$" not in data.decode("utf-8"), f"unresolved placeholder in {path}"


def test_render_services_and_query_profile() -> None:
    files = app.render_application([TEST], today=TODAY)
    services = text(files, "services.xml")
    assert '<content id="robosearch"' in services and '<container id="default"' in services
    declared = re.findall(r'<document type="([a-z0-9_]+)" mode="index"/>', services)
    assert declared == ["robosearch_meta", TEST.schema_name]
    assert "robosearch_placeholder" not in services
    profile = text(files, "search/query-profiles/default.xml")
    assert '<field name="maxHits">1000000</field>' in profile
    assert '<field name="maxOffset">1000000</field>' in profile
    assert '<field name="maxQueryItems">1000000</field>' in profile


def test_render_override_only_on_request_with_a_near_date() -> None:
    assert "validation-overrides.xml" not in app.render_application([TEST], today=TODAY)
    files = app.render_application([TEST], allow_schema_removal=True, today=TODAY)
    override = text(files, "validation-overrides.xml")
    assert '<allow until="2026-12-07">schema-removal</allow>' in override
    assert "content-cluster-removal" not in override


def test_render_schema_vector_fields_follow_the_layout() -> None:
    sd = app.render_schema(VectorLayout(16, 0, 0, 8, 0), ())
    assert "field vec_text_emb type tensor<float>(x[16])" in sd
    assert "field vec_motion_sensor_emb_canonical type tensor<float>(x[8])" in sd
    assert "field has_text_emb type bool" in sd
    for absent in ("video_emb_wrist", "video_emb_third_person", "motion_sensor_emb_robot"):
        assert absent not in sd


def test_render_schema_rank_profiles() -> None:
    sd = app.render_schema(TEST, ())
    profiles = re.findall(r"rank-profile ([a-z0-9_]+)", sd)
    assert profiles == [
        layout.PROFILE_UNRANKED,
        layout.PROFILE_BM25F,
        layout.PROFILE_SAX,
        *[layout.ann_profile(f) for f in layout.VECTOR_FIELD_NAMES],
        layout.PROFILE_PARAM,
    ]
    assert layout.PARAM_BOOST_SLOTS == 16
    assert "query(w15)" in sd and "query(w16)" not in sd
    assert "match-features: comp_task comp_events comp_caption comp_entities" in sd
    # string attributes used by filters and sorting are exact
    assert re.search(
        r"field c_segment_id type string \{[^}]*match: cased[^}]*fast-search", sd, re.DOTALL
    )
    for name in layout.LEXICAL_FIELD_NAMES:
        block = re.search(rf"field lex_{name} type string \{{([^}}]*)\}}", sd)
        assert block is not None
        assert "stemming: none" in block[1] and "normalizing: none" in block[1]


def test_render_models_add_a_native_profile_to_every_segment_schema() -> None:
    other = native_model_key("another model")
    files = app.render_application(
        [TEST, PROD], {KEY: model_json(), other: model_json()}, today=TODAY
    )
    for lay in (TEST, PROD):
        sd = text(files, f"schemas/{lay.schema_name}.sd")
        for key in (KEY, other):
            assert f"rank-profile native_{key} " in sd
            assert f'lightgbm("{key}.json")' in sd
        for name in feature_names():
            assert f"query(x_{name}) tensor<double>(d{{}})" in sd
            assert f"function ltr_{name}()" in sd
    assert "native_" not in text(files, "schemas/robosearch_meta.sd")


@pytest.mark.parametrize(
    ("key", "data", "match"),
    [
        ("model", model_json(), "model key"),
        ("m_0123456789AB", model_json(), "model key"),
        ("m_0123456789ab/../x", model_json(), "model key"),
        (KEY, b"not json", "JSON"),
        (KEY, b"[1, 2]", "object"),
        (
            KEY,
            json.dumps({"objective": "x", "tree_info": [], "pandas_categorical": []}).encode(),
            "feature_names",
        ),
        (KEY, model_json(["bm25_caption"]), "feature_names"),
        (KEY, model_json(["ltr_no_such_feature"]), "feature_names"),
        (KEY, model_json([]), "feature_names"),
    ],
)
def test_render_refuses_a_bad_model(key: str, data: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        app.render_application([TEST], {key: data}, today=TODAY)


@pytest.mark.parametrize("missing", sorted(IMPORTER_KEYS))
def test_render_refuses_a_model_the_server_cannot_import(missing: str) -> None:
    dump = json.loads(model_json())
    del dump[missing]
    with pytest.raises(ValueError, match=missing):
        app.render_application([TEST], {KEY: json.dumps(dump).encode()}, today=TODAY)


def test_segment_field_mapping_is_exposed_for_the_parity_test() -> None:
    mapping = layout.segment_field_mapping()
    assert mapping["params.task_type"][:2] == ("c_params__task_type", "boost_cat")
    assert "lex_task" in mapping["params.task_type"]


# ------------------------------------------------------------------------------------ deploy
class FakeVespa:
    """The part of the config server and query API that deployment uses."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = files
        self.generation = 1
        self.posts: list[dict[str, bytes]] = []
        self.reject: str | None = None
        self.converge_after = 0
        self.serving = True
        self.requests: list[tuple[str, str]] = []
        self.report_generation: int | None = None
        self.search_root: dict[str, Any] | None = None

    def __call__(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        content_type: str | None = None,
        timeout: float = 0.0,
    ) -> tuple[int, bytes]:
        parts = urlsplit(url)
        path = parts.path
        self.requests.append((method, url))
        if path.endswith("/prepareandactivate"):
            assert method == "POST" and content_type == "application/zip" and body is not None
            if self.reject is not None:
                msg = {"error-code": "INVALID_APPLICATION_PACKAGE", "message": self.reject}
                return 400, json.dumps(msg).encode()
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                posted = {n: z.read(n) for n in z.namelist()}
            self.posts.append(posted)
            self.files = posted
            self.generation += 1
            answer: dict[str, Any] = {
                "session-id": str(self.generation),
                "configChangeActions": {},
            }
            return 200, json.dumps(answer).encode()
        if path.endswith("/serviceconverge"):
            if self.converge_after > 0:
                self.converge_after -= 1
                return 200, json.dumps({"converged": False, "wantedGeneration": 0}).encode()
            generation = self.report_generation
            answer = {
                "converged": True,
                "wantedGeneration": self.generation if generation is None else generation,
            }
            return 200, json.dumps(answer).encode()
        if "/content/" in path:
            if self.files is None:
                return 404, b'{"error-code":"NOT_FOUND"}'
            rel = path.split("/content/", 1)[1]
            if rel == "":
                assert parse_qs(parts.query) == {"recursive": ["true"]}
                base = f"{CFG}{path}"
                dirs = {n.rsplit("/", 1)[0] + "/" for n in self.files if "/" in n}
                return 200, json.dumps([base + n for n in sorted([*self.files, *dirs])]).encode()
            if rel in self.files:
                return 200, self.files[rel]
            return 404, b'{"error-code":"NOT_FOUND"}'
        if path.endswith("/instance/default"):
            if self.files is None:
                return 404, b'{"error-code":"NOT_FOUND"}'
            return 200, json.dumps({"generation": self.generation}).encode()
        if path == "/search/":
            if not self.serving:
                return 400, b'{"root":{"errors":[{"message":"unknown source"}]}}'
            root = self.search_root or {"fields": {"totalCount": 0}, "coverage": {"full": True}}
            return 200, json.dumps({"root": root}).encode()
        if path.startswith("/document/v1/"):
            return (404 if self.serving else 503), b'{"id":"x"}'
        raise AssertionError(f"unexpected request {method} {url}")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeVespa]:
    server = FakeVespa()
    monkeypatch.setattr(deploy, "http_request", server)
    monkeypatch.setattr(deploy, "POLL_SEC", 0.0)
    yield server


def run(layouts: list[VectorLayout], **kw: Any) -> deploy.DeploymentReport:
    kw.setdefault("timeout_sec", 5.0)
    return deploy.deploy_application(layouts, config_url=CFG, query_url=QRY, **kw)


def placeholder_app() -> dict[str, bytes]:
    return {
        "services.xml": b"<services/>",
        "hosts.xml": b"<hosts/>",
        "schemas/robosearch_placeholder.sd": b"schema robosearch_placeholder {}",
        "validation-overrides.xml": b"<validation-overrides/>",
    }


def test_deploy_on_an_empty_server(fake: FakeVespa) -> None:
    report = run([TEST])
    assert report.deployed and report.schemas == ("robosearch_meta", TEST.schema_name)
    assert report.removed_schemas == () and report.models == ()
    assert "validation-overrides.xml" not in fake.posts[0]


def test_deploy_removes_the_placeholder_with_an_override(fake: FakeVespa) -> None:
    fake.files = placeholder_app()
    report = run([TEST])
    assert report.removed_schemas == ("robosearch_placeholder",)
    assert b"schema-removal" in fake.posts[0]["validation-overrides.xml"]


def test_second_identical_deploy_posts_nothing(fake: FakeVespa) -> None:
    fake.files = placeholder_app()
    run([TEST])
    again = run([TEST])
    assert not again.deployed and len(fake.posts) == 1
    assert again.schemas == ("robosearch_meta", TEST.schema_name)
    # a subset of the deployed layouts changes nothing either (union)
    assert not run([]).deployed and len(fake.posts) == 1


def test_deploy_is_the_union_with_what_is_deployed(fake: FakeVespa) -> None:
    run([TEST], models={KEY: model_json()})
    report = run([PROD])
    assert report.schemas == ("robosearch_meta", TEST.schema_name, PROD.schema_name)
    assert report.models == (KEY,)
    last = fake.posts[-1]
    assert last[f"models/{KEY}.json"] == model_json()
    assert f"native_{KEY}".encode() in last[f"schemas/{PROD.schema_name}.sd"]
    assert "validation-overrides.xml" not in last


def test_deploy_replaces_a_model_of_the_same_key(fake: FakeVespa) -> None:
    run([TEST], models={KEY: model_json()})
    changed = model_json(["ltr_bm25_caption"])
    assert run([], models={KEY: changed}).deployed
    assert fake.posts[-1][f"models/{KEY}.json"] == changed


@pytest.mark.parametrize(
    "extra",
    [
        {"schemas/somebody_else.sd": b"schema somebody_else {}"},
        {
            "schemas/somebody_else.sd": b"x",
            "schemas/robosearch_placeholder.sd": b"y",
        },
    ],
)
def test_deploy_refuses_to_drop_an_unknown_schema(fake: FakeVespa, extra: dict[str, bytes]) -> None:
    fake.files = {"services.xml": b"<services/>", **extra}
    with pytest.raises(ValueError, match="somebody_else"):
        run([TEST])
    assert fake.posts == []
    report = run([TEST], allow_schema_removal=True)
    assert "somebody_else" in report.removed_schemas
    assert b"schema-removal" in fake.posts[0]["validation-overrides.xml"]


def test_deploy_refuses_to_drop_an_unknown_model_file(fake: FakeVespa) -> None:
    fake.files = {"services.xml": b"<services/>", "models/hand.onnx": b"x"}
    with pytest.raises(ValueError, match=r"hand\.onnx"):
        run([TEST])
    assert fake.posts == []
    run([TEST], allow_schema_removal=True)
    assert "models/hand.onnx" not in fake.posts[0]


def test_a_deployed_model_that_became_unusable_blocks_until_removal_is_allowed(
    fake: FakeVespa,
) -> None:
    """A deployed model naming a feature that no longer exists cannot be rendered: it is never
    dropped silently, and it must not block deployment for good."""
    other = native_model_key("still good")
    run([TEST], models={KEY: model_json(), other: model_json()})
    assert fake.files is not None
    fake.files[f"models/{KEY}.json"] = model_json(["ltr_retired_feature"])
    with pytest.raises(ValueError, match=KEY):
        run([PROD])
    assert len(fake.posts) == 1
    report = run([PROD], allow_schema_removal=True)
    assert report.models == (other,) and report.removed_schemas == ()
    assert f"models/{KEY}.json" not in fake.posts[-1]
    # replacing it by a usable export of the same key needs no permission
    fake.files[f"models/{other}.json"] = model_json(["ltr_retired_feature"])
    assert run([], models={other: model_json()}).models == (other,)


def test_deploy_bad_model_posts_nothing(fake: FakeVespa) -> None:
    with pytest.raises(ValueError):
        run([TEST], models={KEY: b"{}"})
    assert fake.posts == []


def test_deploy_rejection_is_reported_without_the_url(fake: FakeVespa) -> None:
    fake.reject = f"Invalid application: bad schema, see {CFG}/x"
    with pytest.raises(IndexUnavailableError, match="bad schema") as info:
        run([TEST])
    assert "127.0.0.1" not in str(info.value)


def test_deploy_waits_for_convergence_and_serving(fake: FakeVespa) -> None:
    fake.converge_after = 3
    assert run([TEST]).deployed
    assert sum(u.endswith("/serviceconverge") for _, u in fake.requests) >= 4


@pytest.mark.parametrize("broken", ["converge", "serving"])
def test_deploy_timeout_is_an_error(fake: FakeVespa, broken: str) -> None:
    if broken == "converge":
        fake.converge_after = 10**9
    else:
        fake.serving = False
    with pytest.raises(IndexUnavailableError, match="did not become ready"):
        run([TEST], timeout_sec=0.05)


def test_deployed_names(fake: FakeVespa) -> None:
    assert deploy.deployed_layouts(config_url=CFG) == ()
    assert deploy.deployed_model_keys(config_url=CFG) == ()
    run([PROD, TEST], models={KEY: model_json()})
    assert deploy.deployed_layouts(config_url=CFG) == (TEST, PROD)
    assert deploy.deployed_model_keys(config_url=CFG) == (KEY,)


@pytest.mark.parametrize(
    "address",
    [
        "http://127.0.0.1:8080/search/?yql=x",
        "https://user@vespa.example.com:19071/application",
        "127.0.0.1:19071",
        "localhost:8080",
        "tcp/robosearch-vespa:19115/default",
        "vespa.internal.example:8080",
    ],
)
def test_scrub_removes_addresses(address: str) -> None:
    out = deploy.scrub(f"write failed at {address}: disk 52.2% full (limit 5.0%)")
    assert out == "write failed at <vespa>: disk 52.2% full (limit 5.0%)"


def test_unreachable_server_is_unavailable_and_names_no_endpoint() -> None:
    with pytest.raises(IndexUnavailableError) as info:
        deploy.deployed_layouts(config_url="http://127.0.0.1:1", timeout_sec=2.0)
    assert "127.0.0.1" not in str(info.value)


# ------------------------------------------------------------------ rendered content vs deployed
def test_render_vector_summaries_and_meta_owner() -> None:
    sd = app.render_schema(VectorLayout(16, 0, 0, 8, 0), ())
    for name in ("text_emb", "motion_sensor_emb_canonical"):
        block = re.search(
            rf"document-summary {layout.vector_summary(name)} \{{(.*?)\n  \}}", sd, re.S
        )
        assert block is not None, name
        assert "summary c_segment_id {}" in block[1] and f"summary vec_{name} {{}}" in block[1]
    assert "rs_vec_video_emb_wrist" not in sd
    meta = text(app.render_application([TEST], today=TODAY), "schemas/robosearch_meta.sd")
    assert re.search(r"field owner type string \{", meta)


def test_an_unchanged_deployment_has_no_stale_files(fake: FakeVespa) -> None:
    run([TEST], models={KEY: model_json()})
    assert deploy.stale_files(TEST, config_url=CFG) == ()


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        (f"schemas/{TEST.schema_name}.sd", b"sqrt(squared_norm)", b"squared_norm"),
        (f"schemas/{TEST.schema_name}.sd", b"match: cased", b"match: word"),
        ("schemas/robosearch_meta.sd", b"field owner", b"field other"),
        ("search/query-profiles/default.xml", b"1000000", b"400"),
    ],
)
def test_a_changed_deployed_file_is_stale_until_redeployed(
    fake: FakeVespa, path: str, old: bytes, new: bytes
) -> None:
    run([TEST])
    assert fake.files is not None and old in fake.files[path]
    fake.files[path] = fake.files[path].replace(old, new)
    assert deploy.stale_files(TEST, config_url=CFG) == (path,)
    assert run([TEST]).deployed
    assert deploy.stale_files(TEST, config_url=CFG) == ()


def test_missing_files_are_stale(fake: FakeVespa) -> None:
    run([TEST])
    assert fake.files is not None
    del fake.files["search/query-profiles/default.xml"]
    assert deploy.stale_files(TEST, config_url=CFG) == ("search/query-profiles/default.xml",)
    assert f"schemas/{PROD.schema_name}.sd" in deploy.stale_files(PROD, config_url=CFG)


# ------------------------------------------------------------------------------ readiness guards
def test_an_old_converged_generation_is_not_ready(fake: FakeVespa) -> None:
    """The services still report the previous, converged generation: not ready."""
    fake.report_generation = 1
    with pytest.raises(IndexUnavailableError, match="generation"):
        run([TEST], timeout_sec=0.05)


@pytest.mark.parametrize(
    "root",
    [
        {"fields": {"totalCount": 0}, "coverage": {"full": False}},
        {"fields": {"totalCount": 0}},
        {"fields": {"totalCount": 0}, "coverage": {"full": True}, "errors": [{"message": "x"}]},
    ],
)
def test_a_schema_without_full_coverage_is_not_ready(fake: FakeVespa, root: dict[str, Any]) -> None:
    fake.search_root = root
    with pytest.raises(IndexUnavailableError, match="does not answer"):
        run([TEST], timeout_sec=0.05)


# ------------------------------------------------------------------------------------ script
def _script() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "scripts" / "vespa_deploy.py"
    spec = importlib.util.spec_from_file_location("vespa_deploy_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_deploys_layouts_and_model_files(
    fake: FakeVespa, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / f"{KEY}.json"
    path.write_bytes(model_json())
    code = _script().main(["deploy", "--layout", "16,8,8,8,8", "--model", str(path)])
    out = capsys.readouterr().out
    assert code == 0
    summary = json.loads(out)
    assert summary["deployed"] is True and summary["models"] == [KEY]
    assert TEST.schema_name in summary["schemas"]
    assert "127.0.0.1" not in out


@pytest.mark.parametrize(
    "argv",
    [
        ["deploy", "--layout", "16,8"],
        ["deploy", "--layout", "16,8,8,8,8", "--model", "/nonexistent/m_0123456789ab.json"],
        ["deploy"],
    ],
)
def test_script_fails_cleanly(
    fake: FakeVespa, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    code = _script().main(argv)
    assert code != 0 and capsys.readouterr().err
    assert fake.posts == []


def test_script_model_file_name_must_be_the_key(
    fake: FakeVespa, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "model.json"
    path.write_bytes(model_json())
    code = _script().main(["deploy", "--layout", "16,8,8,8,8", "--model", str(path)])
    assert code != 0 and "m_<12 hex>.json" in capsys.readouterr().err
