"""Deployment of the application package over the config server API (ADR-0014).

A deployment replaces the whole application, so it deploys the UNION of what the server holds
(read from the config server content API) and what is asked for: a layout or a model is never
dropped implicitly. Deployment is an explicit step (``scripts/vespa_deploy.py``); the backend
only reads which layouts and models are deployed.

This is the only module of ``index/`` that uses ``urllib.request``. Proxies from the environment
are ignored, and no endpoint appears in an error message.
"""

from __future__ import annotations

import http.client
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Final, cast

from robosearch.schemas import NATIVE_MODEL_KEY_PATTERN, IndexUnavailableError

from .app import (
    OVERRIDE_FILE,
    QUERY_PROFILE_FILE,
    check_model,
    render_application,
    render_schema,
    schema_path,
)
from .layout import (
    META_NAMESPACE,
    META_SCHEMA,
    PLACEHOLDER_SCHEMA,
    VectorLayout,
    native_profile,
)

__all__ = [
    "DeploymentReport",
    "activate",
    "deploy_application",
    "deploy_command",
    "deployed_layouts",
    "deployed_model_keys",
    "deployed_schemas",
    "http_request",
    "scrub",
    "stale_files",
]

POLL_SEC: float = 1.0
"""Pause between readiness checks."""
_REQUEST_TIMEOUT_SEC: Final[float] = 60.0
_APPLICATION: Final[str] = (
    "/application/v2/tenant/default/application/default"
    "/environment/prod/region/default/instance/default"
)
_ACTIVATE: Final[str] = "/application/v2/tenant/default/prepareandactivate"
_ADDRESSES: Final[tuple[re.Pattern[str], ...]] = (
    # a URL, without the punctuation that follows it in a sentence
    re.compile(r"[a-z][a-z0-9+.-]*://[^\s'\"<>)\]]*[^\s'\"<>)\]:.,;]", re.IGNORECASE),
    re.compile(r"tcp/[\w.-]+:\d+(?:/[\w.-]+)*"),  # the server's internal RPC addresses
    re.compile(
        r"(?<![\w.])(?:(?:\d{1,3}\.){3}\d{1,3}|localhost|\[[0-9a-fA-F:]+\])(?::\d+)?(?![\w.])"
    ),
    re.compile(r"(?<![\w.])[A-Za-z][\w-]*(?:\.[\w-]+)+:\d{4,5}(?!\d)"),  # host.domain:port
)
_MODEL_FILE: Final[re.Pattern[str]] = re.compile(r"models/(.+)\.json")
_READY_DOC: Final[str] = "__robosearch_ready__"
_ZIP_TIME: Final[tuple[int, int, int, int, int, int]] = (2020, 1, 1, 0, 0, 0)


def scrub(message: str) -> str:
    """``message`` without URLs and addresses (endpoints are never persisted or logged)."""
    for pattern in _ADDRESSES:
        message = pattern.sub("<vespa>", message)
    return message


def deploy_command(layouts: Iterable[VectorLayout]) -> str:
    """The command line that deploys ``layouts`` (used in error messages)."""
    args = " ".join(f"--layout {lay.spec}" for lay in layouts)
    return f"uv run --no-sync python scripts/vespa_deploy.py deploy {args}"


_OPENER: Final[urllib.request.OpenerDirector] = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)


def http_request(
    method: str,
    url: str,
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = _REQUEST_TIMEOUT_SEC,
) -> tuple[int, bytes]:
    """One HTTP request; an error status is returned, a transport failure raises
    :class:`IndexUnavailableError`."""
    request = urllib.request.Request(url, data=body, method=method)
    if content_type is not None:
        request.add_header("Content-Type", content_type)
    try:
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                return int(response.status), bytes(response.read())
        except urllib.error.HTTPError as exc:
            with exc:
                return int(exc.code), bytes(exc.read())
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise IndexUnavailableError(
            f"the Vespa server is unreachable ({type(exc).__name__}: {scrub(str(exc))})"
        ) from None


def _error_text(raw: bytes) -> str:
    return scrub(raw[:2000].decode("utf-8", errors="replace"))


def _json_object(raw: bytes, what: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(raw)
    except ValueError:
        raise IndexUnavailableError(f"{what}: not a JSON answer: {_error_text(raw)}") from None
    if not isinstance(parsed, dict):
        raise IndexUnavailableError(f"{what}: unexpected answer: {_error_text(raw)}")
    return cast("dict[str, object]", parsed)


# ------------------------------------------------------------------------- reading the server
def _content_url(config_url: str, name: str) -> str:
    return f"{config_url}{_APPLICATION}/content/{urllib.parse.quote(name, safe='/')}"


def _deployed_names(config_url: str, timeout: float) -> list[str]:
    """Relative file names of the active application; empty when nothing is deployed."""
    code, raw = http_request("GET", config_url + _APPLICATION, timeout=timeout)
    if code == 404 and b"NOT_FOUND" in raw:
        return []
    if code != 200:
        raise IndexUnavailableError(
            f"config server: cannot read the application (HTTP {code}): {_error_text(raw)}"
        )
    code, raw = http_request(
        "GET", f"{config_url}{_APPLICATION}/content/?recursive=true", timeout=timeout
    )
    if code != 200:
        raise IndexUnavailableError(
            f"config server: cannot list the application (HTTP {code}): {_error_text(raw)}"
        )
    try:
        urls: object = json.loads(raw)
    except ValueError:
        urls = None
    if not isinstance(urls, list):
        raise IndexUnavailableError(f"config server: unexpected content list: {_error_text(raw)}")
    names: list[str] = []
    for url in cast("list[object]", urls):
        _, sep, name = str(url).partition("/content/")
        if not sep:
            raise IndexUnavailableError("config server: unexpected content list entry")
        name = urllib.parse.unquote(name)
        if name and not name.endswith("/"):
            names.append(name)
    return names


def _deployed_file(config_url: str, name: str, timeout: float) -> bytes:
    code, raw = http_request("GET", _content_url(config_url, name), timeout=timeout)
    if code != 200:
        raise IndexUnavailableError(
            f"config server: cannot read {name} (HTTP {code}): {_error_text(raw)}"
        )
    return raw


def _schema_names(names: Iterable[str]) -> set[str]:
    return {
        n.removeprefix("schemas/").removesuffix(".sd")
        for n in names
        if n.startswith("schemas/") and n.endswith(".sd")
    }


def _layouts_of(schemas: Iterable[str]) -> tuple[VectorLayout, ...]:
    found: set[VectorLayout] = set()
    for name in schemas:
        try:
            found.add(VectorLayout.from_schema_name(name))
        except ValueError:
            continue
    return tuple(sorted(found))


def _model_keys(names: Iterable[str]) -> dict[str, str]:
    """``model key -> file name`` of the deployed model files this module wrote."""
    out: dict[str, str] = {}
    for name in names:
        found = _MODEL_FILE.fullmatch(name)
        if found is not None and re.fullmatch(NATIVE_MODEL_KEY_PATTERN, found[1]) is not None:
            out[found[1]] = name
    return out


def deployed_schemas(
    *, config_url: str, timeout_sec: float = _REQUEST_TIMEOUT_SEC
) -> frozenset[str]:
    """The document schemas of the active application (empty when nothing is deployed)."""
    return frozenset(_schema_names(_deployed_names(config_url, timeout_sec)))


def deployed_layouts(
    *, config_url: str, timeout_sec: float = _REQUEST_TIMEOUT_SEC
) -> tuple[VectorLayout, ...]:
    """The vector layouts of the active application, sorted."""
    return _layouts_of(deployed_schemas(config_url=config_url, timeout_sec=timeout_sec))


def deployed_model_keys(
    *, config_url: str, timeout_sec: float = _REQUEST_TIMEOUT_SEC
) -> tuple[str, ...]:
    """The native model keys of the active application, sorted."""
    return tuple(sorted(_model_keys(_deployed_names(config_url, timeout_sec))))


def stale_files(
    layout: VectorLayout, *, config_url: str, timeout_sec: float = _REQUEST_TIMEOUT_SEC
) -> tuple[str, ...]:
    """The files an index of ``layout`` depends on whose active content differs from what this
    code renders (or that are missing): its segment schema (with the profiles of the deployed
    models), the meta schema and the query profile. Empty = the deployment is current."""
    names = _deployed_names(config_url, timeout_sec)
    common = render_application((), today=date.min)  # no override: the date is not used
    expected = {path: common[path] for path in (schema_path(META_SCHEMA), QUERY_PROFILE_FILE)}
    keys = tuple(sorted(_model_keys(names)))
    expected[schema_path(layout.schema_name)] = render_schema(layout, keys).encode("utf-8")
    return tuple(
        sorted(
            path
            for path, content in expected.items()
            if path not in names or _deployed_file(config_url, path, timeout_sec) != content
        )
    )


# ---------------------------------------------------------------------------------- deploying
def _zip(files: Mapping[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, files[name])
    return buffer.getvalue()


def activate(
    files: Mapping[str, bytes], *, config_url: str, timeout_sec: float
) -> dict[str, object]:
    """Prepare and activate exactly ``files``; returns the answer of the config server.

    Low level: it replaces the application with what it is given. Use
    :func:`deploy_application`, which never drops anything implicitly.
    """
    code, raw = http_request(
        "POST",
        config_url + _ACTIVATE,
        body=_zip(files),
        content_type="application/zip",
        timeout=timeout_sec,
    )
    if code != 200:
        raise IndexUnavailableError(
            f"the deployment was rejected (HTTP {code}): {_error_text(raw)}"
        )
    return _json_object(raw, "deployment")


@dataclass(frozen=True, slots=True)
class DeploymentReport:
    """Outcome of :func:`deploy_application`."""

    deployed: bool
    """False when the server already ran exactly this application (nothing was sent)."""
    schemas: tuple[str, ...]
    models: tuple[str, ...]
    removed_schemas: tuple[str, ...]
    pending_actions: tuple[str, ...]
    """``configChangeActions`` the server asks for (``restart`` / ``refeed`` / ``reindex``)."""
    wait_sec: float


def _pending_actions(answer: Mapping[str, object]) -> tuple[str, ...]:
    actions = answer.get("configChangeActions")
    if not isinstance(actions, dict):
        return ()
    out: list[str] = []
    for kind, entries in sorted(cast("dict[str, object]", actions).items()):
        if isinstance(entries, list):
            for entry in cast("list[object]", entries):
                out.append(f"{kind}: {scrub(json.dumps(entry, sort_keys=True))[:1000]}")
    return tuple(out)


def deploy_application(
    layouts: Iterable[VectorLayout],
    models: Mapping[str, bytes] | None = None,
    *,
    config_url: str,
    query_url: str,
    allow_schema_removal: bool = False,
    timeout_sec: float = 300.0,
    today: date | None = None,
) -> DeploymentReport:
    """Deploy the union of the active application and ``layouts`` / ``models``, then wait until
    every service runs it and every schema (with every model profile) answers.

    A model given here replaces a deployed model of the same key. Removing a schema needs
    ``allow_schema_removal``, except when the only removal is the data-less placeholder schema;
    unknown model files, and deployed models that can no longer be rendered, are removed only
    with it too.

    Raises:
        ValueError: an unusable model, or a deployment that would drop something unknown (nothing
            is sent).
        IndexUnavailableError: the server is unreachable, rejects the package or does not become
            ready within ``timeout_sec``.
    """
    started = time.monotonic()
    new_models = dict(models or {})
    for key, data in new_models.items():
        check_model(key, data)
    names = _deployed_names(config_url, _REQUEST_TIMEOUT_SEC)
    deployed_schemas = _schema_names(names)
    wanted = sorted({*layouts, *_layouts_of(deployed_schemas)})
    kept_models = _model_keys(names)
    union_models = dict(new_models)
    for key, name in kept_models.items():
        if key in new_models:
            continue
        data = _deployed_file(config_url, name, _REQUEST_TIMEOUT_SEC)
        try:
            check_model(key, data)
        except ValueError as exc:  # e.g. it names a feature that no longer exists
            if not allow_schema_removal:
                raise ValueError(
                    f"the deployed model {key} cannot be deployed again ({exc}); nothing was "
                    "deployed (replace it with --model, or drop it with --allow-schema-removal)"
                ) from None
            continue
        union_models[key] = data

    schemas = (META_SCHEMA, *(lay.schema_name for lay in wanted))
    removed = deployed_schemas - set(schemas)
    unknown_models = {n for n in names if n.startswith("models/")} - set(kept_models.values())
    if not allow_schema_removal:
        if removed and removed != {PLACEHOLDER_SCHEMA}:
            raise ValueError(
                f"deploying would remove the schema(s) {sorted(removed)} and their documents; "
                "nothing was deployed (pass allow_schema_removal / --allow-schema-removal)"
            )
        if unknown_models:
            raise ValueError(
                f"deploying would remove the model file(s) {sorted(unknown_models)}; nothing was "
                "deployed (pass allow_schema_removal / --allow-schema-removal)"
            )
    override = allow_schema_removal or removed == {PLACEHOLDER_SCHEMA}
    files = render_application(
        wanted,
        union_models,
        allow_schema_removal=override,
        today=today if today is not None else datetime.now(UTC).date(),
    )

    wanted_files = {n: c for n, c in files.items() if n != OVERRIDE_FILE}
    unchanged = set(wanted_files) == set(names) - {OVERRIDE_FILE} and all(
        _deployed_file(config_url, n, _REQUEST_TIMEOUT_SEC) == c for n, c in wanted_files.items()
    )
    generation = 0
    actions: tuple[str, ...] = ()
    if not unchanged:
        answer = activate(files, config_url=config_url, timeout_sec=timeout_sec)
        session = str(answer.get("session-id", ""))
        generation = int(session) if session.isdigit() else 0
        actions = _pending_actions(answer)
    model_keys = tuple(sorted(union_models))
    _wait_until_ready(
        schemas,
        model_keys,
        config_url=config_url,
        query_url=query_url,
        min_generation=generation,
        deadline=started + timeout_sec,
        timeout_sec=timeout_sec,
    )
    return DeploymentReport(
        deployed=not unchanged,
        schemas=schemas,
        models=model_keys,
        removed_schemas=tuple(sorted(removed)),
        pending_actions=actions,
        wait_sec=time.monotonic() - started,
    )


# --------------------------------------------------------------------------------- readiness
def _converged(config_url: str, min_generation: int) -> str | None:
    """Why the services do not all run the wanted generation yet (``None`` = they do)."""
    code, raw = http_request("GET", f"{config_url}{_APPLICATION}/serviceconverge")
    if code != 200:
        return f"service convergence: HTTP {code}"
    answer = _json_object(raw, "service convergence")
    generation = answer.get("wantedGeneration")
    done = answer.get("converged") is True and isinstance(generation, int)
    if done and cast("int", generation) >= min_generation:
        return None
    return f"services have not converged on generation {min_generation}"


def _query_answers(query_url: str, schema: str, profile: str | None) -> str | None:
    params = {"yql": f"select * from {schema} where true", "hits": "0", "timeout": "10s"}
    if profile is not None:
        params["ranking.profile"] = profile
    code, raw = http_request("GET", f"{query_url}/search/?{urllib.parse.urlencode(params)}")
    if code == 200:
        root = _json_object(raw, "query").get("root")
        if isinstance(root, dict):
            body = cast("dict[str, object]", root)
            coverage = body.get("coverage")
            if (
                "errors" not in body
                and isinstance(coverage, dict)
                and cast("dict[str, object]", coverage).get("full") is True
            ):
                return None
    return f"schema {schema} (profile {profile}) does not answer: HTTP {code} {_error_text(raw)}"


def _document_api_answers(query_url: str, schema: str) -> str | None:
    url = f"{query_url}/document/v1/{META_NAMESPACE}/{schema}/docid/{_READY_DOC}"
    code, raw = http_request("GET", url)
    if code in (200, 404):
        return None
    return f"document API of {schema}: HTTP {code} {_error_text(raw)}"


def _not_ready(
    schemas: Sequence[str],
    model_keys: Sequence[str],
    *,
    config_url: str,
    query_url: str,
    min_generation: int,
) -> str | None:
    reason = _converged(config_url, min_generation)
    if reason is not None:
        return reason
    for schema in schemas:
        profiles: list[str | None] = [None]
        if schema != META_SCHEMA:
            profiles += [native_profile(k) for k in model_keys]
        for profile in profiles:
            reason = _query_answers(query_url, schema, profile)
            if reason is not None:
                return reason
        reason = _document_api_answers(query_url, schema)
        if reason is not None:
            return reason
    return None


def _wait_until_ready(
    schemas: Sequence[str],
    model_keys: Sequence[str],
    *,
    config_url: str,
    query_url: str,
    min_generation: int,
    deadline: float,
    timeout_sec: float,
) -> None:
    while True:
        try:
            reason = _not_ready(
                schemas,
                model_keys,
                config_url=config_url,
                query_url=query_url,
                min_generation=min_generation,
            )
        except IndexUnavailableError as exc:  # the container restarts its port on a change
            reason = str(exc)
        if reason is None:
            return
        if time.monotonic() >= deadline:
            raise IndexUnavailableError(
                f"the application did not become ready within {timeout_sec:.0f} s: {reason}"
            )
        time.sleep(POLL_SEC)
