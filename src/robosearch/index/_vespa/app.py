"""Deterministic rendering of the Vespa application package from ``vespa_app/templates``.

The segment schema, its rank profiles and the native model profiles are rendered from
``FILTERABLE_FIELDS``, ``LIST_FILTER_ATTRIBUTES`` (ADR-0021 D-8), ``SegmentVectors`` and
``feature_names()`` (ADR-0014). Rendering is pure:
equal inputs give equal bytes, so an unchanged deployment can be recognised.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, timedelta
from functools import cache
from pathlib import Path
from string import Template
from typing import Final, cast

from robosearch.schemas import (
    BM25F_COMPONENTS,
    FILTERABLE_FIELDS,
    NATIVE_FUNCTION_PREFIX,
    NATIVE_INPUT_PREFIX,
    NATIVE_MODEL_KEY_PATTERN,
    FilterKind,
    feature_names,
)

from .layout import (
    BM25_B,
    BM25_K1,
    BM25F_FIELDS,
    CONTAINER_ID,
    CONTENT_CLUSTER,
    LEXICAL_FIELD_NAMES,
    LIST_FILTER_ATTRIBUTES,
    MAX_HITS,
    MAX_QUERY_ITEMS,
    META_SCHEMA,
    PARAM_BOOST_SLOTS,
    PROFILE_BM25F,
    PROFILE_PARAM,
    PROFILE_SAX,
    PROFILE_UNRANKED,
    SAX_LEXICAL_FIELDS,
    SUMMARY_EVENTS,
    SUMMARY_IDS,
    VectorLayout,
    ann_profile,
    ann_query_name,
    column_name,
    native_profile,
    vector_summary,
)

__all__ = [
    "OVERRIDE_DAYS",
    "OVERRIDE_FILE",
    "QUERY_PROFILE_FILE",
    "TEMPLATE_DIR",
    "check_model",
    "model_path",
    "render_application",
    "render_schema",
    "schema_path",
]

_IMPORTER_KEYS: Final[tuple[str, ...]] = ("objective", "tree_info", "pandas_categorical")
"""Without one of these the server rejects the whole application with a null-pointer message
(measured for ``pandas_categorical``)."""
OVERRIDE_FILE: Final[str] = "validation-overrides.xml"
QUERY_PROFILE_FILE: Final[str] = "search/query-profiles/default.xml"
OVERRIDE_DAYS: Final[int] = 7
"""How long a written schema-removal override stays valid (Vespa allows at most 30 days)."""


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above the Vespa renderer")


TEMPLATE_DIR: Final[Path] = _repo_root() / "vespa_app" / "templates"


def schema_path(schema: str) -> str:
    return f"schemas/{schema}.sd"


def model_path(key: str) -> str:
    return f"models/{key}.json"


@cache
def _template(name: str) -> Template:
    return Template((TEMPLATE_DIR / name).read_text(encoding="utf-8"))


def _render(template: str, /, **values: object) -> str:
    return _template(template).substitute({k: str(v) for k, v in values.items()})


def check_model(key: str, data: bytes) -> None:
    """Refuse a model that cannot be deployed: bad key, not a LightGBM JSON dump, a key the
    importer needs is absent, or a feature name that no rank-profile function provides."""
    if re.fullmatch(NATIVE_MODEL_KEY_PATTERN, key) is None:
        raise ValueError(f"invalid native model key {key!r} (expected m_<12 hex>)")
    try:
        parsed: object = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"model {key}: not a JSON document ({exc})") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"model {key}: expected a JSON object")
    dump = cast("dict[str, object]", parsed)
    absent = [k for k in _IMPORTER_KEYS if k not in dump]
    if absent:
        raise ValueError(
            f"model {key}: the server's LightGBM importer requires the key(s) {absent} "
            "(present in every LightGBM dump_model output)"
        )
    names: object = dump.get("feature_names")
    known = {NATIVE_FUNCTION_PREFIX + f for f in feature_names()}
    if not isinstance(names, list) or not names:
        raise ValueError(f"model {key}: feature_names must be a non-empty list")
    unknown = [n for n in cast("list[object]", names) if not isinstance(n, str) or n not in known]
    if unknown:
        raise ValueError(
            f"model {key}: feature_names must be {NATIVE_FUNCTION_PREFIX}<FEATURE_SPEC name>; "
            f"unknown: {unknown[:5]}"
        )


# ------------------------------------------------------------------------------ rank profiles
def _lines(items: Iterable[str], indent: int = 6) -> str:
    return "\n".join(" " * indent + item for item in items)


def _profile(
    name: str,
    inputs: Sequence[str],
    functions: str,
    expression: str,
    match_features: Sequence[str] = (),
) -> str:
    match = "    match-features: " + " ".join(match_features) if match_features else ""
    return _render(
        "rank_profile.sd",
        name=name,
        inputs=_lines(inputs),
        functions=functions.rstrip("\n"),
        expression=expression,
        match_features=match,
    )


def _bm25_functions(names: Sequence[str]) -> str:
    return "".join(
        _render(
            "function_bm25.sd",
            name=name,
            k1=BM25_K1,
            b=BM25_B,
            one_minus_b=1.0 - BM25_B,
            k1_plus_1=BM25_K1 + 1.0,
        )
        for name in names
    )


def _bm25_inputs(names: Sequence[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        out.append(f"query(idf_{name}) tensor<double>(t{{}})")
        out.append(f"query(avg_{name}) double: 1.0")
    return out


def _bm25f_profile() -> str:
    functions = _bm25_functions(BM25F_FIELDS) + (
        "    function comp_caption() {\n"
        "      expression: comp_caption_en + comp_caption_ja\n"
        "    }\n"
    )
    inputs = [*_bm25_inputs(BM25F_FIELDS), *(f"query(boost_{c}) double" for c in BM25F_COMPONENTS)]
    # the same left-to-right order of the sum as the local backend
    expression = " + ".join(f"query(boost_{c}) * comp_{c}" for c in BM25F_COMPONENTS)
    return _profile(
        PROFILE_BM25F, inputs, functions, expression, [f"comp_{c}" for c in BM25F_COMPONENTS]
    )


def _sax_profile() -> str:
    components = [f"comp_{name}" for name in SAX_LEXICAL_FIELDS]
    return _profile(
        PROFILE_SAX,
        _bm25_inputs(SAX_LEXICAL_FIELDS),
        _bm25_functions(SAX_LEXICAL_FIELDS),
        " + ".join(components),
        components,
    )


def _ann_profile(field: str, dims: int) -> str:
    query_name = ann_query_name(field, dims)
    return _profile(
        ann_profile(field),
        [f"query({query_name}) tensor<float>(x[{dims}])"],
        _render("function_cosine.sd", name=field, query_name=query_name),
        "cosine",
    )


def _param_profile() -> str:
    inputs: list[str] = []
    for i in range(PARAM_BOOST_SLOTS):
        inputs += [
            f"query(w{i}) double",
            f"query(lo{i}) tensor<double>(f{{}})",
            f"query(hi{i}) tensor<double>(f{{}})",
            f"query(cat{i}) tensor<double>(v{{}})",
        ]
    functions = "".join(_render("function_boost.sd", slot=i) for i in range(PARAM_BOOST_SLOTS))
    expression = " + ".join(f"query(w{i}) * hit{i}" for i in range(PARAM_BOOST_SLOTS))
    return _profile(PROFILE_PARAM, inputs, functions, expression)


def _native_profile(key: str) -> str:
    names = feature_names()
    return _profile(
        native_profile(key),
        [f"query({NATIVE_INPUT_PREFIX}{f}) tensor<double>(d{{}})" for f in names],
        "".join(_render("function_native.sd", name=f) for f in names),
        f'lightgbm("{key}.json")',
        [NATIVE_FUNCTION_PREFIX + f for f in names],
    )


# ------------------------------------------------------------------------------------ schema
def _filter_field(path: str, kind: FilterKind) -> str:
    types = {FilterKind.numeric: "double", FilterKind.boolean: "bool"}
    return _render(
        "field_filter.sd",
        name=column_name(path),
        type=types.get(kind, "string"),
        # the id is also the sort key and the only value a hit needs
        indexing="attribute | summary" if path == "segment_id" else "attribute",
        match="" if kind in types else "      match: cased\n",
    )


def _list_filter_field(attribute: str) -> str:
    """An exact, case-sensitive multi-value string attribute (not indexed, ADR-0021 D-8)."""
    return _render(
        "field_filter.sd",
        name=attribute,
        type="array<string>",
        indexing="attribute",
        match="      match: cased\n",
    )


def render_schema(layout: VectorLayout, model_keys: Sequence[str]) -> str:
    """The segment schema of ``layout`` with one ``native_<key>`` profile per model key."""
    dims = layout.dims_by_field
    schema_fields = "".join(
        [_filter_field(path, kind) for path, kind in FILTERABLE_FIELDS.items()]
        + [_list_filter_field(attribute) for attribute in LIST_FILTER_ATTRIBUTES.values()]
        + [_render("field_lexical.sd", name=name) for name in LEXICAL_FIELD_NAMES]
        + [_render("field_vector.sd", name=name, dims=d) for name, d in dims.items()]
    )
    profiles = "".join(
        [_bm25f_profile(), _sax_profile()]
        + [_ann_profile(name, d) for name, d in dims.items()]
        + [_param_profile()]
        + [_native_profile(key) for key in sorted(model_keys)]
    )
    return _render(
        "segment.sd",
        schema=layout.schema_name,
        fields=schema_fields.rstrip("\n"),
        vector_summaries="".join(
            _render("summary_vector.sd", summary=vector_summary(name), name=name) for name in dims
        ),
        summary_ids=SUMMARY_IDS,
        summary_events=SUMMARY_EVENTS,
        profile_unranked=PROFILE_UNRANKED,
        profiles=profiles.rstrip("\n"),
    )


def render_application(
    layouts: Iterable[VectorLayout],
    models: Mapping[str, bytes] | None = None,
    *,
    allow_schema_removal: bool = False,
    today: date,
) -> dict[str, bytes]:
    """Every file of the application package, keyed by its path inside the package.

    ``layouts``: the segment schemas (duplicates and order are irrelevant). ``models``:
    ``native_model_key -> exported LightGBM JSON``, added to every segment schema. The meta
    schema is always part of the application. ``today`` dates the validation override, which is
    written only with ``allow_schema_removal``.

    Raises ``ValueError`` for an unusable model (:func:`check_model`).
    """
    model_files = dict(sorted((models or {}).items()))
    for key, data in model_files.items():
        check_model(key, data)
    ordered = sorted(set(layouts))
    schemas = [META_SCHEMA, *(lay.schema_name for lay in ordered)]
    text = {
        "services.xml": _render(
            "services.xml",
            container_id=CONTAINER_ID,
            content_cluster=CONTENT_CLUSTER,
            documents="\n".join(f'      <document type="{s}" mode="index"/>' for s in schemas),
        ),
        "hosts.xml": _render("hosts.xml"),
        QUERY_PROFILE_FILE: _render(
            "query-profile-default.xml", max_hits=MAX_HITS, max_query_items=MAX_QUERY_ITEMS
        ),
        schema_path(META_SCHEMA): _render("meta.sd", schema=META_SCHEMA),
    }
    for lay in ordered:
        text[schema_path(lay.schema_name)] = render_schema(lay, tuple(model_files))
    if allow_schema_removal:
        until = (today + timedelta(days=OVERRIDE_DAYS)).isoformat()
        text[OVERRIDE_FILE] = _render("validation-overrides.xml", until=until)
    files = {path: content.encode("utf-8") for path, content in text.items()}
    files.update({model_path(key): data for key, data in model_files.items()})
    return files
