"""CaSP Capability Registry: loader, pins and the prompt reference (ADR-0024 D-4, D-6; P8-E1).

The registry file ``configs/casp/sdk.yaml`` is the single source of three consumers: the prompt
reference (:func:`render_reference`), the validator's keyword check (:func:`primitive_params`)
and the budget manager's cost classes (``CapabilityEntry.cost_class``). This module only reads
configuration; it never imports the SDK, the interpreter or a model, and never executes anything
it loads. Everything it returns is deterministic: the same files give the same bytes, so the
three pins of a run manifest can be computed from them:

* :func:`registry_sha256` = ``registry_sha256`` of ``ManifestPins``: the sha256 of the canonical
  JSON of the validated registry (key order, comments and whitespace of the YAML do not matter);
* :func:`render_reference` + :func:`sha256_text` = the pinned SDK reference of one index (only the
  primitives available on that index, with the exhaustive and cap warnings);
* :func:`render_prompt` -> :class:`RenderedPrompt` carries the sha256 of the whole system prompt
  (rules + reference + worked examples), the prompt pin of the partition (``casp-gen-v1``).

Also here: the two small configuration files next to the registry, validated with unknown keys
rejected: ``budgets.yaml`` (:func:`load_budgets`, the default :class:`~robosearch.schemas.Budget`
and tighten-only overrides per task class T1..T8) and ``generator.yaml``
(:func:`load_generator_config`, prompt version, mode, repair rounds, decoding). Error messages
name a file by its base name and never contain an absolute path (invariant 14).

Two families of primitives do not take ordinary keywords (a test checks both sets against
``inspect.signature`` of the built primitives): the ``*args`` primitives
(:data:`POSITIONAL_ONLY_PRIMITIVES`: ``count_where``, ``rate``, ``mean``, ``median``, ``union``)
accept no keyword at all, and ``where`` and ``table`` take open keywords
(:data:`OPEN_KEYWORD_PRIMITIVES`: ``field__operator=value`` and ``name=aggregate``), so the
validator is given no keyword set for them.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Self, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from robosearch.schemas import (
    AGGREGATE_NAMES,
    CASP_CONTRACT_VERSION,
    CASP_SEARCH_MAX_TOP_K,
    EPISODE_FIELDS,
    PRIMITIVE_NAMES,
    TASK_CLASSES,
    WHERE_OPERATORS,
    Budget,
    CapabilityEntry,
    CapabilityRegistry,
    FailureMode,
    ParamSpec,
    PhysicsEventType,
    SegmentType,
    canonical_json_bytes,
)

__all__ = [
    "AVAILABLE",
    "EXAMPLES_PLACEHOLDER",
    "FIELD_ALIASES",
    "OPEN_KEYWORD_PRIMITIVES",
    "POSITIONAL_ONLY_PRIMITIVES",
    "SDK_REFERENCE_PLACEHOLDER",
    "BudgetProfile",
    "GeneratorConfig",
    "PolicyExample",
    "RegistryError",
    "RenderedPrompt",
    "available_entries",
    "budgets_sha256",
    "estimate_tokens",
    "generator_config_sha256",
    "is_available",
    "load_budgets",
    "load_examples",
    "load_generator_config",
    "load_prompt",
    "load_prompt_template",
    "load_registry",
    "primitive_params",
    "registry_sha256",
    "render_examples",
    "render_prompt",
    "render_reference",
    "sha256_text",
]

AVAILABLE: Final[str] = "available"

SDK_REFERENCE_PLACEHOLDER: Final[str] = "{{SDK_REFERENCE}}"
EXAMPLES_PLACEHOLDER: Final[str] = "{{EXAMPLES}}"

OPEN_KEYWORD_PRIMITIVES: Final[frozenset[str]] = frozenset({"where", "table"})
"""Primitives whose keyword names are open (``field__op=value``, ``name=aggregate``); the
validator is not given a keyword set for them."""

POSITIONAL_ONLY_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {"count_where", "rate", "mean", "median", "union"}
)
"""``*args`` primitives: a keyword argument is always an error, so their keyword set is empty."""

FIELD_ALIASES: Final[Mapping[str, str]] = {
    "target_object": "shape",
    "material_class": "material",
    "controller_style": "style",
}
"""Names accepted where an episode field is named (equal to ``casp.sdk._common.FIELD_ALIASES``;
a test pins the equality because the sdk package is not imported here)."""

_SIGNATURE_TEXT: Final[Mapping[str, str]] = {
    "union": "union(a, b, ...)",
    "where": "where(x, field__operator=value, ...)",
    "table": "table(groups, name=aggregate, ...)",
}
"""Primitives whose call form cannot be derived from the registry parameters."""

_MAX_FILE_BYTES: Final[int] = 1_000_000
_PLAIN_NAME: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class RegistryError(ValueError):
    """A registry, budget, generator, example or template file is missing or invalid.

    The message names the file by its base name only (no absolute path).
    """


# ------------------------------------------------------------------------------------ helpers
def sha256_text(text: str) -> str:
    """sha256 hex of the UTF-8 bytes of ``text`` (the pin of a rendered reference or prompt)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Token estimate used for budgets of prompt size: ``ceil(len(text) / 3)`` characters."""
    return math.ceil(len(text) / 3)


def _sha256_of(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _read_text(path: Path) -> str:
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            raise RegistryError(f"{path.name}: the file is larger than {_MAX_FILE_BYTES} bytes")
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise RegistryError(f"{path.name}: file not found") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise RegistryError(f"{path.name}: cannot be read ({type(exc).__name__})") from None


def _read_yaml_mapping(path: Path) -> dict[str, object]:
    text = _read_text(path)
    try:
        raw = cast("object", yaml.safe_load(text))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = getattr(mark, "line", None)
        where = f" at line {line + 1}" if isinstance(line, int) else ""
        raise RegistryError(f"{path.name}: not valid YAML{where}") from None
    if not isinstance(raw, dict):
        raise RegistryError(f"{path.name}: the top level must be a mapping")
    return cast("dict[str, object]", raw)


def _validation_text(path: Path, error: ValidationError) -> str:
    lines = [
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
        for e in error.errors(include_url=False, include_context=False, include_input=False)
    ]
    shown = "; ".join(lines[:6]) + (f"; ... ({len(lines)} errors)" if len(lines) > 6 else "")
    return f"{path.name}: {shown}"


# ------------------------------------------------------------------------------------ registry
def load_registry(path: Path | str, *, complete: bool = True) -> CapabilityRegistry:
    """Read and validate a registry file (``configs/casp/sdk.yaml``).

    Unknown keys, a ``read_only: false`` entry, an unknown or duplicate primitive, a missing
    required semantics term and a ``choices`` outside the frozen vocabularies are
    :class:`RegistryError`. With ``complete`` (the default) the registry must also name every
    primitive of ``PRIMITIVE_NAMES``: the real file is complete, a small contract fixture is
    loaded with ``complete=False``.
    """
    file = Path(path)
    raw = _read_yaml_mapping(file)
    try:
        registry = CapabilityRegistry.model_validate(raw)
    except ValidationError as exc:
        raise RegistryError(_validation_text(file, exc)) from None
    if registry.contract_version != CASP_CONTRACT_VERSION:
        raise RegistryError(f"{file.name}: contract_version must be {CASP_CONTRACT_VERSION}")
    if complete:
        missing = [n for n in PRIMITIVE_NAMES if n not in {e.name for e in registry.entries}]
        if missing:
            raise RegistryError(f"{file.name}: no entry for {', '.join(missing)}")
    return registry


def registry_sha256(registry: CapabilityRegistry) -> str:
    """The ``registry_sha256`` pin: sha256 of the canonical JSON of the validated registry."""
    return _sha256_of(registry.model_dump(mode="json"))


def primitive_params(registry: CapabilityRegistry) -> dict[str, frozenset[str]]:
    """The keyword names each primitive accepts, for ``validate(primitive_params=...)``.

    ``*args`` primitives map to an empty set (any keyword is refused); ``where`` and ``table``
    are left out (open keywords, not checked).
    """
    out: dict[str, frozenset[str]] = {}
    for entry in registry.entries:
        if entry.name in OPEN_KEYWORD_PRIMITIVES:
            continue
        if entry.name in POSITIONAL_ONLY_PRIMITIVES:
            out[entry.name] = frozenset()
        else:
            out[entry.name] = frozenset(p.name for p in entry.signature)
    return out


def is_available(entry: CapabilityEntry, index_name: str) -> bool:
    """Whether ``entry`` is available on ``index_name`` (a specific key beats ``*``)."""
    state = entry.availability.get(index_name, entry.availability["*"])
    return state == AVAILABLE


def available_entries(
    registry: CapabilityRegistry, *, index_name: str, missing_needs: Collection[str] = ()
) -> tuple[CapabilityEntry, ...]:
    """The entries usable on ``index_name`` in registry order.

    ``missing_needs`` are host capabilities the run lacks (``needs`` values such as
    ``text_embedder``): an entry that needs one is left out.
    """
    lacking = frozenset(missing_needs)
    return tuple(
        e
        for e in registry.entries
        if is_available(e, index_name) and not (lacking & frozenset(e.needs))
    )


# ------------------------------------------------------------------------------------ reference
def _fmt_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _param_text(param: ParamSpec) -> str:
    if param.choices is not None:
        body = "{" + "|".join(param.choices) + "}"
        kind = f"list of {body}" if param.value_type == "list" else body
    else:
        kind = param.value_type
    if param.minimum is not None and param.maximum is not None:
        kind += f" {_fmt_number(param.minimum)}..{_fmt_number(param.maximum)}"
    elif param.minimum is not None:
        kind += f" >= {_fmt_number(param.minimum)}"
    elif param.maximum is not None:
        kind += f" <= {_fmt_number(param.maximum)}"
    text = f"{param.name}{'' if param.required else '?'}: {kind}"
    if param.default is not None:
        shown = param.default if isinstance(param.default, str) else repr(param.default)
        text += f" = {shown}"
    return text


def _signature_text(entry: CapabilityEntry) -> str:
    call = _SIGNATURE_TEXT.get(entry.name)
    if call is None:
        call = f"{entry.name}({', '.join(_param_text(p) for p in entry.signature)})"
    elif entry.name in OPEN_KEYWORD_PRIMITIVES:
        first = entry.signature[0] if entry.signature else None
        call = f"{call}  [{_param_text(first)}]" if first is not None else call
    return f"{call} -> {entry.returns}"


def _marks_text(entry: CapabilityEntry) -> str:
    marks = [entry.cost_class]
    if entry.exhaustive:
        marks.append("exhaustive")
    else:
        top_k = entry.caps.max_top_k
        cap = CASP_SEARCH_MAX_TOP_K if top_k is None else top_k
        marks.append(f"NOT EXHAUSTIVE: at most {cap} hits, no back-fill")
    if entry.caps.max_rows is not None:
        marks.append(f"at most {entry.caps.max_rows:,} rows")
    if entry.caps.max_set_size is not None:
        marks.append(f"within: exact id filter up to {entry.caps.max_set_size} ids")
    if entry.latency_hint_ms is not None:
        marks.append(f"about {_fmt_number(round(entry.latency_hint_ms))} ms")
    return ", ".join(marks)


def _words(text: str) -> str:
    return " ".join(text.split())


def render_reference(
    registry: CapabilityRegistry,
    *,
    index_name: str,
    missing_needs: Collection[str] = (),
) -> str:
    """The SDK reference of the prompt for one index: compact, deterministic, availability-filtered.

    Only primitives available on ``index_name`` appear (and, with ``missing_needs``, only those
    whose host needs are met); a trailing line names the left-out ones. Non-exhaustive
    primitives carry the cap warning in their header line; the vocabularies come from the
    schemas, so a change of a field or an event token changes the pinned text.
    """
    shown = available_entries(registry, index_name=index_name, missing_needs=missing_needs)
    left_out = [e.name for e in registry.entries if e not in shown]
    lines: list[str] = [
        f"## SDK reference (registry {registry.registry_version}, index {index_name})",
        "Call a primitive as ctx.<name>(...). The bracket after a name gives its cost class "
        "(free, cheap, moderate, expensive: every class has its own call budget) and whether it "
        "is exhaustive (exact over all rows) or NOT EXHAUSTIVE (a capped search: it can miss "
        "matches, and the result of the run then carries a caveat).",
        "Signature notation: name?: type is optional, = value is the default, {a|b} is a closed "
        "vocabulary, lo..hi a range, >= n a lower bound.",
        "Episode fields (columns of every episode row, set and fact sheet): "
        + ", ".join(EPISODE_FIELDS)
        + ".",
        "Aliases accepted wherever a field is named: "
        + ", ".join(f"{a} = {c}" for a, c in FIELD_ALIASES.items())
        + ".",
        "where operators (field__operator=value): " + ", ".join(WHERE_OPERATORS) + ".",
        "Aggregates for table: " + ", ".join(AGGREGATE_NAMES) + ".",
        "Event tokens: " + ", ".join(t.value for t in PhysicsEventType) + ".",
        "Failure modes: " + ", ".join(m.value for m in FailureMode) + ".",
        "Segment types: " + ", ".join(t.value for t in SegmentType) + ".",
    ]
    for entry in shown:
        lines.append("")
        lines.append(f"### {entry.name} [{_marks_text(entry)}]")
        lines.append(_signature_text(entry))
        lines.append(_words(entry.semantics))
        lines.append(f"Example: {_words(entry.example)}")
    if left_out:
        lines.append("")
        lines.append(f"Not available on this index: {', '.join(left_out)}.")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------ examples
@dataclass(frozen=True)
class PolicyExample:
    """One worked example of the prompt: a question and the PolicyPy program that answers it."""

    example_id: str
    task_class: str
    question: str
    program: str


class _ExampleEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    example_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    task_class: Literal["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
    question: str = Field(min_length=1, max_length=2000)
    file: str = Field(pattern=_PLAIN_NAME.pattern)


class _ExampleIndex(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    examples: tuple[_ExampleEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        ids = [e.example_id for e in self.examples]
        files = [e.file for e in self.examples]
        if len(set(ids)) != len(ids) or len(set(files)) != len(files):
            raise ValueError("example ids and files must be unique")
        return self


def load_examples(
    examples_dir: Path | str, *, example_ids: Sequence[str] | None = None
) -> tuple[PolicyExample, ...]:
    """The worked examples of ``<examples_dir>/index.yaml`` with their program files.

    ``example_ids`` selects (and orders) a subset; otherwise the index order is kept. A program
    file must be a plain ``*.policy`` file name inside the directory (never ``.py``: generated
    or example policy text is never a file that Python loads).
    """
    directory = Path(examples_dir)
    index_path = directory / "index.yaml"
    raw = _read_yaml_mapping(index_path)
    try:
        index = _ExampleIndex.model_validate(raw)
    except ValidationError as exc:
        raise RegistryError(_validation_text(index_path, exc)) from None
    by_id = {e.example_id: e for e in index.examples}
    wanted = (
        list(example_ids) if example_ids is not None else [e.example_id for e in index.examples]
    )
    out: list[PolicyExample] = []
    for example_id in wanted:
        entry = by_id.get(example_id)
        if entry is None:
            raise RegistryError(f"{index_path.name}: no example {example_id!r}")
        if not entry.file.endswith(".policy"):
            raise RegistryError(f"{index_path.name}: {entry.file!r} must end with .policy")
        program = _read_text(directory / entry.file)
        out.append(PolicyExample(entry.example_id, entry.task_class, entry.question, program))
    return tuple(out)


def render_examples(examples: Sequence[PolicyExample]) -> str:
    """The worked-examples block of the prompt (question and reply per example)."""
    lines: list[str] = [
        "## Worked examples",
        "Each example shows a question and the reply to give: one fenced python block and nothing "
        "else.",
    ]
    for example in examples:
        lines.append("")
        lines.append(f"### Example {example.example_id} ({example.task_class})")
        lines.append(f"Question: {_words(example.question)}")
        lines.append("Reply:")
        lines.append("```python")
        lines.append(example.program.strip("\n"))
        lines.append("```")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------ the prompt
@dataclass(frozen=True)
class RenderedPrompt:
    """The system prompt of ``casp-gen-v1`` and the pins computed from its parts."""

    text: str
    prompt_version: str
    index_name: str
    registry_sha256: str
    reference_sha256: str
    prompt_sha256: str
    example_ids: tuple[str, ...]
    reference_tokens_estimate: int
    prompt_tokens_estimate: int

    def pins(self) -> dict[str, JsonValue]:
        """The prompt-side pins of a run manifest (JSON values only)."""
        return {
            "prompt_version": self.prompt_version,
            "index_name": self.index_name,
            "registry_sha256": self.registry_sha256,
            "reference_sha256": self.reference_sha256,
            "prompt_sha256": self.prompt_sha256,
            "example_ids": list(self.example_ids),
        }


def load_prompt_template(path: Path | str) -> str:
    """The system prompt text (it holds the two placeholders, each exactly once)."""
    file = Path(path)
    text = _read_text(file)
    for placeholder in (SDK_REFERENCE_PLACEHOLDER, EXAMPLES_PLACEHOLDER):
        if text.count(placeholder) != 1:
            raise RegistryError(
                f"{file.name}: the placeholder {placeholder} must occur exactly once"
            )
    return text


def render_prompt(
    registry: CapabilityRegistry,
    *,
    index_name: str,
    template: str,
    examples: Sequence[PolicyExample],
    prompt_version: str,
    missing_needs: Collection[str] = (),
) -> RenderedPrompt:
    """Assemble the system prompt: rules, the SDK reference of ``index_name`` and the examples."""
    for placeholder in (SDK_REFERENCE_PLACEHOLDER, EXAMPLES_PLACEHOLDER):
        if template.count(placeholder) != 1:
            raise RegistryError(f"the template needs the placeholder {placeholder} exactly once")
    reference = render_reference(registry, index_name=index_name, missing_needs=missing_needs)
    block = render_examples(examples)
    text = template.replace(SDK_REFERENCE_PLACEHOLDER, reference.rstrip("\n")).replace(
        EXAMPLES_PLACEHOLDER, block.rstrip("\n")
    )
    text = text.rstrip("\n") + "\n"
    return RenderedPrompt(
        text=text,
        prompt_version=prompt_version,
        index_name=index_name,
        registry_sha256=registry_sha256(registry),
        reference_sha256=sha256_text(reference),
        prompt_sha256=sha256_text(text),
        example_ids=tuple(e.example_id for e in examples),
        reference_tokens_estimate=estimate_tokens(reference),
        prompt_tokens_estimate=estimate_tokens(text),
    )


# ------------------------------------------------------------------------------------ generator
class GeneratorConfig(BaseModel):
    """``configs/casp/generator.yaml``: the generation options pinned into the partition.

    Lite iteration (ADR-0024 D-13): mode M1 only, greedy decoding, at most 2 repair rounds, the
    embedders on the CPU. ``prompt_file`` and ``examples_dir`` are plain names inside the
    configuration directory.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    config_version: str = Field(min_length=1, max_length=64)
    prompt_version: str = Field(pattern=r"^casp-gen-v[0-9]+$")
    prompt_file: str = Field(pattern=_PLAIN_NAME.pattern)
    examples_dir: str = Field(pattern=_PLAIN_NAME.pattern)
    modes: tuple[Literal["M1"], ...] = Field(min_length=1, max_length=1)
    repair_rounds: int = Field(ge=0, le=2)
    max_new_tokens: int = Field(ge=1, le=8192)
    decoding: Literal["greedy"]
    temperature: float = Field(ge=0.0, le=0.0)
    observation_token_cap: int = Field(ge=1, le=100_000)
    embedder_device: Literal["cpu"]
    index_name: str = Field(pattern=_PLAIN_NAME.pattern)

    @model_validator(mode="after")
    def _plain(self) -> Self:
        if ".." in self.prompt_file or ".." in self.examples_dir:
            raise ValueError("prompt_file and examples_dir are plain names inside the config dir")
        return self


def load_generator_config(path: Path | str) -> GeneratorConfig:
    """Read and validate ``generator.yaml`` (unknown keys are errors)."""
    file = Path(path)
    raw = _read_yaml_mapping(file)
    try:
        return GeneratorConfig.model_validate(raw)
    except ValidationError as exc:
        raise RegistryError(_validation_text(file, exc)) from None


def generator_config_sha256(config: GeneratorConfig) -> str:
    """sha256 of the canonical JSON of the generation options (a pin of the partition)."""
    return _sha256_of(config.model_dump(mode="json"))


# ------------------------------------------------------------------------------------ budgets
class _BudgetsFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_version: str = Field(min_length=1, max_length=64)
    default: Budget
    classes: dict[str, dict[str, JsonValue]] = Field(default_factory=lambda: {})


@dataclass(frozen=True)
class BudgetProfile:
    """The default budget and the tightened budget of each task class (every one ``within`` the
    default)."""

    profile_version: str
    default: Budget
    by_class: Mapping[str, Budget]

    def for_class(self, task_class: str | None) -> Budget:
        """The budget of ``task_class`` (``None`` or a class without override: the default)."""
        if task_class is None:
            return self.default
        return self.by_class.get(task_class, self.default)


def load_budgets(path: Path | str) -> BudgetProfile:
    """Read ``budgets.yaml``: the default :class:`Budget` and the per-class overrides.

    An override lists only the keys it changes (``calls`` as a whole); the merged budget is
    validated as a :class:`Budget` (unknown keys are errors) and must be ``within`` the default
    (tighten only). Class names must be among ``TASK_CLASSES``.
    """
    file = Path(path)
    raw = _read_yaml_mapping(file)
    try:
        parsed = _BudgetsFile.model_validate(raw)
    except ValidationError as exc:
        raise RegistryError(_validation_text(file, exc)) from None
    base = parsed.default.model_dump(mode="json")
    merged: dict[str, Budget] = {}
    for name, override in parsed.classes.items():
        if name not in TASK_CLASSES:
            raise RegistryError(f"{file.name}: unknown task class {name!r}")
        try:
            budget = Budget.model_validate({**base, **override})
        except ValidationError as exc:
            raise RegistryError(_validation_text(file, exc)) from None
        if not budget.within(parsed.default):
            raise RegistryError(f"{file.name}: class {name} loosens the default budget")
        merged[name] = budget
    return BudgetProfile(parsed.profile_version, parsed.default, merged)


def budgets_sha256(profile: BudgetProfile) -> str:
    """sha256 of the canonical JSON of the whole budget profile (a pin of the partition)."""
    return _sha256_of(
        {
            "profile_version": profile.profile_version,
            "default": profile.default.model_dump(mode="json"),
            "classes": {k: v.model_dump(mode="json") for k, v in sorted(profile.by_class.items())},
        }
    )


# ------------------------------------------------------------------------------------ one call
def load_prompt(
    config_dir: Path | str,
    *,
    index_name: str | None = None,
    missing_needs: Collection[str] = (),
) -> RenderedPrompt:
    """Render the system prompt of ``configs/casp`` in one call (what ``cli_casp prompts`` and the
    generator use): ``sdk.yaml`` + ``generator.yaml`` + the template + the examples."""
    directory = Path(config_dir)
    config = load_generator_config(directory / "generator.yaml")
    registry = load_registry(directory / "sdk.yaml")
    template = load_prompt_template(directory / config.prompt_file)
    examples = load_examples(directory / config.examples_dir)
    return render_prompt(
        registry,
        index_name=config.index_name if index_name is None else index_name,
        template=template,
        examples=examples,
        prompt_version=config.prompt_version,
        missing_needs=missing_needs,
    )
