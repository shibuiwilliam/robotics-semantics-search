"""``DAGSTER_HOME`` with telemetry and compute logs off, prepared before any Dagster instance
exists (ADR-0017).

No ``dagster`` import: this runs first. Compute logs must be switched off because they persist raw
standard error (Dagster writes tracebacks with absolute paths there); user-code error redaction
keeps those tracebacks out of the event log (invariant 14). An existing instance file is never
edited; one that does not literally disable telemetry AND select the no-op compute log manager is
refused.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final, cast

import yaml

from robosearch.settings import Settings

__all__ = [
    "COMPUTE_LOG_CLASS",
    "COMPUTE_LOG_MODULE",
    "INSTANCE_YAML",
    "DagsterHomeError",
    "prepare_dagster_home",
]

COMPUTE_LOG_MODULE: Final[str] = "dagster._core.storage.noop_compute_log_manager"
COMPUTE_LOG_CLASS: Final[str] = "NoOpComputeLogManager"
INSTANCE_YAML: Final[str] = f"""\
# Written by robosearch.orchestration (ADR-0017). Telemetry must stay disabled.
telemetry:
  enabled: false
nux:
  enabled: false
# Raw stdout/stderr is not stored: it can hold absolute paths.
compute_logs:
  module: {COMPUTE_LOG_MODULE}
  class: {COMPUTE_LOG_CLASS}
"""
_CONFIG_NAMES: Final[tuple[str, ...]] = ("dagster.yaml", "dagster.yml")


class DagsterHomeError(RuntimeError):
    """The Dagster home cannot be used (the message holds no absolute path)."""


def _section(data: object, key: str) -> dict[object, object]:
    """``data[key]`` when both are mappings, else an empty one."""
    if not isinstance(data, dict):
        return {}
    found = cast("dict[object, object]", data).get(key)
    return cast("dict[object, object]", found) if isinstance(found, dict) else {}


def _require_safe_instance(path: Path) -> None:
    try:
        data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        data = None
    telemetry = _section(data, "telemetry").get("enabled")
    logs = _section(data, "compute_logs")
    missing: list[str] = []
    if telemetry is not False:
        missing.append("disable telemetry")
    if (logs.get("module"), logs.get("class")) != (COMPUTE_LOG_MODULE, COMPUTE_LOG_CLASS):
        missing.append("switch compute logs off (they store raw output, absolute paths included)")
    if missing:
        raise DagsterHomeError(
            f"<data dir>/dagster/{path.name} does not {' and does not '.join(missing)}; refusing "
            "to start. It needs 'telemetry:' with 'enabled: false', and 'compute_logs:' with "
            f"'module: {COMPUTE_LOG_MODULE}' and 'class: {COMPUTE_LOG_CLASS}'. It is not edited "
            "for you: add them, or remove the file"
        )


def _create(path: Path) -> None:
    """Publish the instance file atomically without ever replacing an existing one."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(INSTANCE_YAML, encoding="utf-8")
    try:
        os.link(temporary, path)
    except FileExistsError:
        pass  # another process published first; it is checked like any existing file
    finally:
        temporary.unlink(missing_ok=True)


def prepare_dagster_home(settings: Settings) -> Path:
    """Make ``settings.dagster_home`` usable and export the Dagster variables of this process.

    Raises :class:`DagsterHomeError`, changing nothing, for an existing instance file that does
    not disable telemetry and compute logs.
    """
    home = settings.dagster_home
    for name in _CONFIG_NAMES:
        if (home / name).exists():
            _require_safe_instance(home / name)
    target = home / _CONFIG_NAMES[0]
    if not target.exists():
        home.mkdir(parents=True, exist_ok=True)
        _create(target)
        _require_safe_instance(target)
    os.environ["DAGSTER_HOME"] = str(home)
    os.environ["DAGSTER_DISABLE_TELEMETRY"] = "1"
    os.environ["DAGSTER_REDACT_USER_CODE_ERRORS"] = "1"
    return home
