"""Benchmark corpora: seed-pinned, regenerable data-lake builds (CLAUDE.md 1.4, 2.1, 4.2).

L2 (``sim``). A *corpus* is a named, fully pinned recipe for a lake slice::

    configs/sim/bench-tiny.yaml     20 episodes,    2 rendered   (unit / smoke / CI)
    configs/sim/bench-small.yaml   200 episodes,   20 rendered   (integration)
    configs/sim/bench-medium.yaml 2000 episodes,  200 rendered   (ranking_eval, LTR)

The YAML is pure data: ``name``, ``description``, a ``pass1:`` mapping (exactly a
:class:`~robosearch.sim.pass1_physics.Pass1Config`: robots, tasks, DR spec, ``run_seed``,
``n_episodes``, shard layout) and a ``pass2:`` mapping (exactly a
:class:`~robosearch.sim.pass2_render.Pass2Config`: ``selection`` incl. the render budget, and
``render``). Nothing is re-validated here: the embedded models own their validation.

The corpus ``name`` is the Pass 1 ``run_id`` (so the catalog rows of a corpus are
``run_id == name``) and the Pass 2 manifest is ``pass2-<name>``.

``build_corpus`` runs Pass 1 and then Pass 2 in the calling process, strictly one after the other
(CLAUDE.md 2.1: physics workers and renderers never compete for cores); each stage spawns its own
worker processes, so callers must use an ``if __name__ == "__main__":`` guard. Both stages are
resumable and idempotent, and so is the build: a finished corpus leaves ``<data_dir>/corpora/
<name>.json`` (config hash, counts, timings, fingerprint; no absolute paths), and a later call
whose manifest still matches the catalog returns the stored report without touching a byte.
Timings in the report are those of the call that did the work (a resumed build reports only the
resumed part).

``corpus_fingerprint`` is the identity of what a build produced: a sha256 over the catalog rows
of the run (sorted by ``episode_id``, every lake URI rewritten to a lake-relative path, backlog
B-12: the raw ``file://`` URIs embed the data-dir location) and over the sha256 of every file of
every episode, in sorted relative-path order. The same recipe rebuilt into a fresh data dir on
the same platform yields the same fingerprint. Fingerprinting and byte accounting read the lake
through the local filesystem, so building, fingerprinting and reporting a corpus need a
``file://`` lake (the default, or ``ROBOSEARCH_LAKE_URI``): a remote lake is refused before
anything is read or written (ADR-0015), never replaced by the local one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from robosearch.schemas.episode import EpisodeRecord, FailureMode, Sha256Hex
from robosearch.schemas.uri import is_local, local_path_from_uri, uri_from_local_path
from robosearch.settings import Settings, get_settings
from robosearch.sim.pass1_physics import Pass1Config, Pass1Progress, Pass1Summary, run_pass1
from robosearch.sim.pass2_render import Pass2Config, Pass2Summary, run_pass2
from robosearch.sim.robot_descriptor import repo_root
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes

__all__ = [
    "BALANCE_MIN_MODE_FRACTION",
    "BALANCE_SUCCESS_RANGE",
    "CORPUS_CONFIG_DIR",
    "CorpusConfig",
    "CorpusError",
    "CorpusMismatchError",
    "CorpusReport",
    "build_corpus",
    "check_balance",
    "corpus_fingerprint",
    "corpus_manifest_path",
    "load_corpus_config",
]

CORPUS_CONFIG_DIR: Final[Path] = repo_root() / "configs" / "sim"
"""Where a bare corpus name (``bench-tiny``) is resolved: ``<dir>/<name>.yaml``."""

BALANCE_SUCCESS_RANGE: Final[tuple[float, float]] = (0.30, 0.80)
"""Acceptable task success rate of a corpus (the P1-07 controller-tuning bounds), inclusive."""

BALANCE_MIN_MODE_FRACTION: Final[float] = 0.05
"""Minimum share of ``slip`` and of ``drop`` episodes (each); ``divergence`` must be absent."""

MANIFEST_SCHEMA_VERSION: Final[int] = 1
_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_RESERVED_NAMES: Final[frozenset[str]] = frozenset({"latest"})  # alias of the run manifest
_TEMP_FILE: Final[re.Pattern[str]] = re.compile(r"^\.[0-9a-f]{8}\.tmp$")  # storage.uri atomic temp
_IGNORED_FILES: Final[frozenset[str]] = frozenset({".DS_Store"})
_FINGERPRINT_VERSION: Final[str] = "robosearch-corpus-fingerprint-v1"
_HASH_CHUNK: Final[int] = 1 << 20
_MAX_HASH_THREADS: Final[int] = 8


class CorpusError(RuntimeError):
    """A corpus build is incomplete or its lake cannot be fingerprinted (re-run to resume)."""


class CorpusMismatchError(CorpusError):
    """The corpus manifest on disk was written by a different configuration of the same name."""


# ------------------------------------------------------------------------------------ config
def _check_name(name: str) -> str:
    if not _NAME_RE.fullmatch(name) or name in _RESERVED_NAMES:
        raise ValueError(
            f"invalid corpus name {name!r}: expected lower-case [a-z0-9_-], 1-64 chars, "
            f"not one of {sorted(_RESERVED_NAMES)}"
        )
    return name


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class CorpusConfig(BaseModel):
    """One benchmark corpus: Pass 1 recipe + Pass 2 selection / render settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str = ""
    pass1: Pass1Config
    pass2: Pass2Config

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return _check_name(value)

    def render_budget(self) -> int:
        """Nominal number of rendered episodes: ``render_count`` or ``floor(fraction * n + 0.5)``
        (the Pass 2 selection rule, before it clamps to the non-divergent episodes)."""
        sel = self.pass2.selection
        if sel.render_count is not None:
            return sel.render_count
        assert sel.render_fraction is not None  # validated: exactly one of the two is set
        return math.floor(sel.render_fraction * self.pass1.n_episodes + 0.5)

    def identity(self) -> dict[str, JsonValue]:
        """What the corpus *is* (not how fast it is built): hashed into ``config_sha256``.

        Worker counts, batch sizes and deadlines are execution knobs and stay out.
        """
        render = self.pass2.render
        return {
            "name": self.name,
            "pass1": self.pass1.identity(),
            "pass2": {
                "selection": self.pass2.selection.model_dump(mode="json"),
                "render": {
                    "fps": render.fps,
                    "width": render.width,
                    "height": render.height,
                    "cameras": list(render.cameras),
                },
            },
        }

    def config_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.identity())).hexdigest()


def _is_path_like(value: str) -> bool:
    return os.sep in value or "/" in value or value.endswith((".yaml", ".yml"))


def load_corpus_config(name_or_path: str | Path) -> CorpusConfig:
    """Load a corpus by name (``"bench-tiny"`` -> ``configs/sim/bench-tiny.yaml``) or by path.

    Raises ``FileNotFoundError`` for an unknown name or path and ``ValueError`` (incl. pydantic
    ``ValidationError``) for an unsafe name, a non-mapping document, an unknown or invalid field,
    or a file whose ``name`` differs from the requested bare name.
    """
    if isinstance(name_or_path, Path) or _is_path_like(name_or_path):
        path = Path(name_or_path)
        requested: str | None = None
    else:
        requested = _check_name(name_or_path)
        path = CORPUS_CONFIG_DIR / f"{requested}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"corpus config not found: {path.name} ({name_or_path!s})")
    data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: top level must be a mapping, got {type(data).__name__}")
    cfg = CorpusConfig.model_validate(data)
    if requested is not None and cfg.name != requested:
        raise ValueError(f"{path.name}: corpus name {cfg.name!r} does not match {requested!r}")
    return cfg


# ----------------------------------------------------------------------------------- balance
def check_balance(n_episodes: int, n_success: int, failure_modes: Mapping[str, int]) -> bool:
    """Whether a corpus meets the P1-07 balance bounds (see ``BALANCE_*``): success rate in
    ``[0.30, 0.80]``, ``slip`` and ``drop`` each at least 5 % of the episodes, no ``divergence``.
    An empty corpus is never balanced. Pure function: reports, never raises."""
    if n_episodes <= 0:
        return False
    low, high = BALANCE_SUCCESS_RANGE
    rate = n_success / n_episodes
    if not low <= rate <= high:
        return False
    floor = BALANCE_MIN_MODE_FRACTION * n_episodes
    if failure_modes.get(FailureMode.slip.value, 0) < floor:
        return False
    if failure_modes.get(FailureMode.drop.value, 0) < floor:
        return False
    return failure_modes.get(FailureMode.divergence.value, 0) == 0


# ------------------------------------------------------------------------------------ report
class CorpusReport(BaseModel):
    """Outcome and size of a built corpus (frozen; persisted in the corpus manifest).

    ``failure_modes`` counts every episode by its catalog ``failure_mode`` (successful episodes
    are ``none``). Byte counts are measured on disk: ``telemetry`` = ``telemetry.zarr`` trees,
    ``video`` = ``*.mp4``, ``depth`` / ``seg`` = ``*_depth.zarr`` / ``*_seg.zarr``; ``total``
    adds ``model.xml`` and ``ground_truth.json``. Per-episode video/depth/seg figures divide by
    the rendered episodes only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    n_episodes: int = Field(ge=0)
    n_rendered: int = Field(ge=0)
    n_success: int = Field(ge=0)
    success_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    failure_modes: dict[str, int]
    balance_ok: bool
    pass1_wall_sec: float = Field(ge=0.0, allow_inf_nan=False)
    pass2_wall_sec: float = Field(ge=0.0, allow_inf_nan=False)
    telemetry_bytes: int = Field(ge=0)
    video_bytes: int = Field(ge=0)
    depth_bytes: int = Field(ge=0)
    seg_bytes: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    telemetry_bytes_per_episode: float = Field(ge=0.0, allow_inf_nan=False)
    video_bytes_per_rendered_episode: float = Field(ge=0.0, allow_inf_nan=False)
    depth_bytes_per_rendered_episode: float = Field(ge=0.0, allow_inf_nan=False)
    seg_bytes_per_rendered_episode: float = Field(ge=0.0, allow_inf_nan=False)
    total_bytes_per_episode: float = Field(ge=0.0, allow_inf_nan=False)
    fingerprint: Sha256Hex
    config_sha256: Sha256Hex


def _require_local_lake(settings: Settings) -> None:
    if not is_local(settings.lake_root_uri):
        raise CorpusError(
            "corpus build, fingerprint and report need a file:// lake; the configured lake is "
            "remote (ROBOSEARCH_LAKE_URI), which is not supported (ADR-0015)"
        )


def corpus_manifest_path(name: str, settings: Settings | None = None) -> Path:
    """``<data_dir>/corpora/<name>.json`` (a local operational file; holds no absolute path)."""
    cfg_settings = get_settings() if settings is None else settings
    return cfg_settings.data_dir / "corpora" / f"{_check_name(name)}.json"


def _read_manifest(path: Path) -> tuple[str, CorpusReport] | None:
    if not path.is_file():
        return None
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("not a mapping")
        data = dict[str, Any](raw)  # pyright: ignore[reportUnknownArgumentType]
        if data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ValueError("unsupported schema_version")
        report = CorpusReport.model_validate(data["report"])
        return str(data["config_sha256"]), report
    except (ValueError, KeyError, OSError) as exc:
        raise CorpusError(
            f"corrupt corpus manifest {path.name}: {type(exc).__name__}; delete it to rebuild"
        ) from exc


def _write_manifest(path: Path, config_sha256: str, report: CorpusReport) -> None:
    payload: dict[str, JsonValue] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "name": report.name,
        "config_sha256": config_sha256,
        "report": report.model_dump(mode="json"),
    }
    text = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    write_bytes(uri_from_local_path(path), text.encode())


# ----------------------------------------------------------------------- lake file walking
def _episode_files(episode_dir: Path) -> list[Path]:
    """Every regular file below ``episode_dir`` (sorted by relative path), temp entries excluded.

    Leftover ``.<8 hex>.tmp`` files **and directories** of killed workers are skipped (a temp
    directory is not descended into), so a resumed build fingerprints like a clean one.
    """
    files: list[Path] = []
    for root, dirs, names in os.walk(episode_dir):
        dirs[:] = sorted(d for d in dirs if not _TEMP_FILE.fullmatch(d))
        for name in names:
            if _TEMP_FILE.fullmatch(name) or name in _IGNORED_FILES:
                continue
            files.append(Path(root) / name)
    files.sort(key=lambda p: p.relative_to(episode_dir).as_posix())
    return files


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _episode_lines(paths: LakePaths, episode_id: str) -> list[bytes]:
    """``<episode_id>/<relative path>\\0<sha256>\\n`` for each file of the episode."""
    base = local_path_from_uri(paths.episode_dir(episode_id))
    if not base.is_dir():
        raise CorpusError(f"episode files missing in the lake: {episode_id}")
    lines: list[bytes] = []
    for file in _episode_files(base):
        rel = file.relative_to(base).as_posix()
        lines.append(f"{episode_id}/{rel}\0{_file_sha256(file)}\n".encode())
    return lines


def _normalise(value: Any, prefix: str) -> Any:
    """Rewrite every string starting with the lake root URI to a lake-relative path."""
    if isinstance(value, str):
        return value[len(prefix) :] if value.startswith(prefix) else value
    if isinstance(value, dict):
        mapping = dict[str, Any](value)  # pyright: ignore[reportUnknownArgumentType]
        return {k: _normalise(v, prefix) for k, v in mapping.items()}
    if isinstance(value, list):
        items = list[Any](value)  # pyright: ignore[reportUnknownArgumentType]
        return [_normalise(v, prefix) for v in items]
    return value


def _normalised_row(record: EpisodeRecord, lake_root: str) -> bytes:
    prefix = lake_root.rstrip("/") + "/"
    return _canonical_json(_normalise(record.model_dump(mode="json"), prefix)) + b"\n"


def corpus_fingerprint(name: str, settings: Settings | None = None) -> str:
    """sha256 identity of the corpus ``name`` in the lake of ``settings`` (see the module docs).

    Raises:
        ValueError: unsafe corpus name.
        CorpusError: a remote lake, no episodes for the run, or an episode's files are missing.
    """
    _check_name(name)
    cfg_settings = get_settings() if settings is None else settings
    _require_local_lake(cfg_settings)
    paths = LakePaths.from_settings(cfg_settings)
    records = sorted(
        Catalog(paths).query_episodes(run_id=name), key=lambda r: r.episode_id
    )  # ULIDs: unique
    if not records:
        raise CorpusError(f"no episodes for corpus {name!r} in the catalog")
    digest = hashlib.sha256()
    digest.update(_FINGERPRINT_VERSION.encode() + b"\ncatalog\n")
    for record in records:
        digest.update(_normalised_row(record, paths.root))
    digest.update(b"files\n")
    threads = max(1, min(_MAX_HASH_THREADS, cfg_settings.workers))
    ids: list[str] = [r.episode_id for r in records]

    def lines_of(episode_id: str) -> list[bytes]:
        return _episode_lines(paths, episode_id)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for lines in pool.map(lines_of, ids):
            for line in lines:
                digest.update(line)
    return digest.hexdigest()


# --------------------------------------------------------------------------- byte accounting
def _tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in _episode_files(path))


def _episode_bytes(paths: LakePaths, episode_id: str) -> dict[str, int]:
    base = local_path_from_uri(paths.episode_dir(episode_id))
    sizes = {"telemetry": 0, "video": 0, "depth": 0, "seg": 0, "total": 0}
    if not base.is_dir():
        raise CorpusError(f"episode files missing in the lake: {episode_id}")
    for entry in sorted(base.iterdir()):
        if _TEMP_FILE.fullmatch(entry.name) or entry.name in _IGNORED_FILES:
            continue
        nbytes = _tree_bytes(entry)
        sizes["total"] += nbytes
        if entry.name == "telemetry.zarr":
            sizes["telemetry"] += nbytes
        elif entry.name.endswith(".mp4"):
            sizes["video"] += nbytes
        elif entry.name.endswith("_depth.zarr"):
            sizes["depth"] += nbytes
        elif entry.name.endswith("_seg.zarr"):
            sizes["seg"] += nbytes
    return sizes


def _make_report(
    cfg: CorpusConfig,
    settings: Settings,
    *,
    pass1_wall_sec: float,
    pass2_wall_sec: float,
) -> CorpusReport:
    paths = LakePaths.from_settings(settings)
    records = Catalog(paths).query_episodes(run_id=cfg.name)
    n = len(records)
    n_rendered = sum(1 for r in records if r.rendered)
    n_success = sum(1 for r in records if r.task_success)
    modes: dict[str, int] = {}
    for r in records:
        modes[r.failure_mode.value] = modes.get(r.failure_mode.value, 0) + 1
    totals = {"telemetry": 0, "video": 0, "depth": 0, "seg": 0, "total": 0}
    for r in records:
        for key, nbytes in _episode_bytes(paths, r.episode_id).items():
            totals[key] += nbytes
    per_all = max(1, n)
    per_rendered = max(1, n_rendered)
    return CorpusReport(
        name=cfg.name,
        n_episodes=n,
        n_rendered=n_rendered,
        n_success=n_success,
        success_rate=(n_success / n) if n else 0.0,
        failure_modes=dict(sorted(modes.items())),
        balance_ok=check_balance(n, n_success, modes),
        pass1_wall_sec=pass1_wall_sec,
        pass2_wall_sec=pass2_wall_sec,
        telemetry_bytes=totals["telemetry"],
        video_bytes=totals["video"],
        depth_bytes=totals["depth"],
        seg_bytes=totals["seg"],
        total_bytes=totals["total"],
        telemetry_bytes_per_episode=totals["telemetry"] / per_all,
        video_bytes_per_rendered_episode=totals["video"] / per_rendered,
        depth_bytes_per_rendered_episode=totals["depth"] / per_rendered,
        seg_bytes_per_rendered_episode=totals["seg"] / per_rendered,
        total_bytes_per_episode=totals["total"] / per_all,
        fingerprint=corpus_fingerprint(cfg.name, settings),
        config_sha256=cfg.config_sha256(),
    )


# -------------------------------------------------------------------------------------- build
def _stored_report_still_holds(cfg: CorpusConfig, settings: Settings, report: CorpusReport) -> bool:
    """Cheap proof that the lake still matches the manifest: catalog episode and rendered counts."""
    catalog = Catalog(LakePaths.from_settings(settings))
    return (
        report.n_episodes == cfg.pass1.n_episodes
        and catalog.count_episodes(run_id=cfg.name) == report.n_episodes
        and catalog.count_episodes(run_id=cfg.name, rendered=True) == report.n_rendered
    )


def _check_pass1(cfg: CorpusConfig, summary: Pass1Summary) -> None:
    problems: list[str] = []
    if summary.failed_shards:
        problems.append(f"failed shards {summary.failed_shards}")
    if summary.skipped_shards:
        problems.append(f"shards claimed by another process {summary.skipped_shards}")
    if summary.episodes_done != cfg.pass1.n_episodes:
        problems.append(f"{summary.episodes_done}/{cfg.pass1.n_episodes} episodes done")
    if problems:
        raise CorpusError(
            f"Pass 1 of corpus {cfg.name!r} is incomplete ({'; '.join(problems)}); re-run to resume"
        )


def _check_pass2(cfg: CorpusConfig, summary: Pass2Summary, settings: Settings) -> None:
    problems: list[str] = []
    if summary.failed:
        problems.append(f"{len(summary.failed)} episodes failed to render")
    if summary.unprocessed:
        problems.append(f"{len(summary.unprocessed)} episodes unprocessed")
    if summary.skipped_not_claimable:
        problems.append(f"{summary.skipped_not_claimable} episodes not claimable")
    catalog = Catalog(LakePaths.from_settings(settings))
    records = catalog.query_episodes(run_id=cfg.name)
    eligible = sum(1 for r in records if r.failure_mode is not FailureMode.divergence)
    expected = min(cfg.render_budget(), eligible)
    got = catalog.count_episodes(run_id=cfg.name, rendered=True)
    if got != expected:
        problems.append(f"{got} episodes rendered, expected {expected}")
    if problems:
        raise CorpusError(
            f"Pass 2 of corpus {cfg.name!r} is incomplete ({'; '.join(problems)}); re-run to resume"
        )


def build_corpus(
    name_or_path: str | Path,
    *,
    settings: Settings | None = None,
    progress: Callable[[str], None] | None = None,
) -> CorpusReport:
    """Build (or resume, or verify) a corpus: Pass 1, then Pass 2, then the manifest.

    Strictly sequential in this process; both stages spawn their own workers (callers need a
    ``__main__`` guard). Idempotent: when ``corpora/<name>.json`` matches the config and the
    catalog counts, nothing runs and no byte changes. ``progress`` receives short messages.

    Raises:
        CorpusMismatchError: the manifest belongs to another configuration of the same name (a
            different config also fails the Pass 1 run manifest check).
        CorpusError: a stage did not finish (completed work is kept and the next call resumes),
            or the lake is remote (ADR-0015; refused before anything is read or written).
    """
    cfg = load_corpus_config(name_or_path)
    cfg_settings = get_settings() if settings is None else settings
    _require_local_lake(cfg_settings)
    say: Callable[[str], None] = progress if progress is not None else (lambda _message: None)
    config_sha = cfg.config_sha256()
    manifest_path = corpus_manifest_path(cfg.name, cfg_settings)

    stored = _read_manifest(manifest_path)
    if stored is not None:
        stored_sha, stored_report = stored
        if stored_sha != config_sha:
            raise CorpusMismatchError(
                f"corpus {cfg.name!r} was built from a different configuration "
                f"({stored_sha[:12]} != {config_sha[:12]}); use another data dir or name"
            )
        if _stored_report_still_holds(cfg, cfg_settings, stored_report):
            say(f"{cfg.name}: already built, nothing to do")
            return stored_report
        say(f"{cfg.name}: manifest does not match the catalog, resuming")

    def on_pass1(p: Pass1Progress) -> None:
        say(f"pass1 {cfg.name}: {p.episodes_done} episodes received ({p.shards_done} shards)")

    say(f"pass1 {cfg.name}: {cfg.pass1.n_episodes} episodes, seed {cfg.pass1.run_seed}")
    summary1 = run_pass1(cfg.pass1, run_id=cfg.name, settings=cfg_settings, progress=on_pass1)
    _check_pass1(cfg, summary1)
    say(f"pass1 {cfg.name}: done in {summary1.wall_sec:.1f} s")

    say(f"pass2 {cfg.name}: rendering {cfg.render_budget()} episodes")
    summary2 = run_pass2(cfg.pass2, run_id=cfg.name, settings=cfg_settings)
    _check_pass2(cfg, summary2, cfg_settings)
    say(f"pass2 {cfg.name}: done in {summary2.wall_sec:.1f} s")

    report = _make_report(
        cfg,
        cfg_settings,
        pass1_wall_sec=summary1.wall_sec,
        pass2_wall_sec=summary2.wall_sec,
    )
    _write_manifest(manifest_path, config_sha, report)
    say(f"{cfg.name}: fingerprint {report.fingerprint[:16]}")
    return report
