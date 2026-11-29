"""P3-23a: the latency run skips unplannable Tier 1 queries; ``--config`` works from anywhere."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._eval.config import (
    EvalConfigError,
    default_eval_config_path,
    eval_config_sha256,
    load_eval_config,
    repo_root,
    resolve_collect_config,
)
from robosearch.ltr._eval.data import config_hashes, sha256_of_file
from robosearch.ltr._eval.runner import plan_tier1, split_plannable
from robosearch.ltr._labels.queries import LabeledQuery, QueryIntent, WaveformSpec
from robosearch.ltr.evaluation import build_run_parts, run_id_of
from robosearch.schemas import RankingProfile

from .test_collect_support import SIMILAR, FakeRouter, waveform_maker

pytestmark = pytest.mark.unit
P = RankingProfile
SEED = "01" + "0" * 24
SEG = f"{SEED}:event_phase:000"


class _PlanStack:
    def __init__(self, rows: int) -> None:
        self.router = FakeRouter()
        self.similar = SIMILAR
        self.waveform_maker = waveform_maker(rows)


def _query(ordinal: int, **kw: object) -> LabeledQuery:
    return LabeledQuery.build(
        profile=P.sensor_anomaly_debug,
        kind="waveform",
        intent=QueryIntent(),
        seed_episode_id=SEED,
        seed_segment_id=SEG,
        split="test",
        fold=0,
        ordinal=ordinal,
        **kw,  # type: ignore[arg-type]
    )


def _wave(seed: int) -> WaveformSpec:
    return WaveformSpec.model_validate(
        {
            "episode_id": SEED,
            "segment_id": SEG,
            "start_sec": 1.0,
            "end_sec": 3.0,
            "time_warp": 1.0,
            "noise_rel": 0.05,
            "amp_scale": 1.0,
            "seed": seed,
        }
    )


def _dump(raw: dict[str, Any]) -> str:
    return yaml.safe_dump(raw)  # pyright: ignore[reportUnknownMemberType]


# ---------------------------------------------------------------------------- 1. plan_error skip
def test_unplannable_queries_are_split_off_with_the_quality_runs_reason() -> None:
    good_a, good_b = _query(0, waveform=_wave(1)), _query(2, waveform=_wave(3))
    bad = _query(1, waveform=_wave(2))
    stack = _PlanStack(rows=100)
    assert plan_tier1(stack, good_a)[0] is not None

    short = _PlanStack(
        rows=3
    )  # below the DTW minimum: the waveform is dropped, no text -> unusable
    call, drop = plan_tier1(short, bad)
    assert call is None and drop is not None
    assert drop.reason.startswith("plan_error: ") and drop.tier == 1
    assert drop.query_id == bad.query_id and drop.profile == P.sensor_anomaly_debug.value

    plannable, dropped = split_plannable(stack, [good_a, good_b])
    assert plannable == [good_a, good_b] and dropped == []
    plannable, dropped = split_plannable(short, [good_a, bad, good_b])
    assert plannable == [] and [d.query_id for d in dropped] == [
        good_a.query_id,
        bad.query_id,
        good_b.query_id,
    ]


def test_a_failing_router_is_a_plan_error_not_a_crash() -> None:
    class Boom(_PlanStack):
        def __init__(self) -> None:
            super().__init__(rows=100)

            class R:
                def route_with_diagnostics(self, text: str, *, waveform: object = None) -> object:
                    raise RuntimeError("router down")

            self.router = R()  # type: ignore[assignment]

    q = LabeledQuery.build(
        profile=P.sensor_anomaly_debug,
        kind="event",
        intent=QueryIntent(),
        seed_episode_id=SEED,
        seed_segment_id=SEG,
        split="test",
        fold=0,
        ordinal=0,
        text="force spike then slip",
        lang="en",
        param_targets={"object_mass_kg": 0.3},
    )
    call, drop = plan_tier1(Boom(), q)  # type: ignore[arg-type]
    assert call is None and drop is not None and drop.reason == "plan_error: RuntimeError"


# -------------------------------------------------------------------------------- 2. --config
def _scratch(tmp_path: Path, **overrides: object) -> Path:
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    for key, value in overrides.items():
        raw["inputs"][key] = value
    out = tmp_path / "eval.yaml"
    out.write_text(_dump(raw), encoding="utf-8")
    return out


def test_repo_root_does_not_depend_on_a_config_location() -> None:
    assert repo_root() == Path(__file__).resolve().parents[3]
    assert (repo_root() / "configs" / "ltr" / "collect.yaml").is_file()


def test_a_scratch_config_anywhere_equals_the_repo_config(tmp_path: Path) -> None:
    scratch = _scratch(tmp_path)  # no collect.yaml beside it; content equal to the repo's
    repo_cfg, scratch_cfg = load_eval_config(), load_eval_config(scratch)
    assert eval_config_sha256(scratch_cfg) == eval_config_sha256(repo_cfg)
    repo_collect = repo_root() / "configs" / "ltr" / "collect.yaml"
    assert resolve_collect_config(scratch_cfg, scratch) == repo_collect
    assert resolve_collect_config(repo_cfg, default_eval_config_path()) == repo_collect


def _parts(cfg_path: Path) -> dict[str, object]:
    cfg = load_eval_config(cfg_path)
    collect = resolve_collect_config(cfg, cfg_path)
    hashes = {**config_hashes(repo_root()), "ltr/collect.yaml": sha256_of_file(collect)}
    return build_run_parts(
        eval_sha256=eval_config_sha256(cfg),
        config_hashes=hashes,
        tier1_manifest_sha256="t1",
        tier2=None,
        models={},
        limit=None,
        split="test",
        profiles_sha256="p",
    )


def test_run_id_parts_match_for_equal_content_and_record_hashes_not_paths(tmp_path: Path) -> None:
    scratch = _scratch(tmp_path)
    assert _parts(scratch) == _parts(default_eval_config_path())
    assert run_id_of(_parts(scratch)) == run_id_of(_parts(default_eval_config_path()))

    # an explicit override (a copy of collect.yaml in the scratch dir, same content): only the
    # eval hash differs (the key is part of the config), the collect hash is that of the content
    copy = tmp_path / "my_collect.yaml"
    copy.write_bytes((repo_root() / "configs" / "ltr" / "collect.yaml").read_bytes())
    over = _scratch(tmp_path, collect_config="my_collect.yaml")
    a, b = _parts(over), _parts(default_eval_config_path())
    assert a["collect"] == b["collect"] and a["configs"] == b["configs"]
    assert a["eval"] != b["eval"]
    assert str(tmp_path) not in repr(a)
    cfg = load_eval_config(over)
    assert resolve_collect_config(cfg, over) == tmp_path.resolve() / "my_collect.yaml"


def test_another_collect_content_is_another_hash_and_run_id(tmp_path: Path) -> None:
    other = tmp_path / "other_collect.yaml"
    text = (repo_root() / "configs" / "ltr" / "collect.yaml").read_text(encoding="utf-8")
    other.write_text(text + "\n# changed\n", encoding="utf-8")
    cfg_path = _scratch(tmp_path, collect_config=str(other))  # absolute path
    cfg = load_eval_config(cfg_path)
    assert resolve_collect_config(cfg, cfg_path) == other
    assert run_id_of(_parts(cfg_path)) != run_id_of(_parts(default_eval_config_path()))


def test_collect_config_is_optional(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    del raw["inputs"]["collect_config"]
    path = tmp_path / "eval.yaml"
    path.write_text(_dump(raw), encoding="utf-8")
    cfg = load_eval_config(path)
    assert cfg.inputs.collect_config is None
    assert resolve_collect_config(cfg, path) == repo_root() / "configs" / "ltr" / "collect.yaml"
    raw["inputs"]["collect_config"] = ""
    path.write_text(_dump(raw), encoding="utf-8")
    with pytest.raises(EvalConfigError):
        load_eval_config(path)
