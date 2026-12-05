"""Phase 6 ``mjcf_entities`` extraction and annotator wiring (ADR-0021 D-3, D-11; task P6-B2).

* scenario bodies (``bin``, ``shelf_board``, ``obstacle_<n>``, ``distractor_<n>``,
  ``stack_base_<n>``) are appended after the surfaces in document order (full-match names);
* a legacy scene yields exactly today's list (also checked over the real lake when present);
* the annotator narrates the material class and controller style of ``controller_params`` and
  leaves legacy episodes byte-identical (also against the stored ``bench-small`` annotations).
"""

# ruff: noqa: RUF001  (Japanese full-width punctuation is the expected caption text)

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.pipeline._annotate.config import (
    DEFAULT_ENVIRONMENT_BODY_PATTERNS,
    AnnotatorConfig,
    MjcfConfig,
    annotation_identity,
    identity_sha256,
    load_annotator_config,
)
from robosearch.pipeline._annotate.entities import entities_from_xml
from robosearch.pipeline._vlm.config import default_vlm_config
from robosearch.pipeline.annotator import AnnotationContext, annotate_episode, annotate_run
from robosearch.pipeline.captioner_template import default_caption_templates
from robosearch.pipeline.physics_events import default_physics_event_config
from robosearch.pipeline.sax_encoder import DEFAULT_SAX_CONFIG
from robosearch.pipeline.segmenter import DEFAULT_WINDOWING_CONFIG
from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes
from tests.p6_fixtures import SHAPES, STACK_SHAPES, TASK_TYPES, entities_for
from tests.unit.pipeline.test_annotator_support import RUN_ID, make_lake

pytestmark = pytest.mark.unit

CFG = MjcfConfig()
LEGACY_RULE = MjcfConfig(environment_body_patterns=())

# The body layout of a real legacy Franka scene (data/lake, pre-Phase-6): robot links, one target
# object, the table body with a ``table_top`` geom.
LEGACY_XML = (
    '<mujoco model="franka"><worldbody>'
    '<body name="table"><geom name="table_top" type="box" size=".5 .5 .02"/></body>'
    '<body name="robot_mount"><body name="link1"><body name="link2"><body name="link7">'
    '<body name="attachment"><body name="hand_left_finger"/><body name="hand_right_finger"/>'
    "</body></body></body></body></body>"
    '<body name="object_box"><freejoint name="object_box_joint"/>'
    '<geom name="object_box_geom" type="box" size=".03 .03 .03"/></body>'
    '<body name="object_cylinder"><geom name="object_cylinder_geom" type="cylinder"/></body>'
    "</worldbody></mujoco>"
)


def scenario_xml(entities: tuple[str, ...], *, parts_first: bool = False) -> str:
    """An MJCF with ``table_top`` as a geom and every other entity as a body (document order)."""
    bodies = [e for e in entities if e != "table_top"]
    objects = [b for b in bodies if b.startswith("object_")]
    parts = [b for b in bodies if not b.startswith("object_")]
    order = [*parts, *objects] if parts_first else [*objects, *parts]
    inner = "".join(
        f'<body name="{name}"><geom name="{name}_geom" type="box" size=".02 .02 .02"/></body>'
        for name in order
    )
    return (
        '<mujoco model="s"><worldbody><body name="robot_mount"><body name="link1"/></body>'
        f'<body name="table"><geom name="table_top" type="box" size=".5 .5 .02"/></body>{inner}'
        "</worldbody></mujoco>"
    )


# ------------------------------------------------------------------------------- extraction
def test_shipped_patterns_are_the_d3_part_names() -> None:
    assert load_annotator_config().mjcf.environment_body_patterns == (
        DEFAULT_ENVIRONMENT_BODY_PATTERNS
    )
    assert DEFAULT_ENVIRONMENT_BODY_PATTERNS == (
        "bin",
        "shelf_board",
        "obstacle_[0-9]+",
        "distractor_[0-9]+",
        "stack_base_[0-9]+",
    )


@pytest.mark.parametrize("task", TASK_TYPES)
def test_scenario_scenes_yield_the_d3_names(task: str) -> None:
    for shape in STACK_SHAPES if task == "stack" else SHAPES:
        counts = [(0, 0, 0)]
        if task == "cluttered_pick":
            counts = [(1, 2, 0), (2, 5, 0)]
        elif task == "stack":
            counts = [(0, 0, 1), (0, 0, 2)]
        for n_obs, n_dis, n_base in counts:
            expected = entities_for(
                task, shape, n_obstacles=n_obs, n_distractors=n_dis, n_stack_base=n_base
            )
            for parts_first in (False, True):
                xml = scenario_xml(expected, parts_first=parts_first)
                assert entities_from_xml(xml, CFG) == expected, (task, shape, parts_first)
            # without the patterns: today's rule (target + table only)
            assert entities_from_xml(scenario_xml(expected), LEGACY_RULE) == (
                f"object_{shape}",
                "table_top",
            )


def test_patterns_are_full_match_on_bodies_only_and_unique() -> None:
    xml = (
        '<mujoco><worldbody><geom name="table_top"/>'
        '<body name="distractor_2"/><body name="object_sphere"/>'
        '<body name="bin_2"/><body name="Bin"/><body name="my_bin"/>'  # not "bin"
        '<body name="obstacle_"/><body name="obstacle_x"/><body name="obstacle_1a"/>'
        '<body name="shelf_board_back"/><body name="stack_base"/>'
        '<geom name="bin"/><site name="obstacle_9"/>'  # not bodies
        '<body name="distractor_10"/><body name="distractor_2"/>'  # duplicate
        '<body name="obstacle_1"><body name="stack_base_1"/></body>'  # nested
        "</worldbody></mujoco>"
    )
    assert entities_from_xml(xml, CFG) == (
        "object_sphere",
        "table_top",
        "distractor_2",
        "distractor_10",
        "obstacle_1",
        "stack_base_1",
    )


def test_legacy_scene_yields_exactly_todays_list() -> None:
    expected = ("object_box", "object_cylinder", "table_top")
    assert entities_from_xml(LEGACY_XML, CFG) == expected
    assert entities_from_xml(LEGACY_XML, LEGACY_RULE) == expected


def test_invalid_patterns_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid environment body pattern"):
        MjcfConfig(environment_body_patterns=("obstacle_[0-9",))
    with pytest.raises(ValueError, match="empty pattern"):
        MjcfConfig(environment_body_patterns=("",))
    with pytest.raises(ValueError, match="duplicates"):
        MjcfConfig(environment_body_patterns=("bin", "bin"))
    bad = tmp_path / "bad.yaml"
    bad.write_text("mjcf:\n  environment_body_patterns: ['(']\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid environment body pattern"):
        load_annotator_config(bad)


# ----------------------------------------------------------------------- annotator wiring
def _context(config: AnnotatorConfig | None = None) -> AnnotationContext:
    cfg = load_annotator_config() if config is None else config
    vlm = default_vlm_config().model_copy(update={"enabled": False})
    events = default_physics_event_config()
    templates = default_caption_templates()
    identity = annotation_identity(
        config=cfg,
        windowing=DEFAULT_WINDOWING_CONFIG,
        events=events,
        sax=DEFAULT_SAX_CONFIG,
        templates=templates,
        vlm=vlm,
        captioner_identity=None,
    )
    return AnnotationContext(
        config=cfg,
        windowing=DEFAULT_WINDOWING_CONFIG,
        events=events,
        sax=DEFAULT_SAX_CONFIG,
        templates=templates,
        vlm=vlm,
        config_sha256=identity_sha256(identity),
    )


def _episode(lake: LakePaths) -> EpisodeRecord:
    (ep,) = Catalog(lake).query_episodes(run_id=RUN_ID)
    return ep


def test_annotator_narrates_scenario_facts_and_entities(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 1, rendered=())
    ep = _episode(tiny.lake)
    entities = entities_for("shelf_place", "capsule")
    write_bytes(str(tiny.lake.mjcf(ep.episode_id)), scenario_xml(entities).encode("utf-8"))
    scenario = ep.model_copy(
        update={
            "task_type": "shelf_place",
            "task_success": False,
            "failure_mode": FailureMode.timeout,
            "controller_params": {
                "controller_style": "aggressive",
                "material_class": "metal",
                "n_distractors": 0,
                "n_obstacles": 0,
                "place_target": "shelf",
                "scenario_config_sha256": "e" * 64,
                "shelf_height_m": 0.12,
            },
        }
    )
    record = annotate_episode(scenario, tiny.lake, _context()).record
    assert record.segments
    for seg in record.segments:
        assert seg.mjcf_entities == entities
        assert "shelf placement of a metal capsule" in seg.auto_caption_en
        assert ", with a shelf, with an aggressive controller" in seg.auto_caption_en
        assert seg.auto_caption_ja.startswith("Franka Pandaによる棚への配置（")
        assert "金属製のカプセル" in seg.auto_caption_ja and "棚あり、攻撃的な制御で" in (
            seg.auto_caption_ja
        )
        assert seg.auto_caption_en.endswith("The episode fails due to a timeout.")


def test_annotator_without_scenario_keys_is_unchanged(tmp_path: Path) -> None:
    """A legacy episode (no scenario keys, legacy model.xml) annotates byte-identically to the
    pre-Phase-6 rule (empty patterns) and to the full stage."""
    tiny = make_lake(tmp_path, 2, rendered=())
    report = annotate_run(RUN_ID, settings=tiny.settings)
    assert report.ok and report.annotated == 2
    store = AnnotationStore(tiny.lake)
    for ep in Catalog(tiny.lake).query_episodes(run_id=RUN_ID):
        assert not ep.controller_params
        stored = store.read(ep.episode_id)
        assert stored is not None
        today = annotate_episode(ep, tiny.lake, _context()).record
        legacy_rule = annotate_episode(
            ep,
            tiny.lake,
            _context(AnnotatorConfig(mjcf=MjcfConfig(environment_body_patterns=()))),
        ).record
        assert today.segments == stored.segments == legacy_rule.segments
        # legacy controller_params keys (no material/style) change nothing either
        noisy = ep.model_copy(update={"controller_params": {"controller_kp_scale": 1.2}})
        assert annotate_episode(noisy, tiny.lake, _context()).record.segments == stored.segments


# ------------------------------------------------------------------- real lake (read-only)
REPO_LAKE = Path(__file__).resolve().parents[3] / "data" / "lake"
_CATALOG = REPO_LAKE / "catalog" / "episodes.parquet"
_N_LAKE_EPISODES = 24


@pytest.mark.integration
@pytest.mark.skipif(not _CATALOG.is_file(), reason="data/lake is absent (no bench-small corpus)")
def test_bench_small_annotations_reproduce_byte_identically() -> None:
    """Legacy byte identity on real data: the stored ``bench-small`` annotations (written by the
    pre-Phase-6 code) equal a fresh annotation with the Phase 6 code, segment for segment
    (entities, captions, tokens, stats). Read-only: nothing is persisted."""
    lake = LakePaths(root=uri_from_local_path(REPO_LAKE))
    store = AnnotationStore(lake)
    episodes = sorted(
        Catalog(lake).query_episodes(run_id="bench-small"), key=lambda e: e.episode_id
    )
    episodes = [e for e in episodes if store.has(e.episode_id)][:_N_LAKE_EPISODES]
    if not episodes:
        pytest.skip("no annotated bench-small episodes in data/lake")
    ctx = _context()
    robots: set[str] = set()
    for ep in episodes:
        assert not {"material_class", "controller_style"} & set(ep.controller_params)
        stored = store.read(ep.episode_id)
        assert stored is not None
        fresh = annotate_episode(ep, lake, ctx).record
        assert fresh.segments == stored.segments, ep.episode_id
        robots.add(ep.robot_model)
    assert len(robots) == 2  # both legacy arms covered


@pytest.mark.integration
@pytest.mark.skipif(not _CATALOG.is_file(), reason="data/lake is absent")
def test_legacy_lake_models_yield_todays_entities() -> None:
    models = sorted((REPO_LAKE / "episodes").glob("*/model.xml"))[:300]
    if not models:
        pytest.skip("no model.xml in data/lake")
    for path in models:
        xml = path.read_bytes()
        assert entities_from_xml(xml, CFG) == entities_from_xml(xml, LEGACY_RULE), path.parent.name
