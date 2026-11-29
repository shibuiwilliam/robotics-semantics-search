"""Tier 1 table construction (phases, shapes, fingerprints) and the lake -> qrels pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.ltr.labeler import (
    LabelDataError,
    SegmentRow,
    SegmentTable,
    load_corpus_table,
    read_tier1_qrels,
    run_tier1,
    table_from_rows,
    write_tier1_run,
)
from robosearch.schemas.episode import CtrlMode, EpisodeRecord, FailureMode
from robosearch.schemas.ltr import RankingProfile
from robosearch.schemas.segment import (
    CaptionSource,
    PhaseLabel,
    SegmentType,
    SensorStats,
)
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Settings
from robosearch.storage.annotation_store import (
    AnnotationRecord,
    AnnotationStore,
    EpisodePointers,
    SegmentAnnotation,
)
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from tests.unit.ltr.test_labeler_tier1_corpus import ulid

P = RankingProfile
CORPUS = "unit-corpus"


def _row(
    ep: str,
    k: int,
    kind: str,
    a: float,
    b: float,
    phase: str | None = None,
    tokens: tuple[str, ...] = (),
) -> SegmentRow:
    return SegmentRow(
        segment_id=f"{ep}:{kind}:{k:03d}",
        episode_id=ep,
        segment_type=kind,
        start_sec=a,
        end_sec=b,
        phase_label=phase,
        robot_model="franka_panda",
        task_type="pick_and_place",
        ctrl_mode="position",
        object_mass_kg=0.5,
        surface_friction=0.7,
        failure_mode="none",
        task_success=True,
        physics_stability_score=1.0,
        object_shape="box",
        event_tokens=tokens,
    )


def _phase_table(min_frac: float = 0.5) -> SegmentTable:
    ep = ulid(1)
    rows = [
        _row(ep, 0, "event_phase", 0.0, 1.5, "APPROACH"),
        _row(ep, 1, "event_phase", 1.5, 2.0, "CONTACT"),
        _row(ep, 2, "event_phase", 2.0, 4.0, "GRASP_LIFT"),
        _row(ep, 0, "sliding_2s", 0.0, 2.0),  # APPROACH 1.5 s of 2 -> APPROACH
        _row(ep, 1, "sliding_2s", 0.5, 2.5),  # APPROACH 1.0 / 2.0 = 0.5 -> APPROACH (>= 0.5)
        _row(ep, 2, "sliding_2s", 1.0, 3.0),  # CONTACT .5, GRASP_LIFT 1.0 -> GRASP_LIFT (0.5)
        _row(ep, 3, "sliding_2s", 3.5, 5.5),  # only 0.5 s in GRASP_LIFT -> 0.25 < 0.5 -> unknown
        _row(ep, 4, "sliding_2s", 7.0, 9.0),  # no overlap -> unknown
    ]
    return table_from_rows(rows, corpus="t", fingerprint="0" * 64, phase_min_overlap_frac=min_frac)


def _phase_of(table: SegmentTable, segment_id: str) -> str | None:
    i = int(list(table.segment_ids).index(segment_id))
    return table.phase.value_at(i)


def test_dominant_phase_of_sliding_segments() -> None:
    t = _phase_table()
    ep = ulid(1)
    assert _phase_of(t, f"{ep}:event_phase:001") == "CONTACT"  # own label wins
    assert _phase_of(t, f"{ep}:sliding_2s:000") == "APPROACH"
    assert _phase_of(t, f"{ep}:sliding_2s:001") == "APPROACH"
    assert _phase_of(t, f"{ep}:sliding_2s:002") == "GRASP_LIFT"
    assert _phase_of(t, f"{ep}:sliding_2s:003") is None
    assert _phase_of(t, f"{ep}:sliding_2s:004") is None


def test_phase_overlap_threshold_is_configurable() -> None:
    strict = _phase_table(min_frac=0.6)
    ep = ulid(1)
    assert _phase_of(strict, f"{ep}:sliding_2s:001") is None  # 0.5 < 0.6
    assert _phase_of(strict, f"{ep}:sliding_2s:000") == "APPROACH"  # 0.75 >= 0.6
    loose = _phase_table(min_frac=0.2)
    assert _phase_of(loose, f"{ep}:sliding_2s:003") == "GRASP_LIFT"  # 0.25 >= 0.2


def test_episode_without_event_phases_has_no_phase() -> None:
    ep = ulid(2)
    t = table_from_rows(
        [_row(ep, 0, "sliding_2s", 0.0, 2.0), _row(ep, 1, "sliding_2s", 0.5, 2.5)],
        corpus="t",
        fingerprint="0" * 64,
    )
    assert all(t.phase.value_at(i) is None for i in range(t.n_segments))


def test_missing_values_become_unknown_codes() -> None:
    ep = ulid(3)
    base = _row(ep, 0, "sliding_2s", 0.0, 2.0)
    from dataclasses import replace

    blank = replace(
        base,
        robot_model=None,
        failure_mode=None,
        task_success=None,
        physics_stability_score=None,
        object_mass_kg=None,
        object_shape=None,
    )
    t = table_from_rows([blank], corpus="t", fingerprint="0" * 64)
    f = t.facts(0)
    assert f.robot_model is None and f.failure_mode is None and f.task_success is None
    assert f.physics_stability_score is None and f.object_mass_kg is None
    assert f.object_shape is None


def test_duplicate_segment_ids_are_rejected() -> None:
    ep = ulid(4)
    row = _row(ep, 0, "sliding_2s", 0.0, 2.0)
    with pytest.raises(LabelDataError):
        table_from_rows([row, row], corpus="t", fingerprint="0" * 64)


# --------------------------------------------------------------------------- a tiny real lake
def _episode(
    lake: LakePaths, i: int, run_id: str, mode: FailureMode, shape_mass: float
) -> EpisodeRecord:
    eid = ulid(100 + i)
    return EpisodeRecord(
        episode_id=eid,
        run_id=run_id,
        mjcf_sha256="c" * 64,
        asset_manifest_sha256="a" * 64,
        menagerie_commit="779918b2ddbc7a13109d502f1ffa1181ca69f812",
        mjcf_uri=lake.mjcf(eid),
        mujoco_version="3.2.7",
        platform="darwin-arm64",
        random_seed=i,
        controller_id="unit",
        robot_model="franka_panda" if i % 2 == 0 else "ur5e_2f85",
        task_type="pick_and_place",
        object_mass_kg=shape_mass,
        surface_friction=0.4 + 0.05 * i,
        gravity_mps2=9.81,
        ctrl_mode=CtrlMode.position,
        lighting_preset="default",
        disturbance_force_n=0.0,
        duration_sec=5.0,
        task_success=mode is FailureMode.none,
        failure_mode=mode,
        total_energy_j=1.0,
        physics_stability_score=1.0 if mode is FailureMode.none else 0.7,
        rendered=False,
    )


def _annotation(ep: EpisodeRecord, *, tokens: str = "GRASP_ACQUIRED") -> AnnotationRecord:
    from robosearch.schemas.segment import SegmentParams

    params = SegmentParams.from_episode(ep)
    stats = SensorStats(
        peak_contact_force_n=1.0,
        mean_contact_force_n=0.5,
        max_joint_torque_ratio=0.1,
        peak_slip_velocity_mps=0.0,
        ee_path_length_m=0.1,
        jerk_rms_mps3=1.0,
        power_mean_w=1.0,
        sensor_snr_db=20.0,
        anomaly_score=0.0,
        torque_sat_ratio=0.0,
        segment_entropy=0.5,
    )

    def seg(
        k: int, kind: SegmentType, a: float, b: float, phase: PhaseLabel | None
    ) -> SegmentAnnotation:
        return SegmentAnnotation(
            segment_id=f"{ep.episode_id}:{kind.value}:{k:03d}",
            episode_id=ep.episode_id,
            segment_type=kind,
            start_sec=a,
            end_sec=b,
            phase_label=phase,
            params=params,
            sensor_stats=stats,
            auto_caption_en="caption",
            auto_caption_ja="キャプション",
            caption_source=CaptionSource.template,
            mjcf_entities=("object_cylinder", "table_top"),
            event_sequence_tokens=tokens if phase is PhaseLabel.GRASP_LIFT else "",
            sax_tokens_force="FLAT_0",
            sax_tokens_slip="FLAT_0",
            sax_tokens_torque="FLAT_0",
            sax_tokens_ee_vel="FLAT_0",
        )

    return AnnotationRecord(
        layout_version=2,
        segment_schema_version=1,
        episode_id=ep.episode_id,
        run_id=ep.run_id,
        annotation_config_sha256="b" * 64,
        rendered=False,
        duration_sec=5.0,
        pointers=EpisodePointers(),
        segments=(
            seg(0, SegmentType.event_phase, 0.0, 2.0, PhaseLabel.APPROACH),
            seg(1, SegmentType.event_phase, 2.0, 4.0, PhaseLabel.GRASP_LIFT),
            seg(0, SegmentType.sliding_2s, 0.0, 2.0, None),
            seg(1, SegmentType.sliding_2s, 2.0, 4.0, None),
        ),
    )


def _lake(tmp_path: Path, n: int = 12) -> tuple[LakePaths, list[EpisodeRecord]]:
    settings = Settings(data_dir=tmp_path / "data")
    lake = LakePaths(root=uri_from_local_path(settings.lake_dir))
    modes = [FailureMode.none, FailureMode.slip, FailureMode.drop, FailureMode.none]
    eps = [_episode(lake, i, CORPUS, modes[i % 4], 0.1 + 0.1 * i) for i in range(n)]
    other = _episode(lake, 99, "other-run", FailureMode.none, 0.5)
    Catalog(lake).append_episodes([*eps, other])
    store = AnnotationStore(lake)
    for ep in [*eps, other]:
        store.write(_annotation(ep))
    return lake, eps


def test_load_corpus_table_reads_the_corpus_only(tmp_path: Path) -> None:
    lake, eps = _lake(tmp_path)
    t = load_corpus_table(lake, CORPUS)
    assert t.n_episodes == len(eps) and t.n_segments == 4 * len(eps)
    assert set(t.episodes) == {e.episode_id for e in eps}  # the other run is not in the corpus
    assert t.object_shape.vocab == ("cylinder",)
    assert "params.object_mass_kg" in t.doc_fields and "sensor_stats.sensor_snr_db" in t.doc_fields
    assert t.sequences[int(t.seq_id[0])] in {(), ("GRASP_ACQUIRED",)}
    # the sliding window [2, 4) lies in the GRASP_LIFT event phase
    i = int(list(t.segment_ids).index(f"{eps[0].episode_id}:sliding_2s:001"))
    assert t.phase.value_at(i) == "GRASP_LIFT"


def test_fingerprint_follows_annotation_content(tmp_path: Path) -> None:
    lake, eps = _lake(tmp_path)
    before = load_corpus_table(lake, CORPUS).fingerprint
    assert load_corpus_table(lake, CORPUS).fingerprint == before
    AnnotationStore(lake).write(_annotation(eps[0], tokens="GRASP_LOSS"))
    assert load_corpus_table(lake, CORPUS).fingerprint != before


def test_missing_annotation_and_unknown_corpus(tmp_path: Path) -> None:
    lake, eps = _lake(tmp_path)
    assert AnnotationStore(lake).delete(eps[0].episode_id)  # scratch tmp lake, not data/
    with pytest.raises(LabelDataError, match="not annotated"):
        load_corpus_table(lake, CORPUS)
    t = load_corpus_table(lake, CORPUS, allow_missing=True)
    assert t.n_episodes == len(eps) - 1
    with pytest.raises(LabelDataError, match="no episodes"):
        load_corpus_table(lake, "nope")


def test_end_to_end_run_writes_a_readable_versioned_directory(tmp_path: Path) -> None:
    lake, _ = _lake(tmp_path, n=30)
    table = load_corpus_table(lake, CORPUS)
    run = run_tier1(table, seed=5, per_profile={p: 6 for p in P})
    assert run.report is not None and run.report.empirical.status == "evaluated"
    out = Path(write_tier1_run(run, str(tmp_path / "labels" / "tier1")))
    assert out.parent.name == CORPUS
    assert {p.name for p in out.iterdir()} == {
        "manifest.json",
        "qrels.parquet",
        "queries.jsonl",
        "leakage_report.json",
        "leakage_report.md",
    }
    back = read_tier1_qrels(str(out))
    assert back.stats == run.qrels.stats
    # same inputs -> identical bytes in every file
    again = Path(
        write_tier1_run(
            run_tier1(table, seed=5, per_profile={p: 6 for p in P}), str(tmp_path / "again")
        )
    )
    for name in ("manifest.json", "qrels.parquet", "queries.jsonl", "leakage_report.json"):
        assert (out / name).read_bytes() == (again / name).read_bytes(), name
