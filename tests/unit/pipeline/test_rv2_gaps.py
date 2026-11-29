"""RV-2 mutation-review gaps of the pipeline (each test pins one named mutant)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.pipeline._embed.config import TextConfig
from robosearch.pipeline._embed.keyframes import select_keyframe_indices
from robosearch.pipeline._events.kernels import hysteresis_mask
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.embedders import EmbeddingBundle, EmbeddingStage, TextEmbedStage
from robosearch.pipeline.indexer import IndexReport, index_run
from robosearch.providers.base import EmbedRole
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from tests.unit.pipeline.test_annotator_support import RUN_ID, make_lake
from tests.unit.pipeline.test_embedders import seg
from tests.unit.pipeline.test_vlm_captioner_checker import _base, _rules  # pyright: ignore[reportPrivateUsage]

pytestmark = pytest.mark.unit

F32 = NDArray[np.float32]


# ------------------------------------------------------------------------ e12 keyframe tie
def test_keyframe_tie_picks_the_earlier_frame() -> None:
    ts = np.array([0.0, 1.0])
    chosen = select_keyframe_indices(ts, 0.0, 1.0, [0.5])  # 0.5 s is equidistant to both
    assert chosen.tolist() == [0]
    # a non-tie goes to the nearer one on either side
    assert select_keyframe_indices(ts, 0.0, 1.0, [0.6]).tolist() == [1]
    assert select_keyframe_indices(ts, 0.0, 1.0, [0.4]).tolist() == [0]


# ----------------------------------------------------------------- e34/e35 text embedding rows
class _Scaled(MockTextEmbedder):
    """Violates the unit-norm contract on purpose: rows are 5x too long; one text is all zero."""

    def embed_texts(self, texts: Sequence[str], *, role: EmbedRole = "document") -> F32:
        out = super().embed_texts(texts, role=role) * np.float32(5.0)
        for i, t in enumerate(texts):
            if "ZERO" in t:
                out[i] = 0.0
        return out.astype(np.float32)


def test_text_rows_are_renormalised_whatever_the_provider_returns() -> None:
    stage = TextEmbedStage(_Scaled(32))
    (res,) = stage.embed([seg(0, caption="the arm lifts the box")])["text_emb"]
    assert res.vector is not None and res.reasons == ()
    norm = float(np.linalg.norm(res.vector.astype(np.float64)))
    assert norm == pytest.approx(1.0, abs=2e-3)  # float16 rounding only
    reference = MockTextEmbedder(32).embed_texts(
        [stage.compose(seg(0, caption="the arm lifts the box"))]
    )
    assert np.allclose(res.vector.astype(np.float64), reference[0], atol=2e-3)


def test_a_degenerate_text_row_keeps_its_reason_and_is_exactly_zero() -> None:
    stage = TextEmbedStage(_Scaled(32), TextConfig(batch_size=4))
    ok, zero = stage.embed([seg(0, caption="fine"), seg(1, caption="ZERO row")])["text_emb"]
    assert ok.reasons == ()
    assert zero.vector is not None and not zero.vector.any()
    assert [r.code for r in zero.reasons] == ["degenerate_text"]


# --------------------------------------------------------------------- h01/h02 hysteresis edges
def test_hysteresis_is_inclusive_on_enter_and_strict_on_leave() -> None:
    x = np.array([0.0, 1.0, 0.5, 0.4, 0.99, 1.0], dtype=np.float64)
    mask = hysteresis_mask(x, enter=1.0, leave=0.5)
    # 1.0 == enter turns on; 0.5 == leave stays on (leaves only below); 0.4 turns off;
    # 0.99 < enter stays off; 1.0 turns on again
    assert mask.tolist() == [False, True, True, False, False, True]
    assert hysteresis_mask(np.array([0.5, 0.5]), enter=0.5, leave=0.5).tolist() == [True, True]


# --------------------------------------------------------------------------- g21 R3 unknown mode
def test_wrong_timeout_rule_is_off_without_a_known_failure_mode() -> None:
    text = "The episode ends in a timeout."
    assert "R3_wrong_timeout" not in _rules(text, _base(failure_mode=None))
    assert "R3_wrong_timeout" not in _rules(text, _base(failure_mode="timeout", task_success=False))
    assert "R3_wrong_timeout" in _rules(text, _base(failure_mode="collision", task_success=False))


# ------------------------------------------------------------------ d52 / d53 index report
def test_index_report_is_not_ok_when_documents_were_rejected() -> None:
    assert IndexReport("i", "r", "0" * 64).ok
    assert not IndexReport("i", "r", "0" * 64, rejected=1).ok
    assert not IndexReport("i", "r", "0" * 64, failed={"e": "x"}).ok
    assert not IndexReport("i", "r", "0" * 64, busy=["e"]).ok


def test_every_bundle_is_checked_against_the_manifest_dims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = make_lake(tmp_path, 2, rendered=())
    annotate_run(RUN_ID, settings=tiny.settings)
    real = EmbeddingStage.embed

    def short_text(self: EmbeddingStage, segments: Sequence[object]) -> list[EmbeddingBundle]:
        out = real(self, segments)  # type: ignore[arg-type]
        return [
            EmbeddingBundle(
                segment_id=b.segment_id,
                text=b.text[:-1],  # 47 instead of 48 dims: the manifest says 48
                motion_canonical=b.motion_canonical,
                video_wrist=b.video_wrist,
                video_third=b.video_third,
                motion_robot=b.motion_robot,
                reasons=b.reasons,
            )
            for b in out
        ]

    monkeypatch.setattr(EmbeddingStage, "embed", short_text)
    report = index_run(
        RUN_ID,
        index_name="dims",
        settings=tiny.settings,
        providers={
            "text_embed": MockTextEmbedder(48),
            "ts_embed": MockTSEmbedder(32),
            "video_embed": MockImageTextEmbedder(64),
        },
    )
    assert not report.ok and report.indexed == 0 and report.docs_in_index == 0
    assert all("ManifestMismatchError" in msg for msg in report.failed.values())
