"""``robosearch search --usecase --max-per-episode --exclude-same-episode`` and ``robosearch
similar`` (ADR-0021 D-9, D-10; PLAN P6-D1).

Hermetic: ``build_default_services`` is replaced by services over the brute-force reference
backend fed with the Phase 6 fixture corpus (no models, no index on disk). Covered: help texts,
a plain ``search`` runs exactly the old call, the preset / shaping precedence, the JSON output,
``similar`` with keep / vary / outcome and its errors (usage errors exit 2, request errors exit 1
with one ``error:`` line).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.api.state import Services
from robosearch.cli import app
from robosearch.schemas import (
    OutcomeRelation,
    RankingProfile,
    ResultShaping,
    SearchRequest,
    SegmentDocument,
    UseCaseExample,
    UseCasePreset,
    VariationAxis,
    VariationRequest,
)
from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse
from robosearch.search.usecases import UseCaseRegistry, default_usecases
from robosearch.search.variation import axis_value
from tests.integration.reference_backend import ReferenceIndexBackend
from tests.p6_fixtures import P6Episode, make_p6_segment, p6_corpus, p6_episodes
from tests.unit.search.test_orchestrator_support import contract_manifest

pytestmark = pytest.mark.unit

runner = CliRunner()
K = VariationAxis
NO_OBJECT = make_p6_segment(P6Episode(number=70, entities_override=("table_top",), n_segments=1), 0)


def seed_of(number: int) -> SegmentDocument:
    return make_p6_segment(next(e for e in p6_episodes() if e.number == number), 0)


class Spy(SearchOrchestrator):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.search_calls: list[dict[str, Any]] = []
        self.request_calls: list[SearchRequest] = []
        self.similar_calls: list[dict[str, Any]] = []

    def search(self, text: str | None = None, **kwargs: Any) -> SearchResponse:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.search_calls.append({"text": text, **kwargs})
        return super().search(text, **kwargs)

    def search_request(self, request: SearchRequest, **kwargs: Any) -> SearchResponse:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.request_calls.append(request)
        return super().search_request(request, **kwargs)

    def similar_to_segment(self, segment_id: str, **kwargs: Any) -> SearchResponse:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.similar_calls.append({"segment_id": segment_id, **kwargs})
        return super().similar_to_segment(segment_id, **kwargs)


class Wiring:
    """What the patched ``build_default_services`` handed out."""

    def __init__(self) -> None:
        self.backend = ReferenceIndexBackend(None, contract_manifest())
        assert self.backend.feed((*p6_corpus(), NO_OBJECT)).n_failed == 0
        self.usecases: UseCaseRegistry | None = None
        self.orchestrators: list[Spy] = []
        self.index_names: list[str] = []
        self.closed = 0

    @property
    def orch(self) -> Spy:
        return self.orchestrators[-1]

    def build(self, _settings: object, *, index_name: str, **_kwargs: object) -> Services:
        self.index_names.append(index_name)
        orch = Spy(self.backend, usecases=self.usecases, query_id_factory=lambda: "q-cli")
        self.orchestrators.append(orch)

        def closed() -> None:
            self.closed += 1

        return Services(orch, self.backend, closers=[closed])


@pytest.fixture
def wiring(monkeypatch: pytest.MonkeyPatch) -> Iterator[Wiring]:
    wired = Wiring()
    monkeypatch.setattr("robosearch.api.state.build_default_services", wired.build)
    yield wired


def run(*argv: str) -> Any:
    return runner.invoke(app, list(argv), env={"COLUMNS": "200"})


def payload(result: Any) -> dict[str, Any]:
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert isinstance(data, dict)
    return data  # pyright: ignore[reportUnknownVariableType]


def error_lines(stderr: str) -> list[str]:
    return [ln for ln in stderr.splitlines() if ln.startswith("error:")]


# ----------------------------------------------------------------------------------- help
def test_search_help_lists_the_new_options() -> None:
    result = run("search", "--help")
    assert result.exit_code == 0
    for option in ("--usecase", "--max-per-episode", "--exclude-same-episode",
                   "--include-same-episode", "--top-k", "--profile", "--json"):  # fmt: skip
        assert option in result.stdout, option


def test_similar_help_lists_its_options() -> None:
    result = run("similar", "--help")
    assert result.exit_code == 0
    for option in ("segment_id", "--keep", "--vary", "--outcome", "--usecase",
                   "--max-per-episode", "--exclude-same-episode", "--index-name", "--top-k",
                   "--profile", "--json"):  # fmt: skip
        assert option in result.stdout, option
    assert "similar" in run("--help").stdout


# ---------------------------------------------------------------------------------- search
def test_a_plain_search_runs_the_old_call(wiring: Wiring) -> None:
    data = payload(run("search", "pick up a box", "--json"))
    orch = wiring.orch
    assert not orch.request_calls
    [call] = orch.search_calls
    assert call == {"text": "pick up a box", "top_k": 10, "profile": None}
    assert data["hits"] and len(data["hits"]) <= 10
    assert wiring.closed == 1 and wiring.index_names == ["default"]


def test_search_with_a_preset_runs_the_request_with_its_precedence(wiring: Wiring) -> None:
    data = payload(run("search", "box", "--usecase", "qa_failure_triage", "--json"))
    [request] = wiring.orch.request_calls
    assert request.usecase == "qa_failure_triage" and "top_k" not in request.model_fields_set
    call = wiring.orch.search_calls[-1]
    assert call["top_k"] == 20  # the preset's
    assert call["shaping"] == ResultShaping(max_per_episode=1, exclude_same_episode=True)
    assert call["usecase"] == default_usecases().get("qa_failure_triage")
    assert "usecase applied: qa_failure_triage" in data["notes"]
    episodes = Counter(h["episode_id"] for h in data["hits"])
    assert data["hits"] and max(episodes.values()) == 1
    assert all(h["task_success"] is False for h in data["hits"])


def test_search_options_beat_the_preset(wiring: Wiring) -> None:
    argv = ["search", "box", "--usecase", "dataset_curation", "--top-k", "4",
            "--profile", "sim_config_match", "--max-per-episode", "2",
            "--include-same-episode", "--json"]  # fmt: skip
    data = payload(run(*argv))
    call = wiring.orch.search_calls[-1]
    assert call["top_k"] == 4 and call["profile"] == RankingProfile.sim_config_match
    assert call["shaping"] == ResultShaping(max_per_episode=2, exclude_same_episode=False)
    assert data["ranking_profile"] == "sim_config_match" and len(data["hits"]) <= 4


def test_search_shaping_without_a_preset_keeps_the_cli_top_k(wiring: Wiring) -> None:
    result = run("search", "box", "--max-per-episode", "1")
    assert result.exit_code == 0, result.output
    call = wiring.orch.search_calls[-1]
    assert call["top_k"] == 10 and call["shaping"] == ResultShaping(max_per_episode=1)
    assert "note: result shaping" in result.stdout


def test_a_preset_without_top_k_keeps_the_cli_default(wiring: Wiring) -> None:
    examples = (UseCaseExample(en="a", ja="あ"), UseCaseExample(en="b", ja="い"))
    wiring.usecases = UseCaseRegistry.of(
        [UseCasePreset(name="no_top_k", description="d", example_queries=examples)]
    )
    assert run("search", "box", "--usecase", "no_top_k").exit_code == 0
    assert wiring.orch.search_calls[-1]["top_k"] == 10


def test_search_with_an_unknown_preset_is_one_error_line(wiring: Wiring) -> None:
    result = run("search", "box", "--usecase", "no_such_preset")
    assert result.exit_code == 1
    [line] = error_lines(result.stderr)
    assert "unknown usecase 'no_such_preset'" in line and "qa_failure_triage" in line
    assert wiring.closed == 1


@pytest.mark.parametrize(
    "extra", [["--max-per-episode", "0"], ["--max-per-episode", "1001"], ["--usecase"]]
)
def test_search_usage_errors_exit_2(extra: list[str]) -> None:
    assert run("search", "box", *extra).exit_code == 2


# --------------------------------------------------------------------------------- similar
def test_similar_plain_json(wiring: Wiring) -> None:
    seed = seed_of(40)
    data = payload(run("similar", seed.segment_id, "--json"))
    assert data["seed_segment_id"] == seed.segment_id and data["query"] is None
    assert data["ranking_profile"] == "scene_discovery"
    assert seed.segment_id not in {h["segment_id"] for h in data["hits"]}
    assert len(data["hits"]) == 20  # the profile's top_k
    call = wiring.orch.similar_calls[-1]
    assert call["top_k"] is None and call["variation"] == VariationRequest()
    assert call["shaping"] == ResultShaping()


def test_similar_keep_vary_outcome(wiring: Wiring) -> None:
    seed = seed_of(30)
    argv = ["similar", seed.segment_id, "--keep", "robot_model,task_type",
            "--keep", "object", "--outcome", "OPPOSITE", "--exclude-same-episode",
            "--top-k", "50", "--json"]  # fmt: skip
    data = payload(run(*argv))
    variation = VariationRequest(
        keep=(K.robot_model, K.task_type, K.object_entity), outcome=OutcomeRelation.opposite
    )
    assert wiring.orch.similar_calls[-1]["variation"] == variation
    docs = wiring.backend.fetch([h["segment_id"] for h in data["hits"]])
    assert docs
    for doc in docs:
        assert doc.episode_id != seed.episode_id
        assert doc.params.task_success != seed.params.task_success
        for axis in variation.keep:
            assert axis_value(doc, axis) == axis_value(seed, axis)
    assert any(n.startswith("variation: ") for n in data["notes"])


def test_similar_with_a_preset_and_an_empty_keep(wiring: Wiring) -> None:
    seed = seed_of(40)
    result = run("similar", seed.segment_id, "--usecase", "device_recall")
    assert result.exit_code == 0, result.output
    call = wiring.orch.similar_calls[-1]
    assert call["top_k"] == 10 and call["profile"] == RankingProfile.sim_config_match
    assert call["variation"] == VariationRequest(keep=(K.robot_model, K.task_type))
    assert "note: usecase applied: device_recall" in result.stdout
    assert result.stdout.splitlines()[0].split()[:2] == ["#", "segment_id"]
    result = run("similar", seed.segment_id, "--usecase", "device_recall", "--keep", "")
    assert result.exit_code == 0, result.output
    assert wiring.orch.similar_calls[-1]["variation"] == VariationRequest()


@pytest.mark.parametrize(
    "extra",
    [
        ["--keep", "bogus"],
        ["--vary", "robot_model,nope"],
        ["--outcome", "sideways"],
        ["--max-per-episode", "0"],
        ["--top-k", "0"],
        ["--profile", "nonsense"],
    ],
)
def test_similar_usage_errors_exit_2(wiring: Wiring, extra: list[str]) -> None:
    result = run("similar", seed_of(40).segment_id, *extra)
    assert result.exit_code == 2, result.output
    assert not wiring.orchestrators  # rejected before any service is built


def test_similar_without_a_segment_id_is_a_usage_error() -> None:
    assert run("similar").exit_code == 2


@pytest.mark.parametrize(
    ("segment", "extra", "expected"),
    [
        (None, ["--keep", "robot_model", "--vary", "robot_model"], "invalid_variation"),
        (None, ["--usecase", "no_such_preset"], "unknown usecase"),
        (NO_OBJECT.segment_id, ["--vary", "object"], "seed_has_no_object"),
        ("01JF6P6Z000000000000009999:sliding_2s:0000", [], "is not in the index"),
    ],
)
def test_similar_request_errors_exit_1_with_one_line(
    wiring: Wiring, segment: str | None, extra: list[str], expected: str
) -> None:
    result = run("similar", segment or seed_of(40).segment_id, *extra)
    assert result.exit_code == 1, result.output
    [line] = error_lines(result.stderr)
    assert expected in line
    assert "Traceback" not in result.output
    assert wiring.closed == 1


# ------------------------------------------------------------- the cap on the effective top_k
@pytest.mark.parametrize(
    ("cap", "argv"),
    [
        (49, ["search", "box", "--usecase", "dataset_curation"]),  # the preset's 50
        (9, ["search", "box", "--usecase", "device_recall"]),  # the preset's 10
        (19, ["similar", "<seed>"]),  # the profile's 20
        (9, ["similar", "<seed>", "--usecase", "device_recall"]),
        (19, ["similar", "<seed>", "--profile", "sim_config_match"]),
    ],
)
def test_the_effective_top_k_is_capped_like_the_option(
    wiring: Wiring, monkeypatch: pytest.MonkeyPatch, cap: int, argv: list[str]
) -> None:
    """``--top-k`` is bounded by ``_MAX_TOP_K``; the preset's or the profile's value is bounded
    the same way (one ``error:`` line, exit 1, the API's ``top_k_out_of_range``). The cap equals
    the schema bound of ``UseCasePreset.top_k`` in the repository, so it is lowered here."""
    monkeypatch.setattr("robosearch.cli._MAX_TOP_K", cap)
    args = [seed_of(40).segment_id if a == "<seed>" else a for a in argv]
    result = run(*args)
    assert result.exit_code == 1, result.output
    [line] = error_lines(result.stderr)
    assert f"top_k_out_of_range: top_k must be in [1, {cap}]" in line
    assert not wiring.orch.search_calls and not wiring.orch.similar_calls
    assert wiring.closed == 1
    monkeypatch.setattr("robosearch.cli._MAX_TOP_K", cap + 1)  # at the cap: served
    assert run(*args).exit_code == 0
    if args[0] == "similar":
        assert len(wiring.orch.similar_calls) == 1
    else:
        assert wiring.orch.search_calls[-1]["top_k"] == cap + 1


def test_a_given_top_k_within_the_cap_beats_a_preset_above_it(
    wiring: Wiring, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("robosearch.cli._MAX_TOP_K", 9)
    seed = seed_of(40).segment_id
    assert run("search", "box", "--usecase", "dataset_curation", "--top-k", "5").exit_code == 0
    assert wiring.orch.search_calls[-1]["top_k"] == 5
    assert run("similar", seed, "--usecase", "device_recall", "--top-k", "5").exit_code == 0
    assert wiring.orch.similar_calls[-1]["top_k"] == 5
    result = run("similar", seed, "--usecase", "no_such_preset")  # still the preset error
    assert result.exit_code == 1 and "unknown usecase" in error_lines(result.stderr)[0]
