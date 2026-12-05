# Planted integration scenarios (P2-18)

Ground truth for the Phase 2 Gate G2 assertions: a small lake-like corpus with PLANTED scenarios
whose expected hits are known from the facts, plus a runner that checks any `IndexBackend`
against them.

```bash
uv run --no-sync pytest tests/integration/scenarios -q      # self-check on the reference backend
```

## Use in the G2 gate (any backend)

```python
from tests.integration.contract_support import dims_of
from tests.integration.scenarios.planted import (
    REFERENCE_BACKEND, NORMATIVE, assert_factory_refuses_mismatch,
    assert_scenario_on_backend, build_planted_corpus, load_scenarios,
)

corpus = build_planted_corpus(dims_of())                  # 40 episodes, 394 segments
backend = factory(location, corpus.manifest, create=True)  # any IndexBackendFactory
for scenario_id in load_scenarios():                       # feeds the corpus on first use
    assert_scenario_on_backend(backend, scenario_id, corpus=corpus)   # NORMATIVE semantics
assert_factory_refuses_mismatch(factory, other_location, corpus)       # S8 at factory level
```

`assert_scenario_on_backend(backend, id, semantics=...)` (1) feeds the corpus if the index is
empty, (2) routes the EN and the JA query with the real `route()` and asserts BOTH plans target
the scenario, (3) issues every check's recall leg with the routed plan (`k=10_000`, planted ANN
vectors, SAX tokens) once per language and compares with `expected_hits`, (4) for `nms:` checks
hydrates with `fetch` and applies the finished `search.postprocess.postprocess`.

`BackendSemantics` names the knobs a backend may legitimately differ on. `NORMATIVE` is ADR-0010
addendum A1-A13 (per-gap event slop, event score `1/(1+min total gap)`, lexical channels return
exactly the word matches). `REFERENCE_BACKEND` differs only in `event_scores="flat"`: the
reference backend scores every event match 1.0 (the contract suite reads A1 conservatively), so
the local and Vespa backends must pass the NORMATIVE run, the reference passes the flat one. A
backend with a stemming analyzer may set `strict_lexical_membership=False`.

## Files

| File | Role |
| :--- | :--- |
| `episodes.py` | the PLANTED FACTS: declarative episode table (params, events, captions, SAX, concepts) |
| `corpus.py` | vector derivation, document assembly, `PlantedCorpus`, `build_planted_corpus(dims)` |
| `scenarios.yaml` | the documentation: queries, intended plan, hits, hard negatives, checks with `why` |
| `specs.py` | strict pydantic loader for the YAML |
| `oracle.py` | `expected_hits(scenario_id, semantics)`: brute force over the facts, no backend |
| `runner.py` | `assert_scenario_on_backend`, manifest refusal helpers, NMS helpers |
| `planted.py` | public facade of the above |
| `test_scenarios_selfcheck.py` | facts, YAML = oracle, routing, reference run, fault injection |

## Corpus

40 episodes, 394 segments (8 `sliding_2s` + `event_phase` per scenario episode, ~30 per
background episode), every segment a valid `SegmentDocument` with EN and JA captions, event
tokens, four SAX fields, params, stats and vectors at the dims you pass (the contract suite's
16 / 8 / 8 / 8 / 8). Ids: episode `01JF5CEN` + tag (`S01E01`) + zeros; segment
`<episode>:<type>:<k>`. YAML refs: `S01E01:002` or `S01E01:*`.

Background episodes use neutral words, no `FORCE_SPIKE_*` / `TANGENTIAL_SLIP` / `OBJECT_DROP` /
`COLLISION_UNEXPECTED` / `GRASP_LOSS`, SAX letters `a..c` only, mass outside [1, 3] kg,
stability <= 0.85 for successes and no drop failures, so they never match a scenario query
(verified by the self-check).

### Vectors (hash-derived, EN and JA descriptions are NEAR each other)

Vectors come from the CONCEPT of a segment, never from its caption text (the mock text embedder
is a bag of hashed words, so EN and JA would not be near). Per vector field a SHA-256-seeded
orthonormal frame gives every concept an axis; a document vector is `axis + 0.20 * hashed noise`
(unit, float16 grid), a document without a concept lives in the sub-space orthogonal to all
axes; a query vector is `axis + 0.25 * noise(hash(scenario, check, language))`. EN and JA
queries of one scenario therefore share the axis (cosine > 0.9) and differ only by jitter, hits
sit at ~0.95 from both and every other document stays below 0.5 (measured by the self-check).
Dims must exceed the number of concept axes of a field by 2 (text 3, video 1 each, motion 2 / 1).

## Scenarios

| id | EN query / JA query | expected hits (and why) | hard negatives |
| :--- | :--- | :--- | :--- |
| `s1_heavy_box_drop` | Franka heavy box dropped with friction below 0.3 / フランカで摩擦が0.3以下で重い箱を落としたシーン | `S01E01:002` (only doc passing 5 parameter filters + the `object_box` entity filter + drop events + caption + vector); pool `S01E01:*` | twins `S01E02..E05` break one condition each (friction 0.3001, mass one ulp below the calibrated 0.65 kg heavy floor, UR5e, success); lookalike `S01E01:003` |
| `s2_force_spike_then_slip` | force spike immediately followed by tangential slip / 力覚スパイク直後に滑った | `S02E01/E02/E03/E07:002` (gaps 0/1/2/2, ordered) | gap = slop+1 `E04`, REVERSED twin `E05` (matches only unordered), wrong axis `E06`; 3-token chain only `E07` (per-gap A1) |
| `s3_param_band` | mass between 1 and 3 kg and friction between 0.2 and 0.6 / 質量1〜3kg 摩擦0.2〜0.6 | `S03E01..E04:*` exactly on gte/lte bounds | `S03E05..E08:*` one ulp outside |
| `s4_nms_windows` | tilted metal cylinder / 傾いた金属の円柱 | displayed after NMS: `S04E01:003, S04E02:000, S04E03:000, S04E04:001, S04E02:001, S04E01:000, S04E01:006` | collapsed: IoU 0.6 / 1/3 / 0.31 windows; IoU exactly 0.3 pair and cross-episode twins both survive |
| `s5_ur5e_collision` | UR5e unexpected collision / UR5eで予期しない衝突 | `S05E01:002` (events leg); `S05E01:002, S05E03:002` (lexical) | Franka twin `S05E02`, caption-only lookalike `S05E03` (no event) |
| `s6_clean_training_set` | diverse clean successful episodes for imitation learning / 学習データ用に成功した安定したエピソード | `S06E01..E04:*` (success, stability >= 0.9 inclusive) | `S06E05` (one ulp below 0.9), `S06E06` (failed, stability 0.99) |
| `s7_presence_flags` | wrist camera footage of the gripper / 手首カメラのグリッパの映像 | rendered `S07E02:*` for video ANN, unrendered `S07E01:*` for robot ANN | null video vectors never returned; null robot embedding never returned |
| `s8_manifest_mismatch` | red cylinder / 赤い円柱 | no retrieval: 8 mismatched manifests refused, wrong-dims doc rejected by `feed` | revision, model, dims, provider, dtype, missing field, schema version, spec hash |

## Add a scenario

1. Add the episodes to `episodes.py` (keep background clean: new query words must not occur in
   background captions), 2. document it in `scenarios.yaml` (`plan`, `hits`, `hard_negatives`,
   `checks` with `expected` refs and `why`), 3. update `EXPECTED_RUNS` in the self-check. The
   self-check fails until the YAML equals what the oracle derives from the facts.
