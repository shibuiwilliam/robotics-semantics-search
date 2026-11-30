# ADR-0014: Vespa backend (exact contract on Vespa, client-side lexical statistics, native model parity)

- **Status:** accepted
- **Date:** 2026-11-30
- **Owner task:** P5-01 (implemented by P5-A1, P5-A2, P5-A3)

## Context

CLAUDE.md 3.3, 4.5 and 7 ask for an optional `VespaIndexBackend` that passes the backend contract suite unchanged (ADR-0010 and its addenda, `index/base.py`), plus optional native LightGBM execution with parity to the Python ranker (invariant 6). Server: Vespa 8.796.11, one node, loopback (`docker-compose.yml`); client library installed: pyvespa 1.2.10. G3 is not closed and G4 is FAIL: all profiles serve RRF, and nothing here may promote, restore or evaluate a model for promotion.

## Options considered

1. **Native Vespa `bm25()`.** Rejected: its average field length is a node-wide estimate (it moved when unrelated documents were fed) and four query-time override spellings of `averageFieldLength` had no effect, so scores depend on feed order and on other indexes.
2. **BM25 in a rank expression over term-frequency tensors, statistics supplied by the client (chosen).** Equal to float64 Python within 7.1e-15.
3. **Native `phrase` / `near` / `onear` for event order.** Not used: none expresses "per adjacent pair gap, minimum total gap score" (judgement from the operator definitions, not probed). The candidates come from Vespa and the DP of the local backend runs in Python.
4. **HNSW for vectors.** Not used: exact brute force in a rank expression meets the contract and is the ground truth role the local backend already has.
5. **Redeploy from inside the backend** when a new dims layout appears. Rejected: a deployment replaces the whole application; it stays an explicit step.

## Decision

Exact retrieval on Vespa with all statistics scoped to one index, explicit application deployment, and a single-process lock per index location, as specified below.

### Modules and ownership

| Module | Owner | Content |
| :--- | :--- | :--- |
| `vespa_app/templates/` | A1 | `services.xml`, `hosts.xml`, segment schema, rank profiles and query profile templates |
| `index/_vespa/{__init__,layout,app,deploy}.py` | A1 | layout, deterministic rendering, deployment over `urllib.request` (the only `urllib.request` user in `index/`) |
| `scripts/vespa_deploy.py` | A1 | CLI of the deployment helper |
| `index/vespa_backend.py`, other `index/_vespa/*.py` | A2 | backend and factory, data plane through `vespa.application.Vespa` (pyvespa) |
| `ltr/vespa_native.py` | A3 | model export for native evaluation |

C6 is not relaxed. pyvespa (and its HTTP client `httpr`) is imported only under `index/` (new contract C7; `httpr` added to C6). Endpoints come from `Settings.vespa_url` / `vespa_config_url` (loopback unless `ROBOSEARCH_ALLOW_REMOTE_SERVICES=1`) and are never persisted or logged.

### Layouts and deployment (A1)

- `VectorLayout(text_emb, video_emb_wrist, video_emb_third_person, motion_sensor_emb_canonical, motion_sensor_emb_robot: int)`; 0 = field absent. `from_manifest(manifest)`; `schema_name` = `segment_t{}_w{}_p{}_c{}_r{}` (a bijection, parsed back by `from_schema_name`); `covers(manifest)` = every declared field has exactly these dims (undeclared fields may be anything).
- One schema per layout, any number of indexes per schema. The contract suite uses only dims (16, 8, 8, 8, 8) and its four-field manifest is covered by that layout, so one test layout serves all its indexes. Production today is (768, 768, 768, 80, 0).
- Constants: content cluster `robosearch`, container `default`, meta document type `robosearch_meta`, placeholder type `robosearch_placeholder`.
- `render_application(layouts, models=None, *, allow_schema_removal=False, today) -> dict[str, bytes]` (deterministic). `models`: `native_model_key -> exported JSON`; each adds rank profile `native_<key>` to every segment schema.
- `deploy_application(layouts, models=None, *, config_url, query_url, allow_schema_removal=False, timeout_sec) -> report` reads the deployed schema and model names from the config server content API and deploys the **union** (nothing is dropped implicitly), then waits until every schema answers. A schema-removal override is written only when the removed set is exactly `{robosearch_placeholder}` (what this spike left deployed) or `allow_schema_removal` is given.
- Script: `uv run --no-sync python scripts/vespa_deploy.py deploy --layout 16,8,8,8,8 [--layout ...] [--model PATH]`.
- Query profile: `maxHits` and `maxOffset` 1000000. **[incomplete: Addendum 2026-12-01, item 7]**
- Schema rule (CLAUDE.md 9.2): the schema is rendered from `FILTERABLE_FIELDS`, `SegmentVectors` and `feature_names()`; `tests/unit/test_schema_index_parity.py` (new, A1) fails when a `SegmentDocument` field has no Vespa mapping. This replaces the single hand-written `vespa_app/schemas/segment.sd` of CLAUDE.md 5. `SegmentDocument` and the manifest schema version do not change.

### Document mapping

`enc(s)` = `"q"` + two letters `a`..`p` per UTF-8 byte (high nibble first). Document id `id:<index_id>:<schema>::<enc(segment_id)>`.

| Fields | Type and attributes | Use |
| :--- | :--- | :--- |
| `index_id` | string attribute, `fast-search`, `match: cased` | every query filters on it |
| `c_<path with . as __>` (all 29 filterables) | `double` / `bool` / `string` cased, attribute, `fast-search` | hard filters; `c_segment_id` is the sort key |
| `lex_<f>` for task, events, caption_en, caption_ja, entities, sax_force, sax_slip, sax_torque, sax_ee_vel | string index, `stemming: none`, `normalizing: none`; value = encoded tokens joined by spaces | membership only |
| `tf_<f>`, `len_<f>` | `tensor<double>(t{})` (label = encoded token), `double` | scoring |
| `events` | summary string, raw tokens | event DP |
| `vec_<field>`, `has_<field>` | `tensor<float>(x[d])`, `bool` attributes | ANN |
| `boost_num`, `boost_cat` | `tensor<double>(f{})`, `tensor<double>(v{})` (label `<column>=<enc(canonical value)>`) | `param_only` |
| `self_key` | `tensor<double>(d{})`, one cell `{enc(segment_id): 1}` | native model |
| `doc` | summary-only string: ASCII JSON of the whole document, vectors as base64 float16 | `fetch` |

Meta document `id:robosearch:robosearch_meta::<index_id>` holds the manifest JSON. **[incomplete: Addendum 2026-12-01, item 4]**

### Contract rules (A2)

- **Analysis** is the local backend's (`index/_local/text.py`: `analyze_text`, `japanese_field_text`, `analyze_sax`), then `enc`. Vespa linguistics never sees raw text; Japanese behaves as in the local backend.
- **Every query** sends `ranking.softtimeout.enable=false`, an explicit timeout and `sorting=-[rank] +raw(c_segment_id)`, and raises `IndexUnavailableError` on any error or unless `coverage.full` is true. Plain `+segment_id`, `lowercase()` and `uca()` sorts do NOT follow code-point order.
- **Hard filters** (client validates the field first; unknown raises `ValueError`, also for `model_construct`ed filters): numeric `range(c, lo, hi)` / `>=` / `<=` with `repr(float)` literals on `double` attributes (exact, `nextafter` bounds included) **[outdated: Addendum 2026-12-01, item 9]**; numeric `eq` / `in` as OR of `=`; strings and enums `contains` / `in` with escaping; booleans `= true/false`. A string value the server cannot hold, or an empty string, matches nothing. `-0.0` is normalised to `0.0` in attributes, labels and literals.
- **bm25f.** Membership: OR over `(field, term)` `contains`. Per field `component = sum_t idf(t) * tf * (k1+1) / (tf + k1 * (1 - b + b * len/avg))`, `k1` 1.2, `b` 0.75, `idf = ln(1 + (N - df + 0.5)/(df + 0.5))`; rank profile inputs `query(idf_<f>)`, `query(avg_<f>)` (1.0 when the field is empty everywhere), `query(boost_*)`; `score = sum(boost * component)` in `BM25F_COMPONENTS` order; `caption` = en + ja; components come from `match-features`. `N`, `df` and `avg` are statistics of THIS index only, unfiltered (A10), from count queries and one grouping query, cached until this process writes.
- **sax_ngram**: the same with the requested SAX fields, boost 1; component keys per requested field only.
- **event_phrase**: Vespa returns every filtered document containing all distinct query tokens (summary `events`); the local DP (`index/_local/events.py`) applies per-adjacent-pair gap, ordered and unordered, score `1/(1 + min total gap)`; sort, cut to `k`. More than `max_event_candidates` (200000) candidates raises `IndexUnavailableError`; never truncate.
- **ANN**: exact; filter `has_<field> = true`; the client L2-normalises the query in float64; expression `sum(q * v) / sqrt(sum(v*v))`, 0 for a zero stored vector. **[outdated: Addendum 2026-12-01, item 5]** Wrong or missing query vector and undeclared field raise `ValueError` before any request. `conftest.py` must declare Vespa `exact_ann=True` (A2).
- **param_only**: 16 boost slots, `score = sum_i w_i * hit_i` written as an explicit left-to-right sum in plan order; `hit_i = min(1, range part + categorical part)`; numeric ranges through `boost_num` (open side = +-max double), `eq`/`in` of every kind through `boost_cat`. More than 16 boosts raises `ValueError`. Other channels ignore boosts.
- **feed**: validate as the local backend (undeclared field, dims, float16 range) plus strings the server refuses (for example control characters): such a document is counted in `n_failed`, never altered. **[incomplete: Addendum 2026-12-01, item 10]** Last duplicate wins. Vectors are rounded to float16 and sent as `float`. Puts are concurrent; a server error other than a per-document rejection raises `IndexUnavailableError` (a prefix may be applied; re-feeding is idempotent, which is weaker than the local backend's transaction and must be documented in the docstring).
- **fetch**: document API GET per id (concurrent), decoded from `doc` only. Never from search summaries.
- **delete / delete_episode**: find existing ids by query, delete by id, return that number. **count**: `totalCount` of the `index_id` query.
- **Atomicity.** Vespa search is NOT per-document atomic during a replacing put (measured: 57 mixed-field and 2 missing observations). The backend therefore holds a fair readers-writer lock: `recall` (including its statistics queries) shares it, writes take it per chunk of at most 64 documents. Together with the one-process lock below this meets the contract. `fetch` was consistent in 22104 reads and needs only the shared lock.
- **Thread safety**: one shared pyvespa sync session (800/800 correct from 8 threads).

### Location, manifest, factory

- `location` is a local `file://` directory, as for the local backend: `writer.lock` (exclusive `flock`, one open per location machine-wide; reuse `IndexLockedError`), `index_manifest.json` (same format, written last: the "is an index" marker) and `vespa_index.json` (`VESPA_POINTER_FILE`: `layout_version`, `index_id` 32 hex, `schema`). No URL is stored.
- Open: compare the stored manifest first (`ManifestMismatchError`, either `create`), then require the meta document with the same manifest and a deployed covering schema; a missing meta document (server wiped) is an `IndexUnavailableError` telling to rebuild, never a silent empty index; a missing layout raises it with the deploy command. **[incomplete: Addendum 2026-12-01, items 4, 6, 8]** A directory with `docs.duckdb` is refused (`ValueError`).
- `VespaIndexBackendFactory(config=None)` (zero-argument constructible, reads `get_settings()`) implements `ResettableIndexBackendFactory`. `VespaIndexBackend` implements `ScorerIdentity` (`LEXICAL_SCORER_VESPA`) and `NativeModelScorer`.
- A2 also: `LocalIndexBackend.lexical_scorer_id = LEXICAL_SCORER_TANTIVY`; `LocalIndexBackendFactory.reset`; the local factory and reset refuse a directory holding `vespa_index.json`; `pipeline/indexer.py` / `_index/wipe.py` use the injected factory's `reset` when it has one and check the other-backend refusal before wiping anything. The CLI wiring (`index --backend vespa`) is P5-E1. Use different index names per backend (the stage ledger is keyed by name).

### Training-serving consistency

Lexical features depend on the scorer, so a model is bound to one: `schemas.model_may_score(model_scorer_id, backend_scorer_id)`; a model without a recorded id is `tantivy-bm25-v1`; an undeclared backend is refused. Enforcement (A3): `LTRReranker(..., backend_scorer_id: str | None = LEXICAL_SCORER_TANTIVY)` treats a refused model as absent (RRF), counts it and logs it once; P5-E1 passes `backend_scorer_id(backend)` where the server composes the reranker. **[incomplete: Addendum 2026-12-01, item 3]** In Phase 5 `search`, `serve`, collection and evaluation remain local-backend only: Vespa serving is not wired. Before it ever is, `QueryLogRecord` must record the scorer id (not added now). Vespa lexical scores differ from tantivy's; P5-EV reports rank agreement and compares no model.

### Native model evaluation (A3)

- `ltr/vespa_native.py`: `export_native_model(model) -> (native_model_key(model.model_text()), json_bytes)`: the existing `export_vespa_json` dump with feature names `ltr_<f>` and **every split threshold replaced by `math.nextafter(t, inf)`** **[outdated: Addendum 2026-12-01, item 1]**. Vespa sends a value equal to the threshold to the right (`x < t`), LightGBM to the left (`x <= t`); `x < nextafter(t)` is the same predicate. Refuse non-`None` missing types, categorical splits and a non-finite bumped threshold. **[incomplete: Addendum 2026-12-01, item 2]**
- Features are computed only by `ltr/features.py` and passed per query: for every `FEATURE_SPEC` feature `query(x_<f>)`, a `tensor<double>(d{})` keyed by `enc(segment_id)`; rank function `ltr_<f> = sum(query(x_<f>) * attribute(self_key))`; **first-phase** `lightgbm("<key>.json")` over exactly the requested ids (no second-phase `rerank-count` truncation). `match-features` lists all `ltr_<f>`; `score_features` compares them bit for bit with what it sent.
- Parity gate: `|vespa - TrainedModel.predict| <= 1e-6` (measured 0).

## Consequences

- Scaling limits (client-side work): bm25f / SAX need up to one count query per `(field, term)` after each write; `event_phrase` transfers every candidate containing all tokens (20000 hits took 0.30 s); ANN is a linear scan; `fetch` is one GET per id. Suitable to the routine local scale; larger corpora need pre-aggregated statistics and HNSW, which would be a new ADR.
- One process per index location; readers in another process are refused like with the local backend.
- Test runs leave documents on the server unless the fixtures call `factory.reset` (A2 does).

## Measurements / evidence

Throw-away probes `vespa_probe1.py` .. `vespa_probe6.py` in the P5-01 session scratch directory (`.../scratchpad/p5-architect/`, not durable), each run as `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python <probe>`, 2026-11-30, host load average 9 to 22 (latencies are indicative only).

| Probe | Observation | Value |
| :--- | :--- | :--- |
| deploy | `POST :19071/application/v2/tenant/default/prepareandactivate` (zip) | 200; first app up after 38 s, redeploy 6 s |
| 1 | double range / `>=` / `<=` / `=` on 35 boundary values incl. `nextafter`, denormals, +-1e300, max double | 0 mismatches (`-0.0` not fed: UNVERIFIED) **[outdated: Addendum 2026-12-01, item 9]** |
| 1 | int64 order-preserving encoding as an alternative | 27/35 `gte` mismatches; not used |
| 1 | default string attribute `contains` | case-insensitive; `match: cased` exact for 17 strings incl. quotes, backslash, newline, Japanese |
| 1 | `in` with 2035 strings; visibility on return; delete | 35/35; 300 puts, 0 not visible; visible at once |
| 1 | document GET round trip of float16 values in `tensor<float>`, double, JSON blob | exact; string with U+0001 refused (400) |
| 2 | native `bm25()` vs formula with client `significance` | off by up to 0.54; scores changed after unrelated feeds |
| 3 | `averageFieldLength` query override (4 spellings) | ignored |
| 2 | cosine in a rank expression vs float64 | max error 1.1e-7 |
| 2, 3 | ties: sort `-[rank] +raw(id)` | code-point order; `+id`, `lowercase`, `uca` differ; YQL `order by [rank]` is a parse error |
| 2 | boost slots as tensor expressions | 60/60 scores exact |
| 2 | 20000 hits in one response | 0.30 s; 1 ms timeout gives an error |
| 3 | 2400 replacing puts under 4 readers | search: 57 mixed, 2 missing; GET: 0 / 0 in 22104 reads |
| 3 | add a schema; remove one without override | documents survive; removal refused (400) |
| 4 | tensor BM25 vs float64 Python, 298 documents | max difference 7.1e-15 |
| 4, 5 | native LightGBM, 200 trees, 298 rows with threshold rows | unmodified: 47 rows differ, max 4.8, all exactly at a threshold; thresholds bumped: max difference 0 **[outdated: Addendum 2026-12-01, item 1]** |
| 4 | 300 candidates x 6 features, one query | median 27 ms |
| 6 | pyvespa special document ids; shared session, 8 threads | `".."` fails (hence `enc`); 800/800 |

UNVERIFIED (A2 must test): tokens whose encoding exceeds about 900 characters (Vespa indexing token limits); statistics and membership after a memory-index flush to disk; feed blocking when the Docker volume passes Vespa's disk limit. **[outdated: Addendum 2026-12-01, item 10]**

## Task contracts

All runs: `ROBOSEARCH_WORKERS=2`, server tests under `scripts/heavy_lock.py`; never `docker compose` (the orchestrator owns containers).

- **P5-A1** owns `vespa_app/`, `index/_vespa/{__init__,layout,app,deploy}.py`, `scripts/vespa_deploy.py`, `tests/unit/index/test_vespa_app.py`, `tests/unit/test_schema_index_parity.py`. Acceptance: `uv run --no-sync pytest tests/unit/test_schema_index_parity.py tests/unit/index/test_vespa_app.py -q`; `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync python scripts/vespa_deploy.py deploy --layout 16,8,8,8,8` twice (second run is a no-op success).
- **P5-A2** (after A1) owns `index/vespa_backend.py`, the other `index/_vespa/` modules, `index/local_backend.py`, `index/_local/`, `pipeline/indexer.py`, `pipeline/_index/`, `tests/unit/index/` (except A1's file), `tests/unit/pipeline/` indexer tests, `tests/integration/conftest.py` (Vespa fixtures only), `tests/integration/test_vespa_*.py` (except A3's). Must not edit `test_backend_contract.py` or `contract_support.py`. A2 also implements `score_features` and tests it (`test_vespa_scorer.py`, a hand-written two-tree model JSON deployed with `--model`: values, ordering, every refusal), because A3 cannot edit `index/`. Importing `vespa_backend` must contact no server (the contract suite imports it in default runs). Acceptance: `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/integration/test_backend_contract.py -m vespa -q` (all pass, none skipped); `uv run --no-sync pytest tests/integration/test_backend_contract.py tests/unit/index tests/unit/pipeline -q` (local unchanged).
- **P5-A3** (wave 2) owns `ltr/vespa_native.py`, `ltr/ranker.py`, `ltr/_ranker/`, `tests/unit/ltr/test_vespa_native.py`, `tests/unit/ltr/test_ranker*.py`, `tests/integration/test_vespa_native_parity.py`. The parity test trains its own models (fixed seed, at least 100 trees), includes rows exactly at, one ulp above and below thresholds, uses real `FeatureLog` feature vectors from the fixtures as well, and has a negative control (unbumped export fails). Acceptance: `uv run --no-sync python scripts/heavy_lock.py -- uv run --no-sync pytest tests/integration/test_vespa_native_parity.py -m vespa -q`; `uv run --no-sync pytest tests/unit/ltr -q`.

## Follow-ups

- [ ] P5-EV: local versus Vespa rank agreement and latency on bench-small or larger, with load state.
- [ ] Record the scorer id in query logs and model sidecars before any Vespa serving.

## Related

- Tasks: P5-01, P5-A1, P5-A2, P5-A3, P5-EV
- Spec sections: CLAUDE.md 3.3, 4.5, 4.6, 7; invariants 1, 6, 8, 12
- Other ADRs: ADR-0002, ADR-0010

## Addendum 2026-12-01: what the implementation does after review

Derived from the tree after implementation, the review rounds and their fixes. The decision stands; the items below replace or complete the statements marked above. Paths are under `src/robosearch/` unless they start with `tests/`, `docs/` or `scripts/`.

1. **Native thresholds near zero** (`ltr/vespa_native.py`, `native_threshold`). One ulp is not enough. With `Z = float(np.float32(1e-35))` (`LIGHTGBM_ZERO`), LightGBM's dense predict reads every input in `[-Z, Z]` as 0.0, while Vespa compares the value as sent. The exported threshold `T` of a split at `t` is: `-Z` for `-Z <= t < 0`; `nextafter(Z, inf)` for `0 <= t <= Z`; `nextafter(t, inf)` otherwise. A non-finite `t`, or one without a finite successor, is refused. Feature values are never altered. Negative controls show that unchanged thresholds fail and that one ulp alone fails at the `-Z` threshold (`tests/unit/ltr/test_vespa_native.py`, `tests/integration/test_vespa_native_parity.py`). `docs/plans/log-phase-5.md` (P5-A3) records 7 parity tests passing with maximum difference 0.0.
2. **Further refusals.**
   - Export: a model without trees; booster feature names other than the model's used features; a `FEATURE_SPEC` hash or feature names or order other than the running ones; linear trees; `average_output`; an objective other than `lambdarank` / `rank_xendcg`; a dumped threshold at or beyond +-1e300 (the dump clamps there); besides the missing-type and categorical refusals of the body.
   - Deployment: `check_model` requires a valid key, a JSON object with `objective`, `tree_info`, `pandas_categorical`, and feature names that are all `ltr_<FEATURE_SPEC name>`. `deploy_application` sends nothing and raises `ValueError` if it would drop a schema (other than the lone placeholder), an unknown model file, or a deployed model that can no longer be rendered, unless schema removal is allowed. `scripts/vespa_deploy.py` exits 1 when the server asks for a restart or re-feed.
   - `score_features`: empty or duplicated ids, wrong shape, non-finite values, invalid key, ids not in the index and undeployed models raise `ValueError`; `-0.0` is sent as `0.0`; a feature value reported back that is not bit-equal, or another number of scored documents, raises `IndexUnavailableError`. It does **not** check the lexical scorer: a caller must apply `model_may_score` itself.
3. **Ranker behaviour for a model of another scorer** (`ltr/ranker.py`, `ltr/_ranker/scorer.py`). The recorded scorer is the model attribute `lexical_scorer_id`; no model records one today, which reads as tantivy. A non-string record, or a backend that declares no scorer, is refused. A refused model is treated as absent: it is neither verified nor scored, the profile serves the RRF order (also under `on_missing_model: raise`), `model_version` is `None`, `stats.models_refused` counts it, it is logged once at construction and listed in `refused_models`. The server passes `backend_scorer_id(backend)` to both A/B arms and lists refused models as skipped (`rejected`). The constructor default is still the tantivy id, so any new composition over another backend must pass the argument.
4. **Ownership of the server data** (`index/_vespa/location.py`, `index/vespa_backend.py`). The meta document holds `index_id`, `schema_name`, `owner` and the manifest. `owner` is the SHA-256 of the resolved directory path and its inode; the path is not sent. Opening requires, besides the body's checks, a current deployment (item 6), the meta document, an equal owner (else `IndexNotOwnedError`, a `ValueError`) and the same schema name.
   - A copy, a directory moved elsewhere, and a directory deleted and recreated at the same path do not own the data. Moving a directory back restores access when the move stayed on one filesystem. A symlink to the directory is the same index.
   - `reset` with a readable pointer first reads the deployed schemas (an unreachable config server removes nothing), removes the manifest, deletes server data only if the meta document names this directory (meta document last), then removes the pointer. With another owner, no meta document or an unreadable pointer, only local files are removed, with a warning; the server documents stay, orphaned if their owning directory is gone. A pointer of another layout version is still read for its id and schema. Creating over an interrupted creation or reset follows the same ownership rule. A stale deployment does not block a reset.
5. **ANN is exact through client rescoring, not on the server.** The server computes the cosine in float32. `ann_score_error(d) = (2 d + 16) * 2**-24` bounds its distance from the float64 value for `d` dimensions. The client asks for `k + max(32, k // 4)` hits and doubles until the last hit lies below `k-th server score - 2 * bound` (or all matches are fetched), takes the stored float16 vectors of the candidates (`hex-value` rendering), rescores them with the local backend's `exact_cosines`, sorts by `(score descending, segment_id)` and cuts to `k`. A fetched candidate whose server score breaks the bound raises `IndexUnavailableError` (the check covers fetched candidates only). So does a candidate set that would exceed `max(max_ann_candidates, first request)`; `max_ann_candidates` defaults to 200000. Bit-for-bit equality with the local backend is tested in `tests/unit/index/test_vespa_ann.py` and `tests/integration/test_vespa_backend_live.py`.
6. **Stale deployment.** On open and create, the deployed segment schema of the layout (rendered with the deployed model keys), the meta schema and the query profile are compared byte for byte with this code's rendering; a difference or a missing file raises `IndexUnavailableError` with the deploy command. `services.xml`, `hosts.xml` and the contents of model files are not compared, and nothing is re-checked during a session.
7. **Query profile.** It also sets `maxQueryItems` 1000000: a numeric `in` costs one query item per value and the server default (10000, per the template comment) would refuse long lists.
8. **Empty answers.** When a recall, `count` or `fetch` (of at least one holdable id) finds nothing, the meta document is read again; if it is absent or names another owner, `IndexUnavailableError` is raised. **Not detected:** documents removed while the meta document survives (an external deployment that drops and re-adds a segment schema, deletions by another client); incomplete but non-empty answers; a server wiped during a session as seen by `feed`, `delete` and `delete_episode`, which do not re-check (B-52); a recall whose filters can match nothing returns `[]` without contacting the server; `score_features` reports missing ids as `ValueError`.
9. **Smallest normal and subnormal numbers.** `index/_vespa/yql.py` records that the server mishandles `sys.float_info.min` as a lower bound (`>=`, `=`, `range` and `>` of its predecessor drop in-range documents). Filters rewrite that one lower bound as `c >= <largest subnormal> and !(c = <largest subnormal>)`; upper bounds and other values are sent plainly. A soft-boost weight below `sys.float_info.min` raises `ValueError` before any request, and the config refuses such a field boost. `-0.0` is normalised, which closes the probe-1 remark (`test_numeric_edges`).
10. **The former UNVERIFIED list.**
    - Long terms and fields: `index/_vespa/encoding.py` records, for Vespa 8.796.11, that an index term longer than 1,000 characters and the part of an index field beyond 1,000,000 characters are accepted and silently not searchable, and that a document id of about 64 KiB is refused (16,000 bytes of encoded id accepted, 33,000 refused). The measuring commands are not in the repository. The client counts such documents in `n_failed` and never truncates: a term above 1,000 characters, a field's joined terms above 1,000,000 characters, a `segment_id` above 8000 UTF-8 bytes, and characters the server refuses in `segment_id` or a filterable string column. A control character in a caption alone does not reject a document (the caption is not sent as a raw string attribute). With the local text analyzer's term cap an encoded text term stays at most 81 characters (unit test).
    - Disk limit: a put answered with any error status other than 400, 413 or 414, including 507, raises `IndexUnavailableError` (`tests/unit/index/test_vespa_client.py`, fake session), so `feed` stops with a possibly applied prefix. No repository test drives a real server past its disk limit.
    - Memory-index flush: no repository test forces a flush; statistics and membership after one remain unverified by the tree.
11. **Open items** (`docs/plans/backlog.md`).
    - B-51: the owner token hashes the path spelling. A case, NFC/NFD or firmlink variant of the same directory is a non-owner, and `--rebuild` through it removes the pointer and orphans the server documents.
    - B-52: item 8, `feed` and `delete`.
    - B-53 (Vespa part): the writer lock of `feed`, `delete`, `delete_episode` and `close` and the read lock of `score_features` are not pinned by tests; the ANN candidate cap is off by one; any `OSError` while reading the pointer counts as unreadable on reset.
    - The follow-ups on recording the scorer id in query logs and model sidecars stay open; Vespa serving is still not wired.
