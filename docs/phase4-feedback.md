# Phase 4: feedback loop, promotion gate and A/B serving (how-to and design note)

Status (2026-11-29, from [tasks-phase-4.md](plans/tasks-phase-4.md)): the Phase 4 code is in place (P4-01 to P4-10 are DONE). The first end-to-end run (P4-11) ran on 2026-11-29 and gate G4 was evaluated: **G4 = FAIL** (D-041; ADR-0013 D-10 item 3: the mining candidate is CONDITIONAL). Results are in [benchmarks.md](benchmarks.md). A second iteration ran on 2026-12-04 (section "Results of the second iteration (2026-12-04)"); after it, and after G3 was closed, **G4 passed on 2026-12-04**. G3 was closed on 2026-12-04 (validity rule `adr-0020-v1`, [phase3-ltr.md](phase3-ltr.md)). The task-board statuses of P4-00, P4-11 and RV-4 are the orchestrator's and were not changed here. Decisions: [ADR-0008](decisions/0008-position-bias-ipw.md) (position bias, Tier 3 labels, IPW; addendum A1 holds the E-B26 result) and [ADR-0013](decisions/0013-feedback-loop-and-promotion.md) (feedback contract, pointer, promotion gate, demotion, A/B). The user's answers are in ADR-0013 "Decided by the user" and in PLAN D-038. Open items: section 10 and [backlog.md](plans/backlog.md) B-34 to B-43.

Sections 1 to 10 were written from the repository on 2026-11-29, before the end-to-end run; no command was run to write them. The results section records that run. Where a fact is a backlog or ADR statement and not a code check, the text says so.

## Results of the first end-to-end run (2026-11-29)

Every number, interval, look and negative-control verdict, and the source of each, is in [benchmarks.md](benchmarks.md), section "Phase 4 feedback loop, fresh evaluation set (bench-gate)". In short:

- **G4 = FAIL** (ADR-0013 D-10 item 3). The `sensor_anomaly_debug` candidate is PASS under condition A on the fresh set, but it is refused against its incumbent. The `training_data_mining` candidate is CONDITIONAL (`rule_relearning`) and is refused.
- The served model of each shipped profile did not pass: `sensor_anomaly_debug` FAILed the Tier 2 harm guard, and `training_data_mining` was CONDITIONAL. Both were demoted to RRF. All four profiles serve RRF (`data/models/<profile>/PROMOTED.json` for the two shipped profiles, checked on disk).
- The simulated session joined 4,580 of 4,580 feedback events with no orphans. The eta fit gives 1.0317 (standard error 0.0171) against the simulated true value 1.0.
- This is plumbing evidence only. Simulated clicks derive from the Tier 1 label rules, and the gate's Tier 1 uses the same generator (B-43), so the Tier 1 deltas do not show real relevance gain. The Tier 2 judge is text-only (ADR-0011), and the Tier 2 query author read the ADRs, the router glossary and the caption templates.
- Both (eval set, profile) pairs are closed. Further looks need a user decision (D-041).

## Results of the second iteration (2026-12-04)

Decided under [ADR-0019](decisions/0019-phase4-iteration-2.md) (accepted 2026-12-02; addenda 2026-12-03 and 2026-12-04). The user's decisions are D-048 to D-060 in [decisions.md](plans/decisions.md) and [decisions-2.md](plans/decisions-2.md). Every figure below is from the progress log [log-phase-5.md](plans/log-phase-5.md) (entries 2026-12-02 to 2026-12-04, P4-13 to P4-17, RV-5). The report files were not opened for this note.

**Scope**

- G4 is decided on `sensor_anomaly_debug` only (`G4_PROFILES`, `schemas/scope.py`; D-050).
- `training_data_mining` is served by the default quality filter plus RRF (`RRF_ONLY_PROFILES`; ADR-0019 D-2). `retrain` and `promote run` refuse it with exit 2 and write nothing.
- `scene_discovery` and `sim_config_match` serve RRF.

**Development (ADR-0019 D-9; each decision taken once, on bench-medium train and val only, on the index clone `bench-medium-i2`)**

- **D-5, Japanese query text: no fix.** No candidate passed the pre-registered selection rule on the train fold. The current baseline (C0) is unchanged.
- **D-6, description queries: no augmentation.** The paired NDCG@10 on the val description queries was +0.055 with interval [-0.026, +0.136]. The lower bound is not above 0.
- **D-7, training exclusion (anomaly only): variant R2 selected.** The excluded features are `has_video_emb`, `has_robot_emb`, `sensor_snr_db`, `segment_entropy`, `task_success_flag` and `physics_stability_score` (ADR-0019 D-7). The exclusion is written into the committed `configs/ltr/trainer.yaml`.
- **Final candidate:** `2ee6fc06719d`, model sha256 `2ee6fc06719d8e0520c09d617d53f5fac87b02c11c931c5561b9d1b05b5b8c1c`. It was retrained under the code freeze with the same hash as the development candidate (ADR-0019 D-10 step 2). The candidate was fixed before the fresh data existed.
- Counted val evaluations: two were in the dev ledger on 2026-12-03 (0 failed, 0 defects); a third, the report-only `null-pass-share`, was counted on 2026-12-04 (log P4-16 prep). Val was also used inside training (alpha, early stopping), so the val figures are optimistic (ADR-0019 Addendum 2026-12-03, item 5).

**Fresh set `bench-gate2` (ADR-0019 D-10; `bench-gate` stays as history)**

| Item | Value | Source |
| :--- | :--- | :--- |
| Corpus | `bench-gate2`, run seed 5001, 600 episodes, 60 rendered, index `bench-gate2` | log P4-16; `configs/sim/bench-gate2.yaml` |
| Tier 1 | `g2-s5101-c2a8d841d-f4d28aaad-q300` (seed 5101; 300 queries per profile, all with a positive; manifest `ae72c78118b3`) | log P4-16 |
| Tier 2 | gate-v2, 220 queries: 100 `sensor_anomaly_debug`, 40 each for the other three profiles; sha256 `0f73d32c49d0` | log P4-16; register log |
| Eval set | `b4584d01a1d85edc` | log P4-16 |

One Tier 2 pair (`gv2-pa-042`) was replaced after `check-tier2` reported a hash collision with training, lineage and search-log queries. The writer was not told the colliding text (log 2026-12-04).

**The single counted look (run `p4-gate-a2284f834012`, look 1 of 1, 22 min, 2,176 local judge calls, cost 0)**

| Condition | Measure | Result |
| :--- | :--- | :--- |
| A, Tier 1 vs RRF | NDCG@10 | +0.074, 95 % interval [+0.045, +0.105] (259 queries) |
| A, Tier 1 vs RRF | MRR | +0.092, interval [+0.039, +0.146] (201 queries) |
| A, Tier 2 no-harm vs RRF | NDCG@10 and MRR | -0.030 and -0.042; no interval entirely below 0, so no-harm holds. The verdict records `all conditions met (rev1)` and `Tier 2 not positive (a mean <= 0; no CI entirely below 0)`: rule adr-0012-rev1 requires only no harm on Tier 2, so the second reason is informational |
| Z.shuffled.ndcg@10 | candidate 0.391 vs null maximum 0.272 | gain +0.162, lower bound +0.130 |
| Z.shuffled.mrr | candidate 0.453 vs null maximum 0.337 | gain +0.199, lower bound +0.151 |
| Z.random.ndcg@10 | candidate 0.391 vs null maximum 0.235 | gain +0.181, lower bound +0.144 |
| Z.random.mrr | candidate 0.453 vs null maximum 0.281 | gain +0.205, lower bound +0.154 |

- Z: 0 of 99 nulls reached the candidate in all four comparisons (ADR-0019 D-3). Candidate values are from `data/reports/p4-gate/p4-gate-a2284f834012/report.json` (`null_models`).
- Result: the candidate was **PASS** under rule adr-0012-rev1 plus Z and was promoted, with A/B share 10000 (no experiment).
- Reported, not gating: the CLAUDE.md 1.3 targets are not met. MRR is 0.453 against 0.75. Recall@50 cannot be met on this corpus (oracle 0.455, as logged).

**Negative control (run `p4-gate-6f025607301c`, model `3aee7c1ccf87`, 1,044 local judge calls, cost 0)**

The control was refused and the pointer did not change. Its condition A is FAIL. Against the served model, Tier 1 NDCG@10 is -0.169 (interval [-0.206, -0.132]) and MRR is -0.217 (interval [-0.278, -0.156]). Under G4 item 5 (ADR-0019 D-2, judged without Z), the control did not satisfy the rule.

**Replay**

`promote replay` of `p4-gate-a2284f834012` reproduced the digest and wrote nothing (log P4-17).

**What is served now**

- `sensor_anomaly_debug` serves `robosearch-ltr-sensor_anomaly_debug:2ee6fc06719d`, with the pointer checked ok by `promote status`. A running server keeps the previous model until it is restarted.
- `training_data_mining`, `scene_discovery` and `sim_config_match` serve RRF.

**G4 status**

The look passed conditions A and Z for `sensor_anomaly_debug`. G4 could be declared only after G3 was closed (ADR-0019 D-2; D-039). G3 was closed on 2026-12-04 (rule adr-0020-v1, see [phase3-ltr.md](phase3-ltr.md)), and after the final full gate run of the same day (all suites green) **G4 is passed** (2026-12-04).

**Notes on this run**

- Five Tier 1 queries of `sensor_anomaly_debug` were dropped with `plan_error` (no text and no usable waveform). Backlog B-63.
- The report field `tier1_query_overlap` is 70 on this set. See section 10.2, B-61.
- The MLflow promotion tag was not written, because two runs share the model hash `2ee6fc06719d` (development and final retrain). Backlog B-62.
- The freeze and frozen-input checks were clean before and after the build, and before the look and after the negative control (log 2026-12-04).

This is simulated data and a single look on one set. The limits of section 10.1 apply, in particular the shared Tier 1 generator (B-43) and the text-only Tier 2 judge (ADR-0011).

## 1. What Phase 4 adds

| Layer | Module (under `src/robosearch/`) | Role |
| :--- | :--- | :--- |
| L1 `schemas/` | `feedback.py`, `errors.py` (`FeedbackWriteError`) | Feedback and impression contracts, the `FeedbackSink` Protocol, constants and id patterns |
| L2 `storage/` | `export.py`, `export_parquet.py`, `export_hdf5.py`, `export_lerobot.py`, `export_metadata.py` | Dataset export from the lake (Parquet, HDF5, LeRobot v3.0 style) |
| L4 `search/` | `SearchResponse.model_version` | The per-query model version of the reranked candidates (replaces the static per-profile value, B-29) |
| L5 `ltr/` | `feedback_log.py`, `_feedback/` | `FeedbackSink` implementation: impression and event logs, idempotency, joins |
| L5 `ltr/` | `_labels/tier3_config.py`, `tier3_weights.py`, `tier3_mixing.py`, `tier3_clicks.py`, `tier3_eb26.py` | Tier 3 grade map, IPW weights, Tier 1 mixing, the click model, the E-B26 experiment |
| L5 `ltr/` | `_simulation/`, `simulation.py` | Simulated-user sessions, the eta fit, the join verification |
| L5 `ltr/` | `retrain.py`, `_export/lineage.py` | Candidate training from Tier 3 plus Tier 1, lineage, the `verify-features` replay |
| L5 `ltr/` | `ship.py` | Reads `configs/ltr/ship.yaml` (the G3 scope) |
| L5 `ltr/` | `promotion.py`, `_promotion/` (`pointer.py`, `ledger.py`, `run.py`, `evaluator.py`, `report.py`, `paths.py`, `config.py`, `commands.py`) | The pointer, the resolver used by serving, the gate, demotion, rollback, share, the ledger |
| L5 `ltr/` | `gate_data.py`, `_promotion/gate_tier1.py`, `gate_tier2_check.py`, `smoke.py` | Data of a fresh gate set: Tier 1 build, Tier 2 file check, runtime smoke test |
| L5 `ltr/` | `_eval/latency_gate.py` | Provenance rules for a latency block (G3; see section 10) |
| L6 `api/` | `routes_feedback.py` | `POST /v1/feedback` |
| L6 `api/` | `routes_export.py` | `POST /v1/export` and `GET|HEAD /v1/export/{export_id}/download` |
| L6 `api/` | `routes_ui.py`, `ui_static/` (`index.html`, `app.js`, `style.css`) | The static web UI under `/ui/` (no build step) |
| L6 `api/` | `serving.py`, `ab.py`, `guards.py`, `recording.py`, `inprocess.py` | Wiring; the arm wrapper reranker; write-route and recording guards; the in-process transport used by the simulator |
| L6 `cli.py` | `serve`, `retrain`, `promote` (`init`, `run`, `rollback`, `share`, `replay`, `status`), `eval gate-set register`, `simulate` (`run`, `fit-eta`, `verify`) | The commands of section 8 |

Layer rules that shape the design (CLAUDE.md 3.1, 9.2 and ADR-0013 D-5):

- Only `api/serving.py` imports `ltr` in `api/`. `api/` writes no files (`routes_export.py` and `routes_feedback.py` state this; the sink is injected).
- `ltr/` never imports `api/`. The simulator reaches the API only through a transport that `cli.py` injects.
- `schemas/` imports nothing internal. The feedback writer is a Protocol in `schemas/`, implemented in `ltr/`.

Configuration added in Phase 4: `configs/ltr/simulator.yaml`, `tier3.yaml`, `promotion.yaml`, `gate_data.yaml`, `ship.yaml` (G3 scope), `configs/api/export.yaml` and `configs/sim/bench-gate.yaml` (the fresh corpus, 600 episodes, run seed 4001).

## 2. The feedback flow

### 2.1 Impressions (recorded by the server)

- Every search route (`POST /v1/search`, `POST /v1/search/example`, `GET /v1/similar/{segment_id}`) records **one impression** after the response body is built (ADR-0013 D-3). It holds the displayed hits (`rank` = the hit's rank), the `model_version` of that query, the corpus name from the index manifest, and the experiment assignment when one is active. No hits, no impression.
- No route accepts an impression from a client. A client cannot supply ranks, versions or arms.
- A failure to record never fails a search (`impression_errors` in health counts them).
- On a loopback connection, a search is served but **not recorded** when its `Host` is not loopback, its `Origin` is not the server's own, or its `Sec-Fetch-Site` is neither `same-origin` nor `none` (`api/guards.py`, `may_record_search`). Such searches are counted as `unrecorded_searches` in `/v1/health`. A non-browser client is not detected (see section 9).

### 2.2 Feedback events (`POST /v1/feedback`)

Request: `{"events": [ ... ]}` with 1 to 100 events (`MAX_FEEDBACK_BATCH` = 100). Each event:

| Field | Rule |
| :--- | :--- |
| `event_id` | 32 lower-case hex characters; the idempotency key |
| `query_id`, `segment_id` | id patterns (`QUERY_ID_PATTERN`, `SEGMENT_ID_PATTERN`) |
| `action` | `play`, `bookmark` or `export` |
| `watched_sec` | finite, in `[0, 3600]`; **required for `play`, must be null otherwise** |
| `client_timestamp` | optional aware datetime; informational only, never used for order or labels |

The server adds `received_at` (one value for the whole request).

Responses (`api/routes_feedback.py`):

| Status | Meaning |
| :--- | :--- |
| 200 | `{"outcomes": [...]}`, one status per event, in request order. Accepted events are durable before the response |
| 422 | any event is invalid; nothing of the batch is written |
| 403 | foreign `Host` or `Origin` (checked before the body is read) |
| 415 | content type is not `application/json` |
| 413 | body above `ApiConfig.max_body_bytes` (8 MB by default, `api/config.py`) |
| 503 | feedback is off, or the durable write failed; nothing of the request was acknowledged and the client may send it again |

Per-event statuses (`FeedbackStatus`):

| Status | Meaning |
| :--- | :--- |
| `accepted` | stored |
| `duplicate` | same `event_id` and same client fields as an earlier event; nothing written |
| `conflict` | same `event_id` with other fields; nothing written (first write wins) |
| `unknown_query` | no impression exists for the `query_id` |
| `not_displayed` | the `segment_id` is not an item of that impression |
| `query_limit` | more than 1,000 accepted events for one query (`MAX_EVENTS_PER_QUERY`) |

The duplicate and conflict checks hold per server process. The sink loads known event ids from the event log at startup, so a restart keeps them. Two servers on one data directory may both accept the same id; the training builder de-duplicates by `event_id`.

The impression index is in memory and is reloaded from the log at startup, newest first, up to `max_impression_index` queries (default 100,000, `ltr/feedback_log.py`).

### 2.3 Where the logs are

| Path under `<data dir>` | Content |
| :--- | :--- |
| `logs/feedback/impressions/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet` | `ImpressionRecord` rows |
| `logs/feedback/assignments/dt=YYYY-MM-DD/...` | `AssignmentRecord` rows (experiments only) |
| `logs/feedback/events/dt=YYYY-MM-DD/...` | accepted `FeedbackEvent` rows, one partition per accepted batch |
| `logs/search/` | the existing search log: `QueryLogRecord` and `FeatureLog` (`serve` writes it unless `--no-ltr-log`) |

Layout and atomicity are ADR-0013 D-2: each Parquet file is written to a hidden temp file in the same directory, fsynced and renamed; readers see only final names. Every log row also holds `record_json`, the L1 model as JSON. Impressions and assignments go through a bounded asynchronous writer (drops are counted). Events are written synchronously, so a failed write is never acknowledged.

### 2.4 Join keys

| Join | Keys | Duplicate rule |
| :--- | :--- | :--- |
| `QueryLogRecord` and `FeatureLog` | `query_id` | last by timestamp |
| `ImpressionRecord` and `QueryLogRecord` | `query_id` | last by timestamp |
| `ImpressionRecord.items` and `FeatureLog` | `(query_id, segment_id)` | |
| `AssignmentRecord` and `ImpressionRecord` | `query_id` | last by timestamp |
| `FeedbackEvent` and `ImpressionRecord` | `(query_id, segment_id)` | first by `received_at` per `event_id` |

Orphans (an event without an impression, an impression without a query record or feature rows) are counted and excluded. `robosearch simulate verify` checks the joins for simulated runs (section 8).

### 2.5 The web UI

The page at `/ui/` (`GET /ui` redirects to `ui/`) is a client of `/v1/*` only. Its feedback actions:

- **Play**: recorded once the client has watched at least 2.0 s (`PLAY_THRESHOLD_SEC` in `app.js`), with `watched_sec` set.
- **Bookmark**: recorded on click.
- **Export mark**: recorded after a dataset archive for that segment was built successfully (the archive is built by `POST /v1/export`, which records nothing).

When feedback is off on the server, the page says so and records nothing. Results are shown in server order; the page does not re-sort them, so `rank_displayed` is what the user saw (ADR-0008 D-2).

## 3. Labels and inverse-propensity weights

### 3.1 Examination model and weights (ADR-0008 D-1, D-5)

The examination probability at rank `r` is `theta_r = r^(-eta)` with `theta_1 = 1` and `eta` in `[0, 3]`. The weight of a positive item shown at rank `r` is

`w(r) = 1 / max(theta_r, f) = min(r^eta, 1 / f)`, with floor `f = 0.1` (so `w <= 10`).

The floor is applied first. Weights are then self-normalised per profile over the Tier 3 training queries of one build (divided by their mean). The build reports `eta` and its source, the share of clipped positives, the largest weight and the effective sample size.

The rank used is `rank_displayed` from the server-side impression. `rank_pre_postprocess` is never used for a propensity (it is a rank before NMS and MMR; in model mode it is the model's own rank, backlog B-32). The `rank_pre` column of a Tier 3 training set is the RRF baseline order (`TrainingFrame.rrf_position`).

### 3.2 Grade map (`configs/ltr/tier3.yaml`)

| Observation for a displayed `(query_id, segment_id)` | Grade |
| :--- | :--- |
| displayed, no qualifying action | 0 |
| `play` with `watched_sec >= 2.0` (`min_play_sec`) | 1 |
| `bookmark` | 2 |
| `export` | 4 |
| only `play` events below 2.0 s | 0 |
| not displayed | **excluded** from the group (not a negative) |

Events are de-duplicated by `event_id`. Several events on one pair give the **maximum** grade, so replays cannot change a label. Grade 3 is never produced. A query is used only if the grades of its kept displayed items are not all equal; otherwise it is counted and excluded. Fewer than 200 usable Tier 3 queries for a profile (`min_queries`) gives status `insufficient_feedback` and no candidate.

### 3.3 Weighting scheme S2 (ADR-0008 D-6, addendum A1)

Under LightGBM `lambdarank`, a per-row weight does not reach the pair partners, so per-row IPS is not the pairwise IPS estimator. The four candidate schemes were compared by experiment E-B26 on synthetic data (20 seeds, 2,000 training sessions, 500 validation and 2,000 test queries per seed, profile `scene_discovery`). The pre-registered rule chose **S2**: one weight per query, `w_q = sum G_i w_i / sum G_i` over its positives.

- Main condition: S2 minus S0 mean test NDCG@10 is +0.0438 with 95 % interval [+0.0313, +0.0531]; the oracle with true grades minus S0 is +0.1041.
- S1 and S3 are valid against S0 but do not beat S2: S1 minus S2 is -0.0050 [-0.0095, -0.0004] and S3 minus S2 is -0.0047 [-0.0095, +0.0001]. Neither has a lower bound above 0, so S2 is kept (ADR-0008 A1.3).
- Limits stated in the ADR: entirely synthetic; the click model is exactly the examination model the weights assume; seed 18 is the only seed where IPS schemes lose to S0; the floor was not tested (in the main condition it cannot act, `theta_10` equals the floor); under an assumed `eta` 0.5 below the true value the same rule would pick S3.

### 3.4 Tier 1 mixing and alpha (ADR-0008 D-8)

Training uses both label sources. Tier 1 rows (the `train` rows of the Tier 1 frames) have weight 1. Tier 3 rows get their IPW weight times `alpha * N1 / N3` (`N1` Tier 1 train queries, `N3` usable Tier 3 queries). `alpha` is chosen from `{0.1, 0.3, 1.0}` by the Tier 1 validation NDCG@10 only; ties keep the smaller value. No test fold and no gate set is read for this choice.

The trainer keeps `label_gain [0, 1, 3, 15, 63]`, so one export (gain 63) outweighs one play (gain 1) in a pair. Every retrain report states this.

### 3.5 Which rows enter Tier 3 (ADR-0008 D-4 and addendum A1.8)

Excluded and counted: unjoinable impressions; impressions whose corpus is not the training corpus; anything from a registered gate corpus; candidates from the example episode or the simulated query's seed episode; episodes outside the `train` fold (5 folds, seed 0); events and impressions after `--cutoff`. A query whose seed or example episode is in a gate set or outside the `train` fold is excluded as a whole. A missing feature row for a displayed item excludes its query. Ranks are never renumbered after candidate exclusions.

### 3.6 The position-bias parameter `eta`

- **Fitted:** `simulate run` also runs randomised top-k swap sessions (the exchange of the items at displayed ranks 1 and `r`, `r` uniform in `1..10`). They post no feedback. The fit gives `eta` with a standard error and a bootstrap (`configs/ltr/simulator.yaml`, `eta` block). Acceptance: `|eta_hat - eta_true| <= 0.10` for `eta_true` in `{0.5, 1.0, 1.5}`, with at least 20,000 randomised impressions and at least 1,000 for each rank (ADR-0008 D-9). The report is written to `<data dir>/reports/p4/eta/<run-id>.json`.
- **Assumed:** without a fitted report, `retrain` uses `eta = 1.0` and records `eta_source: assumed` in the lineage and in the gate report.
- `eta_true` is the simulated user's value (default 1.0). It is written into the session manifest. Training never reads it.

### 3.7 Limits (ADR-0008 Consequences)

- Simulated users prove the plumbing and the estimator under their own assumptions. They do not show real relevance or real user behaviour.
- Simulated relevance comes from the Tier 1 label rules, so Tier 3 from the simulator is not independent of Tier 1 (backlog B-43). The Tier 2 judge is the only independent signal, and it is lenient (ADR-0011).
- Not modelled: trust bias, cascade behaviour, thumbnail attractiveness, negative-side bias. Items never displayed get no correction. "Not clicked" is grade 0.
- A wrong `eta` biases a candidate but cannot promote a harmful one alone: promotion is judged on ground-truth fresh data and on the judge, never on clicks.

## 4. Retrain, gate, promote, demote, roll back

### 4.1 Retrain produces a candidate only

`robosearch retrain` writes to `<data dir>/models-candidates/<profile>/<version>/` (and the masked twin under `models-candidates-masked/`). It never writes to `models/`, and serving never lists the candidate roots (ADR-0013 D-6). Each candidate has a `lineage.json` with the hashes that the gate and the audit need (model, dataset fingerprint, episode ids of every split, query hashes, Tier 1 version, Tier 3 counts and exclusions, `eta` and its source, config hashes). It holds no absolute paths. The MLflow run is tagged `robosearch.stage=candidate`.

`robosearch train` still exports into `models/`, but export no longer changes what is served. Serving follows the promoted pointer (section 4.2).

### 4.2 What is served: the promoted pointer

`<data dir>/models/<profile>/PROMOTED.json` (schema `robosearch-promoted-v1`) names the served version of a profile, or `null` for RRF. It also names the experiment, the demotion record, the restoration override and the previous state (ADR-0013 D-7). It is written only by `ltr/promotion.py`, under the lock `<data dir>/models/.promotion.lock`, by temp file, fsync and atomic rename.

Serving resolves the pointer **at startup only**, for each arm, in this order (first match wins):

| Order | Situation | Served | Health skip code |
| :--- | :--- | :--- | :--- |
| 1 | `ship.yaml` missing or invalid | RRF for all | `ship_config` |
| 2 | pointer unreadable, wrong schema or profile, hash mismatch, named version missing, integrity or `FEATURE_SPEC` failure | RRF | `pointer_invalid` |
| 3 | the arm names no version and a demotion of role `served` or `control` is recorded | RRF | `demoted` |
| 4 | fallback profile and no qualifying evidence | RRF | `rrf_fallback` |
| 5 | no pointer, or the arm names no version | RRF | `not_promoted` |
| 6 | otherwise | the arm's model | |

There is never a fallback to the latest export or to `previous`. A promotion or demotion takes effect at the next start of `robosearch serve`. `/v1/health` reads the pointer on disk at request time and shows `restart_required` when it differs from what is loaded.

Bootstrap: `robosearch promote init` (once) gives each shipped profile without a pointer a pointer to the models of the ship config's evidence run (`ship.evidence_run`), with `fresh: false`. The command is all or nothing: any problem (for example a missing report or version, or a hash that does not match) refuses the whole command (`cli.py`, ADR-0013 D-7). Until it has run, the shipped profiles serve RRF.

### 4.3 The promotion gate, step by step (ADR-0013 D-8)

`robosearch promote run --profile p --candidate <version> --eval-set <id>` is the only command that can promote or demote. The steps:

1. Reconcile the ledger with the pointer, then read the served models and the incumbent (the served version; else an experiment control; else RRF).
2. Checks **before any look**: the eval set is registered and not closed for `p`; no other look on `(eval_set_id, p)` is incomplete; the look budget holds; the candidate verifies (integrity, `FEATURE_SPEC`, lineage, masked twin); the candidate is not already served; freshness of the candidate and of every served model. A failure **rejects** the run: `run_rejected` is recorded, nothing changes, and the command exits 4.
3. Append `look_start` (or `look_resume`) to the ledger **before** scoring. If the ledger cannot be written, stop.
4. Evaluate RRF, every served model with its masked twin, and the candidate with its twin, on identical pools (including stage-B judging of the union of the top-10 lists). Write `<data dir>/reports/p4-gate/<run-id>/report.json` (schema `robosearch-promotion-report-v1`).
5. Decide with pure functions: a **candidate decision** (`promote`, `refuse` or `not_evaluable`) and a **served verdict** per served model.
6. Publish if the candidate decision is `promote`: copy the candidate and its twin into `models/` and `models-masked/`, then write the pointer (**the commit point**), then set the MLflow tags, then append `look_end`. A crash before the pointer write leaves serving unchanged.

Plain-language promotion rule (ADR-0013 D-8, thresholds in `configs/ltr/promotion.yaml`; `C` is the candidate, `I` the incumbent, all differences paired):

| Condition | Plain meaning |
| :--- | :--- |
| P (else `not_evaluable`) | enough queries: at least 50 Tier 1 queries with a defined NDCG@10, at least 30 evaluable Tier 2 queries, empty-pool share at most 0.15, Tier 2 top-10 coverage at least 0.95 for each compared ranker; freshness, look budget and candidate verification hold |
| A (always) | the candidate passes the rev1 rule against RRF: `T1_strict`, `T2_no_harm` (margin 0), no relearning flag |
| Z (from the second iteration; ADR-0019 D-3) | on Tier 1, the candidate's NDCG@10 and MRR means are above the highest mean of 99 label-shuffled models and of 99 random orderings, and the 95 % lower bound of its gain over the family mean is above 0. Not applied when an older report is replayed |
| N1 (if `I` is a model) | Tier 1 NDCG@10 gain over the incumbent: mean above 0 and the 95 % lower bound above 0 |
| N2 (if `I` is a model) | Tier 1 MRR: mean at least -0.01 and the upper bound at least 0 |
| N3 (if `I` is a model) | Tier 2 NDCG@10 and MRR: each mean at least -0.02 and the upper bound at least 0 |
| N4 (if `I` is a model) | every CLAUDE.md 1.3 target that the incumbent meets is also met by the candidate |
| N5 (`training_data_mining`) | the candidate shows 0 corrupted segments |

`promote` requires P, A, Z, N5 and, when there is a model incumbent, N1 to N4. A conditional result under A is `refuse`; there is no acceptance flag. The incumbent is always measured in the same run, also when it fails. Latency is not an input of the decision. Bootstrap: B = 10,000, 95 % percentile intervals, clusters are the seed episode (Tier 1) and the EN/JA twin pair (Tier 2).

### 4.4 Served verdict, demotion and what it means

The served verdict of each served model is the ADR-0012 D-2 table applied to that model and its twin against RRF on this set (independent of `ship.yaml` and of the candidate):

| Outcome | Effect |
| :--- | :--- |
| PASS (`T1_strict`, `T2_no_harm`, no relearning) | keep |
| FAIL or CONDITIONAL | **demoted to RRF** |
| `not_evaluable` (too few queries, incomplete Tier 2, empty pools above 0.15, a missing or unverifiable masked twin where the mask is not empty, an undefined delta) | no pointer change; the model is reported as `unverified` |
| no report (incomplete look, rejected run) | no pointer change; reported |

Pointer action (ADR-0013 D-8, D-13.4): a served model that fails and a `promote` candidate are replaced (the failing model is listed with role `replaced`). A failing served model with a `refuse` or `not_evaluable` candidate is demoted (role `served` or `control`). A demotion goes to RRF only, never to `previous`, and starts no retraining.

Notes that matter when you read a result:

- **A demotion does not need evidence of harm.** FAIL includes "not `T1_strict`": a model whose Tier 1 gain is not significant on the new set is demoted (ADR-0013 Consequences). The minimum of 50 queries bounds this risk and does not remove it.
- A shipped profile can end on RRF while the candidate of the same run is PASS against RRF, because the candidate failed N1 to N4 against the failing incumbent. G4 can pass in that state.
- A running server keeps a demoted model until it is restarted.
- Demotion is recorded in the pointer, in the ledger, as an MLflow tag on the demoted model's run, and in `/v1/health`. The command exits 3.

### 4.5 Gate G4 in plain words (ADR-0013 D-10 and D-38)

G4 passes only if all of the following hold:

1. The simulated session runs through the API and writes impressions, events and feature logs. The joins show no unexplained orphan, and `replay_features` on the training rows deviates by at most `1e-6` (`device=cpu`).
2. `retrain` produces a candidate with lineage for **each shipped profile**: `sensor_anomaly_debug` and `training_data_mining` (`configs/ltr/ship.yaml`).
3. Each of those candidates is **PASS under condition A on a registered fresh set**, from a complete, counted look. CONDITIONAL, FAIL and `not_evaluable` do not count. **Beating the incumbent is not required for G4.** The CLAUDE.md 1.3 targets are reported on the same set but are not gating.
4. Every decision of D-8 and D-13 is executed according to its rule. The G4 report lists every look on every registered set for the shipped profiles and states what is served afterwards, per profile.
5. A degraded model is refused. A negative control (labels shuffled within each query, seed 1013 in `promotion.yaml`) is run on the same set with `--negative-control`. It is accepted only for a set and profile that already hold a complete counted look. It can never promote or demote, uses no look, records no verdict of record, and must leave the pointer bytes and served versions unchanged. If it satisfies the promote rule, G4 fails.
6. Tests cover the boundaries, the refusals, pointer atomicity under SIGKILL, demotion, rollback and health (listed in ADR-0013 D-10.6).
7. The A/B tests and all quality gates are green.

Amended by ADR-0019 (second iteration): items 2 and 3 apply to `sensor_anomaly_debug` only (`G4_PROFILES`, D-2), and the candidate must also pass condition Z (D-3). The negative control of item 5 is judged by the rule without Z (P, A, N5, N1 to N4). The result is in section "Results of the second iteration (2026-12-04)".

### 4.6 Rollback and restoration (ADR-0013 D-7, D-13.7)

`robosearch promote rollback --profile p` restores `previous` (version, evidence and experiment). `--to-rrf` serves no version and no experiment. No gate runs and nothing is deleted. If the restored model's latest verdict of record is FAIL or CONDITIONAL, `--restore-demoted` is required. That flag is the user's decision; automation and subagents must never pass it. A restored failed model is shown as `restored_failed` in health and is judged again only on another fresh set.

## 5. Fresh evaluation sets, looks and the ledger

### 5.1 Registering a set

`robosearch eval gate-set register --corpus-name <name> --run-seed <n> --index-name <name> --tier1-version <version> --tier2-queries <path relative to the data dir> [--judge-partition-id ID]` checks every rule below and refuses on any violation. Identical content gives the same id, which the command prints for `promote run --eval-set`.

Rules (ADR-0013 D-9; values in `configs/ltr/promotion.yaml`):

- At least 400 episodes, and a run seed that differs from every training or earlier gate corpus.
- No reproducibility key shared with `bench-medium` (burned: five test looks and all Phase 3 training, `training_run_seeds: [1003]`), with an earlier set, or with the lineage of the candidate or a served model.
- The Tier 1 seed differs from the collection seed 42.
- Tier 2: at least 40 new queries per profile (20 EN/JA twin pairs), written without access to model outputs, with no query hash in common with the v1 file (its sha256 is pinned in `promotion.yaml`) or with the candidate's training queries.
- Feedback from a gate corpus is never trained on.

The first fresh corpus is `bench-gate` (`configs/sim/bench-gate.yaml`: 600 episodes, 60 rendered, run seed 4001, robot models `franka_panda` and `ur5e_2f85`). Its Tier 1 data is set in `configs/ltr/gate_data.yaml` (seed 4101, 300 queries per profile). The build fails below these counts of queries with a positive: `scene_discovery` 50, `sensor_anomaly_debug` 163, `training_data_mining` 199, `sim_config_match` 50. The 163 and 199 are the Phase 3 test counts that ADR-0013 Consequences recommends at least.

The second fresh set is `bench-gate2` (`configs/sim/bench-gate2.yaml`: 600 episodes, 60 rendered, run seed 5001; Tier 1 seed 5101; Tier 2 file `labels/tier2/queries/gate-v2/queries.yaml`). Its registration is eval set `b4584d01a1d85edc`. The Tier 2 queries are the `gate-v2` file (ADR-0019 D-10). `bench-gate` stays as history and is listed in `promotion.yaml` among the burned corpora (`burned_corpora`, ADR-0019 D-3).

Steps before registration, in the order of the file headers: build the Tier 1 data and check the Tier 2 file (section 8, step 9), run the smoke test before any counted look (step 10), then register (step 11).

### 5.2 Looks

A **look** is a distinct combination of `(candidate hash, served hashes: incumbent and experiment control or none, rule-config hash)` for one `(eval_set_id, profile)`. **At most 1 look** per set and profile (`max_per_set_and_profile: 1`, ADR-0019 D-10; the first iteration allowed 3). An exhausted set needs a new fresh set. Every report prints its look number.

- **Incomplete look:** `look_start` without `look_end`. It has no verdict, and no other look starts on that set and profile until it is resumed to completion.
- **Resume:** running the identical command again while the look is incomplete. It is the same look (no new count) and judges only pairs without a stored grade. Stored grades never change.
- **Verdict of record:** the first complete PASS, FAIL or CONDITIONAL of a model for `(eval_set_id, profile, model_sha256)`. Later looks reuse it. `not_evaluable` is not a verdict of record.
- **Closed set:** a run in which a served model fails closes that `(eval_set_id, profile)`: no further look or resume, only replays and negative controls.
- **Replay:** `robosearch promote replay --run-id <id>` re-evaluates a recorded run read-only. It must reproduce that run's digest; it writes nothing.

### 5.3 The ledger

`<data dir>/reports/p4-gate/ledger.jsonl` is append-only and fsynced. It records registrations, rejected runs, look starts, resumes and ends, verdicts of record, demotions, closed sets, negative controls, bootstrap, promotion, share and rollback. An unreadable ledger stops every command that evaluates, promotes or restores a model (`rollback --to-rrf` still works and reports that it could not be recorded). The ledger is an honesty control on one data directory, not tamper protection; promotions must use one data directory.

### 5.4 Power and multiplicity

The first iteration allowed three looks on one set, not corrected for multiplicity; the second iteration allows one (ADR-0019 D-10). N1 needs a clear Tier 1 gain. The Tier 2 conditions detect only large harm (about -0.05 for NDCG@10 or -0.10 for MRR, per ADR-0012 D-2 as summarised in `phase3-ltr.md`).

## 6. A/B split

- `robosearch promote run --ab-share-bp N` (default 10000, no experiment) or `robosearch promote share --profile p --share-bp N` sets the treatment share in `1..9999`. `10000` ends the experiment.
- The **control** is the experiment's control, else the previously served version, else RRF. Only RRF, or a bootstrapped or promoted model whose latest verdict of record is not FAIL or CONDITIONAL, may take traffic. A failing incumbent never becomes a control.
- Assignment is a pure function of the query id: `bucket = int.from_bytes(sha256(f"{experiment_id}|{query_id}")[:8], "big") % 10000`; the arm is `treatment` iff `bucket < treatment_share_bp`. `experiment_id` is the first 12 hex characters of the sha256 of `profile|control|treatment|share_bp`, where control and treatment are the version names (or `rrf`). Changing a version changes the id, so assignments change.
- `api/serving.py` builds one `LTRReranker` per arm and a wrapper `Reranker` that picks the arm for each query. `finalize` recomputes the same function, so both calls reach the same arm.
- Query ids are generated by the server. The `X-RoboSearch-Variant` header is validated and echoed in the `debug` block; it **never** changes the assignment.
- `SearchResponse.model_version` (and the `model_version` field of the response body) is the version of that query's reranked candidates; the impression, the query log and the feature log carry the same value. The response also carries `experiment {experiment_id, arm}` or null.
- A share change takes effect at the next start. `/v1/health` shows the experiment, both versions and the share.

## 7. Web UI and dataset export

### 7.1 The UI

- Served at `/ui/` from package files only (`index.html`, `app.js`, `style.css`); no build step and no fetch from another origin.
- Content-Security-Policy with Trusted Types and no inline script or style; `frame-ancestors 'none'`; `Cache-Control: no-store` (`api/routes_ui.py`).
- It is served by the same process, so it is reachable only as far as the server is bound; the default bind is `127.0.0.1` (section 9).
- Tests: `tests/ui/` (Playwright, marker `ui`). They skip when the Playwright browser binaries are not installed. The test module states that nothing is downloaded there and that `uv run playwright install chromium` is the developer's decision. `RS_UI_BROWSER_EXECUTABLE` names another installed Chromium.

### 7.2 Export (`POST /v1/export`)

Body: `{"format": "parquet" | "hdf5" | "lerobot_v3", "episode_ids": [...] | "segment_ids": [...], "include_video": true}`. A whole episode is exported entirely; a segment as its half-open time window. The archive is then downloaded from `GET` or `HEAD /v1/export/{export_id}/download` (`application/zip`, attachment). The route records **no** feedback; the UI reports the export separately through `/v1/feedback`.

Caps (`configs/api/export.yaml`, all inclusive; they are operator choices, not measured limits): at most 100 requested items; 50 distinct episodes; 400,000 telemetry rows at 500 Hz; 25,000 frames per camera at 30 fps; 1 GiB per export; 5 GiB retained across exports, and nothing is deleted automatically. A missing or invalid `export.yaml` switches export off (503 `export_unavailable`); there are no code defaults.

Status codes (`routes_export.py`): 404 not found; 409 segment stale (the index differs from the lake); 413 too large; 422 invalid selection or unexportable data (including the `lerobot_v3` refusals below); 429 busy; 500 unreadable lake data or write failure; 503 unavailable; 507 storage full.

Connections accepted on a non-loopback address get export only with `ApiConfig.export.allow_non_loopback`.

### 7.3 Formats and the training-data rule

- `parquet` and `hdf5` are inspection formats. They keep corrupted rollouts and record `task_success`, `failure_mode`, `physics_stability_score` and non-finite counts per item in the manifest.
- `lerobot_v3` is training data. It refuses the **whole request** with 422 `corrupted_rollout` when an item has `failure_mode = divergence` or a `physics_stability_score` below the floor, and with 422 `non_finite_data` when any value in the item's 500 Hz window is non-finite. The floor is `rules.training_data_mining.corrupt_stability_below` in `configs/ltr/labels.yaml` (0.8 at the time of writing), read by `api/serving.py`. If it cannot be read, `lerobot_v3` alone is refused (fail closed).

### 7.4 LeRobot: what is verified and what is not

The UI labels this format "LeRobot v3.0 style (not verified with lerobot)". The reference note `docs/reference-lerobot-v3.md` was collected from the upstream `main` branch on 2026-11-29, not from a pinned commit, and marks its own unverified items. Known gaps, as recorded in the repository:

- No conformance check against the `lerobot` package; it is not a dependency (`reference-lerobot-v3.md`).
- The reader's row selection was not read; the H.264 declaration for video is not verified against the reader (the writer's default codec is `libsvtav1`, `reference-lerobot-v3.md`).
- Field choices to confirm before training use (backlog B-40): action is `ctrl` at the same step (not the next state); `observation.state` is the full `qpos`, including the privileged object pose; the task string is `task_type`. Export archives accumulate with no cleanup command.

## 8. Runbook

All commands run from the repository root, macOS defaults. Heavy jobs run under the machine-wide lock (CLAUDE.md 10.6): `uv run python scripts/heavy_lock.py -- <command>`. The wrapper accepts `--timeout`, `--grace`, `--label`, `--lock-path` and `--status` (`scripts/heavy_lock.py`). The `robosearch` subcommands already pin `OMP_NUM_THREADS=1` for `serve`, `retrain`, `promote` and `simulate` (cli.py); for the `python -m` module forms the docstrings set it explicitly.

Two rules apply to every step:

- Stop `robosearch serve` on an index before any job that opens that index. Backlog B-20 records that the local backend holds an exclusive writer lock even for reads, so `search` and `serve` cannot run together on one index. The simulator and the gate jobs also open the index in-process; `configs/ltr/gate_data.yaml` says "opened with the writer lock: stop the server first" for the smoke test. Apply the same rule to every job in this section (an inference from those two sources, not a tested fact).
- Never run a simulator or a gate job against a gate corpus as training data. The simulator runs on `bench-medium` (`configs/ltr/simulator.yaml`).

Steps, in order:

1. **Index the corpora** (once per corpus; the existing Phase 2 stages): `robosearch annotate --run-id <run>`, then `robosearch index --run-id <run> --index-name <name>`.

2. **Bootstrap the pointers** (once, before the first `serve`): `robosearch promote init`. Refuses the whole command on any problem; until it succeeds, shipped profiles serve RRF.

3. **Simulated-user sessions** (heavy): `uv run python scripts/heavy_lock.py -- robosearch simulate run [--config PATH] [--run-id ID] [--eta-true X] [--streams feedback,swap] [--corpus NAME] [--index-name NAME] [--seed N] [--feedback-sessions N] [--swap-impressions N] [--no-verify]`. Defaults come from `configs/ltr/simulator.yaml` (corpus `bench-medium`, 1,200 feedback sessions per shipped profile, 22,000 swap impressions). The run resumes if repeated. It writes `reports/p4/sim/<run-id>/` and `reports/p4/eta/<run-id>.json`. `--no-verify` skips the join check.

4. **Verify the joins**: `robosearch simulate verify --run-id <run-id>`. Orphans and mismatches fail; a run with no query to check fails too.

5. **Refit `eta` if needed**: `robosearch simulate fit-eta --run-id <run-id>`. Exit code 3 means no usable `eta`, or one outside the 0.10 tolerance of the run's `eta_true`.

6. **Retrain one candidate for each G4 profile** (`sensor_anomaly_debug` only; ADR-0019 D-2). `training_data_mining` is refused by `retrain` with exit 2 and nothing is written (`RRF_ONLY_PROFILES`, `schemas/scope.py`): 

   ```bash
   uv run python scripts/heavy_lock.py -- robosearch retrain --profile sensor_anomaly_debug \
       --session-dir <data dir>/reports/p4/sim/<run-id> --eta-report <data dir>/reports/p4/eta/<run-id>.json
   ```

   The second iteration's inputs (`--only-sessions`, `--leave-out-description`, an explicit Tier 1 frames version, and the null ensemble) are described in ADR-0019 (Addendum 2026-12-03, items 1 and 2). `--no-null-ensemble` and `--trainer-config` are for development only: a candidate built with either cannot pass the promotion gate (`robosearch retrain --help`, `cli.py`).

   Give `--session-dir` once for **every** simulator run whose queries are in the logs, or `--real-traffic`. Without `--eta-report` the candidate is recorded with `eta_source: assumed`. `--cutoff` takes an ISO 8601 time with a UTC offset. The command prints the version of the candidate (use it in step 12) and exits 1 when no candidate was produced. `--negative-control` also exports a degraded candidate (use it only as in section 4.5, item 5).

7. **Replay the features** of a candidate's training rows (tolerance `1e-6`):

   ```bash
   uv run --no-sync python -m robosearch.ltr.retrain verify-features --profile <profile> --candidate <version>
   ```

   `--index-name` is **required** and must hold the candidate's training corpus. `bench-medium` and its case variants are refused (introduced while gate G3 was open; G3 closed on 2026-12-04, and lifting the refusal is backlog B-64) with exit 2 before the index is opened; use the clone `bench-medium-i2` (ADR-0019 D-1; `FROZEN_INDEX_NAMES`, `ltr/retrain.py`). A symlinked alias of the frozen index exits 1, not 2 (backlog B-60). Other options: `--data-dir`, `--json`. Exit 0 when every row is reproduced, 1 on a deviation or any other failure, 2 on usage.

8. **Build the fresh gate corpus** (once per set; the second set is `bench-gate2`, the first was `bench-gate`, kept as history). For `bench-gate2`: `robosearch corpus build bench-gate2`, then `robosearch annotate --run-id bench-gate2` and `robosearch index --run-id bench-gate2 --index-name bench-gate2`. The catalog run id is the corpus name. On 2026-12-04 the three commands ran in this order under one heavy lock with `HF_HUB_OFFLINE=1`, between a freeze check and a frozen-input check (script `data/reports/p4-iter2/p4_16_build.sh`, log `data/reports/p4-iter2/logs/p4-16-build.log`). The first set's build used the same pattern, as the 2026-11-29 run did.

9. **Build the Tier 1 data and check the Tier 2 file** (before the smoke test):

   ```bash
   uv run python scripts/heavy_lock.py --label p4-10-tier1 -- env HF_HUB_OFFLINE=1 \
       uv run --no-sync python -m robosearch.ltr.gate_data tier1
   uv run --no-sync python -m robosearch.ltr.gate_data check-tier2 --queries labels/tier2/queries/gate-v2/queries.yaml
   ```

   `tier1` creates the queries and qrels under `<data dir>/labels/tier1/<corpus>/<version>/` (create only). `check-tier2` is read-only. The command above is the `bench-gate2` form (gate-v2 file, 220 queries); the first set used `gate-v1`. The Tier 1 version of `bench-gate2` is `g2-s5101-c2a8d841d-f4d28aaad-q300`. Options: `--config`, `--data-dir`, `--json`. Exit codes: 0 ok, 1 refused or problems, 2 usage or a native crash.

10. **Runtime smoke test** (heavy; before any counted look; it reads a burned corpus and writes no gate state):

    ```bash
    uv run python scripts/heavy_lock.py --label p4-smoke -- env OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
        uv run --no-sync python -m robosearch.ltr.gate_data smoke-runtime
    ```

11. **Register the set**: `robosearch eval gate-set register --corpus-name bench-gate2 --run-seed 5001 --index-name bench-gate2 --tier1-version g2-s5101-c2a8d841d-f4d28aaad-q300 --tier2-queries labels/tier2/queries/gate-v2/queries.yaml`. Keep the printed eval set id (`bench-gate2` gave `b4584d01a1d85edc`). The first set was registered with `--corpus-name bench-gate --run-seed 4001 --index-name bench-gate` and the gate-v1 file. On 2026-12-04 it ran with exactly these flags after a freeze check (log `data/reports/p4-iter2/logs/p4-16-register.log`).

12. **Run the gate** (heavy; one at a time):

    ```bash
    uv run python scripts/heavy_lock.py -- robosearch promote run --profile <profile> \
        --candidate <version> --eval-set <eval set id> [--ab-share-bp N] [--negative-control]
    ```

    Exit codes: 0 done (promote or refuse); 3 a served model was demoted to RRF; 4 the run was rejected or incomplete, or a served model ended `not_evaluable`. Since ADR-0019 D-2, `promote run` for `training_data_mining`, `promote share`, and a `rollback` that could restore a model are refused with exit 2 and write nothing (`RRF_ONLY_PROFILES`; `rollback --to-rrf` stays allowed). The look budget is 1 per set and profile (section 5.2). A refusal raised by a pre-check of another `promote` command prints one `error: refused:` line per reason and exits 1.

13. **Check the state** (read only; exits 1 when the ledger cannot be read): `robosearch promote status [--profile <profile>]`.

14. **Serve**: `robosearch serve` (default `127.0.0.1:8000`; `--index-name` for a named index). `robosearch serve --check` builds the app, runs its startup once, prints the summary and exits 0 (ok) or 1 (degraded), without binding a port. Health is at `GET /v1/health`. A pointer change needs a restart.

15. **Change traffic or undo**, each followed by a restart:
    - `robosearch promote share --profile <profile> --share-bp <1..10000>` (10000 ends the experiment);
    - `robosearch promote rollback --profile <profile> [--to-rrf] [--restore-demoted]` (`--restore-demoted` is the user's decision only);
    - `robosearch promote replay --run-id <id>` (read only; exit 1 when the digest is not reproduced, 4 when the ledger has no completed run of that id).

Other commands in this area: `robosearch train --profile all` (Phase 3 training, exports into `models/`; it does not change what is served), `robosearch eval verdict --report <path> [--rule adr-0012-rev1]` (no `--config` option), `robosearch eval latency` and `robosearch eval run` (Phase 3 harness). Their options are in [phase3-ltr.md](phase3-ltr.md).

## 9. Security notes

- The server binds to `127.0.0.1` by default. Another address needs `--allow-remote`, and the API has no authentication (`serve`). Feedback is on by default only for a loopback bind; on a non-loopback bind it needs `--feedback`, and that flag only switches the sink on for remote connections.
- The write routes (`POST /v1/feedback`, `POST /v1/export`) require `Content-Type: application/json`, a loopback `Host` (403 otherwise, against DNS rebinding) and, when an `Origin` header is sent, the server's own origin (403 otherwise, against cross-site posts). They run before the body is read. CORS is off by default (ADR-0013 D-12).
- **The `Host` check is not access control.** It reads request headers only. A non-browser client that can reach the port and sends `Host: 127.0.0.1` passes it. With `serve --allow-remote --feedback`, anyone who can reach the port can write feedback. A browser at the server's non-loopback address gets 403 on `/v1/feedback`, so its impressions have no events and never enter training. Relaxing the check or adding a client-address check needs a user decision (backlog B-38; ADR-0013 D-12 addendum).
- No route promotes, demotes, shares or rolls back. Those are CLI commands only.
- No user id, IP address or user agent is stored. The search log holds query text; it stays under `data/logs`, is never sent to the `api` tier, and deleting logs needs the user's approval (ADR-0013 D-12).
- Feedback is untrusted input. The control against a poisoned model is the gate on ground-truth fresh data and the judge, not the log.
- Pointers, lineage, the ledger, reports and error messages hold no absolute path and no secret (CLAUDE.md invariant 14). Errors are scrubbed before they are printed.
- The export archive id is a random server-chosen token matched against a strict pattern; the download route can name no other file.

## 10. Limitations and open items

### 10.1 Evidence limits

- **Simulated data only.** No real users have produced feedback. G4 is evidence that the plumbing works and that the gate behaves as specified, not evidence of real relevance gain (B-43). Simulated clicks derive from the Tier 1 label rules, and the gate's Tier 1 uses the same generator (query-text overlap of 134 to 255 of 200 to 300 queries per profile, as recorded in B-43). The G4 report must state per-query overlap, candidate-minus-incumbent deltas, and the judge's limit (ADR-0011).
- **Power.** The Tier 2 conditions detect large harm only. N1 needs a clear Tier 1 gain. The first iteration allowed three looks per set and profile, not corrected for multiplicity (ADR-0013 Consequences); the second allows one (ADR-0019 D-10).
- **A promotion needs fresh data.** Each new candidate needs a new fresh set, new Tier 2 queries and judge time (ADR-0013 Consequences; estimates for the judge run are in D-040).
- **E-B26 was synthetic** and its floor was not tested (ADR-0008 A1.5, A1.7).

### 10.2 Open items

| Id | Status (2026-11-29) | Summary |
| :--- | :--- | :--- |
| B-34 | open, Phase 4 | Query-by-example requests default to the shipped anomaly profile, which no collection or evaluation covers. Disclose, or serve RRF for example requests until covered |
| B-35 | open, next feature or DTW change | Collection identity and model manifests do not hash the DTW config |
| B-36 | open, Phase 4 | A one-query Tier 2 with zero delta passes the harm guard (no Tier 2 minimum in the guard). Condition P in `promotion.yaml` sets a 30-query minimum for the gate; the backlog entry is not marked closed |
| B-38 | open, Phase 4 review | Host and Origin guards cover write routes only; the `Host` check is not access control (section 9); the CLI warning text needs a fix |
| B-40 | open, user decision | LeRobot export choices to confirm before training use (section 7.4); no conformance check; archives accumulate |
| B-41 | open, after G4 | A FAIL on one set is a verdict of record that can later demote a model; a complete look with an unverified served model can be resumed without limit; search and plan error drops have no threshold; the negative control runs after a promoting look, so the G4 report must show the control's own A verdict |
| B-42 | open, user decision | `parquet` and `hdf5` export still include corrupted rollouts (facts recorded per item; `lerobot_v3` refuses them). The search-route recording guard does not cover a caller-injected reranker's own logger |
| B-43 | open, G4 report | Simulated clicks and the gate's Tier 1 share one generator (section 10.1) |
| B-32 | open, Phase 4 or next iteration | Logged `rank_pre_postprocess` in model mode is the previous model's rank (not used for IPW); early stopping uses LightGBM's gain and skip rules, not the harness's |
| B-26 | answered for weights; MLflow default open | E-B26 chose S2. The MLflow file store still needs `MLFLOW_ALLOW_FILE_STORE` (see `phase3-ltr.md`) |
| B-61 | open, after G4 (noted 2026-12-04) | Meaning of the gate report field `tier1_query_overlap`: the number of Tier 1 gate query hashes that also occur in the candidate's lineage query hashes (`ltr/_promotion/run.py`). It is report-only and was undocumented until this note. Templated Tier 1 texts repeat across corpora while the targets are fresh episodes. Open: whether registration should bound it. Values: 70 on `b4584d01a1d85edc`, 63 on `96a199396138c6d9` |

Closed in Phase 4: B-29 (per-query `model_version`), B-33 (pointer resolves serving), B-37 (feature logger flush at exit, closed by P4-08), B-39 (`simulate verify` exits 1 for an unknown run id).

### 10.3 Other open points

- **G3 first.** G3 was closed on 2026-12-04 by one valid latency measurement under rule `adr-0020-v1` (ADR-0020; `phase3-ltr.md`). Until then D-039 let Phase 4 development run first, from a frozen snapshot of the G3 evidence.
- **Ship scope.** `configs/ltr/ship.yaml` is not edited by any program. It remains the G3 record. A demotion does not change it; moving a demoted profile to `rrf_fallback_profiles` is a manual, user-approved edit with an ADR addendum (ADR-0013 D-13.9).
- **Running servers.** A promotion, demotion or rollback takes effect at the next start (ADR-0013 D-7).
- **Documents not in this change.** `CLAUDE.md` sections 3.2 (step 6), 4.6 and 7, and `PLAN.md` are not edited for Phase 4 (ADR-0013 Consequences). The registry status lines of ADR-0008 and ADR-0013 are for the orchestrator.
- **Not verified in this note:** that `robosearch corpus build bench-gate` writes the catalog run id `bench-gate` (section 8, step 8); the internal layout of the feedback Parquet files beyond ADR-0013 D-2; the LeRobot reader's behaviour; the estimated judge time of P4-10 (D-040 gives the estimate, the run was not checked here).
