# ADR-0013: Feedback contract, candidate promotion gate, automatic demotion and A/B serving

- **Status:** accepted (2026-11-29; the three former open questions were decided by the user, PLAN D-038)
- **Date:** 2026-11-29
- **Owner task:** P4-01 (implemented by P4-02a, P4-02b, P4-06, P4-07, P4-10, P4-11)

## Context

CLAUDE.md section 3.2 step 6: feedback joins impressions by `query_id`, models are retrained with IPW, gated, then promoted. Section 7 (Phase 4): a scripted simulated-user session produces logs that retrain a model which passes the Phase 3 gate, promotion is blocked on regression, and `orchestrator` traffic is A/B split by profile version. Section 4.5 and invariant 12 (embedding spaces) and invariants 6, 8, 9, 14 apply. ADR-0012 D-6 requires that any promotion of an `rrf_fallback` model and any re-evaluation of a shipped model by this gate use data that none of the five test-fold looks has seen.

The code on 2026-11-29:

- No feedback code, route or log exists.
- Serving loads the **latest exported** model per profile (`ltr/exporter.latest_model_dir`, `api/serving.load_latest_models`), so any export changes what is served. `robosearch train` exports into `<data_dir>/models`.
- `LTRReranker` holds one model per profile. `api/variants.py` only reports a selected version. `model_version` in a response is the static per-profile value (B-29).
- Only `api/serving.py` may import `ltr`, and `api/` writes no files (`tests/unit/api/test_errors_and_layering.py`).
- `configs/ltr/ship.yaml` ships `sensor_anomaly_debug` and `training_data_mining`; `scene_discovery` and `sim_config_match` serve RRF.

Labels, propensities and training are ADR-0008.

## Options considered

**What serving loads**

1. Latest export (today): no gate can stop an export from being served. Rejected.
2. An MLflow stage tag as the authority: serving would depend on the tracking store; tags are not an atomic, hash-pinned commit. Rejected as authority (tags still mirror the result).
3. **A hash-pinned `PROMOTED.json` pointer per profile, written only by the promotion code (chosen).**

**Where the feedback writer lives**

1. In `api/`: breaks "api writes no files". Rejected.
2. A Protocol in `ltr/`: `api/routes_feedback.py` would import L5. Rejected.
3. **A Protocol in L1 `schemas/`, implemented in `ltr/`, injected by `api/serving.py` (chosen).**

**A/B mechanism**

1. A per-request version selector (today's hook) with a multi-model `LTRReranker`: changes the reranker's contract.
2. **A wrapper `Reranker` over two `LTRReranker` instances in `api/serving.py` (chosen).**

**Gate comparison**

1. Candidate vs RRF only: a candidate worse than the served model could replace it.
2. Candidate vs incumbent only: loses the meaning of "passes the Phase 3 gate".
3. **Both (chosen).**

**A served model that is not PASS on fresh data**

1. Change nothing automatically; report the numbers and let the user decide (the architect's recommendation).
2. **Demote it to RRF automatically (chosen by the user, PLAN D-038).**

## Decision

### D-1. Schemas: new L1 module `schemas/feedback.py`

Pure pydantic and standard library (layer contract C3), `extra="forbid"`, `frozen=True`, exported from `schemas/__init__`. No segment-schema change, so no manifest bump or re-index; no `FEATURE_SPEC` change.

Constants: `FEEDBACK_SCHEMA_VERSION = 1`, `MAX_IMPRESSION_ITEMS = 200`, `MAX_FEEDBACK_BATCH = 100`, `MAX_WATCHED_SEC = 3600.0`, `AB_BUCKETS = 10_000`; `SEGMENT_ID_PATTERN` (moved from `api/models.py`) and the same shape for query ids: `^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$`; event ids `^[0-9a-f]{32}$`; experiment ids `^[0-9a-f]{12}$`.

Enums: `FeedbackAction` (`play | bookmark | export`), `EntryPoint` (`search | example | similar`), `AssignmentArm` (`control | treatment`), `FeedbackStatus` (`accepted | duplicate | conflict | unknown_query | not_displayed | query_limit`).

| Model | Field | Type and validation | Origin |
| :--- | :--- | :--- | :--- |
| `FeedbackSubmission` | `event_id` | event id; the idempotency key | client |
| | `query_id`, `segment_id` | id patterns | client |
| | `action` | `FeedbackAction` | client |
| | `watched_sec` | finite, `[0, 3600]`; **required iff** `action == play`, else must be null | client |
| | `client_timestamp` | aware datetime or null; informational, never used for order or labels | client |
| `FeedbackEvent` (extends `FeedbackSubmission`; the stored record) | `schema_version` | literal 1 | server |
| | `received_at` | aware datetime | server |
| `FeedbackOutcome` | `event_id`, `status` | | server |
| `ImpressionItem` | `segment_id`, `episode_id` (ULID), `rank` | `rank` in `1..200` | server |
| `ImpressionRecord` | `schema_version`, `query_id`, `timestamp` | | server |
| | `entry_point`, `ranking_profile` | | server |
| | `model_version` | non-empty or null (RRF): the version that scored **this** query | server |
| | `corpus_name` | from the opened index manifest | server |
| | `items` | 1 to 200; ranks are exactly `1..n` in order; segment ids unique | server |
| `AssignmentRecord` | `schema_version`, `query_id`, `timestamp`, `ranking_profile` | | server |
| | `experiment_id` | experiment id | server |
| | `treatment_share_bp` | `1..9999` | server |
| | `bucket` | `0..9999`, must equal `assignment_bucket(experiment_id, query_id)` | server |
| | `arm` | `treatment` iff `bucket < treatment_share_bp` (validated) | server |
| | `control_model_version`, `treatment_model_version` | non-empty or null (RRF); property `model_version` returns the arm's | server |

Pure helpers in the same module:

```text
assignment_bucket(experiment_id, query_id) =
    int.from_bytes(sha256(f"{experiment_id}|{query_id}".encode()).digest()[:8], "big") % 10_000
experiment_id_of(profile, control_version, treatment_version, share_bp) =
    sha256(f"{profile}|{control_version or 'rrf'}|{treatment_version or 'rrf'}|{share_bp}").hexdigest()[:12]
```

`FeedbackWriteError` is added to `schemas/errors.py`.

```python
@runtime_checkable
class FeedbackSink(Protocol):  # thread-safe
    def record_impression(
        self, impression: ImpressionRecord, assignment: AssignmentRecord | None = None
    ) -> bool: ...   # never raises into search; False = dropped and counted
    def record_events(
        self, events: Sequence[FeedbackEvent]
    ) -> tuple[FeedbackOutcome, ...]: ...   # accepted events are durable on return; FeedbackWriteError
    def stats(self) -> Mapping[str, int]: ...
    def flush(self, timeout_sec: float = 30.0) -> bool: ...
    def close(self) -> None: ...   # idempotent
```

### D-2. Log layout and join keys

```text
<data_dir>/logs/feedback/impressions/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet
<data_dir>/logs/feedback/assignments/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet
<data_dir>/logs/feedback/events/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet
```

Columns: the id columns below, `timestamp` (int64 microseconds, UTC; `received_at` for events), `ranking_profile` and `model_version` where the record has them, and `record_json` (the L1 model as JSON; the schema is the contract). Same atomic write as the search log (hidden temp file in the same directory, fsync, `os.replace`, directory fsync); readers see only final names. Impressions and assignments go through a bounded asynchronous writer (drops are counted). **Events are durable before the response**: one partition per accepted batch; on a write failure nothing of the batch is acknowledged.

| Join | Keys | Duplicate rule |
| :--- | :--- | :--- |
| `QueryLogRecord` and `FeatureLog` (existing) | `query_id` | last by timestamp |
| `ImpressionRecord` and `QueryLogRecord` | `query_id` | impression: last by timestamp |
| `ImpressionRecord.items` and `FeatureLog` | `(query_id, segment_id = candidate_id)` | |
| `AssignmentRecord` and `ImpressionRecord` | `query_id` | last by timestamp |
| `FeedbackEvent` and `ImpressionRecord` | `(query_id, segment_id)` | events: first by `received_at` per `event_id` |

Orphans (event without impression, impression without query record or feature rows) are counted and excluded.

### D-3. Impressions are recorded by the server

`api/routes_search` records one impression after the response body is built, for all three search entry points: the returned hits (`rank` = `hit.rank`), the per-query `model_version`, the manifest's corpus name, and the assignment if an experiment is active. No hits, no impression. There is **no route that writes an impression**; a client cannot supply ranks, versions or arms. A sink failure never fails a search. `ImpressionRecord` is authoritative for the displayed ranks and must agree with `FeatureLog.rank_displayed` (ADR-0008 D-2). Training needs the feature log: if a sink is wired while feature logging is off, health says that the feedback cannot be used for training.

### D-4. `/v1/feedback`, idempotency and replay

Request `{"events": [FeedbackSubmission, ...]}` with 1 to 100 events; the server adds `received_at`. All three actions (including `export`) arrive through this one route; `/v1/export` writes no feedback.

| Condition | Result |
| :--- | :--- |
| valid body | 200 `{"outcomes": [...]}`, one status per event, in request order |
| invalid body (any event) | 422, nothing written |
| foreign `Host` or `Origin` | 403 |
| content type not `application/json` | 415 |
| no sink, or the durable write fails | 503 |

- `event_id` is first-write-wins: same id and same client fields gives `duplicate` (nothing written); same id with other fields gives `conflict` (nothing written). The sink loads the known event ids from the event log at startup, so this survives a restart.
- `unknown_query`: no impression for the `query_id`. The sink indexes recorded impressions in memory (immediately visible) and reloads them from the log at startup, newest first, up to a configured cap (default 100,000 queries).
- `not_displayed`: the segment is not an item of that impression. `query_limit`: more than 1,000 accepted events for one query.
- Replay is harmless: labels are a pure function of the de-duplicated logs, aggregated with `max` (ADR-0008 D-3), and a retrain records its cutoff.
- The conflict check holds per server process; two servers on one data directory may both accept an id, and the training builder de-duplicates by `event_id`.

### D-5. Wiring

`ltr/feedback_log.py` implements `FeedbackSink`. `api/serving.py` builds it and exposes it on `Wired` / `ServingInfo` / `Services`. `api/routes_feedback.py` imports only `schemas` and `api`. Close order: rerankers, then feature logger, then feedback sink. `create_app` accepts an injected sink for tests.

### D-6. Candidate models cannot be served

`robosearch retrain` writes **only** to `<data_dir>/models-candidates/<profile>/<version>/` (masked twin: `<data_dir>/models-candidates-masked/...`), never to `<data_dir>/models`. Serving never lists the candidate roots. The MLflow run is tagged `robosearch.stage=candidate` and `robosearch.model_sha256`.

Each candidate directory also holds `lineage.json`, published atomically with the model: `schema robosearch-ltr-lineage-v1`, profile, `model_sha256`, `dataset_fingerprint` (equal to the manifest's), training corpora, the sorted episode ids of every train and val row including seed and example episodes, the query hashes of the training and val queries, the Tier 1 frames version and manifest hash, the Tier 3 block (cutoff, counts, exclusions, `eta`, `eta_source`, scheme, floor, `alpha`, report and simulator-manifest hashes), config hashes and its own `lineage_sha256`. No paths.

`robosearch train` is unchanged (it still exports into `models/`); because serving follows the pointer, that no longer changes what is served. The evaluation and latency harnesses must resolve "the served model" through the same pointer resolver as serving (a demoted profile is timed on the RRF path), and take explicit candidate and incumbent versions in the gate, never "latest".

### D-7. Promoted pointer and serving resolution

`<data_dir>/models/<profile>/PROMOTED.json`, schema `robosearch-promoted-v1` (an L5 format, owned by `ltr/`):

```text
schema, profile, action: bootstrap | promotion | demotion | rollback | share
version | null, model_sha256 | null, manifest_sha256 | null, masked_model_sha256 | null
                                                    # version null = this arm serves RRF
evidence | null                                     # null iff version is null
  { kind: adr-0012-evidence | promotion-gate, run_id, report_sha256, eval_set_id | null,
    look_no | null, fresh: bool, rrf_verdict: PASS }
experiment | null
  { experiment_id, control_version | null, control_model_sha256, control_manifest_sha256,
    control_masked_model_sha256, control_evidence | null, treatment_share_bp }
demotions: [ { role: served | control | replaced, version, model_sha256,
               rrf_verdict: FAIL | CONDITIONAL, reasons[], eval_set_id, run_id,
               report_sha256, look_no } ]           # D-13
override | null
  { kind: restored_failed_model,
    restored: [ { model_sha256, rrf_verdict, eval_set_id, run_id } ] }
previous | null
  { version | null, model_sha256, manifest_sha256, masked_model_sha256, evidence, experiment }
written_at, pointer_sha256                          # sha256 of the canonical JSON without this field
```

`demotions` and `override` are carried by `share`, replaced by `promotion` and `demotion`, and cleared by `rollback` (which may set a new `override`).

**Atomic write:** under the inter-process lock `<data_dir>/models/.promotion.lock`; hidden temp file in the same directory, flush, fsync, `os.replace`, directory fsync. Only `ltr/promotion.py` writes it. A write is refused if the pointer on disk differs from the one the command read.

**Resolution at startup**, applied to each arm (the pointed version, and the control of an experiment), first matching row; there is never a fallback to "latest" or to `previous`:

| Order | Situation | Served | Skip code in health |
| :--- | :--- | :--- | :--- |
| 1 | `ship.yaml` missing or invalid (ADR-0012 D-8.2) | RRF for all | `ship_config` |
| 2 | pointer present but unreadable, wrong schema or profile, hash mismatch, named version missing, model hash mismatch, integrity or `FEATURE_SPEC` failure (also of an experiment's control) | RRF | `pointer_invalid` |
| 3 | the arm names no version and `demotions` holds an entry of role `served` or `control` | RRF | `demoted` |
| 4 | fallback profile and the arm has no **qualifying** evidence (or there is no pointer) | RRF | `rrf_fallback` |
| 5 | pointer absent, or the arm names no version | RRF | `not_promoted` |
| 6 | otherwise | the arm's model | |

- Evidence **qualifies** an arm of a fallback profile only if it is `promotion-gate` with `fresh: true`, on a registered fresh set, against RRF, with `rrf_verdict` PASS. `bootstrap` can never qualify one. This **amends ADR-0012 D-8.1** for exactly this case and for demotion (D-13): the pointer may serve a fallback profile's model, or RRF for a shipped profile. `ship.yaml` is not edited by any program and stays the record of the G3 scope.
- Feature logging continues in every row (a profile without a model is the RRF mode of `LTRReranker`).
- The ledger (D-9) is never an input of what is served.
- What is served is resolved from the pointer at startup only; a promotion **or a demotion** takes effect at the next start. Health re-reads the pointer for reporting and shows when the file differs from what is loaded (D-14).
- **Bootstrap** (`robosearch promote init`, once): for each shipped profile **without a pointer file**, find the versions in `models/` and `models-masked/` whose hashes equal `inputs.models.<profile>.sha256` and `.masked_sha256` of the report of `ship.evidence_run`; write an `adr-0012-evidence` pointer with `fresh: false`. If the report or a version is absent, refuse. Also refuse a model for which the ledger holds a FAIL or CONDITIONAL verdict of record, and refuse if the ledger exists but cannot be read. Until bootstrapped, shipped profiles serve RRF.
- **Rollback** (`robosearch promote rollback --profile p`): restore `previous` (version, evidence, experiment), or, with `--to-rrf`, serve no version and no experiment. No gate is needed, `previous` is cleared, nothing is deleted. Refused when there is nothing to do (no `previous`, or `--to-rrf` while no model is served). Restoring a model whose latest verdict of record is FAIL or CONDITIONAL needs `--restore-demoted` (D-13.7).

### D-8. The promotion gate: gate, then publish

`robosearch promote run --profile p --candidate <version> --eval-set <id>`, one at a time (the promotion lock is held for the whole run; judge weights under the heavy lock). This command is the only evaluation that can promote or demote.

**Incumbent:** the pointer's served version; if it names none while the experiment's control is a model, that control; otherwise RRF. An arm of a fallback profile without qualifying evidence counts as no model.

1. Reconcile the ledger with the pointer (D-13.6), then read the pointer: the served models (D-13.1) and the incumbent.
2. **Checks before the look** (replays and negative controls follow D-9 and D-10). The set is registered, verifies and is not closed for `p`; no other look on `(eval_set_id, p)` is incomplete; look budget (D-9); candidate integrity, `FEATURE_SPEC`, lineage and masked twin; the candidate is not one of the served models; freshness for the candidate and every served model (D-9). A shipped profile with no pointer, or an invalid pointer, fails here. Any failure **rejects** the run: recorded as `run_rejected`, no look, nothing changes. Otherwise append `look_start` (or `look_resume`) **before** scoring; if the ledger cannot be written, stop.
3. Evaluate RRF, every served model with its masked twin, and the candidate with its masked twin, on identical pools, including stage-B judging of the union of the top-10 lists. No decision is derived until the judging job has finished. Write `<data_dir>/reports/p4-gate/<run-id>/report.json` (schema `robosearch-promotion-report-v1`: input hashes, per-ranker metrics, deltas against RRF and incumbent, targets, each condition, the candidate decision, each served model's verdict, the intended pointer action, reasons, `look_no`, a `quality_digest`).
4. Decide with pure functions of that evidence: the **candidate decision** `promote`, `refuse` or `not_evaluable` (table below), and one **served verdict** per served model (D-13.3). A candidate decision other than `promote` never changes what is served; a served verdict can (D-13).
5. Apply D-13.4. On `promote`: publish the candidate and its masked twin into `models/` and `models-masked/` (verified atomic copy; an existing different target is refused). Write the pointer if the action requires it (**the commit point**), then set MLflow tags (candidate: `robosearch.stage` = `promoted` or `refused`, `eval_set_id`, report hash; demoted models: D-13.5), then append `look_end` with the verdicts of record. A crash before the pointer write leaves serving unchanged; a failed MLflow tag is reported and does not undo the pointer.

**Evaluation definitions** are ADR-0009 D1 to D5 and D7 with these differences for a gate set: held out = **every** episode of the gate corpus (only the query's seed episode is removed), and its Tier 1 qrels are generated with `pool_scope: corpus` for that reason. Production recall, NMS, MMR and default filters apply identically to all rankers. Numbers are therefore not comparable with the Phase 3 numbers. Bootstrap as ADR-0009 D6 (B = 10,000, 95 % percentile, clusters = seed episode / twin pair); against RRF `rng = default_rng([0, tier, profile_idx, metric_idx])`, against the incumbent `default_rng([1, tier, profile_idx, metric_idx])`.

**Candidate rule, fixed now, before any Phase 4 result** (`configs/ltr/promotion.yaml`, pinned by a unit test; `C` candidate, `I` incumbent; all deltas paired):

| Id | Condition |
| :--- | :--- |
| P (else `not_evaluable`) | per profile: at least 50 Tier 1 queries with a defined NDCG@10; at least 30 evaluable Tier 2 queries (NDCG@10 defined); empty-pool share at most 0.15; Tier 2 top-10 coverage at least 0.95 for **each** compared ranker; freshness and look budget hold; candidate verifies |
| A (always) | `C` against RRF is **PASS** under ADR-0012 D-2: `T1_strict`, `T2_no_harm` (margin 0), `rule_relearning` false or `not_applicable` |
| N1 (if `I` is a model) | Tier 1 NDCG@10, `C - I`: mean `> 0` and CI lower bound `> 0` |
| N2 (if `I` is a model) | Tier 1 MRR, `C - I`: mean `>= -0.01` and CI upper bound `>= 0` |
| N3 (if `I` is a model) | Tier 2 NDCG@10 and MRR, `C - I`: each mean `>= -0.02` and CI upper bound `>= 0` |
| N4 (if `I` is a model) | every section 1.3 quality target (ADR-0009 D4, measured on this set) that `I` meets is also met by `C` |
| N5 (`training_data_mining`) | `C` shows 0 corrupted segments (applies with or without a model incumbent) |

`promote` iff P, A, N5 and, when there is a model incumbent, N1 to N4. `I` is the incumbent as measured in this run, **also when this run finds it failing**. A CONDITIONAL result under A is `refuse`; there is no acceptance flag (a served model that is not PASS is demoted, D-13). Against an RRF incumbent, the significant Tier 1 NDCG@10 gain is already part of A. Latency is not an input of the decision.

The verdicts of A and D-13.3 are the table result of ADR-0012 D-2 computed for the model itself, with the thresholds of P applied to RRF, that model and its masked twin, **independent of `ship.yaml`**: a fallback profile's model is never reported as `rrf_fallback` here.

### D-9. Fresh evaluation sets, looks and the ledger

**Registration** (`robosearch eval gate-set register`, before any candidate is scored on it) writes the set identity: corpus name, run seed, corpus fingerprint, index manifest hash, episode ids and the hash of their reproducibility keys `(mjcf_sha256, asset_manifest_sha256, random_seed, controller_id, canonical controller_params)`, Tier 1 version, manifest hash and seed, Tier 2 query-file hash and counts, judge partition id. `eval_set_id` = first 16 hex of the sha256 of that content without names and times. Tier 2 qrels files grow with each look and are recorded per look, not in the identity.

Enforced by code, failing closed:

1. At least 400 episodes, a run seed differing from every training or earlier gate corpus.
2. No reproducibility key shared with `bench-medium` (**burned**: five test looks and all Phase 3 training), with any earlier registered set, or with any episode of the lineage of the candidate or of a served model. A served model without lineage must be a bootstrap model (trained on `bench-medium`). If the `bench-medium` catalog rows cannot be read, the run is rejected.
3. Tier 1 seed differs from the collection seed 42.
4. Tier 2: new queries, at least 40 per profile (20 EN/JA twin pairs), written without access to model outputs; no query hash in common with the v1 file or with the candidate's training queries; new judgments with the ADR-0011 judge partition. Tier 1 query texts may repeat by template; the overlap is counted and reported.
5. Feedback from a gate corpus is never trained on (ADR-0008 D-4).

**Ledger** `<data_dir>/reports/p4-gate/ledger.jsonl`: append-only, fsynced; registrations, `run_rejected`, look starts, resumes and ends, verdicts of record, demotions, closed sets, negative controls, bootstrap, promotion, share and rollback. An unreadable ledger stops every command that evaluates, promotes or restores a model (`rollback --to-rrf` still works and reports that it could not be recorded). The ledger is an honesty control on one data directory, not tamper protection: promotions use one data directory.

**Looks.** A look is a distinct `(candidate hash, served hashes: incumbent and experiment control or none, rule-config hash)`. **At most 3 looks per `(eval_set_id, profile)`.** An exhausted set needs a new fresh set. Every report prints the look number.

- **Incomplete look:** `look_start` without `look_end` (crash, unfinished judge job, failed report or pointer write). It has no verdict. Until it is resumed to completion no other look starts on `(eval_set_id, p)`.
- **Resume:** running an identical triple again while the look is incomplete, or complete with some evaluated model lacking a verdict of record, on a set that is not closed. It is the same look (no new count) and may judge only pairs without a stored successful grade; stored grades never change.
- **Verdict of record:** the first complete PASS, FAIL or CONDITIONAL of a model for `(eval_set_id, profile, model_sha256)`, as candidate or as served model; written with `look_end`. Later looks reuse it for A and D-13.3; recomputed numbers (the qrels grow) are reported as information only. `not_evaluable` is not a verdict of record.
- **Closed set:** a run in which a served model's verdict is FAIL or CONDITIONAL closes `(eval_set_id, p)`: no further look or resume, only replays and negative controls. Without this, a candidate refused against a failing incumbent could be promoted on the same set against RRF without N1 to N4.
- **Replay:** every other repeat of a complete triple, and `robosearch promote replay --run-id <id>` (needed once the pointer has moved). Read-only: no look, no pointer, verdict or tag is written; it uses the qrels version recorded with that run and must reproduce its digest.

### D-10. What "G4 passes" means, and refusing a degraded model

G4 passes iff all of the following hold:

1. The simulated session runs through the API stack and writes impressions, events and feature logs; joins show no unexplained orphan; `replay_features` on the rows used for training deviates by at most `1e-6` (`device=cpu`).
2. `retrain` produces a candidate with lineage for **each shipped profile** (the `shipped_model_profiles` of `ship.yaml`: `sensor_anomaly_debug` and `training_data_mining`, whether or not the profile is demoted at that time).
3. Each of those candidates is **PASS under condition A on a registered fresh set**, from a complete counted look. This is the meaning of "passes the Phase 3 gate" under ADR-0012 D-6: the verdict rule in force (rev1) on fresh data. CONDITIONAL, FAIL and `not_evaluable` do not count. **Beating the incumbent is not required.** The section 1.3 targets are reported on the same set but are not part of the verdict; the approvals in `ship.yaml` refer to `bench-medium` and are not applied. Latency and DTW remain G3 evidence.
4. Every decision of D-8 and D-13 is executed correctly: a refusal that follows the rule and a demotion that follows the rule are correct behaviour. The G4 report lists **every look on every registered set** for the shipped profiles, and states per profile what is served afterwards (model version, or RRF and why).
5. **A degraded model is refused**: a negative control trained from the same data with labels shuffled within each query (seeded) is run on the same set with `--negative-control`. It is accepted only for an `(eval_set_id, profile)` that already holds a complete counted look (so it is never a free first look at a served model). Such a run can never promote **or demote**, uses no look, records no verdict of record and is recorded; the pointer bytes and served versions must be unchanged. If it satisfies the promote rule, G4 fails.
6. Tests also cover: a better candidate replacing a deliberately weak incumbent; every boundary of A and N1 to N5 on hand-made evidence; `not_evaluable` or rejection for lineage overlap, an exhausted set and an unreadable ledger; refusal of a tampered model; atomicity of the pointer under SIGKILL; and for D-13: demotion on FAIL and on CONDITIONAL; no change on `not_evaluable` (including incomplete Tier 2), on an incomplete or rejected run, on a negative control and on a replay; verdict of record, closed set and unchanged look count; recovery after SIGKILL on both sides of the pointer write; rollback with and without `--restore-demoted`; `promote init` refusing a demoted model; `ship.yaml` bytes unchanged; health and skip code `demoted`.
7. A/B tests (D-11) and the full quality gates are green.

A fallback profile may be promoted by the same command; it is not required for G4.

### D-11. A/B split

- The experiment is part of the pointer. `promote run --ab-share-bp N` (default 10000, no experiment) or `promote share` sets `treatment_share_bp` in `1..9999`; the control is the pointer's previous served version, or RRF. Only RRF, or a bootstrapped or promoted model whose latest verdict of record is not FAIL or CONDITIONAL, can receive traffic: a failing incumbent never becomes a control (the control is RRF then). `promote share --share-bp 10000` ends the experiment; rollback returns to `previous`.
- `api/serving.py` builds one `LTRReranker` per arm (both write to the shared feature logger; an RRF arm is a reranker without that profile's model) and a wrapper `Reranker`. `rerank` picks the arm from `assignment_bucket(experiment_id, ctx.query_id)`; `finalize` recomputes the same pure function, so no per-query state is held and the same arm receives it. Profiles without an experiment use the base reranker. Closing the wrapper closes both.
- Query ids are generated by the server. `X-RoboSearch-Variant` is validated and echoed but **never** changes the assignment. The `ProfileVersionSelector` hook is removed.
- `SearchResponse.model_version` (L4, new) is the `model_version` of the reranked candidates of that query (all equal, else a reranker contract error; null for RRF or no candidates). The API body, the `QueryLogRecord`, the `FeatureLog` rows and the `ImpressionRecord` carry that per-query value; this replaces the static per-profile value (closes B-29). The body also reports `experiment {experiment_id, arm}` or null.
- `/v1/health` reports per profile the served version, the pointer status and, for an experiment, id, both versions and the share.

### D-12. Privacy and safety

- The server binds to `127.0.0.1` (unchanged). On any other bind address the feedback sink is off unless the user asks for it explicitly.
- No authentication exists. Write routes (`/v1/feedback`, `/v1/export`) require `Content-Type: application/json`, a loopback `Host` (against DNS rebinding) and, when an `Origin` header is present, the server's own origin (against cross-site posts). CORS stays off by default.
- Limits: the existing 8 MB body cap, 100 events per request, id patterns, bounded `watched_sec`, 1,000 events per query, bounded impression index.
- No user id, IP address or user agent is stored. Query text is already in the search log: it stays under `data/logs`, is never sent to the `api` tier, and deleting logs needs the user's approval.
- Pointer, lineage, ledger, reports, log records and error messages hold no absolute path and no secret (invariant 14).
- Feedback is untrusted input: any local process can post it. The control against a poisoned model is the gate on ground-truth fresh data and the judge, not the log.
- No HTTP route promotes, demotes, shares or rolls back.

### D-13. Automatic demotion of a served model

**1. Scope.** Every model that receives traffic for the profile: the pointer's served version and an experiment's control, on any profile, including a promoted fallback profile.

**2. Trigger.** Only a complete counted look of `promote run` on a registered fresh set (D-8, D-9). Nothing else demotes: no rejected run, replay or negative control, no `eval run`, `eval latency` or re-derivation of a stored report, no server start, no feedback or A/B metric. There is no flag that suppresses a demotion and no dry run. A run is counted for one profile and demotes only that profile.

**3. Served verdict.** The ADR-0012 D-2 table for the served model and its masked twin against RRF on this set, with the thresholds of condition P applied to RRF, that model and its twin. It does not depend on the candidate or on `ship.yaml`.

| Outcome | Meaning | Effect |
| :--- | :--- | :--- |
| PASS | `T1_strict`, `T2_no_harm`, no relearning | keep |
| FAIL or CONDITIONAL | complete evidence, not PASS | **demote to RRF** |
| `not_evaluable` | fewer than 50 Tier 1 queries with NDCG@10; fewer than 30 evaluable Tier 2 queries; empty-pool share above 0.15; **incomplete Tier 2** (top-10 coverage below 0.95 for RRF, the model or its twin); masked twin missing or unverifiable where the ablation mask is non-empty (this is never turned into CONDITIONAL); an undefined delta | **no pointer change; the model is `unverified`** |
| none (incomplete look, rejected run) | no report or no look | **no pointer change; reported** |

`not_evaluable` is checked first and wins over any metric that looks like a failure (as in ADR-0009 and ADR-0012). Neither of the last two rows counts as a pass or a fail: the profile keeps serving what it served, and this is stated in the report (or the ledger for a run without one), in the command output with exit code 4, in `/v1/health` and in the startup log until a later complete evaluation gives a verdict. N5, the section 1.3 targets and latency are reported but are not part of the served verdict.

**4. Pointer action**, one atomic write at most per run:

| A served model is | Candidate decision | Action |
| :--- | :--- | :--- |
| any outcome | `promote` | `promotion`. A failing served model is replaced, not sent to RRF: it is listed in `demotions` with role `replaced`; if an experiment is requested, a failing model cannot be its control |
| FAIL or CONDITIONAL | `refuse` or `not_evaluable` | `demotion`: each failing arm gets version null (RRF) and a `demotions` entry (`served` or `control`) |
| PASS, `not_evaluable`, or no served model | `refuse` or `not_evaluable` | none |

- A demotion goes to RRF only, never to `previous` or another version. It starts no retraining and no promotion. The candidate of the same run stays refused if it failed N1 to N4 against the failing incumbent.
- With an experiment the arms are judged separately. The share is kept and the experiment id is recomputed from the new versions (so assignments change); if both arms are RRF the experiment is removed. A passing arm keeps its model and evidence (`control_evidence` for the control).
- The written pointer sets `previous` to the state before the run.

**5. Record.** (a) The pointer: `action: demotion`, the `demotions` entries, `previous`. (b) The ledger: a demotion entry (run id, set, look number, role, model hash, verdict, reasons, report hash, pointer hashes before and after), the verdict of record and the closed set. (c) MLflow tags on the run of the demoted or replaced model: `robosearch.stage=demoted`, `robosearch.demoted_eval_set_id`, `robosearch.demoted_report_sha256`, `robosearch.demoted_verdict`. The run is found by `robosearch.model_sha256`, else by profile, `dataset_fingerprint` and an empty leakage mask; `not_found`, `ambiguous` or a failed write is reported and does not undo the pointer. (d) The command prints the demotion, says that a restart is needed, and exits 3.

**6. Order and crashes.** Report, then pointer (commit point), then MLflow tags, then `look_end`. A crash before the pointer write leaves serving unchanged and the look incomplete; resuming it derives the same decision from the stored judgments and applies it. A crash after the pointer write: every `promote` command first finds a `look_start` or `look_resume` without `look_end` whose run id the pointer references and appends the missing entries from the hash-verified report; if that is impossible it stops (`rollback --to-rrf` excepted).

**7. Reversal.** `promote rollback --profile p` restores `previous`. If that contains a model whose latest verdict of record is FAIL or CONDITIONAL, it needs `--restore-demoted`; this is the user's decision (subagents never pass it). The pointer then carries `override` and the restored evidence (which qualifies a fallback profile as before), the ledger records it, the model is tagged `robosearch.stage=restored`, and health and the startup log show that a model that failed on fresh data is being served. `rollback --to-rrf` returns to RRF. The restored model is judged again only by a look on another fresh set (this one is closed) and is demoted again if it fails there.

**8. Loops and the look budget.** A demotion needs a counted look and consumes no further one. The closed set, the verdict of record, the read-only replay and the one-incomplete-look rule of D-9 mean that the same evidence can demote at most once; replays, resumes, negative controls and rejected runs never add a look. A second demotion of the same model requires new fresh data and an explicit restore in between.

**9. `ship.yaml`.** No program ever edits it, and a demotion leaves its lists and verdicts as they are: it remains the G3 record and says which profiles may serve a bootstrap model. For serving, the pointer's demotion overrides it (amends ADR-0012 D-1 and D-8). Health shows both. Moving a demoted profile to `rrf_fallback_profiles` is a manual, user-approved edit with an ADR addendum.

### D-14. Health, startup log and exit codes

- `/v1/health` reports per profile (all read through the resolver in `ltr/`, which `api/serving.py` calls): what is loaded and its skip code (D-7, including `demoted`); `pointer` (`ok | absent | invalid`) and `restart_required` (the pointer on disk differs from the loaded one), so a demotion made while the server runs is visible before the restart; `demotion` (null, or role, version, verdict, set, run id from the pointer on disk); `override`; `fresh_status` for a loaded model (`pass | restored_failed | unverified`) with `unverified_reason` (`never_evaluated | not_evaluable | incomplete | ledger_unreadable`), taken from the most recent counted look that included that model; and `last_gate` (null, or run id, set, state `complete | incomplete | rejected`, served verdicts, candidate decision, reasons). Pointer, demotion, ledger summaries and `restart_required` are read at request time; nothing read there changes what is served.
- `robosearch serve` logs a warning for every demoted profile, restored failed model and unverified loaded model. `ShipStatus.summary()` names demoted profiles next to the ship lists. `robosearch promote status` prints the same per profile.
- `promote run` exit codes: 3 a served model was demoted to RRF; 4 the run was rejected or incomplete, or a served model ended `not_evaluable`; 0 otherwise (including `promote` and `refuse`); usage errors keep the CLI's usual codes.

## Consequences

- Serving changes: after this lands, shipped profiles serve RRF until `promote init` has run. On 2026-11-29 the latest full and masked exports of the two shipped profiles have the hashes of the evidence run, so the bootstrap keeps the models served today.
- `robosearch train` stops affecting serving. ADR-0012 D-8.1 is amended as in D-7, and D-1 and D-8 as in D-13.9; its D-2 to D-5 are unchanged. Its "CONDITIONAL passes if the user names the profile" stays a G3 rule only.
- Any counted gate run can change what is served, also one started only to try a candidate.
- **A demotion does not require evidence of harm.** FAIL includes "not `T1_strict`": a served model whose Tier 1 gain over RRF is merely not significant on the new set (on either metric) is demoted. Narrow Phase 3 case: anomaly Tier 1 MRR lower bound +0.0455 on 123 queries. The minimum of 50 queries bounds this risk but does not remove it; a gate set at least as large as the Phase 3 test sets (anomaly 163, mining 199 queries with NDCG@10) is recommended.
- A shipped profile can end on RRF although the candidate of the same run is PASS against RRF (it failed N1 to N4 against the failing incumbent). G4 can pass in that state; promoting a candidate then needs another fresh set.
- A running server keeps a demoted model until it is restarted.
- Promotion needs a fresh corpus, new Tier 2 queries and judge time (P4-10); the orchestrator estimates it and asks the user when CLAUDE.md section 11 requires it.
- Power is limited: N1 needs a clear Tier 1 gain, and the Tier 2 conditions detect only large harm. Three looks at one set are not corrected for multiplicity.
- Code forced on owners: architect (`schemas/feedback.py`, `errors.py`, `__init__.py`; settings paths `feedback_logs_dir`, `candidate_models_dir`, `gate_reports_dir`; `Reranker` docstring in `search/ranker.py`; fixtures; D-13 and D-14 add no L1 change); dev-search (`SearchResponse.model_version`); dev-ltr (feedback log, candidate export and lineage, pointer, resolver and status summary, bootstrap, gate, demotion, rollback, share, ledger, gate-set support in the harness, resolver use in the evaluation and latency harnesses, `configs/ltr/promotion.yaml`, ADR-0008 items); dev-api (route, impressions, wiring, resolver use, A/B, health and skip codes, startup log, request guards, CLI and exit codes).
- CLAUDE.md sections 3.2 (step 6), 4.6 and 7 and the PLAN files are not edited here.

## Measurements / evidence

No Phase 4 measurement exists; the thresholds above were chosen before any Phase 4 result. Facts used:

| Option | Metric | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| Bootstrap precondition | model sha256 (first 12 hex) of the latest export vs `inputs.models` of `p3-eval-cf330fdf543c` | anomaly `9db6068efd7c` both; mining `f1568b7b5998` both | read-only inline python over `data/models/*/*/manifest.json` and the report | 2026-11-29 |
| Bootstrap precondition, masked twin | `model_sha256` of the latest masked export vs `masked_sha256` of the same report | anomaly `bd7ae9993a92` both; mining `84fb5378a110` both | read-only inline python over `data/models-masked/*/*/manifest.json` and the report | 2026-11-29 |
| Context for thresholds (model vs RRF, bench-medium) | Tier 2 delta CI half-widths | about 0.05 (NDCG@10), 0.10 (MRR) | ADR-0012 D-2 | 2026-11-29 |
| Context for demotion risk (bench-medium) | anomaly Tier 1 MRR delta [95 % CI], queries | +0.1254 [+0.0455, +0.1976], 123 | ADR-0012 evidence table | 2026-11-29 |

## Follow-ups

- [ ] Architect: the L1 contract of D-1, settings paths, fixtures and schema tests (P4-01, second step; not done with this ADR).
- [ ] P4-02a, P4-02b, P4-06, P4-07 as above; P4-10 builds and registers the first gate set.
- [ ] Orchestrator: align the P4-06 row of `docs/plans/tasks-phase-4.md` with D-8 and D-13 ("fixed evaluation set" is now a registered fresh set; demotion belongs to its acceptance) and the G4 row with D-10; set ADR-0008 and ADR-0013 to accepted in the registry line of PLAN.md.
- [ ] After the first promotion or demotion: one latency run with what is then served, reported.

## Related

- Tasks: P4-00 to P4-11, G4
- Spec sections: CLAUDE.md 2.2, 3.1, 3.2 (step 6), 4.5, 4.6, 7 (Phase 4), 8, 10.8, 11
- Decisions and backlog: PLAN D-035 to D-038; B-29, B-32
- Other ADRs: 0001, 0008, 0009 (metrics), 0010 (log contract), 0011 (judge), 0012 (rev1 rule, D-1, D-6, D-8)

## Decided by the user (2026-11-29, PLAN D-038)

1. **Meaning of G4.** The retrained candidate of each shipped profile (`sensor_anomaly_debug`, `training_data_mining`) must be PASS(rev1) against RRF on fresh data. Beating the incumbent is not required for G4. Absolute targets are reported, not gating. (D-10)
2. **Promotion.** A significant Tier 1 NDCG@10 gain over the incumbent (mean > 0 and CI lower bound > 0) plus the pre-registered non-regression conditions; no number is loosened. (D-8)
3. **A shipped model that is not PASS on fresh data** is demoted to RRF **automatically**. The user chose this over the architect's recommendation to report and let the user decide. (D-13)

**Resolved by the architect while applying these answers** (each is the stricter or narrower reading; the user may overrule):

- The former `--accept-conditional` path (promotion, qualifying evidence, G4) is removed: answer 1 asks for PASS, and under answer 3 a served CONDITIONAL model is not PASS.
- "Shipped model" is read as every model receiving traffic, including a promoted fallback profile and an experiment control.
- `not_evaluable`, incomplete and rejected runs change nothing and are reported as `unverified` (D-13.3).
- A run that finds a served model failing closes its set, and N1 to N4 are still applied against that model (D-8, D-9).
- A demotion takes effect at the next server start (D-7).

## Addendum 2026-11-29: D-12 write-route guard on a non-loopback bind (orchestrator decision, pending the user)

- The loopback `Host` check of D-12 **stays strict** when `robosearch serve --allow-remote --feedback` listens on a non-loopback address. `--feedback` only switches the sink on for remote connections (their searches record impressions); it relaxes no write-route guard. A client whose `Host` header names the non-loopback address, which includes a browser pointed at it, gets 403 on `/v1/feedback`; its impressions then have no events and never enter training (ADR-0008 D-3).
- The check is **not access control**. `check_write_request` (`api/guards.py`) looks at request headers only, so a non-browser client that can reach the port and sends a loopback `Host` passes it, and with `--feedback` its events are accepted. In that mode the feedback log must be treated as writable by anyone who can reach the port; the control against a poisoned model remains the gate (D-12). Established by reading `api/guards.py` and `api/state.py`, not by a probe.
- Without `--feedback`, remote connections get no sink (403 if the header guards fail, otherwise 503).
- The user has not decided this. Relaxing the check, or adding a client-address check, needs a user decision (backlog B-38).
