# Phase 7: embodied reasoning with Gemini Robotics ER 2

Phase 7 adds Gemini Robotics ER 2 ("ER") to RoboSearch. ER is a hosted Google model that reads images and video and answers with points, boxes, times and judgements. RoboSearch uses it in two ways: to **measure** ER against the physics ground truth that the simulator gives for every episode, and then to use it only where that ground truth does not exist or a judgement is needed. ER never replaces the simulator's exact answers, and it is never on the search serving path.

This page is the user guide: what Phase 7 is, what state it is in, how the safety rules work, and the commands for each workstream. The normative design is [spec §4.8](spec/phase7-embodied-reasoning.md) and [ADR-0023](decisions/0023-embodied-reasoning-er2.md), which wins where this page is less precise.

**Status (2026-12-23): code complete; the paid runs through the E2 plan stage (E5c) are done and analysed; the 100-pair agent experiment (E5b) is approved but deferred and has not run; gate G7 is not passed.** ER is measured only on simulator renderings. Nothing has been measured on real footage, and the visual quality of ER captions is unmeasured. The detailed report (in Japanese, with the source file of every number) is [reports/phase7-report.ja.md](reports/phase7-report.ja.md). Numbers on this page that are not marked as estimates come from that report or from the files it cites.

## What Phase 7 is

Every RoboSearch episode has ground truth the simulator knows exactly: per-pixel geom ids, depth, object poses, contacts, timed physics events and the outcome. ER does not, and it is strong at judging video. Phase 7 therefore works in this order:

1. **ER-Sim-Bench** scores ER on questions that the ground truth answers exactly: pointing, boxes, counts, contact points, trajectories, success, moments and progress, split by stratum (scenario, shape, material, controller style, robot, lighting, camera, distractor count, outcome).
2. A **trust policy** (`configs/pipeline/er/trust_policy.yaml`) decides, per capability and stratum, what ER output may be used for. The user accepted it on 2026-12-21 (D-086). Over its 412 cells, 400 are `audit_only`, 9 are `soft_boost`, 3 are `pseudo_label` and 0 are `hard_filter`; only `point_named` and `point_all` get grants (spec §4.8.8). The policy is valid only for the measured partition.
3. The calibrated ER is then used where ground truth is missing: a vision-only relevance judge, a second opinion on physics annotations and an image or video query.

Principles that shape every command (spec §4.8.3):

- ER answers only what ground truth cannot answer for free, or what needs judgement.
- No ER output becomes a filter, a label or index text before it has been measured.
- ER is never called by `/v1/search`, `/v1/search/example` or `/v1/similar`, and it never produces a ranking feature.
- Every ER output that is used downstream is stored in the lake or a label partition with its provenance. Rebuilding an index or a report never calls the API.
- Phase 7 changes no document schema, no `FEATURE_SPEC`, no served model and no existing corpus or index.

### Workstreams

| Workstream | What it does | Status |
| :--- | :--- | :--- |
| A, ER-Sim-Bench | Scores ER on 200 stratified episodes of `bench-diverse`, with ablations and a local baseline | base run done and analysed (2026-12-20); ablations, repeats and batch not run; local baseline done |
| B, Tier 2 judge | Grades query and candidate pairs from frames only (`er-v`) or frames plus facts (`er-vf`) | overlap study (500 pairs) and `visual-v1` pilot (450 pairs) done; the go criterion was not met and the other 4,050 pairs (about $65, estimate at the pilot rate) were not run |
| C1, annotation audit | Asks ER for the outcome and failure moment of suspect episodes and lists disagreements with the physics labels | done (259 episodes) and analysed |
| D1, media query | Parses an uploaded image or MP4 into a search plan, then searches with local SigLIP2 | evaluated on 60 single frames (D3); no MP4 measurement; ER answered `unknown` for outcome in 60 of 60 |
| C2, ER captions (workstream K in the code) | Overlays accepted ER captions onto a new index name | pilot K2a and full run K2b done; overlay index `bench-diverse-er` built; comparison with the base index INCONCLUSIVE |
| E1, agent experiment | ER drives simulated attempts, with and without RoboSearch tools | pilot E5a (6 pairs) done; the 100-pair experiment E5b is approved but deferred by the user (D-101), not run |
| E2, ER-planned corpus `bench-erplan` | ER proposes positions, which become a planned scripted corpus | plan stage E5c done on 2026-12-23 (286 accepted plans); corpus `bench-erplan` not built |

"Approved in principle" (D-080) meant the development rows may run. Each paid run of a conditional workstream still needs its own dry run and its own approval (see [Safety model](#safety-model)). Results are in [Current state and limits](#current-state-and-limits) and in [the report](reports/phase7-report.ja.md).

## Model facts used by the design

From the official Gemini Robotics ER documentation, read on 2026-12-18 (spec §4.8.1). The model is in preview and subject to change.

- Model id: `gemini-robotics-er-2-preview` (`src/robosearch/schemas/er.py`). Only the standard endpoint is used.
- Input limit 131,072 tokens; output limit 65,536 tokens. Text, image, video and audio in; text out.
- Thinking is set explicitly on every request (`thinking_level`, default `low` in the configs). Thought tokens are billed as output.
- Retention is turned off on every request (`store=false`).
- Published accuracy is not good enough to replace physics labels. RoboSearch measures ER on its own corpus instead of relying on it.

## Safety model

Phase 7 can spend money. These rules are enforced in code (`src/robosearch/settings.py`, `src/robosearch/cli_er.py`, `src/robosearch/providers/api_guard.py`), not only by convention.

1. **The API tier is off by default.** `allow_api` defaults to `False` (`settings.py`). A paid command needs `--allow-api` or `ROBOSEARCH_ALLOW_API=1`. The flag applies to that one command only. Without it, a paid command refuses with exit code 5 and sends nothing.
2. **A task row must exist and be enabled.** `configs/providers.yaml` has one row per ER task. A paid run needs the row with `tier: api`, a `model` and a `budget_usd`. All the ER rows, `er_agent` included, are configured now. A task row that is removed or disabled refuses its runs (exit 5), which works as a kill switch.
3. **Only the user fills the price file.** The file header of `configs/api_prices.yaml` says the repository never guesses a vendor price. The user has entered `gemini_api/gemini-robotics-er-2-preview`: input 2.00 and output 10.00 USD per 1M tokens, `batch_factor` 0.5. The file comment says the prices are 1.00 and 5.00 until 2026-12-31 and that the higher figures are the safe side. With no entry for a model, `er dry-run` exits 3 and no paid call is made. The guard charges the larger of the provider-reported cost and the price-times-tokens estimate.
4. **Dry run first.** Every paid mode prints its estimate (calls, tokens, USD) before anything is sent. Each run has a `--max-usd` stop, which defaults to 1.25 times the estimate. The agent experiment also has `--max-total-calls`.
5. **Approval above $1 or 1,000 calls.** A paid run whose estimate is above $1 or above 1,000 calls is refused (exit 4) unless `--confirm-estimate` equals the printed estimate. That flag records the user's approval. The orchestrator passes it only after asking you.
6. **Budgets.** The global cap `ROBOSEARCH_API_BUDGET_USD` defaults to `5.0` (`settings.py`). The cap applies to a cumulative, append-only ledger at `data/.cache/api_ledger.jsonl`, which also holds reservations. The guard fails closed if the ledger cannot be written. Each ER task also has its own `budget_usd` in `configs/providers.yaml`: `er_bench` 45, `er_judge` 75, `er_annotate` 55, `media_query` 5 and `er_agent` 40 in `configs/providers.yaml` at the time of writing. The user's cumulative ceiling for Phase 7 is $150 (D-093), and the ledger usage total was $116.9368 on 2026-12-23 (D-101). Use one data directory for all API runs, because a different data directory starts a fresh ledger.
7. **Cache.** Responses are cached on disk under `data/.cache/api/`, keyed by the request. A re-run of the same request costs nothing.
8. **Data sent.** Only rendered frames or clips, physics facts and the scenario vocabulary leave the machine. Raw Zarr data never does. Google Search grounding is off. Paid tier only (open question Q-15 in the project plan).
9. **Keys.** The key is `GEMINI_API_KEY` in the gitignored `.env` file. The code also accepts `GOOGLE_API_KEY` as an alias (`settings.py`). The key is read only through `Settings`, and it never appears in logs, configs, the ledger, the cache or error text. `uv run robosearch doctor` shows whether the key is present, never its value.
10. **Outputs keep their provenance.** Each stored ER answer records the provider, the model id, the prompt version, the options hash and the request hash. Outputs from different model ids, prompt versions or options are never mixed in one partition.
11. **Subagents never use the API tier.** This is a project rule for the development agents. You run paid commands yourself, after the approval steps above.

Exit codes of the `robosearch er` commands (from the `cli_er.py` module docstring):

| Exit | Meaning |
| ---: | :--- |
| 0 | ok |
| 1 | error (one `error:` line on stderr) |
| 2 | usage error, for example a bad option or an unknown ablation |
| 3 | no price entry for the ER model; nothing was sent |
| 4 | estimate above $1 or 1,000 calls and `--confirm-estimate` does not equal it; nothing was sent |
| 5 | refused by policy: API tier not allowed, the task row is not enabled, or a batch reservation is not released; nothing was sent |
| 6 | incomplete but resumable: stopped at `--max-usd`, a batch job is still running, or a pre-registered stop fired; run the same command again |

## Try everything without a network

Every workstream has a `--mock` mode. It uses the ER mock (`src/robosearch/providers/mock_er.py`) with the ground-truth oracle, so it needs no key, no ledger entry, no price and no network. The mock answers from the simulator's ground truth, so its numbers only prove that the plumbing works. They are not ER results.

```bash
uv sync --extra ml-local        # the default install; no API package is needed
uv run robosearch doctor        # environment report; shows whether a key is present, never its value
```

The mock commands below need the corpus lake. Build it first with the [Phase 6 guide](phase6-scenarios.md#build-the-corpora) (`bench-diverse`), or use `bench-diverse-tiny` for a smoke run. Run lake-writing commands under the heavy-job lock (`CLAUDE.md` §10.6):

```bash
uv run python scripts/heavy_lock.py -- uv run robosearch er bench run --index-name bench-diverse --mock
```

The rest of this page lists the commands per workstream. Commands marked `--allow-api` are paid. Do not run them without the dry run and the approval described under [Safety model](#safety-model).

## Workstream A: ER-Sim-Bench

ER-Sim-Bench draws a stratified sample of 200 rendered episodes from `bench-diverse` (seed in `configs/pipeline/er/bench.yaml`). For each episode it asks a fixed list of questions, on three keyframes (first stored frame, first frame at or after the first contact, and the last frame), and one comparability clip. Frame times come from the stored `frame_timestamps_sec`, never from `k / fps`. Each answer is scored against the ground truth. The spec's planning figure is about 2,360 calls for the 200 episodes (estimate).

### Dry run

```bash
uv run robosearch er dry-run --task bench --index-name bench-diverse
uv run robosearch er dry-run --task bench --index-name bench-diverse --pilot
uv run robosearch er dry-run --task bench --index-name bench-diverse --ablation local_baseline
uv run robosearch er dry-run --task bench --index-name bench-diverse --json
```

`--pilot` is the 8-episode pilot. `--ablation` takes one of the ablation names of `bench.yaml`: `repeatability`, `thinking_high`, `resolution_640`, `code_execution`, `two_view` or `local_baseline`. `local_baseline` runs the local Qwen2-VL-2B baseline (`er_baseline` row, no API, no price). It loads model weights, so run it under the heavy-job lock. `--task` accepts only `bench` here; the judge and audit dry runs are `--dry-run` options of their own run commands.

### Run (mock and paid)

```bash
# mock: the ground-truth oracle, no key, no ledger
uv run robosearch er bench run --index-name bench-diverse --mock
uv run robosearch er bench run --index-name bench-diverse --mock --mock-blind   # hash-seeded answers, no oracle

# paid: only after the dry run and the approval; the flags are placeholders
uv run robosearch er bench run --index-name bench-diverse --pilot --allow-api --max-usd <x> --confirm-estimate <printed estimate>
uv run robosearch er bench run --index-name bench-diverse --batch --allow-api --confirm-estimate <printed estimate>
```

`--batch` submits a Gemini batch job (half price, up to 48 hours). Check it with `robosearch er batch status`. A run is resumable: items that are already recorded are never asked again. `--retry-failed` asks failed items again.

### Report

```bash
uv run robosearch er bench report --partition <partition_id>
uv run robosearch er bench report --partition <partition_id> --index-name bench-diverse --json
```

The report is built offline from the lake records. It writes `report.json` and `report.md` (the `--write` option is on by default). It regenerates without the API. The spec requires an identical digest on a re-run; for the base run, an offline rescore from the lake records reproduced the digest `b150bc29…` (`docs/benchmarks.md`, Phase 7 section).

## Workstream B: Tier 2 judge

The judge grades query and candidate pairs on a 0 to 4 scale. `er-v` sees only the query and six labelled keyframes of the candidate. `er-vf` also sees the factual rendering. Results go to a new label partition and never change a closed gate set.

```bash
uv run robosearch er judge run --variant er-v --queries visual-v1 --dry-run
uv run robosearch er judge run --variant er-v --queries visual-v1 --mock
uv run robosearch er judge run --variant er-vf --queries visual-v1 --sample 300 --mock
uv run robosearch er judge report --partition <name>
```

The query sets live under `data/reports/p7/queries/<name>/queries.jsonl`. `visual-v1` is the 150-query set of the spec; its files exist under that directory (`queries.jsonl`, `pools.jsonl`, `manifest.json`, `README.md`). `--pairs` takes `overlap` or `visual-v1`, and `--overlap-view` (default `v3`) names the 7B Tier 2 view used by `overlap`. A paid judge run takes `--allow-api`, `--max-usd` and `--confirm-estimate` like the others, and `--batch` is available.

## Workstream C1: annotation audit

The audit asks ER for the combined temporal answer (outcome, completion frame and failure frame) on at most 300 rendered episodes in suspect strata. A disagreement with the physics labels is listed and classified. The audit never changes a label.

```bash
uv run robosearch er audit run --index-name bench-diverse --dry-run
uv run robosearch er audit run --index-name bench-diverse --mock
uv run robosearch er audit report --partition <partition_id> --index-name bench-diverse
```

Paid audit runs take the same `--allow-api`, `--max-usd` and `--confirm-estimate` options, and `--batch` is available. The spec's planning figure is about 300 calls and about $6.3 standard (estimate, 2027 prices).

## Workstream D1: media query (image or video search)

A media query searches with an image or an MP4 clip instead of text. ER, when allowed, parses the media into a closed set of fields (robot, task type, shape, material, outcome and similar). Local SigLIP2 embeds the frames for the video search legs. A deterministic mapping turns the parse into a search plan. A field becomes a hard filter only where the trust policy allows it, otherwise a soft boost. Unknown values are dropped.

```bash
# without the API tier: the safe plan (SigLIP2 legs plus any text), no ER call
uv run robosearch search --media ./clip.mp4 --index-name bench-diverse

# with ER parsing: paid, needs the approval steps
uv run robosearch search "stacking failure" --media ./clip.mp4 --index-name bench-diverse --allow-api --json
```

Other options: `--camera third|wrist|both` (the camera legs), `--usecase NAME` and `--top-k`. Any failure (API not allowed, parse invalid, budget) falls back to the safe plan, and the debug output shows `parse: unavailable`.

The same search is served at `POST /v1/search/media` (multipart: one image up to 10 MB or one MP4 up to 20 MB and 30 seconds, plus optional `text`, `usecase` and `top_k`; spec §4.8.11). The multipart fields are exactly one of `image` (JPEG, PNG, WebP) or `video` (MP4), plus optional `text`, `usecase`, `profile`, `top_k` and `camera` (`third`, `wrist` or `both`); without ER (API tier not allowed, no price or budget, a failed parse) the route answers with the safe plan, never an error, and it stores and logs nothing about the upload (`Cache-Control: no-store`). The API server binds to `127.0.0.1` by default (`uv run uvicorn robosearch.api.app:app --host 127.0.0.1 --port 8000`).

Privacy: people in uploaded media need notice and consent under the Gemini API terms, and with the API tier the frames are sent to Google. The `search --media` help text says that nothing is stored. The spec says responses are cached by the media's sha256. See [Not yet documented](#not-yet-documented).

## Workstream C2: ER captions (conditional)

The caption overlay appends accepted ER captions to the template captions of rendered `event_phase` segments, and writes a **new** index name. The lake annotation files and the `bench-diverse` index stay unchanged. Captions are gated by the caption rules of ADR-0004 (post-checks R1 to R9 and Q1 to Q5). Rebuilding the overlay from the lake never calls the API.

```bash
uv run robosearch er caption dry-run --index-name bench-diverse --pilot
uv run robosearch er caption run --index-name bench-diverse --pilot --mock
uv run robosearch er caption report --partition <partition_id> --index-name bench-diverse --pilot
```

The pilot is 60 segments (A-23). If more than 50 % of the sent pilot items are rejected, the run stops with exit 6, and the full caption run is not requested. Building the overlay index:

```bash
uv run python scripts/heavy_lock.py -- uv run robosearch index --run-id bench-diverse --backend local --caption-overlay er:<partition_id> --index-name bench-diverse-er
```

The overlay loads the local text embedder, so it runs under the heavy-job lock. Evaluation on `visual-v1` with ER labels is circular (the same model family writes and judges), so the spec requires a cross-check with a local judge. The pinned local 7B judge weights are absent from the cache, so the user chose the local Qwen2.5-Coder-7B text judge for the K2 comparison (D-097). That judge sees physics facts and template captions, never ER captions or frames. Pilot K2a rejected 9 of 60 captions (15.0 %, ceiling 50 %). Full run K2b checked 2,823 captions, accepted 2,308 and rejected 515 (18.2 %). The overlay index `bench-diverse-er` is built (no API call). The comparison is INCONCLUSIVE (see [Current state and limits](#current-state-and-limits)).

## Workstream E1: agent experiment (conditional, simulation only)

The experiment compares a simulated ER agent with and without RoboSearch tools (`search_past_cases`, `similar_to_current`, `outcome_stats`, `get_episode_facts`, plus the attempt tool `run_attempt`). The agent may run up to three attempts and up to 12 turns per task, with at most 6 tool calls. The outcome is the physics ground truth, which the agent never sees. The prompt set is `er-agent-v1` and its wording is frozen, so review it before any paid run.

```bash
uv run robosearch er agent prompts                      # print the prompt set and its sha256 (reads files only)
uv run robosearch er agent dry-run --pilot              # estimate of the 6-pair pilot
uv run robosearch er agent run --pilot --mock           # the whole harness on the ER mock, fake simulator, no key
uv run python scripts/heavy_lock.py -- uv run robosearch er agent run --pilot --mock --real-sim   # real attempt workers (renders)
uv run robosearch er agent status --run-id v1-mock
uv run robosearch er agent report --run-id v1-mock
```

The default run id of `--mock` is `v1-mock`, and `status` and `report` read the run directory without touching the network. `er agent report` only prints the report (text, or `--json`) and its digest from the run directory; it writes no file. A paid run needs `--allow-api`, the `er_agent` row (configured now), `--confirm-estimate` and a price. Only the 6-pair pilot has run; the 100-pair experiment is deferred and needs the user's go and a fresh dry run (D-101). The loop process never imports the renderer. The local index takes an exclusive writer lock, so stop the API server during an agent run.

## Workstream E2: ER-planned corpus `bench-erplan` (conditional)

The plan stage asks ER for the xy positions of each slot from the t = 0 frame of Pass 0, lifts them to 3D, checks them for reachability and writes plan records. Pass 1 then runs an `er_planned` controller that reads the plan as data. `sim/` never calls a provider.

```bash
uv run robosearch er plan dry-run                       # estimate; the model id comes from the er_agent row or ER_MODEL_ID
uv run python scripts/heavy_lock.py -- uv run robosearch er plan run --mock --run-id bench-erplan-mock
uv run robosearch er plan report --mock                 # the accepted and rejected plans per scenario
```

The paid plan stage also needs `configs/pipeline/er/trust_policy.yaml` (version 1 or higher); the file exists since the policy was accepted on 2026-12-21. The corpus is built in stages, in this order (from the `cli_er.py` docstring):

1. `er plan run` (Pass 0 and the plan stage). Pin the plan partition before Pass 0.
2. `uv run python scripts/heavy_lock.py -- uv run robosearch corpus build bench-erplan --stage pass1`
3. The same command with `--stage pass2`.
4. `uv run robosearch annotate --run-id bench-erplan`
5. `uv run robosearch index --run-id bench-erplan --backend local --index-name bench-erplan`

A plain `corpus build bench-erplan` without `--stage` is refused, because Pass 1 would otherwise see only the slots with an accepted plan. The plan stage ran on 2026-12-23: 400 slots visited, 800 calls (all ok), 286 plans accepted and 114 rejected, $4.2565 (ledger). The dry-run estimate was $4.3200. Steps 2 to 5 have not run, so `bench-erplan` is not built and nobody has measured whether the accepted plans succeed in the simulator.

## Batch jobs and reservations

Batch jobs cost half the standard price and may take up to 48 hours. They are created with `--batch` on the bench, judge, audit and caption runs. Their reservations stay open while the job runs.

```bash
uv run robosearch er batch status                       # reads the ledger and run manifests; no network without --allow-api
uv run robosearch er batch collect --job <job_id>
uv run robosearch er batch release --rid <rid>          # refused while a job is live or succeeded
```

`er batch release --force` needs `--confirm-no-billable-job <rid>`. Use it only when you have confirmed that no billable job is running.

## Where outputs land

| Output | Location |
| :--- | :--- |
| ER answers (every workstream) | lake records `episodes/<episode_id>/er/<partition_id>.json` under the lake root (default `data/lake/`) |
| Plan records | `episodes/<episode_id>/er/<partition>.plan.json` |
| Partition id | `<model-slug>__<prompt_version>__<hash8>`, for example `...__er-agent-v1__<hash8>` or `...__er-plan-v1__<hash8>`; a new id starts a new partition |
| Bench run directory | `data/runs/er-bench-<run id>/` |
| Bench report | `data/reports/p7/er-bench/<partition_id>/report.json` and `report.md` |
| Audit report | `data/reports/p7/er-audit/<partition>/` |
| Judge label partitions and qrels views | `data/labels/tier2/` and `data/labels/tier2/qrels/<view>/` |
| Query sets | `data/reports/p7/queries/<name>/queries.jsonl` |
| Caption run scope | `data/runs/er-captions-<run id>/scope.jsonl` |
| Agent run directory | `data/runs/er-agent-<run id>/` |
| Plan run directory | `data/runs/er-plan-<run id>/` |
| Plan report | `data/reports/p7/er-plan/<partition>/report.json` (with `--write`) |
| API ledger | `data/.cache/api_ledger.jsonl` |
| API response cache | `data/.cache/api/` |

Operational files under `data/runs/` and the ledger are local only. They never contain absolute paths or secrets. Reports regenerate offline from the lake records. Rebuilding an index never calls the API.

## Current state and limits

Gate G7 is not passed. On 2026-12-23 the Phase 7 board had 66 of 72 rows done; the agent-experiment row (`P7-E5`) was in progress, and `P7-E6`, `P7-EV`, `P7-DOC`, `P7-RPT` and the gate were open. The ledger usage total is $116.9368 of the $150 ceiling.

What the paid runs measured (full tables and sources: [reports/phase7-report.ja.md](reports/phase7-report.ja.md), `docs/benchmarks.md`):

- **ER-Sim-Bench (base run only).** `point_named` hit rate 0.895 [0.845, 0.930]. For success, progress and failure time ER is no better than a constant guess or worse. It never answers `collision`. No ablation, repeat or batch has run, so run-to-run variance is unmeasured.
- **Trust policy.** Accepted 2026-12-21 (D-086). Only `point_named` and `point_all` get grants, and the policy is pinned to one partition. Everything else is `audit_only`.
- **Annotation audit.** 13 of the 192 listed episodes are confirmed annotation defects (0.068 [0.040, 0.112]); most disagreements are label policy or ER errors, not detector defects.
- **Tier 2 judge.** `er-v` agrees with the local 7B judge no better than an independent rater (QWK -0.065 [-0.171, 0.049], 500 pairs). On the `visual-v1` pilot (450 pairs) the gate AUC is 0.586 [0.515, 0.658], below the proposed go bound of 0.65. No judge is used as a label source.
- **Media query (60 frames).** ER answered `unknown` for outcome and failure kind in 60 of 60. A parse-driven `all_soft` plan is worse than the current plain retrieval (class precision@10 difference -0.1083 [-0.1784, -0.0367]), so no `media_parse.*` grant exists.
- **ER captions.** The overlay index `bench-diverse-er` exists and moves 1,151 of 1,500 top-10 positions against `bench-diverse`. The K2 comparison is **INCONCLUSIVE** (D-097): the NDCG@10 difference is +0.0173 [+0.0040, +0.0305], but the local Coder judge is near constant (87.4 % of pairs get grade 3) and fails its validity check. The visual quality of ER captions is unmeasured.
- **Agent experiment.** The 6-pair pilot (E5a) checked mechanics and cost only: 51 turns, 0 failures, $0.7443. Its success rates were deliberately not read. E5b is deferred, so no success rate or tool effect exists.
- **ER-planned corpus.** The plan stage (E5c) accepted 286 of 400 slots, 27 of 100 for `cluttered_pick`. Whether the plans succeed in the simulator is unmeasured.

Limits and open items:

- **Simulator renderings only.** Nothing has been measured on real footage (render-to-real gap).
- **Caption scope numbers.** The scope file of the full caption run has 2,902 rows; the design figure (ADR-0023, spec, D-093) is 2,891. See `docs/benchmarks.md` (caption full run) for what each number counts.
- **Open user decisions** (recorded in `docs/plans/handoff.md`): acceptance of the ADR-0023 addenda for media trust and the K2 Coder judge, the shelf/stack `drop` relabelling found by the audit, and a new go for E5b with a fresh dry run.
- **SDK dependency.** `google-genai` is in the `api` extra of `pyproject.toml` and `python-multipart` is a dependency; the mock commands above need no API package.
- **Preview model.** ER 2 is in preview. Earlier ER versions were shut down after 4 to 7 months, so outputs are partitioned by model id and a model change starts new partitions.
- **Phase 7 does not train a ranker.** No LTR model is retrained with ER labels and no counted look is made (backlog B-76).
- **Costs.** The spend figures above are ledger values. The dry-run figure printed for each run is the one that counts, and later runs need their own dry run and approval.

## Not yet documented

These items are not verified from the repository, so they are not written as facts above:

- The file location of the caption report and of the agent report (`er caption report`, `er agent report`); their output format was not checked.
- Whether `er plan run --mock` renders Pass 0 frames (the guide wraps it under the heavy-job lock as a precaution).
- The exact multipart field names of `POST /v1/search/media`.
- The media cache policy: the `search --media` help says nothing is stored, the spec says responses are cached by sha256.
- The exact checks and wording of `robosearch doctor` for the ER key.
- The contents of the agent prompt set `er-agent-v1` (`uv run robosearch er agent prompts` prints it).
- The rubric of the judge grades and the caption post-checks beyond their names in the spec.

## Related

- [ADR-0023](decisions/0023-embodied-reasoning-er2.md): the decision, its addenda and the frozen parameters.
- [Spec §4.8](spec/phase7-embodied-reasoning.md): the design.
- [Phase 6 guide](phase6-scenarios.md): the `bench-diverse` corpus that the Phase 7 workstreams use.
- [README](../README.md): overview, quickstart and status.
