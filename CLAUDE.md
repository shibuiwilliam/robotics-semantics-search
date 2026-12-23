# CLAUDE.md — RoboSearch Platform Engineering Specification

**RoboSearch** = a MuJoCo-based robotics synthetic-data generator + a multimodal / time-series hybrid search engine + requirement-specific Learning to Rank (LTR). It is **developed and run primarily on a MacBook (Apple Silicon, macOS)**. Local compute and local models are the default; cloud LLM APIs (OpenAI, Gemini) and GPU/cluster infrastructure are optional, budgeted add-ons.

Claude Code MUST read and obey the invariants (§8), layer rules (§3.1), local-first rules (§2), the **subagent-driven development harness (§10)** and the execution protocol (§11) before creating or modifying code. Development is parallelized across model-routed subagents: **Sonnet 5.5** for design, implementation, review and evaluation; **Haiku 5.5** for test runs, log retrieval and documentation. Background and rationale live in `IDEATION.md` (Phases 0 to 6) and `ENHANCEMENT.md` (Phase 7, embodied reasoning with Gemini Robotics ER); this file is authoritative where they differ (see §12). **The specification is split:** this file holds the rules every session must follow, and the detailed design lives in `docs/spec/` with the same section numbers (map below); both are normative.

**Conventions:** Talk to the user in Japanese. Code, identifiers, comments, docstrings and commit messages are in English. Japanese appears only in user-facing example queries, glossary data and test fixtures.

**Project status:** Phases 0 to 5 COMPLETE: G0, G1 and G2 passed 2026-11-28; G3 passed 2026-12-04 under the user's revised rules (ADR-0012 rev1 quality verdict, latency rule `adr-0020-v1`); G4 passed 2026-12-04 in the second Phase 4 iteration (ADR-0019); G5 closed 2026-12-01 with reduced scope (no GPU test has ever run, D-047; Vespa serving is not wired). **Serving now:** `sensor_anomaly_debug` serves its LTR model, the other three profiles serve RRF. **Phase 6** (scenario diversity and use-case search) COMPLETE: gate G6 passed 2026-12-05 (lean scope D-063: 7 scenarios, 5 shapes, materials, styles, variation families; `bench-diverse` 6,000 episodes, 142,918 segments; only `mjcf_entities` became filterable; presets, per-episode cap, variation search; deterministic checklist of ADR-0021 all pass, legacy corpora and indexes unchanged; §4.7, `docs/phase6-scenarios.md`). **Phase 7** (embodied reasoning with Gemini Robotics ER 2: ER-Sim-Bench calibration against physics ground truth, a video-seeing Tier 2 judge, an annotation audit and image/video queries; captions and agents approved in principle on 2026-12-19, D-080) STARTED 2026-12-18 (D-071, D-075): design §4.8, ADR-0023 accepted, tasks `docs/plans/tasks-phase-7.md`; all core code and the code of the approved conditional waves (captions overlay, agent experiment, ER-planned corpus) built, reviewed three times and green by 2026-12-19; the paid runs of 2026-12-20/22/23 are done and analysed (ER-Sim-Bench base run, annotation audit, judge overlap and visual-v1 pilot, caption pilot and the full caption run K2b, agent pilot, media-query evaluation D3; ledger $112.68; 66 of 73 rows DONE; the caption overlay comparison K2 is done and INCONCLUSIVE (D-097: a near-constant local Coder text judge; ER captions move 1,151 of 1,500 top-10 positions, visual quality unmeasured); the ER plan stage E5c ran on 2026-12-23: 286 of 400 plans accepted, $4.2565, D-101; ledger $116.94; open: the agent experiment E5b (approved but deferred by the user, not run), the `bench-erplan` build, G7 closing); the trust policy `P7-A9` was accepted by the user on 2026-12-21 (D-086; ER outputs stay `audit_only` except point_named and point_all in scenario/shape/robot strata); every further paid run (full captions, full agent experiment, plan stage, media) needs its own dry run and approval (Q-16). **Phase 8** (Code as Search Policies: an LLM writes a bounded, validated program over a read-only search SDK; design §4.9, ADR-0024, tasks `docs/plans/tasks-phase-8.md`) COMPLETE as a lite first iteration: gate G8 passed 2026-12-23 (11 of 11 checks, D-100; local Qwen2.5-Coder-7B generator only, pilot scale: 60 `casp-v1` tasks, 14 templates in the H1 pool). Counted look: oracle 60/60, P 44/60 against B4 18/60 and B1 4/60; H1 (P minus B4 over T3 to T7) +55.6 points [+37.0, +74.4], pre-registered label SUPPORTED at pilot scale, NOT a confirmed result: P received the structured task parameters and the counted B4 did not (post-hoc supplement with parameters: B4 26/60, P minus B4 +42.2 [+20.0, +65.2]), B4's 8-turn cap bound in 23 of 60 tasks; H6 no violation. Frozen pins: registry `5163ac00…`, interpreter `policypy-1+fca59ec78047eac4`, prompts `casp-gen-v3`, `casp-b4-v3`, repair `casp-repair-v3`; model time about 125 of the 240 minute cap (D-096). Not served through the API; a scale-up (B-98) waits for the fix list of the report (`data/reports/p8/x5/report.md`, guide `docs/phase8-code-as-search-policies.md`); invariants 16 to 18 apply to all `casp/` work. Full history: [docs/spec/README.md](docs/spec/README.md#project-status-history). **Live status is in `PLAN.md`; to resume work, read `docs/plans/handoff.md` first**; update this line when a phase gate passes.

**Specification map** (details in [docs/spec/README.md](docs/spec/README.md)):

| Where | Sections | Read before |
| :--- | :--- | :--- |
| this file | §1 purpose and targets, §2.1 to §2.3 local-first rules, §3.1 layers, §8 invariants, §9 coding rules and commands, §10.1 to §10.3, §10.6, §10.8 harness core, §11 execution protocol | every task |
| [docs/spec/capacity.md](docs/spec/capacity.md) | §2.4 measured capacity | sizing jobs |
| [docs/spec/architecture-and-data.md](docs/spec/architecture-and-data.md) | §3.2, §3.3, §4.1 to §4.4 | `sim/`, `storage/`, `pipeline/` |
| [docs/spec/retrieval-and-ltr.md](docs/spec/retrieval-and-ltr.md) | §4.5, §4.6 | `providers/`, `index/`, `search/`, `ltr/` |
| [docs/spec/phase6-scenarios.md](docs/spec/phase6-scenarios.md) | §4.7 | Phase 6 tasks |
| [docs/spec/phase7-embodied-reasoning.md](docs/spec/phase7-embodied-reasoning.md) | §4.8 | Phase 7 tasks, any ER or `api`-tier work |
| [docs/spec/phase8-code-as-search-policies.md](docs/spec/phase8-code-as-search-policies.md) | §4.9 (proposed) | Phase 8 tasks, any generated-program or `casp` work |
| [docs/spec/repository.md](docs/spec/repository.md) | §5, §6 | new files, packages, markers |
| [docs/spec/build-blueprint.md](docs/spec/build-blueprint.md) | §7 | planning or closing a phase |
| [docs/spec/harness.md](docs/spec/harness.md) | §10.4, §10.5, §10.7, §10.9 | every fan-out |
| [docs/spec/deviations.md](docs/spec/deviations.md) | §12 | design reviews |

---

## 1. Purpose, Problem & Success Criteria

### 1.1 Why this project exists
Robot-learning work (VLA / imitation learning, controller debugging, sim-to-real checks) is bottlenecked by **retrieval over heterogeneous simulation data**:
- **Modality/granularity mismatch:** one episode yields 500 Hz telemetry (`qpos`, `qvel`, `ctrl`, `actuator_force`, `sensordata`, `contact`), 30 fps multi-view RGB/Depth/Segmentation video, discrete physical events (`CONTACT`, `SLIP`, `DROP`), and static parameters (friction, mass, lighting, robot model).
- **Single-mode search is inadequate:** embeddings cannot find "Z-force spiked above 40 N, then tangential slip within 0.3 s"; SQL filters cannot find "a wrist-camera view of grasping a tilted metal cylinder".
- **Relevance is use-case dependent:** a policy trainer wants diverse, clean, successful rollouts; a controls engineer wants exact waveform matches of unstable edge cases.

### 1.2 Capabilities
1. **Diverse synthetic data:** parametric MJCF + quasi-Monte-Carlo domain randomization, generated by a 2-pass pipeline (Pass 1 physics only → Pass 2 selective rendering).
2. **Ground-truth auto-annotation:** deterministic physics events, contact mechanics, SAX waveform tokens, robot-agnostic canonical channels, physics-grounded captions. No manual labeling.
3. **Full-spectrum hybrid retrieval:** parameter / range filters, BM25F full-text (captions, MJCF entities, event + SAX tokens), natural-language → scene/video, scene & motion similarity (cross-robot and same-robot), and 3-layer time-series behavior search (symbolic → waveform ANN → exact Subsequence DTW).
4. **Requirement-specific LTR:** one LightGBM LambdaMART model per use-case profile, trained from physics Silver labels, LLM-judge Silver+ labels and IPW-corrected user feedback, with zero training-serving skew.
5. **Scenario diversity and use-case search (Phase 6, lean scope; §4.7):** more scenarios, object shapes, materials, environment parts, controller styles and variation families, carried by existing fields (no document schema change); use-case presets, per-episode result caps and variation search ("same conditions but failed", "same motion on another robot") on top of the ranking profiles.
6. **Embodied reasoning with Gemini Robotics ER 2 (Phase 7, code built 2026-12-19, paid runs of 2026-12-20 to 2026-12-23 done and analysed, gate G7 open; §4.8):** ER is calibrated against physics ground truth (ER-Sim-Bench: pointing, boxes, counts, trajectories, success, moments, progress, counterfactuals, by stratum) and then used only where ground truth does not exist or judgement is needed: a vision-only Tier 2 judge, a second opinion on physics annotations, and image/video queries that map onto search plans; ER captions and simulation-only agents (RoboSearch as ER's memory, ER-planned rollouts) are approved in principle (`P7-GO2`, D-080, 2026-12-19): their development rows may run, every paid run needs its own dry run and approval (Q-16). ER is API-only, never on the search serving path, and changes no document schema.

### 1.3 Ranking profiles & targets
Targets are measured on the **local benchmark corpus** (§1.4), local backend, reference machine (§2.1). NDCG/MRR/Recall are computed against **held-out** labels (see label-leakage guard in §4.6).

| Profile | Intent | Top signals | Targets |
| :--- | :--- | :--- | :--- |
| `scene_discovery` | NL / visual search for scenes or failure visuals | Text-Video cosine, BM25F caption/entity, visual clarity | `NDCG@10 >= 0.80`, p95 `< 300 ms` |
| `sensor_anomaly_debug` | Matching force spikes, oscillation, slips, instability | Subsequence DTW, event Levenshtein, torque/slip anomaly | `Recall@50 >= 0.90`, `MRR >= 0.75`, p95 `< 800 ms` (with DTW) |
| `training_data_mining` | Curate clean, diverse episodes for IL / VLA fine-tuning | `task_success`, stability (0 NaN/penetration), low noise, MMR diversity | Diversity gain `>= +20%` vs unranked, `0%` corrupted rollouts |
| `sim_config_match` | Match exact/near physical parameters or robot setup | Parameter distance, kinematic similarity | Param MAE within tolerance, p95 `< 150 ms` |

**System-wide SLAs**
- **Video–physics sync:** every `frame_timestamps_sec[k]` is exactly a value of the stored `time` array, and `abs(frame_timestamps_sec[k] - k/fps) <= timestep/2` (= 1 ms at 500 Hz). Test with `np.isin` + this bound, not with a bare `<= 1e-3` float compare (it sits on the rounding edge).
- **Training-serving parity:** `abs(online_feature - offline_feature) <= 1e-6` for every LTR feature (parity tests pin `device=cpu`; see §2.3).
- **Reproducibility:** re-running `(mjcf_xml + asset manifest, seed, mujoco_version, policy/controller id)` reproduces `qpos` within `1e-6` **on the same platform** (`darwin-arm64` vs `linux-x86_64` are compared statistically, never bit-wise). Record `platform` in episode metadata.

### 1.4 Benchmark corpora (deterministic, seed-pinned, regenerable from configs)
| Name | Size | Purpose | Time budget on reference machine |
| :--- | :--- | :--- | :--- |
| `bench-tiny` | 20 episodes | unit / smoke / CI | < 1 min |
| `bench-small` | 200 episodes | integration, backend contract tests | < 10 min |
| `bench-medium` | 2,000 episodes | ranking_eval, latency SLAs, LTR training | < 1 h |
| (routine local scale) | ≤ 20,000 episodes | daily use | overnight |
| `bench-diverse-tiny` (Phase 6) | every scenario, shape and family type at least once | Phase 6 unit / smoke / CI | < 2 min |
| `bench-diverse` (Phase 6) | 6,000 episodes, 600 rendered | Phase 6 development and acceptance; Phase 7 ER-Sim-Bench sample (200 of the 600 rendered episodes) | measured: build 42 min, annotate 2.6 min, index 23 min; 20.5 GB lake, 830 MB index |
| `bench-erplan` (Phase 7) | about 300 executed ER-planned episodes from 400 candidate slots (run id `bench-erplan`; reference run `bench-erplan-ref`, scripted, physics only) | E2 only; go given 2026-12-19, the paid plan stage needs the approval of the run (ADR-0023 A-22, A-25) | to be measured |

---

## 2. Local-First Operating Principles (MacBook)

### 2.1 Reference machine & design stance
- Reference dev machine (measured 2026-11-27): **Apple M5 Max (arm64), 18 cores, 128 GB unified memory, macOS 27, ~950 GB free disk**; `uv`, Docker, `ffmpeg`, Homebrew and Ollama installed. Latency/throughput numbers in this file are for this machine; **update this bullet if the machine changes**.
- Everything must scale *down* by configuration (worker count, batch size, model size, render resolution) to a 16–32 GB MacBook. Never hardcode a size that only works with 128 GB.
- **Default = no Docker, no network, no API key.** `uv sync` + `uv run pytest` must work on a fresh macOS arm64 checkout with only Homebrew/uv installed. Docker (Vespa/MinIO) and APIs are opt-in.
- Laptop realities: processes get interrupted (sleep, battery, thermal). Every long stage is **idempotent and resumable per episode** (manifest of completed shards under the run dir). Run long jobs under `caffeinate -dimsu`.
- Pipeline stages run **sequentially, not concurrently** (Pass 1 → Pass 2 → annotate → embed → index) so physics workers, the renderer and ML models do not fight over cores / unified memory.

### 2.2 Compute tiers & cost policy
Every model-backed task is reached through a **provider** (§4.5) with one of three tiers:

| Tier | Meaning | When |
| :--- | :--- | :--- |
| `mock` | Deterministic, no model, no network | unit tests, CI, scaffolding |
| `local` (**default**) | Hugging Face / MLX / Ollama models on-device (MPS, MLX, CPU) | all development and production-like runs |
| `api` (**opt-in**) | OpenAI / Gemini (including Gemini Robotics ER 2, which has no local weights) | only the tasks in the allowlist below |

**API allowlist** (anything else needs explicit user approval):
- LLM/VLM-as-a-Judge for Silver+ labels (low volume, quality-critical, cached).
- Query-router fallback when the local LLM output fails schema validation (rare).
- One-off quality baselines/bake-offs for captioners or routers (small sample).
- **Phase 7 embodied-reasoning tasks (§4.8; in force only from the user's go at `P7-00`, Q-15):** `er_bench` (ER-Sim-Bench and its ablations on a stratified sample), `er_judge` (the Tier 2 judge with the ER model, new label partitions; the local 7B `judge` row stays) and `er_baseline` (the local Qwen2-VL-2B baseline, no API), `er_annotate` (the annotation audit; ER captions: `P7-GO2` given 2026-12-19, scoped to rendered `event_phase` segments of `bench-diverse` (2,891), index `bench-diverse-er`), `media_query` (parsing an image or video the user uploads), `er_agent` (simulation-only agent experiments and ER-planned rollouts: go given 2026-12-19; the task row is configured by the orchestrator at the approval of the run; the E2 plan stage uses this task).
- **Phase 8 code-generation task (§4.9; NOT in force: the first iteration is local only, D-091):** `casp_gen` (the generator of policy programs for Code as Search Policies). The local Qwen2.5-7B tier needs no allowlist entry; an `api` tier would come into force only from a later user go (Q-19 reopened, backlog B-98) with its own price entry, `budget_usd` row, dry run and per-run approval; observations sent to a model contain stored facts and summaries only, never raw Zarr data.

**Never via API by default:** index embeddings (text/video/time-series) — high volume, cost, and it would bind the index to a remote model; per-segment VLM captioning of the whole corpus (the scoped `P7-GO2` caption overlay into a new index name is the only planned exception).

**API guard rails (enforced in code by the provider wrapper, not by convention):**
1. Requires `ROBOSEARCH_ALLOW_API=1` or `--allow-api`; otherwise raises.
2. Hard budget `ROBOSEARCH_API_BUDGET_USD` (default `5`) tracked in a persistent, append-only ledger (`data/.cache/api_ledger.jsonl`) that also holds cross-process **reservations**; the guard charges the larger of the provider-reported and the token-estimated cost, **fails closed** if the ledger cannot be written, and aborts the run when the cap is exceeded. The ledger lives under `data_dir`, so use ONE data dir for API runs (a different data dir starts a fresh budget); subagents never use the API tier.
3. On-disk response cache keyed by `(provider, model, prompt_hash, image_hashes)`; re-runs cost nothing.
4. Dry-run mode prints estimated calls/cost first. **Claude Code must ask the user before any run estimated above $1 or 1,000 calls.**
5. Keys only from env / gitignored `.env`; never logged, committed, or put in configs. The Gemini key is `GEMINI_API_KEY` in `.env` (user decision D-072), read only through `Settings.gemini_api_key`. Send only keyframes + physics facts — never raw Zarr dumps.
6. Tests never hit the API (`@pytest.mark.api` is excluded by default).
7. **ER requests (§4.8.6):** `store=false` (no server-side retention), explicit `thinking_level` and `max_output_tokens` on every request, JSON-schema response format, no Google Search grounding, paid tier only; prices come from `configs/api_prices.yaml`, which only the user fills (no entry, no call). Paid runs are executed by the orchestrator only, after a dry run and, above $1 or 1,000 calls, the user's approval.

**Cost-saving annotation rule:** every segment gets a **template caption** generated deterministically from physics facts (bilingual, see §4.4). The VLM captioner runs only on **rendered** segments that are `event_phase` segments or contain ≥1 physics event. Non-rendered episodes never see a VLM.

### 2.3 Platform matrix (macOS primary, Linux optional)

| Concern | macOS arm64 (primary) | Linux + NVIDIA (optional scale-out) | Linux CI (CPU) |
| :--- | :--- | :--- | :--- |
| `MUJOCO_GL` | `glfw` (default); `cgl` is an explicit opt-in via `MUJOCO_GL=cgl` (windowless; ADR-0007). **`egl` does not exist on macOS; do not use it.** A logged-in GUI session is the supported setup (bare-SSH rendering is unverified). | `egl` | `osmesa` |
| Render workers | **Separate `spawn`ed `multiprocessing.Process` per shard**, recycled after a bounded shard (≤ 40 episodes), one GL context per process on its main thread; parent enforces a deadline and kills/joins leftovers (ADR-0007). Never render from a thread, from the FastAPI server, or after `fork`. Never `ProcessPoolExecutor(max_tasks_per_child=…)` (deadlocks on Python 3.12). | processes | processes |
| Interactive viewer | `uv run mjpython script.py` (`launch_passive` requires `mjpython` on macOS). Pipelines use plain `python`. | `python` | n/a |
| MJX / MuJoCo Warp | **Not a local target.** Warp needs CUDA; MJX on CPU-JAX is for correctness tests only. Pass 1 stays on CPU processes. | primary use | n/a |
| ML device | MPS / MLX / CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`) | CUDA | CPU |
| Parallelism | Pass 1 (CPU only): `ProcessPoolExecutor` with `spawn` and no `max_tasks_per_child`; workers = physical cores − 2 (config). Render workers use Process shards (row above), default `min(8, cores − 2)`. Ray is an optional extra, not a requirement. | Ray | executor |
| Video encode | `libx264` (reproducible; used for gates). `h264_videotoolbox` allowed only as an opt-in speedup, never in tests. | libx264/NVENC | libx264 |
| Docker | optional (Vespa, MinIO) | optional | optional |

Setup notes: `brew install libomp ffmpeg` (LightGBM needs OpenMP on macOS); Python version pinned in `.python-version` via `uv`; pin the `zarr` major version (v2/v3 differ in compressor/codec API).

`robosearch.sim.configure_mujoco_gl()` is the only place that decides the backend: it respects an existing `MUJOCO_GL`; otherwise `darwin → glfw`, Linux with a GPU → `egl`, else `osmesa`. `robosearch/sim/__init__.py` calls it before any `import mujoco`.

### 2.4 Local capacity budget
Measured capacity, throughput and size numbers: [docs/spec/capacity.md](docs/spec/capacity.md) (raw measurements and commands in `docs/benchmarks.md`). A gate that produces a new measurement updates them there (§11).

---

## 3. System Architecture

### 3.1 Six logical layers (strict top-down DAG)
Dependencies point **downward only**; violations are caught by `import-linter` contracts + a unit test.

1. **L6 `api/`** — FastAPI REST/WebSocket: search, byte-range MP4/Zarr streaming for inspection, dataset export (LeRobot/HDF5/Parquet), impression/click/export ingestion. Phase 7 adds the sibling **`agentic/`** (ER agent loops in simulation that call RoboSearch as tools; layer line `api | agentic`; it imports `search`, `sim.attempt` (client only), `storage`, `index`, `providers.base` and `providers.factory`, never `ltr`, `pipeline`, `api`, a renderer or a model SDK; ADR-0023 A-18). Phase 8 adds the sibling **`casp/`** (Code as Search Policies: model-written search programs validated and run by an own interpreter over a read-only SDK; layer line `api | agentic | casp`; it imports `search`, `storage`, `index.base`, `schemas`, `settings`, `providers.base` and `providers.factory`, never `ltr`, `pipeline`, `sim`, `api`, `agentic`, a renderer, a model SDK or a provider or index implementation; the orchestrator, reranker and generator are injected by `cli_casp.py`; ADR-0024 D-3).
2. **L5 `ltr/`** — pure-function features shared by serving and training, async feature logging, 3-tier labels, LightGBM LambdaMART training, offline eval, model export; implements the `Reranker` Protocol (`ltr/ranker.py`).
3. **L4 `search/`** — query routing, multi-channel recall orchestration, RRF coarse fusion, Numba Subsequence DTW reranking, Temporal IoU NMS, MMR. Defines the `Reranker` Protocol (`search/ranker.py`) that L5 implements and L6 injects (this keeps L4 from importing L5).
4. **L3 `pipeline/`** — dual segmentation, physics events, SAX, canonical stats, captions, embeddings, index feeding; Phase 7: ER ground truth, ER-Sim-Bench, annotation audit, ER plan stage and ER caption stage (approved, paid runs per approval).
5. **L2 infrastructure (siblings, must not import each other except as noted):**
   `sim/` (MJCF builder, sampler, Pass 1/2, canonical, camera geometry and keyframe rendering) · `storage/` (Zarr, video, catalog, ER lake records) · `providers/` (model access: embedders, VLM, LLM, judge, embodied reasoner, API guard) · `index/` (`IndexBackend` protocol + local and Vespa implementations). `sim/` never calls a provider: ER plans reach Pass 1 as data in `controller_params` (§4.8.12).
6. **L1 `schemas/` + `settings.py`** — Pydantic v2 contracts (episode/segment documents, search plan, `RecallRequest`, candidate and log records, errors, Raw-Stream layout constants), enums, `FEATURE_SPEC`, typed settings. `schemas/` imports nothing internal; `settings.py` sits directly above it and may import only `schemas`. Neither imports heavy third-party packages (mujoco, torch, zarr, ...).

### 3.2 Data flows and 3.3 Infrastructure
Write path, read path and the local-default versus scale-target table: [docs/spec/architecture-and-data.md](docs/spec/architecture-and-data.md).

---

## 4. Detailed Technical Design

The detailed design keeps its section numbers in `docs/spec/`; read the part for the layer you touch before changing it:
- §4.1 three-tier data model and storage, §4.2 two-pass generation, §4.3 canonical physics representation, §4.4 annotation and encoding: [docs/spec/architecture-and-data.md](docs/spec/architecture-and-data.md)
- §4.5 providers and index backends (manifest, `IndexBackend` protocol), §4.6 retrieval and LTR (three-layer time-series search, features, labels, label-leakage guard): [docs/spec/retrieval-and-ltr.md](docs/spec/retrieval-and-ltr.md)
- §4.7 scenario diversity and use-case search (Phase 6, lean scope D-063): [docs/spec/phase6-scenarios.md](docs/spec/phase6-scenarios.md)
- §4.8 embodied reasoning with Gemini Robotics ER 2 (Phase 7, code built 2026-12-19, paid runs of 2026-12-20 to 2026-12-23 done and analysed, gate G7 open, D-071: scope, principles, contracts, provider and guard, time and coordinate contract, ground truth, ER-Sim-Bench, judge, audit, media query, approved captions and agents, cost and approvals, gate G7): [docs/spec/phase7-embodied-reasoning.md](docs/spec/phase7-embodied-reasoning.md)
- §4.9 Code as Search Policies for robotics data (Phase 8, PROPOSED, D-089: read-only search SDK, PolicyPy interpreter without `exec`, evidence with deterministic physics checks, pre-registered evaluation; no rule applies until ADR-0024 is accepted): [docs/spec/phase8-code-as-search-policies.md](docs/spec/phase8-code-as-search-policies.md)

---

## 5. Repository Structure and 6. Dependencies
The annotated tree, pytest markers and the dependency extras: [docs/spec/repository.md](docs/spec/repository.md). Rules that stay here: install with `uv sync --extra ml-local`, **never `--all-extras` on macOS** (it pulls Linux/CUDA-only packages), and `vespa`, `s3`, `clickhouse`, `mjx` and `api` tests are excluded by default.

---

## 7. Build Blueprint (strict order; do not advance until the Acceptance Gate passes)
Phases 0 to 7 with their steps and gates: [docs/spec/build-blueprint.md](docs/spec/build-blueprint.md). Exceptions to the order are the user's decision and are recorded in `docs/plans/decisions*.md`.

---

## 8. Non-Negotiable Engineering Invariants

1. **The data lake is the source of truth.** Zarr, MP4, MJCF snapshots, Parquet catalogs are canonical; any index must be fully rebuildable via `pipeline/indexer.py`.
2. **`data.time` is the sync key.** Never align 500 Hz telemetry and 30 fps video by integer-index arithmetic; use `time` and persisted `frame_timestamps_sec` (float64 seconds). Times returned by a model (ER frame labels or seconds) map to time only through the persisted `frame_timestamps_sec` of the frames that were sent (§4.8.7).
3. **`.copy()` every buffered `mjData` view** (`qpos, qvel, qacc, ctrl, act, actuator_force, sensordata`, mocap arrays).
4. **GL backend is configured, not hardcoded.** `MUJOCO_GL` is set by `sim.configure_mujoco_gl()` before `import mujoco`; never hardcode `egl` in code or default commands (macOS has no EGL). Never use legacy `mujoco-py`.
5. **`mj_forward` before every Pass 2 render** after restoring state.
6. **Zero training-serving skew.** No LTR feature is computed outside `ltr/features.py`; every feature is in `FEATURE_SPEC` and logged at serving time; training reads the logged features.
7. **Temporal IoU NMS is mandatory** on all segment-level responses before top-K.
8. **Strict layer dependencies (§3.1).** `schemas/` imports nothing internal; L2 modules never import `pipeline/ search/ ltr/ api/ agentic/ casp/`; `pipeline/` never imports `search/ api/`; `search/` never imports `api/`.
9. **Deterministic randomness.** No global `np.random.*`/`random.*`; thread an explicit `np.random.Generator` from config/episode seed.
10. **Resource safety.** `mujoco.Renderer`, Zarr stores and video encoders live in `with` blocks; renderers exist only in dedicated worker processes (never threads, never the API server, never the `agentic/` loop process).
11. **Local-first / API gate.** Model access only through providers; `api` tier only for the §2.2 allowlist, only via the budgeted, cached guard; index embeddings never from an API.
12. **Embedding-space integrity.** Every index carries a manifest; mismatched provider/revision/dims is a hard error.
13. **Hermetic tests.** Tests make no network calls and run with `HF_HUB_OFFLINE=1`; real-model tests are `@pytest.mark.models` and skip when weights are absent.
14. **Storage via `StorageURI`.** No code assumes local filesystem paths; everything resolves through `fsspec` URIs. `settings.py` only supplies the *local default roots* (as `Path`); `storage/` converts them to `StorageURI` (`file://`) at its boundary, and persisted records (catalog, manifests, documents) hold URIs only. Local-only operational files (`run_manifest` event logs, the API ledger, heavy-lock sidecars, the run directories of agent and CaSP runs under `data/runs/`) are exempt from the URI rule but must still never contain absolute paths or secrets (errors are scrubbed before they are persisted).
15. **Paid model outputs are persisted and partitioned.** Any `api`-tier output that feeds the lake, an index, a label set or a report is stored under `data_dir` (lake record or label partition) with its provenance (provider, model id, prompt version, options hash, request hash); rebuilding an index or regenerating a report never calls the API; outputs of different model ids, prompt versions or options never mix. The API response cache only makes re-runs free; it is not the record.
16. **Generated code is data.** Code written by a model is never passed to `exec`, `eval`, `compile` or `importlib` and is never imported or written to a file that Python loads; it is parsed with `ast.parse`, checked by the whitelist validator and run only by the own interpreter of `casp/lang`, which reaches nothing but registered `ctx` primitives and allow-listed value types (ADR-0024, accepted 2026-12-22).
17. **CaSP is read-only and its limits are not generated.** No primitive writes anything except inside the run directory of its own CaSP run (journal, trace, workspace, results) and, through the offline promotion gate only, the skill library; budgets, the Capability Registry, the validator and the interpreter version are immutable inputs that a policy cannot reach or change; every segment-level result a policy emits has passed NMS before any top-K (invariant 7).
18. **The AI writes the search policy, never the security policy.** A policy gets no credentials, no network, no file or process access and no clock or randomness except the seeded `ctx.rng`; permissions, caps, deadlines and allow-lists are fixed by reviewed configuration and enforced by the runtime, never by generated text.

---

## 9. Coding Standards, Coupling Rules & Commands

### 9.1 Conventions
- **Typing:** `pyright` strict; annotate everything; `NDArray[np.float32|float64]` with inline shapes (`# shape: (T, 16)`).
- **Vectorization:** no pure-Python loops over 500 Hz samples in analysis code — use NumPy or `@numba.njit(cache=True)` (DTW, SAX PAA, contact aggregation). The simulator's own `mj_step` loop in `sim/` is the single permitted exception.
- **Units & frames:** SI suffixes (`_sec, _m, _mps, _mps2, _mps3, _rad, _n, _nm, _kg, _w, _j, _db`); state frames (`world|base|ee`) in docstrings.
- **No silent NaNs:** explicit guards (SAX `sigma < 1e-6`, zero-vector cosine, empty DTW slice) with tests.
- **Config over constants:** model ids, dims, worker counts, batch sizes, resolutions come from `configs/` / `settings.py`.

### 9.2 Coupling checklists
- **Schema rule** — changing `schemas/segment.py` requires, in the same commit: `index/local_backend.py` (and `vespa_app/schemas/segment.sd` + `index/vespa_backend.py` if present), `pipeline/indexer.py`, `tests/unit/test_schema_index_parity.py`, and a manifest schema-version bump.
- **Feature rule** — adding/changing an LTR feature requires: `schemas/ltr.py` (`FEATURE_SPEC`), `ltr/features.py`, `vespa_app/schemas/segment.sd` (only if run natively), `tests/ranking_eval/test_feature_skew.py`, and retraining notes in `docs/`.
- **Provider rule** — changing a model/revision/dims in `configs/providers.yaml` requires a re-index plan (manifest changes) and a bake-off/ADR note.
- **ER rule** — changing the ER model id, an ER prompt version or an ER response schema requires: new partitions (never mixed with old records), a re-run plan with a dry-run cost estimate approved per §11, an ADR-0023 addendum, a re-measured trust policy (`configs/pipeline/er/trust_policy.yaml`) before any consumer uses the new outputs, and `tests/unit` fixtures for the new schema.
- **CaSP rule** — changing the generator model id or revision, the generator prompt version, the SDK Capability Registry (any cap, cost class, signature, documentation text or per-index availability), the interpreter version, the generation options (decoding, `max_new_tokens`, modes, repair rounds, observation cap, budgets, embedder device) or the response schema requires a new run partition (never mixed with old results), a dry run, an ADR-0024 addendum and, for the frozen evaluation, a new pre-registration (ADR-0024 D-6, D-9).

### 9.3 Commands (run from the repo root; macOS defaults)
```bash
# Setup (no Docker needed)
brew install libomp ffmpeg
uv sync --extra ml-local
git submodule update --init third_party/mujoco_menagerie

# Quality gates — must pass on every change
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pyright                                     # strict; include = src, tests, scripts
uv run lint-imports                                # layer contracts

# Tests
uv run pytest tests/unit
uv run pytest tests/sim_smoke                      # GL backend auto-selected (glfw on macOS)
uv run pytest tests/integration                    # local backend; add -m vespa when Docker Vespa is up
uv run pytest tests/ranking_eval                   # needs bench-medium; add -m models for real-model checks

# End-to-end local smoke (resumable; wrap long runs in caffeinate)
caffeinate -dimsu uv run robosearch pass1 --config configs/sim/franka_pick.yaml --episodes 50 --seed 42
caffeinate -dimsu uv run robosearch pass2 --run-id latest --max-render 20
uv run robosearch annotate --run-id latest
uv run robosearch index --run-id latest --backend local
uv run robosearch train --profile sensor_anomaly_debug
uv run uvicorn robosearch.api.app:app --host 127.0.0.1 --port 8000 --reload

# Interactive MuJoCo viewer (macOS requires mjpython)
uv run mjpython scripts/view_episode.py --episode-id <id>

# Optional
docker compose --profile vespa up -d --wait        # Phase 5 only; also --profile s3, --profile clickhouse (docs/phase5-scaleout.md)
ollama serve                                       # local LLM tier for router/judge

# Phase 8 CaSP commands (planned, §4.9.16; local tier only in the first iteration; P8-CL builds them)
#   uv run robosearch casp prompts|dry-run|run|status|replay|report   # local model runs hold the heavy lock
# Phase 7 ER commands (§4.8.16; paid modes need --allow-api, a price entry and the user's approval)
uv run robosearch doctor                           # shows whether GEMINI_API_KEY is present, never its value
uv run robosearch er dry-run --task bench --index-name bench-diverse
# built (code complete; paid runs done through E5c, E5b deferred; every paid mode needs its dry run and the user's approval):
#   er bench run|report, er batch status|collect|release, er judge run|report, er audit run|report,
#   er caption dry-run|run|report, er agent prompts|dry-run|run|report|status, er plan dry-run|run|report,
#   robosearch search --media PATH, and the no-API overlay build:
#   uv run robosearch index --run-id bench-diverse --backend local --caption-overlay er:<partition_id> --index-name bench-diverse-er
```
The API server binds to `127.0.0.1` by default; exposing it on `0.0.0.0` is an explicit user decision.

---

## 10. Subagent-Driven Development Harness

This project is developed **in parallel by subagents wherever possible**. The main session is the **orchestrator**; subagents are workers with narrow, disjoint scopes and a model chosen per task type.

### 10.1 Principles
1. **Parallel by default.** When a task decomposes into ≥2 independent work packages (WPs), launch them **in a single message** (multiple `Agent` calls). Serialize only where a dependency or a shared file forces it. Do **not** spawn for lookups or edits that take ≲5 tool calls — the orchestrator does those directly (each agent costs tokens and loses detail in the handoff).
2. **Flat topology.** Only the main session spawns agents; subagents cannot spawn subagents. The orchestrator owns decomposition, brief writing, integration, and all communication with the user. It delegates bulk coding instead of doing it itself.
3. **Contract-first, fixtures-second.** Fan out implementation only after the relevant L1 contracts / Protocols (§3.1, §4.5) are frozen. Downstream WPs develop against small committed **contract fixtures** (tiny Zarr/Parquet/JSON under `tests/fixtures/`) so they never wait for upstream code.
4. **Disjoint ownership.** Every WP names the paths it may write. Two concurrent WPs never own the same path.
5. **Verify, don't trust.** An agent's "done / tests pass" is a claim. The orchestrator checks the diff and has gates re-run before reporting anything as complete (§11 step 6).
6. **Resource-aware.** This is one laptop: parallelism is capped and heavy jobs are serialized (§10.6).
7. `Workflow` (scripted multi-agent orchestration) is used **only if the user explicitly asks** for it; the default mechanism is `Agent` fan-out.

### 10.2 Model routing (per-agent `model`)
Aliases used in `Agent(model=...)` and in agent frontmatter: **`sonnet` = Claude Sonnet 5.5 (`claude-sonnet-5-5`)**, **`haiku` = Claude Haiku 5.5 (`claude-haiku-5-5`)**.

| Class | Model | Typical tasks |
| :--- | :--- | :--- |
| **Complex / high-judgment** | `sonnet` | architecture, contracts, ADRs; spike and bake-off design + analysis; **all implementation** in `src/` and tests; non-trivial debugging / root cause; **code review**; ranking and label-leakage **evaluation**; judge-prompt design; refactors; docstrings and type annotations in code |
| **Simple / mechanical / verifiable** | `haiku` | running test, lint, type-check and gate commands and returning **raw output**; fetching and trimming logs, MLflow metrics, benchmark numbers; **documentation writing from already-established facts** (README, `docs/benchmarks.md`, usage guides, status lines, changelogs); mechanical edits specified exactly (renames, formatting, regenerating fixtures with an existing script); read-only repo lookups and `du`/inventory |

Rules:
- Route by the **task**, not by habit. If a task changes behavior or needs judgment → `sonnet`. Use `haiku` only when the output is mechanical or can be checked cheaply.
- `haiku` never: makes design decisions, writes ADRs, edits `src/` logic beyond an exactly specified mechanical change, interprets ranking metrics, or triages failures (it reports them verbatim; a `sonnet` `debugger` interprets).
- **Escalation:** a `haiku` task that fails or returns inconsistent output twice is rerun on `sonnet`. A `sonnet` WP blocked twice stops and goes to the user.
- No `opus`/`fable` unless the user asks; do not set `effort` unless the user asks.
- `subagent_type: "fork"` always inherits the parent's model and ignores `model` — **use the named agent types of §10.3** for anything that must run on `haiku`.
- The orchestrator runs on the main session's model (Sonnet 5.5 recommended).

### 10.3 Agent roster (definitions in `.claude/agents/*.md`, created in Phase 0)

| Agent | Model | Tools | May write |
| :--- | :--- | :--- | :--- |
| `architect` | sonnet | Read, Grep, Glob, Edit, Write, Bash | `src/robosearch/schemas/`, `settings.py`, `*/base.py` Protocols (incl. `casp/base.py`), `docs/decisions/`, `configs/pipeline/er/trust_policy.yaml` |
| `dev-sim` | sonnet | Read, Grep, Glob, Edit, Write, Bash | `sim/`, `storage/`, `configs/sim/`, `tests/sim_smoke/`, matching unit tests |
| `dev-ml` | sonnet | same | `providers/` (incl. the `casp_gen` tiers), `index/`, `configs/providers.yaml`*, `configs/pipeline/er/tokens.yaml`, matching tests |
| `dev-pipeline` | sonnet | same | `pipeline/`, `configs/pipeline/` (except `configs/pipeline/er/trust_policy.yaml`, architect, and `configs/pipeline/er/tokens.yaml`, dev-ml), matching tests |
| `dev-search` | sonnet | same | `search/`, `configs/search/`, matching tests |
| `dev-ltr` | sonnet | same | `ltr/`, `tests/ranking_eval/` |
| `dev-api` | sonnet | same | `api/`, `cli.py`, `cli_er.py`, `cli_casp.py`, `agentic/` (except `agentic/base.py`, architect), `casp/` (except `casp/base.py`, architect), `configs/agentic/`, `configs/casp/`, matching tests |
| `reviewer` | sonnet | Read, Grep, Glob, Bash (`git diff/log/show`, read-only) | nothing |
| `evaluator` | sonnet | Read, Grep, Glob, Write, Bash | `data/reports/` only |
| `debugger` | sonnet | Read, Grep, Glob, Edit, Write, Bash | only the files named in its brief (including the new regression-test file it must add) |
| `test-runner` | haiku | Read, Bash | nothing |
| `log-collector` | haiku | Read, Grep, Bash | nothing |
| `doc-writer` | haiku | Read, Grep, Glob, Edit, Write | `docs/` and `README.md`; in `docs/decisions/` only the scaffolding (`README.md`, `TEMPLATE.md`, registry status column) — never the ADR files `NNNN-*.md` (architect); never `docs/plans/**` or `docs/spec/**` (orchestrator) |

\* `configs/providers.yaml` is a single-writer hotspot (below); `dev-ml` proposes changes, the orchestrator applies them.

**Single-writer hotspots** — edited only by the orchestrator or `architect` in a *serialized* step, never by concurrent agents: `pyproject.toml`, `uv.lock`, `schemas/*`, `FEATURE_SPEC`, `configs/providers.yaml`, `.claude/agents/*`, `CLAUDE.md`, `docs/spec/**`, `PLAN.md`, `docs/plans/**`.

Frontmatter shape (example):
```markdown
---
name: test-runner
description: Runs lint/type/test gates and returns raw command output and exit codes. Never interprets or fixes failures.
model: haiku
tools: Read, Bash
---
Run exactly the commands in the brief. Return, per command: the command line, exit code, and the last 80 lines of output (full output for failures). Do not edit files. Do not summarize away errors.
```

### 10.4 Dispatch loop, 10.5 isolation and git, 10.7 briefs and reports, 10.9 parallelism plan
Details: [docs/spec/harness.md](docs/spec/harness.md); the orchestrator reads them before every fan-out. Rules that stay here: concurrent writers use `isolation: "worktree"`; **agents never commit, push, rebase or rewrite history** (integration is by diff, commits only when the user asks); every brief has goal, owned and forbidden paths, inputs, exact acceptance commands, constraints and the report format of harness.md §10.7, and a report that omits skipped checks is not accepted.

### 10.6 Local resource governance (MacBook)
- **Concurrency caps (config, defaults):** ≤ **4** concurrent writer agents (`sonnet`) and ≤ **3** concurrent `haiku` helpers (≤ 6–7 agents in flight). Lower these on a 16–32 GB machine.
- **Heavy-job lock:** anything that loads ML weights, renders (Pass 2), runs Pass 1 above `bench-tiny`, builds `bench-small/medium`, or starts Docker holds the exclusive **machine-wide** lock (default `${XDG_CACHE_HOME:-~/.cache}/robosearch/heavy.lock`, deliberately NOT under `data_dir` so worktrees with their own data dirs still exclude each other; override with `ROBOSEARCH_HEAVY_LOCK`) via `uv run python scripts/heavy_lock.py -- <command>` (macOS has no `flock` binary). The wrapper runs the command in its own process group and keeps the OS lock alive for as long as any descendant lives, so killing the wrapper cannot free the lock under a running job. Unit tests, ruff and pyright are light and need no lock. Only one heavy job runs at a time machine-wide.
- Per-agent process pools use `ROBOSEARCH_WORKERS=2` (override only for the single lock holder) so parallel agents do not oversubscribe the cores.
- One model loaded at a time in memory unless the brief says otherwise.

### 10.8 Hard rules for all subagents
- Write only inside owned paths; never touch single-writer hotspots.
- **Never set `ROBOSEARCH_ALLOW_API`** or call the `api` tier, never read `.env` or any key (`GEMINI_API_KEY` included), and never submit a Batch API job; ER work is developed against the ER mock and analysed from stored lake records; never run `docker compose`, download models/datasets > ~2 GB, or delete anything under `data/`. Subagents cannot ask the user — if one of these is needed, return `status: blocked` with the exact question and the **orchestrator** asks the user (§11).
- Obey §8 invariants and §3.1 layer rules; report (don't silently work around) a contract that blocks the WP.
- Honest reporting: failing or skipped tests are reported as such, with output.

## 11. Claude Code Execution Protocol

For every task:
0. **Consult `PLAN.md`, then decompose & dispatch (§10):** run `python3 scripts/plan_status.py` for the ready queue, pick tasks that respect the concurrency caps and disjoint ownership, mark them `DOING`, fan out independent WPs to the right agent/model in one message; do trivial work directly. On completion, verify, then update `PLAN.md` and `docs/plans/` (statuses via `plan_status.py --set`, progress log via `--log`) per `docs/plans/process.md`.
1. **Scope & layer check:** name the layer(s) touched; confirm no upward import.
2. **Contract first:** update `schemas/` (and index/provider Protocols) before downstream code.
3. **Coupling rules:** check §9.2.
4. **Local-first check:** prefer `mock`/`local` tiers; if a task seems to need an API, a GPU, Docker or a big download, propose the local alternative first.
5. **Implement with guards:** correct under the platform matrix (§2.3); guard zero-variance signals, empty contact arrays, NaN states; keep stages idempotent/resumable.
6. **Verify before finishing:** have `test-runner` (haiku) run ruff check, ruff format --check, pyright, lint-imports, then the narrowest relevant pytest suite, and read its **raw output yourself**; report exact pass/fail. Subagent claims of success are never forwarded unverified. Never claim completion with failing or silently skipped checks; justify any skip explicitly.

**Ask the user before:** any `api`-tier run estimated above $1 or 1,000 calls (a Batch API job counts at its full estimate); changing the ER model id or raising `ROBOSEARCH_API_BUDGET_USD`; downloading models or datasets over ~2 GB; starting jobs expected to exceed ~30 min or ~20 GB of disk; `docker compose up`; changing `configs/providers.yaml` models (re-index implications); deleting anything under `data/`; changing the reference-machine assumptions or SLA numbers in §1–2.

**Subagents cannot ask the user.** When a subagent returns `blocked` because one of the above is needed, the orchestrator asks the user in Japanese, with the cost/size estimate, before any retry.

**Measure, don't assume:** when a number in this file is marked estimate or "to be measured", the phase gate that first produces the measurement must update this file or `docs/spec/` (measured capacity: `docs/spec/capacity.md`) and `docs/benchmarks.md` in the same change.

---

## 12. Deviations from `IDEATION.md` and `ENHANCEMENT.md`
The rationale table for reviewers: [docs/spec/deviations.md](docs/spec/deviations.md).
