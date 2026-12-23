# Deviations from IDEATION.md (§12)

Part of the RoboSearch specification: [CLAUDE.md](../../CLAUDE.md) is the entry point and [README.md](README.md) maps every section. Section numbers are those of CLAUDE.md, so a reference such as "CLAUDE.md §4.6" resolves to the same number here; numbers that are not in this file (for example §8) refer to CLAUDE.md or to another spec file.

## 12. Deviations from `IDEATION.md` and `ENHANCEMENT.md` (rationale for reviewers)

| Topic | IDEATION | This spec | Why |
| :--- | :--- | :--- | :--- |
| Search engine | Vespa-first (config A) | `IndexBackend` protocol; embedded `LocalIndexBackend` default, Vespa optional | Local-first; hermetic tests; LTR stays in Python (skew-free). Vespa native LTR kept as a parity-tested optimization. |
| Headless GL | `egl`/`osmesa` | `glfw` on macOS via `configure_mujoco_gl()`; process-based render workers | EGL is unavailable on macOS; GLFW needs a process main thread. |
| Worker pools | `ProcessPoolExecutor(spawn)` for all worker pools | Render workers: spawned `Process` per bounded shard; Pass 1 keeps `ProcessPoolExecutor` without `max_tasks_per_child` (ADR-0007) | Renderer create/close leaks memory; `max_tasks_per_child` deadlocks on Python 3.12. |
| MJX/Warp | Phase 3 scale-out | Linux+CUDA optional (Phase 5) | Warp needs CUDA; not available on MacBook. |
| Infra | Docker (Vespa, MinIO, MLflow) | Filesystem + DuckDB + local MLflow store; Docker optional | Zero-setup laptop operation. |
| Models | cloud-agnostic | Provider tiers `mock/local/api`, API allowlist, budget ledger, cache | Cost control; on-device by default. |
| Captions | VLM on all segments, single language | Template captions everywhere (EN+JA); VLM only on eligible rendered segments; EN canonical + JA glossary | Cost; Japanese lexical queries against English captions. |
| Zarr chunks | "single-chunk" DTW reads | ≤2 chunks for 500 Hz; dedicated `canonical_50hz` array for DTW | A 0.5 s stride is not chunk-aligned. |
| Sync SLA | `<= 1 ms` bare compare | frame ts ∈ `time` and within `timestep/2` of `k/fps` | 1 ms equals the half-step bound; float edge. |
| Reproducibility | MJCF hash | + asset-manifest hash, Menagerie commit, platform | XML hash does not pin mesh/texture files; bit-exactness is per-platform. |
| Rollout policies | unspecified | scripted parameterized controllers for MVP | No RL/policy source existed; keeps Pass 1 cheap and local. |
| LTR labels | physics Silver labels | + label-leakage guard; report on independent Tier 2 set | Avoid learning the labeling rule. |
| Python loops | "never loop over 500 Hz" | `mj_step` loop is the sole exception | The rule contradicted the simulator itself. |
| `uv sync` | `--all-extras` | `--extra ml-local` | GPU extras break on macOS. |
| ER captions (`ENHANCEMENT.md` C2) | appended through the ADR-0004 path (annotation file) | index-time overlay from ER lake records into a new index name; `annotation.json` untouched | The annotation file is one record per episode; writing ER text into it would change the `bench-diverse` lake and index (D-073). |
| ER usage policy (`ENHANCEMENT.md` §10) | user decisions listed as open questions | written into CLAUDE.md §2.2 as the Phase 7 allowlist, in force only from the user's go at `P7-00` | The design must state the rules; the go remains the user's (Q-15). |
| ER moment finding (`ENHANCEMENT.md` A2) | MP4 with the documented prompts as one option | labelled keyframes are the normative path; the MP4 mode exists only for comparability with published numbers | Exact mapping to persisted frame timestamps (invariant 2); fps and media resolution are not documented for ER 2. |
| Code as Search Policies (`docs/code_as_search_policies.md`) execution | Python (async, `ctx.parallel`) or DSL or Search IR, run in an isolated sandbox (gVisor, Firecracker, WASM) | PolicyPy: a Python subset validated by an `ast` whitelist and run by an own tree-walking interpreter, synchronous with `ctx.parallel_map`; no `exec`; a broker-process mode only if the red team demands it | The reference machine is a MacBook (no gVisor or Firecracker); the source itself says an AST check is not a sandbox, so generated code is never executed by Python. |
| CaSP verification (source section 13) | LLM or search-based claim assessment | deterministic physics predicates over stored facts, evaluated against an independent gold implementation | Ground truth exists in this project; it removes circularity and judge noise. |
| CaSP evaluation (source section 16) | six baselines and an ablation table on public benchmarks | the same baselines plus B4 (the same primitives as one-call-per-turn tools) and an oracle arm, on a pre-registered task set over `bench-diverse` with one counted look | Separates "code versus tool calls" from "finer API" and "SDK gap" from "model gap". |
| CaSP skills and compiler (source sections 11, 12) | skill library with online learning; search policy compiler | offline gated skill library after the evaluation; compiler and Search IR only as a conditional spike | Test the thesis first; the source warns against free writes to the library. |

