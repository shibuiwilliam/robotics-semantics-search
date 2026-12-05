# Deviations from IDEATION.md (§12)

Part of the RoboSearch specification: [CLAUDE.md](../../CLAUDE.md) is the entry point and [README.md](README.md) maps every section. Section numbers are those of CLAUDE.md, so a reference such as "CLAUDE.md §4.6" resolves to the same number here; numbers that are not in this file (for example §8) refer to CLAUDE.md or to another spec file.

## 12. Deviations from `IDEATION.md` (rationale for reviewers)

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
