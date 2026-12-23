# 3. Assumptions in force
Proceed on these unless the user objects (they are not blockers).

| # | Assumption |
| :--- | :--- |
| A-1 | MVP embodiments: Franka arm (FR3 or Panda, whichever Menagerie ships with a working hand) and UR5e with a Robotiq 2F-85 gripper attached in MJCF — confirm names in the pinned Menagerie checkout. Legged robots are backlog. |
| A-2 | MVP tasks: `pick_and_place` and `lift_and_hold_with_disturbance`, driven by scripted parameterized controllers (no RL). |
| A-3 | Episodes ≈ 10 s (8–12 s), 500 Hz physics, cameras `wrist_cam` and `third_person_cam`, 320×240 @ 30 fps. |
| A-4 | Local-first (CLAUDE.md §2): no Docker, no API in Phases 0–2. API tier is first requested at `P3-06` (judge labels), budget default $5, user approval required. |
| A-5 | Menagerie vendored as a git submodule at a pinned commit (`third_party/mujoco_menagerie`). |
| A-6 | UI (Phase 4) is a dependency-free static page served by FastAPI; no Node toolchain. |
| A-7 | No commits/pushes unless the user asks. Suggested cadence: one commit per passed wave, one branch per phase. |
| A-8 | GitHub Actions CI (`P1-14`) is optional and only useful once the repo is pushed. |
| A-9 | Phase 7 targets `gemini-robotics-er-2-preview` (standard endpoint, Interactions API, `google-genai >= 2.9.0`) as documented on 2026-12-18; the streaming model and the Live API are not used. Facts and prices are those of `ENHANCEMENT.md` section 2 and change without notice. |
| A-10 | Token assumptions until the pilot measures them: 258 input tokens per 320x240 frame, 300 to 800 thought plus output tokens per request at `thinking_level` low. |
| A-11 | Paid calls are made only by the orchestrator after the user's approval; subagents develop against the ER mock and analyse stored records. |
| A-12 | Phase 7 agents act only in simulation; no real hardware is controlled. |
| A-13 | Phase 8 (CaSP) is read-only over the existing corpora (`bench-diverse` is the evaluation corpus, `bench-medium` and the tiny corpora for tests); it changes no document schema, manifest, `FEATURE_SPEC`, profile or served model. |
| A-14 | Phase 8 generators run on the mock and local tiers by default; the local tier is the pinned judge weights (Qwen2.5-7B-Instruct-4bit, greedy), so no download is needed. Tokens per second and latency are unmeasured until `P8-G0`. |
| A-15 | The source document `docs/code_as_search_policies.md` is a survey and proposal with a hypothetical SDK and vendor-reported numbers; no number of it is used as a target here. |
| A-16 | CaSP programs read stored facts only (catalog, annotation, ground truth, segment intervals, telemetry windows); they do not call ER and do not re-run detectors of the `pipeline/` layer. |

