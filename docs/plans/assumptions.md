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

