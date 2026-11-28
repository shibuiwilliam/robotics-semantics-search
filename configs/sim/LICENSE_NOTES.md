# License notes for the simulation scenes and robot descriptors

Scope: `configs/sim/robots/**` and `configs/sim/scenes/**`. This is an engineering note, not
legal advice; the authoritative texts are the `LICENSE` files in the pinned checkout.

## MuJoCo Menagerie (pinned submodule)

- Path: `third_party/mujoco_menagerie` (git submodule, added by the orchestrator, task P1-00).
- Pinned commit: `79a68d43c43bf2a2b281495be4c0fe7759506db2`.
- Menagerie has **no single license**: each model directory carries its own `LICENSE`
  (the repository-level `LICENSE` file is the concatenation of those per-directory licenses,
  each introduced by `License for contents in the directory '<dir>/'`). Always check the
  directory of the model you use before shipping or redistributing it.

## Models used by the two MVP embodiments

| Menagerie dir | Used for | License (per `<dir>/LICENSE` and `<dir>/README.md`) | Copyright holder named in the file |
| :--- | :--- | :--- | :--- |
| `franka_emika_panda` | Franka Panda arm (`panda_nohand.xml`) and stock hand (`hand.xml`) | Apache License 2.0 | none named in the license file (standard Apache-2.0 text) |
| `universal_robots_ur5e` | UR5e arm (`ur5e.xml`) | BSD-3-Clause | Copyright 2018 ROS Industrial Consortium |
| `robotiq_2f85` | Robotiq 2F-85 gripper (`2f85.xml`) | BSD-2-Clause | Copyright (c) 2013, ROS-Industrial |

Each Menagerie README states the upstream of the model: the Franka Emika URDF description
(`franka_ros/franka_description`), the ROS-Industrial `universal_robot` `ur_e_description`, and
the ROS-Industrial `robotiq` 2F-85 visualization package, respectively.

## What this repository adds

- `configs/sim/robots/franka_panda.xml` and `configs/sim/robots/ur5e_2f85.xml` are **derived
  works** of `panda_nohand.xml` and `ur5e.xml`: the kinematic tree, inertials, defaults,
  materials and actuators are copied verbatim, with the documented edits listed in each file
  header (relative `meshdir`/asset paths into the checkout, MJCF `<attach>` of the stock hand /
  gripper, a table-height mount body, camera-mount and tool-centre-point sites, stock keyframe
  removed). They remain under the license of the file they are derived from (Apache-2.0 for the
  Panda file, BSD-3-Clause for the UR5e file); the copyright and license notices of the
  originals must be retained when redistributing. The 2F-85 and the Panda hand are **not**
  copied, they are attached from the checkout at load time.
- **No mesh or texture file is copied**: both robot files reference the Menagerie asset
  directories by relative path (`../../../third_party/mujoco_menagerie/<dir>/assets`). This is
  enforced by `tests/sim_smoke/test_scenes.py`.
- `configs/sim/scenes/*.xml` (floor, lights, table, objects, keyframes) and the `*.yaml`
  descriptors are original project files under the repository license.
- The asset directories to hash for the asset manifest (P1-05) are listed in each descriptor
  (`asset_dirs`).

## Not used

`franka_fr3`, `franka_fr3_v2` and `franka_fr3_duo` were evaluated and rejected: in the pinned
checkout none of them ships a hand or gripper (arm only, 7 position actuators, no finger
joints), whereas `franka_emika_panda` ships a working stock hand (`hand.xml`, tendon-coupled
fingers with one actuator).
