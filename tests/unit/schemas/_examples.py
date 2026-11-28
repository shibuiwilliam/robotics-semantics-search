"""Realistic example payloads shared by the schema tests (plain dicts => also test coercion)."""

from __future__ import annotations

from typing import Any

EPISODE_ID = "01JD8Z3X6QK4M7N9P2R5T8V0WY"
SHA_A = "a" * 64
SHA_B = "b" * 64


def episode_data() -> dict[str, Any]:
    return {
        "episode_id": EPISODE_ID,
        "run_id": "run-2026-11-27-franka-pick",
        "mjcf_sha256": SHA_A,
        "asset_manifest_sha256": SHA_B,
        "menagerie_commit": "0123456789abcdef0123456789abcdef01234567",
        "mjcf_uri": "file:///data/lake/mjcf/franka_pick_0001.xml",
        "mujoco_version": "3.2.7",
        "platform": "darwin-arm64",
        "random_seed": 1234,
        "controller_id": "diffik_pick_place_v1",
        "controller_params": {"kp": 120.5, "waypoints": 4, "noise": True, "name": "nominal"},
        "policy_checkpoint_uri": None,
        "robot_model": "franka_emika_panda",
        "task_type": "pick_and_place",
        "object_mass_kg": 0.35,
        "surface_friction": 0.8,
        "gravity_mps2": 9.81,
        "ctrl_mode": "impedance",
        "lighting_preset": "default",
        "disturbance_force_n": 1.5,
        "duration_sec": 8.0,
        "task_success": False,
        "failure_mode": "slip",
        "total_energy_j": 142.7,
        "physics_stability_score": 0.93,
        "rendered": True,
    }


def sim_config_data() -> dict[str, Any]:
    return {
        "robot_model": "ur5e",
        "task_type": "pick_and_place",
        "ctrl_mode": "torque",
        "params": {
            "object_mass_kg": 0.5,
            "surface_friction": 0.6,
            "gravity_mps2": 9.81,
            "lighting_preset": "dim",
            "disturbance_force_n": 0.0,
        },
        "duration_sec": 8.0,
        "render_fps": 30,
        "render_width_px": 320,
        "render_height_px": 240,
        "camera_names": ["wrist_cam", "third_person_cam"],
    }


def segment_data() -> dict[str, Any]:
    return {
        "segment_id": f"{EPISODE_ID}:sliding_2s:0000",
        "episode_id": EPISODE_ID,
        "segment_type": "sliding_2s",
        "start_sec": 1.0,
        "end_sec": 3.0,
        "phase_label": None,
        "params": {
            "robot_model": "franka_emika_panda",
            "task_type": "pick_and_place",
            "object_mass_kg": 0.35,
            "surface_friction": 0.8,
            "gravity_mps2": 9.81,
            "ctrl_mode": "impedance",
            "lighting_preset": "default",
            "disturbance_force_n": 1.5,
            "task_success": False,
            "failure_mode": "slip",
            "physics_stability_score": 0.93,
        },
        "sensor_stats": {
            "peak_contact_force_n": 31.2,
            "mean_contact_force_n": 12.4,
            "max_joint_torque_ratio": 0.82,
            "peak_slip_velocity_mps": 0.04,
            "ee_path_length_m": 0.31,
            "jerk_rms_mps3": 85.0,
            "power_mean_w": 14.5,
            "sensor_snr_db": 32.5,
            "anomaly_score": 0.12,
            "torque_sat_ratio": 0.05,
            "segment_entropy": 0.62,
        },
        "auto_caption_en": "Franka grasps a 0.35 kg box and the object slips after a force spike.",
        "auto_caption_ja": "Frankaが0.35kgの箱を把持し、力覚スパイク後に滑った。",
        "caption_source": "template",
        "mjcf_entities": ["franka_emika_panda", "box_01", "table"],
        "event_sequence_tokens": "CONTACT_START FORCE_SPIKE_Z TANGENTIAL_SLIP",
        "sax_tokens_force": "abc bcd cde",
        "sax_tokens_slip": "aab abb bbc",
        "sax_tokens_torque": "FLAT_0",
        "sax_tokens_ee_vel": "def efg",
        "vectors": {
            "text_emb": [0.1, -0.2, 0.3, 0.4],
            "video_emb_wrist": None,
            "video_emb_third_person": None,
            "motion_sensor_emb_canonical": [0.5, 0.25, -0.75],
            "motion_sensor_emb_robot": None,
        },
        "uris": {
            "zarr_uri": f"file:///data/lake/episodes/{EPISODE_ID}/telemetry.zarr",
            "video_wrist_uri": None,
            "video_third_person_uri": None,
            "video_depth_uri": None,
        },
    }
