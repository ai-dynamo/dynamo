# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the MuJoCo Panda Lift task with RoboLab's Cosmos3Client."""

import hashlib
import time

import numpy as np
import robosuite
import torch
from robosuite.controllers import (
    load_composite_controller_config,
    load_part_controller_config,
)

CAMERAS = {
    "wrist_cam": "robot0_eye_in_hand",
    "over_shoulder_left_camera": "agentview",
    "over_shoulder_right_camera": "sideview",
}


def make_lift(seed, steps, control_hz=15):
    config = load_composite_controller_config(robot="Panda")
    arm = load_part_controller_config(default_controller="JOINT_POSITION")
    arm.update(input_type="absolute", gripper={"type": "GRIP"})
    config["body_parts"]["right"] = arm
    np.random.seed(seed)
    return robosuite.make(
        "Lift",
        robots="Panda",
        controller_configs=config,
        control_freq=control_hz,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        reward_shaping=False,
        seed=seed,
        horizon=steps,
        hard_reset=False,
    )


def observation(env, obs):
    images = {}
    for name, camera in CAMERAS.items():
        rgb = env.sim.render(width=640, height=360, camera_name=camera)
        # RoboLab expects upright images with a leading environment dimension.
        images[name] = torch.from_numpy(rgb[::-1].copy()).unsqueeze(0)
    joints = env.robots[0].get_robot_joint_positions().astype(np.float32)
    # Each Panda finger travels 4 cm. DROID reports 1 for a closed gripper.
    closed = np.clip(1 - np.abs(obs["robot0_gripper_qpos"]).sum() / 0.08, 0, 1)
    gripper = np.array([closed], dtype=np.float32)
    return {
        "image_obs": images,
        "proprio_obs": {
            "arm_joint_pos": torch.from_numpy(joints).unsqueeze(0),
            "gripper_pos": torch.from_numpy(gripper).unsqueeze(0),
        },
    }


def rollout(env, client, steps, *, episode=0, start_barrier=None):
    metadata = client.client.server_metadata
    # The native Cosmos server sends an empty metadata map.
    if metadata and metadata.get("action_space") != "joint_position":
        raise ValueError(f"Expected a joint-position DROID policy, got {metadata}")
    instruction = "Pick up the cube."
    client.prepare_episode(episode, instruction)
    obs = env.reset()
    initial_height = float(obs["cube_pos"][2])
    initial_joints = env.robots[0].get_robot_joint_positions().copy()
    max_joint_change = 0.0
    max_height = initial_height
    chunks = []
    for step in range(steps):
        raw = observation(env, obs)
        if step == 0:
            if start_barrier is not None:
                start_barrier.wait()
            started = time.monotonic()
        start = time.monotonic()
        action = client.infer(raw, instruction, env_id=0)["action"]
        latency = time.monotonic() - start
        # Read the pinned client's actual cursor after infer() so short chunks
        # or a changed replan interval are visible in the report.
        if client._counters[0] == 1:
            chunk = client._chunks[0]
            if (
                chunk.ndim != 2
                or chunk.shape[1] != 8
                or chunk.dtype.kind != "f"
                or not np.isfinite(chunk).all()
            ):
                raise ValueError(
                    "Expected a finite floating-point DROID [horizon, 8] action chunk"
                )
            chunks.append(
                {
                    "at_step": step,
                    "shape": list(chunk.shape),
                    "postprocessed_action_sha256": hashlib.sha256(
                        chunk.tobytes()
                    ).hexdigest(),
                    "client_infer_s": latency,
                    "start_s": start,
                }
            )
        command = action.copy()
        command[-1] = 1.0 if action[-1] > 0.5 else -1.0
        obs, reward, done, _ = env.step(command)
        joint_delta = env.robots[0].get_robot_joint_positions() - initial_joints
        max_joint_change = max(max_joint_change, float(np.abs(joint_delta).max()))
        max_height = max(max_height, float(obs["cube_pos"][2]))
        if done or reward > 0:
            break
    return {
        "task": "robosuite/Lift",
        "robosuite_version": robosuite.__version__,
        "metadata": metadata,
        "steps": step + 1,
        "start_s": started,
        "end_s": time.monotonic(),
        "open_loop_horizon": client.open_loop_horizon,
        "success": bool(reward > 0),
        "max_cube_rise_m": max_height - initial_height,
        "max_joint_displacement_rad": max_joint_change,
        "chunks": chunks,
    }
