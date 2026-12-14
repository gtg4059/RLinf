# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MDP terms for DROID abs-joint-pos kitchen fridge open-door.

Reuses pick_place DROID proprio / gripper actions. Success matches Arena
``OpenDoorTask``: joint travel past ``openness_threshold`` of the hinge range.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp import *  # noqa: F401,F403
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import ActionTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from rlinf.envs.isaaclab.tasks.open_fridge_kitchen.arm_target import (
    clip_coupling_effort,
    command_joint_velocity,
)
from rlinf.envs.isaaclab.tasks.open_fridge_kitchen.door import (
    compute_door_openness,
    door_hinge_angle_rad,
    door_reached_from_rest,
)
from rlinf.envs.isaaclab.tasks.open_fridge_kitchen.door_reward import (
    LEFT_FINGERTIP_OFFSET_M,
    RIGHT_FINGERTIP_OFFSET_M,
    hinge_handle_segment,
    quat_apply_wxyz,
)
from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.mdp import (  # noqa: F401
    BinaryJointPositionZeroToOneAction,
    BinaryJointPositionZeroToOneActionCfg,
    arm_joint_pos,
    arm_joint_vel,
    gripper_pos,
)

_FRIDGE_DOOR_JOINT = "fridge_door_joint"


class CommitAbsoluteJointPositionAction(JointPositionAction):
    """Absolute arm position, integrated as the CRI velocity.

    ``apply_actions`` stores the command-start arm position. The sent
    velocity is ``(target - q0) / physics_dt``, which is ``qd_cmd`` when
    the physics step is the CRI period. That velocity is written onto the
    arm before the step, and the velocity target is the same value.

    PhysX advances the joint angle with the velocity already on the joint.
    The drive target is applied as that step's final velocity, so the angle
    would otherwise move at the previous command. ``C(q, qd)`` at ``qd_cmd``
    is applied as a feed-forward effort so the drive holds that velocity and
    the integrated angle stays near ``q + qd_cmd * dt``.

    The arm position is not written after the physics step. Gripper and
    fridge joints are left unchanged. The stored CRI certificate is not
    recomputed.
    """

    def __init__(self, cfg: JointPositionActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._q_at_command: torch.Tensor | None = None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._q_at_command = None
        super().reset(env_ids)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._q_at_command = self._asset.data.joint_pos[:, self._joint_ids].clone()
        super().process_actions(actions)

    def apply_actions(self) -> None:
        q0 = self._q_at_command
        target = self.processed_actions
        if q0 is None or target.shape != q0.shape:
            self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
            return
        qd_cmd = command_joint_velocity(q0, target, float(self._env.physics_dt))
        # Stiffness is 0, so this position target does not pull the arm.
        # The step is the velocity integral.
        self._asset.set_joint_position_target(q0, joint_ids=self._joint_ids)
        self._asset.set_joint_velocity_target(qd_cmd, joint_ids=self._joint_ids)
        self._write_arm_velocity(qd_cmd)
        self._write_coupling_effort()

    def _write_arm_velocity(self, qd_cmd: torch.Tensor) -> None:
        """Write ``qd_cmd`` on the arm before the physics step."""
        view = getattr(self._asset, "root_physx_view", None)
        if view is None:
            return
        vel = self._asset.data.joint_vel
        vel[:, self._joint_ids] = qd_cmd
        indices = getattr(self._asset, "_ALL_INDICES", None)
        if indices is None:
            view.set_dof_velocities(vel)
        else:
            view.set_dof_velocities(vel, indices)

    def _write_coupling_effort(self) -> None:
        """Apply ``C(q, qd_cmd)`` so the drive holds the commanded velocity.

        Gravity is already off for this robot. This effort does not cancel
        gravity. It is clamped to the arm effort limit.
        """
        view = getattr(self._asset, "root_physx_view", None)
        sim_view = getattr(self._asset, "_physics_sim_view", None)
        if view is None or sim_view is None:
            return
        if not hasattr(sim_view, "update_articulations_kinematic"):
            return
        if not hasattr(view, "get_coriolis_and_centrifugal_compensation_forces"):
            return
        sim_view.update_articulations_kinematic()
        coriolis = view.get_coriolis_and_centrifugal_compensation_forces()
        effort = coriolis[:, self._joint_ids]
        limits = getattr(self._asset.data, "joint_effort_limits", None)
        if isinstance(limits, torch.Tensor) and limits.shape[-1] >= effort.shape[-1]:
            effort = clip_coupling_effort(effort, limits[:, self._joint_ids])
        self._asset.set_joint_effort_target(effort, joint_ids=self._joint_ids)


@configclass
class CommitAbsoluteJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for :class:`CommitAbsoluteJointPositionAction`."""

    class_type: type[ActionTerm] = CommitAbsoluteJointPositionAction


def _fridge_door_index(fridge, joint_name: str) -> int:
    names = list(fridge.data.joint_names)
    if joint_name in names:
        return names.index(joint_name)
    for i, name in enumerate(names):
        if "door" in name.lower() and "fridge" in name.lower():
            return i
    for i, name in enumerate(names):
        if "door" in name.lower():
            return i
    raise KeyError(
        f"Fridge door joint {joint_name!r} not in {names}. "
        "Expected Arena ``fridge_door_joint``."
    )


def _body_index(asset, needles: tuple[str, ...]) -> int | None:
    names = [str(name).lower() for name in asset.body_names]
    for needle in needles:
        for index, name in enumerate(names):
            if needle in name:
                return index
    return None


def _body_point(robot, index: int, offset: tuple[float, float, float]) -> torch.Tensor:
    """World position of a point fixed in one body frame."""
    positions = robot.data.body_pos_w[:, index, :]
    quats = getattr(robot.data, "body_quat_w", None)
    local = positions.new_tensor(offset).expand(positions.shape[0], 3)
    if quats is None:
        return positions + local
    return positions + quat_apply_wxyz(quats[:, index, :], local)


def _gripper_position(robot) -> torch.Tensor:
    """World position of the grasp, at the middle of the two fingertip ends.

    Each offset is the outer face of that finger's pad. Averaging the two
    puts the query between the fingertips, so a pad on the handle bar is
    within a few centimeters of the bar centerline.
    """
    left = _body_index(robot, ("left_inner_finger", "left_finger"))
    right = _body_index(robot, ("right_inner_finger", "right_finger"))
    if left is not None and right is not None:
        return 0.5 * (
            _body_point(robot, left, LEFT_FINGERTIP_OFFSET_M)
            + _body_point(robot, right, RIGHT_FINGERTIP_OFFSET_M)
        )
    positions = robot.data.body_pos_w
    index = _body_index(
        robot, ("panda_hand", "panda_link8", "gripper", "tool0", "wrist")
    )
    if index is None:
        index = 0
    return positions[:, index, :]


def _fridge_door_pose(
    env: ManagerBasedRLEnv,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """World pose of the fridge-door link, or None when the body is missing."""
    fridge = env.scene["fridge"]
    index = _body_index(fridge, ("refrigerator032_fridge_door",))
    if index is None:
        return None
    pos = fridge.data.body_pos_w[:, index, :]
    quat = getattr(fridge.data, "body_quat_w", None)
    if quat is None:
        return None
    return pos, quat[:, index, :]


def fridge_handle_reach(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Gripper position and the hinged handle bar, shape ``(N, 9)``.

    Columns are gripper xyz, bar start xyz, bar end xyz. The bar is
    ``fridge_door_handle_main`` expressed in the door link and moved by the
    live hinge pose. If that link is missing, the segment copies the gripper
    so the distance stays zero and no approach reward is invented.
    """
    del asset_cfg
    robot = env.scene["robot"]
    gripper = _gripper_position(robot)
    pose = _fridge_door_pose(env)
    if pose is None:
        return torch.cat([gripper, gripper, gripper], dim=-1)
    start, end = hinge_handle_segment(*pose)
    return torch.cat([gripper, start, end], dim=-1)


def fridge_door_openness(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("fridge"),
    joint_name: str = _FRIDGE_DOOR_JOINT,
) -> torch.Tensor:
    """Fraction of the fridge door hinge range (0 = closed)."""
    fridge = env.scene[asset_cfg.name]
    idx = _fridge_door_index(fridge, joint_name)
    pos = fridge.data.joint_pos[:, idx]
    lower = fridge.data.soft_joint_pos_limits[:, idx, 0]
    upper = fridge.data.soft_joint_pos_limits[:, idx, 1]
    return compute_door_openness(pos, lower, upper)


def fridge_door_angle_rad(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("fridge"),
    joint_name: str = _FRIDGE_DOOR_JOINT,
) -> torch.Tensor:
    """Hinge radians past the closed soft limit. Not a fraction of the span."""
    fridge = env.scene[asset_cfg.name]
    idx = _fridge_door_index(fridge, joint_name)
    pos = fridge.data.joint_pos[:, idx]
    lower = fridge.data.soft_joint_pos_limits[:, idx, 0]
    return door_hinge_angle_rad(pos, lower)


def fridge_door_reached(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("fridge"),
    joint_name: str = _FRIDGE_DOOR_JOINT,
    rest_openness: float = 0.0,
    min_openness_change: float = 0.05,
) -> torch.Tensor:
    """Arena reach: fridge door moved from rest (``min_openness_change``)."""
    return door_reached_from_rest(
        fridge_door_openness(env, asset_cfg, joint_name),
        rest_openness=rest_openness,
        min_openness_change=min_openness_change,
    )


def fridge_door_is_open(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("fridge"),
    joint_name: str = _FRIDGE_DOOR_JOINT,
    openness_threshold: float = 0.2,
) -> torch.Tensor:
    """Arena ``OpenDoorTask`` success: openness > ``openness_threshold``."""
    return fridge_door_openness(env, asset_cfg, joint_name) > openness_threshold


def reset_fridge_door(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("fridge"),
    joint_name: str = _FRIDGE_DOOR_JOINT,
    reset_openness: float = 0.0,
) -> None:
    """Close (or partially open) the fridge door on reset."""
    fridge = env.scene[asset_cfg.name]
    ids = torch.as_tensor(
        env_ids, device=fridge.data.joint_pos.device, dtype=torch.long
    )
    if int(ids.numel()) == 0:
        return
    idx = _fridge_door_index(fridge, joint_name)
    lower = fridge.data.soft_joint_pos_limits[ids, idx, 0]
    upper = fridge.data.soft_joint_pos_limits[ids, idx, 1]
    target = lower + float(reset_openness) * (upper - lower)
    joint_pos = fridge.data.joint_pos[ids].clone()
    joint_vel = torch.zeros_like(joint_pos)
    joint_pos[:, idx] = target
    fridge.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=ids)
