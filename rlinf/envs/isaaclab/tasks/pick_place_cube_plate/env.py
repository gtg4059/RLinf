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

"""RLinf wrapper for the DROID cube→bowl Isaac Lab task (Arena maple table)."""

from __future__ import annotations

import os
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv
from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.hold import (
    apply_hold_actions,
    clone_obs,
    overwrite_frozen_obs,
    update_hold_actions,
)
from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.isaac_reset import (
    isaac_reset_row_ids,
    merge_hold_row_ids,
    set_chunk_hold,
    zero_paused_reward,
    zero_rows,
)

GYM_ID = "Isaac-PickPlace-Cube-Plate-Droid-AbsJointPos-v0"

# DROID RLDS observation cameras:
#   exterior_image_1_left, exterior_image_2_left, wrist_image_left
# See https://droid-dataset.github.io/droid/the-droid-dataset
_DEFAULT_MAIN_IMAGE_KEYS = (
    "external_camera",
    "exterior_image_1_left",
    "table_cam",
    "external_cam",
    "main_cam",
)
_DEFAULT_EXTERIOR2_IMAGE_KEYS = (
    "external_camera_2",
    "exterior_image_2_left",
    "external_cam_2",
)
_DEFAULT_WRIST_IMAGE_KEYS = (
    "wrist_camera",
    "wrist_cam",
    "wrist_image_left",
    "wrist_cam_left",
)
_DEFAULT_JOINT_KEYS = (
    "joint_pos",
    "arm_joint_pos",
    "joint_position",
)
_DEFAULT_JOINT_VEL_KEYS = (
    "joint_vel",
    "arm_joint_vel",
    "joint_velocity",
)
_DEFAULT_GRIPPER_KEYS = (
    "gripper_pos",
    "gripper_position",
)
_DEFAULT_EVAL_IMAGE_KEYS = (
    "eval_camera",
)


def _as_batched_tensor(value: Any, device: torch.device) -> torch.Tensor:
    if isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value.copy())
    elif isinstance(value, torch.Tensor):
        tensor = value
    else:
        tensor = torch.as_tensor(value)
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    return tensor.to(device=device)


def _lookup_first(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _lookup_image(
    image_src: dict[str, Any], keys: tuple[str, ...]
) -> Any:
    """Lookup an image key, including Arena ``*_rgb`` suffixes."""
    image = _lookup_first(image_src, keys)
    if image is None:
        image = _lookup_first(image_src, tuple(f"{k}_rgb" for k in keys))
    return image


def _select_policy_main_image(
    main_t: torch.Tensor,
    exterior2_t: torch.Tensor | None,
    use_exterior2: torch.Tensor | None,
) -> torch.Tensor:
    """Pick the OpenPI base image, matching DROID RLDS 50:50 exterior sampling.

    ``use_exterior2`` is a per-env bool mask. Physical ``exterior2_t`` is left
    unchanged for logging; only the policy ``main_images`` slot is swapped.
    """
    if use_exterior2 is None or exterior2_t is None:
        return main_t
    mask = use_exterior2.reshape(-1).bool()
    if main_t.shape != exterior2_t.shape:
        return main_t
    if main_t.dim() == 3:
        return exterior2_t if bool(mask[0]) else main_t
    view_shape = (main_t.shape[0],) + (1,) * (main_t.dim() - 1)
    return torch.where(mask.view(view_shape), exterior2_t, main_t)


def wrap_droid_obs(
    obs: dict[str, Any],
    *,
    num_envs: int,
    device: torch.device,
    task_description: str,
    main_image_keys: tuple[str, ...] = _DEFAULT_MAIN_IMAGE_KEYS,
    exterior2_image_keys: tuple[str, ...] = _DEFAULT_EXTERIOR2_IMAGE_KEYS,
    wrist_image_keys: tuple[str, ...] = _DEFAULT_WRIST_IMAGE_KEYS,
    joint_keys: tuple[str, ...] = _DEFAULT_JOINT_KEYS,
    joint_vel_keys: tuple[str, ...] = _DEFAULT_JOINT_VEL_KEYS,
    gripper_keys: tuple[str, ...] = _DEFAULT_GRIPPER_KEYS,
    eval_image_keys: tuple[str, ...] = _DEFAULT_EVAL_IMAGE_KEYS,
    use_exterior2: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Map DROID / Arena-style Isaac Lab obs to RLinf canonical keys.

    Emits the three DROID RLDS cameras:
    ``main_images`` (policy base: exterior_1, or exterior_2 when sampled),
    ``extra_view_images`` (physical exterior_2 as ``[N, 1, H, W, C]``), and
    ``wrist_images``.
    """
    policy = obs.get("policy", obs)
    camera_obs = obs.get("camera_obs", {})
    image_src = {**camera_obs, **policy}

    main_image = _lookup_image(image_src, main_image_keys)
    exterior2_image = _lookup_image(image_src, exterior2_image_keys)
    wrist_image = _lookup_image(image_src, wrist_image_keys)
    eval_image = _lookup_image(image_src, eval_image_keys)
    if main_image is None:
        raise KeyError(
            "Missing DROID exterior_image_1_left / main camera in Isaac Lab obs. "
            f"Tried keys={main_image_keys}. Available={list(image_src.keys())}"
        )

    state = policy.get("state")
    if state is not None:
        states = _as_batched_tensor(state, device).float()
    else:
        joint = _lookup_first(policy, joint_keys)
        gripper = _lookup_first(policy, gripper_keys)
        if joint is None or gripper is None:
            raise KeyError(
                "Missing DROID proprioception. Provide `state` (8,) or "
                f"joint keys={joint_keys} and gripper keys={gripper_keys}. "
                f"Available={list(policy.keys())}"
            )
        joint_t = _as_batched_tensor(joint, device).float()
        gripper_t = _as_batched_tensor(gripper, device).float()
        if gripper_t.dim() == 1:
            gripper_t = gripper_t.unsqueeze(-1)
        if gripper_t.shape[-1] != 1:
            gripper_t = gripper_t.reshape(gripper_t.shape[0], -1)[:, :1]
        states = torch.cat([joint_t, gripper_t], dim=-1)

    if states.shape[-1] != 8:
        raise ValueError(
            f"DROID state must be 8-D (joint7+gripper1), got shape {tuple(states.shape)}"
        )

    main_t = _as_batched_tensor(main_image, device)
    exterior2_t = (
        _as_batched_tensor(exterior2_image, device)
        if exterior2_image is not None
        else None
    )
    env_obs: dict[str, Any] = {
        "main_images": _select_policy_main_image(main_t, exterior2_t, use_exterior2),
        "states": states,
        "task_descriptions": [task_description] * num_envs,
        "extra_view_images": None,
        "exterior2_images": None,
        "wrist_images": None,
        "joint_vel": None,
        "cri": None,
    }
    joint_vel = _lookup_first(policy, joint_vel_keys)
    if joint_vel is not None:
        env_obs["joint_vel"] = _as_batched_tensor(joint_vel, device).float()
    if wrist_image is not None:
        env_obs["wrist_images"] = _as_batched_tensor(wrist_image, device)
    if exterior2_t is not None:
        # Flat 4D for still/video logging; 5D for multi-view pipelines.
        env_obs["exterior2_images"] = exterior2_t
        if exterior2_t.dim() == 4:
            env_obs["extra_view_images"] = exterior2_t.unsqueeze(1)
        else:
            env_obs["extra_view_images"] = exterior2_t
    # Optional third-person viewer (not a DROID dataset camera).
    if eval_image is not None:
        env_obs["eval_images"] = _as_batched_tensor(eval_image, device)
    return env_obs


def _as_traj_tensor(value: Any) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.dim() == 0:
        tensor = tensor.unsqueeze(0)
    return tensor


def build_traj_info(
    *,
    states: torch.Tensor | None,
    actions: Any = None,
    action_raw: Any = None,
    cri: torch.Tensor | None = None,
    cri_request: torch.Tensor | None = None,
    cri_ovf: torch.Tensor | None = None,
    cri_hit: torch.Tensor | None = None,
    cri_rewind: torch.Tensor | None = None,
    qd_req: torch.Tensor | None = None,
    qd_used: torch.Tensor | None = None,
    joint_vel: torch.Tensor | None = None,
    door_openness: torch.Tensor | None = None,
    handle_reach: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Per-step robot / CRI arrays aligned with a RecordVideo frame.

    ``cri`` is this-tick measured ``cri_pre`` before a spawn rewind.
    ``action`` is the command sent to Isaac. ``action_raw`` is the policy
    target before the CRI command filter. ``cri_request`` is the CRI of
    that requested joint velocity.
    """
    del cri_ovf
    traj: dict[str, torch.Tensor] = {}
    if states is not None:
        state_t = _as_traj_tensor(states)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)
        traj["states"] = state_t
        traj["q"] = state_t[..., :7]
        if state_t.shape[-1] > 7:
            traj["gripper"] = state_t[..., 7:8]
    if actions is not None:
        action_t = _as_traj_tensor(actions)
        if action_t.dim() == 1:
            action_t = action_t.unsqueeze(0)
        traj["action"] = action_t
    if action_raw is not None:
        raw_t = _as_traj_tensor(action_raw)
        if raw_t.dim() == 1:
            raw_t = raw_t.unsqueeze(0)
        traj["action_raw"] = raw_t
    if cri is not None:
        cri_t = _as_traj_tensor(cri)
        if cri_t.dim() == 1:
            cri_t = cri_t.unsqueeze(0)
        traj["cri"] = cri_t
    if cri_request is not None:
        request_t = _as_traj_tensor(cri_request)
        if request_t.dim() == 1:
            request_t = request_t.unsqueeze(0)
        traj["cri_request"] = request_t
    if cri_hit is not None:
        traj["cri_hit"] = _as_traj_tensor(cri_hit).reshape(-1)
    if cri_rewind is not None:
        traj["cri_rewind"] = _as_traj_tensor(cri_rewind).reshape(-1)
    if qd_req is not None:
        traj["qd_req"] = _as_traj_tensor(qd_req)
    if qd_used is not None:
        traj["qd_used"] = _as_traj_tensor(qd_used)
    if joint_vel is not None:
        qd_t = _as_traj_tensor(joint_vel)
        if qd_t.dim() == 1:
            qd_t = qd_t.unsqueeze(0)
        traj["qd"] = qd_t
    if door_openness is not None:
        traj["door_openness"] = _as_traj_tensor(door_openness).reshape(-1)
    if handle_reach is not None:
        reach_t = _as_traj_tensor(handle_reach)
        if reach_t.dim() == 1:
            reach_t = reach_t.unsqueeze(0)
        traj["handle_reach"] = reach_t
    return traj


def register_pick_place_cube_plate_env() -> str:
    """Register the Isaac Lab gym id if it is not already present."""
    if GYM_ID not in gym.envs.registry:
        gym.register(
            id=GYM_ID,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": (
                    "rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env_cfg:"
                    "PickPlaceCubePlateEnvCfg"
                ),
            },
        )
    return GYM_ID


class IsaaclabPickPlaceCubePlateEnv(IsaaclabBaseEnv):
    """Cube-on-plate pick-and-place with DROID abs joint-pos actions."""

    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
    ):
        init_params = cfg.init_params
        self._main_image_keys = tuple(
            init_params.get("main_image_keys", _DEFAULT_MAIN_IMAGE_KEYS)
        )
        self._exterior2_image_keys = tuple(
            init_params.get("exterior2_image_keys", _DEFAULT_EXTERIOR2_IMAGE_KEYS)
        )
        self._wrist_image_keys = tuple(
            init_params.get("wrist_image_keys", _DEFAULT_WRIST_IMAGE_KEYS)
        )
        self._joint_keys = tuple(init_params.get("joint_keys", _DEFAULT_JOINT_KEYS))
        self._joint_vel_keys = tuple(
            init_params.get("joint_vel_keys", _DEFAULT_JOINT_VEL_KEYS)
        )
        self._gripper_keys = tuple(
            init_params.get("gripper_keys", _DEFAULT_GRIPPER_KEYS)
        )
        # One run_cri_filter per command. The arm target is q + qd_cmd * dt.
        # Before each physics substep the arm velocity is qd_cmd. After the
        # control step the arm pose is that prediction. The observation that
        # carries the pose also carries its certificate. Reset stays at CRI 0.
        self._compute_cri = bool(init_params.get("compute_cri", True))
        self._cri_filter = bool(init_params.get("cri_filter", True))
        self._cri_limit = float(init_params.get("cri_limit", 0.96))
        # 0 leaves the DLL velocity. 0.1 sends that velocity at 10% when the
        # certificate is still at or above cri_limit. The filter must be on.
        self._cri_hard_scale = float(init_params.get("cri_hard_scale", 0.0))
        # False: keep the DLL certificate. True: AtMotionState on a sent
        # velocity that is not the DLL velocity, including the 10% cut.
        self._cri_post_recompute = bool(init_params.get("cri_post_recompute", True))
        self._cbf_alpha = float(init_params.get("cbf_alpha", 0.02))
        self._cri_filter_enabled = bool(init_params.get("cri_filter_enabled", False))
        native_lib = init_params.get("cri_native_lib_root", None)
        self._cri_native_lib_root = None if native_lib in (None, "") else str(native_lib)
        self._cert_q = None
        self._cert_qd = None
        self._cert_rows = None
        self._cert_cri = None
        self._cert_cri_request = None
        self._cri_penalty_weight = float(init_params.get("cri_penalty_weight", -0.02))
        # One charge on each spawn rewind. Hard mode still zeros the dense
        # barrier above; this cost stays.
        self._cri_rewind_penalty = float(init_params.get("cri_rewind_penalty", 0.0))
        self._cri_penalty_limit = float(init_params.get("cri_penalty_limit", 0.96))
        self._cri_penalty_sigma = float(init_params.get("cri_penalty_sigma", 20.0))
        self._cri_ovf_threshold = float(init_params.get("cri_ovf_threshold", 2.0))
        self._cri_ovf_termination_enabled = bool(
            init_params.get("cri_ovf_termination_enabled", False)
        )
        # CRI at the limit rewinds the arm to the last scene-reset pose.
        # The episode clock keeps running. The horizon reset is unchanged.
        self._cri_boundary_rewind = bool(
            init_params.get("cri_boundary_rewind", False)
        )
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.rewards import (
            cri_exceed_settings,
        )

        # soft: slow the arm near the limit and add the barrier penalty.
        # hard: rewind, and do not add that penalty.
        # reset: end the attempt and restore the scene. Reward stays 0.
        # Unset keeps the flags.
        (
            self._cri_exceed_mode,
            self._cri_boundary_rewind,
            self._cri_ovf_termination_enabled,
            self._cri_penalty_weight,
        ) = cri_exceed_settings(
            init_params.get("cri_exceed_mode", None),
            boundary_rewind=self._cri_boundary_rewind,
            termination=self._cri_ovf_termination_enabled,
            penalty_weight=self._cri_penalty_weight,
        )
        term_threshold = init_params.get("cri_ovf_term_threshold", None)
        self._cri_ovf_term_threshold = float(
            self._cri_penalty_limit
            if term_threshold is None
            else term_threshold
        )
        term_penalty = init_params.get("cri_ovf_term_penalty", None)
        if term_penalty is None:
            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.rewards import (
                cri_ovf_termination_step_penalty,
            )

            self._cri_ovf_term_penalty = cri_ovf_termination_step_penalty()
        else:
            self._cri_ovf_term_penalty = float(term_penalty)
        # Flat charge on a chunk that crosses the limit. 0 leaves that
        # chunk's reward unchanged. Unlike the termination penalty, the
        # attempt keeps running.
        self._cri_chunk_penalty = float(init_params.get("cri_chunk_penalty", 0.0))
        # Soft mode otherwise pulls the arm toward the current joints.
        # Leave this on unless the sampled command itself must be executed.
        self._cri_soft_arm_limit = bool(
            init_params.get("cri_soft_arm_limit", True)
        )
        self._time_penalty_weight = float(init_params.get("time_penalty_weight", 0.0))
        # -0.05 * ||a_t - a_{t-1}||^2. 0 leaves the command unsmoothed.
        self._action_rate_weight = float(init_params.get("action_rate_weight", 0.0))
        # True: the living cost runs through the timeout, after the open too.
        self._time_penalty_until_horizon = bool(
            init_params.get("time_penalty_until_horizon", False)
        )
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.constants import (
            DROID_CONTROL_DT,
        )

        self._cri_step_dt = float(init_params.get("cri_step_dt", DROID_CONTROL_DT))
        self._cri_solver = None
        self._cri_obs_cache = None
        self._cri_first_obs = None
        self._last_q = None
        self._cri_solve_count = 0
        self._cri_step_count = 0
        self._last_task_success = None
        self._last_cri_ovf_term = None
        self._last_cri_live = None
        self._last_time_penalty = None
        # Match openpi DROID RLDS: sample one exterior view per episode
        # (tf.random.uniform() > 0.5 in droid_rlds_dataset.restructure).
        self._sample_exterior_camera = bool(
            init_params.get("sample_exterior_camera", False)
        )
        self._sample_exterior_camera_prob = float(
            init_params.get("sample_exterior_camera_prob", 0.5)
        )
        # False: Isaac Lab resets done envs inside step(); RLinf keeps the
        # 450-step cycle so pick-place can succeed more than once.
        # True: freeze leftover steps (no Isaac reset) until bootstrap reset.
        self._hold_after_done = bool(init_params.get("hold_after_done", False))
        super().__init__(
            cfg,
            num_envs,
            seed_offset,
            total_num_processes,
            worker_info,
        )
        self._exterior_rng = torch.Generator()
        self._exterior_rng.manual_seed(int(self.seed))
        self._use_exterior2 = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._cri_rewind_count = (
            torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            if self._cri_boundary_rewind
            else None
        )
        self._cri_rewind_penalty_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._frozen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._hold_actions = None
        self._hold_obs = None
        self._success_count = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._cri_ovf_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._cri_penalty_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._cri_ovf_term_count = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._time_penalty_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._action_rate_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._filter_qd_req_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._filter_qd_used_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._filter_keep_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._filter_steps = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._dll_sim_q_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._dll_sim_q_max = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._dll_sim_qd_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._dll_sim_qd_max = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._dll_sim_steps = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._dll_sim_qd_steps = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._prev_action = None
        self._prev_action_valid = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._last_action_rate = None
        self._chunk_hold = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._chunk_hold_actions = None
        # Steps after a success reset, still inside the chunk that caused it.
        # Those actions were planned for the previous episode. Reward stays 0
        # until the next policy chunk starts a fresh attempt.
        self._post_success_gap = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._reward_pause = self._post_success_gap
        self._init_cri_buffers()

    def _hand_left_scene_mask(self) -> torch.Tensor | None:
        """Rows that should end and reset because the hand left the scene.

        The fridge task overrides this. Other tasks keep the attempt.
        """
        return None

    def _augment_step_reward(
        self,
        step_reward: torch.Tensor,
        terminations: torch.Tensor,
        was_frozen: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Task-specific reward added after the shared CRI and time penalty.

        The default keeps the Isaac reward. Subclasses may add a bonus and
        set ``terminations`` so ``hold_after_done`` freezes the rest of the
        horizon. ``dones`` is built from the returned terminations, which is
        what cuts GAE.
        """
        del was_frozen
        return step_reward, terminations

    def _apply_timeout_failure_penalty(
        self,
        step_reward: torch.Tensor,
        truncations: torch.Tensor,
    ) -> torch.Tensor:
        """Optional one-shot penalty once ``elapsed_steps`` hits the horizon.

        The default adds nothing. A subclass charges it only for an episode
        that never opened. ``truncations`` is the mask after this step's
        elapsed increment, including a cutoff that is not a full horizon.
        """
        del truncations
        return step_reward

    def chunk_step(self, chunk_actions):
        """Start the next policy chunk as a new episode after a success reset.

        The leftover of the chunk that opened the door is not part of this
        episode. Hold is cleared so the new chunk is the first action, the
        same way a reset starts training.
        """
        self._post_success_gap.zero_()
        self._reward_pause = self._post_success_gap
        self._chunk_hold.zero_()
        self._chunk_hold_actions = None
        return super().chunk_step(chunk_actions)

    def _reset_metrics(self, env_idx=None):
        super()._reset_metrics(env_idx)
        if getattr(self, "_success_count", None) is None:
            return
        if env_idx is not None:
            ids = torch.as_tensor(env_idx, device=self.device).reshape(-1)
            self._success_count.index_fill_(0, ids, 0.0)
            if getattr(self, "_cri_ovf_sum", None) is not None:
                self._cri_ovf_sum.index_fill_(0, ids, 0.0)
                self._cri_penalty_sum.index_fill_(0, ids, 0.0)
            if getattr(self, "_cri_ovf_term_count", None) is not None:
                self._cri_ovf_term_count.index_fill_(0, ids, 0.0)
            if getattr(self, "_time_penalty_sum", None) is not None:
                self._time_penalty_sum.index_fill_(0, ids, 0.0)
            if getattr(self, "_action_rate_sum", None) is not None:
                self._action_rate_sum.index_fill_(0, ids, 0.0)
            if getattr(self, "_filter_steps", None) is not None:
                self._filter_qd_req_sum.index_fill_(0, ids, 0.0)
                self._filter_qd_used_sum.index_fill_(0, ids, 0.0)
                self._filter_keep_sum.index_fill_(0, ids, 0.0)
                self._filter_steps.index_fill_(0, ids, 0.0)
            if getattr(self, "_dll_sim_steps", None) is not None:
                self._dll_sim_q_sum.index_fill_(0, ids, 0.0)
                self._dll_sim_q_max.index_fill_(0, ids, 0.0)
                self._dll_sim_qd_sum.index_fill_(0, ids, 0.0)
                self._dll_sim_qd_max.index_fill_(0, ids, 0.0)
                self._dll_sim_steps.index_fill_(0, ids, 0.0)
                self._dll_sim_qd_steps.index_fill_(0, ids, 0.0)
            if getattr(self, "_prev_action_valid", None) is not None:
                self._prev_action_valid.index_fill_(0, ids, False)
            if getattr(self, "_cri_rewind_count", None) is not None:
                self._cri_rewind_count.index_fill_(0, ids, 0.0)
            if getattr(self, "_cri_rewind_penalty_sum", None) is not None:
                self._cri_rewind_penalty_sum.index_fill_(0, ids, 0.0)
            return
        self._success_count.zero_()
        if getattr(self, "_cri_ovf_sum", None) is not None:
            self._cri_ovf_sum.zero_()
            self._cri_penalty_sum.zero_()
        if getattr(self, "_cri_ovf_term_count", None) is not None:
            self._cri_ovf_term_count.zero_()
        if getattr(self, "_time_penalty_sum", None) is not None:
            self._time_penalty_sum.zero_()
        if getattr(self, "_action_rate_sum", None) is not None:
            self._action_rate_sum.zero_()
        if getattr(self, "_filter_steps", None) is not None:
            self._filter_qd_req_sum.zero_()
            self._filter_qd_used_sum.zero_()
            self._filter_keep_sum.zero_()
            self._filter_steps.zero_()
        if getattr(self, "_dll_sim_steps", None) is not None:
            self._dll_sim_q_sum.zero_()
            self._dll_sim_q_max.zero_()
            self._dll_sim_qd_sum.zero_()
            self._dll_sim_qd_max.zero_()
            self._dll_sim_steps.zero_()
            self._dll_sim_qd_steps.zero_()
        if getattr(self, "_prev_action_valid", None) is not None:
            self._prev_action_valid.zero_()
        if getattr(self, "_cri_rewind_count", None) is not None:
            self._cri_rewind_count.zero_()
        if getattr(self, "_cri_rewind_penalty_sum", None) is not None:
            self._cri_rewind_penalty_sum.zero_()

    def _make_env_function(self):
        num_envs = int(self.cfg.init_params.num_envs)
        seed = int(self.seed)
        env_id = self.isaaclab_env_id
        table_cam = getattr(self.cfg.init_params, "table_cam", None)
        wrist_cam = getattr(self.cfg.init_params, "wrist_cam", None)
        eval_cam = getattr(self.cfg.init_params, "eval_cam", None)
        episode_length_s = getattr(self.cfg.init_params, "episode_length_s", None)
        sim_dt = getattr(self.cfg.init_params, "sim_dt", None)
        decimation = getattr(self.cfg.init_params, "decimation", None)

        def make_env_isaaclab():
            import os

            # Force headless to avoid GLX errors in worker subprocesses.
            os.environ.pop("DISPLAY", None)

            from isaaclab.app import AppLauncher

            sim_app = AppLauncher(headless=True, enable_cameras=True).app

            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.scene_guard import (
                harden_isaac_scene,
                prepare_isaac_render,
            )

            maple_usd = prepare_isaac_render()

            # Local import: env_cfg pulls Isaac Lab and requires AppLauncher first.
            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env_cfg import (
                PickPlaceCubePlateEnvCfg,
            )

            if env_id not in gym.envs.registry:
                gym.register(
                    id=env_id,
                    entry_point="isaaclab.envs:ManagerBasedRLEnv",
                    disable_env_checker=True,
                    kwargs={
                        "env_cfg_entry_point": (
                            "rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env_cfg:"
                            "PickPlaceCubePlateEnvCfg"
                        ),
                    },
                )
            isaac_env_cfg = PickPlaceCubePlateEnvCfg()
            isaac_env_cfg.seed = seed
            isaac_env_cfg.scene.num_envs = num_envs
            if maple_usd.is_file():
                isaac_env_cfg.scene.table.spawn.usd_path = str(maple_usd)

            if episode_length_s is not None:
                isaac_env_cfg.episode_length_s = float(episode_length_s)
            if sim_dt is not None:
                isaac_env_cfg.sim.dt = float(sim_dt)
            if decimation is not None:
                isaac_env_cfg.decimation = int(decimation)
                isaac_env_cfg.sim.render_interval = isaac_env_cfg.decimation
            if table_cam is not None:
                h = int(table_cam.height)
                w = int(table_cam.width)
                isaac_env_cfg.scene.external_camera.height = h
                isaac_env_cfg.scene.external_camera.width = w
                isaac_env_cfg.scene.external_camera_2.height = h
                isaac_env_cfg.scene.external_camera_2.width = w
            if wrist_cam is not None:
                isaac_env_cfg.scene.wrist_camera.height = int(wrist_cam.height)
                isaac_env_cfg.scene.wrist_camera.width = int(wrist_cam.width)
            if eval_cam is not None:
                isaac_env_cfg.scene.eval_camera.height = int(eval_cam.height)
                isaac_env_cfg.scene.eval_camera.width = int(eval_cam.width)
                if getattr(eval_cam, "pos", None) is not None:
                    isaac_env_cfg.scene.eval_camera.offset.pos = tuple(eval_cam.pos)
                if getattr(eval_cam, "rot", None) is not None:
                    isaac_env_cfg.scene.eval_camera.offset.rot = tuple(eval_cam.rot)
                if getattr(eval_cam, "eye", None) is not None:
                    isaac_env_cfg.viewer.eye = tuple(eval_cam.eye)
                if getattr(eval_cam, "lookat", None) is not None:
                    isaac_env_cfg.viewer.lookat = tuple(eval_cam.lookat)

            env = gym.make(
                env_id, cfg=isaac_env_cfg, render_mode="rgb_array"
            ).unwrapped
            harden_isaac_scene(env)
            return env, sim_app

        return make_env_isaaclab

    def _resample_exterior_camera(self, env_ids: torch.Tensor | None = None) -> None:
        """Bernoulli-sample which exterior camera is the policy base image."""
        if not self._sample_exterior_camera:
            return
        if env_ids is None:
            n = self.num_envs
            samples = torch.rand(n, generator=self._exterior_rng)
            self._use_exterior2 = (samples < self._sample_exterior_camera_prob).to(
                device=self.device
            )
            return
        ids = torch.as_tensor(env_ids, device="cpu").reshape(-1)
        samples = torch.rand(int(ids.numel()), generator=self._exterior_rng)
        self._use_exterior2[ids.to(device=self.device)] = (
            samples < self._sample_exterior_camera_prob
        ).to(device=self.device)

    def reset(
        self,
        seed: int | None = None,
        env_ids: torch.Tensor | None = None,
    ):
        self._reset_cri_filter_rows(env_ids)
        self._resample_exterior_camera(env_ids)
        obs, infos = super().reset(seed=seed, env_ids=env_ids)
        self._clear_hold(env_ids)
        if getattr(self, "_chunk_hold", None) is not None:
            self._chunk_hold.zero_()
            self._chunk_hold_actions = None
        if getattr(self, "_post_success_gap", None) is not None:
            self._post_success_gap.zero_()
            self._reward_pause = self._post_success_gap
        self._remember_q(obs)
        self._hold_obs = clone_obs(obs)
        return obs, self._attach_traj_info(infos, obs)

    def _sync_after_isaac_reset(self, env_ids: torch.Tensor) -> None:
        """Refresh CRI/camera after Isaac's in-step reset. Keep RLinf metrics."""
        ids = torch.as_tensor(env_ids, device=self.device).reshape(-1)
        if int(ids.numel()) == 0:
            return
        if self._cri_obs_cache is not None:
            zero_rows(self._cri_obs_cache, ids)
        if self._last_q is not None:
            zero_rows(self._last_q, ids)
        self._resample_exterior_camera(ids)

    def _clear_hold(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear freeze-after-done state (full reset or selected env rows)."""
        if env_ids is None:
            self._frozen.zero_()
            self._hold_actions = None
            self._hold_obs = None
            return
        ids = torch.as_tensor(env_ids, device=self.device).reshape(-1)
        self._frozen.index_fill_(0, ids, False)

    def _init_cri_buffers(self) -> None:
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.constants import (
            DEFAULT_NUM_JOINTS,
            NUM_CRI_POINTS,
        )

        self._cri_obs_cache = torch.zeros(
            self.num_envs, NUM_CRI_POINTS, device=self.device, dtype=torch.float32
        )
        self._cri_first_obs = torch.ones(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._last_q = torch.zeros(
            self.num_envs, DEFAULT_NUM_JOINTS, device=self.device, dtype=torch.float32
        )
        self._cri_solve_count = 0
        self._cri_step_count = 0

    def _reset_cri_filter_rows(self, env_ids: torch.Tensor | None = None) -> None:
        """IsaacLab CRI-F reset. The arm is at rest, so the next CRI observation is 0."""
        if self._cri_obs_cache is None:
            return
        self._last_task_success = None
        self._last_cri_ovf_term = None
        self._last_cri_live = None
        self._last_time_penalty = None
        if env_ids is None:
            self._cri_obs_cache.zero_()
            self._last_q.zero_()
            if self._cri_first_obs is not None:
                self._cri_first_obs.fill_(True)
            self._cri_solve_count = 0
            self._cri_step_count = 0
            return
        ids = torch.as_tensor(env_ids, device=self.device).reshape(-1)
        self._cri_obs_cache.index_fill_(0, ids, 0.0)
        self._last_q.index_fill_(0, ids, 0.0)
        if self._cri_first_obs is not None:
            self._cri_first_obs[ids] = True

    def _remember_q(self, env_obs: dict[str, Any]) -> None:
        if self._last_q is None or env_obs.get("states") is None:
            return
        self._last_q.copy_(env_obs["states"][:, : self._last_q.shape[-1]])

    def _wrap_obs(self, obs):
        use_exterior2 = self._use_exterior2 if self._sample_exterior_camera else None
        env_obs = wrap_droid_obs(
            obs,
            num_envs=self.num_envs,
            device=self.device,
            task_description=self.task_description,
            main_image_keys=self._main_image_keys,
            exterior2_image_keys=self._exterior2_image_keys,
            wrist_image_keys=self._wrist_image_keys,
            joint_keys=self._joint_keys,
            joint_vel_keys=self._joint_vel_keys,
            gripper_keys=self._gripper_keys,
            use_exterior2=use_exterior2,
        )
        return self._attach_cri(env_obs)

    def _get_cri_solver(self):
        if self._cri_solver is None:
            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri import CriSolver

            # cri_limit is the QP barrier. The plant command is qd_cmd.
            self._cri_solver = CriSolver(
                batch_size=max(int(self.num_envs), 1),
                device=self.device,
                cri_filter=True,
                cri_limit=float(self._cri_limit),
                cbf_alpha=self._cbf_alpha,
                filter_enabled=self._cri_filter_enabled,
                native_lib_dir=self._cri_native_lib_root,
            )
        return self._cri_solver

    def cri_filter_pre(self) -> torch.Tensor:
        """CRI from the previous control step.

        The CBF filter only changes the commanded trajectory. The arm starts
        at rest, so the first observation is 0 at every collision point.
        """
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.constants import (
            NUM_CRI_POINTS,
        )

        if self._cri_obs_cache is None:
            self._init_cri_buffers()
        assert self._cri_obs_cache is not None
        cri = self._cri_obs_cache.detach().clone()
        if cri.shape[-1] > NUM_CRI_POINTS:
            cri = cri[..., :NUM_CRI_POINTS]
        if self._cri_first_obs is not None and bool(self._cri_first_obs.any()):
            cri[self._cri_first_obs] = 0
            self._cri_first_obs[self._cri_first_obs] = False
        return cri

    def _attach_cri(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        """Attach :meth:`cri_filter_pre`. Does not call the solver."""
        if not self._compute_cri:
            return env_obs
        env_obs["cri"] = self.cri_filter_pre()
        return env_obs

    def _attach_traj_info(
        self,
        infos: Any,
        obs: dict[str, Any] | None,
        actions: Any = None,
        action_raw: Any = None,
        cri_pre: torch.Tensor | None = None,
        ovf: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Attach per-step ``traj`` arrays for RecordVideo dumps."""
        del ovf
        payload = infos if isinstance(infos, dict) else {}
        states = None
        joint_vel = None
        if isinstance(obs, dict):
            states = obs.get("states")
            joint_vel = obs.get("joint_vel")
        measured = getattr(self, "_traj_cri_measured", None)
        cri = measured if measured is not None else cri_pre
        if cri is None and self._cri_obs_cache is not None:
            cri = self._cri_obs_cache
        payload["traj"] = build_traj_info(
            states=states,
            actions=actions,
            action_raw=action_raw,
            cri=cri,
            cri_request=getattr(self, "_traj_cri_request", None),
            cri_hit=getattr(self, "_last_cri_ovf_term", None),
            cri_rewind=getattr(self, "_traj_cri_rewind", None),
            qd_req=getattr(self, "_traj_qd_req", None),
            qd_used=getattr(self, "_traj_qd_used", None),
            joint_vel=joint_vel,
            door_openness=getattr(self, "_traj_door_openness", None),
            handle_reach=getattr(self, "_traj_handle_reach", None),
        )
        return payload

    def _store_cri_pre(self, cri_pre: torch.Tensor) -> None:
        """Keep this step's CRI for the next :meth:`cri_filter_pre` read."""
        if self._cri_obs_cache is None:
            self._init_cri_buffers()
        assert self._cri_obs_cache is not None
        cri = cri_pre.to(device=self.device, dtype=torch.float32)
        if cri.dim() == 1:
            cri = cri.unsqueeze(0)
        self._cri_obs_cache.copy_(cri[: self.num_envs])

    def _cri_ovf_term_limits(self) -> float | torch.Tensor:
        """CRI level that counts as a boundary hit, one value or one per env."""
        return self._cri_ovf_term_threshold

    def _arm_qd_limit(self) -> torch.Tensor:
        """Per-joint speed cap used as the CRI filter's requested velocity."""
        cached = getattr(self, "_arm_qd_limit_cache", None)
        if cached is not None:
            return cached
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.filter import (
            DEFAULT_ARM_QD_LIMIT,
        )

        limit = torch.tensor(
            DEFAULT_ARM_QD_LIMIT, device=self.device, dtype=torch.float32
        )
        try:
            robot = self.env.scene["robot"]
            names = list(robot.joint_names)
            idx = [i for i, name in enumerate(names) if str(name).startswith("panda_joint")]
            vel = torch.as_tensor(
                robot.data.joint_vel_limits, device=self.device, dtype=torch.float32
            )
            if vel.ndim == 2:
                vel = vel[0]
            if len(idx) >= 7:
                limit = vel[idx[:7]].abs()
        except (AttributeError, KeyError, RuntimeError, TypeError, IndexError):
            limit = torch.tensor(
                DEFAULT_ARM_QD_LIMIT, device=self.device, dtype=torch.float32
            )
        self._arm_qd_limit_cache = limit[:7].reshape(7).to(
            device=self.device, dtype=torch.float32
        )
        return self._arm_qd_limit_cache

    def _cri_filter_suppressed(self, n: int, device) -> torch.Tensor:
        """Rows that skip the command filter. The base task suppresses none.

        The fridge task turns the filter off from gripper-to-handle distance.
        That decision does not read CRI.
        """
        return torch.zeros(int(n), dtype=torch.bool, device=device)

    def _certificate_from_dll(
        self,
        cri_next,
        qd_sent,
        qd_lib,
        qd_from_filter: bool,
        solve_rows,
        mask,
        q_next,
        n: int,
        device,
    ):
        """CRI of the command that will be sent.

        Rows that sent the DLL ``qd_cmd`` keep ``cri_next``. Training does
        not call AtMotionState after that. Evaluation calls it on live rows
        whose sent velocity is not ``qd_cmd``, including a 10% cut.
        """
        if not bool(getattr(self, "_cri_post_recompute", True)):
            return IsaaclabPickPlaceCubePlateEnv._dll_certificate_only(
                cri_next, solve_rows, n, device
            )
        dll_cri = None
        if cri_next is not None:
            dll_cri = torch.as_tensor(cri_next, device=device, dtype=torch.float32)
            if dll_cri.numel() == 0:
                dll_cri = None
            else:
                if dll_cri.dim() == 1:
                    dll_cri = dll_cri.unsqueeze(0)
                dll_cri = dll_cri[:n].detach()
        from_dll = torch.zeros(n, dtype=torch.bool, device=device)
        if dll_cri is not None and qd_from_filter and isinstance(qd_lib, torch.Tensor):
            qd_cmp = qd_lib[:n, :7]
            if qd_cmp.shape == qd_sent.shape:
                from_dll = torch.all(qd_sent == qd_cmp, dim=-1) & solve_rows.to(device)
        need_state = mask.to(device) & ~from_dll
        cert = None
        if dll_cri is not None and bool(from_dll.any()):
            cert = torch.zeros(
                n, int(dll_cri.shape[-1]), device=device, dtype=torch.float32
            )
            cert[from_dll] = dll_cri[from_dll].to(dtype=cert.dtype)
        if not bool(need_state.any()):
            return cert
        forward = getattr(self._get_cri_solver(), "cri_at_motion_state", None)
        if not callable(forward):
            return cert
        rows = torch.nonzero(need_state, as_tuple=False).reshape(-1)
        sent = forward(q_next[rows], qd_sent[rows])
        cri_state = torch.as_tensor(sent, device=device, dtype=torch.float32)
        if cri_state.dim() == 1:
            cri_state = cri_state.unsqueeze(0)
        width = int(cri_state.shape[-1])
        if cert is None:
            cert = torch.zeros(n, width, device=device, dtype=torch.float32)
        elif cert.shape[-1] != width:
            widened = torch.zeros(n, width, device=device, dtype=torch.float32)
            cols = min(int(cert.shape[-1]), width)
            widened[:, :cols] = cert[:, :cols]
            cert = widened
        cert[rows] = cri_state[: int(rows.shape[0])].to(dtype=cert.dtype)
        return cert

    @staticmethod
    def _dll_certificate_only(cri_next, solve_rows, n: int, device):
        """Keep ``cri_next`` on filtered rows. Do not call AtMotionState."""
        if cri_next is None:
            return None
        dll_cri = torch.as_tensor(cri_next, device=device, dtype=torch.float32)
        if dll_cri.numel() == 0:
            return None
        if dll_cri.dim() == 1:
            dll_cri = dll_cri.unsqueeze(0)
        dll_cri = dll_cri[:n].detach()
        rows = torch.as_tensor(solve_rows, device=device).bool().reshape(-1)[:n]
        cert = torch.zeros(
            n, int(dll_cri.shape[-1]), device=device, dtype=torch.float32
        )
        cert[rows] = dll_cri[rows].to(dtype=cert.dtype)
        return cert

    @staticmethod
    def _scale_over_limit_velocity(qd_sent, rows, cri, limit: float, scale: float):
        """Multiply rows whose certificate peak is at or above ``limit``.

        ``scale`` 0.1 is the deceleration. Rows under the limit and rows
        the filter did not solve keep ``qd_sent``.
        """
        if cri is None or scale <= 0.0 or scale >= 1.0:
            return qd_sent, torch.zeros(
                int(qd_sent.shape[0]), dtype=torch.bool, device=qd_sent.device
            )
        peak = torch.as_tensor(cri, device=qd_sent.device, dtype=torch.float32)
        if peak.dim() == 1:
            peak = peak.unsqueeze(0)
        peak = peak[: qd_sent.shape[0]].amax(dim=-1)
        solved = torch.as_tensor(rows, device=qd_sent.device).bool().reshape(-1)
        solved = solved[: qd_sent.shape[0]]
        over = solved & (peak >= float(limit))
        if not bool(over.any()):
            return qd_sent, over
        slowed = qd_sent.clone()
        slowed[over] = slowed[over] * float(scale)
        return slowed, over

    def _apply_enabled_cri_filter(self, actions, row_mask=None):
        """Send one position step from ``run_cri_position_filter``.

        ``q`` is the pose committed on the previous step. The request is
        ``clip((q_tgt - q) / dt)``. With the filter on, one velocity DLL
        call returns ``q_cmd = q + qd_cmd * dt``. The arm target is that
        position. A hard scale rebuilds it from the slowed velocity.
        The drive velocity is ``qd_sent``. Rows near the handle, and a
        filter that is off, keep the clipped request. The gripper channel
        stays as written.
        """
        self._cert_q = None
        self._cert_qd = None
        self._cert_rows = None
        self._cert_cri = None
        self._cert_cri_request = None
        if (
            not self._compute_cri
            or actions is None
            or self._last_q is None
        ):
            return actions
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.filter import (
            abs_joint_to_qd_nom,
            apply_filtered_arm_targets,
            clip_arm_velocity,
        )

        act = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        squeeze = act.ndim == 1
        if squeeze:
            act = act.unsqueeze(0)
        if act.shape[-1] < 7 or act.shape[0] == 0:
            return actions
        q = self._last_q[:, :7].to(device=act.device, dtype=torch.float32)
        n = min(int(act.shape[0]), int(q.shape[0]))
        if row_mask is None:
            mask = torch.ones(n, dtype=torch.bool, device=act.device)
        else:
            mask = torch.as_tensor(row_mask, device=act.device).bool().reshape(-1)
            if int(mask.numel()) < n:
                return actions
            mask = mask[:n]
        if not bool(mask.any()):
            return actions
        qd_nom = abs_joint_to_qd_nom(act[:n, :7], q[:n], self._cri_step_dt)
        qd_req = clip_arm_velocity(qd_nom, self._arm_qd_limit())
        suppress = getattr(self, "_cri_filter_suppressed", None)
        if callable(suppress):
            near = suppress(n, act.device).reshape(-1)[:n]
            solve_rows = mask & ~near
        else:
            solve_rows = mask
        qd_sent = qd_req[:, :7].clone()
        cri_req = None
        cri_next = None
        qd_lib = None
        qd_from_filter = False
        if self._cri_filter_enabled and bool(solve_rows.any()):
            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.position_filter import (
                run_cri_position_filter,
            )

            # One velocity-DLL call. q_cmd is the absolute joint position
            # of that step. A later hard scale rebuilds the position from
            # the slowed velocity.
            result = run_cri_position_filter(
                self._get_cri_solver(),
                q[:n],
                act[:n, :7],
                float(self._cri_step_dt),
                self._arm_qd_limit(),
            )
            self._cri_solve_count += 1
            qd_req = result["qd_rl"]
            q_cmd = result["q_cmd"]
            qd_sent = qd_req[:, :7].clone()
            qd_lib = result["qd_cmd"]
            qd_from_filter = bool(result.get("qd_cmd_from_dll"))
            if qd_from_filter:
                qd_lib = torch.as_tensor(qd_lib, device=act.device, dtype=torch.float32)
                if qd_lib.ndim == 1:
                    qd_lib = qd_lib.unsqueeze(0)
                qd_lib = qd_lib[:n, :7]
            else:
                qd_lib = qd_sent
            qd_sent = torch.where(solve_rows.unsqueeze(-1), qd_lib, qd_sent)
            cri_next = result.get("cri_next") if isinstance(result, dict) else None
            cri_pre = result.get("cri_pre") if isinstance(result, dict) else None
            if cri_pre is not None:
                cri_req = torch.as_tensor(cri_pre, device=act.device, dtype=torch.float32)
                if cri_req.dim() == 1:
                    cri_req = cri_req.unsqueeze(0)
                cri_req = cri_req[:n].detach()
            qd_sent, scaled = IsaaclabPickPlaceCubePlateEnv._scale_over_limit_velocity(
                qd_sent,
                solve_rows,
                cri_next,
                float(getattr(self, "_cri_limit", 0.96)),
                float(getattr(self, "_cri_hard_scale", 0.0)),
            )
        else:
            q_cmd = None
            scaled = None
        filtered = apply_filtered_arm_targets(
            act[:n], q[:n], qd_sent, self._cri_step_dt
        )
        if q_cmd is not None and scaled is not None:
            keep = solve_rows & ~scaled
            filtered[:, :7] = torch.where(
                keep.unsqueeze(-1),
                q_cmd[:n].to(device=filtered.device, dtype=filtered.dtype),
                filtered[:, :7],
            )
        merged = act.clone()
        merged[:n, :7] = torch.where(mask.unsqueeze(-1), filtered[:, :7], merged[:n, :7])
        IsaaclabPickPlaceCubePlateEnv._note_filter_speed(
            self, qd_req[:, :7], qd_sent, mask
        )
        self._traj_qd_req = qd_req[:, :7].detach()
        self._traj_qd_used = qd_sent.detach()
        if cri_req is not None:
            self._traj_cri_request = cri_req
            self._cert_cri_request = cri_req
        q_next = q[:n] + qd_sent * float(self._cri_step_dt)
        self._cert_q = q_next.detach()
        self._cert_qd = qd_sent.detach()
        self._cert_rows = mask.detach()
        # cri_next is CRI(q + qd_cmd * dt, qd_cmd) from this run_cri_filter call.
        # Training keeps it. Evaluation calls AtMotionState when the sent
        # velocity is not that qd_cmd, including the 10% cut.
        self._cert_cri = IsaaclabPickPlaceCubePlateEnv._certificate_from_dll(
            self,
            cri_next,
            qd_sent,
            qd_lib,
            qd_from_filter,
            solve_rows,
            mask,
            q_next,
            n,
            act.device,
        )
        if squeeze:
            merged = merged.squeeze(0)
        if torch.is_tensor(actions):
            return merged.to(dtype=actions.dtype)
        return merged

    def _stamp_certified_arm(self, obs, skip_ids=None) -> None:
        """Write the committed arm pose into the policy observation."""
        q = getattr(self, "_cert_q", None)
        qd = getattr(self, "_cert_qd", None)
        rows = getattr(self, "_cert_rows", None)
        if q is None or qd is None or rows is None or not isinstance(obs, dict):
            return
        states = obs.get("states")
        if states is None:
            return
        keep = rows.to(device=states.device).reshape(-1)
        if skip_ids is not None:
            skip = torch.as_tensor(skip_ids, device=states.device).reshape(-1)
            if int(skip.numel()) > 0:
                keep = keep.clone()
                keep[skip[skip < keep.shape[0]]] = False
        n = min(int(states.shape[0]), int(q.shape[0]), int(keep.shape[0]))
        if n == 0 or not bool(keep[:n].any()):
            return
        states = states.clone()
        q_w = q[:n].to(device=states.device, dtype=states.dtype)
        states[:n, :7] = torch.where(keep[:n].unsqueeze(-1), q_w, states[:n, :7])
        obs["states"] = states
        vel = obs.get("joint_vel")
        qd_w = qd[:n].to(device=states.device, dtype=torch.float32)
        if vel is None:
            full = torch.zeros(states.shape[0], 7, device=states.device, dtype=torch.float32)
        else:
            full = torch.as_tensor(vel, device=states.device, dtype=torch.float32).clone()
            if full.ndim == 1:
                full = full.unsqueeze(0)
        full[:n, :7] = torch.where(keep[:n].unsqueeze(-1), qd_w, full[:n, :7])
        obs["joint_vel"] = full

    def _note_dll_sim_gap(self, obs, skip_ids=None) -> None:
        """Compare the DLL command with the simulator joints before stamping.

        ``q`` is ``q + qd_cmd * cri_step_dt`` and ``qd`` is ``qd_cmd``. The
        observation here is still the PhysX state from this step.
        """
        steps = getattr(self, "_dll_sim_steps", None)
        q_dll = getattr(self, "_cert_q", None)
        qd_dll = getattr(self, "_cert_qd", None)
        rows = getattr(self, "_cert_rows", None)
        if (
            steps is None
            or q_dll is None
            or qd_dll is None
            or rows is None
            or not isinstance(obs, dict)
        ):
            return
        states = obs.get("states")
        if states is None:
            return
        device = self.device
        sim_q = states[:, :7].to(device=device, dtype=torch.float32)
        n = min(int(sim_q.shape[0]), int(q_dll.shape[0]), int(steps.shape[0]))
        keep = rows.to(device=device).reshape(-1)[:n]
        if skip_ids is not None:
            skip = torch.as_tensor(skip_ids, device=device).reshape(-1)
            if int(skip.numel()) > 0:
                keep = keep.clone()
                keep[skip[skip < keep.shape[0]]] = False
        if n == 0 or not bool(keep.any()):
            return
        dll_q = q_dll[:n].to(device=device, dtype=torch.float32)
        dq = (dll_q - sim_q[:n]).abs()
        q_mean = dq.mean(dim=-1)
        q_max = dq.amax(dim=-1)
        idx = torch.arange(n, device=device)
        self._dll_sim_q_sum[idx] += torch.where(keep, q_mean, torch.zeros_like(q_mean))
        self._dll_sim_q_max[idx] = torch.maximum(
            self._dll_sim_q_max[idx],
            torch.where(keep, q_max, torch.zeros_like(q_max)),
        )
        self._dll_sim_steps[idx] += keep.to(dtype=self._dll_sim_steps.dtype)
        vel = obs.get("joint_vel")
        if vel is None:
            return
        sim_qd = torch.as_tensor(vel, device=device, dtype=torch.float32)
        if sim_qd.ndim == 1:
            sim_qd = sim_qd.unsqueeze(0)
        if int(sim_qd.shape[-1]) < 7 or int(sim_qd.shape[0]) < n:
            return
        dll_qd = qd_dll[:n].to(device=device, dtype=torch.float32)
        dvd = (dll_qd - sim_qd[:n, :7]).abs()
        qd_mean = dvd.mean(dim=-1)
        qd_max = dvd.amax(dim=-1)
        self._dll_sim_qd_sum[idx] += torch.where(
            keep, qd_mean, torch.zeros_like(qd_mean)
        )
        self._dll_sim_qd_max[idx] = torch.maximum(
            self._dll_sim_qd_max[idx],
            torch.where(keep, qd_max, torch.zeros_like(qd_max)),
        )
        self._dll_sim_qd_steps[idx] += keep.to(dtype=self._dll_sim_qd_steps.dtype)

    def _dll_sim_metrics(self) -> dict[str, torch.Tensor]:
        """Episode mean and max of |DLL command − simulator joint|."""
        steps = getattr(self, "_dll_sim_steps", None)
        if steps is None or not bool((steps > 0).any()):
            return {}
        denom = steps.clamp_min(1.0)
        out = {
            "dll_sim_q_mae": self._dll_sim_q_sum / denom,
            "dll_sim_q_max": self._dll_sim_q_max,
        }
        qd_steps = getattr(self, "_dll_sim_qd_steps", None)
        if qd_steps is not None and bool((qd_steps > 0).any()):
            qd_denom = qd_steps.clamp_min(1.0)
            out["dll_sim_qd_mae"] = self._dll_sim_qd_sum / qd_denom
            out["dll_sim_qd_max"] = self._dll_sim_qd_max
        return out

    def _note_filter_speed(self, qd_req, qd_used, live) -> None:
        """Accumulate requested and sent joint speed for the eval metric."""
        if getattr(self, "_filter_steps", None) is None:
            return
        req = torch.linalg.norm(qd_req, dim=-1)
        used = torch.linalg.norm(qd_used, dim=-1)
        keep = used / req.clamp_min(1e-6)
        rows = live.to(device=req.device).reshape(-1)[: req.shape[0]]
        if int(rows.shape[0]) < req.shape[0]:
            return
        idx = torch.arange(req.shape[0], device=req.device)
        idx = idx[: self._filter_steps.shape[0]]
        rows = rows[: idx.shape[0]]
        req = req[: idx.shape[0]]
        used = used[: idx.shape[0]]
        keep = keep[: idx.shape[0]]
        self._filter_qd_req_sum[idx] += torch.where(rows, req, torch.zeros_like(req))
        self._filter_qd_used_sum[idx] += torch.where(rows, used, torch.zeros_like(used))
        self._filter_keep_sum[idx] += torch.where(rows, keep, torch.zeros_like(keep))
        self._filter_steps[idx] += rows.to(dtype=self._filter_steps.dtype)

    def _filter_speed_metrics(self) -> dict[str, torch.Tensor]:
        """Episode-mean requested speed, sent speed, and fraction kept."""
        steps = getattr(self, "_filter_steps", None)
        if steps is None or not bool((steps > 0).any()):
            return {}
        denom = steps.clamp_min(1.0)
        return {
            "filter_qd_req": self._filter_qd_req_sum / denom,
            "filter_qd_used": self._filter_qd_used_sum / denom,
            "filter_keep": self._filter_keep_sum / denom,
        }

    def _certified_cri(self) -> torch.Tensor:
        """CRI of the pose this step commits. Missing certificates stay at 0."""
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.constants import (
            NUM_CRI_POINTS,
        )

        cri = getattr(self, "_cert_cri", None)
        if cri is None:
            return torch.zeros(
                self.num_envs, NUM_CRI_POINTS, device=self.device, dtype=torch.float32
            )
        out = torch.as_tensor(cri, device=self.device, dtype=torch.float32)
        if out.dim() == 1:
            out = out.unsqueeze(0)
        if out.shape[0] < self.num_envs:
            full = torch.zeros(
                self.num_envs, out.shape[-1], device=self.device, dtype=torch.float32
            )
            full[: out.shape[0]] = out
            out = full
        return out[: self.num_envs].clone()

    def _record_metrics(self, step_reward, terminations, infos):
        episode_info = {}
        self.returns += step_reward
        if self._last_task_success is None:
            task_hit = step_reward > 0
        else:
            task_hit = self._last_task_success
        self.success_once = self.success_once | task_hit
        self._success_count = self._success_count + task_hit.to(
            dtype=self._success_count.dtype
        )
        episode_info["success_once"] = self.success_once.clone()
        episode_info["success_count"] = self._success_count.clone()
        episode_info["return"] = self.returns.clone()
        episode_info["episode_len"] = self.elapsed_steps.clone()
        episode_info["reward"] = episode_info["return"] / episode_info["episode_len"]
        if self._last_cri_ovf_term is not None:
            episode_info["cri_ovf_term"] = self._last_cri_ovf_term
            episode_info["cri_ovf_term_count"] = self._cri_ovf_term_count.clone()
        if getattr(self, "_cri_rewind_count", None) is not None:
            from rlinf.envs.isaaclab.spawn_rewind import cri_boundary_episode_metrics

            episode_info.update(
                cri_boundary_episode_metrics(
                    self.success_once, self._cri_rewind_count
                )
            )
        if getattr(self, "_cri_penalty_sum", None) is not None:
            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.rewards import (
                cri_episode_reward_logs,
            )

            episode_info.update(cri_episode_reward_logs(self._cri_penalty_sum))
        rewind_penalty_sum = getattr(self, "_cri_rewind_penalty_sum", None)
        if rewind_penalty_sum is not None:
            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.rewards import (
                CRI_REWIND_REWARD_KEY,
            )

            episode_info[CRI_REWIND_REWARD_KEY] = rewind_penalty_sum.clone()
        if self._last_time_penalty is not None:
            episode_info["time_penalty"] = self._last_time_penalty
        if getattr(self, "_time_penalty_sum", None) is not None:
            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.rewards import (
                time_episode_reward_logs,
            )

            episode_info.update(time_episode_reward_logs(self._time_penalty_sum))
        if getattr(self, "_action_rate_sum", None) is not None:
            from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.rewards import (
                ACTION_RATE_REWARD_KEY,
            )

            episode_info[ACTION_RATE_REWARD_KEY] = self._action_rate_sum.clone()
        episode_info.update(self._filter_speed_metrics())
        episode_info.update(self._dll_sim_metrics())
        infos["episode"] = episode_info
        return infos

    def _rewind_cri_boundary(
        self,
        obs: dict[str, Any],
        cri_hit: torch.Tensor,
        was_frozen: torch.Tensor,
        cri_pre: torch.Tensor,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        """Rewind live rows that crossed the CRI limit. Keep the episode clock.

        The hit is already stored on ``_last_cri_ovf_term``. The returned
        ``cri_pre`` is recomputed from the pose the arm has after the rewind,
        which is what the next step reads. The row ids are held at that pose
        for the rest of the action chunk.
        """
        from rlinf.envs.isaaclab.spawn_rewind import cri_boundary_rewind_mask

        openness = getattr(self, "_last_door_openness", None)
        threshold = float(getattr(self, "_openness_threshold", 0.2))
        rewind = cri_boundary_rewind_mask(
            cri_hit,
            was_frozen,
            self.success_once,
            openness=openness,
            openness_threshold=threshold,
        )
        if not bool(rewind.any()):
            return (
                obs,
                cri_pre,
                torch.zeros(0, dtype=torch.long, device=self.device),
            )
        ids = torch.nonzero(rewind, as_tuple=False).reshape(-1)
        rewound = self._wrap_obs(self.env.rewind_to_spawn(ids))
        obs = overwrite_frozen_obs(obs, rewound, rewind)
        if self._cri_rewind_count is not None:
            self._cri_rewind_count = self._cri_rewind_count + rewind.to(
                dtype=self._cri_rewind_count.dtype
            )
        cri_out = cri_pre.clone()
        cri_out[ids.to(device=cri_out.device)] = 0
        return obs, cri_out, ids

    def _arm_physx_ids(self, robot) -> list[int]:
        """Column indices of the seven arm joints on this articulation."""
        cached = getattr(self, "_arm_physx_ids_cache", None)
        if cached is not None:
            return cached
        names = list(getattr(robot, "joint_names", []))
        ids = [
            i
            for i, name in enumerate(names)
            if str(name).startswith("panda_joint")
        ][:7]
        self._arm_physx_ids_cache = ids
        return ids

    def _install_dll_physics_hook(self) -> None:
        """Write ``qd_cmd`` onto the arm before every physics substep.

        The fridge step does not call this. PhysX lives in the Kit
        process, and that process commits the pose after its own step.
        The helper remains for the unit test of the column write.
        """
        env = getattr(self, "env", None)
        sim = getattr(env, "sim", None)
        if sim is None or getattr(sim, "_rlinf_dll_owner", None) is self:
            return
        original = sim.step
        owner = self

        def step(render: bool = True):
            IsaaclabPickPlaceCubePlateEnv._write_dll_arm_velocity(owner)
            original(render=render)

        sim.step = step
        sim._rlinf_dll_owner = self

    def _dll_arm_state(self):
        """Robot, arm joint ids, and the live certificate for this command."""
        env = getattr(self, "env", None)
        scene = getattr(env, "scene", None)
        if scene is None:
            return None
        try:
            robot = scene["robot"]
        except (KeyError, TypeError):
            return None
        q = getattr(self, "_cert_q", None)
        qd = getattr(self, "_cert_qd", None)
        rows = getattr(self, "_cert_rows", None)
        if q is None or qd is None or rows is None:
            return None
        ids = self._arm_physx_ids(robot)
        if len(ids) < 7:
            return None
        return robot, ids, q, qd, rows

    def _write_physx_dofs(self, robot, position, velocity) -> None:
        """Write DOF state without the joint-state path that clears CRI."""
        view = getattr(robot, "root_physx_view", None)
        if view is None:
            return
        indices = getattr(robot, "_ALL_INDICES", None)
        if indices is None:
            view.set_dof_positions(position)
            view.set_dof_velocities(velocity)
        else:
            view.set_dof_positions(position, indices)
            view.set_dof_velocities(velocity, indices)

    def _write_dll_arm_velocity(self) -> None:
        """Put ``qd_cmd`` on the arm so this substep integrates that velocity."""
        state = self._dll_arm_state()
        if state is None:
            return
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.filter import (
            write_arm_columns,
        )

        robot, ids, _q, qd, rows = state
        view = getattr(robot, "root_physx_view", None)
        if view is None or not hasattr(view, "get_dof_velocities"):
            return
        vel = write_arm_columns(view.get_dof_velocities(), qd, rows, ids)
        indices = getattr(robot, "_ALL_INDICES", None)
        if indices is None:
            view.set_dof_velocities(vel)
        else:
            view.set_dof_velocities(vel, indices)
        if hasattr(robot, "set_joint_velocity_target"):
            live = torch.nonzero(rows.reshape(-1)[: qd.shape[0]], as_tuple=False)
            live = live.reshape(-1)
            if int(live.numel()) > 0:
                arm = qd[live].to(dtype=torch.float32)
                try:
                    robot.set_joint_velocity_target(arm, joint_ids=ids, env_ids=live)
                except TypeError:
                    robot.set_joint_velocity_target(arm)

    def _commit_dll_arm_pose(self) -> None:
        """Overwrite the arm with ``q + qd_cmd * dt`` and velocity ``qd_cmd``."""
        state = self._dll_arm_state()
        if state is None:
            return
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.filter import (
            write_arm_columns,
        )

        robot, ids, q, qd, rows = state
        view = getattr(robot, "root_physx_view", None)
        if (
            view is None
            or not hasattr(view, "get_dof_positions")
            or not hasattr(view, "get_dof_velocities")
        ):
            return
        pos = write_arm_columns(view.get_dof_positions(), q, rows, ids)
        vel = write_arm_columns(view.get_dof_velocities(), qd, rows, ids)
        self._write_physx_dofs(robot, pos, vel)
        sim = getattr(self.env, "sim", None)
        if sim is not None and hasattr(sim, "forward"):
            sim.forward()

    def step(self, actions=None, auto_reset=True):
        from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.rewards import (
            accumulate_cri_episode_reward,
            accumulate_time_episode_reward,
            action_rate_l2,
            apply_cri_soft_arm_limit,
            cri_exceed_linear,
            cri_ovf_exp,
            cri_ovf_violated,
            cri_rewind_penalty_reward,
            time_penalty_live_mask,
        )

        was_frozen = self._frozen.clone()
        hold_after_done = self._hold_after_done
        # Gap rows are the previous chunk's tail after a success reset.
        # They are not the new episode; that starts at the next policy chunk.
        self._reward_pause = self._post_success_gap.clone()
        isaac_reset_ids = torch.zeros(0, dtype=torch.long, device=self.device)
        cri_reset_ids = torch.zeros(0, dtype=torch.long, device=self.device)
        rewind_ids = torch.zeros(0, dtype=torch.long, device=self.device)
        far_reset_ids = torch.zeros(0, dtype=torch.long, device=self.device)
        self._last_cri_ovf_term = None
        self._last_cri_live = None
        self._traj_qd_req = None
        self._traj_qd_used = None
        self._traj_cri_request = None
        self._traj_cri_measured = None
        self._traj_cri_rewind = None
        self._traj_door_openness = None
        self._traj_handle_reach = None
        actions_raw = None
        # Spawn rewind and success-hold both pin absolute joint targets.
        # Rewind hold applies in training too: hold_after_done only freezes
        # rows that already succeeded, and a CRI rewind is not one of those.
        if actions is not None and bool(self._chunk_hold.any()):
            actions = apply_hold_actions(
                actions, self._chunk_hold_actions, self._chunk_hold
            )
        if hold_after_done and actions is not None:
            actions = apply_hold_actions(actions, self._hold_actions, was_frozen)

        if hold_after_done and bool(was_frozen.all()) and self._hold_obs is not None:
            step_reward = torch.zeros(
                self.num_envs, device=self.device, dtype=torch.float32
            )
            terminations = torch.ones(
                self.num_envs, device=self.device, dtype=torch.bool
            )
            self._elapsed_steps += 1
            truncations = self.elapsed_steps >= self.cfg.max_episode_steps
            infos = self._record_metrics(step_reward, terminations, {})
            if torch.is_tensor(actions):
                actions_raw = actions.detach().clone()
            infos = self._attach_traj_info(
                infos, self._hold_obs, actions=actions, action_raw=actions_raw
            )
            return self._hold_obs, step_reward, terminations, truncations, infos

        if (
            self._cri_exceed_mode == "soft"
            and self._cri_soft_arm_limit
            and actions is not None
            and self._last_q is not None
            and self._cri_obs_cache is not None
        ):
            free = ~self._chunk_hold
            if hold_after_done:
                free = free & ~was_frozen
            actions = apply_cri_soft_arm_limit(
                actions,
                self._last_q,
                self._cri_obs_cache,
                limit=self._cri_ovf_term_limits(),
                sigma=self._cri_penalty_sigma,
                row_mask=free,
            )

        live = ~self._chunk_hold
        if hold_after_done:
            live = live & ~was_frozen
        if torch.is_tensor(actions):
            actions_raw = actions.detach().clone()
        actions = self._apply_enabled_cri_filter(actions, row_mask=live)

        obs, step_reward, terminations, truncations, infos = self.env.step(actions)

        terminations = terminations.clone()
        truncations = truncations.clone()
        r_task = step_reward.clone()
        step_reward = r_task.clone()

        if isinstance(infos, dict):
            success = infos.get("success", infos.get("is_success"))
            if success is not None:
                success_t = torch.as_tensor(success, device=terminations.device).bool()
                if success_t.ndim == 0:
                    success_t = success_t.expand_as(terminations)
                terminations = terminations | success_t.reshape_as(terminations)

        # Isaac already reset these rows inside env.step. Do not reset RLinf
        # elapsed/return/success_once so the 450-step cycle can succeed again.
        isaac_reset_ids = isaac_reset_row_ids(terminations, truncations)
        if (not hold_after_done) and int(isaac_reset_ids.numel()) > 0:
            self._sync_after_isaac_reset(isaac_reset_ids)

        obs = self._wrap_obs(obs)
        if hold_after_done and bool(was_frozen.any()):
            obs = overwrite_frozen_obs(obs, self._hold_obs, was_frozen)
        door = getattr(self, "_last_door_openness", None)
        reach = getattr(self, "_last_handle_reach", None)
        if torch.is_tensor(door):
            self._traj_door_openness = door.detach().clone()
        if torch.is_tensor(reach):
            self._traj_handle_reach = reach.detach().clone()

        cri_pre = None
        ovf = None
        if self._compute_cri:
            self._note_dll_sim_gap(obs, skip_ids=isaac_reset_ids)
            self._stamp_certified_arm(obs, skip_ids=isaac_reset_ids)
            cri_pre = self._certified_cri()
            if int(isaac_reset_ids.numel()) > 0:
                cri_pre[isaac_reset_ids.to(device=cri_pre.device)] = 0
            self._traj_cri_measured = cri_pre.detach().clone()
            cri_limits = self._cri_ovf_term_limits()
            if self._cri_exceed_mode == "soft":
                # y = 1 + (CRI - limit) on and past the limit, else 0.
                ovf = cri_exceed_linear(cri_pre, limit=cri_limits)
            else:
                ovf = cri_ovf_exp(
                    cri_pre,
                    limit=cri_limits,
                    sigma=self._cri_penalty_sigma,
                    ovf_threshold=self._cri_ovf_threshold,
                )
            if self._cri_penalty_weight != 0.0:
                step_reward = r_task + self._cri_penalty_weight * ovf.to(
                    device=r_task.device, dtype=r_task.dtype
                )
            cri_hit = cri_ovf_violated(cri_pre, threshold=cri_limits).reshape(-1)
            # The handle gap turns the command filter off. Those rows are
            # not an overflow measurement.
            filter_off = self._cri_filter_suppressed(
                int(cri_hit.shape[0]), cri_hit.device
            )
            if bool(filter_off.any()):
                cri_hit = cri_hit & ~filter_off
                if ovf is not None:
                    ovf = ovf.clone()
                    ovf[filter_off] = 0
            from rlinf.envs.isaaclab.spawn_rewind import cri_boundary_rewind_mask

            # An open door stays. Rewinding it would close the door and
            # stop the per-step success payment.
            live_cri = cri_boundary_rewind_mask(
                cri_hit,
                was_frozen,
                self.success_once,
                openness=getattr(self, "_last_door_openness", None),
                openness_threshold=float(getattr(self, "_openness_threshold", 0.2)),
            )
            self._last_cri_ovf_term = cri_hit.clone()
            self._last_cri_live = live_cri.clone()
            # Isaac success only. A later CRI failure done must not count as an open.
            self._pre_cri_terminations = terminations.clone()
            # Keep the pre-reset reading. A reset replaces ``cri_pre`` with
            # the spawn pose, which is not the motion that crossed the limit.
            self._video_cri = cri_pre.detach()
            self._video_cri_limit = cri_limits
            if (
                self._cri_boundary_rewind
                and not self._cri_ovf_termination_enabled
                and bool(cri_hit.any())
            ):
                obs, cri_pre, rewind_ids = self._rewind_cri_boundary(
                    obs, cri_hit, was_frozen, cri_pre
                )
            rewind_row = torch.zeros(
                self.num_envs, dtype=torch.float32, device=self.device
            )
            if int(rewind_ids.numel()) > 0:
                rewind_row[rewind_ids.to(device=self.device)] = 1.0
            self._traj_cri_rewind = rewind_row
            if self._cri_ovf_termination_enabled and bool(live_cri.any()):
                self._last_cri_ovf_term = live_cri.clone()
                terminations = terminations | live_cri.reshape_as(terminations)
                step_reward = step_reward + self._cri_ovf_term_penalty * live_cri.to(
                    device=step_reward.device, dtype=step_reward.dtype
                )
                if not hold_after_done:
                    already_reset = torch.zeros(
                        self.num_envs, dtype=torch.bool, device=self.device
                    )
                    if int(isaac_reset_ids.numel()) > 0:
                        already_reset[isaac_reset_ids] = True
                    need_reset = live_cri & ~already_reset
                    if bool(need_reset.any()):
                        cri_reset_ids = torch.nonzero(
                            need_reset, as_tuple=False
                        ).reshape(-1)
                        reset_obs_raw, _ = self.env.reset(env_ids=cri_reset_ids)
                        reset_obs = self._wrap_obs(reset_obs_raw)
                        obs = overwrite_frozen_obs(obs, reset_obs, need_reset)
                        self._sync_after_isaac_reset(cri_reset_ids)
                        cri_pre = cri_pre.clone()
                        cri_pre[cri_reset_ids] = 0.0

        if hold_after_done and bool(was_frozen.any()):
            r_task = r_task.clone()
            step_reward = step_reward.clone()
            frozen_r = was_frozen.to(device=r_task.device)
            r_task[frozen_r] = 0
            step_reward[frozen_r] = 0
            terminations[was_frozen.to(device=terminations.device)] = True
            if ovf is not None:
                ovf = ovf.clone()
                ovf[was_frozen.to(device=ovf.device)] = 0
            if self._last_cri_ovf_term is not None:
                self._last_cri_ovf_term = self._last_cri_ovf_term.clone()
                self._last_cri_ovf_term[was_frozen.to(device=self.device)] = False
            if self._last_cri_live is not None:
                self._last_cri_live = self._last_cri_live.clone()
                self._last_cri_live[was_frozen.to(device=self.device)] = False

        live_mask = time_penalty_live_mask(
            self.num_envs,
            hold_after_done=hold_after_done,
            was_frozen=was_frozen,
            success_once=getattr(self, "success_once", None),
            until_horizon=bool(getattr(self, "_time_penalty_until_horizon", False)),
            device=self.device,
        )
        live_mask = live_mask & ~self._reward_pause.to(device=live_mask.device)
        time_pen = None
        if self._time_penalty_weight != 0.0:
            time_pen = step_reward.new_zeros(self.num_envs)
            time_pen[live_mask] = self._time_penalty_weight
            step_reward = step_reward + time_pen
            if getattr(self, "_time_penalty_sum", None) is not None:
                accumulate_time_episode_reward(
                    self._time_penalty_sum,
                    self._time_penalty_weight,
                    live_mask,
                )
        self._last_time_penalty = time_pen

        action_rate_pen = None
        if actions is not None and self._action_rate_weight != 0.0:
            act = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
            if act.ndim == 1:
                act = act.unsqueeze(0)
            valid_before = self._prev_action_valid.to(device=self.device)
            same = (
                self._prev_action is not None
                and tuple(self._prev_action.shape) == tuple(act.shape)
            )
            rate = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            if same:
                rate = action_rate_l2(act, self._prev_action.to(device=act.device))
            # Held leftover commands are not a new motion. A row with no
            # previous command, including the step after a teleport, is not
            # a rate either.
            charge_row = (
                live_mask
                & valid_before
                & ~self._chunk_hold.to(device=live_mask.device)
            )
            action_rate_pen = self._action_rate_weight * rate
            action_rate_pen = torch.where(
                charge_row,
                action_rate_pen,
                torch.zeros_like(action_rate_pen),
            )
            step_reward = step_reward + action_rate_pen
            self._action_rate_sum = self._action_rate_sum + action_rate_pen.to(
                device=self._action_rate_sum.device,
                dtype=self._action_rate_sum.dtype,
            )
            self._prev_action = act.detach().clone()
            now_valid = torch.ones(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            cleared = valid_before & ~self._prev_action_valid.to(device=self.device)
            for reset_ids in (isaac_reset_ids, cri_reset_ids, rewind_ids):
                if int(reset_ids.numel()) > 0:
                    cleared[reset_ids.to(device=self.device)] = True
            now_valid[cleared] = False
            self._prev_action_valid = now_valid
        self._last_action_rate = action_rate_pen

        self._last_task_success = r_task > 0
        step_reward, terminations = self._augment_step_reward(
            step_reward, terminations, was_frozen
        )
        step_reward = zero_paused_reward(step_reward, self._reward_pause)
        # A rewind in the post-success gap is still a rewind. Charge it
        # after the gap clear so that clear does not drop the cost.
        rewind_penalty = float(getattr(self, "_cri_rewind_penalty", 0.0))
        if rewind_penalty != 0.0 and int(rewind_ids.numel()) > 0:
            rewind_hit = torch.zeros(
                self.num_envs, dtype=torch.bool, device=step_reward.device
            )
            rewind_hit[rewind_ids.to(device=step_reward.device)] = True
            charge = cri_rewind_penalty_reward(rewind_hit, rewind_penalty)
            step_reward = step_reward + charge.to(dtype=step_reward.dtype)
            penalty_sum = getattr(self, "_cri_rewind_penalty_sum", None)
            if penalty_sum is not None:
                penalty_sum += charge.to(
                    device=penalty_sum.device, dtype=penalty_sum.dtype
                )
        if self._last_cri_ovf_term is not None:
            self._cri_ovf_term_count = self._cri_ovf_term_count + (
                self._last_cri_ovf_term.to(dtype=self._cri_ovf_term_count.dtype)
            )
        if ovf is not None and getattr(self, "_cri_penalty_sum", None) is not None:
            accumulate_cri_episode_reward(
                self._cri_ovf_sum,
                self._cri_penalty_sum,
                ovf,
                self._cri_penalty_weight,
            )
            if (
                self._cri_ovf_termination_enabled
                and self._last_cri_ovf_term is not None
            ):
                self._cri_penalty_sum = self._cri_penalty_sum + (
                    self._cri_ovf_term_penalty
                    * self._last_cri_ovf_term.to(
                        device=self._cri_penalty_sum.device,
                        dtype=self._cri_penalty_sum.dtype,
                    )
                )

        # Past the handle-bar limit the attempt ends without a success bonus.
        # The termination is applied after ``_augment_step_reward``, which
        # treats an earlier done as the door-open signal.
        far = self._hand_left_scene_mask()
        if far is not None:
            far = far.reshape(-1).bool().to(device=self.device)
            if hold_after_done:
                far = far & ~was_frozen.reshape(-1).to(device=far.device)
            if bool(far.any()):
                far_reset_ids = torch.nonzero(far, as_tuple=False).reshape(-1)
                terminations = terminations | far.reshape_as(terminations)
                reset_obs_raw, _ = self.env.reset(env_ids=far_reset_ids)
                reset_obs = self._wrap_obs(reset_obs_raw)
                obs = overwrite_frozen_obs(obs, reset_obs, far)
                self._sync_after_isaac_reset(far_reset_ids)
                if self._prev_action_valid is not None:
                    self._prev_action_valid[far_reset_ids.to(device=self.device)] = (
                        False
                    )

        self._remember_q(obs)
        post_reset_ids = merge_hold_row_ids(
            isaac_reset_ids, cri_reset_ids, rewind_ids, far_reset_ids
        )
        if int(post_reset_ids.numel()) > 0 and obs.get("states") is not None:
            self._chunk_hold, self._chunk_hold_actions = set_chunk_hold(
                self._chunk_hold,
                self._chunk_hold_actions,
                obs["states"],
                post_reset_ids,
            )
        gap_ids = merge_hold_row_ids(isaac_reset_ids, far_reset_ids)
        if (not hold_after_done) and int(gap_ids.numel()) > 0:
            self._post_success_gap[gap_ids.to(device=self.device)] = True
        if cri_pre is not None:
            # The pose in this observation is the command that this CRI
            # certifies. The next action reads the two together.
            if isinstance(obs, dict):
                obs["cri"] = cri_pre.detach().clone()
            self._store_cri_pre(cri_pre)
            if int(post_reset_ids.numel()) > 0:
                zero_rows(self._cri_obs_cache, post_reset_ids)
                if isinstance(obs, dict) and obs.get("cri") is not None:
                    zero_rows(obs["cri"], post_reset_ids)
        self._elapsed_steps += 1
        truncations = (self.elapsed_steps >= self.cfg.max_episode_steps) | truncations
        step_reward = self._apply_timeout_failure_penalty(step_reward, truncations)
        dones = terminations | truncations

        infos = self._record_metrics(step_reward, terminations, {})
        if self.ignore_terminations:
            infos["episode"]["success_at_end"] = terminations
            terminations[:] = False

        infos = self._attach_traj_info(
            infos,
            obs,
            actions=actions,
            action_raw=actions_raw,
            cri_pre=cri_pre,
            ovf=ovf,
        )

        _auto_reset = auto_reset and self.auto_reset
        if dones.any() and _auto_reset:
            obs, infos = self._handle_auto_reset(dones, obs, infos)
            self._clear_hold(torch.arange(self.num_envs, device=self.device)[dones])

        if hold_after_done:
            if actions is not None:
                self._hold_actions = update_hold_actions(
                    self._hold_actions, actions, was_frozen
                )
            self._hold_obs = clone_obs(obs)
            self._frozen = was_frozen | dones.to(device=was_frozen.device)

        self._trace_step_reward(step_reward, terminations, truncations)
        return obs, step_reward, terminations, truncations, infos

    def _trace_step_reward(self, step_reward, terminations, truncations) -> None:
        """Append one reward row per env when ``RLINF_REWARD_TRACE`` is set."""
        path = os.environ.get("RLINF_REWARD_TRACE")
        if not path:
            return
        step = int(self.elapsed_steps.reshape(-1)[0].item())
        reward = step_reward.detach().reshape(-1).float().cpu()
        terminated = terminations.detach().reshape(-1).bool().cpu()
        truncated = truncations.detach().reshape(-1).bool().cpu()
        paused = self._reward_pause.detach().reshape(-1).bool().cpu()
        gap = self._post_success_gap.detach().reshape(-1).bool().cpu()
        success = self.success_once.detach().reshape(-1).bool().cpu()
        ret = self.returns.detach().reshape(-1).float().cpu()
        time_pen = getattr(self, "_last_time_penalty", None)
        if time_pen is None:
            time_pen = torch.zeros_like(reward)
        else:
            time_pen = time_pen.detach().reshape(-1).float().cpu()
        door = getattr(self, "_last_door_openness", None)
        if door is None:
            door = torch.zeros_like(reward)
        else:
            door = door.detach().reshape(-1).float().cpu()
        task = getattr(self, "_last_task_success", None)
        if task is None:
            task = torch.zeros_like(terminated)
        else:
            task = task.detach().reshape(-1).bool().cpu()
        reach = getattr(self, "reach_once", None)
        if reach is None:
            reach = torch.zeros_like(terminated)
        else:
            reach = reach.detach().reshape(-1).bool().cpu()
        new_file = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as handle:
            if new_file:
                handle.write(
                    "step,env,reward,time_penalty,door_openness,terminated,"
                    "truncated,paused,gap,task_success,success_once,reach_once,"
                    "return\n"
                )
            for env_id in range(int(reward.shape[0])):
                handle.write(
                    f"{step},{env_id},{reward[env_id].item():.8f},"
                    f"{time_pen[env_id].item():.8f},{door[env_id].item():.8f},"
                    f"{int(terminated[env_id])},{int(truncated[env_id])},"
                    f"{int(paused[env_id])},{int(gap[env_id])},"
                    f"{int(task[env_id])},{int(success[env_id])},"
                    f"{int(reach[env_id])},{ret[env_id].item():.8f}\n"
                )
