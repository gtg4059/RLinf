# Copyright 2026 The RLinf Authors.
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

import pytest
import torch

from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.filter import (
    abs_joint_to_qd_nom,
    apply_filtered_arm_targets,
    shift_cri_filter_obs,
    write_arm_columns,
)
from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.constants import (
    CRI_OVF_TERM_PENALTY,
    ISAACLAB_STEP_DT,
    TIME_PENALTY_WEIGHT,
)
from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.rewards import (
    CRI_OVF_REWARD_KEY,
    TIME_PENALTY_REWARD_KEY,
    accumulate_cri_episode_reward,
    accumulate_time_episode_reward,
    apply_cri_chunk_penalty,
    apply_cri_soft_arm_limit,
    cri_episode_reward_logs,
    cri_exceed_linear,
    cri_exceed_settings,
    cri_ovf_exp,
    cri_ovf_reward,
    cri_rewind_penalty_reward,
    cri_ovf_termination_step_penalty,
    cri_ovf_violated,
    action_rate_l2,
    cri_soft_approach_scale,
    time_episode_reward_logs,
    time_penalty_live_mask,
    time_step_penalty,
)


def test_action_rate_l2_is_squared_command_change():
    prev = torch.zeros(2, 3)
    action = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    rate = action_rate_l2(action, prev)
    assert rate.tolist() == pytest.approx([1.0, 4.0])
    assert (-0.05 * rate).tolist() == pytest.approx([-0.05, -0.2])


def test_cri_ovf_exp_zero_at_rest():
    cri = torch.zeros(2, 9)
    pen = cri_ovf_exp(cri, limit=0.96, sigma=20.0, ovf_threshold=2.0)
    assert pen.shape == (2,)
    assert torch.allclose(pen, torch.zeros(2), atol=1e-6)


def test_cri_ovf_exp_one_at_limit():
    cri = torch.zeros(1, 9)
    cri[0, -1] = 0.96
    pen = cri_ovf_exp(cri, limit=0.96, sigma=20.0, ovf_threshold=2.0)
    assert float(pen[0]) == pytest.approx(1.0, abs=1e-5)


def test_cri_ovf_exp_grows_past_limit():
    at_limit = torch.full((1, 9), 0.96)
    above = torch.full((1, 9), 1.48)
    p_lim = cri_ovf_exp(at_limit, limit=0.96, sigma=20.0, ovf_threshold=2.0)
    p_hi = cri_ovf_exp(above, limit=0.96, sigma=20.0, ovf_threshold=2.0)
    assert float(p_hi[0]) > float(p_lim[0])
    assert float(p_hi[0]) == pytest.approx(1.5, abs=1e-5)


def test_cri_ovf_exp_per_row_limit_spares_the_handle():
    """CRI 2 is the cap. A limit of 3 pays nothing; 0.96 pays the full barrier."""
    cri = torch.full((2, 9), 2.0)
    pen = cri_ovf_exp(
        cri,
        limit=torch.tensor([0.96, 3.0]),
        sigma=20.0,
        ovf_threshold=2.0,
    )
    assert float(pen[0]) == pytest.approx(2.0, abs=1e-4)
    assert float(pen[1]) == pytest.approx(0.0, abs=1e-4)


def test_cri_exceed_linear_is_one_plus_excess_past_the_limit():
    cri = torch.tensor([[0.5], [0.96], [1.46], [2.0]])
    term = cri_exceed_linear(cri, limit=0.96)
    assert term.tolist() == pytest.approx([0.0, 1.0, 1.5, 2.04])
    per_row = cri_exceed_linear(
        torch.full((2, 9), 2.0),
        limit=torch.tensor([0.96, 3.0]),
    )
    assert float(per_row[0]) == pytest.approx(2.04)
    assert float(per_row[1]) == pytest.approx(0.0)


def test_cri_chunk_penalty_is_once_per_exceeding_chunk():
    rewards = torch.tensor(
        [
            [0.1, 0.1, 0.1],
            [0.2, 0.2, 0.2],
            [0.0, 0.0, 0.0],
        ]
    )
    charged = apply_cri_chunk_penalty(
        rewards, torch.tensor([True, False, True]), -0.1
    )
    assert charged[0].sum().item() == pytest.approx(0.2)
    assert charged[1].tolist() == pytest.approx([0.2, 0.2, 0.2])
    assert charged[2].sum().item() == pytest.approx(-0.1)
    assert charged[0, -1].item() == pytest.approx(0.0)
    assert rewards[0].sum().item() == pytest.approx(0.3)
    untouched = apply_cri_chunk_penalty(
        rewards, torch.tensor([False, False, False]), -0.1
    )
    assert untouched is rewards


def test_cri_exceed_mode_trigger():
    assert cri_exceed_settings(
        "soft", boundary_rewind=True, termination=True, penalty_weight=-0.01
    ) == ("soft", False, True, -0.01)
    assert cri_exceed_settings(
        "hard", boundary_rewind=False, termination=True, penalty_weight=-0.01
    ) == ("hard", True, False, 0.0)
    assert cri_exceed_settings(
        "reset", boundary_rewind=True, termination=False, penalty_weight=-0.01
    ) == ("reset", False, True, 0.0)
    assert cri_exceed_settings(
        None, boundary_rewind=True, termination=False, penalty_weight=0.0
    ) == (None, True, False, 0.0)
    with pytest.raises(ValueError):
        cri_exceed_settings(
            "nope", boundary_rewind=True, termination=False, penalty_weight=0.0
        )


def test_cri_rewind_penalty_charges_only_the_rewound_rows():
    """Each rewind pays -0.1. A row that stays put pays nothing."""
    rewind = torch.tensor([True, False, True])
    charge = cri_rewind_penalty_reward(rewind, -0.1)
    assert charge.tolist() == pytest.approx([-0.1, 0.0, -0.1])


def test_cri_soft_approach_scale_slows_before_the_limit():
    cri = torch.tensor([[0.0], [0.96], [1.5]])
    scale = cri_soft_approach_scale(cri, limit=0.96, sigma=20.0)
    assert float(scale[0]) == pytest.approx(1.0, abs=1e-5)
    assert float(scale[1]) == pytest.approx(1.0, abs=1e-5)
    assert float(scale[2]) == pytest.approx(1.0, abs=1e-5)
    near = cri_soft_approach_scale(torch.tensor([[0.90]]), limit=0.96, sigma=20.0)
    assert 0.0 < float(near[0]) < 1.0


def test_apply_cri_soft_arm_limit_blends_arm_and_keeps_gripper():
    actions = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.4]])
    pose = torch.zeros(1, 7)
    cri = torch.tensor([[0.90]])
    out = apply_cri_soft_arm_limit(actions, pose, cri, limit=0.96, sigma=20.0)
    assert float(out[0, -1]) == pytest.approx(0.4)
    assert float(out[0, 0]) < 1.0
    assert float(out[0, 0]) > 0.0
    held = apply_cri_soft_arm_limit(
        actions,
        pose,
        cri,
        limit=0.96,
        sigma=20.0,
        row_mask=torch.tensor([False]),
    )
    assert torch.equal(held, actions)


def test_cri_ovf_exp_weight_scale():
    cri = torch.zeros(1, 9)
    cri[0, 0] = 0.96
    pen = cri_ovf_exp(cri)
    reward = -0.02 * pen
    assert float(reward[0]) == pytest.approx(-0.02, abs=1e-5)


def test_cri_episode_reward_logs_match_isaaclab_episode_sum():
    ovf_sum = torch.zeros(2)
    penalty_sum = torch.zeros(2)
    accumulate_cri_episode_reward(ovf_sum, penalty_sum, torch.tensor([0.0, 1.0]), -0.002)
    accumulate_cri_episode_reward(ovf_sum, penalty_sum, torch.tensor([0.5, 1.0]), -0.002)
    logs = cri_episode_reward_logs(penalty_sum)
    assert torch.allclose(logs[CRI_OVF_REWARD_KEY], torch.tensor([-0.001, -0.004]))
    assert torch.allclose(
        cri_ovf_reward(torch.tensor([0.5, 1.0]), -0.002),
        torch.tensor([-0.001, -0.002]),
    )


def test_apply_filtered_arm_targets_keeps_unfiltered_action():
    """``qd_cmd == (q_tgt - q) / dt`` rebuilds the policy arm target."""
    dt = 1.0 / 15.0
    q = torch.zeros(2, 7)
    q_tgt = torch.zeros(2, 7)
    q_tgt[:, 0] = 0.15
    q_tgt[:, 3] = -0.3
    actions = torch.zeros(2, 8)
    actions[:, :7] = q_tgt
    actions[:, 7] = torch.tensor([0.0, 1.0])
    qd_nom = abs_joint_to_qd_nom(q_tgt, q, dt=dt)
    out = apply_filtered_arm_targets(actions, q, qd_nom, dt)
    assert torch.allclose(out[:, :7], q_tgt)
    assert torch.equal(out[:, 7], actions[:, 7])


def test_apply_filtered_arm_targets_follows_qd_cmd():
    dt = 1.0 / 15.0
    q = torch.zeros(1, 7)
    actions = torch.zeros(1, 8)
    actions[0, 0] = 0.15
    actions[0, 7] = 1.0
    qd_cmd = torch.zeros(1, 7)
    qd_cmd[0, 0] = 0.15 / dt / 2.0
    out = apply_filtered_arm_targets(actions, q, qd_cmd, dt)
    assert torch.allclose(out[0, 0], torch.tensor(0.075))
    assert float(out[0, 7]) == 1.0
    assert torch.equal(actions[0, :7], torch.tensor([0.15, 0, 0, 0, 0, 0, 0]))


def _filter_env(q, solver, dt):
    from types import SimpleNamespace

    limit = torch.tensor([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
    return SimpleNamespace(
        _cri_filter_enabled=True,
        _compute_cri=True,
        _last_q=q,
        device=torch.device("cpu"),
        _cri_step_dt=dt,
        _cri_solve_count=0,
        _arm_qd_limit=lambda: limit,
        _get_cri_solver=lambda: solver,
    )


def test_enabled_cri_filter_sends_the_linear_velocity_command():
    """A projected approach speed replaces the whole arm command for that row."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    q = torch.zeros(2, 7)
    actions = torch.zeros(2, 8)
    # Joint 0 asks for 15 rad/s and is clipped to 2.175 before the QP.
    # Joint 3 is the component along g = J^T dir and comes back at 0.4.
    actions[:, 0] = 1.0
    actions[:, 3] = 0.12
    actions[:, 7] = torch.tensor([0.0, 1.0])

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            got = qd_in.detach().cpu()
            assert float(got[0, 0]) <= 2.175 + 1e-5
            cmd = got.numpy().copy()
            cmd[:, 3] = 0.4
            cri = torch.zeros(qd_in.shape[0], 9)
            cri[:, 0] = 1.70
            return {"qd_cmd": cmd, "cri_pre": cri}

    env = _filter_env(q, _Solver(), dt)
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert torch.allclose(out[:, 0], torch.full((2,), 2.175 * dt))
    assert torch.allclose(out[:, 3], torch.full((2,), 0.4 * dt))
    assert torch.allclose(out[:, 1], torch.zeros(2))
    assert torch.equal(out[:, 7], actions[:, 7])
    assert torch.equal(actions[:, 0], torch.full((2,), 1.0))
    assert env._cri_solve_count == 1

    live = torch.tensor([True, False])
    masked = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(
        env, actions, row_mask=live
    )
    assert torch.allclose(masked[0, 0], torch.tensor(2.175 * dt))
    assert torch.allclose(masked[0, 3], torch.tensor(0.4 * dt))
    assert torch.allclose(masked[1, :7], actions[1, :7])

    env._cri_filter_enabled = False
    before = env._cri_solve_count
    clipped = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert env._cri_solve_count == before
    assert torch.allclose(clipped[:, 0], torch.full((2,), 2.175 * dt))
    assert torch.allclose(clipped[:, 3], actions[:, 3])


def test_near_handle_row_skips_the_command_filter():
    """A row marked near the handle keeps the policy target. CRI is unread."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    actions = torch.zeros(2, 8)
    actions[:, 0] = 0.12

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cmd = qd_in.detach().cpu().numpy().copy()
            cmd[:, 0] = 0.2
            return {"qd_cmd": cmd, "cri_pre": torch.ones(qd_in.shape[0], 9)}

    env = _filter_env(torch.zeros(2, 7), _Solver(), dt)
    env._cri_filter_suppressed = lambda n, device: torch.tensor(
        [True, False], device=device
    )
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert torch.allclose(out[0, 0], torch.tensor(0.12))
    assert torch.allclose(out[1, 0], torch.tensor(0.2 * dt))


def test_low_requested_cri_keeps_the_full_speed():
    """A library command equal to the request leaves the arm target unchanged."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    actions = torch.zeros(1, 8)
    actions[0, 0] = 0.12

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cri = torch.full((qd_in.shape[0], 9), 0.16)
            return {"qd_cmd": qd_in.detach().cpu().numpy(), "cri_pre": cri}

    env = _filter_env(torch.zeros(1, 7), _Solver(), dt)
    env.num_envs = 1
    env._filter_qd_req_sum = torch.zeros(1)
    env._filter_qd_used_sum = torch.zeros(1)
    env._filter_keep_sum = torch.zeros(1)
    env._filter_steps = torch.zeros(1)
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert torch.allclose(out[0, 0], torch.tensor(0.12))
    metrics = IsaaclabPickPlaceCubePlateEnv._filter_speed_metrics(env)
    assert torch.allclose(metrics["filter_keep"], torch.tensor(1.0))
    assert float(metrics["filter_qd_req"]) == pytest.approx(0.12 * 15.0)


def test_cri_filter_keeps_far_target_when_solver_passes_velocity():
    """A request past the speed limit is one clipped step when the QP agrees."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    q = torch.zeros(1, 7)
    actions = torch.zeros(1, 8)
    actions[0, 0] = 1.0

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            got = qd_in.detach().cpu()
            assert float(got[0, 0]) <= 2.175 + 1e-5
            return {"qd_cmd": got.numpy()}

    env = _filter_env(q, _Solver(), dt)
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert torch.allclose(out[:, 0], torch.tensor(2.175 * dt))
    assert torch.allclose(out[:, 1:7], torch.zeros(1, 6))


def test_dll_cri_next_is_the_certificate_without_a_second_solve():
    """A non-empty cri_next is the stored CRI. AtMotionState does not run."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    actions = torch.zeros(1, 8)
    actions[0, 0] = 0.12

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cmd = qd_in.detach().cpu().numpy().copy()
            cmd[:, 0] *= 0.5
            cri = torch.full((qd_in.shape[0], 9), 0.33)
            return {"qd_cmd": cmd, "cri_pre": cri, "cri_next": cri + 0.1}

        def cri_at_motion_state(self, q_in, qd_in):
            raise AssertionError("cri_next already certifies qd_cmd")

    env = _filter_env(torch.zeros(1, 7), _Solver(), dt)
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert torch.allclose(out[:, 0], torch.tensor(0.5 * 0.12))
    assert torch.allclose(env._cert_cri[:, 0], torch.tensor([0.43]))


def test_training_scales_an_over_limit_certificate_without_atmotionstate():
    """A peak at 0.96 is sent at 0.1. Training keeps cri_next."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    actions = torch.zeros(2, 8)
    actions[:, 0] = 0.12

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cmd = torch.zeros_like(qd_in)
            cmd[:, 0] = 0.4
            cri = torch.zeros(qd_in.shape[0], 9)
            cri[:, 0] = torch.tensor([1.20, 0.50])
            return {"qd_cmd": cmd, "cri_next": cri}

        def cri_at_motion_state(self, q_in, qd_in):
            raise AssertionError("training does not recompute the slowed command")

    env = _filter_env(torch.zeros(2, 7), _Solver(), dt)
    env._cri_limit = 0.96
    env._cri_hard_scale = 0.1
    env._cri_post_recompute = False
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert torch.allclose(out[0, 0], torch.tensor(0.04 * dt))
    assert torch.allclose(out[1, 0], torch.tensor(0.4 * dt))
    assert torch.allclose(env._cert_qd[0, 0], torch.tensor(0.04))
    assert torch.allclose(env._cert_qd[1, 0], torch.tensor(0.4))
    assert torch.allclose(env._cert_cri[:, 0], torch.tensor([1.20, 0.50]))


def test_evaluation_recomputes_cri_on_the_slowed_command():
    """Evaluation calls AtMotionState with the 0.1 velocity."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    actions = torch.zeros(1, 8)
    actions[0, 0] = 0.12

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cmd = torch.zeros_like(qd_in)
            cmd[:, 0] = 0.4
            return {"qd_cmd": cmd, "cri_next": torch.full((qd_in.shape[0], 9), 1.2)}

        def cri_at_motion_state(self, q_in, qd_in):
            self.qd0 = float(torch.as_tensor(qd_in).reshape(-1)[0])
            self.q0 = float(torch.as_tensor(q_in).reshape(-1)[0])
            return torch.full((1, 9), 0.2)

    solver = _Solver()
    env = _filter_env(torch.zeros(1, 7), solver, dt)
    env._cri_limit = 0.96
    env._cri_hard_scale = 0.1
    env._cri_post_recompute = True
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert solver.qd0 == pytest.approx(0.04)
    assert solver.q0 == pytest.approx(0.04 * dt)
    assert torch.allclose(out[0, 0], torch.tensor(0.04 * dt))
    assert torch.allclose(env._cert_cri[:, 0], torch.tensor([0.2]))


def test_suppressed_row_still_forwards_its_own_command():
    """cri_next covers the filtered row. The near-handle row is forwarded alone."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    actions = torch.zeros(2, 8)
    actions[:, 0] = 0.12

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cmd = qd_in.detach().cpu().numpy().copy()
            cmd[:, 0] = 0.2
            n = qd_in.shape[0]
            return {
                "qd_cmd": cmd,
                "cri_pre": torch.ones(n, 9),
                "cri_next": torch.full((n, 9), 0.4),
            }

        def cri_at_motion_state(self, q_in, qd_in):
            self.n = int(torch.as_tensor(q_in).shape[0])
            self.qd0 = float(torch.as_tensor(qd_in).reshape(-1)[0])
            return torch.full((self.n, 9), 0.7)

    solver = _Solver()
    env = _filter_env(torch.zeros(2, 7), solver, dt)
    env._cri_filter_suppressed = lambda n, device: torch.tensor(
        [True, False], device=device
    )
    IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert solver.n == 1
    assert solver.qd0 == pytest.approx(0.12 / dt)
    assert torch.allclose(env._cert_cri[0, 0], torch.tensor(0.7))
    assert torch.allclose(env._cert_cri[1, 0], torch.tensor(0.4))


def test_certificate_pose_is_the_next_cri_input():
    """The next CRI input is q + qd_cmd * dt and qd_cmd, not a later measurement."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    q = torch.zeros(1, 7)
    q[0, 1] = 0.2
    actions = torch.zeros(1, 8)
    actions[0, 0] = 0.12
    actions[0, 1] = 0.2

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cmd = qd_in.detach().cpu().numpy().copy()
            cmd[:, 0] *= 0.5
            return {"qd_cmd": cmd, "cri_pre": torch.full((qd_in.shape[0], 9), 1.2)}

        def cri_at_motion_state(self, q_in, qd_in):
            self.q = torch.as_tensor(q_in, dtype=torch.float32).clone()
            self.qd = torch.as_tensor(qd_in, dtype=torch.float32).clone()
            cri = torch.zeros(self.q.shape[0], 9)
            cri[:, 0] = 0.4
            return cri

    solver = _Solver()
    env = _filter_env(q, solver, dt)
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    qd = torch.zeros(1, 7)
    qd[0, 0] = 0.5 * (0.12 / dt)
    q_next = q + qd * dt
    assert torch.allclose(out[:, :7], q_next)
    assert torch.allclose(env._cert_q, q_next)
    assert torch.allclose(env._cert_qd, qd)
    assert torch.allclose(solver.q[:, :7], q_next)
    assert torch.allclose(solver.qd[:, :7], qd)
    assert torch.allclose(env._cert_cri[:, 0], torch.tensor([0.4]))

    obs = {
        "states": torch.zeros(1, 8),
        "joint_vel": torch.ones(1, 7),
    }
    IsaaclabPickPlaceCubePlateEnv._stamp_certified_arm(env, obs)
    assert torch.allclose(obs["states"][:, :7], q_next)
    assert torch.allclose(obs["joint_vel"], qd)
    measured = torch.full((1, 7), 9.0)
    obs["states"][:, :7] = measured
    obs["joint_vel"] = measured
    IsaaclabPickPlaceCubePlateEnv._stamp_certified_arm(env, obs)
    assert torch.allclose(obs["states"][:, :7], q_next)
    assert torch.allclose(obs["joint_vel"], qd)


def test_rollback_limit_filters_only_the_middle_band():
    """Peaks in [0.96, 1.99) use qd_cmd. A peak at 1.99 keeps the target."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    actions = torch.zeros(3, 8)
    actions[:, 0] = 0.12
    actions[:, 7] = torch.tensor([0.2, 0.4, 0.6])

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cmd = qd_in.detach().cpu().numpy().copy()
            cmd[:, 0] = 0.4
            cri = torch.zeros(qd_in.shape[0], 9)
            cri[:, 0] = torch.tensor([1.70, 2.10, 0.50])
            return {"qd_cmd": cmd, "cri_pre": cri}

        def cri_at_motion_state(self, q_in, qd_in):
            del q_in, qd_in
            return torch.full((3, 9), 0.4)

    env = _filter_env(torch.zeros(3, 7), _Solver(), dt)
    env._cri_limit = 0.96
    env._cri_rollback_limit = 1.99
    env.num_envs = 3
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert torch.allclose(out[0, 0], torch.tensor(0.4 * dt))
    assert torch.allclose(out[1, 0], torch.tensor(0.12))
    assert torch.allclose(out[2, 0], torch.tensor(0.12))
    assert torch.equal(out[:, 7], actions[:, 7])
    assert torch.equal(actions[:, 0], torch.full((3,), 0.12))
    assert env._cri_rollback_rows.tolist() == [False, True, False]


def test_filtered_command_at_the_rollback_limit_keeps_the_request():
    """A filtered prediction still at 1.99 drops qd_cmd and marks rewind."""
    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    dt = 1.0 / 15.0
    actions = torch.zeros(1, 8)
    actions[0, 0] = 0.12
    actions[0, 7] = 0.4

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            cmd = qd_in.detach().cpu().numpy().copy()
            cmd[:, 0] = 0.4
            return {"qd_cmd": cmd, "cri_pre": torch.full((1, 9), 1.20)}

        def cri_at_motion_state(self, q_in, qd_in):
            del q_in
            peak = 2.5 if float(qd_in.reshape(-1)[0]) < 1.0 else 0.2
            return torch.full((1, 9), peak)

    env = _filter_env(torch.zeros(1, 7), _Solver(), dt)
    env._cri_limit = 0.96
    env._cri_rollback_limit = 1.99
    env.num_envs = 1
    out = IsaaclabPickPlaceCubePlateEnv._apply_enabled_cri_filter(env, actions)
    assert torch.allclose(out[0, 0], torch.tensor(0.12))
    assert torch.allclose(out[0, 7], torch.tensor(0.4))
    assert env._cri_rollback_rows.tolist() == [True]
    assert torch.allclose(env._cert_qd[0, 0], torch.tensor(0.12 / dt))


def test_abs_joint_to_qd_nom_matches_isaaclab():
    q = torch.zeros(2, 7)
    q_tgt = torch.zeros(2, 7)
    q_tgt[:, 0] = 0.04
    qd = abs_joint_to_qd_nom(q_tgt, q, dt=0.02)
    assert torch.allclose(qd[:, 0], torch.tensor([2.0, 2.0]))
    assert torch.allclose(qd[:, 1:], torch.zeros(2, 6))


def test_cri_ovf_violated_at_and_below_threshold():
    below = torch.full((2, 9), 0.95)
    at = torch.full((2, 9), 0.96)
    above = torch.full((2, 9), 1.1)
    assert not bool(cri_ovf_violated(below, threshold=0.96).any())
    assert bool(cri_ovf_violated(at, threshold=0.96).all())
    assert bool(cri_ovf_violated(above, threshold=0.96).all())


def test_cri_ovf_violated_accepts_a_per_row_limit():
    cri = torch.tensor([[1.5, 0.1], [2.0, 0.0], [2.0, 0.0]])
    hit = cri_ovf_violated(cri, threshold=torch.tensor([0.96, 2.0, 3.0]))
    assert hit.tolist() == [True, True, False]


def test_cri_ovf_termination_penalty_is_success_reward_third():
    expected = -ISAACLAB_STEP_DT / 3.0
    assert CRI_OVF_TERM_PENALTY == pytest.approx(expected)
    assert cri_ovf_termination_step_penalty() == pytest.approx(expected)
    assert cri_ovf_termination_step_penalty() == pytest.approx(-0.022222, abs=1e-4)


def test_time_step_penalty_is_dt_over_100():
    expected = -ISAACLAB_STEP_DT / 100.0
    assert TIME_PENALTY_WEIGHT == pytest.approx(expected)
    assert time_step_penalty() == pytest.approx(expected)
    assert time_step_penalty() == pytest.approx(-0.0006666667, abs=1e-9)


def test_time_step_penalty_30_steps_is_success_third():
    saved = 30.0 * abs(time_step_penalty())
    assert saved == pytest.approx(0.3 * ISAACLAB_STEP_DT, abs=1e-9)
    assert saved == pytest.approx(ISAACLAB_STEP_DT / 3.0, abs=3e-3)


def test_time_episode_reward_logs_skip_frozen():
    penalty_sum = torch.zeros(2)
    live = torch.tensor([True, False])
    accumulate_time_episode_reward(penalty_sum, -0.001, live)
    accumulate_time_episode_reward(penalty_sum, -0.001, live)
    logs = time_episode_reward_logs(penalty_sum)
    assert torch.allclose(logs[TIME_PENALTY_REWARD_KEY], torch.tensor([-0.002, 0.0]))


def test_time_penalty_live_mask_stops_after_first_success():
    success_once = torch.tensor([False, True, False])
    mask = time_penalty_live_mask(3, success_once=success_once)
    assert torch.equal(mask, torch.tensor([True, False, True]))


def test_time_penalty_live_mask_success_step_still_pays():
    """``success_once`` flips after the reward, so the hit step is charged."""
    success_once = torch.zeros(2, dtype=torch.bool)
    before = time_penalty_live_mask(2, success_once=success_once)
    success_once[0] = True
    after = time_penalty_live_mask(2, success_once=success_once)
    assert torch.equal(before, torch.tensor([True, True]))
    assert torch.equal(after, torch.tensor([False, True]))


def test_time_penalty_live_mask_until_horizon_pays_after_the_open():
    mask = time_penalty_live_mask(
        2,
        hold_after_done=True,
        was_frozen=torch.tensor([True, False]),
        success_once=torch.tensor([True, True]),
        until_horizon=True,
    )
    assert torch.equal(mask, torch.tensor([True, True]))


def test_time_penalty_live_mask_hold_after_done_still_skips_frozen():
    was_frozen = torch.tensor([True, False])
    success_once = torch.tensor([False, False])
    mask = time_penalty_live_mask(
        2,
        hold_after_done=True,
        was_frozen=was_frozen,
        success_once=success_once,
    )
    assert torch.equal(mask, torch.tensor([False, True]))


def test_time_penalty_sum_only_until_first_success():
    penalty_sum = torch.zeros(2)
    success_once = torch.zeros(2, dtype=torch.bool)
    for step in range(5):
        live = time_penalty_live_mask(2, success_once=success_once)
        accumulate_time_episode_reward(penalty_sum, -0.001, live)
        if step == 1:
            success_once[0] = True
    logs = time_episode_reward_logs(penalty_sum)
    # env0: steps 0-1 (success on step 1), env1: all 5 steps
    assert torch.allclose(logs[TIME_PENALTY_REWARD_KEY], torch.tensor([-0.002, -0.005]))


def test_write_arm_columns_keeps_the_idle_row_and_the_gripper():
    full = torch.zeros(2, 9)
    full[1, 3] = 4.0
    arm = torch.ones(2, 7)
    rows = torch.tensor([True, False])
    out = write_arm_columns(full, arm, rows, list(range(7)))
    assert torch.equal(out[0, :7], torch.ones(7))
    assert float(out[0, 8]) == 0.0
    assert float(out[1, 3]) == 4.0


def test_physics_hook_writes_velocity_then_commits_the_control_step():
    """Each substep starts at qd_cmd. The pose is written once after the step."""
    from types import SimpleNamespace

    from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.env import (
        IsaaclabPickPlaceCubePlateEnv,
    )

    class _View:
        def __init__(self):
            self.pos = torch.zeros(1, 9)
            self.vel = torch.zeros(1, 9)
            self.velocity_writes = 0

        def get_dof_positions(self):
            return self.pos

        def get_dof_velocities(self):
            return self.vel

        def set_dof_positions(self, position, indices=None):
            del indices
            self.pos = position.clone()

        def set_dof_velocities(self, velocity, indices=None):
            del indices
            self.vel = velocity.clone()
            self.velocity_writes += 1

    class _Robot:
        joint_names = [f"panda_joint{i}" for i in range(1, 8)] + [
            "panda_finger_joint1",
            "panda_finger_joint2",
        ]

        def __init__(self):
            self.root_physx_view = _View()
            self._ALL_INDICES = slice(None)
            self.targets = []

        def set_joint_velocity_target(self, velocity):
            self.targets.append(velocity.clone())

    class _Sim:
        def __init__(self):
            self.forwards = 0
            self.substeps = 0

        def step(self, render=True):
            del render
            self.substeps += 1

        def forward(self):
            self.forwards += 1

    robot = _Robot()
    sim = _Sim()
    q = torch.zeros(1, 7)
    q[0, 0] = 0.2
    qd = torch.zeros(1, 7)
    qd[0, 0] = 0.3
    host = IsaaclabPickPlaceCubePlateEnv.__new__(IsaaclabPickPlaceCubePlateEnv)
    host.env = SimpleNamespace(sim=sim, scene={"robot": robot})
    host._cert_q = q
    host._cert_qd = qd
    host._cert_rows = torch.tensor([True])
    host._arm_physx_ids_cache = None
    IsaaclabPickPlaceCubePlateEnv._install_dll_physics_hook(host)
    for _ in range(4):
        sim.step()
        assert float(robot.root_physx_view.vel[0, 0]) == pytest.approx(0.3)
        assert float(robot.root_physx_view.pos[0, 0]) == 0.0
    assert sim.forwards == 0
    IsaaclabPickPlaceCubePlateEnv._commit_dll_arm_pose(host)
    assert float(robot.root_physx_view.pos[0, 0]) == pytest.approx(0.2)
    assert float(robot.root_physx_view.vel[0, 0]) == pytest.approx(0.3)
    assert float(robot.root_physx_view.pos[0, 7]) == 0.0
    assert sim.forwards == 1
    assert robot.root_physx_view.velocity_writes == 5


def test_shift_cri_filter_obs_first_row_zero():
    cri = torch.arange(18, dtype=torch.float32).reshape(2, 9).numpy()
    cri_obs, _ = shift_cri_filter_obs(cri)
    assert cri_obs[0].sum() == 0.0
    assert (cri_obs[1] == cri[0]).all()
