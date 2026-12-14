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

"""Position-command CRI filter: one velocity DLL call, absolute joint output."""

import torch

from rlinf.envs.isaaclab.tasks.pick_place_cube_plate.cri.position_filter import (
    run_cri_position_filter,
)


def test_position_filter_returns_the_euler_step_of_qd_cmd():
    """q_cmd is q + qd_cmd * dt. The DLL is called once with the clipped request."""
    dt = 1.0 / 15.0
    q = torch.zeros(2, 7)
    q_tgt = torch.zeros(2, 7)
    q_tgt[:, 0] = 1.0
    calls = {"n": 0}

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            calls["n"] += 1
            assert torch.allclose(q_in, q)
            assert float(qd_in[0, 0]) <= 2.175 + 1e-5
            cmd = qd_in.detach().clone()
            cmd[:, 0] = 0.3
            return {"qd_cmd": cmd, "cri_pre": torch.zeros(q_in.shape[0], 9)}

    out = run_cri_position_filter(_Solver(), q, q_tgt, dt)
    assert calls["n"] == 1
    assert out["qd_cmd_from_dll"] is True
    assert torch.allclose(out["q_cmd"][:, 0], torch.full((2,), 0.3 * dt))
    assert torch.count_nonzero(out["q_cmd"][:, 1:]).item() == 0


def test_position_filter_without_qd_cmd_keeps_the_request():
    """A DLL result with no qd_cmd integrates the clipped position error."""
    dt = 1.0 / 15.0
    q = torch.zeros(1, 7)
    q_tgt = torch.zeros(1, 7)
    q_tgt[0, 1] = 0.1

    class _Solver:
        def run_cri_filter(self, q_in, qd_in):
            del q_in
            return {"cri_pre": torch.zeros(qd_in.shape[0], 9)}

    out = run_cri_position_filter(_Solver(), q, q_tgt, dt)
    assert out["qd_cmd_from_dll"] is False
    assert torch.allclose(out["q_cmd"][0, 1], torch.tensor(0.1))


def test_position_filter_keeps_the_dll_joint_command():
    """The position entry's q_cmd is the plant target. The velocity entry stays idle."""
    dt = 1.0 / 15.0
    q = torch.zeros(1, 7)
    q_tgt = torch.zeros(1, 7)
    q_tgt[0, 0] = 0.4
    q_cmd = torch.zeros(1, 7)
    q_cmd[0, 0] = 0.02

    class _Solver:
        def run_cri_filter_position(self, q_in, tgt_in, dt_in):
            del q_in, tgt_in
            assert dt_in == dt
            return {
                "q_cmd": q_cmd,
                "qd_cmd": torch.zeros(1, 7),
                "cri_pre": torch.zeros(1, 9),
            }

        def run_cri_filter(self, q_in, qd_in):
            del q_in, qd_in
            raise AssertionError("velocity entry should stay idle")

    out = run_cri_position_filter(_Solver(), q, q_tgt, dt)
    assert out["q_cmd_from_dll"] is True
    assert torch.allclose(out["q_cmd"], q_cmd)
