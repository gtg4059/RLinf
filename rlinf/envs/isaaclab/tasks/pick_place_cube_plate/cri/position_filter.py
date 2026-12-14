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

"""Position command from one CRI filter call.

``run_cri_filter_position(q, q_tgt, dt)`` is the DLL entry. It builds
``qd_RL = (q_tgt - q) / dt`` and returns ``q_cmd = q + qd_cmd * dt``.
A solver that only has ``run_cri_filter`` keeps that same position with
the clip applied here. The physics step that integrates ``q_cmd`` is the
same ``dt`` (decimation 1).
"""

from __future__ import annotations

from typing import Any

import torch

from .filter import DEFAULT_ARM_QD_LIMIT
from .filter import abs_joint_to_qd_nom
from .filter import clip_arm_velocity


def run_cri_position_filter(
    solver: Any,
    q: torch.Tensor,
    q_tgt: torch.Tensor,
    dt: float,
    qd_limit: torch.Tensor | tuple[float, ...] = DEFAULT_ARM_QD_LIMIT,
) -> dict[str, Any]:
    """Return the absolute joint command for one control step.

    A solver with ``run_cri_filter_position`` supplies ``q_cmd``. Otherwise
    ``qd_RL`` is ``clip((q_tgt - q) / dt)`` and ``q_cmd = q + qd_cmd * dt``.
    Gripper columns are not part of this call.

    Args:
        solver: Object with ``run_cri_filter_position`` or ``run_cri_filter``.
        q: Current arm joint position, ``(N, 7)`` or ``(7,)``, in radians.
        q_tgt: Requested absolute arm position, same shape.
        dt: Control period in seconds. With decimation 1 this is ``sim_dt``.
        qd_limit: Per-joint velocity box, in rad/s.

    Returns:
        The DLL result plus ``qd_rl``, ``qd_cmd``, and ``q_cmd``.
        ``q_cmd`` has shape ``(N, 7)``.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    q_t = torch.as_tensor(q, dtype=torch.float32)
    tgt = torch.as_tensor(q_tgt, dtype=torch.float32, device=q_t.device)
    if q_t.ndim == 1:
        q_t = q_t.unsqueeze(0)
    if tgt.ndim == 1:
        tgt = tgt.unsqueeze(0)
    q_arm = q_t[:, :7]
    tgt_arm = tgt[:, :7]
    qd_rl = clip_arm_velocity(abs_joint_to_qd_nom(tgt_arm, q_arm, dt), qd_limit)
    native = getattr(solver, "run_cri_filter_position", None)
    if callable(native):
        positioned = native(q_arm, tgt_arm, float(dt))
        if isinstance(positioned, dict) and positioned.get("q_cmd") is not None:
            q_cmd = torch.as_tensor(
                positioned["q_cmd"], dtype=torch.float32, device=q_arm.device
            )
            if q_cmd.ndim == 1:
                q_cmd = q_cmd.unsqueeze(0)
            q_cmd = q_cmd[: q_arm.shape[0], :7]
            qd_cmd = positioned.get("qd_cmd")
            from_dll = qd_cmd is not None
            if not from_dll:
                qd_cmd_t = qd_rl
            else:
                qd_cmd_t = torch.as_tensor(
                    qd_cmd, dtype=torch.float32, device=q_arm.device
                )
                if qd_cmd_t.ndim == 1:
                    qd_cmd_t = qd_cmd_t.unsqueeze(0)
                qd_cmd_t = qd_cmd_t[: q_arm.shape[0], :7]
            out = dict(positioned)
            out["qd_rl"] = qd_rl
            out["qd_cmd"] = qd_cmd_t
            out["qd_cmd_from_dll"] = from_dll
            out["q_cmd"] = q_cmd
            out["q_cmd_from_dll"] = True
            return out
    if not hasattr(solver, "run_cri_filter"):
        raise RuntimeError("solver.run_cri_filter is missing")
    result = solver.run_cri_filter(q_arm, qd_rl)
    if not isinstance(result, dict):
        result = {}
    qd_cmd = result.get("qd_cmd")
    from_dll = qd_cmd is not None
    if not from_dll:
        qd_cmd_t = qd_rl
    else:
        qd_cmd_t = torch.as_tensor(qd_cmd, dtype=torch.float32, device=q_arm.device)
        if qd_cmd_t.ndim == 1:
            qd_cmd_t = qd_cmd_t.unsqueeze(0)
        qd_cmd_t = qd_cmd_t[: q_arm.shape[0], :7]
    q_cmd = q_arm + qd_cmd_t * float(dt)
    out = dict(result)
    out["qd_rl"] = qd_rl
    out["qd_cmd"] = qd_cmd_t
    out["qd_cmd_from_dll"] = from_dll
    out["q_cmd"] = q_cmd
    return out
