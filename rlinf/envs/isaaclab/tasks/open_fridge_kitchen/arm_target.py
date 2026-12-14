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

"""15 Hz joint targets and the velocity hold that integrates them. No Isaac Lab import."""

from __future__ import annotations

import torch

# Velocity hold for the CRI step. Stiffness 0 leaves a position error with no
# torque. Damping 1e25 holds the velocity target. Friction 0 does not pull
# the joint off ``qd_cmd`` during the position iterations.
ARM_VELOCITY_HOLD_STIFFNESS = 0.0
ARM_VELOCITY_HOLD_DAMPING = 1.0e25
ARM_VELOCITY_HOLD_FRICTION = 0.0


def ramp_joint_target(
    q0: torch.Tensor,
    target: torch.Tensor,
    substep: int,
    decimation: int,
) -> torch.Tensor:
    """PD position target for one physics step of a 15 Hz joint command.

    ``substep`` is 1-based within the control step. The last physics step
    holds ``target``. Earlier steps hold the matching fraction of
    ``target - q0``. With decimation 1 the only step holds ``target``.
    This does not write joint position or velocity.
    """
    n = max(int(decimation), 1)
    done = min(max(int(substep), 0), n)
    return q0 + (target - q0) * (done / n)


def command_joint_velocity(
    q0: torch.Tensor,
    target: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Joint velocity that covers ``target - q0`` in one physics step.

    ``dt`` is the physics step, which matches the CRI period when both
    are 1/15 s. The result is ``qd_cmd`` when ``target`` is
    ``q0 + qd_cmd * dt``.
    """
    step = max(float(dt), 1e-8)
    return (target - q0) / step


def require_position_command_step(
    sim_dt: float | None,
    decimation: int | None,
    control_dt: float,
) -> tuple[float, int]:
    """Physics settings that integrate one position command in one step.

    The position filter returns ``q + qd_cmd * control_dt``. The drive
    then uses ``(target - q0) / physics_dt``. Those match when the
    physics step is the control period and decimation is 1.

    Args:
        sim_dt: Requested physics step, or ``None`` to use ``control_dt``.
        decimation: Physics steps per command, or ``None`` for 1.
        control_dt: CRI and policy period in seconds.

    Returns:
        ``(physics_dt, decimation)`` with decimation 1 and
        ``physics_dt == control_dt``.
    """
    step = 1 if decimation is None else int(decimation)
    if step != 1:
        raise ValueError(
            "the position command integrates over one physics step; "
            f"decimation is {step}"
        )
    period = float(control_dt)
    if period <= 0.0:
        raise ValueError(f"control_dt must be positive, got {period}")
    dt = period if sim_dt is None else float(sim_dt)
    if abs(dt - period) > 1e-5:
        raise ValueError(
            f"physics dt {dt} must equal the position-command period {period}"
        )
    return dt, step


def clip_coupling_effort(effort: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    """Clamp ``C(q, qd)`` compensation to the per-joint effort limit, in N·m."""
    cap = limit.abs()
    return effort.clamp(-cap, cap)
