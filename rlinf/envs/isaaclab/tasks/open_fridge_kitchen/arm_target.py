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

"""15 Hz joint targets split across PhysX substeps. No Isaac Lab import."""

from __future__ import annotations

import torch


def ramp_joint_target(
    q0: torch.Tensor,
    target: torch.Tensor,
    substep: int,
    decimation: int,
) -> torch.Tensor:
    """PD position target for one physics step of a 15 Hz joint command.

    ``substep`` is 1-based within the control step. The last physics step
    holds ``target``. Earlier steps hold the matching fraction of
    ``target - q0``, so the implicit actuator follows the 1/15 s command
    instead of the whole move on the first 1/120 s step. This does not
    write joint position or velocity.
    """
    n = max(int(decimation), 1)
    done = min(max(int(substep), 0), n)
    return q0 + (target - q0) * (done / n)
