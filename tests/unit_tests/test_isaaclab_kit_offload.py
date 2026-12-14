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

"""Isaac Kit offload without launching a simulator."""

import torch

from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv
from rlinf.envs.isaaclab.venv import release_process_cuda_cache


class _Proc:
    def __init__(self) -> None:
        self.closed = False
        self.cache_cleared = False
        self.alive = True
        self.result_device = None

    def is_alive(self) -> bool:
        return self.alive

    def close(self) -> None:
        self.closed = True
        self.alive = False

    def empty_cuda_cache(self) -> None:
        self.cache_cleared = True

    def set_result_device(self, device) -> None:
        self.result_device = device

    def reset(self, seed=None, env_ids=None):
        del seed, env_ids
        return {"rgb": torch.zeros(1)}, {}


def test_shutdown_offload_exits_process_and_reset_relaunches() -> None:
    env = IsaaclabBaseEnv.__new__(IsaaclabBaseEnv)
    env._offload_policy = "shutdown"
    env._kit_released = False
    proc = _Proc()
    env.env = proc
    env.device = torch.device("cpu")

    env.offload()

    assert proc.closed
    assert env.env is None
    assert env._kit_released

    launched: dict[str, bool] = {}

    def _init(warmup_reset: bool = True) -> None:
        launched["warmup"] = warmup_reset
        restarted = _Proc()
        env.env = restarted

    env._init_isaaclab_env = _init
    env._ensure_kit()
    assert launched["warmup"] is False
    assert env.env.is_alive()
    assert env._kit_released is False


def test_cuda_cache_offload_keeps_the_process(monkeypatch) -> None:
    env = IsaaclabBaseEnv.__new__(IsaaclabBaseEnv)
    env._offload_policy = "cuda_cache"
    proc = _Proc()
    env.env = proc
    monkeypatch.setattr(
        "rlinf.envs.isaaclab.isaaclab_env.release_process_cuda_cache",
        lambda: None,
    )

    env.offload()

    assert proc.cache_cleared
    assert proc.closed is False
    assert env.env is proc


def test_reset_ensures_kit_before_the_sim_reset() -> None:
    env = IsaaclabBaseEnv.__new__(IsaaclabBaseEnv)
    order: list[str] = []
    proc = _Proc()

    def ensure() -> None:
        order.append("ensure")

    def sim_reset(seed=None, env_ids=None):
        del seed, env_ids
        order.append("sim_reset")
        return {"rgb": torch.zeros(1)}, {}

    proc.reset = sim_reset
    env.env = proc
    env._ensure_kit = ensure
    env._reset_metrics = lambda env_idx=None: None
    env._wrap_obs = lambda obs: obs

    obs, _infos = IsaaclabBaseEnv.reset(env)

    assert order == ["ensure", "sim_reset"]
    assert torch.equal(obs["rgb"], torch.zeros(1))


def test_release_process_cuda_cache_returns_when_cuda_is_absent(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    release_process_cuda_cache()
