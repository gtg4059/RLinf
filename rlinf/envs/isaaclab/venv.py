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

from multiprocessing.connection import Connection
from typing import Any

import torch
import torch.multiprocessing as mp

from .spawn_rewind import capture_robot_spawn
from .spawn_rewind import rewind_robot_to_spawn
from .utils import CloudpickleWrapper


def release_process_cuda_cache() -> None:
    """Return this process's unused CUDA cache blocks to the driver.

    The Kit scene and PhysX allocations stay resident. Blocks the caching
    allocator is only holding become available to other processes on the GPU.
    """
    import gc

    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def nested_to_device(value: Any, device: torch.device | str | None) -> Any:
    """Move nested tensors to ``device``. ``None`` means CPU (no CUDA IPC)."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if device is None:
            return tensor.cpu().contiguous()
        return tensor.to(device=device).contiguous()
    if isinstance(value, dict):
        return {key: nested_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [nested_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(nested_to_device(item, device) for item in value)
    return value


def _torch_worker(
    child_remote: Connection,
    parent_remote: Connection,
    env_fn_wrapper: CloudpickleWrapper,
    action_queue: mp.Queue,
    obs_queue: mp.Queue,
    reset_idx_queue: mp.Queue,
):
    parent_remote.close()
    env_fn = env_fn_wrapper.x
    isaac_env, sim_app = env_fn()
    device = isaac_env.device
    try:
        while True:
            try:
                cmd = child_remote.recv()
            except EOFError:
                child_remote.close()
                break
            if cmd == "reset":
                reset_index, reset_seed = reset_idx_queue.get()
                if reset_index is None:
                    reset_result = isaac_env.reset(seed=reset_seed)
                else:
                    reset_ids = nested_to_device(reset_index, device)
                    reset_result = isaac_env.reset(
                        seed=reset_seed, env_ids=reset_ids
                    )
                # CPU pickle: Docker seccomp often blocks pidfd_getfd CUDA IPC.
                obs_queue.put(nested_to_device(reset_result, None))
                capture_robot_spawn(
                    isaac_env, None if reset_index is None else reset_ids
                )
            elif cmd == "rewind_spawn":
                rewind_ids = nested_to_device(reset_idx_queue.get(), device)
                rewound_obs = rewind_robot_to_spawn(isaac_env, rewind_ids)
                obs_queue.put(nested_to_device(rewound_obs, None))
            elif cmd == "step":
                input_action = nested_to_device(action_queue.get(), device)
                step_result = isaac_env.step(input_action)
                obs_queue.put(nested_to_device(step_result, None))
            elif cmd == "empty_cuda_cache":
                release_process_cuda_cache()
                child_remote.send(True)
            elif cmd == "close":
                isaac_env.close()
                child_remote.close()
                sim_app.close()
                break
            elif cmd == "device":
                child_remote.send(isaac_env.device)
            else:
                child_remote.close()
                raise NotImplementedError
    except KeyboardInterrupt:
        child_remote.close()
    finally:
        try:
            isaac_env.close()
        except Exception as e:
            print(f"IsaacLab Env Closed with error: {e}")


class SubProcIsaacLabEnv:
    def __init__(self, env_fn):
        mp.set_start_method("spawn", force=True)
        ctx = mp.get_context("spawn")
        self.parent_remote, self.child_remote = ctx.Pipe(duplex=True)
        self.action_queue = ctx.Queue()
        self.obs_queue = ctx.Queue()
        self.reset_idx = ctx.Queue()
        args = (
            self.child_remote,
            self.parent_remote,
            CloudpickleWrapper(env_fn),
            self.action_queue,
            self.obs_queue,
            self.reset_idx,
        )
        self.isaac_lab_process = ctx.Process(
            target=_torch_worker, args=args, daemon=True
        )
        self.isaac_lab_process.start()
        self.child_remote.close()
        self._device = self.device()

    def reset(self, seed=None, env_ids=None):
        self.parent_remote.send("reset")
        self.reset_idx.put((nested_to_device(env_ids, None), seed))
        result = self.obs_queue.get()
        return nested_to_device(result, self._device)

    def rewind_to_spawn(self, env_ids: torch.Tensor):
        """Teleport ``env_ids`` to the joint pose stored at the last reset."""
        self.parent_remote.send("rewind_spawn")
        self.reset_idx.put(nested_to_device(env_ids, None))
        result = self.obs_queue.get()
        return nested_to_device(result, self._device)

    def step(self, action: torch.Tensor):
        """
        action : (bs, action_dim)
        """
        self.parent_remote.send("step")
        self.action_queue.put(nested_to_device(action, None))
        env_step_result = self.obs_queue.get()
        return nested_to_device(env_step_result, self._device)

    def is_alive(self) -> bool:
        process = self.isaac_lab_process
        return process is not None and process.is_alive()

    def set_result_device(self, device: torch.device | str) -> None:
        """Place step and reset tensors on ``device`` in this process."""
        self._device = torch.device(device)

    def empty_cuda_cache(self) -> None:
        """Ask the Kit process to return unused CUDA cache blocks."""
        if not self.is_alive():
            return
        self.parent_remote.send("empty_cuda_cache")
        if not self.parent_remote.poll(120):
            raise TimeoutError("Isaac Lab CUDA cache release timed out")
        self.parent_remote.recv()

    def close(self):
        """Stop the Kit process so its GPU memory returns to the driver."""
        process = self.isaac_lab_process
        if process is not None and process.is_alive():
            try:
                self.parent_remote.send("close")
            except (BrokenPipeError, OSError):
                pass
            process.join(timeout=120)
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=10)
        self.isaac_lab_process = None
        for queue in (self.action_queue, self.obs_queue, self.reset_idx):
            try:
                queue.close()
            except (BrokenPipeError, OSError):
                pass
        try:
            self.parent_remote.close()
        except OSError:
            pass

    def device(self):
        self.parent_remote.send("device")
        return self.parent_remote.recv()
