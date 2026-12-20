"""Deljeni rollout baferi za PPO aktore.

Aktori upisuju obs, akcije i nagrade u shared memory. Glavni proces cita
iste nizove bez pickle prenosa celog batch-a.
"""

from __future__ import annotations

from multiprocessing import shared_memory

import numpy as np


class SharedRollout:
    def __init__(self, n_envs: int, n_steps: int, obs_dim: int, act_dim: int):
        self.n_envs = int(n_envs)
        self.n_steps = int(n_steps)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self._blocks: list[shared_memory.SharedMemory] = []
        self.obs, self.obs_name = self._create((self.n_envs, self.n_steps, self.obs_dim), np.float32)
        self.raw, self.raw_name = self._create((self.n_envs, self.n_steps, self.obs_dim), np.float32)
        self.actions, self.actions_name = self._create((self.n_envs, self.n_steps, self.act_dim), np.float32)
        self.logp, self.logp_name = self._create((self.n_envs, self.n_steps), np.float32)
        self.rewards, self.rewards_name = self._create((self.n_envs, self.n_steps), np.float32)
        self.values, self.values_name = self._create((self.n_envs, self.n_steps), np.float32)
        self.starts, self.starts_name = self._create((self.n_envs, self.n_steps), np.float32)
        self.last_values, self.last_values_name = self._create((self.n_envs,), np.float32)
        self.last_dones, self.last_dones_name = self._create((self.n_envs,), np.float32)

    def _create(self, shape: tuple[int, ...], dtype) -> tuple[np.ndarray, str]:
        nbytes = int(np.prod(shape) * np.dtype(dtype).itemsize)
        block = shared_memory.SharedMemory(create=True, size=max(nbytes, 1))
        array = np.ndarray(shape, dtype=dtype, buffer=block.buf)
        array.fill(0)
        self._blocks.append(block)
        return array, block.name

    def export_spec(self) -> dict:
        return {
            "n_envs": self.n_envs,
            "n_steps": self.n_steps,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "obs": self.obs_name,
            "raw": self.raw_name,
            "actions": self.actions_name,
            "logp": self.logp_name,
            "rewards": self.rewards_name,
            "values": self.values_name,
            "starts": self.starts_name,
            "last_values": self.last_values_name,
            "last_dones": self.last_dones_name,
        }

    def close(self) -> None:

        for block in self._blocks:
            block.close()

            try:
                block.unlink()
            except FileNotFoundError:
                pass

        self._blocks = []


class AttachedRollout:
    def __init__(self, spec: dict):
        self.n_envs = int(spec["n_envs"])
        self.n_steps = int(spec["n_steps"])
        self.obs_dim = int(spec["obs_dim"])
        self.act_dim = int(spec["act_dim"])
        self._blocks: list[shared_memory.SharedMemory] = []
        self.obs = self._attach(spec["obs"], (self.n_envs, self.n_steps, self.obs_dim), np.float32)
        self.raw = self._attach(spec["raw"], (self.n_envs, self.n_steps, self.obs_dim), np.float32)
        self.actions = self._attach(spec["actions"], (self.n_envs, self.n_steps, self.act_dim), np.float32)
        self.logp = self._attach(spec["logp"], (self.n_envs, self.n_steps), np.float32)
        self.rewards = self._attach(spec["rewards"], (self.n_envs, self.n_steps), np.float32)
        self.values = self._attach(spec["values"], (self.n_envs, self.n_steps), np.float32)
        self.starts = self._attach(spec["starts"], (self.n_envs, self.n_steps), np.float32)
        self.last_values = self._attach(spec["last_values"], (self.n_envs,), np.float32)
        self.last_dones = self._attach(spec["last_dones"], (self.n_envs,), np.float32)

    def _attach(self, name: str, shape: tuple[int, ...], dtype) -> np.ndarray:
        block = shared_memory.SharedMemory(name=name)
        self._blocks.append(block)
        return np.ndarray(shape, dtype=dtype, buffer=block.buf)

    def close(self) -> None:

        for block in self._blocks:
            block.close()

        self._blocks = []


def parts_from_shared(shared: SharedRollout, shards: list[int], episode_returns: list[list[float]]) -> list[dict]:
    parts = []
    cursor = 0

    for index, n_local in enumerate(shards):
        sl = slice(cursor, cursor + n_local)
        parts.append({
            "obs": np.array(shared.obs[sl], copy=True),
            "raw_obs": np.array(shared.raw[sl], copy=True),
            "actions": np.array(shared.actions[sl], copy=True),
            "logp": np.array(shared.logp[sl], copy=True),
            "rewards": np.array(shared.rewards[sl], copy=True),
            "values": np.array(shared.values[sl], copy=True),
            "episode_starts": np.array(shared.starts[sl], copy=True),
            "last_values": np.array(shared.last_values[sl], copy=True),
            "last_dones": np.array(shared.last_dones[sl], copy=True),
            "episode_returns": episode_returns[index],
        })
        cursor += n_local

    return parts
