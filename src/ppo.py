"""PPO za BipedalWalker.

Hiperparametri: https://huggingface.co/sb3/ppo-BipedalWalker-v3
Ray ili Dask aktori dele fiksnih 32 env-a. --workers ne menja batch.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import yaml

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from charm_pool import CharmPool
from joblib_pool import JoblibPool
from metrics import TrainingRun, save_run
from parallel_pool import ActorPool
from parsl_pool import ParslPool
from play_game import build_evolution_gif, record_episode, save_gif
from ray_dask_pool import RayDaskPool
from shared_rollout import AttachedRollout, SharedRollout
from torch_pool import TorchPool

ROOT = Path(__file__).parent.parent

HF_DEFAULTS: dict = dict(
    lr=3e-4,
    gamma=0.999,
    gae_lambda=0.95,
    ent_coef=0.0,
    vf_coef=0.5,
    max_grad_norm=0.5,
    clip_range=0.18,
    n_envs=32,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    n_timesteps=5_000_000,
    normalize_obs=True,
    clip_obs=10.0,
    net_arch=(64, 64),
    adam_eps=1e-5,
)


class RunningMeanStd:
    def __init__(self, shape: tuple[int, ...]):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, batch: np.ndarray) -> None:
        batch = np.asarray(batch, dtype=np.float64).reshape(-1, self.mean.shape[0])
        batch_mean, batch_var = batch.mean(0), batch.var(0)
        batch_count = batch.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        self.var = (m_a + m_b + np.square(delta) * self.count * batch_count / total) / total
        self.mean = new_mean
        self.count = total


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim

    for width in hidden:
        linear = nn.Linear(last, width)
        nn.init.orthogonal_(linear.weight, gain=math.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        last = width

    out = nn.Linear(last, out_dim)
    nn.init.orthogonal_(out.weight, gain=out_gain)
    nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.pi = _mlp(obs_dim, hidden, act_dim, 0.01)
        self.vf = _mlp(obs_dim, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.pi(obs)
        value = self.vf(obs).squeeze(-1)
        return mean, self.log_std.exp().expand_as(mean), value

    def act(self, obs: torch.Tensor, deterministic: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, value = self.forward(obs)

        if deterministic:
            return mean, torch.zeros(mean.shape[0], device=mean.device), value

        dist = Normal(mean, std)
        action = dist.sample()
        return action, dist.log_prob(action).sum(-1), value

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, value = self.forward(obs)
        dist = Normal(mean, std)
        return value, dist.log_prob(actions).sum(-1), dist.entropy().sum(-1)


def _clip_obs(obs: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.clip(obs, low, high), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _normalize(obs, mean, var, clip_obs: float, enabled: bool) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float32)

    if not enabled:
        return obs

    return np.clip((obs - mean) / np.sqrt(var + 1e-8), -clip_obs, clip_obs).astype(np.float32)


def _shard(n_envs: int, n_workers: int) -> list[int]:
    # TO DO: dodaj formulicu za shard-ove
    n_workers = max(1, min(int(n_workers), int(n_envs)))
    base, extra = divmod(n_envs, n_workers)

    return [base + (i < extra) for i in range(n_workers)]


def _gae(rewards, values, episode_starts, last_values, last_dones, gamma, lam):
    n_envs, n_steps = rewards.shape
    adv = np.zeros((n_envs, n_steps), dtype=np.float64)
    last_gae = np.zeros(n_envs, dtype=np.float64)
    rewards64 = rewards.astype(np.float64)
    values64 = values.astype(np.float64)

    for t in reversed(range(n_steps)):

        if t == n_steps - 1:
            next_non_terminal = 1.0 - last_dones
            next_values = last_values
        else:
            next_non_terminal = 1.0 - episode_starts[:, t + 1]
            next_values = values64[:, t + 1]

        delta = rewards64[:, t] + gamma * next_values * next_non_terminal - values64[:, t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        adv[:, t] = last_gae

    returns = adv + values64

    return adv.astype(np.float32), returns.astype(np.float32)


class AdamMoments:
    def __init__(self, policy, lr: float, eps: float):
        self.lr = float(lr)
        self.eps = float(eps)
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.step = 0
        self.params: dict[str, np.ndarray] = {}
        self.moment: dict[str, np.ndarray] = {}
        self.second: dict[str, np.ndarray] = {}

        for name, param in policy.named_parameters():
            value = param.detach().cpu().numpy().astype(np.float32, copy=True)
            self.params[name] = value
            self.moment[name] = np.zeros_like(value)
            self.second[name] = np.zeros_like(value)

    def apply(self, grads: dict[str, np.ndarray], scale: float) -> None:
        self.step += 1
        bias1 = 1.0 - self.beta1 ** self.step
        bias2 = 1.0 - self.beta2 ** self.step

        for name, grad in grads.items():
            scaled = grad * scale
            moment = self.moment[name]
            second = self.second[name]
            moment *= self.beta1
            moment += (1.0 - self.beta1) * scaled
            second *= self.beta2
            second += (1.0 - self.beta2) * (scaled * scaled)
            mhat = moment / bias1
            vhat = second / bias2
            self.params[name] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)

    def copy_to(self, policy) -> None:

        with torch.no_grad():

            for name, param in policy.named_parameters():
                param.copy_(torch.as_tensor(self.params[name], device=param.device))


def _mlp_forward(obs, weights, prefix: str):
    w1 = weights[prefix + ".0.weight"]
    b1 = weights[prefix + ".0.bias"]
    w2 = weights[prefix + ".2.weight"]
    b2 = weights[prefix + ".2.bias"]
    w3 = weights[prefix + ".4.weight"]
    b3 = weights[prefix + ".4.bias"]
    hidden1 = np.tanh(obs @ w1.T + b1)
    hidden2 = np.tanh(hidden1 @ w2.T + b2)
    out = hidden2 @ w3.T + b3
    return hidden1, hidden2, out, w2, w3


def _mlp_grads(obs, hidden1, hidden2, w2, w3, dout):
    dw3 = dout.T @ hidden2
    db3 = dout.sum(axis=0)
    dhidden2 = dout @ w3
    dpre2 = dhidden2 * (1.0 - hidden2 * hidden2)
    dw2 = dpre2.T @ hidden1
    db2 = dpre2.sum(axis=0)
    dhidden1 = dpre2 @ w2
    dpre1 = dhidden1 * (1.0 - hidden1 * hidden1)
    dw1 = dpre1.T @ obs
    db1 = dpre1.sum(axis=0)
    return dw1, db1, dw2, db2, dw3, db3


def _store_mlp_grads(grads, prefix: str, values) -> None:
    grads[prefix + ".0.weight"] = values[0]
    grads[prefix + ".0.bias"] = values[1]
    grads[prefix + ".2.weight"] = values[2]
    grads[prefix + ".2.bias"] = values[3]
    grads[prefix + ".4.weight"] = values[4]
    grads[prefix + ".4.bias"] = values[5]


def _grad_norm(grads: dict[str, np.ndarray]) -> float:
    total = 0.0

    for grad in grads.values():
        total += float(np.sum(grad * grad))

    return total ** 0.5


def _ppo_update(policy, adam, obs, actions, old_logp, advantages, returns, *, clip_range, n_epochs, batch_size, ent_coef, vf_coef, max_grad_norm, device) -> float:
    del device
    obs = np.asarray(obs, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    old_logp = np.asarray(old_logp, dtype=np.float32)
    advantages = np.asarray(advantages, dtype=np.float32)
    returns = np.asarray(returns, dtype=np.float32)
    n_total = obs.shape[0]
    kl_sum, n_mb = 0.0, 0
    log_two_pi = np.float32(np.log(2.0 * np.pi))

    for _ in range(n_epochs):
        order = np.random.permutation(n_total)

        for start in range(0, n_total, batch_size):
            idx = order[start:start + batch_size]
            batch_obs = obs[idx]
            batch_act = actions[idx]
            batch_old = old_logp[idx]
            batch_adv = advantages[idx]
            batch_ret = returns[idx]
            batch_n = float(idx.shape[0])

            if batch_adv.shape[0] > 1:
                batch_adv = (batch_adv - batch_adv.mean()) / (batch_adv.std(ddof=1) + 1e-8)

            log_std = adam.params["log_std"]
            std = np.exp(log_std)
            h1, h2, mean, pi_w2, pi_w3 = _mlp_forward(batch_obs, adam.params, "pi")
            diff = (batch_act - mean) / std
            logp = -0.5 * np.sum(diff * diff + log_two_pi + 2.0 * log_std, axis=1)
            log_ratio = logp - batch_old
            ratio = np.exp(log_ratio)
            unclipped = batch_adv * ratio
            clipped = batch_adv * np.clip(ratio, 1.0 - clip_range, 1.0 + clip_range)
            inside = (ratio >= 1.0 - clip_range) & (ratio <= 1.0 + clip_range)
            use_unclipped = unclipped <= clipped
            dlogp = np.where(use_unclipped | inside, -batch_adv * ratio, 0.0) / batch_n
            dmean = dlogp[:, None] * (diff / std)
            dlog_std = np.sum(dlogp[:, None] * (diff * diff - 1.0), axis=0)

            if ent_coef != 0.0:
                dlog_std = dlog_std - np.float32(ent_coef)

            hv1, hv2, value, vf_w2, vf_w3 = _mlp_forward(batch_obs, adam.params, "vf")
            dvalue = (2.0 * vf_coef * (value[:, 0] - batch_ret) / batch_n)[:, None]
            grads = {"log_std": dlog_std.astype(np.float32)}
            _store_mlp_grads(grads, "pi", _mlp_grads(batch_obs, h1, h2, pi_w2, pi_w3, dmean))
            _store_mlp_grads(grads, "vf", _mlp_grads(batch_obs, hv1, hv2, vf_w2, vf_w3, dvalue))
            norm = _grad_norm(grads)
            scale = 1.0

            if norm > max_grad_norm:
                scale = max_grad_norm / (norm + 1e-6)

            adam.apply(grads, scale)
            kl_sum += float(np.mean((ratio - 1.0) - log_ratio))
            n_mb += 1

    adam.copy_to(policy)
    return kl_sum / max(n_mb, 1)


def _limit_worker_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _numpy_weights(policy) -> dict[str, np.ndarray]:
    return {name: value.detach().cpu().numpy() for name, value in policy.state_dict().items()}


def _numpy_action(weights, obs, deterministic: bool):
    _, _, mean, _, _ = _mlp_forward(obs, weights, "pi")
    _, _, value, _, _ = _mlp_forward(obs, weights, "vf")
    log_std = weights["log_std"]
    std = np.exp(log_std)

    if deterministic:
        action = mean
    else:
        noise = np.random.standard_normal(mean.shape).astype(np.float32)
        action = mean + noise * std

    diff = (action - mean) / std
    logp = -0.5 * np.sum(diff * diff + np.float32(np.log(2.0 * np.pi)) + 2.0 * log_std, axis=1)
    return action.astype(np.float32), logp.astype(np.float32), value[:, 0].astype(np.float32)


def _make_pool(backend: str, ray_address: str | None):
    name = str(backend).lower()

    if name == "torch":
        return TorchPool()

    if name == "joblib":
        return JoblibPool()

    if name == "parsl":
        return ParslPool()

    if name == "charm":
        return CharmPool()

    if name == "ray_dask":
        return RayDaskPool(ray_address)

    return ActorPool(name, ray_address)


def _backend_names(backend: str) -> tuple[str, str]:
    name = str(backend).lower()

    if name == "dask":
        return "ppo_dask", "dask"

    if name == "joblib":
        return "ppo_joblib", "joblib"

    if name == "torch":
        return "ppo_torch", "torch"

    if name == "parsl":
        return "ppo_parsl", "parsl"

    if name == "charm":
        return "ppo_charm", "charm"

    if name == "ray_dask":
        return "ppo_ray_dask", "ray_dask"

    return "ppo_ray", "ppo_ray"


def _policy(obs_dim, act_dim, hidden, device) -> ActorCritic:
    return ActorCritic(obs_dim, act_dim, hidden).to(device)


class BipedalRolloutActor: # akteri koji skupljaju podatke i salju ih glavnom procesu

    def __init__(self, env_id, n_local, seed, index_offset, net_arch, obs_low, obs_high, shm_spec=None):
        _limit_worker_threads()
        self.n_local = n_local
        self.env_offset = int(index_offset)
        self.obs_low = np.asarray(obs_low, dtype=np.float32)
        self.obs_high = np.asarray(obs_high, dtype=np.float32)
        self.envs, self.obs = [], []
        self.ep_ret = [0.0] * n_local
        self.starts = [True] * n_local
        self.shm = None

        if shm_spec is not None:
            self.shm = AttachedRollout(shm_spec)

        for i in range(n_local):
            env = gym.make(env_id)
            obs, _ = env.reset(seed=seed + index_offset + i)
            self.envs.append(env)
            self.obs.append(_clip_obs(obs, self.obs_low, self.obs_high))

    def collect(self, weights, mean, var, n_steps, gamma, clip_obs, normalize_obs) -> dict:
        weights_np = {}

        for key, value in weights.items():

            if isinstance(value, torch.Tensor):
                weights_np[key] = value.detach().cpu().numpy()
            else:
                weights_np[key] = np.asarray(value)

        n_local = self.n_local
        obs_dim = self.obs[0].shape[0]
        act_dim = int(np.prod(self.envs[0].action_space.shape))
        finished: list[float] = []
        last_dones = np.zeros(n_local, np.float32)

        if self.shm is not None:
            sl = slice(self.env_offset, self.env_offset + n_local)
            obs_buf = self.shm.obs[sl]
            raw_buf = self.shm.raw[sl]
            act_buf = self.shm.actions[sl]
            logp = self.shm.logp[sl]
            rew = self.shm.rewards[sl]
            val = self.shm.values[sl]
            starts = self.shm.starts[sl]
        else:
            obs_buf = np.zeros((n_local, n_steps, obs_dim), np.float32)
            raw_buf = np.zeros((n_local, n_steps, obs_dim), np.float32)
            act_buf = np.zeros((n_local, n_steps, act_dim), np.float32)
            logp = np.zeros((n_local, n_steps), np.float32)
            rew = np.zeros((n_local, n_steps), np.float32)
            val = np.zeros((n_local, n_steps), np.float32)
            starts = np.zeros((n_local, n_steps), np.float32)

        for t in range(n_steps):
            raw = np.stack(self.obs)
            norm = _normalize(raw, mean, var, clip_obs, normalize_obs)
            actions_np, logp_np, value_np = _numpy_action(weights_np, norm, False)

            for i, env in enumerate(self.envs):
                obs_buf[i, t] = norm[i]
                raw_buf[i, t] = raw[i]
                act_buf[i, t] = actions_np[i]
                logp[i, t] = logp_np[i]
                val[i, t] = value_np[i]
                starts[i, t] = float(self.starts[i])
                next_obs, reward, terminated, truncated, _ = env.step(actions_np[i])
                next_obs = _clip_obs(next_obs, self.obs_low, self.obs_high)
                step_reward = float(reward)

                if truncated and not terminated:
                    term = _normalize(next_obs, mean, var, clip_obs, normalize_obs)
                    _, _, v_term = _numpy_action(weights_np, term.reshape(1, -1), True)
                    step_reward += gamma * float(v_term[0])

                self.ep_ret[i] += float(reward)
                done = bool(terminated or truncated)

                if done:
                    finished.append(self.ep_ret[i])
                    self.ep_ret[i] = 0.0
                    reset_obs, _ = env.reset()
                    self.obs[i] = _clip_obs(reset_obs, self.obs_low, self.obs_high)
                    self.starts[i] = True
                else:
                    self.obs[i] = next_obs
                    self.starts[i] = False

                rew[i, t] = step_reward

                if t == n_steps - 1:
                    last_dones[i] = float(done)

        final = _normalize(np.stack(self.obs), mean, var, clip_obs, normalize_obs)
        _, _, last_values = _numpy_action(weights_np, final, True)
        last_values = last_values.astype(np.float32)
        last_values[last_dones > 0.5] = 0.0

        if self.shm is not None:
            sl = slice(self.env_offset, self.env_offset + n_local)
            self.shm.last_values[sl] = last_values
            self.shm.last_dones[sl] = last_dones
            return {"episode_returns": finished}

        return {
            "obs": obs_buf, "raw_obs": raw_buf, "actions": act_buf,
            "logp": logp, "rewards": rew, "values": val, "episode_starts": starts,
            "last_values": last_values, "last_dones": last_dones, "episode_returns": finished,
        }


def record_policy_episode(env_id, policy, rms, *, normalize_obs, clip_obs, obs_low, obs_high, max_steps, device, deterministic=True):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset()
    frames, total = [], 0.0
    policy.eval()

    for _ in range(max_steps):
        frame = env.render()

        if frame is not None:
            frames.append(frame)

        norm = _normalize(_clip_obs(obs, obs_low, obs_high), rms.mean, rms.var, clip_obs, normalize_obs)
        with torch.no_grad():
            action, _, _ = policy.act(torch.as_tensor(norm, device=device).unsqueeze(0), deterministic)
        obs, reward, terminated, truncated, _ = env.step(action.squeeze(0).cpu().numpy())
        total += float(reward)

        if terminated or truncated:
            break

    env.close()
    return frames, total


def _save_policy(path, policy, rms, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": policy.state_dict(), "mean": rms.mean, "var": rms.var, "count": rms.count, **meta}, path)


def _load_policy(path: Path, device):
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    
    hidden = tuple(int(x) for x in blob["net_arch"])
    policy = _policy(int(blob["obs_dim"]), int(blob["act_dim"]), hidden, device)
    policy.load_state_dict(blob["policy"])
    policy.eval()
    rms = RunningMeanStd((int(blob["obs_dim"]),))
    rms.mean, rms.var, rms.count = blob["mean"], blob["var"], float(blob["count"])
    
    return policy, rms, blob


def _resolve_ckpt(path) -> Path:
    ckpt = Path(path)

    if not ckpt.is_absolute():
        ckpt = (ROOT / ckpt).resolve()

    return ckpt / "policy.pt" if ckpt.is_dir() and (ckpt / "policy.pt").exists() else ckpt


def _episode_kwargs(normalize_obs, clip_obs, obs_low, obs_high, device):
    return dict(normalize_obs=normalize_obs, clip_obs=clip_obs, obs_low=obs_low, obs_high=obs_high, device=device)


def train(
    env_id: str = "BipedalWalker-v3",
    num_workers: int = 4,
    max_iterations: int = 80,
    target_reward: float = 300,
    ray_address: str | None = None,
    output_dir: str | None = None,
    gif_dir: str | None = None,
    evolution_every: int = 15,
    ppo_params: dict | None = None,
    checkpoint_dir: str | None = None,
    num_gpus: float = 0,
    seed: int = 0,
    backend: str = "ray",
) -> TrainingRun:
    p = {**HF_DEFAULTS, **(ppo_params or {})}
    n_envs, n_steps = int(p["n_envs"]), int(p["n_steps"])
    batch_size, n_epochs = int(p["batch_size"]), int(p["n_epochs"])
    n_timesteps = int(p["n_timesteps"])
    gamma, gae_lambda = float(p["gamma"]), float(p["gae_lambda"])
    clip_range, ent_coef = float(p["clip_range"]), float(p["ent_coef"])
    vf_coef, max_grad_norm = float(p["vf_coef"]), float(p["max_grad_norm"])
    lr, adam_eps = float(p["lr"]), float(p["adam_eps"])
    normalize_obs, clip_obs = bool(p["normalize_obs"]), float(p["clip_obs"])
    net_arch = tuple(int(x) for x in p["net_arch"])
    seed = int(p.get("seed", seed))
    shards = _shard(n_envs, num_workers)
    n_actors = len(shards)
    steps_per_iter = n_envs * n_steps

    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if num_gpus and torch.cuda.is_available() else "cpu")
    out_path = Path(output_dir) if output_dir else ROOT / "results"
    gif_path = Path(gif_dir) if gif_dir else None
    ckpt_file = (Path(checkpoint_dir) / "policy.pt") if checkpoint_dir else None

    probe = gym.make(env_id)
    obs_dim = int(np.prod(probe.observation_space.shape))
    act_dim = int(np.prod(probe.action_space.shape))
    obs_low = np.asarray(probe.observation_space.low, dtype=np.float32)
    obs_high = np.asarray(probe.observation_space.high, dtype=np.float32)
    probe.close()

    policy = _policy(obs_dim, act_dim, net_arch, device)
    adam = AdamMoments(policy, lr, adam_eps)
    rms = RunningMeanStd((obs_dim,))
    ep_kwargs = _episode_kwargs(normalize_obs, clip_obs, obs_low, obs_high, device)

    src = str(Path(__file__).resolve().parent)

    if src not in sys.path:
        sys.path.insert(0, src)

    os.environ["PYTHONPATH"] = src + os.pathsep + os.environ.get("PYTHONPATH", "")

    pool = _make_pool(backend, ray_address)
    shared = SharedRollout(n_envs, n_steps, obs_dim, act_dim)
    print(f"\nPPO | {pool.backend} | {env_id} | aktori={n_actors} {shards} | env={n_envs} × {n_steps}")
    print(f"lr={lr} gamma={gamma} λ={gae_lambda} clip={clip_range} mb={batch_size}×{n_epochs} | {device}")
    print(
        f"{'Iter':>4} | {'Reward':>10} | {'Ep':>4} | {'Steps/s':>9} | {'Iter(s)':>8} | "
        f"{'Total(s)':>9} | {'KL':>8} | {'Roll':>6} | {'Upd':>6}"
    )

    evolution: list[tuple[str, list]] = []

    if gif_path:
        frames, reward = record_episode(env_id, max_steps=250)
        evolution.append(("Random (0 iteracija)", frames))
        print(f"  random nagrada={reward:.0f}")

    total_steps = 0
    run: TrainingRun | None = None

    framework, gif_tag = _backend_names(pool.backend)
    
    try:  # ovo radi glavni proces
        pool.start(n_actors) # podizanje aktera
        cursor = 0

        for n_local in shards:
            pool.add(
                BipedalRolloutActor, env_id, n_local, seed, cursor, net_arch, obs_low, obs_high,
                shared.export_spec(),
            )
            cursor += n_local

        # tek ovde da priprema ne bi usla u vreme koje se meri
        run = TrainingRun(framework=framework, env_id=env_id, num_workers=n_actors)

        for i in range(max_iterations):
            t0 = time.time()
            weights = {k: v.detach().cpu().numpy() for k, v in policy.state_dict().items()}
            collected = pool.call("collect", weights, rms.mean, rms.var, n_steps, gamma, clip_obs, normalize_obs)
            rollout_sec = time.time() - t0

            if normalize_obs:
                rms.update(shared.raw.reshape(-1, obs_dim))

            advantages, returns = _gae(
                shared.rewards, shared.values, shared.starts,
                shared.last_values, shared.last_dones, gamma, gae_lambda,
            )

            if not math.isfinite(float(advantages.mean())):
                print(f"\n  [NaN] iteracija {i}")
                break

            flat = n_envs * n_steps

            approx_kl = _ppo_update(
                policy, adam,
                shared.obs.reshape(flat, obs_dim),
                shared.actions.reshape(flat, act_dim),
                shared.logp.reshape(flat),
                advantages.reshape(flat), returns.reshape(flat),
                clip_range=clip_range, n_epochs=n_epochs, batch_size=batch_size,
                ent_coef=ent_coef, vf_coef=vf_coef, max_grad_norm=max_grad_norm, device=device,
            )

            iter_sec = time.time() - t0
            update_sec = iter_sec - rollout_sec
            total_steps += steps_per_iter
            finished = [r for item in collected for r in item["episode_returns"]]
            reward_mean = float(np.mean(finished)) if finished else 0.0

            run.add_iteration(i, reward_mean, throughput=steps_per_iter / iter_sec if iter_sec else 0.0, extra={
                "iter_sec": round(iter_sec, 2), "timesteps": total_steps, "approx_kl": round(approx_kl, 5),
                "rollout_sec": round(rollout_sec, 2), "update_sec": round(update_sec, 2),
            })

            print(
                f"{i:4d} | {reward_mean:10.2f} | {len(finished):4d} | "
                f"{steps_per_iter / iter_sec if iter_sec else 0:9.0f} | {iter_sec:8.1f} | "
                f"{run.duration_sec:9.0f} | {approx_kl:8.5f} | {rollout_sec:6.2f} | {update_sec:6.2f}"
            )

            if gif_path and (i + 1) % evolution_every == 0:
                frames, ep_reward = record_policy_episode(env_id, policy, rms, max_steps=400, **ep_kwargs)
                evolution.append((f"Iter {i+1} | nagrada≈{ep_reward:.0f}", frames))

            if finished and reward_mean >= target_reward:
                print(f"\n  Cilj {target_reward} za {run.duration_sec:.0f}s")
                break

            if total_steps >= n_timesteps:
                print(f"\n  Budžet {n_timesteps:,} koraka ({total_steps:,})")
                break

    finally:

        if run is not None:
            run.finish()

        if ckpt_file is not None:

            _save_policy(
                ckpt_file, policy, rms,
                env_id=env_id, net_arch=list(net_arch), clip_obs=clip_obs,
                normalize_obs=normalize_obs, obs_low=obs_low, obs_high=obs_high,
                obs_dim=obs_dim, act_dim=act_dim,
            )

            if run is not None:
                run.checkpoint_path = str(ckpt_file)

            print(f"\n  Checkpoint: {ckpt_file}")

        pool.close()
        shared.close()

        if gif_path:
            _generate_gifs(policy, rms, env_id, gif_path, n_actors, evolution, tag=gif_tag, **ep_kwargs)

    saved = save_run(run, out_path)
    print(f"Prosečni throughput: {run.avg_throughput():.0f} koraka/sec\nMetrike: {saved}")
    return run


def _generate_gifs(policy, rms, env_id, gif_path, n_actors, evolution, tag="ray", **ep_kwargs) -> None:
    gif_path.mkdir(parents=True, exist_ok=True)
    random_gif = gif_path / "random_agent.gif"

    if not random_gif.exists():
        frames, reward = record_episode(env_id, max_steps=300)
        save_gif(frames, random_gif)
        print(f"  random nagrada={reward:.0f}")

    try:
        frames, reward = record_policy_episode(env_id, policy, rms, max_steps=1600, **ep_kwargs)
        print(f"  naučen (w={n_actors}) nagrada={reward:.0f}")
        save_gif(frames, gif_path / f"{tag}_w{n_actors}_trained.gif")
    except Exception as exc:
        print(f"  [UPOZORENJE] trained GIF: {exc}")

    if len(evolution) >= 2:
        try:
            frames, reward = record_policy_episode(env_id, policy, rms, max_steps=600, **ep_kwargs)
            evolution.append((f"Finalni | nagrada≈{reward:.0f}", frames))
        except Exception:
            pass
        save_gif(build_evolution_gif(evolution), gif_path / f"{tag}_w{n_actors}_evolution.gif", fps=24)


def evaluate(checkpoint_path, env_id, n_episodes=10, max_steps=1600, gif_dir=None, gif_tag="ppo_ray") -> dict:
    ckpt = _resolve_ckpt(checkpoint_path)
    device = torch.device("cpu")
    policy, rms, blob = _load_policy(ckpt, device)

    ep_kwargs = _episode_kwargs(
        bool(blob["normalize_obs"]), float(blob["clip_obs"]),
        np.asarray(blob["obs_low"], np.float32), np.asarray(blob["obs_high"], np.float32), device,
    )

    eval_env = blob.get("env_id", env_id)
    print(f"\nEvaluacija PPO ray | {eval_env} | {n_episodes} epizoda")
    rewards, best_frames, best_reward = [], [], float("-inf")

    for ep in range(n_episodes):
        frames, ep_reward = record_policy_episode(eval_env, policy, rms, max_steps=max_steps, **ep_kwargs)
        rewards.append(ep_reward)

        if ep_reward > best_reward:
            best_reward, best_frames = ep_reward, frames

        print(f"  {ep+1:3d} | {ep_reward:8.2f}")

    mean_r, std_r = float(np.mean(rewards)), float(np.std(rewards))
    print(f"  prosek {mean_r:.2f} ± {std_r:.2f}")
    gif_out = None

    if gif_dir and best_frames:
        out_file = Path(gif_dir) / f"{gif_tag}_best.gif"
        save_gif(best_frames, out_file)
        gif_out = str(out_file)

    return {
        "checkpoint": str(ckpt), "env_id": eval_env, "n_episodes": n_episodes, "rewards": rewards,
        "mean": round(mean_r, 3), "std": round(std_r, 3),
        "min": round(min(rewards), 3), "max": round(max(rewards), 3),
        "best_reward": round(max(rewards), 3), "gif_path": gif_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO za BipedalWalker, Ray, Dask ili Joblib")
    parser.add_argument("--env", default="BipedalWalker-v3")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--target-reward", type=float, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=float, default=0)
    parser.add_argument("--ray-address", default=None)
    parser.add_argument("--config", default=str(ROOT / "config" / "experiments.yaml"))
    parser.add_argument("--output", default=None)
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--gif-dir", default=None)
    parser.add_argument("--evolution-every", type=int, default=15)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument(
        "--backend",
        choices=["ray", "dask", "joblib", "torch", "parsl", "charm", "ray_dask"],
        default="ray",
    )
    args = parser.parse_args()

    params: dict = {}
    config_path = Path(args.config)

    if config_path.exists():
        params = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        params = dict(params.get("environments", {}).get("bipedalwalker", {}).get("ppo_ray", {}))

    env_key = args.env.replace("/", "_").replace("-", "_").lower()
    gif_dir = args.gif_dir or (str(ROOT / "results" / "gifs" / env_key) if args.gif else None)

    prefix, _gif_tag = _backend_names(args.backend)

    ckpt = args.checkpoint_dir or str(ROOT / "results" / "checkpoints" / f"{prefix}_{env_key}_w{args.workers}")

    train(
        env_id=args.env, num_workers=args.workers, max_iterations=args.iterations,
        target_reward=args.target_reward, ray_address=args.ray_address, output_dir=args.output,
        gif_dir=gif_dir, evolution_every=args.evolution_every, ppo_params=params,
        checkpoint_dir=ckpt, num_gpus=args.gpu, seed=args.seed, backend=args.backend,
    )


if __name__ == "__main__":
    main()
