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

from metrics import TrainingRun, save_run
from parallel_pool import ActorPool
from play_game import build_evolution_gif, record_episode, save_gif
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


def _ppo_update(policy, optimizer, obs, actions, old_logp, advantages, returns, *, clip_range, n_epochs, batch_size, ent_coef, vf_coef, max_grad_norm, device) -> float:
    policy.train()
    obs_t = torch.as_tensor(obs, device=device)
    act_t = torch.as_tensor(actions, device=device)
    old_logp_t = torch.as_tensor(old_logp, device=device)
    adv_t = torch.as_tensor(advantages, device=device)
    ret_t = torch.as_tensor(returns, device=device)
    kl_sum, n_mb = 0.0, 0

    for _ in range(n_epochs):
        perm = np.random.permutation(obs_t.shape[0])

        for start in range(0, obs_t.shape[0], batch_size):
            idx = torch.as_tensor(perm[start:start + batch_size], device=device)
            mb_adv = adv_t[idx]

            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            values, log_prob, entropy = policy.evaluate(obs_t[idx], act_t[idx])
            log_ratio = log_prob - old_logp_t[idx]
            ratio = log_ratio.exp()
            policy_loss = -torch.min(mb_adv * ratio, mb_adv * ratio.clamp(1 - clip_range, 1 + clip_range)).mean()
            value_loss = nn.functional.mse_loss(values, ret_t[idx])
            loss = policy_loss + ent_coef * (-entropy.mean()) + vf_coef * value_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                kl_sum += float(((ratio - 1) - log_ratio).mean())
            n_mb += 1

    return kl_sum / max(n_mb, 1)


def _policy(obs_dim, act_dim, hidden, device) -> ActorCritic:
    return ActorCritic(obs_dim, act_dim, hidden).to(device)


class BipedalRolloutActor: # akteri koji skupljaju podatke i salju ih glavnom procesu

    def __init__(self, env_id, n_local, seed, index_offset, net_arch, obs_low, obs_high):
        torch.set_num_threads(1)
        self.n_local = n_local
        self.obs_low = np.asarray(obs_low, dtype=np.float32)
        self.obs_high = np.asarray(obs_high, dtype=np.float32)
        self.envs, self.obs = [], []
        self.ep_ret = [0.0] * n_local
        self.starts = [True] * n_local

        for i in range(n_local):
            env = gym.make(env_id)
            obs, _ = env.reset(seed=seed + index_offset + i)
            self.envs.append(env)
            self.obs.append(_clip_obs(obs, self.obs_low, self.obs_high))

        obs_dim = int(self.obs[0].shape[0])
        act_dim = int(np.prod(self.envs[0].action_space.shape))
        self.policy = ActorCritic(obs_dim, act_dim, tuple(net_arch))
        self.policy.eval()

    def collect(self, weights, mean, var, n_steps, gamma, clip_obs, normalize_obs) -> dict:
        state = {k: v if isinstance(v, torch.Tensor) else torch.as_tensor(v) for k, v in weights.items()}
        self.policy.load_state_dict(state)
        self.policy.eval()
        n_local = self.n_local
        obs_dim = self.obs[0].shape[0]
        act_dim = int(np.prod(self.envs[0].action_space.shape))
        buf = {k: np.zeros((n_local, n_steps, d), np.float32) for k, d in (("obs", obs_dim), ("raw", obs_dim), ("act", act_dim))}
        logp = np.zeros((n_local, n_steps), np.float32)
        rew = np.zeros((n_local, n_steps), np.float32)
        val = np.zeros((n_local, n_steps), np.float32)
        starts = np.zeros((n_local, n_steps), np.float32)
        finished: list[float] = []
        last_dones = np.zeros(n_local, np.float32)

        for t in range(n_steps):
            raw = np.stack(self.obs)
            norm = _normalize(raw, mean, var, clip_obs, normalize_obs)
            with torch.no_grad():
                action, log_prob, value = self.policy.act(torch.as_tensor(norm), deterministic=False)
            actions_np, logp_np, value_np = action.numpy(), log_prob.numpy(), value.numpy()

            for i, env in enumerate(self.envs):
                buf["obs"][i, t] = norm[i]
                buf["raw"][i, t] = raw[i]
                buf["act"][i, t] = actions_np[i]
                logp[i, t] = logp_np[i]
                val[i, t] = value_np[i]
                starts[i, t] = float(self.starts[i])
                next_obs, reward, terminated, truncated, _ = env.step(actions_np[i])
                next_obs = _clip_obs(next_obs, self.obs_low, self.obs_high)
                step_reward = float(reward)

                if truncated and not terminated:
                    term = _normalize(next_obs, mean, var, clip_obs, normalize_obs)
                    with torch.no_grad():
                        _, _, v_term = self.policy.forward(torch.as_tensor(term).unsqueeze(0))
                    step_reward += gamma * float(v_term.item())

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
        with torch.no_grad():
            _, _, final_v = self.policy.forward(torch.as_tensor(final))
        last_values = final_v.numpy().astype(np.float32)
        last_values[last_dones > 0.5] = 0.0
        
        # vracanje podataka glavnom procesu
        return {
            "obs": buf["obs"], "raw_obs": buf["raw"], "actions": buf["act"],
            "logp": logp, "rewards": rew, "values": val, "episode_starts": starts,
            "last_values": last_values, "last_dones": last_dones, "episode_returns": finished,
        }


def _cat(parts, key):
    return np.concatenate([p[key] for p in parts], axis=0)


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
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, eps=adam_eps)
    rms = RunningMeanStd((obs_dim,))
    ep_kwargs = _episode_kwargs(normalize_obs, clip_obs, obs_low, obs_high, device)

    src = str(Path(__file__).resolve().parent)

    if src not in sys.path:
        sys.path.insert(0, src)

    os.environ["PYTHONPATH"] = src + os.pathsep + os.environ.get("PYTHONPATH", "")

    if str(backend).lower() == "torch":
        pool = TorchPool()
    else:
        pool = ActorPool(backend, ray_address)
    print(f"\nPPO | {pool.backend} | {env_id} | aktori={n_actors} {shards} | env={n_envs} × {n_steps}")
    print(f"lr={lr} gamma={gamma} λ={gae_lambda} clip={clip_range} mb={batch_size}×{n_epochs} | {device}")
    print(f"{'Iter':>4} | {'Reward':>10} | {'Ep':>4} | {'Steps/s':>9} | {'Iter(s)':>8} | {'Total(s)':>9} | {'KL':>8}")

    evolution: list[tuple[str, list]] = []

    if gif_path:
        frames, reward = record_episode(env_id, max_steps=250)
        evolution.append(("Random (0 iteracija)", frames))
        print(f"  random nagrada={reward:.0f}")

    total_steps = 0
    run: TrainingRun | None = None

    if pool.backend == "dask":
        framework, gif_tag = "ppo_dask", "dask"
    elif pool.backend == "joblib":
        framework, gif_tag = "ppo_joblib", "joblib"
    elif pool.backend == "torch":
        framework, gif_tag = "ppo_torch", "torch"
    else:
        framework, gif_tag = "ppo_ray", "ppo_ray"
    
    try:  # ovo radi glavni proces
        pool.start(n_actors) # podizanje aktera
        cursor = 0

        for n_local in shards:
            pool.add(BipedalRolloutActor, env_id, n_local, seed, cursor, net_arch, obs_low, obs_high)
            cursor += n_local

        # tek ovde da priprema ne bi usla u vreme koje se meri
        run = TrainingRun(framework=framework, env_id=env_id, num_workers=n_actors)

        for i in range(max_iterations):
            t0 = time.time()
            weights = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            # kopiranje tezina mreza na CPU i deljene akterima, svi se cekaju da se zavrsi kolekcija
            parts = pool.call("collect", weights, rms.mean, rms.var, n_steps, gamma, clip_obs, normalize_obs)

            if normalize_obs:
                rms.update(_cat(parts, "raw_obs"))

            advantages, returns = _gae(
                _cat(parts, "rewards"), _cat(parts, "values"), _cat(parts, "episode_starts"),
                _cat(parts, "last_values"), _cat(parts, "last_dones"), gamma, gae_lambda,
            )

            if not math.isfinite(float(advantages.mean())):
                print(f"\n  [NaN] iteracija {i}")
                break

            flat = n_envs * n_steps

            approx_kl = _ppo_update(
                policy, optimizer,
                _cat(parts, "obs").reshape(flat, obs_dim),
                _cat(parts, "actions").reshape(flat, act_dim),
                _cat(parts, "logp").reshape(flat),
                advantages.reshape(flat), returns.reshape(flat),
                clip_range=clip_range, n_epochs=n_epochs, batch_size=batch_size,
                ent_coef=ent_coef, vf_coef=vf_coef, max_grad_norm=max_grad_norm, device=device,
            )

            iter_sec = time.time() - t0 # kraj iteracije
            total_steps += steps_per_iter
            finished = [r for part in parts for r in part["episode_returns"]]
            reward_mean = float(np.mean(finished)) if finished else 0.0

            run.add_iteration(i, reward_mean, throughput=steps_per_iter / iter_sec if iter_sec else 0.0, extra={
                "iter_sec": round(iter_sec, 2), "timesteps": total_steps, "approx_kl": round(approx_kl, 5),
            })

            print(
                f"{i:4d} | {reward_mean:10.2f} | {len(finished):4d} | "
                f"{steps_per_iter / iter_sec if iter_sec else 0:9.0f} | {iter_sec:8.1f} | "
                f"{run.duration_sec:9.0f} | {approx_kl:8.5f}"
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
    parser.add_argument("--backend", choices=["ray", "dask", "joblib", "torch"], default="ray")
    args = parser.parse_args()

    params: dict = {}
    config_path = Path(args.config)

    if config_path.exists():
        params = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        params = dict(params.get("environments", {}).get("bipedalwalker", {}).get("ppo_ray", {}))

    env_key = args.env.replace("/", "_").replace("-", "_").lower()
    gif_dir = args.gif_dir or (str(ROOT / "results" / "gifs" / env_key) if args.gif else None)

    if args.backend == "dask":
        prefix = "ppo_dask"
    elif args.backend == "joblib":
        prefix = "ppo_joblib"
    elif args.backend == "torch":
        prefix = "ppo_torch"
    else:
        prefix = "ppo_ray"

    ckpt = args.checkpoint_dir or str(ROOT / "results" / "checkpoints" / f"{prefix}_{env_key}_w{args.workers}")

    train(
        env_id=args.env, num_workers=args.workers, max_iterations=args.iterations,
        target_reward=args.target_reward, ray_address=args.ray_address, output_dir=args.output,
        gif_dir=gif_dir, evolution_every=args.evolution_every, ppo_params=params,
        checkpoint_dir=ckpt, num_gpus=args.gpu, seed=args.seed, backend=args.backend,
    )
