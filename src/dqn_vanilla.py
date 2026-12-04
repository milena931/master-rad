"""Vanilla DQN za diskretne igre, bez RLlib.

Hiperparametri: rl-baselines3-zoo hyperparams/dqn.yml (CartPole-v1, LunarLander-v3).
--workers je broj paralelnih env aktora (Ray ili Dask). Mreža i replay ostaju na driveru.
HF recept je za 1 env, pa više workera menja podatke, ne loss.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import yaml

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.spaces import Discrete

from metrics import TrainingRun, save_run
from parallel_pool import ActorPool
from play_game import build_evolution_gif, record_episode, save_gif

ROOT = Path(__file__).parent.parent

HF_DEFAULTS: dict = dict(
    lr=2.3e-3,
    gamma=0.99,
    batch_size=64,
    buffer_size=100_000,
    learning_starts=1000,
    target_update_interval=10,
    train_freq=256,
    gradient_steps=128,
    exploration_fraction=0.16,
    exploration_final_eps=0.04,
    exploration_initial_eps=1.0,
    n_timesteps=50_000,
    net_arch=(256, 256),
    max_grad_norm=10.0,
    log_every=1000,
)


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_act: int, hidden: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        last = obs_dim

        for width in hidden:
            layers += [nn.Linear(last, width), nn.ReLU()]
            last = width

        layers.append(nn.Linear(last, n_act))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Replay:
    def __init__(self, cap: int, obs_dim: int):
        self.cap = cap
        self.obs = np.zeros((cap, obs_dim), np.float32)
        self.nxt = np.zeros((cap, obs_dim), np.float32)
        self.act = np.zeros(cap, np.int64)
        self.rew = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, np.float32)
        self.i = 0
        self.n = 0

    def add(self, obs, act, rew, nxt, done) -> None:
        k = len(act)

        if k >= self.cap:
            obs, act, rew, nxt, done = obs[-self.cap :], act[-self.cap :], rew[-self.cap :], nxt[-self.cap :], done[-self.cap :]
            k = self.cap

        idx = (np.arange(k) + self.i) % self.cap
        self.obs[idx], self.nxt[idx] = obs, nxt
        self.act[idx], self.rew[idx], self.done[idx] = act, rew, done
        self.i = (self.i + k) % self.cap
        self.n = min(self.cap, self.n + k)

    def sample(self, batch: int):
        idx = np.random.randint(0, self.n, size=batch)
        return self.obs[idx], self.act[idx], self.rew[idx], self.nxt[idx], self.done[idx]


def _eps(step: int, total: int, frac: float, initial: float, final: float) -> float:

    if frac <= 0 or total <= 0:
        return final

    progress = min(1.0, step / (frac * total))
    return initial + progress * (final - initial)


def _update(q, target, opt, replay: Replay, batch: int, gamma: float, max_grad_norm: float, device) -> float:
    obs, act, rew, nxt, done = replay.sample(batch)
    obs_t = torch.as_tensor(obs, device=device)
    nxt_t = torch.as_tensor(nxt, device=device)
    act_t = torch.as_tensor(act, device=device).long().unsqueeze(1)
    rew_t = torch.as_tensor(rew, device=device)
    done_t = torch.as_tensor(done, device=device)
    with torch.no_grad():
        next_q = target(nxt_t).max(1).values
        y = rew_t + (1.0 - done_t) * gamma * next_q
    pred = q(obs_t).gather(1, act_t).squeeze(1)
    loss = F.smooth_l1_loss(pred, y)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q.parameters(), max_grad_norm)
    opt.step()
    return float(loss.detach())


class DiscreteRolloutActor:
    def __init__(self, env_id: str, seed: int, hidden: tuple[int, ...]):
        torch.set_num_threads(1)
        np.random.seed(seed)
        self.env = gym.make(env_id)
        self.obs, _ = self.env.reset(seed=seed)
        self.obs = np.asarray(self.obs, np.float32).reshape(-1)
        self.ep = 0.0
        self.q = QNet(self.obs.shape[0], int(self.env.action_space.n), hidden)

    def rollout(self, weights, eps: float, n_steps: int):
        self.q.load_state_dict(weights)
        self.q.eval()
        dim = self.obs.shape[0]
        obs = np.zeros((n_steps, dim), np.float32)
        nxt = np.zeros((n_steps, dim), np.float32)
        act = np.zeros(n_steps, np.int64)
        rew = np.zeros(n_steps, np.float32)
        done = np.zeros(n_steps, np.float32)
        finished: list[float] = []

        for t in range(n_steps):
            obs[t] = self.obs

            if np.random.rand() < eps:
                a = int(self.env.action_space.sample())
            else:
                with torch.no_grad():
                    a = int(self.q(torch.as_tensor(self.obs).unsqueeze(0)).argmax(1))

            step_obs, r, terminated, truncated, _ = self.env.step(a)
            step_obs = np.asarray(step_obs, np.float32).reshape(-1)
            act[t], rew[t], nxt[t] = a, r, step_obs
            done[t] = float(terminated)
            self.ep += float(r)

            if terminated or truncated:
                finished.append(self.ep)
                self.ep = 0.0
                step_obs, _ = self.env.reset()
                step_obs = np.asarray(step_obs, np.float32).reshape(-1)

            self.obs = step_obs

        return obs, act, rew, nxt, done, finished


def _greedy_episode(env_id: str, q: QNet, max_steps: int, device, seed: int | None = None):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames, total = [], 0.0
    q.eval()

    for _ in range(max_steps):
        frames.append(env.render())
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1), device=device)
            a = int(q(x).argmax(1))
        obs, r, terminated, truncated, _ = env.step(a)
        total += float(r)

        if terminated or truncated:
            frames.append(env.render())
            break

    env.close()
    return frames, total


def _save(path: Path, q: QNet, env_id: str, net_arch, obs_dim: int, n_act: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "q": q.state_dict(), "env_id": env_id, "net_arch": list(net_arch),
        "obs_dim": obs_dim, "n_act": n_act,
    }, path)


def _load(path: Path, device):
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    
    q = QNet(int(blob["obs_dim"]), int(blob["n_act"]), tuple(blob["net_arch"])).to(device)
    q.load_state_dict(blob["q"])
    q.eval()

    return q, blob


def _resolve_ckpt(path) -> Path:
    ckpt = Path(path)

    if not ckpt.is_absolute():
        ckpt = (ROOT / ckpt).resolve()

    return ckpt / "policy.pt" if ckpt.is_dir() and (ckpt / "policy.pt").exists() else ckpt


def train(
    env_id: str = "CartPole-v1",
    num_workers: int = 1,
    max_iterations: int = 50,
    target_reward: float = 450,
    ray_address: str | None = None,
    output_dir: str | None = None,
    gif_dir: str | None = None,
    evolution_every: int = 20,
    dqn_params: dict | None = None,
    checkpoint_dir: str | None = None,
    num_gpus: float = 0,
    seed: int = 0,
    backend: str = "ray",
) -> TrainingRun:
    p = {**HF_DEFAULTS, **(dqn_params or {})}
    gamma, lr = float(p["gamma"]), float(p["lr"])
    batch_size, buffer_size = int(p["batch_size"]), int(p["buffer_size"])
    learning_starts = int(p["learning_starts"])
    target_every, train_freq = int(p["target_update_interval"]), int(p["train_freq"])
    gradient_steps, n_timesteps = int(p["gradient_steps"]), int(p["n_timesteps"])
    exp_frac = float(p["exploration_fraction"])
    eps0, eps1 = float(p["exploration_initial_eps"]), float(p["exploration_final_eps"])
    net_arch = tuple(int(x) for x in p["net_arch"])
    max_grad_norm, log_every = float(p["max_grad_norm"]), int(p["log_every"])
    seed = int(p.get("seed", seed))

    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if num_gpus and torch.cuda.is_available() else "cpu")
    out_path = Path(output_dir) if output_dir else ROOT / "results"
    gif_path = Path(gif_dir) if gif_dir else None
    ckpt_file = (Path(checkpoint_dir) / "policy.pt") if checkpoint_dir else None

    probe = gym.make(env_id)

    if not isinstance(probe.action_space, Discrete):
        probe.close()
        raise ValueError(f"DQN traži diskretne akcije, {env_id} ima {type(probe.action_space).__name__}")

    obs_dim = int(np.prod(probe.observation_space.shape))
    n_act = int(probe.action_space.n)
    ep_limit = int(probe.spec.max_episode_steps or 1000)
    probe.close()

    q = QNet(obs_dim, n_act, net_arch).to(device)
    target = QNet(obs_dim, n_act, net_arch).to(device)
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    replay = Replay(buffer_size, obs_dim)

    src = str(Path(__file__).resolve().parent)

    if src not in sys.path:
        sys.path.insert(0, src)

    os.environ["PYTHONPATH"] = src + os.pathsep + os.environ.get("PYTHONPATH", "")

    n_actors = max(1, int(num_workers))
    chunk = max(1, train_freq // n_actors)
    pool = ActorPool(backend, ray_address)
    framework = "dqn_dask" if pool.backend == "dask" else "dqn_vanilla"
    print(f"\nVanilla DQN | {pool.backend} | {env_id} | aktori={n_actors} × {chunk} | budžet {n_timesteps:,}")
    print(f"lr={lr} γ={gamma} batch={batch_size} train_freq={train_freq} grad={gradient_steps} | {device}")
    print("Nagrada u logu je ε-greedy. Evaluacija posle treninga je greedy.")
    print(f"{'Iter':>4} | {'Reward':>10} | {'Ep':>4} | {'Eps':>6} | {'Steps/s':>9} | {'Iter(s)':>8} | {'Total(s)':>9} | {'Loss':>8}")

    run: TrainingRun | None = None
    evolution: list[tuple[str, list]] = []
    total = 0
    n_updates = 0
    
    try:
        pool.start(n_actors)

        for i in range(n_actors):
            pool.add(DiscreteRolloutActor, env_id, seed + i, net_arch)

        if gif_path:
            frames, reward = record_episode(env_id, max_steps=min(250, ep_limit))
            evolution.append(("Random (0 iteracija)", frames))
            print(f"  random nagrada={reward:.0f}")

        run = TrainingRun(framework=framework, env_id=env_id, num_workers=n_actors)

        for i in range(max_iterations):

            if total >= n_timesteps:
                break

            t0 = time.time()
            finished: list[float] = []
            losses: list[float] = []
            window = 0
            eps = eps1
            while window < log_every and total < n_timesteps:
                eps = _eps(total, n_timesteps, exp_frac, eps0, eps1)
                weights = {k: v.detach().cpu() for k, v in q.state_dict().items()}
                parts = pool.call("rollout", weights, eps, chunk)

                replay.add(
                    np.concatenate([p[0] for p in parts]),
                    np.concatenate([p[1] for p in parts]),
                    np.concatenate([p[2] for p in parts]),
                    np.concatenate([p[3] for p in parts]),
                    np.concatenate([p[4] for p in parts]),
                )

                for p in parts:
                    finished.extend(p[5])

                n_new = chunk * n_actors
                total += n_new
                window += n_new

                if total > learning_starts and replay.n >= 1:
                    gsteps = n_new if gradient_steps < 0 else gradient_steps

                    for _ in range(gsteps):
                        losses.append(_update(q, target, opt, replay, batch_size, gamma, max_grad_norm, device))
                        n_updates += 1

                        if target_every > 0 and n_updates % target_every == 0:
                            target.load_state_dict(q.state_dict())

            iter_sec = time.time() - t0
            reward_mean = float(np.mean(finished)) if finished else 0.0
            loss_mean = float(np.mean(losses)) if losses else 0.0

            run.add_iteration(i, reward_mean, throughput=window / iter_sec if iter_sec else 0.0, extra={
                "iter_sec": round(iter_sec, 2), "timesteps": total, "epsilon": round(eps, 4),
                "loss": round(loss_mean, 5), "n_updates": n_updates,
            })

            print(
                f"{i:4d} | {reward_mean:10.2f} | {len(finished):4d} | {eps:6.3f} | "
                f"{window / iter_sec if iter_sec else 0:9.0f} | {iter_sec:8.1f} | "
                f"{run.duration_sec:9.0f} | {loss_mean:8.4f}"
            )

            if gif_path and (i + 1) % evolution_every == 0:
                try:
                    frames, ep_reward = _greedy_episode(env_id, q, min(400, ep_limit), device)
                    evolution.append((f"Iter {i + 1} | nagrada≈{ep_reward:.0f}", frames))
                except Exception as exc:
                    print(f"  [UPOZORENJE] evolution GIF: {exc}")

            if finished and reward_mean >= target_reward:
                print(f"\n  Cilj {target_reward} za {run.duration_sec:.0f}s")
                break

        if total >= n_timesteps:
            print(f"\n  Budžet {n_timesteps:,} koraka ({total:,})")

    finally:

        if run is not None:
            run.finish()

        if ckpt_file is not None and run is not None:
            _save(ckpt_file, q, env_id, net_arch, obs_dim, n_act)
            run.checkpoint_path = str(ckpt_file)
            print(f"\n  Checkpoint: {ckpt_file}")

        pool.close()
        saved = None

        if run is not None:
            saved = save_run(run, out_path)
            print(f"Prosečni throughput: {run.avg_throughput():.0f} koraka/sec\nMetrike: {saved}")

        if gif_path and run is not None:
            try:
                _generate_gifs(q, env_id, gif_path, n_actors, evolution, ep_limit, device, tag=framework)
            except Exception as exc:
                print(f"  [UPOZORENJE] GIF: {exc}")

    return run


def _generate_gifs(q, env_id, gif_path, n_actors, evolution, ep_limit, device, tag="dqn_vanilla") -> None:
    gif_path.mkdir(parents=True, exist_ok=True)
    random_gif = gif_path / "random_agent.gif"

    if not random_gif.exists():
        frames, reward = record_episode(env_id, max_steps=min(300, ep_limit))
        save_gif(frames, random_gif)
        print(f"  random nagrada={reward:.0f}")

    try:
        frames, reward = _greedy_episode(env_id, q, ep_limit, device)
        print(f"  naučen (w={n_actors}) nagrada={reward:.0f}")
        save_gif(frames, gif_path / f"{tag}_w{n_actors}_trained.gif")
    except Exception as exc:
        print(f"  [UPOZORENJE] trained GIF: {exc}")

    if len(evolution) >= 2:
        try:
            frames, reward = _greedy_episode(env_id, q, min(600, ep_limit), device)
            evolution.append((f"Finalni | nagrada≈{reward:.0f}", frames))
        except Exception:
            pass
        save_gif(build_evolution_gif(evolution), gif_path / f"{tag}_w{n_actors}_evolution.gif", fps=24)


def evaluate(checkpoint_path, env_id, n_episodes=10, max_steps=None, gif_dir=None, gif_tag="dqn_vanilla") -> dict:
    ckpt = _resolve_ckpt(checkpoint_path)
    device = torch.device("cpu")
    q, blob = _load(ckpt, device)
    eval_env = blob.get("env_id", env_id)

    if max_steps is None:
        spec = gym.spec(eval_env)
        max_steps = int(spec.max_episode_steps or 1000) if spec is not None else 1000

    print(f"\nEvaluacija vanilla DQN (greedy) | {eval_env} | {n_episodes} epizoda")
    rewards, best_frames, best_reward = [], [], float("-inf")

    for ep in range(n_episodes):
        frames, ep_reward = _greedy_episode(eval_env, q, max_steps, device)
        rewards.append(ep_reward)

        if ep_reward > best_reward:
            best_reward, best_frames = ep_reward, frames

        print(f"  {ep + 1:3d} | {ep_reward:8.2f}")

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
    parser = argparse.ArgumentParser(description="Vanilla DQN (CartPole, LunarLander)")
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--target-reward", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=float, default=0)
    parser.add_argument("--ray-address", default=None)
    parser.add_argument("--config", default=str(ROOT / "config" / "experiments.yaml"))
    parser.add_argument("--output", default=None)
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--gif-dir", default=None)
    parser.add_argument("--evolution-every", type=int, default=20)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--backend", choices=["ray", "dask"], default="ray")
    args = parser.parse_args()

    params: dict = {}
    target = 450.0
    config_path = Path(args.config)

    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        for env_cfg in cfg.get("environments", {}).values():

            if env_cfg.get("id") == args.env:
                params = dict(env_cfg.get("dqn_vanilla", {}))
                target = float(env_cfg.get("target_reward", target))
                break

    if args.target_reward is not None:
        target = args.target_reward

    log_every = int(params.get("log_every", HF_DEFAULTS["log_every"]))
    budget = int(params.get("n_timesteps", HF_DEFAULTS["n_timesteps"]))
    n_iters = args.iterations if args.iterations is not None else (budget + log_every - 1) // log_every
    env_key = args.env.replace("/", "_").replace("-", "_").lower()
    gif_dir = args.gif_dir or (str(ROOT / "results" / "gifs" / env_key) if args.gif else None)
    prefix = "dqn_dask" if args.backend == "dask" else "dqn_vanilla"
    ckpt = args.checkpoint_dir or str(ROOT / "results" / "checkpoints" / f"{prefix}_{env_key}_w{args.workers}")

    train(
        env_id=args.env, num_workers=args.workers, max_iterations=n_iters,
        target_reward=target, ray_address=args.ray_address, output_dir=args.output,
        gif_dir=gif_dir, evolution_every=args.evolution_every, dqn_params=params,
        checkpoint_dir=ckpt, num_gpus=args.gpu, seed=args.seed, backend=args.backend,
    )
