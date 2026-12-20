"""Rollout BipedalWalker-a za Codon PPO.

Svaki proces drzi svoja Gymnasium okruzenja. Box2D nije bezbedan za vise
niti u jednom procesu, pa Codon pokrece ove procese umesto @par petlje
oko env.step. Mreza ovde samo bira akciju. Update je u codon_bipedal_ppo.py.
"""

from __future__ import annotations

import os
import shutil

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import gymnasium as gym
import imageio
import numpy as np
from PIL import Image, ImageDraw

OBS_DIM = 24
ACT_DIM = 4
HIDDEN = 64

IPC = "/dev/shm/codon_bipedal_ipc"
EVOLUTION_EVERY = 15
_ACTOR = None
_POOLS = []
_EVOLUTION = []


def one(spec: str) -> list:
    return [spec]


def remember(pool) -> None:
    _POOLS.append(pool)


def launch(index: int, spec: str):
    return _POOLS[index].map_async(rollout, [spec])


def wait(job) -> int:
    job.get()
    return 1


def close_pools() -> None:

    for pool in _POOLS:
        pool.close()
        pool.join()

    _POOLS.clear()


def _forward(x, w1, b1, w2, b2, w3, b3):
    hidden = np.tanh(x @ w1.T + b1)
    hidden = np.tanh(hidden @ w2.T + b2)
    return hidden @ w3.T + b3


def _clip_obs(obs, low, high):
    return np.nan_to_num(np.clip(obs, low, high), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def _normalize(obs, mean, var, clip_obs: float, enabled: bool):

    if not enabled:
        return obs

    return np.clip((obs - mean) / np.sqrt(var + 1e-8), -clip_obs, clip_obs)


def _load(directory: str, name: str):
    return np.load(os.path.join(directory, name + ".npy"))


def _save(directory: str, index: int, name: str, value) -> None:
    np.save(os.path.join(directory, "a" + str(index) + "_" + name + ".npy"), value)


class _Actor:
    def __init__(self, index: int, n_local: int, seed: int, offset: int) -> None:
        self.index = index
        self.n_local = n_local
        self.envs = []
        self.obs = []
        self.ep_ret = [0.0] * n_local
        self.starts = [True] * n_local
        self.rng = np.random.default_rng(seed + 1009 + index)

        for i in range(n_local):
            env = gym.make("BipedalWalker-v3")
            obs, _ = env.reset(seed=seed + offset + i)
            self.envs.append(env)
            self.obs.append(np.asarray(obs, dtype=np.float64))

        space = self.envs[0].observation_space
        self.low = np.asarray(space.low, dtype=np.float64)
        self.high = np.asarray(space.high, dtype=np.float64)

        for i in range(n_local):
            self.obs[i] = _clip_obs(self.obs[i], self.low, self.high)


def init_actor(spec: str) -> int:
    global _ACTOR
    index_s, n_local_s, seed_s, offset_s = spec.split(" ")
    _ACTOR = _Actor(int(index_s), int(n_local_s), int(seed_s), int(offset_s))
    return _ACTOR.n_local


def rollout(spec: str) -> int:
    n_steps_s, gamma_s, clip_s, norm_s, directory = spec.split(" ")
    n_steps = int(n_steps_s)
    gamma = float(gamma_s)
    clip_obs = float(clip_s)
    normalize = norm_s == "1"
    actor = _ACTOR
    n_local = actor.n_local
    pi_w1 = _load(directory, "pi_w1")
    pi_b1 = _load(directory, "pi_b1")
    pi_w2 = _load(directory, "pi_w2")
    pi_b2 = _load(directory, "pi_b2")
    pi_w3 = _load(directory, "pi_w3")
    pi_b3 = _load(directory, "pi_b3")
    vf_w1 = _load(directory, "vf_w1")
    vf_b1 = _load(directory, "vf_b1")
    vf_w2 = _load(directory, "vf_w2")
    vf_b2 = _load(directory, "vf_b2")
    vf_w3 = _load(directory, "vf_w3")
    vf_b3 = _load(directory, "vf_b3")
    log_std = _load(directory, "log_std")
    mean = _load(directory, "mean")
    var = _load(directory, "var")
    std = np.exp(log_std)
    obs_buf = np.zeros((n_local, n_steps, OBS_DIM), dtype=np.float64)
    raw_buf = np.zeros((n_local, n_steps, OBS_DIM), dtype=np.float64)
    act_buf = np.zeros((n_local, n_steps, ACT_DIM), dtype=np.float64)
    logp_buf = np.zeros((n_local, n_steps), dtype=np.float64)
    rew_buf = np.zeros((n_local, n_steps), dtype=np.float64)
    val_buf = np.zeros((n_local, n_steps), dtype=np.float64)
    starts_buf = np.zeros((n_local, n_steps), dtype=np.float64)
    last_dones = np.zeros(n_local, dtype=np.float64)
    ep_sum = 0.0
    ep_count = 0.0

    for t in range(n_steps):
        raw = np.stack([_clip_obs(actor.obs[i], actor.low, actor.high) for i in range(n_local)])
        norm = _normalize(raw, mean, var, clip_obs, normalize)
        action_mean = _forward(norm, pi_w1, pi_b1, pi_w2, pi_b2, pi_w3, pi_b3)
        value = _forward(norm, vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3)[:, 0]
        noise = actor.rng.standard_normal(size=(n_local, ACT_DIM))
        action = action_mean + noise * std
        diff = (action - action_mean) / std
        logp = -0.5 * np.sum(diff * diff + np.log(2.0 * np.pi) + 2.0 * log_std, axis=1)

        for i, env in enumerate(actor.envs):
            obs_buf[i, t] = norm[i]
            raw_buf[i, t] = raw[i]
            act_buf[i, t] = action[i]
            logp_buf[i, t] = logp[i]
            val_buf[i, t] = value[i]
            starts_buf[i, t] = 1.0 if actor.starts[i] else 0.0
            next_obs, reward, terminated, truncated, _ = env.step(action[i])
            next_obs = _clip_obs(next_obs, actor.low, actor.high)
            step_reward = float(reward)

            if truncated and not terminated:
                term = _normalize(next_obs, mean, var, clip_obs, normalize)
                v_term = _forward(term.reshape(1, OBS_DIM), vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3)[0, 0]
                step_reward += gamma * float(v_term)

            actor.ep_ret[i] += float(reward)
            done = bool(terminated or truncated)

            if done:
                ep_sum += actor.ep_ret[i]
                ep_count += 1.0
                actor.ep_ret[i] = 0.0
                reset_obs, _ = env.reset()
                actor.obs[i] = _clip_obs(reset_obs, actor.low, actor.high)
                actor.starts[i] = True
            else:
                actor.obs[i] = next_obs
                actor.starts[i] = False

            rew_buf[i, t] = step_reward

            if t == n_steps - 1:
                last_dones[i] = 1.0 if done else 0.0

    final = _normalize(np.stack(actor.obs), mean, var, clip_obs, normalize)
    last_values = _forward(final, vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3)[:, 0]
    last_values = last_values.copy()
    last_values[last_dones > 0.5] = 0.0
    index = actor.index
    _save(directory, index, "obs", obs_buf)
    _save(directory, index, "raw", raw_buf)
    _save(directory, index, "act", act_buf)
    _save(directory, index, "logp", logp_buf)
    _save(directory, index, "rew", rew_buf)
    _save(directory, index, "val", val_buf)
    _save(directory, index, "starts", starts_buf)
    _save(directory, index, "last_v", last_values)
    _save(directory, index, "last_d", last_dones)
    _save(directory, index, "ep", np.array([ep_sum, ep_count], dtype=np.float64))
    return n_local


def _load_policy():
    return {
        "pi_w1": _load(IPC, "pi_w1"),
        "pi_b1": _load(IPC, "pi_b1"),
        "pi_w2": _load(IPC, "pi_w2"),
        "pi_b2": _load(IPC, "pi_b2"),
        "pi_w3": _load(IPC, "pi_w3"),
        "pi_b3": _load(IPC, "pi_b3"),
        "mean": _load(IPC, "mean"),
        "var": _load(IPC, "var"),
    }


def _mean_action(obs, low, high, policy):
    raw = _clip_obs(np.asarray(obs, dtype=np.float64), low, high)
    norm = _normalize(raw, policy["mean"], policy["var"], 10.0, True)

    mean = _forward(
        norm.reshape(1, OBS_DIM),
        policy["pi_w1"],
        policy["pi_b1"],
        policy["pi_w2"],
        policy["pi_b2"],
        policy["pi_w3"],
        policy["pi_b3"],
    )

    return mean[0]


def _play_episode(max_steps: int, deterministic: bool):
    env = gym.make("BipedalWalker-v3", render_mode="rgb_array")
    obs, _ = env.reset()
    low = env.observation_space.low
    high = env.observation_space.high
    frames = []
    total = 0.0
    policy = None

    if deterministic:
        policy = _load_policy()

    for _ in range(max_steps):
        frame = env.render()

        if frame is not None:
            frames.append(np.asarray(frame))

        if deterministic:
            action = _mean_action(obs, low, high, policy)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)

        if terminated or truncated:
            break

    env.close()
    return frames, total


def _write_gif(frames, path: str, fps: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if not frames:
        print("  [UPOZORENJE] Nema frejmova za", os.path.basename(path))
        return

    imageio.mimsave(path, frames, fps=fps)
    print("  GIF:", path)


def _label(frame, text: str):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    width, height = img.size
    draw.rectangle([(0, height - 28), (width, height)], fill=(0, 0, 0))
    draw.text((8, height - 22), text, fill=(255, 255, 255))
    return np.array(img)


def _store_segment(gif_dir: str, tag: str, label: str, frames) -> None:

    if not frames:
        return

    folder = os.path.join(gif_dir, ".codon_segments", tag)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, str(len(_EVOLUTION)).zfill(3) + ".npy")
    np.save(path, np.stack(frames))
    _EVOLUTION.append((label, path))


def _write_evolution(path: str) -> None:
    usable = [(label, npy) for label, npy in _EVOLUTION if os.path.exists(npy)]

    if len(usable) < 2:
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = imageio.get_writer(path, fps=24)

    try:

        for index, (label, npy) in enumerate(usable):
            frames = np.load(npy)

            for frame in frames:
                writer.append_data(_label(frame, label))

            if index < len(usable) - 1 and len(frames) > 0:
                sep = np.full_like(frames[0], fill_value=30)

                for _ in range(12):
                    writer.append_data(sep)

    finally:
        writer.close()
    print("  GIF:", path)
    folder = os.path.dirname(usable[0][1])
    _EVOLUTION.clear()
    shutil.rmtree(folder, ignore_errors=True)


def _write_best(gif_dir: str, tag: str) -> None:
    best_frames = []
    best_reward = None
    rewards = []

    for episode in range(10):
        frames, reward = _play_episode(1600, True)
        rewards.append(reward)

        if best_reward is None or reward >= best_reward:
            best_reward = reward
            best_frames = frames

        print("  eval", episode + 1, ":", round(reward, 2))

    mean = float(np.mean(rewards))
    std = float(np.std(rewards))
    low = float(np.min(rewards))
    high = float(np.max(rewards))
    path = os.path.join(gif_dir, tag + "_best.gif")
    _write_gif(best_frames, path, 30)
    print("eval |", round(mean, 2), "|", round(std, 2), "|", round(low, 2), "|", round(high, 2), "|", path)


def _record_gifs(gif_dir: str, kind: str, n_actors: int, iteration: int) -> int:
    tag = "codon_w" + str(n_actors)

    if kind == "random":
        frames, reward = _play_episode(300, False)
        random_path = os.path.join(gif_dir, "random_agent.gif")

        if not os.path.exists(random_path):
            _write_gif(frames, random_path, 30)

        _store_segment(gif_dir, tag, "Iteracija 0 (random)", frames)
        print("  random epizoda:", round(reward, 2))
        return 1

    if kind == "snap":

        if (iteration + 1) % EVOLUTION_EVERY != 0:
            return 0

        frames, reward = _play_episode(400, True)
        _store_segment(gif_dir, tag, "Iteracija " + str(iteration + 1), frames)
        print("  snimak", iteration + 1, ":", round(reward, 2))
        return 1

    if kind == "finish":
        trained, trained_reward = _play_episode(1600, True)
        _write_gif(trained, os.path.join(gif_dir, tag + "_trained.gif"), 30)
        final, _ = _play_episode(600, True)
        _store_segment(gif_dir, tag, "Finalni model", final)
        _write_evolution(os.path.join(gif_dir, tag + "_evolution.gif"))
        _write_best(gif_dir, tag)
        print("  trenirani model:", round(trained_reward, 2))
        return 1

    return 0


def record_gifs(kind: str, n_actors: int, iteration: int) -> int:
    gif_dir = os.environ.get("CODON_GIF_DIR", "")

    if not gif_dir:
        return 0

    try:
        return _record_gifs(gif_dir, kind, n_actors, iteration)
    except Exception as exc:
        print("  [UPOZORENJE] GIF:", exc)
        return 0
