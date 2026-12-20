"""PPO za BipedalWalker-v3 koji Codon prevede.

Isti hiperparametri kao src/ppo.py (sb3/ppo-BipedalWalker-v3): 32 okruzenja,
2048 koraka, mreza 64-64, gamma 0.999, clip 0.18. Gymnasium i Box2D ostaju
u Python procesu. Vise Box2D svetova u jednoj @par petlji srusi proces, pa
svaki proces drzi svoj shard okruzenja. GAE i Adam su u Codon-u. GAE ide
kroz @par, update je na jednom threadu.

Pokretanje iz korena repozitorijuma:

    export CODON_PYTHON=/usr/lib/x86_64-linux-gnu/libpython3.12.so
    export PYTHONPATH="src:.venv/lib/python3.12/site-packages"
    export OPENBLAS_NUM_THREADS=1
    codon run -release src/codon_bipedal_ppo.py 1
    codon run -release src/codon_bipedal_ppo.py 4

Argumenti: broj procesa, broj iteracija, koraka po okruzenju, broj okruzenja.
Podrazumevano je 1 iteracija, 2048 koraka, 32 okruzenja.
"""

import sys
import time

import numpy as np
from python import codon_bipedal_worker as worker
from python import multiprocessing as mp
from python import os as pyos

IPC = "/dev/shm/codon_bipedal_ipc"
OBS_DIM = 24
ACT_DIM = 4
HIDDEN = 64
N_ENVS = 32
N_STEPS = 2048
N_ITERS = 1
N_EPOCHS = 10
BATCH = 64
GAMMA = 0.999
LAM = 0.95
CLIP = 0.18
LR = 3e-4
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1e-5
CLIP_OBS = 10.0


def shard_sizes(n_envs: int, n_actors: int):
    n_actors = max(1, min(n_actors, n_envs))
    base = n_envs // n_actors
    extra = n_envs % n_actors
    sizes = []

    for i in range(n_actors):
        add = 0

        if i < extra:
            add = 1

        sizes.append(base + add)

    return sizes


def save_named(name: str, value) -> None:
    np.save(IPC + "/" + name + ".npy", value)


def save_policy(
    pi_w1, pi_b1, pi_w2, pi_b2, pi_w3, pi_b3,
    vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3,
    log_std, mean, var,
) -> None:
    save_named("pi_w1", pi_w1)
    save_named("pi_b1", pi_b1)
    save_named("pi_w2", pi_w2)
    save_named("pi_b2", pi_b2)
    save_named("pi_w3", pi_w3)
    save_named("pi_b3", pi_b3)
    save_named("vf_w1", vf_w1)
    save_named("vf_b1", vf_b1)
    save_named("vf_w2", vf_w2)
    save_named("vf_b2", vf_b2)
    save_named("vf_w3", vf_w3)
    save_named("vf_b3", vf_b3)
    save_named("log_std", log_std)
    save_named("mean", mean)
    save_named("var", var)


def actor_file(index: int, name: str) -> str:
    return IPC + "/a" + str(index) + "_" + name + ".npy"


def place_3d(index: int, name: str, dest, cursor: int, n_local: int) -> None:
    shard = np.load(actor_file(index, name), ndim=3, dtype=float)
    dest[cursor:cursor + n_local] = shard


def place_2d(index: int, name: str, dest, cursor: int, n_local: int) -> None:
    shard = np.load(actor_file(index, name), ndim=2, dtype=float)
    dest[cursor:cursor + n_local] = shard


def place_1d(index: int, name: str, dest, cursor: int, n_local: int) -> None:
    shard = np.load(actor_file(index, name), ndim=1, dtype=float)
    dest[cursor:cursor + n_local] = shard


def gae_env(n_steps: int, rew, val, starts, last_v: float, last_d: float, adv, ret) -> None:
    last_gae = 0.0

    for t in range(n_steps - 1, -1, -1):

        if t == n_steps - 1:
            next_non = 1.0 - last_d
            next_v = last_v
        else:
            next_non = 1.0 - starts[t + 1]
            next_v = val[t + 1]

        delta = rew[t] + GAMMA * next_v * next_non - val[t]
        last_gae = delta + GAMMA * LAM * next_non * last_gae
        adv[t] = last_gae
        ret[t] = last_gae + val[t]


def advantages(n_threads: int, n_envs: int, n_steps: int, rew, val, starts, last_v, last_d, adv, ret) -> None:

    @par(num_threads=n_threads)
    for e in range(n_envs):
        gae_env(n_steps, rew[e], val[e], starts[e], float(last_v[e]), float(last_d[e]), adv[e], ret[e])


def rms_update(mean, var, count: float, batch) -> float:
    batch_count = float(batch.shape[0])
    batch_mean = batch.mean(axis=0)
    batch_var = batch.var(axis=0)
    delta = batch_mean - mean
    total = count + batch_count
    new_mean = mean + delta * batch_count / total
    new_var = (var * count + batch_var * batch_count + delta * delta * count * batch_count / total) / total

    for i in range(OBS_DIM):
        mean[i] = new_mean[i]
        var[i] = new_var[i]

    return total


def shuffle(order) -> None:
    n = order.shape[0]

    for i in range(n - 1, 0, -1):
        j = int(np.random.randint(0, i + 1))
        tmp = order[i]
        order[i] = order[j]
        order[j] = tmp


def mlp_forward(x, w1, b1, w2, b2, w3, b3):
    pre1 = x @ w1.T + b1
    h1 = np.tanh(pre1)
    pre2 = h1 @ w2.T + b2
    h2 = np.tanh(pre2)
    out = h2 @ w3.T + b3
    return h1, h2, out


def mlp_grads(x, h1, h2, w2, w3, dout):
    dw3 = dout.T @ h2
    db3 = dout.sum(axis=0)
    dh2 = dout @ w3
    dpre2 = dh2 * (1.0 - h2 * h2)
    dw2 = dpre2.T @ h1
    db2 = dpre2.sum(axis=0)
    dh1 = dpre2 @ w2
    dpre1 = dh1 * (1.0 - h1 * h1)
    dw1 = dpre1.T @ x
    db1 = dpre1.sum(axis=0)
    return dw1, db1, dw2, db2, dw3, db3


def sqsum(value) -> float:
    return float(np.sum(value * value))


def adam(param, grad, moment, second, step: int) -> None:
    moment *= ADAM_B1
    moment += (1.0 - ADAM_B1) * grad
    second *= ADAM_B2
    second += (1.0 - ADAM_B2) * (grad * grad)
    mhat = moment / (1.0 - ADAM_B1 ** step)
    vhat = second / (1.0 - ADAM_B2 ** step)
    param -= LR * mhat / (np.sqrt(vhat) + ADAM_EPS)


def ppo_update(obs, act, old_logp, adv, ret, pi_w1, pi_b1, pi_w2, pi_b2, pi_w3, pi_b3, log_std, vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3, m_pi_w1, v_pi_w1, m_pi_b1, v_pi_b1, m_pi_w2, v_pi_w2, m_pi_b2, v_pi_b2, m_pi_w3, v_pi_w3, m_pi_b3, v_pi_b3, m_ls, v_ls, m_vf_w1, v_vf_w1, m_vf_b1, v_vf_b1, m_vf_w2, v_vf_w2, m_vf_b2, v_vf_b2, m_vf_w3, v_vf_w3, m_vf_b3, v_vf_b3, step0: int):
    n = obs.shape[0]
    order = np.arange(n)
    kl_sum = 0.0
    n_mb = 0
    step = step0

    for _epoch in range(N_EPOCHS):
        shuffle(order)

        for start in range(0, n, BATCH):
            stop = start + BATCH

            if stop > n:
                stop = n

            idx = order[start:stop]
            xb = obs[idx]
            ab = act[idx]
            oldb = old_logp[idx]
            advb = adv[idx]
            retb = ret[idx]
            mb = float(idx.shape[0])
            advb = (advb - advb.mean()) / (advb.std() + 1e-8)
            std = np.exp(log_std)
            h1, h2, mean = mlp_forward(xb, pi_w1, pi_b1, pi_w2, pi_b2, pi_w3, pi_b3)
            diff = (ab - mean) / std
            logp = -0.5 * np.sum(diff * diff + np.log(2.0 * np.pi) + 2.0 * log_std, axis=1)
            log_ratio = logp - oldb
            ratio = np.exp(log_ratio)
            high = (advb > 0.0) & (ratio > 1.0 + CLIP)
            low = (advb < 0.0) & (ratio < 1.0 - CLIP)
            dlogp = np.where(high | low, 0.0, -advb * ratio) / mb
            dmean = dlogp[:, None] * diff / std
            dls = np.sum(dlogp[:, None] * (diff * diff - 1.0), axis=0)
            dw1, db1, dw2, db2, dw3, db3 = mlp_grads(xb, h1, h2, pi_w2, pi_w3, dmean)
            hv1, hv2, value = mlp_forward(xb, vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3)
            dv = (2.0 * VF_COEF * (value[:, 0] - retb) / mb)[:, None]
            vdw1, vdb1, vdw2, vdb2, vdw3, vdb3 = mlp_grads(xb, hv1, hv2, vf_w2, vf_w3, dv)
            normal = sqsum(dw1) + sqsum(db1) + sqsum(dw2) + sqsum(db2) + sqsum(dw3) + sqsum(db3)
            normal += sqsum(dls) + sqsum(vdw1) + sqsum(vdb1) + sqsum(vdw2) + sqsum(vdb2) + sqsum(vdw3) + sqsum(vdb3)
            normal = normal ** 0.5
            scale = 1.0

            if normal > MAX_GRAD_NORM:
                scale = MAX_GRAD_NORM / (normal + 1e-8)

            step += 1
            adam(pi_w3, dw3 * scale, m_pi_w3, v_pi_w3, step)
            adam(pi_b3, db3 * scale, m_pi_b3, v_pi_b3, step)
            adam(pi_w2, dw2 * scale, m_pi_w2, v_pi_w2, step)
            adam(pi_b2, db2 * scale, m_pi_b2, v_pi_b2, step)
            adam(pi_w1, dw1 * scale, m_pi_w1, v_pi_w1, step)
            adam(pi_b1, db1 * scale, m_pi_b1, v_pi_b1, step)
            adam(log_std, dls * scale, m_ls, v_ls, step)
            adam(vf_w3, vdw3 * scale, m_vf_w3, v_vf_w3, step)
            adam(vf_b3, vdb3 * scale, m_vf_b3, v_vf_b3, step)
            adam(vf_w2, vdw2 * scale, m_vf_w2, v_vf_w2, step)
            adam(vf_b2, vdb2 * scale, m_vf_b2, v_vf_b2, step)
            adam(vf_w1, vdw1 * scale, m_vf_w1, v_vf_w1, step)
            adam(vf_b1, vdb1 * scale, m_vf_b1, v_vf_b1, step)
            kl_sum += float(np.mean((ratio - 1.0) - log_ratio))
            n_mb += 1

    return kl_sum / float(max(n_mb, 1)), step


def train(n_actors: int, n_iters: int, n_steps: int, n_envs: int) -> None:
    pyos.makedirs(IPC, exist_ok=True)
    exe = pyos.path.join(pyos.getcwd(), ".venv", "bin", "python")
    mp.set_executable(exe)
    ctx = mp.get_context("spawn")
    rng = np.random.default_rng(0)
    np.random.seed(0)
    pi_w1 = rng.normal(scale=0.1, size=(HIDDEN, OBS_DIM))
    pi_b1 = np.zeros(HIDDEN)
    pi_w2 = rng.normal(scale=0.1, size=(HIDDEN, HIDDEN))
    pi_b2 = np.zeros(HIDDEN)
    pi_w3 = rng.normal(scale=0.01, size=(ACT_DIM, HIDDEN))
    pi_b3 = np.zeros(ACT_DIM)
    log_std = np.zeros(ACT_DIM)
    vf_w1 = rng.normal(scale=0.1, size=(HIDDEN, OBS_DIM))
    vf_b1 = np.zeros(HIDDEN)
    vf_w2 = rng.normal(scale=0.1, size=(HIDDEN, HIDDEN))
    vf_b2 = np.zeros(HIDDEN)
    vf_w3 = rng.normal(scale=0.1, size=(1, HIDDEN))
    vf_b3 = np.zeros(1)
    m_pi_w1 = np.zeros((HIDDEN, OBS_DIM))
    v_pi_w1 = np.zeros((HIDDEN, OBS_DIM))
    m_pi_b1 = np.zeros(HIDDEN)
    v_pi_b1 = np.zeros(HIDDEN)
    m_pi_w2 = np.zeros((HIDDEN, HIDDEN))
    v_pi_w2 = np.zeros((HIDDEN, HIDDEN))
    m_pi_b2 = np.zeros(HIDDEN)
    v_pi_b2 = np.zeros(HIDDEN)
    m_pi_w3 = np.zeros((ACT_DIM, HIDDEN))
    v_pi_w3 = np.zeros((ACT_DIM, HIDDEN))
    m_pi_b3 = np.zeros(ACT_DIM)
    v_pi_b3 = np.zeros(ACT_DIM)
    m_ls = np.zeros(ACT_DIM)
    v_ls = np.zeros(ACT_DIM)
    m_vf_w1 = np.zeros((HIDDEN, OBS_DIM))
    v_vf_w1 = np.zeros((HIDDEN, OBS_DIM))
    m_vf_b1 = np.zeros(HIDDEN)
    v_vf_b1 = np.zeros(HIDDEN)
    m_vf_w2 = np.zeros((HIDDEN, HIDDEN))
    v_vf_w2 = np.zeros((HIDDEN, HIDDEN))
    m_vf_b2 = np.zeros(HIDDEN)
    v_vf_b2 = np.zeros(HIDDEN)
    m_vf_w3 = np.zeros((1, HIDDEN))
    v_vf_w3 = np.zeros((1, HIDDEN))
    m_vf_b3 = np.zeros(1)
    v_vf_b3 = np.zeros(1)
    mean = np.zeros(OBS_DIM)
    var = np.ones(OBS_DIM)
    rms_count = 1e-4
    sizes = shard_sizes(n_envs, n_actors)
    n_actors = len(sizes)
    obs = np.empty((n_envs, n_steps, OBS_DIM))
    act = np.empty((n_envs, n_steps, ACT_DIM))
    logp = np.empty((n_envs, n_steps))
    rew = np.empty((n_envs, n_steps))
    val = np.empty((n_envs, n_steps))
    starts = np.empty((n_envs, n_steps))
    raw = np.empty((n_envs, n_steps, OBS_DIM))
    last_v = np.empty(n_envs)
    last_d = np.empty(n_envs)
    adv = np.empty((n_envs, n_steps))
    ret = np.empty((n_envs, n_steps))
    flat = n_envs * n_steps
    step = 0
    offset = 0

    for index in range(n_actors):
        pool = ctx.Pool(1)
        worker.remember(pool)
        spec = str(index) + " " + str(sizes[index]) + " 0 " + str(offset)
        pool.map(worker.init_actor, worker.one(spec))
        offset += sizes[index]

    print("codon BipedalWalker-v3 | procesi =", n_actors, "| env =", n_envs, "x", n_steps)
    print("iter | nagrada | ep | koraka/s | iter(s) | rollout(s) | update(s) | KL")
    worker.record_gifs("random", n_actors, 0)

    for it in range(n_iters):
        t0 = time.time()

        save_policy(
            pi_w1, pi_b1, pi_w2, pi_b2, pi_w3, pi_b3,
            vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3,
            log_std, mean, var,
        )

        roll_spec = str(n_steps) + " " + str(GAMMA) + " " + str(CLIP_OBS) + " 1 " + IPC
        cursor = 0
        ep_sum = 0.0
        ep_count = 0.0
        jobs = []

        for index in range(n_actors):
            jobs.append(worker.launch(index, roll_spec))

        for index in range(n_actors):
            worker.wait(jobs[index])
            n_local = sizes[index]
            place_3d(index, "obs", obs, cursor, n_local)
            place_3d(index, "raw", raw, cursor, n_local)
            place_3d(index, "act", act, cursor, n_local)
            place_2d(index, "logp", logp, cursor, n_local)
            place_2d(index, "rew", rew, cursor, n_local)
            place_2d(index, "val", val, cursor, n_local)
            place_2d(index, "starts", starts, cursor, n_local)
            place_1d(index, "last_v", last_v, cursor, n_local)
            place_1d(index, "last_d", last_d, cursor, n_local)
            ep = np.load(actor_file(index, "ep"), ndim=1, dtype=float)
            ep_sum += float(ep[0])
            ep_count += float(ep[1])
            cursor += n_local

        rollout_sec = time.time() - t0
        rms_count = rms_update(mean, var, rms_count, np.reshape(raw, (flat, OBS_DIM)))
        advantages(n_actors, n_envs, n_steps, rew, val, starts, last_v, last_d, adv, ret)

        kl, step = ppo_update(
            np.reshape(obs, (flat, OBS_DIM)),
            np.reshape(act, (flat, ACT_DIM)),
            np.reshape(logp, (flat,)),
            np.reshape(adv, (flat,)),
            np.reshape(ret, (flat,)),
            pi_w1, pi_b1, pi_w2, pi_b2, pi_w3, pi_b3, log_std,
            vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3,
            m_pi_w1, v_pi_w1, m_pi_b1, v_pi_b1, m_pi_w2, v_pi_w2, m_pi_b2, v_pi_b2,
            m_pi_w3, v_pi_w3, m_pi_b3, v_pi_b3, m_ls, v_ls,
            m_vf_w1, v_vf_w1, m_vf_b1, v_vf_b1, m_vf_w2, v_vf_w2, m_vf_b2, v_vf_b2,
            m_vf_w3, v_vf_w3, m_vf_b3, v_vf_b3,
            step,
        )

        elapsed = time.time() - t0
        update_sec = elapsed - rollout_sec
        reward = ep_sum / ep_count if ep_count > 0.0 else 0.0
        rate = float(flat) / elapsed if elapsed > 0.0 else 0.0

        print(
            it, "|", round(reward, 2), "|", int(ep_count), "|", round(rate, 1),
            "|", round(elapsed, 3), "|", round(rollout_sec, 3), "|", round(update_sec, 3),
            "|", round(kl, 5),
        )

        save_policy(
            pi_w1, pi_b1, pi_w2, pi_b2, pi_w3, pi_b3,
            vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3,
            log_std, mean, var,
        )

        worker.record_gifs("snap", n_actors, it)

    worker.close_pools()

    save_policy(
        pi_w1, pi_b1, pi_w2, pi_b2, pi_w3, pi_b3,
        vf_w1, vf_b1, vf_w2, vf_b2, vf_w3, vf_b3,
        log_std, mean, var,
    )

    worker.record_gifs("finish", n_actors, n_iters)


n_actors = 1
n_iters = N_ITERS
n_steps = N_STEPS
n_envs = N_ENVS

if len(sys.argv) > 1:
    n_actors = int(sys.argv[1])

if len(sys.argv) > 2:
    n_iters = int(sys.argv[2])

if len(sys.argv) > 3:
    n_steps = int(sys.argv[3])

if len(sys.argv) > 4:
    n_envs = int(sys.argv[4])

train(n_actors, n_iters, n_steps, n_envs)
