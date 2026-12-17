"""PPO koji Codon može da prevede i paralelizuje.

Nije BipedalWalker i ne koristi PyTorch ni Gymnasium. Okruženje je mali
zglobni lanac u NumPy-ju. Rollout ide kroz @par (OpenMP niti, po jedan
env po iteraciji petlje), a PPO update ostaje na jednom threadu: isto
kao u src/ppo.py, gde aktori skupljaju podatke a glavni proces uči.

Pokretanje:

    codon run -release src/codon_ppo.py 1
    codon run -release src/codon_ppo.py 4

Prvi argument je broj niti, drugi (opciono) broj iteracija, treći
(opciono) broj Euler podkoraka po koraku okruženja. Podrazumevano je
512 podkoraka: jeftina mreža, skupa fizika, kao Box2D u drugom PPO.
Broj okruženja je fiksan (32).
"""

import sys
import time

import numpy as np

N_ENVS = 32
N_STEPS = 256
N_JOINTS = 3
OBS_DIM = 6
ACT_DIM = 3
HIDDEN = 64
N_ITERS = 20
N_EPOCHS = 4
BATCH = 64
GAMMA = 0.99
LAM = 0.95
CLIP = 0.2
LR = 3e-4
VF_COEF = 0.5
DT = 0.05
SUBSTEPS = 512
ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1e-5


def gemv(w, x, b, out) -> None:
    n_out = w.shape[0]
    n_in = w.shape[1]

    for i in range(n_out):
        s = b[i]

        for j in range(n_in):
            s += w[i, j] * x[j]

        out[i] = s


def tanh_inplace(h) -> None:

    for i in range(h.shape[0]):
        h[i] = np.tanh(h[i])


def policy_forward(obs, w1, b1, w2, b2, h, mean) -> None:
    gemv(w1, obs, b1, h)
    tanh_inplace(h)
    gemv(w2, h, b2, mean)


def value_forward(obs, w1, b1, w2, b2, h, v) -> float:
    gemv(w1, obs, b1, h)
    tanh_inplace(h)
    gemv(w2, h, b2, v)
    return v[0]


def gaussian_logp(action, mean, std, log_std) -> float:
    total = 0.0

    for i in range(ACT_DIM):
        diff = (action[i] - mean[i]) / std[i]
        total += diff * diff + 2.0 * log_std[i]

    return -0.5 * (total + float(ACT_DIM) * np.log(2.0 * np.pi))


def reset_env(index: int, episode: int, q, dq) -> None:

    for i in range(N_JOINTS):
        q[i] = 0.05 * float((index * 13 + episode * 5 + i * 3) % 11 - 5)
        dq[i] = 0.0


def pack_obs(q, dq, obs) -> None:

    for i in range(N_JOINTS):
        obs[i] = q[i]
        obs[N_JOINTS + i] = dq[i]


def step_chain(q, dq, torque, nq, ndq, substeps: int):
    dt = DT / float(substeps)

    for i in range(N_JOINTS):
        nq[i] = q[i]
        ndq[i] = dq[i]

    for _s in range(substeps):

        for i in range(N_JOINTS):
            acc = torque[i] - 0.15 * ndq[i] - np.sin(nq[i])

            if i > 0:
                acc += 0.25 * np.sin(nq[i] - nq[i - 1])

            ndq[i] = ndq[i] + acc * dt
            nq[i] = nq[i] + ndq[i] * dt

    upright = 0.0
    energy = 0.0

    for i in range(N_JOINTS):
        upright += nq[i] * nq[i]
        energy += torque[i] * torque[i]

    return 1.0 - upright - 0.01 * energy, upright > 4.0


def gae_env(rew, val, done, last_v, adv, ret) -> None:
    last_gae = 0.0

    for t in range(N_STEPS - 1, -1, -1):
        next_non = 1.0 - done[t]

        if t == N_STEPS - 1:
            next_v = last_v
        else:
            next_v = val[t + 1]

        delta = rew[t] + GAMMA * next_v * next_non - val[t]
        last_gae = delta + GAMMA * LAM * next_non * last_gae
        adv[t] = last_gae
        ret[t] = last_gae + val[t]


def collect(n_threads, substeps, q, dq, ep_i, noise, std, w1, b1, w2, b2, log_std, vw1, vb1, vw2, vb2, obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf, ep_returns) -> None:

    @par(num_threads=n_threads)
    for e in range(N_ENVS):
        qe = np.empty(N_JOINTS)
        dqe = np.empty(N_JOINTS)
        nq = np.empty(N_JOINTS)
        ndq = np.empty(N_JOINTS)
        obs = np.empty(OBS_DIM)
        h = np.empty(HIDDEN)
        hv = np.empty(HIDDEN)
        vv = np.empty(1)
        mean = np.empty(ACT_DIM)
        action = np.empty(ACT_DIM)
        torque = np.empty(ACT_DIM)

        for i in range(N_JOINTS):
            qe[i] = q[e, i]
            dqe[i] = dq[e, i]

        running = 0.0

        for t in range(N_STEPS):
            pack_obs(qe, dqe, obs)

            for i in range(OBS_DIM):
                obs_buf[e, t, i] = obs[i]

            policy_forward(obs, w1, b1, w2, b2, h, mean)

            for i in range(ACT_DIM):
                a = mean[i] + std[i] * noise[e, t, i]
                action[i] = a
                act_buf[e, t, i] = a

                if a > 1.0:
                    a = 1.0

                if a < -1.0:
                    a = -1.0

                torque[i] = a

            val_buf[e, t] = value_forward(obs, vw1, vb1, vw2, vb2, hv, vv)
            logp_buf[e, t] = gaussian_logp(action, mean, std, log_std)
            reward, fallen = step_chain(qe, dqe, torque, nq, ndq, substeps)
            rew_buf[e, t] = reward
            running += reward

            for i in range(N_JOINTS):
                qe[i] = nq[i]
                dqe[i] = ndq[i]

            if fallen:
                done_buf[e, t] = 1.0
                ep_i[e] = ep_i[e] + 1
                reset_env(e, int(ep_i[e]), qe, dqe)
            else:
                done_buf[e, t] = 0.0

        ep_returns[e] = running

        for i in range(N_JOINTS):
            q[e, i] = qe[i]
            dq[e, i] = dqe[i]


def advantages(n_threads, q, dq, rew_buf, val_buf, done_buf, adv, ret, vw1, vb1, vw2, vb2) -> None:

    @par(num_threads=n_threads)
    for e in range(N_ENVS):
        obs = np.empty(OBS_DIM)
        hv = np.empty(HIDDEN)
        vv = np.empty(1)
        qe = np.empty(N_JOINTS)
        dqe = np.empty(N_JOINTS)

        for i in range(N_JOINTS):
            qe[i] = q[e, i]
            dqe[i] = dq[e, i]

        pack_obs(qe, dqe, obs)

        if done_buf[e, N_STEPS - 1] > 0.5:
            last_v = 0.0
        else:
            last_v = value_forward(obs, vw1, vb1, vw2, vb2, hv, vv)

        gae_env(rew_buf[e], val_buf[e], done_buf[e], last_v, adv[e], ret[e])


def shuffle(order) -> None:
    n = order.shape[0]

    for i in range(n - 1, 0, -1):
        j = int(np.random.randint(0, i + 1))
        tmp = order[i]
        order[i] = order[j]
        order[j] = tmp


def mlp_batch(x, w1, b1, w2, b2):
    pre = x @ w1.T + b1
    h = np.tanh(pre)
    out = h @ w2.T + b2
    return h, out


def adam(param, grad, moment, second, step: int) -> None:
    moment *= ADAM_B1
    moment += (1.0 - ADAM_B1) * grad
    second *= ADAM_B2
    second += (1.0 - ADAM_B2) * (grad * grad)
    mhat = moment / (1.0 - ADAM_B1 ** step)
    vhat = second / (1.0 - ADAM_B2 ** step)
    param -= LR * mhat / (np.sqrt(vhat) + ADAM_EPS)


def clip_log_std(log_std) -> None:

    for i in range(ACT_DIM):

        if log_std[i] > 1.0:
            log_std[i] = 1.0

        if log_std[i] < -2.0:
            log_std[i] = -2.0


def ppo_update(obs, act, old_logp, adv, ret, w1, b1, w2, b2, log_std, vw1, vb1, vw2, vb2, m_w1, v_w1, m_b1, v_b1, m_w2, v_w2, m_b2, v_b2, m_ls, v_ls, m_vw1, v_vw1, m_vb1, v_vb1, m_vw2, v_vw2, m_vb2, v_vb2, step0: int):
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
            h, mean = mlp_batch(xb, w1, b1, w2, b2)
            diff = (ab - mean) / std
            logp = -0.5 * np.sum(diff * diff + np.log(2.0 * np.pi) + 2.0 * log_std, axis=1)
            log_ratio = logp - oldb
            ratio = np.exp(log_ratio)
            high = (advb > 0.0) & (ratio > 1.0 + CLIP)
            low = (advb < 0.0) & (ratio < 1.0 - CLIP)
            dlogp = np.where(high | low, 0.0, -advb * ratio) / mb
            dmean = dlogp[:, None] * diff / std
            dls = np.sum(dlogp[:, None] * (diff * diff - 1.0), axis=0)
            dh = dmean @ w2
            dpre = dh * (1.0 - h * h)
            step += 1
            adam(w2, dmean.T @ h, m_w2, v_w2, step)
            adam(b2, dmean.sum(axis=0), m_b2, v_b2, step)
            adam(w1, dpre.T @ xb, m_w1, v_w1, step)
            adam(b1, dpre.sum(axis=0), m_b1, v_b1, step)
            adam(log_std, dls, m_ls, v_ls, step)
            clip_log_std(log_std)
            hv, v = mlp_batch(xb, vw1, vb1, vw2, vb2)
            dv = (2.0 * VF_COEF * (v[:, 0] - retb) / mb)[:, None]
            dhv = dv @ vw2
            dprev = dhv * (1.0 - hv * hv)
            adam(vw2, dv.T @ hv, m_vw2, v_vw2, step)
            adam(vb2, dv.sum(axis=0), m_vb2, v_vb2, step)
            adam(vw1, dprev.T @ xb, m_vw1, v_vw1, step)
            adam(vb1, dprev.sum(axis=0), m_vb1, v_vb1, step)
            kl_sum += float(np.mean((ratio - 1.0) - log_ratio))
            n_mb += 1

    return kl_sum / float(n_mb), step


def train(n_threads: int, n_iters: int, substeps: int) -> None:
    rng = np.random.default_rng(0)
    np.random.seed(0)
    w1 = rng.normal(scale=0.1, size=(HIDDEN, OBS_DIM))
    b1 = np.zeros(HIDDEN)
    w2 = rng.normal(scale=0.01, size=(ACT_DIM, HIDDEN))
    b2 = np.zeros(ACT_DIM)
    log_std = np.full(ACT_DIM, -0.5)
    vw1 = rng.normal(scale=0.1, size=(HIDDEN, OBS_DIM))
    vb1 = np.zeros(HIDDEN)
    vw2 = rng.normal(scale=0.1, size=(1, HIDDEN))
    vb2 = np.zeros(1)
    m_w1 = np.zeros((HIDDEN, OBS_DIM))
    v_w1 = np.zeros((HIDDEN, OBS_DIM))
    m_b1 = np.zeros(HIDDEN)
    v_b1 = np.zeros(HIDDEN)
    m_w2 = np.zeros((ACT_DIM, HIDDEN))
    v_w2 = np.zeros((ACT_DIM, HIDDEN))
    m_b2 = np.zeros(ACT_DIM)
    v_b2 = np.zeros(ACT_DIM)
    m_ls = np.zeros(ACT_DIM)
    v_ls = np.zeros(ACT_DIM)
    m_vw1 = np.zeros((HIDDEN, OBS_DIM))
    v_vw1 = np.zeros((HIDDEN, OBS_DIM))
    m_vb1 = np.zeros(HIDDEN)
    v_vb1 = np.zeros(HIDDEN)
    m_vw2 = np.zeros((1, HIDDEN))
    v_vw2 = np.zeros((1, HIDDEN))
    m_vb2 = np.zeros(1)
    v_vb2 = np.zeros(1)
    q = np.zeros((N_ENVS, N_JOINTS))
    dq = np.zeros((N_ENVS, N_JOINTS))
    ep_i = np.zeros(N_ENVS)

    for e in range(N_ENVS):
        reset_env(e, 0, q[e], dq[e])

    obs_buf = np.empty((N_ENVS, N_STEPS, OBS_DIM))
    act_buf = np.empty((N_ENVS, N_STEPS, ACT_DIM))
    logp_buf = np.empty((N_ENVS, N_STEPS))
    rew_buf = np.empty((N_ENVS, N_STEPS))
    val_buf = np.empty((N_ENVS, N_STEPS))
    done_buf = np.empty((N_ENVS, N_STEPS))
    adv = np.empty((N_ENVS, N_STEPS))
    ret = np.empty((N_ENVS, N_STEPS))
    ep_returns = np.zeros(N_ENVS)
    flat = N_ENVS * N_STEPS
    step = 0

    print("codon PPO | niti =", n_threads, "| env =", N_ENVS, "x", N_STEPS, "| podkoraci =", substeps)
    print("iter | nagrada | koraka/s | iter(s) | rollout(s) | update(s) | KL")

    for it in range(n_iters):
        t0 = time.time()
        noise = rng.normal(size=(N_ENVS, N_STEPS, ACT_DIM))
        std = np.exp(log_std)

        collect(
            n_threads, substeps, q, dq, ep_i, noise, std,
            w1, b1, w2, b2, log_std, vw1, vb1, vw2, vb2,
            obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf, ep_returns,
        )

        advantages(
            n_threads, q, dq, rew_buf, val_buf, done_buf, adv, ret, vw1, vb1, vw2, vb2,
        )

        rollout_sec = time.time() - t0

        kl, step = ppo_update(
            np.reshape(obs_buf, (flat, OBS_DIM)),
            np.reshape(act_buf, (flat, ACT_DIM)),
            np.reshape(logp_buf, (flat,)),
            np.reshape(adv, (flat,)),
            np.reshape(ret, (flat,)),
            w1, b1, w2, b2, log_std, vw1, vb1, vw2, vb2,
            m_w1, v_w1, m_b1, v_b1, m_w2, v_w2, m_b2, v_b2, m_ls, v_ls,
            m_vw1, v_vw1, m_vb1, v_vb1, m_vw2, v_vw2, m_vb2, v_vb2,
            step,
        )

        update_sec = time.time() - t0 - rollout_sec
        elapsed = time.time() - t0
        reward = float(np.mean(ep_returns))
        rate = float(flat) / elapsed if elapsed > 0.0 else 0.0

        print(
            it, "|", round(reward, 2), "|", round(rate, 1), "|", round(elapsed, 3),
            "|", round(rollout_sec, 3), "|", round(update_sec, 3), "|", round(kl, 5),
        )


n_threads = 1
n_iters = N_ITERS
substeps = SUBSTEPS

if len(sys.argv) > 1:
    n_threads = int(sys.argv[1])

if len(sys.argv) > 2:
    n_iters = int(sys.argv[2])

if len(sys.argv) > 3:
    substeps = int(sys.argv[3])

train(n_threads, n_iters, substeps)
