"""PyTorch multiprocessing procesi koji drže iste Python aktere.

torch.multiprocessing koristi spawn i ume da prenese tenzore.
Svaki proces drži jednog aktera i ostaje živ dok traje trening,
da okruženja ne bi bila resetovana po iteraciji.
"""

from __future__ import annotations

import os

import torch.multiprocessing as mp

_ACTOR = None


def _store_actor(cls, args) -> bool:
    global _ACTOR
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _ACTOR = cls(*args)
    return True


def _invoke(method: str, args):
    return getattr(_ACTOR, method)(*args)


class TorchPool:
    def __init__(self) -> None:
        self.backend = "torch"
        self._ctx = mp.get_context("spawn")
        self._pools: list = []
        self._started = False

    def start(self, n_workers: int) -> None:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        self._n_workers = max(1, int(n_workers))
        self._started = True

    def add(self, cls, *args) -> None:
        pool = self._ctx.Pool(processes=1)
        pool.apply(_store_actor, (cls, args))
        self._pools.append(pool)

    def call(self, method: str, *args):
        jobs = [pool.apply_async(_invoke, (method, args)) for pool in self._pools]
        return [job.get() for job in jobs]

    def close(self) -> None:

        if not self._started:
            return

        for pool in self._pools:
            pool.terminate()
            pool.join()

        self._pools = []
        self._started = False
