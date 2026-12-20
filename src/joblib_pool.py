"""Joblib procesi koji drže iste Python aktere kao Ray i Dask.

Joblib nema aktore. Svaki proces drži jedan objekat u globalnoj promenljivoj
i ostaje živ dok traje trening, da okruženja ne bi bila resetovana po iteraciji.
"""

from __future__ import annotations

import os

from joblib.externals.loky import ProcessPoolExecutor

_ACTOR = None


def _store_actor(cls, args) -> bool:
    global _ACTOR
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _ACTOR = cls(*args)
    return True


def _invoke(method: str, args):
    return getattr(_ACTOR, method)(*args)


class JoblibPool:
    def __init__(self) -> None:
        self.backend = "joblib"
        self._executors: list[ProcessPoolExecutor] = []
        self._started = False

    def start(self, n_workers: int) -> None:
        self._n_workers = max(1, int(n_workers))
        self._started = True

    def add(self, cls, *args) -> None:
        executor = ProcessPoolExecutor(max_workers=1)
        executor.submit(_store_actor, cls, args).result()
        self._executors.append(executor)

    def call(self, method: str, *args):
        futures = [executor.submit(_invoke, method, args) for executor in self._executors]
        return [future.result() for future in futures]

    def close(self) -> None:

        if not self._started:
            return

        for executor in self._executors:
            executor.shutdown(wait=False, kill_workers=True)

        self._executors = []
        self._started = False
