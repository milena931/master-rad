"""Ray i Dask aktori u istom PPO treningu.

Parni aktori idu na Ray, neparni na Dask. Collect se pokrece na oba
okvira pre cekanja, da rollout ide istovremeno.
"""

from __future__ import annotations

import ray

from parallel_pool import ActorPool


class RayDaskPool:
    def __init__(self, ray_address: str | None = None):
        self.backend = "ray_dask"
        self.ray_address = ray_address
        self._ray = ActorPool("ray", ray_address)
        self._dask = ActorPool("dask")
        self._owners: list[str] = []
        self._n_ray = 0
        self._n_dask = 0
        self._started = False

    def start(self, n_workers: int) -> None:
        n_workers = max(1, int(n_workers))

        if n_workers == 1:
            self._n_ray = 1
            self._n_dask = 0
        else:
            self._n_ray = (n_workers + 1) // 2
            self._n_dask = n_workers - self._n_ray

        self._ray.start(self._n_ray)

        if self._n_dask > 0:
            self._dask.start(self._n_dask)

        self._started = True

    def add(self, cls, *args) -> None:
        index = len(self._owners)

        if index < self._n_ray:
            self._ray.add(cls, *args)
            self._owners.append("ray")
            return

        self._dask.add(cls, *args)
        self._owners.append("dask")

    def call(self, method: str, *args):
        ray_future = None
        dask_futures = []

        if self._n_ray > 0:
            refs = [self._ray_put(arg) for arg in args]
            ray_future = [
                getattr(actor, method).remote(*refs) for actor in self._ray.actors
            ]

        if self._n_dask > 0:
            dask_futures = [getattr(actor, method)(*args) for actor in self._dask.actors]

        results = []
        ray_results = []
        dask_results = []

        if ray_future is not None:
            ray_results = ray.get(ray_future)

        if dask_futures:
            dask_results = [future.result() for future in dask_futures]

        ray_i = 0
        dask_i = 0

        for owner in self._owners:

            if owner == "ray":
                results.append(ray_results[ray_i])
                ray_i += 1
            else:
                results.append(dask_results[dask_i])
                dask_i += 1

        return results

    def _ray_put(self, arg):
        return ray.put(arg)

    def close(self) -> None:

        if not self._started:
            return

        self._ray.close()

        if self._n_dask > 0:
            self._dask.close()

        self._owners = []
        self._started = False
