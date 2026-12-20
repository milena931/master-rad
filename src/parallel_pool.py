"""Isti Python akteri, tri načina da rade paralelno: Ray, Dask ili Joblib."""

from __future__ import annotations

import logging
import os

import ray
from dask.distributed import Client, LocalCluster

from joblib_pool import JoblibPool


class ActorPool:
    def __init__(self, backend: str = "ray", ray_address: str | None = None):
        name = str(backend).lower()
        self.backend = name if name in ("dask", "joblib") else "ray"
        self.ray_address = ray_address
        self.actors: list = []
        self._remote: dict = {}
        self._client = None
        self._cluster = None
        self._workers: list = []
        self._joblib: JoblibPool | None = None
        self._started = False

    def start(self, n_workers: int) -> None:
        n_workers = max(1, int(n_workers))
        if self.backend == "joblib":
            self._joblib = JoblibPool()
            self._joblib.start(n_workers)
            self._started = True
            return

        if self.backend == "ray":

            if self.ray_address:
                ray.init(address=self.ray_address, ignore_reinit_error=True, log_to_driver=False)
            else:

                ray.init(
                    num_cpus=n_workers,
                    include_dashboard=False,
                    log_to_driver=False,
                    ignore_reinit_error=True,
                )

            self._started = True
            return

        self._cluster = LocalCluster(
            n_workers=n_workers,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
            silence_logs=logging.ERROR,
            memory_limit=0,
        )

        self._client = Client(self._cluster)
        self._workers = list(self._client.scheduler_info()["workers"])
        self._started = True

    def add(self, cls, *args) -> None:

        if self.backend == "joblib":
            self._joblib.add(cls, *args)
            return

        if self.backend == "ray":
            remote = self._remote.get(cls)

            if remote is None:
                remote = ray.remote(num_cpus=1, max_restarts=0)(cls)
                self._remote[cls] = remote

            self.actors.append(remote.remote(*args))
            return

        worker = self._workers[len(self.actors) % len(self._workers)]
        future = self._client.submit(cls, *args, actor=True, workers=[worker])
        self.actors.append(future.result())

    def call(self, method: str, *args):

        if self.backend == "joblib":
            return self._joblib.call(method, *args)

        if self.backend == "ray":
            refs = [ray.put(arg) for arg in args]
            return ray.get([getattr(actor, method).remote(*refs) for actor in self.actors])

        futures = [getattr(actor, method)(*args) for actor in self.actors]
        return [future.result() for future in futures]

    def close(self) -> None:

        if not self._started:
            return

        if self.backend == "joblib":

            if self._joblib is not None:
                self._joblib.close()

        elif self.backend == "ray":

            for actor in self.actors:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception:
                    pass

            if ray.is_initialized():
                ray.shutdown()

        else:
            try:

                if self._client is not None:
                    self._client.close()

            finally:

                if self._cluster is not None:
                    self._cluster.close()

        self.actors = []
        self._client = None
        self._cluster = None
        self._joblib = None
        self._started = False
