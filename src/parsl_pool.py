"""Parsl HighThroughputExecutor procesi koji drže PPO aktere.

Svaki akter ima svoj executor sa jednim worker procesom, pa okruženja
ostaju u istom procesu kroz iteracije. Parsl inače ne vezuje zadatak
za isti worker, a Box2D stanje ne sme da se izgubi.
"""

from __future__ import annotations

import os
import sys
import tempfile

import parsl
from parsl.app.app import python_app
from parsl.config import Config
from parsl.executors import HighThroughputExecutor

_ACTOR = None
_APPS: dict[str, tuple] = {}


def _prepare_parsl_path() -> None:
    bin_dir = os.path.dirname(sys.executable)
    current = os.environ.get("PATH", "")
    src = os.path.dirname(os.path.abspath(__file__))
    pythonpath = os.environ.get("PYTHONPATH", "")

    if bin_dir not in current.split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + current

    if src not in pythonpath.split(os.pathsep):
        os.environ["PYTHONPATH"] = src + os.pathsep + pythonpath


def _store_actor(args) -> int:
    global _ACTOR
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from ppo import BipedalRolloutActor
    _ACTOR = BipedalRolloutActor(*args)
    return os.getpid()


def _invoke(method: str, args):
    return getattr(_ACTOR, method)(*args)


def _actor_apps(label: str) -> tuple:
    cached = _APPS.get(label)

    if cached is not None:
        return cached

    store = python_app(_store_actor, executors=[label])
    invoke = python_app(_invoke, executors=[label])
    apps = (store, invoke)
    _APPS[label] = apps
    return apps


class ParslPool:
    def __init__(self) -> None:
        self.backend = "parsl"
        self._labels: list[str] = []
        self._added = 0
        self._started = False
        self._run_dir: str | None = None

    def start(self, n_workers: int) -> None:
        _prepare_parsl_path()
        n_workers = max(1, int(n_workers))
        self._run_dir = tempfile.mkdtemp(prefix="parsl_ppo_")
        self._labels = []
        executors = []

        for index in range(n_workers):
            label = f"ppo{index}"
            self._labels.append(label)

            executors.append(
                HighThroughputExecutor(
                    label=label,
                    max_workers_per_node=1,
                    cores_per_worker=1,
                    cpu_affinity="none",
                )
            )

        config = Config(executors=executors, strategy=None, run_dir=self._run_dir)
        parsl.load(config)
        self._started = True

    def add(self, cls, *args) -> None:
        del cls
        label = self._labels[self._added]
        store, _invoke_app = _actor_apps(label)
        store(args).result()
        self._added += 1

    def call(self, method: str, *args):
        futures = []

        for label in self._labels[: self._added]:
            _store, invoke = _actor_apps(label)
            futures.append(invoke(method, args))

        return [future.result() for future in futures]

    def close(self) -> None:

        if not self._started:
            return

        try:
            parsl.dfk().cleanup()
        finally:
            parsl.clear()
            self._labels = []
            self._added = 0
            self._started = False
            _APPS.clear()
