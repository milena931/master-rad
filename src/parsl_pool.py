"""Parsl HighThroughputExecutor sa dugotrajnim PPO aktorima.

Jedan executor drzi N worker procesa. Svaki worker ostaje u petlji i
prima komande preko lokalnog soketa, pa Box2D stanje ostaje na istom procesu.
"""

from __future__ import annotations

import os
import pickle
import socket
import struct
import sys
import tempfile
import time

import parsl
from parsl.app.app import python_app
from parsl.config import Config
from parsl.executors import HighThroughputExecutor

_LOOPS: list = []
_ACCEPT_TIMEOUT = 60.0


def send_message(sock: socket.socket, payload) -> None:
    blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(blob)))
    sock.sendall(blob)


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size

    while remaining > 0:
        chunk = sock.recv(remaining)

        if not chunk:
            raise ConnectionError("Parsl veza je prekinuta")

        chunks.append(chunk)
        remaining -= len(chunk)

    return b"".join(chunks)


def recv_message(sock: socket.socket):
    header = recv_exact(sock, 8)
    size = struct.unpack("!Q", header)[0]
    return pickle.loads(recv_exact(sock, size))


def _prepare_parsl_path() -> None:
    bin_dir = os.path.dirname(sys.executable)
    current = os.environ.get("PATH", "")
    src = os.path.dirname(os.path.abspath(__file__))
    pythonpath = os.environ.get("PYTHONPATH", "")

    if bin_dir not in current.split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + current

    if src not in pythonpath.split(os.pathsep):
        os.environ["PYTHONPATH"] = src + os.pathsep + pythonpath


def _actor_loop(host: str, port: int, index: int, cls) -> int:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sock = socket.create_connection((host, port))
    send_message(sock, ("ready", index))
    actor = None

    while True:
        message = recv_message(sock)
        kind = message[0]

        if kind == "stop":
            send_message(sock, "stopped")
            sock.close()
            return 0

        if kind == "init":
            actor = cls(*message[1])
            send_message(sock, "ok")
            continue

        if kind == "call":
            send_message(sock, getattr(actor, message[1])(*message[2]))
            continue

        send_message(sock, ("error", kind))
        sock.close()
        return 1


class ParslPool:
    def __init__(self) -> None:
        self.backend = "parsl"
        self._server: socket.socket | None = None
        self._conns: list[socket.socket | None] = []
        self._started = False
        self._run_dir: str | None = None
        self._loop_app = None
        self._added = 0
        self._actor_cls = None
        self._n_workers = 0
        self._port = 0

    def start(self, n_workers: int) -> None:
        _prepare_parsl_path()
        n_workers = max(1, int(n_workers))
        self._n_workers = n_workers
        self._run_dir = tempfile.mkdtemp(prefix="parsl_ppo_")
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(n_workers)
        self._server.settimeout(1.0)
        self._port = self._server.getsockname()[1]
        executor = HighThroughputExecutor(
            label="ppo",
            max_workers_per_node=n_workers,
            cores_per_worker=1,
            cpu_affinity="none",
        )
        config = Config(
            executors=[executor],
            strategy=None,
            run_dir=self._run_dir,
        )
        parsl.load(config)
        self._loop_app = python_app(_actor_loop, executors=["ppo"])
        self._conns = [None] * n_workers
        _LOOPS.clear()
        self._started = True

    def _launch_loops(self, cls) -> None:
        self._actor_cls = cls

        for index in range(self._n_workers):
            _LOOPS.append(self._loop_app("127.0.0.1", self._port, index, cls))

        self._accept_workers(self._n_workers)

    def _accept_workers(self, n_workers: int) -> None:
        deadline = time.time() + _ACCEPT_TIMEOUT
        seen = 0

        while seen < n_workers:

            if time.time() > deadline:
                raise TimeoutError("Parsl workeri se nisu povezali")

            try:
                conn, _addr = self._server.accept()
            except socket.timeout:
                continue

            conn.settimeout(None)
            ready = recv_message(conn)

            if not isinstance(ready, tuple) or ready[0] != "ready":
                raise RuntimeError(f"Parsl worker nije spreman: {ready}")

            index = int(ready[1])
            self._conns[index] = conn
            seen += 1

    def add(self, cls, *args) -> None:

        if not _LOOPS:
            self._launch_loops(cls)

        index = self._added
        send_message(self._conns[index], ("init", args))
        reply = recv_message(self._conns[index])

        if reply != "ok":
            raise RuntimeError(f"Parsl init nije uspeo: {reply}")

        self._added += 1

    def call(self, method: str, *args):

        for conn in self._conns:
            send_message(conn, ("call", method, args))

        return [recv_message(conn) for conn in self._conns]

    def close(self) -> None:

        if not self._started and self._server is None:
            return

        try:

            for conn in self._conns:

                if conn is None:
                    continue

                try:
                    send_message(conn, ("stop",))
                    recv_message(conn)
                except Exception:
                    pass

                conn.close()

            for future in _LOOPS:
                future.result()

            parsl.dfk().cleanup()
        finally:
            parsl.clear()
            self._conns = []
            self._started = False
            self._added = 0
            _LOOPS.clear()

            if self._server is not None:
                self._server.close()
                self._server = None
