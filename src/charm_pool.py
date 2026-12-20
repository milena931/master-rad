"""Charm4Py grupa chare-ova koji drže PPO aktere.

Trening ostaje u ovom procesu. Charm runtime se pokreće posebno, jer
charm.start preuzima proces. Svaki PE drži jedan shard okruženja.
"""

from __future__ import annotations

import os
import pickle
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

_AUTH_TIMEOUT = 60.0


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
            raise ConnectionError("Charm veza je prekinuta")

        chunks.append(chunk)
        remaining -= len(chunk)

    return b"".join(chunks)


def recv_message(sock: socket.socket):
    header = recv_exact(sock, 8)
    size = struct.unpack("!Q", header)[0]
    return pickle.loads(recv_exact(sock, size))


def _charmrun_path() -> str:
    candidate = Path(sys.executable).parent / "charmrun"

    if candidate.exists():
        return str(candidate)

    raise FileNotFoundError("charmrun nije pored interpretera")


def _charm_runtime_path() -> str:
    return str(Path(__file__).resolve().parent / "charm_runtime.py")


class CharmPool:
    def __init__(self) -> None:
        self.backend = "charm"
        self._server: socket.socket | None = None
        self._conn: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._added = 0
        self._started = False

    def start(self, n_workers: int) -> None:
        n_workers = max(1, int(n_workers))
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(1)
        self._server.settimeout(1.0)
        port = self._server.getsockname()[1]
        env = os.environ.copy()
        src = str(Path(__file__).resolve().parent)
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        env["CHARM_PPO_PORT"] = str(port)
        command = [
            _charmrun_path(),
            f"+p{n_workers}",
            sys.executable,
            _charm_runtime_path(),
            "++quiet",
        ]
        self._proc = subprocess.Popen(
            command,
            env=env,
            cwd=str(Path(__file__).resolve().parent.parent),
            start_new_session=True,
        )
        self._conn = self._accept_runtime()
        ready = recv_message(self._conn)

        if ready != "ready":
            raise RuntimeError(f"Charm runtime nije spreman: {ready}")

        self._started = True

    def _accept_runtime(self) -> socket.socket:
        deadline = time.time() + _AUTH_TIMEOUT

        while time.time() < deadline:

            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"Charm runtime je stao sa kodom {self._proc.returncode}")

            try:
                conn, _addr = self._server.accept()
                conn.settimeout(None)
                return conn
            except socket.timeout:
                continue

        raise TimeoutError("Charm runtime se nije povezao")

    def add(self, cls, *args) -> None:
        del cls
        send_message(self._conn, ("add", self._added, args))
        reply = recv_message(self._conn)

        if reply != "ok":
            raise RuntimeError(f"Charm add nije uspeo: {reply}")

        self._added += 1

    def call(self, method: str, *args):
        send_message(self._conn, ("call", method, args))
        reply = recv_message(self._conn)

        if not isinstance(reply, tuple) or reply[0] != "ok":
            raise RuntimeError(f"Charm poziv nije uspeo: {reply}")

        return reply[1]

    def close(self) -> None:

        if not self._started and self._proc is None:
            return

        if self._conn is not None:
            try:
                send_message(self._conn, ("close",))
                recv_message(self._conn)
            except Exception:
                pass

            self._conn.close()
            self._conn = None

        if self._proc is not None:
            pgid = self._proc.pid

            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass

            deadline = time.time() + 5.0

            while time.time() < deadline:

                try:
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    break

                time.sleep(0.1)
            else:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)

            self._proc = None

        if self._server is not None:
            self._server.close()
            self._server = None

        self._added = 0
        self._started = False
