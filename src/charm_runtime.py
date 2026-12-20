"""Charm4Py procesi za PPO rollout.

PE 0 prima komande od treninga i prosleđuje ih grupi. Svaki chare
drži svoj shard BipedalWalker okruženja do kraja treninga.
"""

from __future__ import annotations

import os
import queue
import socket
import threading

from charm4py import Chare, Group, charm, coro, threaded

from charm_pool import recv_message, send_message
from ppo import BipedalRolloutActor

_COMMANDS: queue.Queue = queue.Queue()
_STOP = threading.Event()


def _receive_commands(sock: socket.socket) -> None:

    while not _STOP.is_set():
        try:
            message = recv_message(sock)
        except Exception as exc:
            _COMMANDS.put(("error", str(exc)))
            return

        _COMMANDS.put(message)

        if message and message[0] == "close":
            return



class RolloutChare(Chare):
    def __init__(self) -> None:
        self.actor = None

    def setup(self, args):
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        self.actor = BipedalRolloutActor(*args)
        return 1

    @threaded
    def collect_call(self, method: str, args):
        return getattr(self.actor, method)(*args)


def _wait_command():

    while True:

        if not _COMMANDS.empty():
            return _COMMANDS.get()

        charm.sleep(0.001)



@coro
def charm_main(args) -> None:
    del args
    port = int(os.environ["CHARM_PPO_PORT"])
    sock = socket.create_connection(("127.0.0.1", port))
    reader = threading.Thread(target=_receive_commands, args=(sock,), daemon=True)
    reader.start()
    group = Group(RolloutChare)
    send_message(sock, "ready")

    while True:
        message = _wait_command()
        kind = message[0]

        if kind == "error":
            send_message(sock, ("error", message[1]))
            break

        if kind == "add":
            _kind, index, actor_args = message

            group[index].setup(actor_args, ret=True).get()

            send_message(sock, "ok")
            continue

        if kind == "call":
            _kind, method, call_args = message
            futures = []

            for index in range(charm.numPes()):
                futures.append(group[index].collect_call(method, call_args, ret=True))

            results = [future.get() for future in futures]
            send_message(sock, ("ok", results))
            continue

        if kind == "close":
            send_message(sock, "closed")
            break


    _STOP.set()
    sock.close()
    charm.exit()


charm.start(charm_main)
