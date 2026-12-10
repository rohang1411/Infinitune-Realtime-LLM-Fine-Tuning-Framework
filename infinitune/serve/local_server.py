"""Run an ASGI app (the serving API) on a loopback port in a background thread: used by the load-test study for the simulated engine and by tests."""

from __future__ import annotations

import socket
import threading
import time
from typing import Optional


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class BackgroundServer:
    def __init__(self, app, *, port: Optional[int] = None, startup_timeout: float = 20.0):
        import uvicorn
        self.port = port or free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning", lifespan="on",
                                                     timeout_keep_alive=30, backlog=4096))
        self._thread = threading.Thread(target=self._server.run, name="serving-api", daemon=True)
        self._timeout = startup_timeout

    def start(self) -> "BackgroundServer":
        self._thread.start()
        deadline = time.time() + self._timeout
        while not self._server.started:
            if not self._thread.is_alive() or time.time() > deadline:
                raise RuntimeError("the serving API did not start")
            time.sleep(0.02)
        return self

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)

    def __enter__(self) -> "BackgroundServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
