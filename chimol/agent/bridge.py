"""Let a program drive the window the user is looking at.

``agent on`` (at the prompt, or ``chimol -c "agent on"``) opens a socket on
127.0.0.1 and writes where it is -- port, a random token, the process id -- to
``agent.json`` in the settings directory. :class:`BridgeClient` (which
``chimol mcp`` uses) reads that file and sends the :mod:`.protocol` calls there,
so an agent's commands run in the user's viewer and show in its log. With no
window listening, ``chimol mcp`` runs a headless :class:`~.session.Session`
instead.

Wire format: one JSON object per line each way.
``{"id", "token", "method", "params"}`` in, ``{"id", "result"}`` or
``{"id", "error"}`` out. The token keeps other local users' processes out; the
socket never listens beyond loopback.

Threading: the socket is served on a worker thread, and the viewer is not
thread-safe, so each call is handed to the window's event loop
(``call_soon_threadsafe``) and the worker waits for it. A host with no such
loop runs calls under a lock on the worker thread -- correct for a headless
viewer, and documented as unsafe for a toolkit that owns the GUI thread.
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from .protocol import ProtocolError, handle

logger = logging.getLogger(__name__)

#: How long one call may take before the client gives up, in seconds.
CALL_TIMEOUT = 600.0


def discovery_path() -> Path:
    """Where a listening window says how to reach it."""
    from ..core.settings.dirs import settings_path

    return Path(settings_path("agent.json"))


def _pid_alive(pid: int) -> bool:
    try:
        if sys.platform == "win32":
            return _pid_alive_on_windows(int(pid))
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


def _pid_alive_on_windows(pid: int) -> bool:
    """Ask for the process: ``os.kill(pid, 0)`` sends Ctrl+C on Windows, where that is signal 0."""
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    synchronize, access_denied, still_running = 0x00100000, 5, 0x00000102
    handle = kernel.OpenProcess(synchronize, False, pid)
    if not handle:  # no such process, or one of someone else
        return ctypes.get_last_error() == access_denied
    try:
        return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == still_running
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:  # noqa: D401 - socketserver's name
        bridge: BridgeServer = self.server.bridge  # type: ignore[attr-defined]
        for raw in self.rfile:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                reply = {"id": None, "error": f"bad JSON: {exc}"}
            else:
                reply = bridge.answer(request)
            self.wfile.write((json.dumps(reply) + "\n").encode("utf-8"))
            self.wfile.flush()


class _Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


class BridgeServer:
    """Serve :mod:`.protocol` calls for one viewer over loopback.

    Parameters
    ----------
    session : chimol.agent.Session
        Usually :meth:`Session.attach` of the window's viewer.
    schedule : callable, optional
        ``schedule(fn)`` runs *fn* on the GUI thread soon. ``None`` runs calls
        on the socket thread, serialised.
    port : int, optional
        0 picks a free port.
    """

    def __init__(self, session, schedule: Callable[[Callable[[], None]], Any] | None = None,
                 port: int = 0) -> None:
        self.session = session
        self.schedule = schedule
        self.token = secrets.token_hex(16)
        self._lock = threading.Lock()
        self._server = _Server(("127.0.0.1", int(port)), _Handler)
        self._server.bridge = self  # type: ignore[attr-defined]
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    def start(self) -> "BridgeServer":
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="chimol-agent-bridge", daemon=True)
        self._thread.start()
        path = discovery_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"port": self.port, "token": self.token,
                                    "pid": os.getpid()}), encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        path = discovery_path()
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("token") == self.token:
                path.unlink()
        except (OSError, ValueError):
            pass

    def _call(self, method: str, params: dict) -> Any:
        return handle(self.session, method, params, bridged=True)

    def answer(self, request: dict) -> dict:
        """One request in, one reply out (called on a socket thread)."""
        rid = request.get("id")
        if not secrets.compare_digest(str(request.get("token", "")), self.token):
            return {"id": rid, "error": "bad token"}
        method, params = str(request.get("method", "")), request.get("params") or {}
        box: dict[str, Any] = {}
        done = threading.Event()

        def work() -> None:
            try:
                box["result"] = self._call(method, params)
            except ProtocolError as exc:
                box["error"] = str(exc)
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                logger.exception("agent call %s failed", method)
                box["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                done.set()

        if self.schedule is None:
            with self._lock:
                work()
        else:
            self.schedule(work)
            if not done.wait(CALL_TIMEOUT):
                return {"id": rid, "error": f"{method}: timed out after {CALL_TIMEOUT:.0f} s"}
        return {"id": rid, **box}


class BridgeClient:
    """Talk to a listening window. :meth:`find` returns ``None`` if there is none."""

    def __init__(self, port: int, token: str, pid: int | None = None) -> None:
        self.port, self.token, self.pid = int(port), str(token), pid
        self._sock: socket.socket | None = None
        self._file = None
        self._next = 0

    @classmethod
    def find(cls) -> "BridgeClient | None":
        """The window advertised in :func:`discovery_path`, if it answers."""
        try:
            info = json.loads(discovery_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if info.get("pid") and not _pid_alive(info["pid"]):
            return None
        client = cls(info.get("port", 0), info.get("token", ""), info.get("pid"))
        try:
            client.call("ping", timeout=5.0)
        except Exception:  # noqa: BLE001 - stale file, closed window
            client.close()
            return None
        return client

    def _connect(self, timeout: float) -> None:
        if self._sock is None:
            self._sock = socket.create_connection(("127.0.0.1", self.port), timeout=timeout)
            self._file = self._sock.makefile("rwb")
        self._sock.settimeout(timeout)

    def call(self, method: str, params: dict | None = None, *,
             timeout: float = CALL_TIMEOUT) -> Any:
        """Send one call; return its result or raise :class:`ProtocolError`."""
        self._connect(timeout)
        self._next += 1
        message = {"id": self._next, "token": self.token, "method": method,
                   "params": params or {}}
        assert self._file is not None
        self._file.write((json.dumps(message) + "\n").encode("utf-8"))
        self._file.flush()
        line = self._file.readline()
        if not line:
            self.close()
            raise ConnectionError("the chimol window closed the connection")
        reply = json.loads(line)
        if "error" in reply:
            raise ProtocolError(reply["error"])
        return reply.get("result")

    def close(self) -> None:
        for thing in (self._file, self._sock):
            try:
                if thing is not None:
                    thing.close()
            except OSError:
                pass
        self._sock = self._file = None


def schedule_for(viewer) -> Callable[[Callable[[], None]], Any] | None:
    """The GUI-thread scheduler a viewer's host offers, or ``None``.

    The desktop window's rendercanvas loop has ``call_soon_threadsafe``; a
    call scheduled there also gets a redraw, so the user sees the change. A
    window that shows the viewer inside itself draws it offscreen, where the
    loop never runs: such a host sets ``viewer.window_scheduler``.
    """
    hosted = getattr(viewer, "window_scheduler", None)
    if callable(hosted):
        return hosted
    renderer = getattr(viewer, "renderer", None)
    if getattr(renderer, "_backend_name", None) == "offscreen":
        return None
    loop = getattr(renderer, "_loop", None)
    soon = getattr(loop, "call_soon_threadsafe", None)
    if not callable(soon):
        return None

    def schedule(fn: Callable[[], None]) -> None:
        def run_and_redraw() -> None:
            fn()
            update = getattr(renderer, "update", None)
            if callable(update):
                try:
                    update()
                except Exception:  # noqa: BLE001
                    pass

        soon(run_and_redraw)

    return schedule
