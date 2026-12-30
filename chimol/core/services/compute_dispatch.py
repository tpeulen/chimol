"""Background compute for the viewer: the UI answers the mouse, work lands later.

The contract this module exists for
-----------------------------------
A drag that asks for compute must never make the **UI element** wait for it.
The marker under the cursor, the slider thumb, the pending value -- those
follow the mouse at frame rate, on the calling thread, immediately. The
expensive consequence (a marching-cubes contour, a surface rebuild) is
handed to :func:`dispatch` and lands when it lands, reported on the status
bar. "Snappy" is a property of the *quads*, not of the physics.

Shape
-----
One worker thread and a queue of jobs. A job is ``(key, fn, on_done)``:

* ``key`` names the work ("contour:obj3:1.0") so a new request **supersedes**
  a pending one for the same key -- the tenth tick of a drag does not queue
  behind nine stale contours, it *replaces* them. Only the newest matters;
  that is what makes polling cheap and queues short.
* ``fn()`` runs on the worker. Pure compute, no viewer state, no renderer:
  the GIL keeps dict reads safe, but nothing here should *write* shared
  state. The dominant job warms :class:`chimol.core.model.volume.VolumeGrid`'s
  per-level isosurface memo, which is exactly pure compute.
* ``on_done(result)`` runs on the **UI thread**, when the host's frame loop
  calls :func:`poll`. Applying a warmed cache is fast; the main thread never
  blocks on compute, only on apply.

Where there is no thread (the browser: Pyodide has no threads), the system
degrades to running ``fn`` synchronously at :func:`poll` time -- one job per
frame, newest first. The UI still answers first; the work still lands
behind it.

The status bar
--------------
Every job's start and finish are reported through :data:`set_status` -- a
callable the host installs (the chrome's status line). A job may pass its
own one-line ``note`` for the start message; the finish message carries the
elapsed time, and a later job's message replaces an earlier one's, so the
status line reads as one running commentary rather than a log.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import deque
from typing import Any, Callable

logger = logging.getLogger(__name__)

__all__ = [
    "dispatch",
    "poll",
    "pending",
    "set_status",
    "has_worker",
]

#: The status-line writer. Installed by the host (the chrome); a no-op until
#: then, so compute that starts before a UI exists still runs quietly.
def _default_status(_text: str) -> None:
    """Swallow status lines until a host installs a real one."""


set_status: Callable[[str], None] = _default_status

#: Whether the worker thread is available. False under Pyodide (no threads)
#: or if the thread cannot start; :func:`dispatch` then degrades to sync.
has_worker: bool = sys.platform != "emscripten"

_worker: threading.Thread | None = None
_lock = threading.Lock()
_wake = threading.Event()
#: Newest-last pending jobs, unique by key -- supersede is a replace.
_pending: deque[tuple[str, Callable[[], Any], Callable[[Any], None] | None]] = deque()
#: Finished jobs whose ``on_done`` awaits the UI thread.
_ready: list[tuple[Callable[[Any], None] | None, Any, str, float]] = []
_closing = False


def _note(text: str) -> None:
    try:
        set_status(text)
    except Exception:  # noqa: BLE001 - a status line is never worth a crash
        logger.debug("compute dispatch: status callback failed", exc_info=True)


def _ensure_worker() -> None:
    """Start the worker once; mark the system sync if it cannot start."""
    global _worker, has_worker
    if _worker is not None or not has_worker:
        return
    try:
        _worker = threading.Thread(
            target=_run_worker, name="chimol-compute", daemon=True
        )
        _worker.start()
    except Exception:  # noqa: BLE001 - a threadless environment
        has_worker = False
        logger.info("compute dispatch: no worker thread; degrading to sync")


def _run_worker() -> None:
    """Take the newest job, run it, repeat. Waits when idle."""
    while not _closing:
        _wake.wait(timeout=0.5)
        _wake.clear()
        while True:
            with _lock:
                job = _pending.popleft() if _pending else None
            if job is None:
                break
            key, fn, on_done = job
            started = time.perf_counter()
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                logger.debug("compute dispatch: job %s failed", key, exc_info=True)
                _note(f"compute failed: {exc}")
                continue
            elapsed = (time.perf_counter() - started) * 1000.0
            with _lock:
                _ready.append((on_done, result, key, elapsed))
            # The UI thread notices at its next poll; nothing to signal.


def dispatch(
    key: str,
    fn: Callable[[], Any],
    on_done: Callable[[Any], None] | None = None,
    note: str | None = None,
) -> None:
    """Hand compute to the worker; supersede anything pending for *key*.

    Parameters
    ----------
    key : str
        Names the work. A later dispatch with the same key replaces a pending
        one -- drags re-dispatch per tick and only the newest may land.
    fn : callable
        Pure compute for the worker thread. No viewer or renderer state.
    on_done : callable, optional
        ``fn``'s result, applied on the UI thread at the next :func:`poll`.
    note : str, optional
        The status line while the job runs; a default names the key.
    """
    global _pending
    _note(note or f"computing {key.split(':')[0]} ...")
    if not has_worker:
        # Sync mode (the browser): keep the newest, run one per frame.
        with _lock:
            _pending.clear()
            _pending.append((key, fn, on_done))
        return
    _ensure_worker()
    with _lock:
        _pending = deque(j for j in _pending if j[0] != key)
        _pending.append((key, fn, on_done))
    _wake.set()


def pending() -> int:
    """How many jobs await the worker -- for tests and for honesty in tests."""
    with _lock:
        return len(_pending)


def poll() -> float:
    """Run what is ready on the **UI thread**. Returns the last job's ms.

    Called once per frame by the renderer. In sync mode this is also where
    the one newest job actually runs, off the drag's critical path already
    having been served.
    """
    if not has_worker:
        with _lock:
            job = _pending.popleft() if _pending else None
        if job is not None:
            key, fn, on_done = job
            started = time.perf_counter()
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001
                logger.debug("compute dispatch: job %s failed", key, exc_info=True)
                _note(f"compute failed: {exc}")
                return 0.0
            elapsed = (time.perf_counter() - started) * 1000.0
            _note(f"{key.split(':')[0]} done in {elapsed:.0f} ms")
            if on_done is not None:
                try:
                    on_done(result)
                except Exception:  # noqa: BLE001
                    logger.debug("compute dispatch: apply failed", exc_info=True)
            return elapsed
        return 0.0

    with _lock:
        ready, _ready[:] = list(_ready), []
    last = 0.0
    for on_done, result, key, elapsed in ready:
        last = elapsed
        _note(f"{key.split(':')[0]} done in {elapsed:.0f} ms")
        if on_done is not None:
            try:
                on_done(result)
            except Exception:  # noqa: BLE001
                logger.debug("compute dispatch: apply failed", exc_info=True)
    return last
