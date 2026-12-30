"""Logging for chimol: one log file in every mode, a console when standalone.

The rule this module enforces
-----------------------------
chimol runs in two worlds and must log in both:

* **standalone** -- the toolkit-free host, the CLI, the browser page. Nothing
  else configures logging, so chimol owns the console output too;
* **embedded** -- as a plugin inside a host application (ChiSurf). The host
  has *already* configured the **root** logger: a session log file and a
  stream handler. chimol must not fight that -- no second console line per
  record, no handler churn every time a viewer is created.

Both are served by one shape:

* every chimol module logs through ``logging.getLogger(__name__)``, so all of
  its records live under the ``chimol`` hierarchy;
* :func:`configure_logging` puts chimol's **own** file handler on the
  ``chimol`` logger -- present in every mode, because "the viewer misbehaved
  yesterday, is there a log?" should always have the same answer -- and adds a
  console handler only when no host handler would already carry the record
  (``propagate`` stays on, so an embedded run's records also reach the host's
  session log for free: that is the whole of "connect to chisurf", and it
  needs no import of it);
* the host *may* call :func:`attach_handler` to route chimol's records
  somewhere of its own -- the same injection shape as
  :mod:`chimol.core.settings.dirs`, the dependency pointing one way only.

Where the log lives
-------------------
``<settings dir>/logs/chimol.log``, rotating at 1 MB with three kept behind
it -- the settings dir is ``~/.chimol`` standalone, ``~/.chisurf`` (injected)
inside the host, and the test suite's redirected directory under CI, so a
test run never writes into a developer's home (see :mod:`chimol.core.settings.dirs`
for that mechanism). ``CHIMOL_LOG_FILE`` overrides the location outright and
``CHIMOL_LOG_DISABLE`` turns the file off for environments with no filesystem
(the browser), where an in-memory Pyodide file would be a write that nobody
can ever read.
"""

from __future__ import annotations

import collections
import logging
import logging.handlers
import os
from pathlib import Path

__all__ = [
    "LOGGER",
    "LOG_FILE_NAME",
    "configure_logging",
    "log_path",
    "recent_lines",
    "attach_handler",
    "detach_handler",
    "console_handler",
]

#: The package logger every chimol module's ``getLogger(__name__)`` feeds.
LOGGER = logging.getLogger("chimol")

#: Name of the log file inside the settings directory's ``logs/`` corner.
LOG_FILE_NAME = "chimol.log"

#: How large one log file may grow before it is rotated away, and how many
#: rotated files are kept. A session that hits the cap has a bug worth more
#: than a bigger log; three files back is a day or two of "what happened".
_MAX_BYTES = 1_000_000
_BACKUPS = 3

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

#: The handlers :func:`configure_logging` installed, so a second call is a
#: no-op rather than a second copy of every line.
_FILE_HANDLER: logging.Handler | None = None
_CONSOLE_HANDLER: logging.Handler | None = None

#: How many recent records the in-memory buffer keeps. Enough to cover a
#: whole session's "what happened just before it went wrong"; small enough
#: that a browser page does not notice it. A handler rather than a read-back
#: of the file, because the file is rotated, may be disabled
#: (``CHIMOL_LOG_DISABLE``, the browser), and is not written until a record
#: is *emitted* -- while the buffer also catches what the viewer did about a
#: failure, which is the half a reader of the log actually wants.
_RING_CAPACITY = 1_000
_RING: "collections.deque[logging.LogRecord]" = collections.deque(
    maxlen=_RING_CAPACITY
)


class _RingBufferHandler(logging.Handler):
    """Keep the most recent records in memory, for the ``log`` command."""

    def emit(self, record: logging.LogRecord) -> None:
        _RING.append(record)


_RING_HANDLER = _RingBufferHandler()


def recent_lines(count: int = 200) -> list[str]:
    """The most recent log lines, oldest first, formatted as written.

    Parameters
    ----------
    count : int, optional
        How many lines. The tail of the buffer, so the *last* thing that
        happened is what a reader sees last.

    Returns
    -------
    list of str
    """
    formatter = logging.Formatter(_FORMAT, _DATE_FORMAT)
    tail = list(_RING)[-max(int(count), 0):] if count else list(_RING)
    return [formatter.format(record) for record in tail]


def _env_level() -> int | None:
    """The level ``CHIMOL_LOG_LEVEL`` names, or ``None`` when unset/invalid."""
    raw = os.environ.get("CHIMOL_LOG_LEVEL", "").strip().upper()
    if not raw:
        return None
    # INFO/DEBUG/... through the logging module's own table, so the accepted
    # vocabulary is Python's rather than an invention here.
    level = logging.getLevelName(raw)
    return level if isinstance(level, int) else None


def _file_disabled() -> bool:
    """Whether the log file is switched off by the environment."""
    return os.environ.get("CHIMOL_LOG_DISABLE", "").strip() not in ("", "0", "false", "no")


def configure_logging(
    level: int | None = None,
    *,
    console: bool | None = None,
    log_file: bool | None = None,
) -> None:
    """Give the ``chimol`` logger its handlers. Safe to call repeatedly.

    Parameters
    ----------
    level : int, optional
        The ``chimol`` hierarchy's level. ``CHIMOL_LOG_LEVEL`` overrides the
        argument; the default is ``INFO``, because a viewer that only speaks
        at WARNING has nothing to say about the ordinary things that went
        slightly wrong (a file that resolved late, a cache that was rebuilt).
    console : bool, optional
        Add a stderr handler. ``None`` decides: only when no handler on the
        root logger would already receive chimol's records -- an embedded run
        therefore gets chimol in the host's console and session log through
        propagation, not twice on the screen.
    log_file : bool, optional
        Write the rotating log file (the default, and the point of the
        module). Switched off by ``CHIMOL_LOG_DISABLE`` and by a settings
        directory that cannot be created -- a viewer that cannot log is a
        viewer; one that will not start for it is not.
    """
    global _FILE_HANDLER, _CONSOLE_HANDLER

    LOGGER.setLevel(_env_level() or (level if level is not None else logging.INFO))

    # The ring buffer first and whatever else happens to it: the ``log``
    # command reads it, and it must work even where no file can be written
    # and no console exists -- the browser being exactly that case.
    if _RING_HANDLER not in LOGGER.handlers:
        LOGGER.addHandler(_RING_HANDLER)

    if log_file is None:
        log_file = not _file_disabled()
    if log_file and _FILE_HANDLER is None:
        path = log_path()
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                handler = logging.handlers.RotatingFileHandler(
                    path, maxBytes=_MAX_BYTES, backupCount=_BACKUPS,
                    encoding="utf-8",
                )
                handler.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
                LOGGER.addHandler(handler)
                _FILE_HANDLER = handler
            except OSError:
                # A read-only settings directory, a full disk. The viewer must
                # still run; the console (if any) still speaks.
                pass

    if console is None:
        root = logging.getLogger()
        console = not any(
            isinstance(h, logging.Handler)
            and not (isinstance(h, logging.NullHandler))
            for h in root.handlers
        )
    if console and _CONSOLE_HANDLER is None:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
        LOGGER.addHandler(handler)
        _CONSOLE_HANDLER = handler

    LOGGER.debug("logging configured (file=%s)", log_path())


def log_path() -> Path | None:
    """Where the log file is, or ``None`` when it cannot be placed.

    ``CHIMOL_LOG_FILE`` wins outright -- the one way to point a bug report at
    a specific file. Otherwise the settings directory's ``logs/`` corner.
    """
    override = os.environ.get("CHIMOL_LOG_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    try:
        from .dirs import settings_dir

        return settings_dir(create=False) / "logs" / LOG_FILE_NAME
    except Exception:
        return None


def attach_handler(handler: logging.Handler) -> None:
    """Route chimol's records to a handler of the host's choosing.

    For a host that wants chimol in its own sink -- a GUI log panel, a network
    log -- without taking a dependency in the other direction. The host calls
    this; chimol never learns who it was.

    Parameters
    ----------
    handler : logging.Handler
        Already configured (level and formatter are the host's business).
    """
    LOGGER.addHandler(handler)


def detach_handler(handler: logging.Handler) -> None:
    """Undo :func:`attach_handler`, ignoring a handler that was never there."""
    try:
        LOGGER.removeHandler(handler)
    except Exception:
        pass


def console_handler() -> logging.Handler | None:
    """The stderr handler :func:`configure_logging` installed, if it did."""
    return _CONSOLE_HANDLER
