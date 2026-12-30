"""chimol for programs: a session API, a JSON protocol, an MCP server, a bridge.

The viewer has always been drivable from code -- every menu entry and button is
a command line -- but only by something that could read the prompt's log. This
package is the front door for everything that cannot: a script that wants a
number back, a CI job that wants an exit code, and an agent that wants to see
what it did.

- :class:`Session` -- a real viewer with no window: the full command language,
  structured results (:class:`Result`), offscreen renders the window's own
  renderer draws, and a JSON snapshot of the scene (:meth:`Session.state`).
- :mod:`.protocol` -- the handful of methods (``run``, ``render``, ``state``,
  ``commands``, ``describe``) every transport below serves the same way.
- :mod:`.mcp` -- ``chimol mcp``: those methods as Model Context Protocol tools
  over stdio, so an agent can drive chimol; forwarded to a running window when
  one is listening, headless otherwise.
- :mod:`.bridge` -- ``agent on`` in a window: lets those calls reach the
  viewer the user is looking at.

Nothing here is imported by the engine; ``chimol.agent`` sits above it like a
host does.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .session import Result, Session

__all__ = ["Result", "Session"]


def __getattr__(name: str):
    if name in __all__:
        from . import session

        return getattr(session, name)
    raise AttributeError(name)
