"""The command language runtime: the registry, the parser, dispatch, completion, and the built-in command groups.

``Cmd`` is the class. There is **no** module-level command object: every host
creates its own (``host.cmd``/``window.cmd``) bound to its viewer, and a
script or test does ``Cmd(window)``. An import-time singleton was a second
command object nobody could see and an import cycle waiting to happen.
"""
from __future__ import annotations

from .command import Cmd, DEFAULT_GROUPS, compose

__all__ = ["Cmd", "DEFAULT_GROUPS", "compose"]
