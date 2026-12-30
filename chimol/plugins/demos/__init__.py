"""The demos chimol ships, and the material they run on.

The ``.cml`` scripts beside this file are the demos themselves; :mod:`.catalog`
says which ones ship and where each finds its structure, and :mod:`.data`
generates the material for the ones that cannot open a file that already
exists.

Nothing about a demo needs a toolkit: the command language's ``demo`` loader,
the hosts and the debug window all read which demos exist from here.
"""
from __future__ import annotations

__all__: list[str] = []
