"""The script editor and the memory report.

Two developer-facing commands. `editor` opens a text editor in the
viewport, `memory` reports what the process is holding; neither is part of
looking at a molecule.
"""

from __future__ import annotations

from ..api import PluginAPI


class InspectPlugin:
    """The script editor and the memory report."""

    name = "inspect"

    def register(self, api: PluginAPI) -> None:
        from .commands import InspectCommands  # noqa: PLC0415

        api.add_group(InspectCommands)


plugin = InspectPlugin()

__all__ = ["InspectPlugin", "plugin"]
