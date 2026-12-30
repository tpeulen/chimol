"""Writing what is on screen to a file: `png`, `ray`, `save`.

A viewer that cannot export is still a viewer -- it is the *output* half,
and it is where the toolkit-specific pieces live (a framebuffer grab, a
mesh writer). Keeping it out of the core is also what keeps the core from
importing an image library to start up.
"""

from __future__ import annotations

from ..api import PluginAPI


class ExportingPlugin:
    """Writing what is on screen to a file: `png`, `ray`, `save`."""

    name = "exporting"

    def register(self, api: PluginAPI) -> None:
        from .commands import ExportCommands  # noqa: PLC0415

        api.add_group(ExportCommands)


plugin = ExportingPlugin()

__all__ = ["ExportingPlugin", "plugin"]
