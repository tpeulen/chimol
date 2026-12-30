"""The debug window: frame stats, memory, shader and cache inspection.

A plugin: it registers its panel factory and its commands through the same
:class:`~chimol.plugins.api.PluginAPI` a third-party plugin gets.
"""
from __future__ import annotations


class DbgPlugin:
    name = "dbg"

    def register(self, api) -> None:
        from .commands import DbgCommands, make_dbg_panel  # noqa: PLC0415

        api.add_panel("dbg", make_dbg_panel, title="dbg")
        api.add_group(DbgCommands)


plugin = DbgPlugin()

__all__ = ["DbgPlugin", "plugin"]
