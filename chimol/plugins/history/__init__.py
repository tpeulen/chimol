"""The history panel: what changed in the scene and what undo takes back.

A plugin: it registers its panel factory and its commands through the same
:class:`~chimol.plugins.api.PluginAPI` a third-party plugin gets.
"""
from __future__ import annotations


class HistoryPlugin:
    name = "history"

    def register(self, api) -> None:
        from .commands import HistoryCommands, make_history_panel  # noqa: PLC0415

        api.add_panel("history", make_history_panel, title="history")
        api.add_group(HistoryCommands)


plugin = HistoryPlugin()

__all__ = ["HistoryPlugin", "plugin"]
