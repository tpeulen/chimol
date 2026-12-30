"""The hierarchy panel: an object's tree, with visibility and selection per node.

A plugin: it registers its panel factory and its commands through the same
:class:`~chimol.plugins.api.PluginAPI` a third-party plugin gets.
"""
from __future__ import annotations


class HierarchyPlugin:
    name = "hierarchy"

    def register(self, api) -> None:
        from .commands import HierarchyCommands, make_hierarchy_panel  # noqa: PLC0415

        api.add_panel("hierarchy", make_hierarchy_panel, title="hierarchy")
        api.add_group(HierarchyCommands)


plugin = HierarchyPlugin()

__all__ = ["HierarchyPlugin", "plugin"]
