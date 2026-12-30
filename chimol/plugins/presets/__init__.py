"""PyMOL's `preset` and the `util.*` colour recipes.

Recipes, not machinery: every one of them is a handful of `show`, `hide`
and `color` calls in a particular order. That is the definition of a thing
that should be a plugin -- somebody's taste, packaged, replaceable without
touching the viewer.
"""

from __future__ import annotations

from ..api import PluginAPI


class PresetsPlugin:
    """PyMOL's `preset` and the `util.*` colour recipes."""

    name = "presets"

    def register(self, api: PluginAPI) -> None:
        from .commands import PresetCommands  # noqa: PLC0415
        from .menu import preset_menu  # noqa: PLC0415

        api.add_group(PresetCommands)
        # The `{"generate": "presets"}` row in `ui/data/menus.json` asks for
        # this section; the core menu builder no longer knows how to make it.
        api.add_menu_generator("presets", preset_menu)


plugin = PresetsPlugin()

__all__ = ["PresetsPlugin", "plugin"]
