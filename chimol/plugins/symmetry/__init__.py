"""Crystallographic symmetry: cells, operators, symmetry mates."""

from __future__ import annotations

from ..api import PluginAPI


class SymmetryPlugin:
    """``symexp``, ``get_symmetry``, ``set_symmetry`` -- the crystal, as a plugin."""

    name = "symmetry"

    def register(self, api: PluginAPI) -> None:
        from .commands import SymmetryCommands  # noqa: PLC0415 - numpy-heavy, imported on load

        api.add_group(SymmetryCommands)


plugin = SymmetryPlugin()

__all__ = ["SymmetryPlugin", "plugin"]
