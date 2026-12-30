"""Hydrogen-bond networks and steric clashes.

Two questions about a structure as it stands, and neither is what a viewer
*is*: a viewer that cannot find a water wire is still a viewer. The finders
themselves stay in `analysis/` -- `hbonds`, `hbond_networks`, `clashes` --
because they answer to anyone who asks, including the mutagenesis wizard's
bump check. This is the command half.
"""

from __future__ import annotations

from ..api import PluginAPI


class InteractionsPlugin:
    """Hydrogen-bond networks and steric clashes."""

    name = "interactions"

    def register(self, api: PluginAPI) -> None:
        from .commands import InteractionCommands  # noqa: PLC0415

        api.add_group(InteractionCommands)


plugin = InteractionsPlugin()

__all__ = ["InteractionsPlugin", "plugin"]
