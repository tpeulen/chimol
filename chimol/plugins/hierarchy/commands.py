"""``hierarchy_panel``: the object tree, opened through the panel registry."""
from __future__ import annotations

from ...ui.panels import PanelContext
from ...commands.registry import CommandGroup, command


def make_hierarchy_panel(ctx: PanelContext):
    """The panel, on the viewer it belongs to.

    Visibility is the viewer's, so the panel gets the viewer and not the
    window.
    """
    from .window import HierarchyWindow  # noqa: PLC0415

    return HierarchyWindow(ctx.viewer)   # attach(gui) is called by the registry


class HierarchyCommands(CommandGroup):
    """The hierarchy panel command."""

    @command("hierarchy_panel")
    def hierarchy_panel(self, action: str = "toggle") -> None:
        """Show, hide or toggle the hierarchy **inside the viewport**.

        The `HierarchyNode` tree, drawn by the chrome: expand/collapse and a
        switch per subtree.
        """

        self.cmd.panels.toggle(self.cmd, "hierarchy", action)


__all__ = ["HierarchyCommands", "make_hierarchy_panel"]
