"""``history_panel``: the action list, opened through the panel registry."""
from __future__ import annotations

from ...ui.panels import PanelContext
from ...commands.registry import CommandGroup, command


def make_history_panel(ctx: PanelContext):
    from .window import HistoryWindow  # noqa: PLC0415

    return HistoryWindow(ctx.viewer)


class HistoryCommands(CommandGroup):
    """The history panel command."""

    @command("history_panel", aliases=("history",))
    def history_panel(self, action: str = "toggle") -> None:
        """Show, hide or toggle the action list.

        What has happened to the scene, newest last, with what ``undo`` would
        take back next spelled out at the foot. An undo stack you cannot see is
        one you have to keep in your head.

        Parameters
        ----------
        action : str, optional
            ``toggle`` (the default), ``on``/``show``, or ``off``/``hide``.
        """
        from .window import HistoryWindow  # noqa: PLC0415

        self.cmd.panels.toggle(self.cmd, HistoryWindow.KEY, action)


__all__ = ["HistoryCommands", "make_history_panel"]
