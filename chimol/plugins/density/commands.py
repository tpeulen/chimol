"""``density_panel``: the density controls, opened through the panel registry."""
from __future__ import annotations

from ...ui.panels import PanelContext
from ...commands.registry import CommandGroup, command


def make_density_panel(ctx: PanelContext):
    """Build the density window for *ctx*'s viewer.

    ``VolumeViewModel`` is the state and logic of the map panel and takes the
    viewer, so every host gets the same density controls. The window holds the
    model, which keeps it alive.
    """
    from .model import VolumeViewModel  # noqa: PLC0415
    from .window import DensityWindow  # noqa: PLC0415

    return DensityWindow(
        VolumeViewModel(ctx.viewer),
        # The panel's "my drawing changed" signal, wired to the chrome
        # revision: a dragged slider thumb or a walked marker repaints the
        # frame it belongs to rather than waiting for hover to change the
        # fingerprint -- the frozen-panel failure the revision exists for.
        on_change=ctx.gui.invalidate_chrome,
    )


class DensityCommands(CommandGroup):
    """The density panel command."""

    @command("density_panel")
    def density_panel(self, action: str = "toggle") -> None:
        """Show, hide or toggle the density controls **inside the viewport**.

        The contour levels and the display mode, in a window drawn by the
        renderer, so the same panel serves the desktop app and the browser. See
        `plugins/density/window.py` for why a drag does not re-contour the
        whole map on every mouse move.

        Parameters
        ----------
        action : str, optional
            ``toggle`` (the default), ``on``/``show``, or ``off``/``hide``.
        """

        self.cmd.panels.toggle(self.cmd, "density", action)

    @command("volume_views")
    def volume_views(self, action: str = "toggle") -> None:
        """Show Vaa3D's triview: three linked orthoslices.

        Each pane is the volume's own data through the same transfer
        function the 3-D view uses; a click in a pane moves the other two
        planes, the wheel steps the pane's own axis.
        """
        self.cmd.panels.toggle(self.cmd, "volume_views", action)


__all__ = ["DensityCommands", "make_density_panel"]
