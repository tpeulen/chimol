"""``scores`` and ``rmf``: the doors to what an integrative model carries.

One command per panel is the pattern every panel plugin here follows
(``density_panel``, ``hierarchy_panel``, ``history_panel``). ``rmf`` is the
second door: Chimera opens **one** RMF Viewer with a hierarchy, the features
and the playback controls together, and someone who has just loaded an RMF
looks for that -- not for two panels they have to know the names of.
"""
from __future__ import annotations

from chimol.i18n import tr

from ...commands.registry import CommandGroup, command

__all__ = ["ScoresCommands"]


class ScoresCommands(CommandGroup):
    @command("scores", aliases=("features", "scores_panel"))
    def scores(self, action: str = "") -> None:
        """Show the per-frame scores an integrative model records.

        A model fitted by IMP writes its restraint scores into the RMF file,
        one value per frame. Chimera's RMF Viewer plots them and lets you drag
        a line across the graph to move through the trajectory; this is that,
        drawn in the viewport.

        Parameters
        ----------
        action : str, optional
            ``off`` closes the panel; ``list`` prints the series names instead
            of opening anything. Otherwise the panel is toggled.
        """
        wanted = str(action).strip().lower()
        if wanted == "list":
            self._list_series()
            return
        self.cmd.panels.toggle(self.cmd, "scores", action)

    @command("rmf", aliases=("rmf_viewer",))
    def rmf(self, action: str = "") -> None:
        """Open the RMF controls: the hierarchy, and the per-frame scores.

        Chimera's RMF Viewer is one dialog with three sections -- Hierarchy,
        Features and the playback controls. chimol draws the three separately
        (the hierarchy panel, the scores panel and the chrome's own transport
        row), which is right for a viewport that also has to work with a
        molecule and a map on screen -- but it left nothing to *ask for* when
        an RMF is what you opened. This is that: one command, both panels, and
        a line saying what the file offers.

        Parameters
        ----------
        action : str, optional
            ``off`` closes both panels again.
        """
        from .window import _series_of  # noqa: PLC0415

        wanted = str(action).strip().lower()
        for key in ("hierarchy", "scores"):
            if key in self.cmd.panels.specs:
                self.cmd.panels.toggle(self.cmd, key, "off" if wanted in ("off", "hide") else "on")
        if wanted in ("off", "hide"):
            return
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        series = _series_of(viewer)
        resolutions = []
        try:
            resolutions = list(viewer.available_resolutions() or [])
        except Exception:  # noqa: BLE001 - a viewer without the door says nothing
            pass
        parts = [f"{len(series)} series"]
        if resolutions:
            parts.append(
                "resolutions " + ", ".join(f"{v:g}" for v in resolutions)
                + " (`resolution <value>`)"
            )
        self._emit_message(tr("rmf: ") + "; ".join(parts))

    def _list_series(self) -> None:
        from .window import _current_frame, _series_of  # noqa: PLC0415

        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        series = _series_of(viewer)
        if not series:
            self._emit_message(tr("scores: this object records no per-frame scores"))
            return
        frame = _current_frame(viewer)
        width = max(len(name) for name in series)
        for name in sorted(series):
            values = series[name]
            value = values[frame] if 0 <= frame < len(values) else float("nan")
            self._emit_message(
                tr("  {name}  {value:.6g}  ({count} frames)").format(
                    name=name.ljust(width), value=value, count=values.size)
            )
