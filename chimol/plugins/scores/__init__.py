"""The scores plugin: an integrative model's restraint scores, over frames.

Chimera's RMF Viewer showed these in its *Features* section -- a value per
feature at the current frame, a graph of the selected features across every
frame, and a dashed line you drag to move through the trajectory. This is the
same idea in the chrome, so it works on the desktop and in the browser.
"""
from __future__ import annotations

from chimol.i18n import mark


class ScoresPlugin:
    name = "scores"

    def register(self, api) -> None:
        from .commands import ScoresCommands  # noqa: PLC0415
        from .window import make_scores_panel  # noqa: PLC0415

        api.add_panel("scores", make_scores_panel, title="Scores")
        api.add_group(ScoresCommands)
        # Both doors are on the menu, and the RMF one names the format: someone
        # who has just opened an integrative model looks for "RMF", not for a
        # panel called Scores.
        api.add_menu(mark("Tools"), [
            (mark("RMF viewer"), "rmf"),
            (mark("Scores (per frame)…"), "scores"),
        ])


plugin = ScoresPlugin()

__all__ = ["ScoresPlugin", "plugin"]
