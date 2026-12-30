"""``camera``: stereo pairs and 360 panoramas for pictures.

``camera sbs|tb|anaglyph|mono[, separation=<A>][, convergence=<A>]`` sets the
mode ``png`` draws with; ``png ..., camera=360`` (or any mode) overrides it
for one picture. The window keeps drawing one eye: the modes are built from
ordinary renders composed afterwards (:mod:`chimol.render.stereo`).
"""
from __future__ import annotations

from chimol.i18n import tr

from ...core.settings import registry as settings
from ..base import BaseCmd
from ..registry import command

_MODES = ("mono", "sbs", "tb", "anaglyph", "360")


class CameraModesMixin(BaseCmd):
    """The camera modes a picture can be taken with."""

    @command("camera", pymol=False)
    def camera(self, mode: str = "", separation: str = "", convergence: str = "") -> None:
        """Choose how the window and ``png`` draw: ``camera sbs, separation=2``.

        ``camera mono|sbs|tb|anaglyph`` -- one view, a stereo pair side by
        side or top over bottom, or a red/cyan anaglyph; ``separation`` is the
        distance between the eyes and ``convergence`` the distance to the
        point both look at, in angstroms (0: a thirtieth of the convergence
        distance, and the centre of rotation). ``camera 360`` is for
        ``png ..., camera=360`` only. ``camera`` alone reports the mode.
        """
        name = str(mode).strip().lower()
        try:
            if str(separation).strip():
                settings.set_setting("stereo_separation", float(separation))
            if str(convergence).strip():
                settings.set_setting("stereo_convergence", float(convergence))
        except (ValueError, settings.SettingValueError) as exc:
            self._emit_error(tr("camera: {exc}").format(exc=exc))
            return
        if not name:
            self._emit_message(tr("camera: {mode}, separation {sep:g} A, convergence {conv:g} A").format(
                mode=settings.get_setting("stereo_mode"),
                sep=float(settings.get_setting("stereo_separation")),
                conv=float(settings.get_setting("stereo_convergence"))))
            return
        if name not in _MODES or name == "360":
            self._emit_error(tr("camera: mono, sbs, tb or anaglyph (360 is png ..., camera=360)"))
            return
        settings.set_setting("stereo_mode", name)
        # PRD-128 WP14: the window draws in the mode too; ask for a frame.
        viewer = getattr(getattr(self, "window", None), "viewer", None)
        renderer = getattr(viewer, "renderer", None)
        update = getattr(renderer, "update", None)
        if callable(update):
            update()
        self._emit_message(tr("camera: {mode}").format(mode=name))


__all__ = ["CameraModesMixin"]
