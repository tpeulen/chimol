"""Viewer: the info methods (a mixin; see viewer.py)."""
from __future__ import annotations

from chimol.i18n import tr

from ..colors import as_rgba
from ._common import (  # noqa: F401
    _DISPLAY_CONFIG,
)
from ._surface import Base


class InfoMixin(Base):
    @staticmethod
    def _info_rgba(value) -> tuple | None:
        """Return a chrome ``(r, g, b, a)`` 0-255 colour for a config value.

        Accepts the config's float 0-1 RGBA -- what the ``color`` setting kind
        stores -- as well as 0-255 integers, because a hand-edited
        ``chimol_display.json`` carries whichever the person writing it reached
        for, and the name of a colour. Anything else is ``None`` rather than a
        viewer that fails over a colour.
        """
        if isinstance(value, str):
            value = as_rgba(value)
        try:
            parts = [float(c) for c in value]
        except Exception:
            parts = []
        if len(parts) == 3:
            parts.append(1.0)
        if len(parts) != 4:
            return None
        # 0-1 floats and 0-255 integers are told apart by the only thing that
        # separates them: a component above 1 cannot be a fraction.
        if any(c > 1.0 for c in parts):
            parts = [c / 255.0 for c in parts]
        return tuple(int(round(max(0.0, min(1.0, c)) * 255)) for c in parts)
    def info_overlay_colors(self) -> dict:
        """The colours the user set for the system-info panel, for the chrome that draws it.

        Returns
        -------
        dict
            ``background``, ``text`` and ``border``, each only when the display
            config has a colour for it. The chrome takes the others from its theme.
        """
        cfg = _DISPLAY_CONFIG.get("info_overlay", {}) or {}
        colours = {
            "background": self._info_rgba(cfg.get("backdrop_color")),
            "text": self._info_rgba(cfg.get("text_color")),
            "border": self._info_rgba(cfg.get("border_color")),
        }
        if not bool(cfg.get("backdrop", True)):
            colours["background"] = (0, 0, 0, 0)
        return {name: colour for name, colour in colours.items() if colour is not None}
    def set_system_info_visible(self, visible: bool) -> None:
        """Show or hide the system-info panel."""
        self._info_visible = bool(visible)
        self._request_chrome_redraw()
    def set_system_info_text(self, text: str) -> None:
        """Replace what the system-info panel says."""
        self._info_text = str(text)
        self._request_chrome_redraw()
    def _request_chrome_redraw(self) -> None:
        """Repaint the viewport without rebuilding the scene."""
        renderer = self.renderer
        update = getattr(renderer, "update", None)
        if callable(update):
            try:
                update()
            except Exception:
                pass
    def request_chrome_redraw(self) -> None:
        """Repaint the chrome without rebuilding the scene."""
        self._request_chrome_redraw()
    @property
    def info_visible(self) -> bool:
        """Whether the system-info panel is shown."""
        return bool(getattr(self, "_info_visible", False))
    def report_status(self, text: str) -> None:
        """Show *text* in the host's status bar, if it is listening."""
        try:
            self.statusMessage.emit(str(text))
        except Exception:
            pass
    def _show_disabled_label(self, reason: str | None = None) -> None:
        """Report that the renderer is unavailable, by whatever means exist.

        The message is kept on ``_disabled_reason``: it is the only account of
        *why* there is no picture, and every host reads it from there (the
        desktop window prints it, the emtk surface draws it).
        """
        message = tr("Chimol viewer is disabled.\nEnable GPU support to use this tool.")
        if reason:
            message = f"{message}\n\n{reason}"
        self._disabled_reason = message
    def on_renderer_error(self, message: str) -> None:
        self.renderer = None
        self._show_disabled_label(message)

        try:
            self.update_view()
        except Exception:
            pass
