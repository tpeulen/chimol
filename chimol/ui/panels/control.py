"""``ControlPanel``: any emtk control in a viewport window, on every host.

A control -- the hex viewer, a plot, a ported ImGui widget -- is shown in the
viewport, so it is part of the chrome's z-order, its persistence and its layout,
and ``memory foo, 1`` works on every host.

The chrome can hold any of them. This is the adapter: a
:class:`~chimol.ui.gui.GuiWindow` whose body draws the control and whose
press/drag/release/wheel/key callbacks forward to it, in the coordinates the
control was drawn in. Every ``emtk`` control agrees on those shapes (see the
package docstring: ``draw(p, x, y, w, h)``, ``press(px, py, x, y, w, h)``,
``drag``, ``release``, ``scroll``, ``key``), so nothing is special-cased here.

:class:`~chimol.ui.panels.editor.EditorPanel` is the same idea with a title row
and a Save button; this is the plain form for a control that needs neither.
"""
from __future__ import annotations

import logging
from typing import Optional

from ..gui import GuiWindow

logger = logging.getLogger(__name__)

__all__ = ["ControlPanel"]


class ControlPanel:
    """One emtk control, in one viewport window.

    Parameters
    ----------
    control : object
        Anything with ``draw(p, x, y, w, h)``. ``press``/``drag``/``release``/
        ``scroll``/``key`` are used when they are there and skipped when they
        are not -- a read-only control is a legitimate control.
    key : str
        The window key, so a second open raises the first rather than stacking
        another window on it.
    title : str
        The window's title bar.
    w, h : float
        Its size, in logical pixels.
    """

    def __init__(self, control, *, key: str, title: str = "",
                 w: float = 720.0, h: float = 420.0) -> None:
        self.control = control
        self.window_key = key
        self.title = title or key
        self.size = (float(w), float(h))
        self._body: tuple[float, float, float, float] | None = None
        self._gui = None

    def attach(self, gui) -> None:
        self._gui = gui

    def window(self, **kwargs) -> GuiWindow:
        width, height = self.size
        options = dict(key=self.window_key, title=self.title, x=90.0, y=90.0,
                       w=width, h=height, transient=False, resizable=True,
                       min_w=240.0, min_h=140.0)
        options.update(kwargs)
        return GuiWindow(body=self.draw, on_press=self.press, on_drag=self.drag,
                         on_release=self.release, on_wheel=self.wheel,
                         on_key=self, **options)

    # -- drawing ----------------------------------------------------------- #
    def draw(self, p, rect) -> None:
        self._body = (rect.x, rect.y, rect.w, rect.h)
        self.control.draw(p, *self._body)

    # -- input -------------------------------------------------------------- #
    def press(self, x: float, y: float, rect) -> bool:
        return self._forward("press", x, y)

    def drag(self, x: float, y: float, rect) -> bool:
        return self._forward("drag", x, y)

    def release(self) -> None:
        handler = getattr(self.control, "release", None)
        if callable(handler):
            handler()

    def wheel(self, x: float, y: float, steps: int, rect) -> bool:
        handler = getattr(self.control, "scroll", None)
        if not callable(handler):
            return False
        handler(3 * int(steps))
        return True

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        handler = getattr(self.control, "key", None)
        return bool(handler(key, text, modifiers)) if callable(handler) else False

    def _forward(self, name: str, x: float, y: float) -> bool:
        handler = getattr(self.control, name, None)
        if not callable(handler) or self._body is None:
            return False
        handler(x, y, *self._body)
        return True
