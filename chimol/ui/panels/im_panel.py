"""An emtk immediate-mode app as a chimol window.

chimol's panels are painted bodies with press/drag/release/wheel/key hooks
(:class:`~chimol.ui.gui._common.GuiWindow`). An :class:`emtk.app.ImApp` -- a
form drawn with :func:`emtk.view_form.draw_form`, tabs, plots, tables -- has
the same shape one level down: ``draw(painter, x, y, w, h)`` and
``on_pointer_* / on_wheel / on_key_press``. :class:`ImPanel` is the few lines
between them, so a plugin whose UI is an ``ImApp`` (the labelizer) is a chimol
window like any other, with the same code that draws it in a page::

    def make_panel(ctx):
        return ImPanel(MyApp(...), key="mine", title="Mine")

    api.add_panel("mine", make_panel, title="Mine")

The app draws into the window's body and fills it (its viewport is the body).
It hears the pointer while it is over the body, so its hover and its claim on
the next press are current, and it takes the keyboard after a press for as long
as one of its text fields has focus -- then the command line gets the keys back.
"""
from __future__ import annotations

from typing import Any

from ..gui._common import GuiWindow

__all__ = ["ImPanel"]

#: The button a chimol body press stands for (the chrome routes the left one).
LEFT = 0


class ImPanel:
    """*app* (an :class:`emtk.app.ImApp`) drawn in a chimol window.

    Parameters
    ----------
    app : emtk.app.ImApp
        What draws the body.
    key, title : str
        The window's identity and title.
    size : tuple, optional
        The window's first size, ``(w, h)``.
    """

    def __init__(self, app: Any, *, key: str, title: str, size: tuple = (440.0, 640.0)) -> None:
        self.app = app
        self.window_key = str(key)
        self.title = str(title)
        self.size = (float(size[0]), float(size[1]))
        self._gui = None
        self._pointer = (0.0, 0.0)
        self._inside = False
        #: A press just landed: the app learns whether it focused a text field
        #: only in its next frame, so the keyboard is claimed until then.
        self._claim = False

    # -- the window ------------------------------------------------------ #
    def attach(self, gui) -> None:
        self._gui = gui

    def window(self, **kwargs) -> GuiWindow:
        options = dict(key=self.window_key, title=self.title, x=40.0, y=90.0, w=self.size[0],
                       h=self.size[1], transient=False, resizable=True, min_w=280.0, min_h=240.0)
        options.update(kwargs)
        return GuiWindow(body=self.draw, on_press=self.press, on_drag=self.drag,
                         on_release=self.release, on_wheel=self.wheel, on_hover=self.hover,
                         on_double=self.double, on_key=self, **options)

    def draw(self, p, rect) -> None:
        self.app.draw(p, rect.x, rect.y, rect.w, rect.h)
        # After the frame that answered a press -- or once a field lets go
        # (Enter, Escape, a press elsewhere) -- the command line types again.
        self._claim = False
        if not self._typing():
            self._release_keyboard()

    def animating(self) -> bool:
        """Frames while the app asks for them (a running job, an animation)."""
        hook = getattr(self.app, "animating", None)
        return bool(hook()) if callable(hook) else False

    # -- the pointer ----------------------------------------------------- #
    def press(self, x: float, y: float, rect) -> bool:
        self._pointer = (x, y)
        self._claim = True
        self.app.on_pointer_press(x, y, LEFT, 0)
        return True

    def double(self, x: float, y: float, rect) -> bool:
        self._pointer = (x, y)
        self._claim = True
        self.app.on_pointer_press(x, y, LEFT, 0, True)
        return True

    def drag(self, x: float, y: float, rect) -> bool:
        self._pointer = (x, y)
        return bool(self.app.on_pointer_move(x, y, 1, 0)) or True

    def release(self) -> None:
        self.app.on_pointer_release(*self._pointer, LEFT, 0)

    def hover(self, x: float, y: float, rect) -> bool:
        inside = rect.x <= x < rect.x + rect.w and rect.y <= y < rect.y + rect.h
        if not inside and not getattr(self, "_inside", False):
            return False
        self._inside = inside
        self._pointer = (x, y)
        return bool(self.app.on_pointer_move(x, y, 0, 0))

    def wheel(self, x: float, y: float, steps: int, rect) -> bool:
        self.app.on_wheel(x, y, steps, 0)
        return True

    # -- the keyboard ---------------------------------------------------- #
    def _typing(self) -> bool:
        io = getattr(self.app, "io", None)
        return bool(getattr(io, "want_text_input", False) or getattr(io, "want_capture_keyboard", False))

    def _release_keyboard(self) -> None:
        """Give the keys back to the command line, if this panel holds them."""
        gui = self._gui
        if gui is None or getattr(gui, "focused_field", None) is not self:
            return
        focus = getattr(gui, "focus_field", None)
        if callable(focus):
            focus(None)

    def wants_keys(self) -> bool:
        """Whether a keystroke has somewhere to go: a text field of the app (or a fresh press)."""
        return self._claim or self._typing()

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        handled = bool(self.app.on_key_press(key, text, modifiers))
        self.app.on_key_release(key, text, modifiers)
        return handled
