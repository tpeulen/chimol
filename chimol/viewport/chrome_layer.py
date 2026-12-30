"""The chrome as one router layer -- the canvas's ``_gui_grab`` becomes a capture slot.

The canvas used to hold the pointer with a bare boolean: ``_gui_grab`` was set
when the chrome took a press, read on every move to send the drag to the chrome
instead of the camera, and cleared on release -- and, when a release never came,
cleared by a heuristic at the top of the *next* press. That was one of the three
capture layers §6 names (canvas, window framework, widget), each with its own
release path, and the seam two earlier bugs lived in.

This is the middle layer done properly: :class:`ChromeLayer` is a
:class:`~emtk.router.Layer`, the canvas owns a
:class:`~emtk.router.Router` whose fallthrough is the camera, and the
grab is the router's one capture slot. What that buys, in the router rather
than in ad-hoc canvas code:

* the release **always** reaches whoever took the press, with a position, even
  when the pointer has left the chrome entirely;
* a press while something is held is a lost release, so the capture is torn
  down with a first-class ``cancel`` -- the chrome hears it and lets go;
* the camera is reached by *falling through*, so a gesture the chrome declines
  is the camera's without anyone having to remember to say so.

The chrome covers the whole canvas rather than the boxes it draws in: a modal
progress overlay swallows every press wherever it lands, and a press anywhere
takes focus off the command line. So the layer answers ``contains`` for the
whole surface and returns ``Pass`` for what it does not want.

Still ahead (the rest of §6 P0 4-8): the chrome's own windows as *separate*
layers in an :class:`~emtk.router.OverlayStack`, which is what collapses
the two hit orders -- the press ladder in ``ui/gui/input.py`` and the wheel
ladder in ``viewport/canvas.py`` -- into one z-order.
"""
from __future__ import annotations

from emtk.events import RIGHT_BUTTON
from emtk.router import Capture, Consumed, Event, Pass, Verdict

__all__ = ["ChromeLayer"]


class ChromeLayer:
    """The in-viewport chrome, as something the router can hold the pointer for.

    Parameters
    ----------
    canvas : CanvasRenderer
        The canvas whose ``_internal_gui`` this speaks for. Read late (through
        a property) because a canvas may gain or lose its chrome after
        construction -- the toolkit-free host builds one, the headless renderer
        never does.
    """

    #: There is one layer, so a press has nothing to raise it above.
    raise_on_press = False

    def __init__(self, canvas) -> None:
        self._canvas = canvas
        self._captured = False

    # -- what the router asks of a layer ----------------------------------- #

    @property
    def gui(self):
        """The chrome, or ``None`` on a canvas that has none."""
        return self._canvas._internal_gui

    @property
    def visible(self) -> bool:
        return self.gui is not None

    def bounds(self):
        """The whole canvas, in logical pixels -- or ``None`` without a chrome."""
        if self.gui is None:
            return None
        return (0.0, 0.0, float(self._canvas.width()), float(self._canvas.height()))

    def contains(self, x: float, y: float) -> bool:
        """Every point, whenever there is a chrome at all.

        Deliberately not ``gui.wants(x, y)``: the chrome takes presses it does
        not *draw* under (the modal progress scrim, the click that unfocuses
        the command line), and the ones it really does not want it declines
        one at a time by returning ``Pass``.
        """
        return self.gui is not None

    def event(self, ev: Event) -> Verdict:
        gui = self.gui
        if gui is None:
            return Pass
        handler = self._HANDLERS.get(ev.kind)
        return handler(self, gui, ev) if handler is not None else Pass

    # -- capture ------------------------------------------------------------ #

    @property
    def captured(self) -> bool:
        """Whether this layer is currently holding the pointer."""
        return self._captured

    def grab(self) -> None:
        """Take the pointer without a press of one's own.

        One caller: the context menu opens on a *release* (opening it on the
        press ate the right button's drag cell), and the menu that just
        appeared must own the pointer from there.
        """
        self._captured = True
        self._canvas.router.capturer = self

    def let_go(self) -> None:
        """Drop the pointer without telling the chrome -- the reset a test wants."""
        self._captured = False
        if self._canvas.router.capturer is self:
            self._canvas.router.capturer = None

    # -- the events themselves ---------------------------------------------- #

    def _on_press(self, gui, ev: Event) -> Verdict:
        if gui.mouse_press(
            ev.x,
            ev.y,
            right=ev.button == RIGHT_BUTTON,
            modifiers=ev.modifiers,
            double=ev.clicks > 1,
        ):
            self._captured = True
            self._canvas.update()
            return Capture(self)
        return Pass

    def _on_move(self, gui, ev: Event) -> Verdict:
        if not self._captured:
            # Not our gesture: the camera's. Hover is handled before dispatch,
            # by the canvas, because the chrome tracks it across the whole
            # surface rather than only where it would take a click.
            return Pass
        if gui.is_dragging() and gui.drag(ev.x, ev.y):
            self._canvas.update()
        return Consumed

    def _on_release(self, gui, ev: Event) -> Verdict:
        if not self._captured:
            return Pass
        self._captured = False
        gui.release()
        self._canvas.update()
        return Consumed

    def _on_cancel(self, gui, ev: Event) -> Verdict:
        """A press arrived while we still held the pointer: the release was lost."""
        if not self._captured:
            return Pass
        self._captured = False
        gui.release()
        return Consumed

    _HANDLERS = {
        "press": _on_press,
        "move": _on_move,
        "release": _on_release,
        "cancel": _on_cancel,
    }
