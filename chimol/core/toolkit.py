"""What ``Viewer`` needs from a toolkit, with no toolkit: signals, a timer, a base.

Why this exists
---------------
``Viewer`` is the viewer: the object store, the scene builder, the camera, the
selection, and the hundred-odd commands' entire idea of what a viewer *is*
(``commands/`` reaches sixty-seven of its methods). It is not a widget of any
GUI toolkit: a browser page cannot import one, and has to import the viewer.

What a viewer actually needs from a widget is small -- measured, not assumed:

* a **base class** with the handful of widget methods hosts call on it;
* **signals**, four of them, which the host connects to;
* a **timer**, for playback and for the settle-then-bake pass.

This module is all three, and the only implementation: every host -- the desktop
window on ``rendercanvas``, ChiSurf's emtk surface, the notebook, the browser
page -- builds the same viewer and hands it a renderer.

The three are deliberately minimal. ``_Signal`` connects and emits and does
nothing else: no queued connections, no threads, no argument checking. A canvas
frame is one thread.
"""
from __future__ import annotations

import weakref
from typing import Any, Callable

__all__ = [
    "HeadlessSignal",
    "HeadlessTimer",
    "HeadlessWidget",
    "Signal",
    "Timer",
    "WidgetBase",
    "make_timer",
]


class _BoundSignal:
    """One instance's end of a :class:`_Signal`."""

    __slots__ = ("_slots",)

    def __init__(self) -> None:
        self._slots: list[Callable[..., Any]] = []

    def connect(self, slot: Callable[..., Any]) -> None:
        """Register *slot* to be called on emit."""
        self._slots.append(slot)

    def disconnect(self, slot: Callable[..., Any] | None = None) -> None:
        """Remove *slot*, or every slot when none is given."""
        if slot is None:
            self._slots.clear()
        elif slot in self._slots:
            self._slots.remove(slot)

    def emit(self, *args: Any) -> None:
        """Call every connected slot.

        A slot that raises is not allowed to stop the others: a signal has
        several independent listeners by construction, and one broken panel
        must not silence the rest.
        """
        for slot in list(self._slots):
            try:
                slot(*args)
            except Exception:  # noqa: BLE001 - one listener's failure
                pass


class _Signal:
    """A class-level signal, bound per instance on first access.

    It has what the call sites use -- ``obj.thing.connect(...)`` and
    ``obj.thing.emit(...)`` -- and nothing else.
    """

    def __init__(self, *types: Any) -> None:
        self._types = types
        self._name = f"_signal_{id(self):x}"

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = f"_signal_{name}"

    def __get__(self, instance: Any, owner: type | None = None):
        if instance is None:
            return self
        bound = instance.__dict__.get(self._name)
        if bound is None:
            bound = _BoundSignal()
            instance.__dict__[self._name] = bound
        return bound


class _Widget:
    """What is left of a widget when there is no window system.

    Every method here is called by ``Viewer`` or by something it hands itself
    to. They answer rather than raise, because the alternative is a viewer that
    works until some path asks it whether it is visible.
    """

    def __init__(self, parent: Any = None) -> None:
        self._parent = parent
        self._layout = None
        #: Emitted when the viewer goes away. The viewer connects its own
        #: teardown to it: it registers a display-config listener and has to
        #: unregister.
        self.destroyed = _BoundSignal()

    # -- the handful of widget methods the viewer calls on itself ----------
    def update(self) -> None:
        """Request a repaint. There is no window, so there is nothing to do."""

    def repaint(self) -> None:
        """As :meth:`update`."""

    def window(self):
        """Return the top-level window -- itself, there being nothing above."""
        return self

    def parent(self):
        """Return the parent passed at construction."""
        return self._parent

    def isVisible(self) -> bool:  # noqa: N802
        """Whether the widget is on screen. It is not."""
        return False

    def setVisible(self, visible: bool) -> None:  # noqa: N802
        """Show or hide. Nothing to show."""

    def show(self) -> None:
        """Show the widget."""

    def hide(self) -> None:
        """Hide the widget."""

    def close(self) -> bool:
        """Close the widget."""
        return True

    def width(self) -> int:
        """Width in logical pixels: the canvas' when the viewer draws on one."""
        return self._canvas_size()[0]

    def height(self) -> int:
        """Height in logical pixels; see :meth:`width`."""
        return self._canvas_size()[1]

    def resize(self, width: int, height: int) -> None:
        """Resize the canvas the viewer draws on.

        A toolkit-free viewer has no window of its own: it *is* its renderer's
        canvas, so a resize is the canvas' (``CanvasView.resize``). A renderer
        that cannot resize (the scene-only sink) is left alone.
        """
        resize = getattr(getattr(self, "renderer", None), "resize", None)
        if callable(resize):
            resize(int(width), int(height))

    def _canvas_size(self) -> tuple[int, int]:
        """The renderer's ``(width, height)``, or ``(0, 0)`` without one."""
        renderer = getattr(self, "renderer", None)
        try:
            return int(renderer.width()), int(renderer.height())
        except Exception:  # noqa: BLE001 - no renderer, or one with no size
            return 0, 0

    def layout(self):
        """Return the layout, of which there is none."""
        return self._layout

    def setLayout(self, layout) -> None:  # noqa: N802
        """Set the layout."""
        self._layout = layout


def _fire_if_alive(timer_ref: weakref.ref, generation: int) -> None:
    """Deliver a queued tick to the timer *timer_ref* names, if it still exists.

    What the canvas loop holds for a pending tick. The loop cannot cancel a
    callback, and it holds what it is given until the delay runs out -- or,
    where nothing pumps the loop (a headless run, a test), forever. Given the
    bound ``_Timer._fire`` it kept the timer, the slot connected to it, and
    through that slot the renderer, its viewer and its window alive: every
    window a test suite had ever built, closed or not. A weak reference keeps
    nothing; a timer that is gone simply does not tick.
    """
    timer = timer_ref()
    if timer is not None:
        timer._fire(generation)


class _Timer:
    """A timer for a host with no toolkit, driven by the canvas' own loop.

    Playback and the settle-then-bake pass both want a clock.

    ``rendercanvas`` already owns an event loop with ``call_later``, and it is
    the loop the window is being pumped by, so a callback scheduled on it runs
    on the same thread as the drawing. Where even that is missing (a bare
    import, a browser driving its own frames from ``requestAnimationFrame``)
    it does nothing rather than raising.
    """

    def __init__(self, parent: Any = None) -> None:
        self._parent = parent
        self._interval = 0
        self._single_shot = False
        self._active = False
        self._generation = 0
        self.timeout = _BoundSignal()

    @staticmethod
    def _loop():
        """The canvas event loop, or ``None`` when there is not one."""
        try:
            from rendercanvas.asyncio import loop  # noqa: PLC0415

            return loop
        except Exception:  # noqa: BLE001 - no canvas loop here
            return None

    def _fire(self, generation: int) -> None:
        """Emit one tick, and reschedule unless single-shot or stopped.

        Parameters
        ----------
        generation : int
            Which ``start`` this callback belongs to. A stop or a restart bumps
            the counter, so a callback already queued on the loop is ignored
            rather than delivering a tick for a timer that was stopped -- the
            loop has no way to cancel one.
        """
        if not self._active or generation != self._generation:
            return
        if self._single_shot:
            self._active = False
        else:
            self._schedule(generation)
        self.timeout.emit()

    def _schedule(self, generation: int) -> None:
        """Queue the next tick on the canvas loop, if there is one."""
        loop = self._loop()
        if loop is None:
            return
        try:
            loop.call_later(max(self._interval, 0) / 1000.0, _fire_if_alive,
                            weakref.ref(self), generation)
        except Exception:  # noqa: BLE001 - a clock is not worth the frame
            pass

    def setSingleShot(self, single: bool) -> None:  # noqa: N802
        """Fire once rather than repeatedly."""
        self._single_shot = bool(single)

    def isSingleShot(self) -> bool:  # noqa: N802
        """Whether the timer fires once rather than repeatedly."""
        return bool(self._single_shot)

    def setInterval(self, msec: int) -> None:  # noqa: N802
        """Set the interval, in milliseconds."""
        self._interval = int(msec)

    def interval(self) -> int:
        """The interval, in milliseconds."""
        return int(self._interval)

    def start(self, msec: int | None = None) -> None:
        """Start the timer."""
        if msec is not None:
            self._interval = int(msec)
        self._generation += 1
        self._active = True
        self._schedule(self._generation)

    def stop(self) -> None:
        """Stop the timer."""
        self._active = False
        self._generation += 1

    def isActive(self) -> bool:  # noqa: N802
        """Whether the timer is running."""
        return bool(self._active)


#: The three, by name: what :class:`~chimol.core.viewer.Viewer` is built from.
HeadlessWidget = _Widget
HeadlessSignal = _Signal
HeadlessTimer = _Timer

#: The base class for the viewer, and the two helpers it needs. One spelling
#: for every host.
WidgetBase: Any = _Widget
Signal: Any = _Signal
Timer: Any = _Timer


def make_timer(owner: Any = None, parent: Any = None):
    """A timer from the clock *owner* uses.

    Parameters
    ----------
    owner : object, optional
        A viewer, or anything with a ``timer_class`` attribute; :data:`Timer`
        when it has none.
    parent : object, optional
        Passed to the timer's constructor.

    Returns
    -------
    object
        A :data:`HeadlessTimer`, or the owner's own timer class.
    """
    cls = getattr(owner, "timer_class", None) or Timer
    return cls(parent) if parent is not None else cls()
