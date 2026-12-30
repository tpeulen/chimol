"""chimol's viewport on a plain ``rendercanvas`` surface -- the desktop host.

What this is
------------
:class:`CanvasView` is the desktop host for
:class:`~chimol.viewport.canvas.CanvasRenderer`. It owns a ``rendercanvas``
window, and :class:`emtk.native.CanvasEvents` translates that canvas'
events -- the jupyter-rfb/DOM vocabulary a browser also speaks -- into the
engine's own ``on_pointer_press`` and friends: the same translation every emtk
desktop host runs, so key repeat, layout-aware text and file drops are emtk's
and not a second copy here.

It draws through the ``_draw`` every host shares: the only things this class
adds are a canvas and the two size accessors that differ between owning a
window and being one.

Choosing a backend
------------------
Explicitly, and **never** through ``rendercanvas.auto``: that helper takes
whatever GUI toolkit it finds installed. :func:`canvas_module` therefore names
the backend it wants: an OS window when one is available, and the offscreen
canvas otherwise.

The offscreen canvas is not a degraded mode for the purposes of this file: it
renders every frame the window would, which is what makes this host testable on
a build machine with no display.
"""
from __future__ import annotations

import logging

from emtk.events import NO_MODIFIER
from emtk.keys import key_from_dom
from emtk.native import (
    DEFAULT_MAX_FPS,
    CanvasEvents,
    canvas_module as _emtk_canvas_module,
    open_canvas,
)
from ...viewport.canvas import CanvasRenderer

__all__ = [
    "DEFAULT_WINDOW_SIZE",
    "CanvasView",
    "canvas_module",
    "is_available",
    "renderer_factory",
]

logger = logging.getLogger(__name__)

#: The window chimol opens when nothing says otherwise. Wide, because the object
#: panel takes a column out of it and a narrow window leaves the molecule a
#: strip.
DEFAULT_WINDOW_SIZE = (1280, 860)


def canvas_module(backend: str | None = None):
    """The ``rendercanvas`` backend module to draw on.

    :func:`emtk.native.canvas_module`, reading chimol's own ``CHIMOL_CANVAS``
    when no backend is named -- a window when ``glfw`` is installed, the
    offscreen canvas otherwise, and never ``rendercanvas.auto``.
    """
    return _emtk_canvas_module(backend, env="CHIMOL_CANVAS")


def is_available() -> bool:
    """Whether this machine can draw chimol without a GUI toolkit.

    Returns
    -------
    bool
        Whether a WebGPU adapter exists. The canvas itself is not probed here:
        the offscreen backend always imports, so the adapter is the only thing
        that can be missing.
    """
    from emtk.gpu import native

    if not native.is_available():
        return False
    try:
        from emtk.gpu import api as wgpu

        return wgpu.gpu.request_adapter_sync(power_preference="high-performance") is not None
    except Exception:
        return False


def _max_fps() -> float:
    """The frame-rate ceiling for a window, from the display configuration.

    Returns
    -------
    float
        ``renderer.max_fps``, defaulting to emtk's ``DEFAULT_MAX_FPS``, which
        ``open_canvas`` fits to the screen's refresh rate. It is a *ceiling*, not a
        target: the canvas draws on demand, so a still viewport costs nothing
        whatever this says.
    """
    from ...core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

    section = _DISPLAY_CONFIG.get("renderer")
    if isinstance(section, dict):
        try:
            value = float(section.get("max_fps", DEFAULT_MAX_FPS))
        except (TypeError, ValueError):
            return DEFAULT_MAX_FPS
        return value if value > 0 else DEFAULT_MAX_FPS
    return DEFAULT_MAX_FPS


def _present_method() -> str | None:
    """How a drawn frame should reach the screen, or ``None`` for the default.

    ``renderer.present_method``: ``auto`` (the default), ``screen`` or
    ``bitmap``.

    ``bitmap`` renders to a texture, downloads it to the CPU and lets the
    toolkit paint it; ``screen`` presents the surface directly, skipping that
    readback -- and not drawing at all while the window is occluded, which is
    why it is not the default.

    This reads the *setting* and nothing else. What ``auto`` resolves to is the
    host's business, because only the host knows what it is drawing into: the
    desktop window lets the library choose (glfw already prefers screen).

    Returns
    -------
    str
        ``"auto"``, ``"screen"`` or ``"bitmap"`` -- the setting, unresolved.
    """
    from ...core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

    section = _DISPLAY_CONFIG.get("renderer")
    choice = str((section or {}).get("present_method", "auto")).strip().lower()
    return choice if choice in ("screen", "bitmap") else "auto"


class CanvasView(CanvasRenderer):
    """Draw a chimol scene into a ``rendercanvas`` window, with no toolkit.

    Parameters
    ----------
    controller : object, optional
        The :class:`~.view.Viewer` driving this renderer.
    parent : object, optional
        Unused: there is no widget tree to be a child of.
    canvas : object, optional
        An already-built ``rendercanvas`` canvas to draw into. Given one, no
        backend is selected and no window is created -- which is how a test
        drives this class on the offscreen canvas.
    backend : str, optional
        Backend name for :func:`canvas_module`, when *canvas* is not given.
    size : tuple of int, optional
        Window size in logical pixels.
    title : str, optional
        Window title.
    """

    #: What this host delivers to the engine, as the keys
    #: :data:`chimol.testing.parity.HOST_FEATURES` names. Declared rather than
    #: inferred: every host has *some* method that could be handed a double
    #: click, so inspection cannot tell one that is wired to the canvas from one
    #: that is never called. A canvas emits all of these, which is why this is
    #: the reference half of the browser comparison.
    #:
    #: ``labels`` and ``ray_image`` are claimed because they are drawn here, by
    #: the shared :class:`~chimol.viewport.canvas.CanvasRenderer`: the 3-D
    #: labels as emtk quads in the chrome (:mod:`chimol.viewport.screen_overlays`)
    #: and a traced frame as the NumPy-blitted overlay (``_composite_overlay``).
    #: The browser page draws through the same ``frame_arguments`` and claims
    #: them too (``tests/test_host_features.py``).
    _BASE_FEATURES = frozenset({
        "press", "double_click", "move", "release", "wheel", "wheel_modifiers",
        "key", "resize", "context_menu", "picking", "box_select",
        "labels", "ray_image",
    })

    @property
    def supported_features(self) -> frozenset:
        """What this canvas actually delivers, asked of the canvas it has.

        ``file_drop`` is answered rather than declared: it needs a real window
        and a backend that reports drops (glfw's ``set_drop_callback``), and
        the same class is also what an *offscreen* canvas is -- which has no
        window to drop on. A flat claim would be true of one and false of the
        other, and the point of this set is to be believed.
        """
        events = getattr(self, "_events", None)
        if events is not None and events.supports_file_drop:
            return self._BASE_FEATURES | {"file_drop"}
        return self._BASE_FEATURES

    def __init__(
        self,
        controller: object = None,
        parent: object = None,
        *,
        canvas: object = None,
        backend: str | None = None,
        size: tuple[int, int] = DEFAULT_WINDOW_SIZE,
        title: str = "chimol",
    ) -> None:
        self._parent = parent
        if canvas is None:
            module = canvas_module(backend)
            # `max_fps` is given explicitly -- rendercanvas' default of 30 is
            # why this window once sat at a hard 15 fps on every model -- and
            # `present_method` so the setting means the same thing on both
            # desktop windows (see :func:`_present_method`).
            canvas = open_canvas(
                module, size=size, title=title, max_fps=_max_fps(),
                present_method=_present_method(),
            )
            self._loop = getattr(module, "loop", None)
            #: Which backend drew this. Recorded rather than inferred from the
            #: loop: the offscreen canvas ships a *stub* loop that runs and
            #: returns immediately, so "has a loop" is true of a canvas nobody
            #: can see and is the wrong question to ask about interactivity.
            self._backend_name = module.__name__.rsplit(".", 1)[-1]
        else:
            self._loop = None
            self._backend_name = type(canvas).__module__.rsplit(".", 1)[-1]
        self._canvas = canvas
        self.init_viewport(controller)
        #: The canvas' events, translated by emtk onto this renderer's
        #: ``on_*`` handlers -- the same translation every emtk desktop host
        #: runs (key repeat, layout-aware text, glfw file drops included).
        #: No ``on_frame``: the renderer requests its own repaints.
        self._events = CanvasEvents(canvas, self)
        # The canvas is created at its logical size and the camera is still on
        # the default viewport until something resizes it. An offscreen canvas
        # never emits a resize, so ask once rather than wait for an event that
        # is not coming.
        self.resize_viewport(*self._physical_size())

    # -- what owning a canvas answers differently ----------------------------

    def _surface(self):
        """The canvas this draws into."""
        return self._canvas

    def width(self) -> int:
        """Viewport width in **logical** pixels.

        Overrides :meth:`CameraState.width`, which reports the *device* pixels
        the projection is built from. The chrome lays itself out in logical
        pixels and every pointer event arrives in them, so a host that answers
        this in device pixels draws a panel that hit-tests half a window away.

        Returns
        -------
        int
        """
        try:
            return max(int(self._canvas.get_logical_size()[0]), 1)
        except Exception:
            return max(int(self._width), 1)

    def height(self) -> int:
        """Viewport height in logical pixels; see :meth:`width`.

        Returns
        -------
        int
        """
        try:
            return max(int(self._canvas.get_logical_size()[1]), 1)
        except Exception:
            return max(int(self._height), 1)

    def close(self) -> None:
        """Close the window and give its GPU device back."""
        try:
            self._canvas.close()
        except Exception:
            pass
        self.release_gpu()

    def is_closed(self) -> bool:
        """Whether the window has been closed.

        Returns
        -------
        bool
        """
        try:
            return bool(self._canvas.get_closed())
        except Exception:
            return False

    def is_interactive(self) -> bool:
        """Whether this canvas can be looked at and driven.

        Returns
        -------
        bool
            ``False`` for the offscreen canvas, which renders every frame the
            window would and shows none of them.
        """
        return self._loop is not None and self._backend_name != "offscreen"

    def draw_frame(self):
        """Render one frame now, rather than when the loop next gets to it.

        Returns
        -------
        numpy.ndarray or None
            The rendered image where the backend can hand one back -- the
            offscreen canvas' ``draw()`` does, and its ``force_draw()`` returns
            ``None``, which is a difference worth asking for by name: a caller
            that takes the ``None`` for "nothing was drawn" concludes the
            renderer is broken when it has just rendered a frame.
        """
        draw = getattr(self._canvas, "draw", None)
        if callable(draw):
            return draw()
        return self._canvas.force_draw()

    def run(self) -> None:
        """Pump the canvas' event loop until the window closes."""
        loop = self._loop
        if loop is not None:
            loop.run()

    # -- the canvas' events ----------------------------------------------------

    def on_resize(self, width: int, height: int, ratio: float) -> bool:
        """Track the framebuffer size the projection is built from.

        Called by :class:`emtk.native.CanvasEvents` on the canvas' ``resize``.
        """
        self.resize_viewport(*self._physical_size())
        return False

    def resize(self, width: int, height: int) -> None:
        """Resize the canvas to *width* x *height* logical pixels.

        What a window resize does, for a canvas nobody can drag: an embedding
        host (ChiSurf's emtk surface) sizes the offscreen canvas to the area it
        blits into, and a test sizes it to the window it means. The canvas must
        grow first -- rendercanvas reports a new size only after
        ``set_logical_size`` (an offscreen canvas has no window manager to send
        a resize) -- and the projection follows through :meth:`on_resize`.
        Telling the renderer alone resized nothing: the canvas kept answering
        its old size and the host stretched a stale frame over the new area.

        Parameters
        ----------
        width, height : int
            The new size in logical pixels.
        """
        width, height = max(int(width), 1), max(int(height), 1)
        try:
            logical = self._canvas.get_logical_size()
        except Exception:  # noqa: BLE001 - a canvas that cannot say is resized anyway
            logical = None
        if logical is not None and (width, height) == (int(logical[0]), int(logical[1])):
            return
        set_logical = getattr(self._canvas, "set_logical_size", None)
        if callable(set_logical):
            try:
                set_logical(width, height)
            except Exception:  # noqa: BLE001 - a fixed-size canvas keeps its size
                logger.debug("canvas refused set_logical_size", exc_info=True)
        self.on_resize(width, height, 1.0)
        self.update()

    # -- driving it without a pointer ----------------------------------------

    def click(self, x: float, y: float, button: int, modifiers: int = NO_MODIFIER) -> None:
        """Synthesise a press and a release at one point.

        For a script and for a test: the viewport's click behaviour is decided
        on *release* (PyMOL keeps a separate row for clicks), so poking
        :meth:`on_pointer_press` alone proves nothing about what a click does.

        Parameters
        ----------
        x, y : float
            Where to click, in logical pixels.
        button : int
            One of :mod:`emtk.events`' ``*_BUTTON`` constants.
        modifiers : int, optional
            A mask of its ``*_MODIFIER`` constants.
        """
        self.on_pointer_press(x, y, button, modifiers)
        self.on_pointer_release(x, y, button, modifiers)

    def key(self, text: str, modifiers: int = NO_MODIFIER) -> bool:
        """Type one character into the viewport.

        Parameters
        ----------
        text : str
            The character.
        modifiers : int, optional
            A mask of the ``*_MODIFIER`` constants.

        Returns
        -------
        bool
            Whether it was consumed.
        """
        return self.on_key_press(key_from_dom(text), text, modifiers)


def renderer_factory(
    *,
    backend: str | None = None,
    size: tuple[int, int] = DEFAULT_WINDOW_SIZE,
    title: str = "chimol",
):
    """Return a factory ``Viewer`` can build this renderer from.

    Parameters
    ----------
    backend : str, optional
        A ``rendercanvas`` backend name; see :func:`canvas_module`.
    size : tuple of int, optional
        Window size in logical pixels.
    title : str, optional
        Window title.

    Returns
    -------
    callable
        Accepts ``controller`` and ``parent``, which is the whole of the
        contract ``Viewer.__init__`` uses when it builds a backend.
    """

    def factory(controller: object = None, parent: object = None) -> CanvasView:
        """Build a :class:`CanvasView` bound to *controller*."""
        return CanvasView(
            controller, parent, backend=backend, size=size, title=title
        )

    return factory
