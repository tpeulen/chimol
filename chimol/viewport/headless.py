"""A renderer that builds the scene, routes the events, and draws nothing.

Why this exists
---------------
``Viewer.update_view`` opens with ``if self.renderer is None: return``, so
without a renderer the viewer runs every command and never assembles a
:class:`~.scene.Scene`. That single line is why the terminal prompt
(``chimol cli``) can execute the whole PyMOL command language but cannot produce
geometry, and why ``testing/mock_viewer.py`` had to fake object bookkeeping
instead of driving the real thing.

``SceneSink`` is a renderer in every sense the viewer cares about -- it accepts a
scene, holds a camera, lays out the chrome and resolves a press against the
mouse-mode table -- except that it rasterises nothing. With it, scene assembly
becomes ordinary library code: importable, callable without a display, and
testable by comparing arrays instead of pixels.

It is also the forcing function for the backend interface. An abstraction that a
windowless renderer can satisfy is one a browser or a ray tracer can satisfy: a
backend does not have to have a widget, and here ``Renderer.widget()`` returns
``None``.

Why it is a ``CanvasRenderer``
------------------------------
It used to be a **sibling** -- ``CameraState`` plus ``Renderer``, beside the
class that owns ``on_pointer_press``, the mouse-mode table, the box-selection
actions and the click tolerance. So the browser, whose renderer this is, could
not inherit any of that and hand-rolled a partial copy: a press went either to
the panel or to the trackball, there was no third case, and clicks were consumed
as zero-length drags. Worse, the page then had to compute the scene's rectangle
itself -- and computed a *different* one than the projection used, so a click
landed where the molecule is not, increasingly so toward the bottom right.

Making it a subclass costs one thing and buys the rest: the parent's setup is
split into an input-state half (which this calls) and a GPU half (which needs a
surface, and which this does not call). Everything that decides *where the
molecule is* -- :meth:`~.canvas_base.CanvasRenderer.scene_width`,
:meth:`~.canvas_base.CanvasRenderer._scene_viewport` and the inherited
projection -- is then one implementation for every host, which is the only way
the drawn rectangle and the picked rectangle cannot disagree.
"""
from __future__ import annotations

from typing import Any

from ..core.camera.state import DEFAULT_VIEWPORT
from .canvas import CanvasRenderer

__all__ = ["DEFAULT_VIEWPORT", "SceneSink"]


class SceneSink(CanvasRenderer):
    """Hold the scene, the camera and the chrome; rasterise nothing.

    Parameters
    ----------
    controller : object, optional
        The :class:`~.view.Viewer` driving this renderer: the event layer this
        inherits calls back into it to pick and to select.
    parent : object, optional
        Unused.
    size : tuple of int, optional
        Viewport in **device** pixels, as ``(width, height)``.
    pixel_ratio : float, optional
        Device pixels per logical pixel. ``1.0`` unless a host says otherwise,
        which is what makes ``size`` mean both at once for every caller that
        has no display to have a ratio.

    Attributes
    ----------
    scene : Scene or None
        The most recent scene handed to :meth:`set_scene`.
    """

    #: The frame counters of whoever is actually rasterising. A sink draws
    #: nothing, so it has none of its own -- the page installs its renderer's
    #: here (see `Page`), which is what makes the nerd overlay and the dbg
    #: window report the frames a page really drew instead of zeros. Declared
    #: so that installing it is a documented part of the contract rather than
    #: an attribute conjured onto the object from outside.
    stats: Any = None
    #: The device a page draws with (``Page`` installs its renderer's): the
    #: progressive trace keeps its mean there, so the frame can draw it.
    render_device: Any = None

    def __init__(
        self,
        controller: object = None,
        parent: object = None,
        size: tuple[int, int] = DEFAULT_VIEWPORT,
        pixel_ratio: float = 1.0,
    ) -> None:
        self._parent = parent
        self._pixel_ratio = float(pixel_ratio) if float(pixel_ratio) > 0.0 else 1.0
        self.init_input_state(controller)
        self.resize(int(size[0]), int(size[1]))

    # -- what having no window answers differently ---------------------------

    def widget(self):
        """Return ``None``: this backend has no window.

        ``None`` is the honest answer and not an error: no caller may expect a
        widget.
        """
        return None

    def update(self) -> None:
        """Record that a repaint was requested.

        The parent asks its surface to draw; there is none, so the count *is*
        the observable -- and it is what the tests around this class assert on.
        """
        self.update_count += 1

    def set_pixel_ratio(self, ratio: float) -> None:
        """Set device pixels per logical pixel.

        Parameters
        ----------
        ratio : float
            A host that draws into a high-DPI canvas says so here. Everything
            downstream -- the chrome's layout, the scene viewport, the
            projection -- is then in logical pixels, which is the unit a
            pointer event arrives in.
        """
        self._pixel_ratio = float(ratio) if float(ratio) > 0.0 else 1.0

    def _ratio(self) -> float:
        """Device pixels per logical pixel; see :meth:`set_pixel_ratio`."""
        return self._pixel_ratio

    def _physical_size(self) -> tuple[int, int]:
        """The viewport in device pixels, which is what :meth:`resize` was given."""
        return max(int(self._width), 1), max(int(self._height), 1)

    def width(self) -> int:
        """Viewport width in **logical** pixels.

        Overrides :meth:`~.camera_state.CameraState.width`, which reports the
        device pixels the projection target is sized in, for the same reason
        :class:`~.canvas_view.CanvasView` overrides it: the chrome lays itself
        out in logical pixels and every pointer event arrives in them.
        """
        return max(int(self._width / self._pixel_ratio), 1)

    def height(self) -> int:
        """Viewport height in logical pixels; see :meth:`width`."""
        return max(int(self._height / self._pixel_ratio), 1)

    def resize_viewport(self, width: int, height: int) -> None:
        """Set the viewport, in device pixels.

        The parent also resizes its GPU renderer; there is none here, so this
        is the camera's half alone.

        Parameters
        ----------
        width, height : int
            Device pixels.
        """
        self.resize(int(width), int(height))
        self.update()
