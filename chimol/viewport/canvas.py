"""chimol's viewport, with no toolkit in it: the draw path and the gestures.

What this is
------------
:class:`CanvasRenderer` configures the surface, packs the scene, builds the
chrome's quads, renders the frame, and decides what a press, a drag, a wheel
notch and a key mean -- none of which is a window system's business.

What is left in a host, then, is small and genuinely toolkit-shaped: creating
the surface, turning that toolkit's events into the calls below, and rasterising
the one overlay that is still an image (see :meth:`_composite_overlay`).

Why it is a mixin over a canvas
-------------------------------
``rendercanvas`` already is the seam. Its GLFW window and its offscreen canvas
are both ``BaseRenderCanvas``, and the four methods this class needs from one --
``get_context``, ``request_draw``, ``get_physical_size`` and
``add_event_handler`` -- are the same on every backend. So the surface is
reached through :meth:`_surface`, which a canvas *subclass* answers with itself
and a canvas *owner* answers with the canvas it holds. Both use **one** draw
path rather than two.

A second copy of that path is exactly what this class exists to prevent: two
viewports that agree today, disagree in a month, and are compared by nobody.

What a host still owns
----------------------
* the surface, and the loop that pumps it;
* the translation of its own events into :meth:`on_pointer_press` and friends;
* :meth:`_composite_overlay` -- the labels, the traced frame and the selection
  box, which are rasterised with a painter rather than built as quads. Without a
  toolkit there is no painter, and the honest answer is ``None``: the molecule,
  the panel, the menus, the sequence strip and the command line are all quads
  and all draw.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import time
import weakref
from dataclasses import dataclass

import numpy as np

from chimol.i18n import mark, tr

logger = logging.getLogger(__name__)

from emtk.events import (
    LEFT_BUTTON,
    MIDDLE_BUTTON,
    NO_BUTTON,
    NO_MODIFIER,
    RIGHT_BUTTON,
    PointerEvent,
    Rect,
)
from emtk import redraw
from emtk.router import Consumed, Event, OverlayStack, Pass, Router, Verdict
from .chrome_layer import ChromeLayer
from ..render.backend import Renderer
from ..core.camera.state import DEFAULT_VIEWPORT, CameraState
from ..render.pack import pack_scene
from ..render.scene import Scene

__all__ = [
    "DEFAULT_BACKEND",
    "WHEEL_STEP",
    "CanvasRenderer",
    "Label",
    "collect_labels",
    "selected_backend",
]

#: The backend chimol draws with. WGSL is the one source the desktop and the
#: browser share, and since the OpenGL renderer was removed it is the only
#: drawing backend there is -- the setting survives because a second one
#: (a browser canvas, a headless tracer) is the point of the arrangement.
DEFAULT_BACKEND = "wgpu"

#: The surfaces that draw with the graphics device now; the last one to close takes the pipelines
#: along (:meth:`CanvasRenderer.release_gpu`).
_ON_A_DEVICE: weakref.WeakSet = weakref.WeakSet()

#: How many frame intervals the frame-rate readout averages over.
_FPS_WINDOW = 30

#: A gap longer than this is an idle viewport rather than a slow frame.
_IDLE_GAP = 0.25

#: How often the frame-rate readout publishes a new number. It is part of the
#: chrome, so every change rebuilds the chrome -- see `_measured_fps`.
_FPS_REPORT_INTERVAL = 0.5

#: Wheel notch to distance ratio. Multiplicative so one step feels the same on a
#: peptide and on a ribosome; PyMOL's own zoom is a ratio for the same reason.
WHEEL_STEP = 1.1


def selected_backend() -> str:
    """Which backend the user asked for: ``"wgpu"`` or ``"opengl"``.

    ``CHIMOL_RENDERER`` wins, then the ``renderer.backend`` display-config key,
    then the default -- which is **wgpu**. The environment variable stays
    because it is what makes a bug report reproducible either way without
    editing a config file.

    Returns
    -------
    str
    """
    from ..core.settings.config import _DISPLAY_CONFIG

    choice = os.environ.get("CHIMOL_RENDERER", "").strip().lower()
    if not choice:
        section = _DISPLAY_CONFIG.get("renderer")
        if isinstance(section, dict):
            choice = str(section.get("backend", "")).strip().lower()
    return choice or DEFAULT_BACKEND


def _layout_flag(name: str, default: bool = True) -> bool:
    """One boolean chrome setting from the `layout` display section.

    Parameters
    ----------
    name : str
        The key in the ``layout`` section.
    default : bool, optional
        What to answer when the section has no opinion.

    Returns
    -------
    bool
    """
    from ..core.settings.config import _DISPLAY_CONFIG

    section = _DISPLAY_CONFIG.get("layout")
    if isinstance(section, dict):
        return bool(section.get(name, default))
    return default


def _window_snap_enabled() -> bool:
    """Whether dragged windows snap to the viewport's edges (`window_snap`)."""
    return _layout_flag("window_snap", True)


def _chrome_scale() -> float:
    """How big the in-viewport chrome draws, from the display configuration.

    Returns
    -------
    float
        ``layout.ui_scale``, or :attr:`InternalGui.DEFAULT_UI_SCALE` when the
        configuration has no opinion.
    """
    from ..core.settings.config import _DISPLAY_CONFIG
    from ..ui.gui import InternalGui

    section = _DISPLAY_CONFIG.get("layout")
    if isinstance(section, dict):
        try:
            return float(section.get("ui_scale", InternalGui.DEFAULT_UI_SCALE))
        except (TypeError, ValueError):
            pass
    return InternalGui.DEFAULT_UI_SCALE


@dataclass
class Label:
    """One 3-D label: a world position, its text, and its colour.

    ``spread`` lets it move up or down by a few lines when it would lie on another such
    label: the value of a measurement, which its dashes and colour still say where it belongs.
    """

    pos: np.ndarray
    text: str
    color: tuple
    spread: bool = False


def collect_labels(packed) -> list:
    """Pull ``kind == "text"`` geometry out of a packed scene.

    Labels are the one thing in a scene that is not geometry at all -- a string
    at a point -- so they leave the GPU path here and rejoin it as glyphs in the
    composited chrome image.

    Parameters
    ----------
    packed : PackedScene or None
        The scene to search, or ``None`` for no labels at all.

    Returns
    -------
    list of Label
    """
    labels: list[Label] = []
    if packed is None:
        return labels
    for obj in packed.objects:
        geom = obj.geometry
        if geom.kind != "text":
            continue
        texts = geom.meta.get("labels", [])
        positions = np.asarray(geom.positions, dtype=float)
        colours = geom.colors
        for i in range(min(len(texts), positions.shape[0])):
            rgba = (1.0, 1.0, 1.0, 1.0)
            if colours is not None and i < colours.shape[0]:
                rgba = tuple(float(c) for c in colours[i][:4])
            labels.append(Label(positions[i], str(texts[i]), rgba,
                                bool(geom.meta.get("spread", False))))
    return labels


def _as_rgba_array(image) -> "np.ndarray | None":
    """Return *image* as ``(h, w, 4)`` uint8 premultiplied RGBA, or ``None``.

    Arrays only: the ray tracer hands on its NumPy array. An image object of a
    toolkit has no place here, this module is the draw path *without* one.

    Parameters
    ----------
    image : numpy.ndarray or None
        ``(h, w, 3)`` or ``(h, w, 4)``; float input is taken as 0..1.

    Returns
    -------
    numpy.ndarray or None
        ``None`` for anything unreadable -- the caller then draws nothing,
        which is better than raising inside a paint pass.
    """
    if image is None or not isinstance(image, np.ndarray):
        return None

    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        return None
    if arr.dtype != np.uint8:
        scale = 255.0 if np.issubdtype(arr.dtype, np.floating) else 1.0
        arr = np.clip(np.asarray(arr, dtype=float) * scale, 0, 255).astype(np.uint8)
    if arr.shape[2] == 3:
        # Opaque, and premultiplied is the same thing at alpha 255.
        out = np.empty(arr.shape[:2] + (4,), dtype=np.uint8)
        out[..., :3] = arr
        out[..., 3] = 255
        return out
    if arr.shape[2] == 4:
        return np.ascontiguousarray(arr)
    return None


class CanvasRenderer(CameraState, Renderer):
    """Draw a chimol scene into a ``rendercanvas`` surface with WebGPU.

    Not constructed directly: a host mixes this into (or holds) a canvas and
    calls :meth:`init_viewport` once the surface exists.
    """

    #: Surface formats to try, in order. ``rgba8unorm`` first and deliberately:
    #: it is the format the offscreen comparison renders into, so the window and
    #: the images judged against the OpenGL baseline are the same picture. An
    #: sRGB surface gamma-encodes on write and would make the window brighter
    #: than everything the port has been verified against.
    #:
    #: The list is *tried*, not queried, because the presentation path decides
    #: what it accepts and the two paths here differ: a native surface prefers
    #: ``bgra8unorm``, while the bitmap fallback rejects it outright.
    SURFACE_FORMATS = ("rgba8unorm", "rgba8unorm-srgb", "bgra8unorm")

    #: How many grid lines span the scene, whatever its size.
    GRID_LINES_ACROSS = 20

    #: The mode-table actions that drag a selection box. `box` is Maestro's
    #: plain-left cell, and it is the one an ad-hoc handler forgets -- the block
    #: on screen draws `Box` and the drag rotates the camera instead.
    _BOX_ACTIONS = ("+box", "-box", "sele", "box")

    #: Click actions the viewer knows how to act on. `pk1` is PyMOL's
    #: single-atom pick and lands here as `pkat` does -- it highlights the atom
    #: under the cursor without the selection changing hands.
    _CLICK_ACTIONS = ("+/-", "sele", "pkat", "pk1", "+box", "-box", "orig")

    #: Cells the block draws that this viewer has no subsystem for: they are
    #: PyMOL's *bond editing* -- picking a torsion bond and dragging a fragment
    #: about it -- and chimol does not edit bonds.
    #:
    #: They say so rather than doing nothing. Silence is what made the whole
    #: table look wired up while most of it quietly orbited the camera, and an
    #: unimplemented cell that is indistinguishable from a broken one costs the
    #: same afternoon twice.
    _UNIMPLEMENTED_ACTIONS = {
        "pktb": mark("PkTB (pick torsion bond) needs bond editing, which chimol has not."),
        "torf": mark("TorF (torsion fragment) needs bond editing, which chimol has not."),
    }

    #: Manhattan pixels a press may wander and still count as a click.
    CLICK_SLOP = 4

    # -- setup ---------------------------------------------------------------

    def _surface(self):
        """The ``rendercanvas`` canvas this draws into.

        Returns
        -------
        rendercanvas.base.BaseRenderCanvas
            ``self`` for a host that *is* a canvas, and the held canvas for one
            that merely owns one.
        """
        return self

    def init_input_state(self, controller: object = None) -> None:
        """Build the camera, the chrome and every field an event handler reads.

        Split out of :meth:`init_viewport`, which used to do this *and* reach
        for ``self._surface().get_context("wgpu")`` in one call. That single
        conflation is why a windowless renderer could not inherit the event
        layer: it has no surface, so it could not run the half of setup that
        creates ``_internal_gui``, ``_press_button`` and ``_right_dragged``
        either -- and a host that cannot run it hand-rolls a partial copy of
        ``on_pointer_press`` and friends instead, which is exactly what the
        browser did. The four handlers reference ``_surface()`` **zero** times,
        so nothing about the split is deep.

        Parameters
        ----------
        controller : object, optional
            The :class:`~.view.Viewer` driving this renderer.
        """
        self._controller = controller
        self.init_camera_state(DEFAULT_VIEWPORT)

        #: The GPU renderer, once a surfaced host has built one. Named here so
        #: that the frame-rate and counter readouts -- which ask it for stats --
        #: answer "no counters" on a windowless host rather than raising.
        self._gpu = None
        self._packed = None
        #: The open `.chm.pto`, pushed by the viewer through `set_container`.
        #: Not part of the scene: see `core/viewer/container.py`.
        self._container = None
        #: The open `.tomo.pto`, pushed through `set_volume` (see
        #: `set_volume` for why the push must land here *and* on the GPU
        #: renderer).
        self._volume = None
        #: Everything this frame draws: the scene's objects, plus the grid when
        #: it is visible. See :meth:`_rebuild_draw_data`.
        self._draw_data: list = []
        self._labels: list[Label] = []
        self._last_pos: tuple[float, float] | None = None
        self._press_pos: tuple[float, float] | None = None
        self._panning = False
        #: A wizard gesture in flight (press taken, release pending).
        self._wizard_gesturing = False
        #: Who holds the pointer, and what happens to what nobody holds. One
        #: capture slot for the whole surface: the chrome is a layer, the
        #: camera is the fallthrough, and `_gui_grab` below is a view of the
        #: slot rather than a second copy of the answer.
        self._chrome_layer = ChromeLayer(self)
        self._overlays = OverlayStack()
        self._overlays.add(self._chrome_layer)
        self.router = Router(self._overlays, fallthrough=self._camera_event)
        #: A traced frame shown over the scene column, or None for the live view.
        self._ray_image = None
        #: Last chrome build: the per-block vertex arrays, kept by emtk while
        #: each block's key holds still (`emtk.redraw.BlockCache`), and the
        #: concatenation of them -- see `_chrome_quads`.
        self._chrome_blocks = redraw.BlockCache()
        self._chrome_cache: tuple | None = None
        #: Recent frame intervals, for the debug frame-rate readout.
        self._frame_times: list[float] = []
        self._nerd_published_at = 0.0
        self._last_frame_time: float | None = None
        #: The frame rate as *shown*, and when it was last published.
        self._fps_published = 0.0
        self._fps_published_at = 0.0
        #: Timer that keeps the frame-rate readout live on a still viewport.
        #: See :meth:`_arm_idle_settle`.
        self._idle_settle_timer = None
        #: True for a draw this timer asked for rather than the app. Only used
        #: to keep the *settle* case one-shot; see :meth:`_note_frame_drawn`.
        self._idle_settling = False
        #: The section plane (nx, ny, nz, d) in world space, or None.
        self._section = None
        #: PRD-128 WP10: the figure overlays (colour key, scale bar, 2-D
        #: labels and arrows), pushed by the viewer like the section planes.
        self._figure = None
        #: Dynamic-resolution state; see :meth:`_render_scale`.
        self._motion_scale = 1.0
        self._scale_view_state = None
        self._scale_frame_at = None
        #: When the camera last moved; none yet.
        self._moved_at = float("-inf")
        self._background_source = None
        self._background_image = None
        #: The rubber-band selection box while it is being dragged, in viewport
        #: pixels. Chrome like the panel and the labels, so it is composited with
        #: them: it has to appear in a grab of the viewport for a screenshot to
        #: show what was selected.
        self._select_rect: Rect | None = None
        self._drag_selecting = False
        self._drag_start: tuple[float, float] | None = None
        self._drag_button = NO_BUTTON
        self._drag_action: str | None = None
        #: What the *mouse-mode table* said the current press does, kept so the
        #: move handler dispatches on the action rather than guessing from the
        #: button. Distinct from `_drag_action` above, which belongs to the
        #: box-selection machinery.
        self._gesture_action: str = ""
        self._drag_modifiers = NO_MODIFIER
        self._press_mods = NO_MODIFIER
        self._press_button = NO_BUTTON
        self._right_dragged = False
        #: Where a right press landed while its menu waits for the release.
        self._right_menu_pending: tuple[float, float] | None = None

        # The object panel and the sequence strip, drawn at the end of the
        # render pass: nothing can be laid over a presented surface.
        from ..ui.gui import InternalGui

        self._internal_gui = InternalGui()
        self.internal_gui = self._internal_gui
        #: A host that embeds the picture alone (a plot-like 3-D view inside
        #: another application's window) sets this: no menu bar, toolbar,
        #: status line, command prompt, object list or mouse panel, whatever the
        #: display settings say. Per renderer, so it never leaks into the
        #: settings other views in the process read.
        self.bare_view = False

    def init_viewport(self, controller: object = None) -> None:
        """Do :meth:`init_input_state`, then bind this surface to a GPU device.

        The half that needs a window. A host with no surface calls
        :meth:`init_input_state` alone and supplies its own target.

        Parameters
        ----------
        controller : object, optional
            The :class:`~.view.Viewer` driving this renderer.
        """
        self.init_input_state(controller)

        surface = self._surface()
        self._context = surface.get_context("wgpu")
        self._bind_gpu()
        surface.request_draw(self._draw)

    def _bind_gpu(self) -> None:
        """Make the renderer on the device of the process, and tell it what it needs to know."""
        from ..render.wgpu_backend import WgpuMeshRenderer

        width, height = self._physical_size()
        # One device, shared: the context is configured against it and the
        # renderer draws with it. A texture created by one device cannot be
        # drawn into by another, and that failure surfaces as a validation error
        # deep inside the first frame rather than at setup.
        fmt = self._configure_surface()
        self._gpu = WgpuMeshRenderer(width, height, format=fmt, device=self._device)
        # PRD-128 WP6: anti-aliasing from the render_mode preset.
        self._apply_render_settings()
        # PRD-128 WP16: compile the frame's other passes now, not in the first
        # frame that happens to need one (the outline, the container's HiZ).
        self._gpu.warm_pipelines()
        # PRD-129 N1: a window steers the Nanite `tau` from its frame time; a
        # canvas nobody sees keeps it fixed, so its pictures are reproducible.
        interactive = getattr(self, "is_interactive", None)
        self._gpu.nanite_adaptive = not callable(interactive) or bool(interactive())
        # PRD-128 WP7b: the scene pass's GPU time, read late without a stall.
        from ..render.gpu_timer import LatentGpuTimer, supports

        if supports(self._device):
            self._gpu.gpu_timer = LatentGpuTimer(self._device)
        # The viewer may have pushed a volume before the GPU renderer existed
        # (the window builds it with the first frame, the viewer opens files
        # before that): replay the stored one or the volume silently never
        # draws -- reported as "the tomo demo does not display anything".
        self._replay_volume()

    def _configure_surface(self) -> str:
        """Configure the canvas context and return the format it accepted.

        Returns
        -------
        str

        Raises
        ------
        RuntimeError
            When no candidate format is accepted by the presentation path.
        """
        from ..render.compute import shared_device

        self._device = shared_device()
        _ON_A_DEVICE.add(self)

        candidates = list(self.SURFACE_FORMATS)
        try:
            preferred = self._context.get_preferred_format()
        except Exception:
            preferred = None
        if preferred and preferred not in candidates:
            candidates.append(preferred)

        errors = []
        for fmt in candidates:
            try:
                self._context.configure(device=self._device, format=fmt)
            except Exception as exc:
                errors.append(f"{fmt}: {exc}")
                continue
            return fmt
        raise RuntimeError(
            "no usable surface format for the WebGPU canvas: " + "; ".join(errors)
        )

    def _physical_size(self) -> tuple[int, int]:
        """Framebuffer size in device pixels, never zero.

        A surface that has not been laid out reports 0, and a zero-sized surface
        is a validation error rather than an empty picture.

        Returns
        -------
        tuple of int
        """
        try:
            width, height = self._surface().get_physical_size()
        except Exception:
            ratio = self._ratio()
            width, height = int(self.width() * ratio), int(self.height() * ratio)
        return max(int(width), 1), max(int(height), 1)

    def _ratio(self) -> float:
        """Device pixels per logical pixel.

        The chrome lays itself out in *logical* pixels, because that is what a
        painter on a window uses; the surface is in device pixels. Mixing the
        two puts the molecule under the panel on any high-DPI screen.

        Returns
        -------
        float
        """
        try:
            return float(self._surface().get_pixel_ratio())
        except Exception:
            return 1.0

    # -- the Renderer contract ----------------------------------------------

    def widget(self):
        """Return the toolkit widget to embed, of which there is none.

        Returns
        -------
        None
            There is no widget, so ``None`` is the honest answer.
        """
        return None

    def set_scene(self, scene: Scene | None) -> None:
        """Store the scene, pack it for upload, and collect its labels.

        Packing here rather than per frame: it normalises dtypes and validates
        indices, which is work proportional to the scene and not to the frame
        rate. A 374k-triangle space-fill repacked every frame is the difference
        between a viewer and a slideshow.

        Parameters
        ----------
        scene : Scene or None
            What to draw from now on; ``None`` clears the viewport.
        """
        # A traced frame is a still of a scene that no longer exists, and
        # leaving it up means the viewport shows a picture of something the
        # commands have already changed.
        self.clear_ray_image()
        self.scene = scene
        self._packed = pack_scene(scene) if scene is not None else None
        self._labels = collect_labels(self._packed)
        if self._packed is None and self._gpu is not None:
            # Nothing is drawn any more, and an object that comes back is built
            # again: no cached buffer can be used a second time.
            self._gpu.clear_caches()
        # A new scene means new geometry; the buffers cached for
        # the old one are dead weight and the chrome must not be a frame behind.
        self._rebuild_draw_data()
        self.update()

    def clear(self) -> None:
        """Drop the scene and repaint."""
        self.set_scene(None)

    def set_grid_visible(self, visible: bool) -> None:
        """Show or hide the ground grid, and rebuild what is drawn.

        The flag alone proves nothing -- it is the draw list that has to change,
        and a setter that only records the flag is how a menu item comes to
        toggle a value nothing reads.

        Parameters
        ----------
        visible : bool
            Whether the grid is drawn.
        """
        CameraState.set_grid_visible(self, visible)
        self._rebuild_draw_data()
        self.update()

    def configure_grid(self, size: float, spacing: float) -> None:
        """Set the grid's extent and spacing, and rebuild it.

        Parameters
        ----------
        size, spacing : float
            Half-extent and line spacing, in scene units.
        """
        CameraState.configure_grid(self, size, spacing)
        self._rebuild_draw_data()
        self.update()

    def _rebuild_draw_data(self) -> None:
        """The list of things this frame draws: the scene, plus the grid.

        Held rather than derived per frame so that "is the grid being drawn?"
        has an answer that does not require rendering, and so the grid's
        geometry -- which depends on the scene's radius, not on the camera -- is
        built when the scene changes rather than sixty times a second.
        """
        from ..render.pack import PackedObject

        objects = list(self._packed.objects) if self._packed is not None else []
        if self._grid_visible:
            radius = self._packed.radius if self._packed is not None else self._target_radius
            grid = self._build_grid_draw_data(radius)
            if grid is not None:
                objects.append(
                    PackedObject(id="grid", geometry=grid, render_mode="overlay")
                )
        self._draw_data = objects

    def update(self) -> None:
        """Ask for a repaint.

        A ``rendercanvas`` surface repaints from its own draw request, not from
        a toolkit's paint event, so this is the one call the viewer makes.
        """
        self.update_count += 1
        try:
            self._surface().request_draw()
        except Exception:
            pass

    def set_background_color(self, color) -> None:
        """Store the clear colour and repaint.

        Parameters
        ----------
        color : object
            Anything :meth:`CameraState.set_background_color` resolves.
        """
        CameraState.set_background_color(self, color)
        self.update()

    def set_max_fps(self, max_fps: float) -> None:
        """Re-throttle an already-open window's frame-rate ceiling, live.

        ``renderer.max_fps`` used to be read only at construction, so raising
        or lowering it from the settings panel (or ``set max_fps, ...``)
        changed the config but left an open window capped at whatever value
        it started with. ``rendercanvas`` has a real API for this --
        :meth:`~rendercanvas.base.BaseRenderCanvas.set_update_mode`, which the
        scheduler applies to the next tick without touching anything else
        about the update mode -- so this calls it rather than building a
        second throttle beside the one the library already enforces.

        Parameters
        ----------
        max_fps : float
            The new ceiling. Clamped to at least 1: ``rendercanvas`` raises
            for anything smaller, and the way to remove the cap entirely is a
            different update mode (``"fastest"``), not a very small number.
        """
        surface = self._surface()
        setter = getattr(surface, "set_update_mode", None)
        if not callable(setter):
            return
        try:
            setter("ondemand", max_fps=max(1.0, float(max_fps)))
        except Exception:  # noqa: BLE001 - one unhappy setting must not crash a draw
            pass

    # -- the chrome's share of the surface ------------------------------------

    def scene_width(self) -> int:
        """Width left for the molecule once the object panel has its column.

        In **logical** pixels, not the surface's device ones. Two different
        sizes live in this class and confusing them is a real bug: the contract
        (framing, picking, the panel's own layout) is logical, and only the GPU
        target is in device pixels. Reporting the surface size here made the
        aspect ratio stale until the first resize, so a viewer that had been
        resized but not shown framed for the wrong shape.

        The panel is a *column*, not an overlay: drawn on top it would hide the
        molecule it describes, and the part it hides is the part you just moved
        out from under it. An undocked panel floats, and takes no column.

        Returns
        -------
        int
        """
        insets = getattr(self, "scene_insets", None) or (0, 0)
        width = int(self.width()) - max(int(insets[0]), 0) - max(int(insets[1]), 0)
        gui = self._internal_gui
        if gui is None or not (gui.visible and gui.docked):
            return max(width, 1)
        # The *effective* width: a folded panel gives its column back to the
        # molecule, and asking for `column_width` would keep reserving it.
        return max(width - int(gui.effective_column_width()), 1)

    def scene_height(self) -> int:
        """Height left once the sequence strip has its band, in logical pixels.

        Returns
        -------
        int
        """
        gui = self._internal_gui
        # The whole top band -- menu bar *and* sequence strip. Asking for the
        # strip alone drew the molecule under the bar.
        strip = int(gui.top_band_height()) if gui is not None else 0
        return max(int(self.height()) - strip, 1)

    def _scene_viewport(self) -> tuple[float, float, float, float]:
        """The molecule's rectangle in the surface, in device pixels.

        The strip is at the *top*, so the viewport starts below it -- WebGPU's
        framebuffer origin is top-left, where GL's is bottom-left and the same
        band falls out of a shorter viewport with no offset. That difference is
        exactly the kind that renders correctly upside down.

        Returns
        -------
        tuple of float
        """
        ratio = self._ratio()
        strip = (self.height() - self.scene_height()) * ratio
        return (
            float(self.scene_origin_x() * ratio),
            float(strip),
            float(self.scene_width() * ratio),
            float(self.scene_height() * ratio),
        )

    def resize_viewport(self, width: int, height: int) -> None:
        """Set the viewport for both the camera and the GPU renderer.

        Named apart from ``resize`` because a toolkit's ``resize`` already means
        something else, and a renderer that silently resizes its window when the
        viewer meant to tell it a viewport size is a hard bug to see.

        Parameters
        ----------
        width, height : int
            Device pixels.
        """
        CameraState.resize(self, width, height)
        self._gpu.resize(width, height)
        self.update()

    def _background_rgb(self) -> tuple[float, float, float]:
        """The clear colour as linear RGB.

        Resolved once by :meth:`~.camera_state.CameraState.set_background_color`,
        so this is only a narrowing from RGBA.

        Returns
        -------
        tuple of float
        """
        return tuple(float(c) for c in self.get_background_color()[:3])

    # -- drawing -------------------------------------------------------------

    @contextlib.contextmanager
    def frame(self):
        """The bookkeeping around one frame, for whoever draws it.

        Advance the movie, roll the counters over, time the frame, keep the
        readout's timer alive. A host that draws has to do all four, and only
        the *rasterising* is the host's own business -- so the four live here
        and the host wraps its draw in this.

        The page is the reason it is a context manager rather than four lines
        of ``_draw``. It rasterises into its own canvas and so has its own
        draw, which quietly had none of this: the movie was pumped from
        JavaScript, and ``begin``/``end`` were simply never called, so "stats
        for nerds" in the browser reported a frame that took 0.0 ms and drew
        0 of everything -- while the page was plainly drawing. An instrument
        that has to be re-implemented per host is an instrument that will be
        wrong on the host nobody checked.
        """
        self._pump_playback()
        stats = self.frame_stats()
        if stats is not None:
            stats.begin()
        try:
            yield
        finally:
            if stats is not None:
                stats.end()
            self._note_frame_drawn()

    def release_gpu(self) -> None:
        """Drop the renderer and the surface's context (the surface is closed).

        The device is the process's (:func:`~chimol.render.compute.shared_device`)
        and stays; the last surface that closes takes the pipelines along. A frame
        asked for afterwards draws nothing.
        """
        if sys.is_finalizing():  # a window the program never closed; everything goes now
            return
        from ..render.wgpu_backend import drop_device_state

        device, self._device = self.__dict__.get("_device"), None
        self._gpu = None
        self._context = None
        _ON_A_DEVICE.discard(self)
        if device is not None and not any(c._device is device for c in _ON_A_DEVICE):
            drop_device_state(device)

    def _draw(self) -> None:
        """Render one frame into the canvas' current texture.

        A device can go away while the window is open (a driver reset, a removed
        card): the frame is drawn again with the next one.
        """
        if self._gpu is None:
            return
        try:
            with self.frame():
                self._render_frame()
        except Exception:
            from ..render.compute import is_lost

            if not is_lost(self._device):
                raise
            self._bind_gpu()
            with self.frame():
                self._render_frame()

    def _pump_playback(self) -> None:
        """Advance the movie, and keep asking for frames while it plays.

        The clock used to be a toolkit timer alone, and two of the three hosts
        have none: the browser draws from ``requestAnimationFrame`` and the
        timer stand-in had nowhere to schedule itself, so ``mplay`` started a
        movie that never advanced a frame. A frame loop is a clock, and this is
        the one every surfaced host already runs -- so the movie is driven by
        the thing that draws it, and a host with a real timer simply finds
        nothing due when its tick arrives.

        The re-request is the other half: a ``rendercanvas`` surface draws *on
        demand*, so a movie that advanced would still not repaint unless the
        frame that moved it asked for the next one.

        Only when it *advanced*, though. Asking for another frame on every
        pump means asking as fast as the surface will answer, and a surface
        without a rate cap then draws continuously between two steps that are
        33 ms apart and pins the machine: 212 ms frames, 210 of them waiting,
        100% util, for thirty steps a second of actual motion. A step that came
        due repaints and asks for the next; a pump with nothing due leaves the
        loop alone and the host's own clock (the canvas loop, the page's
        ``requestAnimationFrame``) brings the next frame round.
        """
        playback = getattr(self._controller, "playback", None)
        if playback is None or not getattr(playback, "running", False):
            return
        try:
            advanced = bool(playback.pump())
        except Exception:  # noqa: BLE001 - a stalled clock is not a dead frame
            return
        if advanced and getattr(playback, "running", False):
            try:
                self._surface().request_draw()
            except Exception:  # noqa: BLE001 - a host with no surface repaints itself
                pass

    def _readout_is_live(self) -> bool:
        """Whether a frame-rate readout is on screen and wants to keep ticking.

        Nerd mode draws the graphs and the numbers; ``debug_overlays`` draws
        the plain rate in the status band. Neither is on by default, so a
        viewer nobody is measuring pays nothing for the repeating tick in
        :meth:`_arm_idle_settle`.
        """
        gui = self._internal_gui
        if gui is None:
            return False
        return bool(getattr(gui, "nerd", False) or getattr(gui, "debug_overlays", False))

    def _note_frame_drawn(self) -> None:
        """After a real draw: (re)arm the timer that keeps the readout live.

        Rearmed after *every* draw when a readout is on screen, including the
        timer's own -- that is what makes the counter tick continuously rather
        than freeze between the moments something else happens to repaint (a
        hover crossing a control was doing all the work, which is exactly the
        "only updates when I move over an active element" report). With no
        readout on screen the timer stays one-shot: it settles the rate to
        zero once and then stops, so an idle viewport goes fully quiet.
        """
        if self._readout_is_live():
            self._idle_settling = False
            self._arm_idle_settle()
        elif self._idle_settling:
            self._idle_settling = False
        else:
            self._arm_idle_settle()

    def _arm_idle_settle(self) -> None:
        """(Re)start the timer that lets the fps readout notice a still viewport.

        :meth:`_measured_fps` already knows how to report an idle viewport: a
        gap longer than :data:`_IDLE_GAP` since the last frame clears its
        sample window and returns ``0.0`` instead of the stale rate. That
        logic only runs from *inside* a real draw, though, and both hosts
        construct their canvas with ``update_mode="ondemand"`` (see
        :func:`.canvas_view._max_fps`), which draws **nothing** once nobody is
        dragging, animating, or has just changed a setting. Left alone, the
        readout does not go wrong so much as **freeze**: it keeps showing the
        rate from the last moment something moved, however long the viewport
        then sits still.

        The fix is not `continuous` mode -- that would redraw the whole scene
        forever whether or not anyone is reading a number in the corner,
        exactly the cost "on demand" exists to avoid. Instead this schedules a
        follow-up draw with :class:`~chimol.core.toolkit.Timer` -- the same
        clock already used for movie playback and for the cartoon
        settle-then-bake pass, so it works the same way on the desktop and in
        the browser.

        Two cadences, because there are two different jobs:

        * **A readout is on screen** (nerd mode, or the status band's rate --
          see :meth:`_readout_is_live`): tick at `nerd.idle_tick_interval`
          (default 0.25 s), rearmed after every draw. That is what makes the
          counter *run*, rather than only advancing when something else -- a
          hover crossing a control -- happened to repaint the chrome anyway.

          This is deliberately **not** `nerd.tick_interval`, the publish rate:
          publishing re-reads numbers the renderer already had, while this
          forces a whole extra frame, geometry and all, out of a viewport that
          had nothing to draw. On a large model that frame is not cheap, and
          an instrument that redraws the scene to report the rate is an
          instrument that changes the rate -- the failure `frame_stats`' own
          module docstring is about. Four times a second reads as live to a
          human eye at a fraction of the cost. Setting it to ``0`` disables
          the tick entirely, which is what to do while measuring.
        * **No readout**: one shot, timed just past :data:`_IDLE_GAP`, so
          `_measured_fps` notices the gap and settles the rate at ``0``
          instead of leaving it stuck -- then stops. An idle viewport with no
          instrument on it goes fully quiet, which is the point of on-demand.
        """
        try:
            from ..core.toolkit import make_timer  # noqa: PLC0415

            if self._readout_is_live():
                from ..render.frame_stats import nerd_idle_tick_interval  # noqa: PLC0415

                seconds = nerd_idle_tick_interval()
                if seconds <= 0.0:
                    return          # tick disabled: settle to zero and stay there
                interval_ms = max(int(seconds * 1000), 16)
            else:
                interval_ms = int(_IDLE_GAP * 1000) + 50

            timer = self._idle_settle_timer
            if timer is None:
                # The viewer's clock, not the process's.
                timer = make_timer(self._controller)
                timer.setSingleShot(True)
                timer.timeout.connect(self._on_idle_settle_timeout)
                self._idle_settle_timer = timer
            timer.start(interval_ms)
        except Exception:  # noqa: BLE001 - no event loop to settle into (headless)
            pass

    def _on_idle_settle_timeout(self) -> None:
        """Ask for the follow-up draw :meth:`_arm_idle_settle` scheduled.

        Whether this repeats is decided in :meth:`_note_frame_drawn` once the
        draw lands, not here: with a readout on screen it rearms and the
        counter keeps ticking; without one the ``_idle_settling`` flag stops
        it after this single settle draw.
        """
        self._idle_settling = True
        self.update()

    def frame_arguments(self) -> dict:
        """Everything :meth:`WgpuMeshRenderer.render_into` needs bar the target.

        Public, and the *only* description of what one chimol frame is. A host
        that owns its own device -- the browser, which gets its context from a
        canvas element rather than from ``rendercanvas`` -- draws by handing
        these to its own renderer, instead of keeping a second copy of the
        argument list that drifts a parameter at a time.

        The scene column is in here too (``viewport``), and that is the part
        that has to be shared rather than reproduced: it must be the same
        rectangle :meth:`project_to_screen` projects into, or a click lands
        where the molecule is not.

        Returns
        -------
        dict
        """
        stats = self.frame_stats()
        started = time.perf_counter() if stats is not None and stats.enabled else 0.0
        scene = self._frame_scene()
        if started:
            stats.scene_ms = (time.perf_counter() - started) * 1000.0
            stats.count("objects", len(getattr(scene, "objects", ()) or ()))
            started = time.perf_counter()
        # Built even with nothing loaded: the object list, the mouse-mode block
        # and the sequence strip are how a molecule is loaded in the first
        # place, and a viewer that hides its own controls until it has one
        # cannot be given one. Omitting it here is what made `disable all` take
        # the whole panel with it.
        chrome = self._chrome_quads()
        if started:
            stats.chrome_ms = (time.perf_counter() - started) * 1000.0
            self._describe_frame(stats)
        return dict(
            scene=scene,
            view_state=self.get_view_state(),
            background=self._background_rgb(),
            lighting=self._resolved_rig(),
            target_radius=self._target_radius,
            viewport=self._scene_viewport(),
            overlay=self._chrome_image(),
            chrome=chrome,
            # A `.chm.pto` streamed from disk, if one is open. It travels with
            # the frame rather than with the scene because it is not made of
            # objects (see `core/viewer/container.py`), and it goes through
            # *this* dictionary because this is the one description of a frame
            # every host draws from -- the alternative is the browser learning
            # about containers separately, one parameter behind.
            container=self._frame_container(),
            # The section plane, in world space: (nx, ny, nz, d), keeping the
            # half-space where `n . x + d >= 0`. `None` is no cut. It rides in
            # `frame_arguments` for the same reason the container does -- this
            # dict is the one description of a frame every host draws from.
            section=self._section,
            # PRD-128 WP14: `camera sbs|tb|anaglyph` draws the window in
            # stereo too, not only `png` -- through this dict, so the page does.
            stereo=self._stereo_arguments(),
            # PRD-128 round 5: the progressive trace's GPU mean, drawn over the
            # scene column -- in this dict so the page draws it the same way.
            progressive=self._progressive_frame(),
            # PRD-128 WP10: the scene overlays -- the figure and the 3-D
            # labels -- drawn by the renderer after the scene and before the
            # chrome, so every export carries them and no chrome does.
            **self._overlay_arguments(),
        )

    def _stereo_arguments(self) -> dict | None:
        """The ``camera`` command's stereo mode, in scene units; ``None`` for mono."""
        from ..core.settings.registry import get_setting  # noqa: PLC0415

        try:
            mode = str(get_setting("stereo_mode") or "mono").lower()
        except Exception:  # noqa: BLE001 - no settings registry: mono
            return None
        if mode not in ("sbs", "tb", "anaglyph"):
            return None
        scale = float(getattr(self._controller, "scale_factor", 1.0) or 1.0)
        return {"mode": mode,
                "separation": float(get_setting("stereo_separation") or 0.0) * scale,
                "convergence": float(get_setting("stereo_convergence") or 0.0) * scale}

    def _overlay_arguments(self, reference_height: float = 0.0) -> dict:
        """The figure, the 3-D labels and how to draw them, for ``render_into``."""
        from ..core.settings.config import _DISPLAY_CONFIG

        try:
            cfg = _DISPLAY_CONFIG.get("label", {}) or {}
            occlusion = bool(cfg.get("occlusion", False))
        except Exception:  # noqa: BLE001 - a broken setting draws labels on top
            occlusion = False
        return dict(
            figure_spec=self._figure,
            labels=list(self._labels) or None,
            label_style={
                "size": self._label_size(),
                "scale": self._ratio(),
                "occlusion": occlusion,
                "reference_height": float(reference_height),
            },
        )

    def set_figure(self, figure) -> None:
        """The figure overlays to draw (:func:`chimol.render.figure.empty_figure`); ``None`` clears."""
        from ..render.figure import copy_figure, is_empty

        self._figure = None if is_empty(figure) else copy_figure(figure)
        self.update()

    def set_section(self, plane) -> None:
        """Cut the scene with a world-space plane; ``None`` stops cutting.

        Pushed by the viewer the way the container is, not owned here: the
        plane belongs to what is being looked at.
        """
        if plane is None:
            self._section = None
        else:
            values = list(plane)
            # One plane or a list of them: the viewer sends a list, a script
            # that only has one cut can send it bare.
            if values and not hasattr(values[0], "__len__"):
                values = [values]
            # A fifth element names the one object a plane cuts.
            self._section = tuple(
                tuple(float(v) for v in list(row)[:4])
                + ((str(row[4]),) if len(row) > 4 and row[4] else ())
                for row in values) or None
        self.update()

    def set_container(self, container) -> None:
        """Stream from ``container`` from now on; ``None`` stops streaming.

        Pushed by the viewer the way :meth:`set_scene` is, rather than pulled
        from a viewer reference this class does not have -- the canvas is the
        thing the viewer draws *into*, and it has never known who is driving.
        """
        self._container = container
        self.update()

    def set_volume(self, view) -> None:
        """Stream `.tomo.pto` volume(s) from now on; ``None``/empty stops.

        Same shape as :meth:`set_container`: the viewer pushes, the canvas
        stores, and the GPU renderer -- built lazily, possibly *after* the
        viewer opened a volume -- is told immediately when it exists and
        caught up when it is created. PRD-126 WP3: the push carries a *list*
        (volumes open side by side); a single view is still accepted and
        normalised, so every older caller keeps working.
        """
        views = list(view) if isinstance(view, (list, tuple)) else (
            [view] if view is not None else [])
        self._volume = views
        if self._gpu is not None:
            self._gpu.set_volumes(views)
        self.update()

    def _replay_volume(self) -> None:
        """Catch a freshly built GPU renderer up with a stored volume."""
        if self._gpu is not None and getattr(self, "_volume", None):
            self._gpu.set_volumes(self._volume)

    def _frame_container(self):
        """The open container this frame should stream from, or ``None``."""
        return self._container

    #: Floor for :meth:`_render_scale`. Half the linear size is a quarter of
    #: the fragments, which is as far as an impostor frame can be pushed before
    #: the softness reads as a different picture rather than a cheaper one.
    _MOTION_SCALE_FLOOR = 0.5
    #: What a moving frame may cost, in milliseconds (a 60 fps target); the
    #: controller aims at 85% of it, the headroom that keeps it off the edge.
    _MOTION_BUDGET_MS = 1000.0 / 60.0

    def _render_scale(self, view_state) -> float:
        """Fraction of the surface this frame's *scene* should be drawn at.

        Dynamic resolution, and the policy half of it -- the mechanism is
        :attr:`~chimol.render.wgpu_backend.WgpuMeshRenderer.render_scale`. Two
        rules, and the second is the one that matters:

        * **A still camera always draws at 1.0.** Whatever the frame costs, a
          viewport nobody is touching has all the time in the world, and the
          picture that gets looked at, screenshotted and compared is that one.
        * **A moving camera trades resolution for frame rate**, because during
          a drag the eye is tracking motion and cannot resolve the pixels it
          is being shown anyway. This is the one lever with a *quadratic*
          return: 0.7 costs half the fragments.

        Motion is read off the camera itself rather than off a mouse-button
        flag, so it covers everything that moves one -- a drag, the wheel, a
        `turn` script, a movie -- and nothing that does not.

        The step back up to 1.0 happens on the settle draw
        :meth:`_arm_idle_settle` already schedules, so letting go of the mouse
        sharpens the frame without anything else having to ask for it.
        """
        import time  # noqa: PLC0415

        from ..render.dynres import DynamicResolution
        from ..render.presets import effective

        now = time.perf_counter()
        state = tuple(float(v) for v in view_state)
        previous, self._scale_view_state = self._scale_view_state, state
        stamp, self._scale_frame_at = self._scale_frame_at, now

        controller = getattr(self, "_dynres", None)
        if controller is None:
            controller = self._dynres = DynamicResolution(
                budget_ms=self._MOTION_BUDGET_MS, floor=self._MOTION_SCALE_FLOOR)
        try:
            controller.floor = float(effective("motion_scale_floor"))
        except (TypeError, ValueError):
            controller.floor = self._MOTION_SCALE_FLOOR

        still = previous is None or previous == state
        if not still:
            self._moved_at = now
        if self._gpu is not None:
            # The level of detail follows the same two rules (`nanite/lod.py`), but waits for the
            # settle draw: a full frame of millions of atoms between two mouse moves is a jerk.
            self._gpu.camera_at_rest = now - self._moved_at > _IDLE_GAP
        if still:
            controller.reset(1.0)
            self._motion_scale = 1.0
            return 1.0

        # PRD-128 WP7b: what the frames cost, fed to the control law
        # (`render/dynres.py`). The GPU's own time of the scene pass when the
        # device has timestamps -- the interval between frames otherwise, and
        # only between frames close enough to be one motion: the first frame
        # of a drag is measured against however long the viewport sat still.
        timer = getattr(self._gpu, "gpu_timer", None) if self._gpu is not None else None
        measured = timer.poll() if timer is not None and hasattr(timer, "poll") else None
        if measured is None and stamp is not None:
            elapsed = (now - stamp) * 1000.0
            if 0.0 < elapsed <= _IDLE_GAP * 1000.0:
                measured = elapsed
        if measured is not None:
            controller.update(measured, now=now)
        self._motion_scale = controller.scale
        return self._motion_scale

    def _render_frame(self) -> None:
        """The frame itself, wrapped by :meth:`_draw` so it can be timed.

        Named to *not* collide with ``BaseRenderCanvas._draw_frame``:
        ``request_draw`` stores its callback as an instance attribute of that
        name (rendercanvas 2.7), which would shadow this method and turn
        ``_draw`` into infinite recursion -- every frame dying with
        ``RecursionError``.
        """
        width, height = self._physical_size()
        if (width, height) != (self._gpu.width, self._gpu.height):
            CameraState.resize(self, width, height)
            self._gpu.resize(width, height)

        texture = self._context.get_current_texture()
        tracing = self._progressive_ray_frame()
        arguments = self.frame_arguments()
        scene = arguments.pop("scene")
        view_state = arguments.pop("view_state")
        self._gpu.render_scale = self._render_scale(view_state)
        self._apply_render_settings()
        self._gpu.render_into(texture.create_view(), scene, view_state, **arguments)
        # PRD-128 WP6: a still view keeps drawing until its jittered samples
        # have converged; on-demand drawing would stop after the first. The
        # progressive trace likewise, until its mean has converged.
        if self._gpu.accumulating() or tracing:
            try:
                self._surface().request_draw()
            except Exception:  # noqa: BLE001 - a host with no surface repaints itself
                pass

    def _progressive_ray_frame(self) -> bool:
        """One progressive trace sample, if the quality path asks for it.

        Returns whether more samples are due (the frame loop keeps asking for
        frames while they are). Off for a canvas nobody can see, as TAA is.
        """
        from ..render.progressive_ray import wanted  # noqa: PLC0415

        interactive = getattr(self, "is_interactive", None)
        if callable(interactive) and not interactive():
            return False
        # No readback on this path (round 5): the mean stays on the GPU and
        # the renderer draws it, so a page's animation frame -- which cannot
        # wait for a readback (docs/development.md, JSPI) -- runs it too.
        if not wanted():
            if self.__dict__.get("_progressive") is not None:
                self._drop_progressive()
            return False
        return self.progressive_ray_step()

    def progressive_ray_step(self) -> bool:
        """Trace one sample of the still view into the viewport's running mean.

        PRD-128: the quality preset's "ray tracer in the viewport, while
        idle". The mean is kept **on the GPU** (round 5) and drawn by the
        renderer over the scene column, under the chrome
        (``frame_arguments()['progressive']``); the first frame after any
        change only records the view, so moving the camera never waits for a
        trace. Returns whether more samples are due.
        """
        from ..render.progressive_ray import ProgressiveRay  # noqa: PLC0415

        state = self.__dict__.get("_progressive")
        if state is None:
            state = self.__dict__["_progressive"] = ProgressiveRay()
        if self._ray_image is not None:
            # A `ray` still is up: it is the picture until something clears it.
            return False
        width, height = self.scene_pixel_size()
        state.step(self.scene, self.get_view_state(), int(width), int(height),
                   background=tuple(self._background_rgb()),
                   section=self._section, device=self._progressive_device())
        return not state.converged

    def _progressive_device(self):
        """The device the frame is drawn with: the mean must live on it."""
        gpu = self.__dict__.get("_gpu")
        device = getattr(gpu, "device", None)
        return device if device is not None else getattr(self, "render_device", None)

    def _progressive_frame(self):
        """What the renderer lays over the scene column: the GPU mean, or ``None``."""
        state = self.__dict__.get("_progressive")
        if state is None or self._ray_image is not None:
            return None
        return state.frame()

    def progressive_image(self):
        """The progressive mean as ``(h, w, 3)`` uint8 -- a readback, for tests and
        exports; ``None`` while nothing is shown. A page's frame never asks."""
        if self._progressive_frame() is None:
            return None
        return self.__dict__["_progressive"].image

    def _drop_progressive(self) -> None:
        self.__dict__.pop("_progressive", None)

    def _apply_render_settings(self) -> None:
        """The ``render_mode`` preset onto the GPU renderer.

        A canvas nobody can see -- the offscreen backend that tests and
        headless runs draw with -- keeps temporal accumulation off: each of
        its frames is read back as *the* picture, and a picture that keeps
        sharpening for sixteen more frames makes two reads of an unchanged
        scene disagree. Windows and the page converge as designed.
        """
        from ..render.presets import apply_to_renderer

        apply_to_renderer(self._gpu)
        interactive = getattr(self, "is_interactive", None)
        if callable(interactive) and not interactive() and self._gpu.antialias == "taa":
            self._gpu.antialias = "off"

    def frame_stats(self):
        """The :class:`~chimol.render.frame_stats.FrameStats` of whatever is drawing.

        Asked for, not snapshotted, and not reached for through ``_gpu``. The
        object that draws is not always the renderer the viewer holds: in the
        browser the viewer's renderer is a :class:`~chimol.viewport.headless.SceneSink`
        that rasterises nothing while the page owns the real one, and a host in
        that position installs its renderer's stats here (``sink.stats = ...``).
        The dbg window and the nerd overlay both read through this, so they
        report the frames that are actually being drawn instead of zeros -- and
        a renderer replaced mid-session (a resize, a lost device) is picked up
        rather than kept as a dead reference.
        """
        stats = getattr(getattr(self, "_gpu", None), "stats", None)
        return stats if stats is not None else getattr(self, "stats", None)

    def _publish_nerd(self, gui) -> None:
        """Switch the counters on or off, and re-publish the readout.

        Published on :data:`~.frame_stats.REPORT_INTERVAL` rather than every
        frame, for the reason the frame-rate readout is: the block is drawn as
        chrome, and chrome that changes every frame is chrome that is rebuilt
        every frame. An instrument that costs a rebuild per frame reports the
        cost of switching it on, which is the one number nobody wants.
        """
        from ..render.frame_stats import nerd_report_interval  # noqa: PLC0415

        stats = self.frame_stats()
        # `gui.nerd` is the state, not a mirror of a setting. It used to be
        # re-read here from the persisted display config every frame, which
        # made the switch a *saved preference*: switching nerd mode on wrote it
        # to disk, and it came back on at the next launch and the one after --
        # "always on, and on/off not working", exactly as reported. The chrome
        # owns what the chrome is showing; `reinit` clears it with the rest of
        # the session state (see `InternalGui.BASELINE_FIELDS`).
        if stats is None:
            return
        stats.enabled = bool(gui.nerd)
        if not gui.nerd:
            gui.nerd_lines = ()
            gui.nerd_graphs = ()
            return
        now = time.perf_counter()
        if now - getattr(self, "_nerd_published_at", 0.0) < nerd_report_interval():
            return
        self._nerd_published_at = now
        gui.nerd_lines = stats.lines(gui.fps)
        gui.nerd_graphs = stats.graphs()

    def _describe_frame(self, stats) -> None:
        """Fill in the parts of the readout that come from settings, not counters.

        Ambient occlusion is **per representation** in chimol -- a cartoon, a
        ball and a surface each carry their own strength -- so there is no
        single "AO mode" to report. The four strengths are reported instead,
        because that is what the setting actually is, and a single word would
        have to lie about three of them.
        """
        from ..core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

        parts = []
        for name, section in (("cart", "cartoon"), ("ball", "balls"),
                              ("surf", "surface"), ("mball", "metaball")):
            value = float((_DISPLAY_CONFIG.get(section) or {}).get("ao_strength", 0.0))
            if value > 0.0:
                parts.append(f"{name} {value:.2f}".replace("0.", "."))
        stats.ambient_occlusion = " ".join(parts) or "off"
        if not stats.adapter:
            info = getattr(getattr(self, "_device", None), "adapter", None)
            details = getattr(info, "info", None) or {}
            stats.adapter = str(details.get("device", "") or "")
            stats.backend = str(details.get("backend_type", "") or "")

    def _measured_fps(self) -> float:
        """Frames per second over a short window, or ``0.0``.

        Averaged rather than taken from the last interval: a single frame's
        time swings enough to be unreadable, and the question being asked --
        "did that change make it slower" -- is about the average anyway.

        A gap longer than :data:`_IDLE_GAP` is the viewport sitting **idle**,
        not a slow frame, so it clears the window instead of being averaged in.
        Without that, a viewport nobody is touching reports single-digit rates
        and the number means nothing.

        Returns
        -------
        float
            ``0.0`` until there are enough samples, which is what makes a still
            viewport show nothing rather than a stale rate.
        """
        import time  # noqa: PLC0415

        now = time.perf_counter()
        previous, self._last_frame_time = self._last_frame_time, now
        samples = self._frame_times
        if previous is None:
            return 0.0
        delta = now - previous
        if delta <= 0.0 or delta > _IDLE_GAP:
            samples.clear()
            return 0.0
        samples.append(delta)
        if len(samples) > _FPS_WINDOW:
            del samples[:-_FPS_WINDOW]
        if len(samples) < 3:
            return 0.0

        # Published a few times a second, not every frame -- and this is a
        # correctness fix, not a cosmetic one. The readout is part of the
        # chrome, so a value that changes every frame invalidates the chrome
        # cache every frame, and rebuilding the chrome is ~14 ms on a large
        # model. **Switching the counter on therefore destroyed the frame rate
        # it was reporting**, which is the worst possible behaviour for an
        # instrument: it does not merely perturb the measurement, it dominates
        # it, and the number it shows is the number it caused.
        #
        # Twice a second is also simply more readable. A rate redrawn sixty
        # times a second cannot be read at all.
        rate = len(samples) / sum(samples)
        if now - self._fps_published_at >= _FPS_REPORT_INTERVAL:
            self._fps_published_at = now
            self._fps_published = rate
        return self._fps_published

    #: Which gui the compute dispatcher last reported to. See
    #: `_install_compute_status`.
    _compute_status_gui = None

    def _install_compute_status(self, gui) -> None:
        """Point the compute dispatcher's status line at the chrome.

        Installed lazily and re-pointed when the gui changes rather than at
        construction: the dispatcher is process-global and outlives any one
        gui, and a host that rebuilds its chrome must not leave the status
        line writing at a dead one.
        """
        if self._compute_status_gui is gui:
            return
        self._compute_status_gui = gui
        # Weakly: the dispatcher is a module, so a strong closure kept the last
        # gui -- and through it its window, viewer and scene -- for the life of
        # the process after the window was gone.
        gui_ref = weakref.ref(gui)

        def _say(text: str) -> None:
            live = gui_ref()
            if live is not None:
                live.status_text = str(text)

        from ..core.services import compute_dispatch  # noqa: PLC0415

        compute_dispatch.set_status = _say

    def _chrome_quads(self) -> np.ndarray | None:
        """The panel, strip, menus and transport as GPU quads.

        Returns
        -------
        numpy.ndarray or None
            ``(n, 12)`` float32 for ``ui.wgsl``, or ``None`` when there is no
            panel to draw.

        Notes
        -----
        Built **every frame**, and the absence of a cache is the change. The
        panel used to be rasterised into a full-viewport image by a painter --
        *9.6 ms of a 21 ms frame* with a quarter of a million beads on screen --
        which was expensive enough that it could not be repainted when it
        changed. It was repainted on a *timer* instead, so the panel was allowed
        to lag by up to ``CHROME_INTERVAL``, and the whole arrangement was
        bypassed for any scene carrying labels because labels move with the
        camera.

        A frame of chrome is 313-608 quads. Rebuilding that costs less than
        deciding whether it needed rebuilding, so the panel is now simply always
        current -- and the staleness, the timer, the sampled-signature cache and
        the ``invalidate_chrome`` calls that worked around them are gone with it.
        """
        gui = self._internal_gui
        if gui is None:
            return self._with_screen_overlays(None)

        from ..ui import theme
        from ..ui.gui_state import refresh_gui_state
        from emtk.quad_painter import QuadPainter

        refresh_gui_state(gui, self._controller)
        # `self._width`/`self._height` are **device** pixels: `_draw` resizes
        # the camera from `_physical_size()`. The panel must be laid out in
        # **logical** pixels and scaled back up as the quads are built, which is
        # exactly what the painter path did (`paint_chrome_into` took
        # `width / ratio`).
        #
        # Both halves matter, and getting either alone is worse than getting
        # neither. Laying out in device pixels draws the panel correctly and
        # hit-tests it in the wrong coordinates, so it looks fine and ignores
        # every click. Scaling that by the ratio as well puts it off the right
        # edge of the window entirely.
        ratio = self._ratio()
        # Read every frame rather than at construction: the settings panel
        # edits this like any other setting, and a chrome scale that only
        # applied at start-up would be the one setting with no live effect.
        gui.set_ui_scale(_chrome_scale())
        # The theme likewise, and before the layout: it brings its own face.
        theme.follow_setting()
        # The compute dispatcher's landing pass: finished background jobs
        # apply here, on the UI thread, once per frame. Ahead of everything
        # below so an apply's status line is part of this frame's fingerprint
        # rather than the next one's.
        self._install_compute_status(gui)
        from ..core.services import compute_dispatch  # noqa: PLC0415

        compute_dispatch.poll()

        # Same reason as the scale above: a debug switch read once at start-up
        # would be the one setting the settings panel could not change live.
        gui.debug_overlays = _layout_flag("debug", False)
        gui.fps = self._measured_fps()
        self._publish_nerd(gui)
        gui.window_snap = _window_snap_enabled()
        # The chrome piece by piece, each a live display setting: all off is
        # a bare 3-D viewer, which is what an embedded page wants.
        bare = bool(getattr(self, "bare_view", False))
        gui.menubar_visible = not bare and _layout_flag("show_menubar")
        gui.toolbar_visible = not bare and _layout_flag("show_toolbar")
        gui.command_line.visible = not bare and _layout_flag("show_command_line")
        gui.status_visible = not bare and _layout_flag("show_status")
        if bare:
            gui.visible = False
            gui.sequence_visible = False
        gui.layout(int(self._width / ratio), int(self._height / ratio))

        # Rebuilt only when something it draws from has changed. The chrome is
        # immediate mode -- ~2,800 quads emitted from scratch -- and on a large
        # model that was most of the frame while the molecule itself was about
        # a millisecond. It changes on hover, focus and state; it does not
        # change while the camera moves, which is the only time frame rate is
        # being watched.
        #
        # The key is taken *after* `layout`, because layout is what turns a
        # size or a scale change into the rectangles the paint reads.
        # Block by block, each with its own key: a scroll in one panel rebuilds
        # that panel and reuses the rest. Whole-chrome caching made every notch
        # cost a full repaint -- measured at 11 ms with a labelling network
        # open, of which ten were the *other* windows.
        # Every block's key carries the scale it was built at: the vertices are
        # in *device* pixels, so a window moved to a display with another
        # device ratio -- or a chrome scale edited in the settings panel --
        # must rebuild even though nothing about the window changed.
        scale = (ratio, gui.ui_scale)
        from ..render.chrome_images import image_atlas

        images = image_atlas()

        def emit(paint):
            """One block's vertices, from a painter of its own, and the images they show."""
            painter = QuadPainter(scale=ratio, font_scale=gui.ui_scale)
            # The chrome's image quads resolve through the image atlas
            #. A block that draws an image must carry what it
            # draws in its *block key*: the painter call is what re-places
            # the pixels, and a cached block never calls it -- the frozen-
            # cache rule, image edition.
            painter.image_uv_resolver = images.place
            paint(painter)
            return painter.vertices(), painter.drawn_images

        # A block that needs room for a new image or letter can move the others' images: the
        # vertices made before it point at the old places, and all blocks are made again.
        for _ in range(4):
            moves = images.moves
            blocks = [
                ((scale, moves, key), paint)
                for key, paint in gui.paint_blocks(lambda: None)
            ]
            built = self._chrome_blocks.build(
                (key, (lambda p=paint: emit(p))) for key, paint in blocks
            )
            if images.moves == moves:
                break
        keys = [key for key, _paint in blocks]
        pieces = [hit for hit, _images in built if len(hit)]
        if (self._chrome_cache is not None
                and self._chrome_cache[0] == tuple(keys)
                and not self._chrome_blocks.rebuilt):
            return self._with_screen_overlays(self._chrome_cache[1])
        vertices = np.concatenate(pieces, axis=0) if pieces else None
        if vertices is not None and not len(vertices):
            vertices = None
        self._chrome_cache = (tuple(keys), vertices)
        return self._with_screen_overlays(vertices)

    def _with_screen_overlays(self, chrome: np.ndarray | None) -> np.ndarray | None:
        """Put the selection box over the chrome.

        Built every frame they exist and never cached with the panel: a label
        moves with the camera and the box with the pointer, which is exactly
        when the chrome's blocks are *not* rebuilt. Drawn as quads by the same
        painter as the panel (:mod:`.screen_overlays`), so every host shows
        them.

        Parameters
        ----------
        chrome : numpy.ndarray or None
            The panel's vertices.

        Returns
        -------
        numpy.ndarray or None
        """
        if self._select_rect is None:
            return chrome
        from emtk.quad_painter import QuadPainter
        from .screen_overlays import paint_select_rect

        # The 3-D labels moved to the renderer: they are scene
        # overlays, in every export and optionally depth-tested, not chrome.
        over = QuadPainter(scale=self._ratio())
        paint_select_rect(over, self._select_rect)
        pieces = [
            piece for piece in (chrome, over.vertices())
            if piece is not None and len(piece)
        ]
        return np.concatenate(pieces, axis=0) if pieces else None

    def _chrome_image(self) -> np.ndarray | None:
        """Labels, the traced frame and the selection box, as one image.

        Returns
        -------
        numpy.ndarray or None
            ``(h, w, 4)`` premultiplied RGBA, or ``None`` -- which is the usual
            answer, and the point.

        Notes
        -----
        What is left on the texture path after the panel moved to quads, and it
        is three things that genuinely are images or are drawn once: a
        ray-traced frame, the 3-D labels, and the rubber-band selection box.

        None of them is present in an ordinary frame, so an ordinary frame
        rasterises **nothing** on the CPU and uploads **nothing** -- where
        before it uploaded a viewport-sized image whenever the panel's timer
        expired, and every single frame if the scene had labels.
        """
        if self._ray_image is None:
            return None
        return self._composite_overlay()

    def _composite_overlay(self) -> np.ndarray | None:
        """Rasterise the three image-shaped overlays, if the host can.

        Returns
        -------
        numpy.ndarray or None
            ``(h, w, 4)`` uint8 premultiplied RGBA at device resolution, or
            ``None`` when there is nothing this host can draw.

        Notes
        -----
        The **labels** and the **selection box** genuinely need a painter --
        glyph rasterising and dashed strokes -- and a host with no toolkit has
        none, so they are still absent here.

        A **traced frame is not in that class**. It is already a finished image;
        putting it on screen is a scale and a blit, which NumPy does. Returning
        ``None`` for it too meant ``ray`` on the toolkit-free host traced the
        scene, wrote the PNG, reported success, and displayed nothing -- the
        image was stored on the renderer and no code path could ever draw it.
        """
        image = self._ray_image
        if image is None:
            return None
        rgba = _as_rgba_array(image)
        if rgba is None:
            return None

        width, height = max(int(self._width), 1), max(int(self._height), 1)
        out = np.zeros((height, width, 4), dtype=np.uint8)

        # `ray_image_rect` is in logical pixels, and this writes device pixels
        # directly, so it does the scaling itself.
        ratio = float(self._ratio()) if callable(getattr(self, "_ratio", None)) else 1.0
        ratio = ratio if ratio > 0 else 1.0
        rect = self.ray_image_rect()
        # The accessors of `Rect` are methods, not fields.
        rx, ry = int(rect.x() * ratio), int(rect.y() * ratio)
        rw, rh = int(rect.width() * ratio), int(rect.height() * ratio)
        if rw <= 0 or rh <= 0:
            return None

        # Aspect preserved and centred, exactly as `paint_ray_image` does it:
        # a traced frame stretched to the column is a different picture from
        # the one that was traced.
        src_h, src_w = rgba.shape[0], rgba.shape[1]
        scale = min(rw / src_w, rh / src_h)
        dst_w, dst_h = max(int(src_w * scale), 1), max(int(src_h * scale), 1)
        rows = np.minimum((np.arange(dst_h) / scale).astype(np.intp), src_h - 1)
        cols = np.minimum((np.arange(dst_w) / scale).astype(np.intp), src_w - 1)
        scaled = rgba[rows[:, None], cols[None, :]]

        x0 = rx + (rw - dst_w) // 2
        y0 = ry + (rh - dst_h) // 2
        # Clip rather than trust the arithmetic: a window smaller than the
        # traced image would otherwise raise from inside a paint pass.
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x0 + dst_w, width), min(y0 + dst_h, height)
        if sx1 <= sx0 or sy1 <= sy0:
            return None
        out[sy0:sy1, sx0:sx1] = scaled[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
        return out

    def _label_size(self) -> float:
        """Point size for 3-D labels -- PyMOL's ``label_size``.

        Returns
        -------
        float
        """
        from ..core.settings.config import _DISPLAY_CONFIG
        from ..ui.gui_state import DEFAULT_LABEL_SIZE

        try:
            cfg = _DISPLAY_CONFIG.get("label", {}) or {}
            return float(cfg.get("size", DEFAULT_LABEL_SIZE))
        except Exception:
            return DEFAULT_LABEL_SIZE

    # -- the traced frame ----------------------------------------------------

    def scene_pixel_size(self) -> tuple[int, int]:
        """The size ``ray`` traces at when given none.

        The *scene column*, not the whole surface: the panel owns a column and
        the sequence viewer a band, so tracing the full size traces a wider
        field than the viewport shows -- measured once at 59 % of the image width
        against the viewport's 70 %, and shifted right, because the viewport
        centres the scene in its column while the trace centred it in the image.
        PyMOL has the same rectangle and the same rule.

        Device pixels rather than logical ones, so a default trace and a
        screenshot of the same window come out the same size on a retina
        display, where they otherwise differ by a factor of two.

        Returns
        -------
        tuple of int
        """
        ratio = self._ratio()
        return (
            max(int(round(self.scene_width() * ratio)), 1),
            max(int(round(self.scene_height() * ratio)), 1),
        )

    def scene_rect(self) -> tuple[int, int, int, int]:
        """Where a traced frame is shown, as ``(x, y, width, height)``.

        Returns
        -------
        tuple of int
        """
        return (
            int(self.scene_origin_x()),
            int(self.scene_origin_y()),
            int(self.scene_width()),
            int(max(self.scene_height(), 1)),
        )

    def ray_image_rect(self) -> Rect:
        """Where a traced frame is shown: the scene column, under the strip.

        Exposed rather than computed inline so the containment can be asserted
        exactly. A pixel probe cannot: the panel's background is semi-transparent
        and would darken an out-of-bounds image rather than replace it.

        Returns
        -------
        Rect
        """
        return Rect(*self.scene_rect())

    def show_ray_image(self, image) -> bool:
        """Display a traced frame over the scene, keeping the chrome.

        Over the *scene column only*, which is the whole point: a traced image
        stretched across the surface puts the picture where the chrome goes, and
        the panel is what tells you which object you are looking at.

        Parameters
        ----------
        image : object
            An image the host's overlay path can blit.

        Returns
        -------
        bool
            Whether an image was taken.
        """
        if image is None or (hasattr(image, "isNull") and image.isNull()):
            return False
        self._ray_image = image
        self._ray_image_progressive = False
        self.update()
        return True

    def clear_ray_image(self) -> bool:
        """Drop the traced frame and go back to the live view.

        Returns
        -------
        bool
            Whether there was one to drop.
        """
        progressive = self.__dict__.get("_progressive")
        showing = progressive is not None and progressive.showing
        if progressive is not None:
            # An interaction: start the progressive mean over.
            progressive.reset()
        if self._ray_image is None and not showing:
            return False
        self._ray_image = None
        self._ray_image_progressive = False
        self.update()
        return True

    def get_background_image(self):
        """The backdrop source the viewer last set, if any."""
        return self._background_source

    def set_background_image(self, source) -> None:
        """Record a backdrop behind the molecule.

        Parameters
        ----------
        source : str, numpy.ndarray or None
            A name from :data:`~.backdrop.BACKDROPS`, a path, an image already
            in hand, or ``None`` / ``"off"`` to clear it.

        Raises
        ------
        ValueError
            If a path was given and cannot be read -- a background that silently
            does not appear is indistinguishable from one that is not supported.

        Notes
        -----
        A path is decoded here, into an ``(H, W, 4)`` uint8 array, so a refused
        file is refused on every host rather than only where a toolkit's image
        reader was at hand; a named backdrop is generated at paint time. The
        source is recorded only once it has resolved: recording it first left a
        refused path as the reported background, so ``bg_image`` named a
        picture that never loaded.
        """
        image = None
        if source is None or (
            isinstance(source, str) and source.strip().lower() in ("", "off", "none")
        ):
            image = None
        elif isinstance(source, np.ndarray):
            image = _rgba_image(source)
        elif isinstance(source, str):
            from ..render.backdrop import BACKDROPS  # noqa: PLC0415

            if source.strip().lower() not in BACKDROPS:
                image = _read_rgba_image(source)
        self._background_source = source
        self._background_image = image
        self.update()

    # -- the ground grid -----------------------------------------------------

    def _build_grid_draw_data(self, radius: float):
        """Build the ground grid as line geometry, or ``None`` if degenerate.

        The spacing is derived from the extent rather than taken as an absolute.
        ``grid.spacing`` is 1.0 in *scene* units while a protein's radius is a
        couple of hundred, so a fixed spacing draws ~415 lines each way: an
        aliased grey sheet that buries the molecule instead of a reference plane
        behind it.

        Parameters
        ----------
        radius : float
            The scene's radius.

        Returns
        -------
        PackedGeometry or None
        """
        from ..render.pack import PackedGeometry

        half = max(float(self._grid[0]), float(radius) * 1.2)
        spacing = max(
            float(self._grid[1]), 2.0 * half / float(max(1, self.GRID_LINES_ACROSS))
        )
        if spacing <= 0.0:
            return None
        lines = []
        n = int(math.ceil(half / spacing))
        for i in range(-n, n + 1):
            x = i * spacing
            lines.append([[x, -half, 0.0], [x, half, 0.0]])
            lines.append([[-half, x, 0.0], [half, x, 0.0]])
        if not lines:
            return None
        positions = np.asarray(lines, dtype=np.float32).reshape(-1, 3)
        # Faint: it is a reference, not a subject. At full strength a grid drawn
        # across the molecule competes with it for attention.
        colors = np.tile(
            np.array([0.55, 0.55, 0.55, 0.5], dtype=np.float32), (positions.shape[0], 1)
        )
        return PackedGeometry(
            kind="line", positions=positions, colors=colors, meta={"width": 1.0}
        )

    # -- the frame -----------------------------------------------------------

    def _context_menu_target(self, x: float, y: float) -> str:
        """What a right-click in the scene should act on.

        The object under the cursor when there is one, so the menu addresses
        what was clicked; `sele` otherwise, which is what the object list's own
        `sele` row addresses and is never empty of meaning.

        Parameters
        ----------
        x, y : float
            Where the click landed, in logical pixels.

        Returns
        -------
        str
        """
        controller = self._controller
        if controller is None:
            return "sele"
        try:
            objects = controller.list_objects()
        except Exception:
            objects = []
        if not objects:
            return "sele"
        try:
            active = controller.get_active_object_id()
        except Exception:
            active = None
        for entry in objects:
            if str(entry.get("id")) == str(active):
                from ..ui.menus.objects import quote_selection_name

                return quote_selection_name(str(entry.get("name") or active))
        return "sele"

    def project_to_screen(self, points):
        """Project scene points to viewport pixels; see :class:`CameraState`.

        Inherited unchanged, and that is worth stating: :meth:`scene_width` and
        :meth:`scene_height` report *logical* pixels, so the shared projection
        already speaks the same units as a pointer event and a painter. Mixing
        in the surface's device pixels here is a factor of two on a retina
        display -- the difference between hitting an atom and hitting the one
        beside it.

        Parameters
        ----------
        points : numpy.ndarray
            ``(n, 3)`` positions in scene space.

        Returns
        -------
        tuple of numpy.ndarray
        """
        return CameraState.project_to_screen(self, points)

    # -- picking in the live stereo modes -------------------

    def _stereo_eye_at(self, x: float, y: float):
        """``(view state, (ox, oy, w, h), aspect)`` of the eye whose half holds
        ``(x, y)`` -- logical pixels -- in ``camera sbs|tb``; ``None`` otherwise.

        The same eyes the frame draws (`render/stereo_live.py`): the toe-in
        pair of :func:`~chimol.render.stereo.eye_states` with the same default
        separation and convergence, each projected for its own texture's aspect
        and laid into its half of the scene column. An anaglyph overlays both
        eyes on the whole column, so a click there is the mono camera's.
        """
        stereo = self._stereo_arguments()
        if not stereo or stereo.get("mode") not in ("sbs", "tb"):
            return None
        from ..core.camera.view_state import unpack_view_state  # noqa: PLC0415
        from ..render.stereo import eye_states  # noqa: PLC0415
        from ..render.stereo_live import eye_size  # noqa: PLC0415

        state = self.get_view_state()
        vs = unpack_view_state(state)
        conv = float(stereo.get("convergence") or 0.0)
        conv = conv if conv > 0 else float(vs.distance)
        sep = float(stereo.get("separation") or 0.0)
        sep = sep if sep > 0 else conv / 30.0
        left, right = eye_states(state, sep, conv)
        _vx, _vy, vw, vh = self._scene_viewport()
        ew, eh = eye_size(stereo["mode"], vw, vh)
        ox, oy = float(self.scene_origin_x()), float(self.scene_origin_y())
        w, h = float(max(self.scene_width(), 1)), float(max(self.scene_height(), 1))
        if stereo["mode"] == "sbs":
            first = float(x) < ox + 0.5 * w
            rect = (ox if first else ox + 0.5 * w, oy, 0.5 * w, h)
        else:
            first = float(y) < oy + 0.5 * h
            rect = (ox, oy if first else oy + 0.5 * h, w, 0.5 * h)
        return (left if first else right), rect, ew / max(eh, 1)

    @staticmethod
    def _eye_mvp(state, aspect: float) -> np.ndarray:
        """The projection the eye renderer draws ``state`` with."""
        from ..core.camera.view_state import unpack_view_state  # noqa: PLC0415
        from ..render.wgpu_backend import orthographic, perspective, view_matrix  # noqa: PLC0415

        vs = unpack_view_state(state)
        view = view_matrix(vs.rotation, np.asarray(vs.target, dtype=float), vs.distance, vs.shift)
        if getattr(vs, "orthoscopic", False):
            proj = orthographic(vs.fov, aspect, max(vs.near, 1e-3), vs.far, vs.distance)
        else:
            proj = perspective(vs.fov, aspect, max(vs.near, 1e-3), vs.far)
        return np.asarray(proj @ view, dtype=float)

    def project_to_screen_at(self, points, at):
        """:meth:`project_to_screen` for a click at ``at``: in ``camera sbs|tb``
        through the camera of the eye the click is in, into that eye's half."""
        eye = self._stereo_eye_at(*at) if at is not None else None
        if eye is None:
            return self.project_to_screen(points)
        state, (ox, oy, w, h), aspect = eye
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
            empty = np.zeros(0, dtype=float)
            return empty, empty, np.zeros(0, dtype=bool)
        clip = np.column_stack([pts, np.ones(len(pts))]) @ self._eye_mvp(state, aspect).T
        wc = clip[:, 3]
        visible = np.isfinite(wc) & (wc > 1e-9)
        ndc = np.zeros((len(pts), 2), dtype=float)
        ndc[visible] = clip[visible, :2] / wc[visible, None]
        sx = ox + (ndc[:, 0] * 0.5 + 0.5) * w
        sy = oy + (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * h
        return sx, sy, visible

    def unproject_to_ray(self, x: float, y: float):
        """:meth:`CameraState.unproject_to_ray`, through the clicked eye in ``camera sbs|tb``."""
        eye = self._stereo_eye_at(x, y)
        if eye is None:
            return CameraState.unproject_to_ray(self, x, y)
        state, (ox, oy, w, h), aspect = eye
        ndc = np.array([(float(x) - ox) / w * 2.0 - 1.0, 1.0 - (float(y) - oy) / h * 2.0])
        try:
            inverse = np.linalg.inv(self._eye_mvp(state, aspect))
        except np.linalg.LinAlgError:        # pragma: no cover - degenerate
            return None

        def _at(z: float) -> np.ndarray:
            p = inverse @ np.array([ndc[0], ndc[1], z, 1.0])
            return p[:3] / p[3]

        near, far = _at(-1.0), _at(1.0)
        direction = far - near
        length = float(np.linalg.norm(direction))
        if not np.isfinite(length) or length < 1e-12:
            return None
        return near, direction / length

    def _resolved_rig(self):
        """The configured light rig with the viewer's overrides applied.

        ``set_lighting`` speaks ChimeraX's names (``key_light_intensity`` and
        friends) and the rig uses its own, so the mapping happens once, here.

        Returns
        -------
        LightRig
        """
        from ..render.lighting import CHIMERAX_NAMES, resolve_light_rig

        rig = resolve_light_rig()
        overrides = {
            CHIMERAX_NAMES[name]: float(value)
            for name, value in self.lighting_parameters().items()
            if name in CHIMERAX_NAMES
        }
        return rig.replace(**overrides) if overrides else rig

    def export_camera(self, mode: str, width: int | None = None, height: int | None = None, *,
                      supersample: int = 3, transparent: bool = False,
                      separation: float = 0.0, convergence: float = 0.0) -> np.ndarray | None:
        """A picture through a camera mode (PRD-128 WP14; :mod:`chimol.render.stereo`).

        ``sbs``/``tb``/``anaglyph``: two eyes at ``width x height`` each
        (scene units for ``separation`` -- 0 is a thirtieth of the
        convergence distance -- and ``convergence``, 0 the centre of
        rotation); ``360``: an equirectangular panorama ``width`` wide, no
        figure overlays (they belong to one view, not to every face).
        ``mono`` is :meth:`export_image`.
        """
        from ..render import stereo

        state = self.get_view_state()
        if mode == "360":
            def face(view_state, size):
                return self.export_image(size, size, supersample=supersample,
                                         transparent=transparent, view_state=view_state,
                                         overlays=False)
            if getattr(self, "_gpu", None) is None:
                return None
            return stereo.equirectangular(face, state, int(width or 2048))
        if mode in stereo.STEREO_MODES:
            from ..core.camera.view_state import unpack_view_state

            vs = unpack_view_state(state)
            conv = float(convergence) if convergence and convergence > 0 else float(vs.distance)
            sep = float(separation) if separation and separation > 0 else conv / 30.0
            left_state, right_state = stereo.eye_states(state, sep, conv)
            left = self.export_image(width, height, supersample=supersample,
                                     transparent=transparent, view_state=left_state)
            right = self.export_image(width, height, supersample=supersample,
                                      transparent=transparent, view_state=right_state)
            if left is None or right is None:
                return None
            return stereo.compose(mode, left, right)
        return self.export_image(width, height, supersample=supersample, transparent=transparent)

    def export_image(self, width: int | None = None, height: int | None = None, *,
                     supersample: int = 3, transparent: bool = False,
                     max_tile: int | None = None, view_state=None,
                     overlays: bool = True) -> np.ndarray | None:
        """The scene as an image of any size; no chrome.

        ``width``/``height`` default to the scene column's size; one of them
        alone keeps its aspect. The framing is the window's -- same centre,
        same vertical field of view -- built for the image's own aspect.
        ``supersample`` averages that many squared sub-pixel samples (a box
        filter of a larger render); ``transparent`` gives RGBA with the
        background at alpha 0. Sizes past the device's texture limit are
        drawn in tiles. See :mod:`chimol.render.export`.

        Returns
        -------
        numpy.ndarray or None
            ``(height, width, 3)`` or ``(..., 4)`` uint8; ``None`` without a GPU.
        """
        from ..render.export import render_image

        if getattr(self, "_gpu", None) is None:
            return None
        vx, vy, vw, vh = self._scene_viewport()
        vw, vh = max(float(vw), 1.0), max(float(vh), 1.0)
        if width and not height:
            height = max(1, int(round(int(width) * vh / vw)))
        elif height and not width:
            width = max(1, int(round(int(height) * vw / vh)))
        width = int(width or round(vw))
        height = int(height or round(vh))
        scene = self._frame_scene()
        # Selection markers are the window's working state, not the figure:
        # `select site, ...; png fig.png` put a pink square on every selected
        # atom of the published image, while the ray tracer (which never drew
        # them) did not -- two exports of one view disagreeing.
        scene.objects = [o for o in scene.objects
                         if not (str(o.id) == "selection" or str(o.id).endswith(":selection"))]
        frame = dict(
            scene=scene,
            view_state=self.get_view_state() if view_state is None else list(view_state),
            background=self._background_rgb(),
            lighting=self._resolved_rig(),
            target_radius=self._target_radius,
            container=self._frame_container(),
            section=self._section,
            # The overlays laid out for the image as for the window: sizes
            # scale with the image's height over the scene column's.
            **(self._overlay_arguments(reference_height=vh) if overlays else {}),
        )
        from ..render.presets import apply_to_renderer

        volumes = list(getattr(self, "_volume", None) or [])

        def configure(renderer):
            apply_to_renderer(renderer)
            # The volumes ride along, as in `grab_image`.
            renderer.set_volumes(volumes)

        return render_image(self._gpu.device, frame, width, height,
                            supersample=supersample, transparent=transparent,
                            max_tile=max_tile, configure=configure)

    def grab_image(self, chrome: bool = True) -> np.ndarray:
        """Render the current view offscreen and return ``(h, w, 3)`` uint8.

        A window's own framebuffer cannot be read back portably, and a
        screenshot helper that pastes a widget grab captures the compositor's
        idea of the surface rather than the render. Re-rendering through the
        same code into an offscreen target gives the frame itself.

        Parameters
        ----------
        chrome : bool, optional
            Include the panel, the sequence strip and the labels -- i.e. produce
            what the window actually shows. The first version of this omitted
            them, which made a labels screenshot come back with the molecule and
            no labels: the feature looked unimplemented when only the grab was
            incomplete. Pass ``False`` for the bare molecule, which is what a
            comparison against the OpenGL baseline's scene column wants.

        Returns
        -------
        numpy.ndarray or None
            ``None`` when this canvas has no GPU of its own to render with --
            the page's scene sink draws in JavaScript -- which callers already
            treat as "no frame". It used to raise ``AttributeError`` there, and
            `movie` on a page answered with that Python message.
        """
        from ..render.wgpu_backend import WgpuMeshRenderer

        if getattr(self, "_gpu", None) is None:
            return None
        offscreen = WgpuMeshRenderer(
            self._gpu.width, self._gpu.height, device=self._gpu.device
        )
        offscreen.share_ui_atlas(self._gpu)
        # The volumes (containers and, PRD-128 WP12, in-memory maps on the
        # raymarch) live on the window's renderer; a grab drawn without them
        # was a picture of the scene with its densities missing.
        offscreen.set_volumes(list(getattr(self, "_volume", None) or []))
        return offscreen.render(
            self._frame_scene(),
            self.get_view_state(),
            background=self._background_rgb(),
            lighting=self._resolved_rig(),
            target_radius=self._target_radius,
            viewport=self._scene_viewport() if chrome else None,
            overlay=self._chrome_image() if chrome else None,
            # The panel is quads now, and they arrive through `chrome`, not
            # through `overlay`. Omitting them here made every headless grab
            # come back with the molecule and no panel -- the same failure this
            # method's own docstring describes for labels, one port later.
            chrome=self._chrome_quads() if chrome else None,
            # The section planes: a grab of a cut model came back uncut,
            # because only the window's frame passed them (PRD-128 WP9 found it).
            section=self._section,
            # The figure overlays and 3-D labels are the scene's, not the
            # chrome's: a `png` (which grabs with `chrome=False`) carries them.
            **self._overlay_arguments(),
        )

    def with_figure(self, image: np.ndarray) -> np.ndarray:
        """``image`` (a traced picture) with the figure overlays and 3-D labels on it."""
        from ..render.figure import composite

        arr = np.asarray(image)
        return composite(arr, self.figure_layer(arr.shape[1], arr.shape[0]))

    def figure_layer(self, width: int, height: int, *, max_tile: int | None = None
                     ) -> np.ndarray | None:
        """The figure overlays and 3-D labels alone, ``(h, w, 4)`` premultiplied RGBA.

        What `ray` lays over its traced image: the same layout
        as `export_image` at that size, over a transparent target; the scene is
        drawn only for the labels' occlusion depth. ``None`` with nothing to
        draw or without a GPU.

        Past the device's texture size (or ``max_tile``) the layer is drawn
        in tiles, each an off-axis window of the whole image -- `png`'s tiling
        (`render/export.py`). It used to give up there, so a traced image
        larger than the GPU's limit was saved without its overlays.
        """
        from ..render.export import TILE_CAP, max_texture_side, window_matrix
        from ..render.figure import is_empty
        from ..render.wgpu_backend import WgpuMeshRenderer

        if getattr(self, "_gpu", None) is None:
            return None
        if is_empty(self._figure) and not self._labels:
            return None
        width, height = max(int(width), 1), max(int(height), 1)
        limit = int(max_tile or min(max_texture_side(self._gpu.device), TILE_CAP))
        vh = max(float(self._scene_viewport()[3]), 1.0)
        scene = self._frame_scene()
        state = self.get_view_state()
        out = np.zeros((height, width, 4), dtype=np.uint8)
        renderers: dict = {}
        for y0 in range(0, height, limit):
            th = min(limit, height - y0)
            for x0 in range(0, width, limit):
                tw = min(limit, width - x0)
                renderer = renderers.get((tw, th))
                if renderer is None:
                    renderer = renderers[(tw, th)] = WgpuMeshRenderer(
                        tw, th, device=self._gpu.device)
                    renderer.share_ui_atlas(self._gpu)
                    renderer.antialias = "off"
                    renderer.__dict__["_overlay_layer_only"] = True
                renderer.__dict__["_export_frame"] = {
                    "aspect": width / height, "height": height,
                    "post": window_matrix(width, height, x0, y0, tw, th),
                    "tile": (x0, y0, width, height),
                }
                tile = renderer.render(
                    scene, state,
                    background=(0.0, 0.0, 0.0),
                    lighting=self._resolved_rig(),
                    target_radius=self._target_radius,
                    container=self._frame_container(),
                    section=self._section,
                    keep_alpha=True,
                    **self._overlay_arguments(reference_height=vh),
                )
                out[y0:y0 + th, x0:x0 + tw] = np.asarray(tile)[:th, :tw]
        return out

    def _frame_scene(self):
        """The packed scene this frame draws, grid included.

        Returns
        -------
        PackedScene
        """
        from ..render.pack import PackedScene

        base = self._packed
        return PackedScene(
            objects=list(self._draw_data),
            center=base.center if base is not None else np.zeros(3, dtype=np.float32),
            # The float64 anchor comes with it. Rebuilding the packed scene per
            # frame and leaving this at its default put the live host's anchor
            # back at the origin -- the camera-relative precision of PRD-103
            # Phase A, packed in and then dropped one function later.
            center_f64=(
                base.center_f64 if base is not None else np.zeros(3, dtype=np.float64)
            ),
            radius=base.radius if base is not None else 1.0,
        )

    # -- pointer -------------------------------------------------------------

    def _action_for(self, button: int, modifiers: int) -> str:
        """What this button and these modifiers do, per the mode table.

        Asked of the same table the mouse-mode block on screen draws, so what
        the panel promises and what the mouse does cannot drift apart. Deriving
        it here instead is how the block came to advertise a subtract-box that
        panned the camera.

        Parameters
        ----------
        button : int
            One of :mod:`emtk.events`' ``*_BUTTON`` constants.
        modifiers : int
            A mask of its ``*_MODIFIER`` constants.

        Returns
        -------
        str
        """
        from ..ui.input.mouse_modes import action_of

        try:
            return action_of(self._internal_gui.mouse_mode, button, modifiers)
        except Exception:
            return "none"

    def _start_box_drag(self, x: float, y: float, button: int, modifiers: int) -> bool:
        """Begin a selection box if this press is bound to one.

        Shared by every button, because which button carries a box is the mode
        table's business, not the handler's: ``+Box`` is shift-left, ``-Box`` is
        shift-middle in the three-button modes and shift-right in the
        two-button ones.

        Parameters
        ----------
        x, y : float
            Where the press landed.
        button : int
            The button pressed.
        modifiers : int
            The modifiers held.

        Returns
        -------
        bool
            Whether a box was started.
        """
        action = self._action_for(button, modifiers)
        if action not in self._BOX_ACTIONS:
            return False
        self._drag_selecting = True
        self._drag_start = (x, y)
        self._drag_modifiers = modifiers
        self._drag_action = action
        self._drag_button = button
        self._select_rect = Rect(x, y, 1.0, 1.0)
        self.update()
        return True

    def _end_box_drag(self, x: float, y: float, button: int, modifiers: int) -> None:
        """Apply the dragged box and clear it, whatever it ended up enclosing.

        Parameters
        ----------
        x, y : float
            Where the release landed.
        button : int
            The button released.
        modifiers : int
            The modifiers held at release.
        """
        rect = self._select_rect
        self._select_rect = None
        self._drag_selecting = False
        self._drag_start = None
        self._drag_button = NO_BUTTON
        self.update()
        if self._controller is None:
            self._drag_action = None
            return
        if rect is not None and rect.width() > 2 and rect.height() > 2:
            self._controller.handle_rect_selection(
                rect, self._drag_modifiers, self._drag_action
            )
        elif self._drag_action is not None:
            # A box that was never dragged is a **click**, and it has to act
            # like one: ctrl-shift-left is `Sele`, so the press claims it as a
            # rubber band, and a plain ctrl-shift *click* -- which is how anyone
            # coming from PyMOL selects a residue -- then falls through a
            # zero-size rectangle and does nothing at all.
            self._controller.handle_mouse_click(
                PointerEvent(x, y, button=button, modifiers=modifiers),
                self._drag_action,
            )
        self._drag_action = None

    # -- the router: one capture slot, the camera underneath ------------------

    def _camera_event(self, ev: Event) -> Verdict:
        """The router's fallthrough: what the layers left for the scene itself.

        The camera is not a layer -- it is what is *behind* every layer, which
        is exactly what a fallthrough is. Keeping it here rather than at the
        bottom of the stack also keeps the answer to "did anything take this?"
        honest: a camera that consumed everything would make every gesture look
        handled.
        """
        if ev.kind == "press":
            took = self._camera_press(ev.x, ev.y, ev.button, ev.modifiers)
        elif ev.kind == "move":
            took = self._camera_move(ev.x, ev.y, ev.buttons, ev.modifiers)
        elif ev.kind == "release":
            took = self._camera_release(ev.x, ev.y, ev.button, ev.modifiers)
        else:
            return Pass
        return Consumed if took else Pass

    @property
    def _gui_grab(self) -> bool:
        """Whether the chrome holds the pointer -- a view of the capture slot.

        It used to *be* the answer, a boolean set and cleared in five places
        alongside the chrome's own ten drag flags and a widget's ``_held``.
        Now there is one slot (:class:`~emtk.router.Router`) and this
        reads it, so the three layers can no longer disagree about who has the
        pointer. Kept as a name because it is the question the browser probes
        ask.
        """
        return self._chrome_layer.captured

    @_gui_grab.setter
    def _gui_grab(self, value: bool) -> None:
        if value:
            self._chrome_layer.grab()
        else:
            self._chrome_layer.let_go()

    def on_pointer_press(
        self,
        x: float,
        y: float,
        button: int,
        modifiers: int = NO_MODIFIER,
        double: bool = False,
    ) -> bool:
        """Route a press: the panel first, then the mode table.

        The panel is offered it *first*: otherwise a click meant for a menu
        also starts rotating the molecule, and the model spins away under
        the menu that just opened. "First, then" is the router's job now
        (:mod:`chimol.viewport.chrome_layer`): the chrome is the layer, the
        camera is what the chrome falls through to, and whichever of them takes
        the press holds the pointer until its own release.

        Parameters
        ----------
        x, y : float
            Where the press landed, in logical pixels.
        button : int
            One of the ``*_BUTTON`` constants.
        modifiers : int, optional
            A mask of the ``*_MODIFIER`` constants.
        double : bool, optional
            Whether this is the second press of a double click. The panel opens
            its menus on one (`DblClk Menu` in the mouse-mode block); dropping
            the flag leaves every menu in the panel unreachable while single
            clicks keep working, so the panel looks alive and inert.

        Returns
        -------
        bool
            Whether the press was consumed.
        """
        return self.router.dispatch(Event(
            "press",
            float(x),
            float(y),
            button=button,
            modifiers=modifiers,
            clicks=2 if double else 1,
        )) is Consumed

    def _hover_voxel_readout(self, x: float, y: float):
        """Vaa3D's pixel inspector: the voxel under the pointer, or ``None``.

        Asked only on a hover that missed the chrome, with a volume open --
        the readout is a *status* line, not a cursor adornment, and a move
        that is dragging something has better things to say.
        """
        volumes = getattr(self, "_volume", None) or []
        if not volumes:
            return None
        readout = getattr(self._controller, "voxel_readout", None)
        if not callable(readout):
            return None
        try:
            return readout(float(x), float(y))
        except Exception:  # noqa: BLE001 - a readout is never worth a crash
            return None

    def _set_voxel_readout(self, text) -> None:
        """Publish the readout once per change (no redraw churn on equals)."""
        if text == getattr(self, "_voxel_readout_text", None):
            return
        self._voxel_readout_text = text
        set_info = getattr(self._controller, "set_system_info_text", None)
        if callable(set_info):
            try:
                set_info(text or "")
            except Exception:  # noqa: BLE001
                pass

    def _wizard_gesture(self, phase: str, x: float, y: float, button: int,
                        modifiers: int) -> bool:
        """Offer a pointer gesture to the running wizard, if it takes them.

        Wizards historically received **atom picks only** -- a press that
        hit no atom was silence. A landmark, a ROI corner and a free draw
        need the pointer itself, so a wizard may define
        ``on_gesture(phase, x, y, button, modifiers) -> consumed`` and the
        canvas routes press/move/release to it before the mouse-mode table,
        on every host (the canvas is the one place all hosts' events meet).
        """
        wizard = getattr(self._controller, "wizard", None)
        handler = getattr(wizard, "on_gesture", None)
        if not callable(handler):
            return False
        try:
            return bool(handler(phase, float(x), float(y), int(button),
                                int(modifiers)))
        except Exception:  # noqa: BLE001 - a wizard bug is not a crash
            logger.warning("wizard gesture failed", exc_info=True)
            return False

    def _camera_press(
        self, x: float, y: float, button: int, modifiers: int = NO_MODIFIER
    ) -> bool:
        """A press no layer wanted: the mouse-mode table's, or a click to come.

        The router's fallthrough for a press. Returns whether it acted.
        """
        gui = self._internal_gui
        # A wizard that listens for gestures owns the pointer until its
        # release -- the ROI box and the landmark placement are draws, not
        # clicks, and a draw that also rotated the camera is both.
        if gui is None or not gui.wants(float(x), float(y)):
            if self._wizard_gesture("press", x, y, button, modifiers):
                self._wizard_gesturing = True
                return True
        # About to move the camera or pick, so a traced still stops being true.
        if gui is None or not gui.wants(float(x), float(y)):
            self.clear_ray_image()

        # A right-click on the scene opens the object menus at the cursor --
        # the block's `SnglClk` row reads `R  Menu`. On **release**, not here:
        # opening it on the press grabbed the pointer, so the same row's drag
        # cell (`MovZ`) never ran and right-dragging did nothing at all. The
        # block promised both and delivered one.
        #
        # Only when the cell names no click of its own: the block's `SnglClk`
        # row is per-modifier, and ctrl-right is `Pk1` there, not the menu. A
        # menu pending on *every* right press swallows those cells at release,
        # which is the same "one row, one cell delivered" bug one level down.
        if (
            gui is not None
            and button == RIGHT_BUTTON
            and not self._names_a_click(button, modifiers)
        ):
            self._right_menu_pending = (float(x), float(y))

        if button == RIGHT_BUTTON:
            # The right button carries a box too -- `-Box` is shift-right in the
            # two-button modes -- so the table is asked before the press is
            # deferred, or that cell of the block names a gesture nothing starts.
            if self._start_box_drag(x, y, button, modifiers):
                return True
            # Defer: a right *drag* moves in z, a right *click* is a click.
            self._last_pos = (x, y)
            self._press_pos = (x, y)
            self._press_mods = modifiers
            self._press_button = button
            self._gesture_action = self._action_for(button, modifiers)
            return True

        if button in (LEFT_BUTTON, MIDDLE_BUTTON):
            action = self._action_for(button, modifiers)
            if action == "move":
                self._panning = True
                self._last_pos = (x, y)
                return True
            if self._start_box_drag(x, y, button, modifiers):
                return True
            # A non-box press is a candidate click, or the start of a drag that
            # rotates. PyMOL decides on *release*: a press that never dragged
            # fires the `single_*` cell, so the click action and the drag action
            # can differ.
            self._press_pos = (x, y)
            self._press_mods = modifiers
            self._press_button = button
            self._last_pos = (x, y)
            # What the *table* says this gesture does. Without it the move
            # handler had only the button to go on and guessed: pan if it had
            # been told to pan, dolly for the right button, and **orbit for
            # everything else** -- so every cell that was not `move` silently
            # rotated the camera. `movo` (move object, shift+middle) was
            # reported as "moving of objects does not work"; it was rotating
            # the view instead.
            self._gesture_action = action
            return True

        self._last_pos = (x, y)
        return False

    def on_pointer_move(
        self, x: float, y: float, buttons: int = NO_BUTTON, modifiers: int = NO_MODIFIER
    ) -> bool:
        """Drag the box, the panel, or the camera -- whatever the press began.

        Keyed on what the press decided rather than re-derived from the button:
        deriving it here is what once made ctrl-left rotate when the mode table
        said pan.

        Parameters
        ----------
        x, y : float
            The pointer's position, in logical pixels.
        buttons : int, optional
            Mask of the buttons currently held; zero for a hover.
        modifiers : int, optional
            A mask of the ``*_MODIFIER`` constants.

        Returns
        -------
        bool
            Whether the move was consumed.
        """
        gui = self._internal_gui
        if gui is not None and self.router.capturer is None:
            # Hover, which the chrome tracks across the *whole* surface -- so it
            # is not the layer's answer to a move but a step before the routing:
            # sliding off a menu bar has to reach the chrome even where the
            # chrome would decline a click.
            if not buttons:
                if gui.mouse_move(float(x), float(y)):
                    self.update()
                if gui.wants(float(x), float(y)):
                    self._set_voxel_readout(None)
                    return True
                self._set_voxel_readout(
                    self._hover_voxel_readout(x, y))
            elif gui.has_menu():
                # An open menu owns the pointer. Rotating the molecule under it
                # is never what a drag across a menu meant.
                return True
        return self.router.dispatch(Event(
            "move", float(x), float(y), buttons=buttons, modifiers=modifiers,
        )) is Consumed

    def _camera_move(
        self, x: float, y: float, buttons: int = NO_BUTTON, modifiers: int = NO_MODIFIER
    ) -> bool:
        """A move nobody holds the pointer for: the box, or the camera.

        The router's fallthrough for a move. Returns whether it acted.
        """
        if getattr(self, "_wizard_gesturing", False):
            if self._wizard_gesture("move", x, y, buttons, modifiers):
                self.update()
                return True
            self._wizard_gesturing = False       # the wizard let go mid-draw

        if self._drag_selecting and self._drag_start is not None:
            self._select_rect = Rect.from_corners(
                self._drag_start[0], self._drag_start[1], x, y
            )
            self.update()
            return True

        if self._last_pos is None or not buttons:
            return False
        last_x, last_y = self._last_pos
        if not self._apply_drag(last_x, last_y, x, y, buttons):
            return False
        self._last_pos = (x, y)
        self.update()
        return True

    #: Drag actions and what each does to the scene. Written out because the
    #: mouse-mode block *promises* every one of these, and a promise nothing
    #: implements is worse than a cell left blank -- the previous handler had
    #: three outcomes and fell through to `orbit`, so eight of the twelve cells
    #: in each mode rotated the camera whatever they claimed.
    _CAMERA_DRAGS = frozenset({"rota", "rotl", "rotv"})
    _PAN_DRAGS = frozenset({"move", "movl", "movv"})
    _ZOOM_DRAGS = frozenset({"movz", "mvzl", "mvvz"})
    _OBJECT_ROTATE = frozenset({"roto"})
    _OBJECT_MOVE = frozenset({"movo", "mova"})
    _OBJECT_ZOOM = frozenset({"mvoz"})
    _CLIP_DRAGS = frozenset({"clip"})

    def _drag_section(self, dy: float) -> bool:
        """Slide the section plane along its own normal; False when none is up.

        Scaled by the camera's distance, so the cut travels the same fraction
        of the screen whether you are looking at a whole cell or at one
        protein -- a fixed step in angstroms is unusable at both ends of a
        thousandfold zoom.
        """
        planes = getattr(self, "_section", None)
        if not planes:
            return False
        controller = self._controller
        push = getattr(controller, "update_section", None) if controller else None
        if not callable(push):
            return False
        # The drag moves the *first* plane -- the one the panel calls active.
        plane = planes[0]
        try:
            # Slot 11 is PyMOL's camera distance, stored *negative*.
            reach = float(self.get_view_state()[11])
        except Exception:  # noqa: BLE001 - no camera yet
            reach = 1.0
        step = -dy * max(abs(reach), 1e-6) * 0.002
        # `d` is the plane's offset along its own normal, so moving the cut is
        # just adding to it.
        try:
            push(0, (plane[0], plane[1], plane[2], plane[3] + step))
        except Exception:  # noqa: BLE001 - the plane went away mid-drag
            return False
        return True

    def _apply_drag(self, last_x, last_y, x, y, buttons) -> bool:
        """Apply one step of the gesture the press resolved. Returns whether it acted.

        Dispatched on the **action**, not the button, which is what the mouse
        block already tells the user it does.
        """
        action = str(getattr(self, "_gesture_action", "") or "")
        dx, dy = x - last_x, y - last_y

        if self._panning or action in self._PAN_DRAGS:
            ratio = self._ratio()
            self.pan(dx * ratio, dy * ratio)
            return True
        if action in self._ZOOM_DRAGS or (not action and buttons & RIGHT_BUTTON):
            self._right_dragged = True
            self.dolly(WHEEL_STEP ** (dy / 40.0))
            return True
        if action in self._OBJECT_MOVE:
            return self._drag_object_in_plane(dx, dy)
        if action in self._OBJECT_ZOOM:
            return self._drag_object_in_depth(dy)
        if action in self._OBJECT_ROTATE:
            return self._drag_object_rotation(dx, dy)
        if action in self._CLIP_DRAGS:
            # **With a section plane up, this drag moves the section**; without
            # one it is the slab drag (the reference viewer's `cButModeClipNF`
            # slot). Reusing the binding rather than inventing a mode is
            # deliberate: the mouse tables here keep the shared contract, a new ring
            # would have to be maintained against them, and "the clip drag
            # clips" is what someone already expects this cell to do.
            if self._drag_section(dy):
                return True
            moved = False
            if hasattr(self, "move_slab"):
                moved = bool(self.move_slab(-dy / 20.0, dolly=False))
            return moved
        if action in self._CAMERA_DRAGS or not action:
            self.orbit((last_x, last_y), (x, y))
            return True
        # A cell this viewer has no subsystem for says so, once, rather than
        # doing nothing indistinguishable from being broken.
        note = self._UNIMPLEMENTED_ACTIONS.get(action)
        if note is not None:
            note = tr(note)
            if self._internal_gui is not None and self._internal_gui.status_text != note:
                self._internal_gui.status_text = note
            return False
        # The rest are picks and clicks rather than drags -- `pkat`, `pk1`,
        # `orig`, `+/-` -- and doing *nothing* on a drag is right: silently
        # orbiting instead is what made them look implemented. They fire on
        # release, through `_handle_click`.
        return False

    def _active_entry(self):
        """The object a manipulation gesture acts on, or ``None``."""
        viewer = self._controller
        objects = getattr(viewer, "objects", None)
        if not objects:
            return None
        try:
            return objects.get(viewer.get_active_object_id())
        except Exception:  # noqa: BLE001
            return None

    def _drag_object_in_plane(self, dx: float, dy: float) -> bool:
        """Move the active object across the screen, in scene units."""
        entry = self._active_entry()
        if entry is None:
            return False
        scale = self._scene_units_per_pixel()
        # Screen right and up, expressed in the scene: the camera's own axes,
        # so a drag moves the object the way the pointer went whatever the
        # view is.
        rotation = np.asarray(getattr(self, "_rotation", np.eye(3)), dtype=float)
        right, up = rotation[0], rotation[1]
        shift = right * (dx * scale) - up * (-dy * scale)
        try:
            self._controller.apply_transform_to_object(
                np.eye(3), shift, object_id=entry.object_id
            )
        except Exception:  # noqa: BLE001 - a viewer that cannot move objects
            return False
        return True

    def _drag_object_in_depth(self, dy: float) -> bool:
        """Move the active object toward or away from the camera."""
        entry = self._active_entry()
        if entry is None:
            return False
        rotation = np.asarray(getattr(self, "_rotation", np.eye(3)), dtype=float)
        forward = rotation[2]
        shift = forward * (dy * self._scene_units_per_pixel())
        try:
            self._controller.apply_transform_to_object(
                np.eye(3), shift, object_id=entry.object_id
            )
        except Exception:  # noqa: BLE001
            return False
        return True

    def _drag_object_rotation(self, dx: float, dy: float) -> bool:
        """Rotate the active object about its own centre, screen-wise."""
        entry = self._active_entry()
        if entry is None:
            return False
        rotation = np.asarray(getattr(self, "_rotation", np.eye(3)), dtype=float)
        axis = rotation[1] * dx + rotation[0] * dy
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-9:
            return False
        axis = axis / norm
        angle = np.radians(float(np.hypot(dx, dy)) * 0.5)
        cross = np.array([[0.0, -axis[2], axis[1]],
                          [axis[2], 0.0, -axis[0]],
                          [-axis[1], axis[0], 0.0]])
        matrix = (np.eye(3) + np.sin(angle) * cross
                  + (1.0 - np.cos(angle)) * (cross @ cross))
        centre = np.asarray(getattr(entry.state, "center", np.zeros(3)), dtype=float)
        try:
            self._controller.apply_transform_to_object(
                matrix, centre - matrix @ centre, object_id=entry.object_id
            )
        except Exception:  # noqa: BLE001
            return False
        return True

    def _scene_units_per_pixel(self) -> float:
        """How far a pixel of pointer motion is, in scene units, at the target.

        From the camera's own geometry rather than a constant, so an object
        keeps up with the pointer at any zoom -- a fixed step drifts behind
        when zoomed out and races ahead when zoomed in.
        """
        height = max(float(self.scene_height() or 1), 1.0)
        distance = float(getattr(self, "_distance", 1.0) or 1.0)
        fov = float(getattr(self, "_fov", 20.0) or 20.0)
        return 2.0 * distance * float(np.tan(np.radians(fov) * 0.5)) / height

    def on_pointer_release(
        self, x: float, y: float, button: int, modifiers: int = NO_MODIFIER
    ) -> bool:
        """End the gesture, and turn a press that never moved into a click.

        Parameters
        ----------
        x, y : float
            Where the release landed, in logical pixels.
        button : int
            The button released.
        modifiers : int, optional
            A mask of the ``*_MODIFIER`` constants.

        Returns
        -------
        bool
            Whether the release was consumed.
        """
        return self.router.dispatch(Event(
            "release", float(x), float(y), button=button, modifiers=modifiers,
        )) is Consumed

    def _camera_release(
        self, x: float, y: float, button: int, modifiers: int = NO_MODIFIER
    ) -> bool:
        """The release of a gesture no layer held: the camera's, or a click.

        The router's fallthrough for a release. Returns whether it acted.
        """
        if getattr(self, "_wizard_gesturing", False):
            self._wizard_gesturing = False
            self._wizard_gesture("release", x, y, button, modifiers)
            self.update()
            return True

        if self._panning:
            self._panning = False
            self._last_pos = None
            self._press_pos = None
            self._gesture_action = ""
            return True

        if self._drag_selecting and button == self._drag_button:
            self._end_box_drag(x, y, button, modifiers)
            return True

        press, self._press_pos = self._press_pos, None
        self._last_pos = None
        self._gesture_action = ""
        clicked = press is not None and (
            abs(x - press[0]) <= self.CLICK_SLOP
            and abs(y - press[1]) <= self.CLICK_SLOP
        )

        # The right button's menu, held since the press. A *click* opens it; a
        # drag was a motion and must not end in a menu appearing where the
        # pointer stopped.
        pending, self._right_menu_pending = (
            getattr(self, "_right_menu_pending", None), None
        )
        if pending is not None and button == RIGHT_BUTTON:
            if clicked and self._internal_gui is not None:
                target = self._context_menu_target(*pending)
                if self._internal_gui.open_context_menu(*pending, target):
                    # The menu opened on a release, so no press took the
                    # pointer for it -- it takes it here, or the drag that
                    # follows would rotate the molecule under an open menu.
                    self._chrome_layer.grab()
                    self.update()
                    self._right_dragged = False
                    return True
            self._right_dragged = False
            return True

        if clicked and self._controller is not None:
            self._handle_click(x, y, button, modifiers)
        self._right_dragged = False
        return True

    def _resolved_click(self, button: int, modifiers: int) -> str:
        """The mode table's click action for *button* and *modifiers*.

        PyMOL keeps a separate row for clicks, so a press that never dragged
        can mean something other than the drag it would have been. Where that
        row says nothing, the drag cell the press resolved still applies:
        ctrl-middle is ``PkAt`` whether or not it moved.
        """
        from ..ui.input.mouse_modes import click_action_of

        mode = self._internal_gui.mouse_mode if self._internal_gui else "viewing"
        try:
            click = click_action_of(mode, button, modifiers)
        except Exception:  # noqa: BLE001 - an unknown mode is not a crash
            click = "none"
        if click in ("none", "", None):
            click = self._action_for(button, modifiers)
        return str(click or "")

    def _names_a_click(self, button: int, modifiers: int) -> bool:
        """Whether this cell does something on a click of its own."""
        click = self._resolved_click(button, modifiers)
        return click in self._CLICK_ACTIONS or click in self._UNIMPLEMENTED_ACTIONS

    def _handle_click(
        self, x: float, y: float, button: int, modifiers: int
    ) -> None:
        """Fire the mode table's *click* cell for the press that just ended.

        PyMOL keeps a separate row for clicks, so a press that never dragged can
        mean something other than the drag it would have been -- plain left
        drags (`Rota`) but clicks (`+/-`). Where that row says nothing, the
        modified cell the press resolved still applies: ctrl-middle is `PkAt`
        whether or not it moved.

        Parameters
        ----------
        x, y : float
            Where the click landed.
        button : int
            The button released.
        modifiers : int
            The modifiers held at release.
        """
        click = self._resolved_click(self._press_button, self._press_mods)
        note = self._UNIMPLEMENTED_ACTIONS.get(click)
        if note is not None:
            note = tr(note)
            if self._internal_gui is not None:
                self._internal_gui.status_text = note
                self.update()
            return
        if click not in self._CLICK_ACTIONS:
            return
        try:
            self._controller.handle_mouse_click(
                PointerEvent(x, y, button=button, modifiers=modifiers), click
            )
        except Exception:  # pragma: no cover - a viewer that refuses the click
            return
        self.update()

    def _viewer_scrub_volume_slice(self, axis: int, steps: int) -> bool:
        """Hand a wheel-notch scrub to the viewer's volume, if it takes it.

        The viewer owns the slice positions (a script with no window can
        step them too); the canvas only decides *when* a notch is a scrub
        rather than a dolly.
        """
        scrub = getattr(self._controller, "step_volume_slice", None)
        if callable(scrub):
            try:
                return bool(scrub(int(axis), int(steps)))
            except Exception:  # noqa: BLE001 - a viewer without volumes
                return False
        return False

    def on_wheel(
        self, x: float, y: float, steps: int, modifiers: int = NO_MODIFIER
    ) -> bool:
        """Dolly the camera, or move the clipping slab when a modifier is held.

        Parameters
        ----------
        x, y : float
            Where the pointer was, in logical pixels.
        steps : int
            Notches, positive away from the user. Never zero: a trackpad sends
            many small deltas rather than 120-unit notches, and truncating those
            to zero makes the gesture do nothing at all -- so a host rounds
            *away* from zero rather than passing 0 in.
        modifiers : int, optional
            A mask of the ``*_MODIFIER`` constants.

        Returns
        -------
        bool
            Whether the notch was consumed.
        """
        from emtk.events import CONTROL_MODIFIER, SHIFT_MODIFIER

        if not steps:
            return False
        gui = self._internal_gui
        if gui is not None:
            # Whatever the pointer is over gets the notch, and the chrome is
            # the only thing that knows what that is: see
            # `InternalGui.wheel_at`. This was a ladder of "is it over the
            # menu? the info panel? the sequence strip? a window?" *here*,
            # which is a list of the chrome's parts kept in the renderer --
            # and every panel added since had to be remembered in it.
            if gui.wheel_at(x, y, steps):
                self.update()
                return True

        # Vaa3D's slice navigation: with a volume open in
        # slice mode, the wheel scrubs the planes — plain = z, shift = x,
        # ctrl+shift = y — instead of dollying. The slab gestures keep
        # their modifiers in the ray modes, where zooming is the point.
        # Several volumes open: the scrub acts on the most recent, which is
        # what every slice command acts on too.
        volumes = getattr(self, "_volume", None) or []
        volume = volumes[-1] if isinstance(volumes, list) and volumes \
            else None
        if volume is not None and "slices" in str(
                getattr(volume, "render_mode", "")):
            axis = 0 if (modifiers & SHIFT_MODIFIER) else 2
            if modifiers & CONTROL_MODIFIER and modifiers & SHIFT_MODIFIER:
                axis = 1
            if self._viewer_scrub_volume_slice(axis, steps):
                self.update()
                return True

        # The camera is about to move, so a traced still stops being true.
        self.clear_ray_image()
        if modifiers & (SHIFT_MODIFIER | CONTROL_MODIFIER):
            # Ctrl is PyMOL's `MvSZ`: the camera goes with the slab, so it stays
            # put against the molecule and the view dollies instead.
            if self.move_slab(steps, dolly=bool(modifiers & CONTROL_MODIFIER)):
                self.announce_clipping()
        else:
            self.dolly(WHEEL_STEP ** (-steps))
        self.update()
        return True

    def on_files_dropped(self, paths) -> int:
        """Open files dropped onto the viewport. Returns how many were opened.

        The host seam for a drop, beside the pointer and the key. Every host
        can deliver one -- a browser through the DOM's `drop` event, glfw
        through `set_drop_callback` -- and what happens next must not depend on
        which of them it came from, so it happens here:
        each path goes through ``load``, the same command a typed line takes,
        which dispatches a session, a labelling plan, a map or a structure by
        suffix and reports to the prompt.

        Only the page had this. Dropping a file on the desktop window did
        *nothing at all* -- no message, no error -- while the same file dropped
        on the page opened, which is the one difference between the hosts a
        user meets before they have typed anything.

        Parameters
        ----------
        paths : iterable of str or pathlib.Path
            What was dropped. Directories and unreadable entries are reported
            and skipped rather than raising: a drop is a gesture, not a script.

        Returns
        -------
        int
            How many were handed to ``load``.
        """
        import pathlib  # noqa: PLC0415

        # Through the chrome's own command runner, which is how every other
        # gesture in this file reaches the command layer (see `on_key_press`'s
        # undo): the viewer holds no `cmd` -- the *host* does -- and the chrome
        # is the one thing both of them always have.
        gui = getattr(self._controller, "gui", None)
        run = getattr(gui, "_run_command", None) if gui is not None else None
        if not callable(run):
            return 0
        opened = 0
        for entry in paths or ():
            path = pathlib.Path(str(entry)).expanduser()
            if not path.exists():
                self._say(tr("drop: no such file: {path}").format(path=path))
                continue
            if path.is_dir():
                # A directory is what `cd`/the file dialog are for; opening
                # every file in one because it was dragged is a surprise.
                self._say(tr("drop: {name} is a folder -- File > Open browses it").format(name=path.name))
                continue
            run(f'load "{path}"')
            opened += 1
        if opened:
            self.update()
        return opened

    def _say(self, message: str) -> None:
        """Put one line where the user is already looking, if anything can."""
        gui = getattr(self._controller, "gui", None)
        line = getattr(gui, "command_line", None)
        append = getattr(line, "append_message", None)
        if callable(append):
            append(message)

    def on_key_press(self, key: int, text: str = "", modifiers: int = NO_MODIFIER) -> bool:
        """Offer the key to the chrome, then to the viewer.

        The chrome goes first because it owns the in-viewport command line, and
        a prompt with a caret in it must get the ``r`` the user typed rather
        than the representation switching underneath them. It answers ``False``
        for every key it does not want, so the shortcuts are untouched until
        something is being typed.

        Parameters
        ----------
        key : int
            One of :mod:`emtk.keys`' ``KEY_*`` values, or ``0``.
        text : str, optional
            The character the key produced.
        modifiers : int, optional
            A mask of the ``*_MODIFIER`` constants.

        Returns
        -------
        bool
            Whether the key was consumed.
        """
        from emtk.events import CONTROL_MODIFIER, SHIFT_MODIFIER, KeyEvent

        gui = self._internal_gui
        if gui is not None:
            try:
                if gui.key_press(int(key), str(text or ""), int(modifiers)):
                    self.update()
                    return True
            except Exception:  # pragma: no cover - a chrome that refuses the key
                pass

        # Ctrl+Z and Ctrl+Shift+Z, *after* the chrome has had the key: while the
        # prompt has focus they are its own (a command being typed is text, and
        # taking Z out of it would be worse than having no shortcut at all).
        letter = str(text or "").lower()
        if letter == "z" and (int(modifiers) & CONTROL_MODIFIER):
            run = getattr(gui, "_run_command", None) if gui is not None else None
            if callable(run):
                run("redo" if int(modifiers) & SHIFT_MODIFIER else "undo")
                self.update()
                return True

        handler = getattr(self._controller, "handle_key_event", None)
        if callable(handler):
            try:
                if handler(KeyEvent(key, text, modifiers)):
                    self.update()
                    return True
            except Exception:  # noqa: BLE001 - a viewer bug is not a crash,
                # but silence turned one into "the keys do nothing"
                logger.warning(
                    "key %r (%s) failed in the viewer", text, key, exc_info=True)
        return False


def _rgba_image(pixels) -> np.ndarray:
    """Return *pixels* as a contiguous ``(H, W, 4)`` uint8 RGBA array.

    Parameters
    ----------
    pixels : numpy.ndarray
        ``(H, W)`` grey, ``(H, W, 3)`` RGB or ``(H, W, 4)`` RGBA; floats are
        read as 0..1.

    Returns
    -------
    numpy.ndarray
    """
    array = np.asarray(pixels)
    if array.dtype.kind == "f":
        array = np.clip(np.rint(array * 255.0), 0, 255)
    array = array.astype(np.uint8, copy=False)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"a backdrop image must be (H, W[, 3 or 4]), not {array.shape}")
    if array.shape[2] == 3:
        alpha = np.full(array.shape[:2] + (1,), 255, dtype=np.uint8)
        array = np.concatenate([array, alpha], axis=2)
    return np.ascontiguousarray(array)


def _read_rgba_image(path: str) -> np.ndarray:
    """Decode the image at *path* into an RGBA array, or raise ``ValueError``.

    Parameters
    ----------
    path : str
        An image file.

    Returns
    -------
    numpy.ndarray
        ``(H, W, 4)`` uint8.
    """
    try:
        from PIL import Image  # noqa: PLC0415 - only a path backdrop needs a decoder

        with Image.open(path) as opened:
            return _rgba_image(np.asarray(opened.convert("RGBA")))
    except Exception as error:  # noqa: BLE001 - every failure is "cannot read"
        raise ValueError(f"cannot read background image: {path}") from error

