"""The Volume Views window: Vaa3D's triview in the emtk chrome (WP8).

Vaa3D's primary window is three orthogonal slices beside the 3-D view, all
moving together: click in one and the crosshair moves in the others. This
is that window -- one :class:`GuiWindow` body with three panes, each a
**blitted image** of the volume's own data (a one-voxel-thick
``read_level_box`` at a display level, through the same transfer function
the renderer uses, computed in numpy) plus the crosshair lines, with
click/drag moving the other two planes and the wheel stepping the pane's
own axis.

Everything the panes draw from rides the window's ``body_key`` -- the
frozen-cache rule's image edition: a cached block never re-places atlas
pixels, so the key carries the slice positions, the transfer function,
gamma, the channel and the timepoint, and a scrub rebuilds exactly the
panes it should.
"""
from __future__ import annotations

import logging

import numpy as np

from chimol.i18n import mark, tr

from ...render.chrome_images import ChromeImage
from ...ui.gui import GuiWindow
from emtk import style
from emtk.painter import ALIGN_LEFT, ALIGN_VCENTER

logger = logging.getLogger(__name__)

__all__ = ["TriviewPanel", "make_triview_panel"]

_PAD = 4.0
_LABEL = "XYZ"
#: The lines of the other two planes. They lie on the slice, whatever the theme is.
_CROSSHAIR = (255, 230, 51, 220)


class _Pane:
    """One orthoslice pane: its rect, its axis, its world extent."""

    __slots__ = ("rect", "axis", "u", "v")

    def __init__(self, axis: int, u: int, v: int):
        self.axis, self.u, self.v = axis, u, v
        self.rect = None


def _transfer_function(view):
    """The stops' (xs, rgba colours) in 0..1 of the active channel's range.

    Mirrors the renderer's ``_volume_lut`` exactly -- the same stops (the
    panel's, or the quantile default), the same colormap underneath, the
    same transparent-below-the-first-stop -- so a pane and the 3-D slice
    never disagree about what a value looks like.
    """
    from ...render.colormaps import colormap_lut

    low, high, counts = view.sample_stats()
    span = max(float(high) - float(low), 1e-12)
    stops = list(getattr(view, "lut_levels", None) or view.default_levels())
    xs = np.array([min(max((float(s["level"]) - low) / span, 0.0), 1.0)
                   for s in stops])
    order = np.argsort(xs)
    xs = xs[order]
    colours = np.array([
        np.pad(np.asarray(s["color"], dtype=np.float64)[:4],
               (0, 4 - min(len(s["color"]), 4)), constant_values=1.0)
        for s in np.asarray(stops, dtype=object)[order]])
    if getattr(view, "lut_levels", None):
        return xs, colours
    # The default: the colormap's ramp under the quantile alphas.
    cmap = colormap_lut(str(getattr(view, "colormap", "gray")))
    cumulative = np.cumsum(counts).astype(np.float64)
    total = cumulative[-1] if cumulative.size else 1.0
    quantile = np.searchsorted(
        cumulative, total * np.array([0.84, 0.97, 0.999, 0.9999])
    ).clip(0, 255) / 255.0
    ramp = np.zeros((256, 4))
    ramp[:, :3] = cmap[:, :3]
    x = np.linspace(0.0, 1.0, 256)
    ramp[:, 3] = np.interp(x, quantile, [0.0, 0.35, 0.75, 1.0])
    return (np.linspace(0.0, 1.0, 256), ramp)


class TriviewPanel:
    """Three orthoslices + crosshair, clicking moves the 3-D planes."""

    def __init__(self, viewer) -> None:
        self._viewer = viewer
        self._panes = [_Pane(axis=2, u=0, v=1),     # the xy view (z plane)
                       _Pane(axis=0, u=1, v=2),     # the yz view (x plane)
                       _Pane(axis=1, u=0, v=2)]     # the xz view (y plane)
        self._title_rect = None

    # -- the window -------------------------------------------------------- #
    def window(self, **kwargs) -> GuiWindow:
        options = dict(
            key="volume_views", title=mark("Volume Views"),
            x=24.0, y=90.0, w=492.0, h=200.0,
            min_w=240.0, min_h=120.0,
            body_key=self._body_key,
        )
        options.update(kwargs)
        return GuiWindow(
            body=self.draw,
            on_press=self.press,
            on_drag=self.drag,
            on_wheel=self.wheel,
            **options,
        )

    def _view(self):
        from ...render.vol import is_vol_view

        view = getattr(self._viewer, "volume", None)
        return view if is_vol_view(view) else None

    def _positions(self, view):
        return np.asarray(
            view.slice_positions if view.slice_positions is not None
            else view.center, dtype=float)

    def _body_key(self):
        """Everything the panes draw from (the frozen-cache rule, images)."""
        view = self._view()
        if view is None:
            return ("none",)
        positions = self._positions(view)
        return (
            str(view.index.path), tuple(np.round(positions, 4)),
            getattr(view, "_lut_version", 0),
            str(getattr(view, "colormap", "gray")),
            float(getattr(view, "gamma", 1.0)),
            int(getattr(view, "channel", 0)), int(getattr(view, "time", 0)),
            bool(getattr(view, "channels_visible", None)
                 and len(view.channels_visible) > 1),
            self._display_level(view),
        )

    def _display_level(self, view) -> int:
        """The level a pane reads: the finest that fits a pane's pixels."""
        for level in range(view.index.levels):
            shape = view.index.level_shape(level)
            if max(shape) <= 256:
                return level
        return view.index.levels - 1

    # -- the pictures ------------------------------------------------------ #
    def _pane_pixels(self, view, pane) -> np.ndarray:
        """One pane's RGBA (premultiplied, the atlas's convention).

        ``read_level_box`` over a one-voxel-thick plane of the display
        level, through the same transfer function the renderer uses, with
        the same gamma. The plane comes out indexed by the two remaining
        axes in axis order (cols = the first, rows = the second) and the
        pane's u/v are exactly those, so one transpose lays it out for
        ``p.image``.
        """
        positions = self._positions(view)
        level = self._display_level(view)
        lshape = view.index.level_shape(level)
        origin = view.index.origin
        step = view.index.step * float(1 << level)
        axis = pane.axis
        plane = int(np.clip(
            (positions[axis] - origin[axis]) / step[axis], 0,
            lshape[axis] - 1))
        box = [(0, lshape[a]) for a in range(3)]
        box[axis] = (plane, plane + 1)
        data = np.take(view.read_level_box(level, box), 0, axis=axis)
        low, high, _counts = view.sample_stats()
        span = max(float(high) - float(low), 1e-12)
        t = np.clip((data - low) / span, 0.0, 1.0)
        xs, ramp = _transfer_function(view)
        x = np.linspace(0.0, 1.0, 256)
        lut = np.stack([np.interp(x, xs, ramp[:, c]) for c in range(4)], -1)
        idx = np.clip((t * 255).round().astype(int), 0, 255)
        rgba = lut[idx]
        gamma = float(getattr(view, "gamma", 1.0))
        rgba[..., :3] = np.clip(rgba[..., :3] ** gamma, 0.0, 1.0)
        image = np.ascontiguousarray(rgba.transpose(1, 0, 2))  # rows = v
        # Premultiplied, as the chrome composites: rgb (0..1) times alpha
        # (0..255) lands in 0..255 -- the /255 that "looks right" truncates
        # every channel below 1.0 to zero.
        out = np.empty(image.shape, dtype=np.uint8)
        alpha = np.clip(image[..., 3] * 255.0, 0.0, 255.0)
        out[..., :3] = (image[..., :3] * alpha[..., None]).astype(np.uint8)
        out[..., 3] = alpha.astype(np.uint8)
        return out

    # -- the body ---------------------------------------------------------- #
    def draw(self, p, rect) -> None:
        view = self._view()
        if view is None:
            p.text(rect.x + _PAD, rect.y + _PAD, rect.w - 2 * _PAD,
                   rect.h - 2 * _PAD, ALIGN_LEFT | ALIGN_VCENTER,
                   tr("Open a volume (`volume <file.tomo.pto>`)."),
                   style.DIM)
            for pane in self._panes:
                pane.rect = None
            return
        positions = self._positions(view)
        lo, hi = view.index.meta["world_bounds"]
        gap = 2.0
        w = (rect.w - 2 * _PAD - 2 * gap) / 3.0
        h = rect.h - 2 * _PAD
        for i, pane in enumerate(self._panes):
            pane.rect = (rect.x + _PAD + i * (w + gap), rect.y + _PAD, w, h)
            x, y, pw, ph = pane.rect
            pixels = self._pane_pixels(view, pane)
            p.image(x, y, pw, ph,
                    ChromeImage((id(view), pane.axis), pixels))
            p.stroke_rect(x, y, pw, ph, style.BORDER)
            # The crosshair: where the other two planes cut this pane.
            u, v = pane.u, pane.v
            for a, horizontal in ((u, False), (v, True)):
                frac = (positions[a] - lo[a]) / max(hi[a] - lo[a], 1e-9)
                frac = min(max(frac, 0.0), 1.0)
                if horizontal:
                    yy = y + frac * ph
                    p.fill_rect(x, yy - 0.5, pw, 1.0, _CROSSHAIR)
                else:
                    xx = x + frac * pw
                    p.fill_rect(xx - 0.5, y, 1.0, ph, _CROSSHAIR)
            p.text(x + 2.0, y + 2.0, 28.0, 12.0, ALIGN_LEFT | ALIGN_VCENTER,
                   _LABEL[pane.u] + _LABEL[pane.v], _CROSSHAIR)

    # -- input ------------------------------------------------------------- #
    def _pane_at(self, x, y):
        for pane in self._panes:
            if pane.rect is None:
                continue
            px, py, pw, ph = pane.rect
            if px <= x < px + pw and py <= y < py + ph:
                return pane, (x - px) / max(pw, 1.0), (y - py) / max(ph, 1.0)
        return None, 0.0, 0.0

    def _move_planes(self, x, y) -> bool:
        """A click in a pane moves the other two planes (the triview link)."""
        view = self._view()
        pane, fu, fv = self._pane_at(x, y)
        if view is None or pane is None:
            return False
        lo, hi = view.index.meta["world_bounds"]
        positions = self._positions(view).copy()
        positions[pane.u] = lo[pane.u] + fu * (hi[pane.u] - lo[pane.u])
        positions[pane.v] = lo[pane.v] + fv * (hi[pane.v] - lo[pane.v])
        view.slice_positions = positions
        self._viewer.update_view()
        return True

    def press(self, x, y, rect) -> bool:
        return self._move_planes(x, y)

    def drag(self, x, y, rect) -> bool:
        return self._move_planes(x, y)

    def wheel(self, x, y, steps, rect) -> bool:
        """The pane's own axis steps under the wheel (Vaa3D's scrub)."""
        view = self._view()
        pane, _fu, _fv = self._pane_at(x, y)
        if view is None or pane is None:
            return False
        return bool(self._viewer.step_volume_slice(pane.axis, int(steps)))


def make_triview_panel(ctx):
    """The panel factory: ``volume_views`` (registered by the plugin)."""
    return TriviewPanel(ctx.viewer)
