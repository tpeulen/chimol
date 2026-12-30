"""The ROI wizard: draw a box on a slice, crop the volume to it (WP7).

Vaa3D's ROI editor in this chrome's gestures: a press on the viewport
anchors a corner on the active slice plane (through the same un-projected
click the landmarks use), the drag grows a live box drawn as an annotation,
and the release keeps it. ``crop`` then writes the box's voxels to a
``.tomo.pto`` of their own and opens it -- a real volume object with the
full render path, channels and timepoints preserved -- which is what
"focus analysis on this region" means in a viewer whose data streams.

The display-clip variant (the original volume masked to the box in the
shader) is deliberately not here: it shares the slice-shader uniform lanes
with the reslice rework (WP12), and a crop that replaces its object needs
no masking to be useful.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from chimol.i18n import mark, tr

from ...ui.wizards.base import Wizard

logger = logging.getLogger(__name__)

__all__ = ["RoiWizard", "crop_volume", "last_box", "set_last_box"]

#: The box the last ROI drag left, in world coordinates -- ``crop``'s input
#: when the prompt names none. A wizard scratchpad, not viewer state: it is
#: exactly as durable as the wizard's own panel row.
_LAST_BOX: tuple | None = None


def last_box():
    return _LAST_BOX


def set_last_box(box) -> None:
    global _LAST_BOX
    _LAST_BOX = tuple(box) if box is not None else None


class RoiWizard(Wizard):
    """``wizard roi``: drag a box on the volume; ``crop`` applies it."""

    name = "roi"
    title = mark("Region of interest")

    def __init__(self) -> None:
        self._cmd = None
        self._viewer = None
        self._dead = False
        self._anchor = None
        self._axis = None

    def start(self, cmd, viewer, argument: str = "") -> None:
        super().start(cmd, viewer, argument)
        self._cmd, self._viewer = cmd, viewer
        if getattr(viewer, "volume", None) is None:
            self._dead = True
            cmd._emit_error(tr("the ROI needs an open volume (`volume <file>)"))

    def prompt(self) -> list[str]:
        if self._dead:
            return [tr("Open a volume first; `done` leaves the wizard.")]
        if last_box() is not None:
            return [tr("Drag a box on the volume; `crop` writes it out (box ready).")]
        return [tr("Drag a box on the volume; `crop` then writes it out.")]

    def on_gesture(self, phase, x, y, button, modifiers) -> bool:
        if self._dead:
            return False
        if phase == "press":
            point, axis = self._viewer.world_point_at(x, y)
            if point is None:
                self._cmd._emit_message(
                    tr("roi: drag inside the volume, on a slice plane"))
                return True
            self._anchor, self._axis = point, int(axis)
            return True
        if phase == "move":
            if self._anchor is None:
                return True
            point, _axis = self._viewer.world_point_at(x, y, axis=self._axis)
            if point is not None:
                self._draw_box(self._anchor, point)
            return True
        if phase == "release":
            if self._anchor is not None:
                set_last_box((np.asarray(self._anchor, dtype=float),
                              np.asarray(self._finish_point(x, y),
                                         dtype=float)))
                self._anchor = None
                self._cmd._emit_message(tr("roi: box ready -- `crop` writes it"))
                self.refresh(self._cmd, self._viewer)
            return True
        return False

    def _finish_point(self, x, y):
        point, _axis = self._viewer.world_point_at(x, y, axis=self._axis)
        if point is None:                      # released off the plane
            box = getattr(self, "_last_drag", None)
            return box[1] if box is not None else self._anchor
        return point

    def _draw_box(self, a, b) -> None:
        """The live rectangle on the draw plane: a 4-corner polyline."""
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        axis = self._axis
        u, v = (axis + 1) % 3, (axis + 2) % 3
        corners = []
        for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0)):
            point = np.asarray(lo, dtype=float).copy()
            point[u] = lo[u] if not du else hi[u]
            point[v] = lo[v] if not dv else hi[v]
            corners.append(point)
        self._last_drag = (a, b)
        entry = next((e for e in self._viewer.objects.values()
                      if getattr(e, "name", "") == "roi"), None)
        record = {
            "kind": "line",
            "positions": np.asarray(corners, dtype=float),
            "indices": None,
            "radii": None,
            "color": (0.4, 0.95, 1.0, 1.0),
            "width": 2.0,
            "name": "roi_box",
        }
        if entry is None:
            entry = self._viewer.create_object(name="roi")
            entry.placeholder = False
        entry.state.annotations = [record]
        self._viewer.update_view()


def crop_volume(viewer, box, destination) -> Path:
    """Write the box's voxels as their own `.tomo.pto` and open it.

    The crop keeps every channel and timepoint of the source (each becomes
    the same sub-box of its own grid), carries the volume's placement, and
    lands as a **real volume object** -- the full render path, the panel,
    the eyes -- which is the point: a region worth focusing on is a
    volume, not a screenshot.
    """
    from ...render.vol import build_volume_multi, volume_path

    from ...core.model.volume import VolumeGrid  # noqa: PLC0415

    view = getattr(viewer, "volume", None)
    if view is None:
        raise ValueError("no volume is open (`volume <file>)")
    lo, hi = (np.asarray(box[0], dtype=float), np.asarray(box[1], dtype=float))
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    world_lo, world_hi = view.index.meta["world_bounds"]
    # A box drawn on one slice has zero thickness on the plane's axis --
    # that is not "outside the volume", it is the slab the user dragged
    # on. Only a box that misses the volume altogether is refused.
    if (np.any(lo > np.asarray(world_hi, dtype=float))
            or np.any(hi < np.asarray(world_lo, dtype=float))):
        raise ValueError(f"box {lo} .. {hi} does not meet the volume")
    lo = np.maximum(lo, np.asarray(world_lo, dtype=float))
    hi = np.minimum(hi, np.asarray(world_hi, dtype=float))

    origin = view.index.origin
    step = view.index.step
    base = np.floor((lo - origin) / step).astype(int)
    stop = np.ceil((hi - origin) / step).astype(int)
    stop = np.maximum(stop, base + 1)      # a slice-drawn box: one voxel thick
    shape = view.index.shape
    base = np.maximum(base, 0)
    stop = np.minimum(stop, np.asarray(shape))
    if np.any(stop - base < 1):
        raise ValueError("the box holds no voxels")

    index = view.index
    saved = (int(getattr(view, "channel", 0)), int(getattr(view, "time", 0)))
    grids = {}
    try:
        for c, name in enumerate(index.channels):
            for t in range(index.n_t):
                view.channel, view.time = c, t
                data = view.read_level_box(
                    0, ((int(base[0]), int(stop[0])),
                        (int(base[1]), int(stop[1])),
                        (int(base[2]), int(stop[2]))))
                grids[f"{c}:{t}"] = VolumeGrid.from_array(
                    data, origin=tuple(origin + base * step),
                    step=tuple(step), name=str(name))
    finally:
        view.channel, view.time = saved
    # Absolute before anything records it: the opened volume, and any session
    # saved afterwards, keep this path, and a relative one would resolve
    # against whatever the working directory is by the time it is read.
    destination = Path(destination).expanduser().resolve()
    path = build_volume_multi(
        grids, [str(name) for name in index.channels],
        volume_path(destination), source=str(index.path))
    viewer.open_volume(path, fit_camera=False)
    return path
