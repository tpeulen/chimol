"""The scores panel: what an integrative model's restraints say, frame by frame.

Chimera's **RMF Viewer** is the reference, and this is the half chimol did not
have. Its dialog has three sections, as its user's guide describes: a *Hierarchy* tree, a
*Features* tree of restraints with their values, and *Trajectory Playback*
controls. chimol has the first (the hierarchy panel) and the third (the
chrome's transport row); this is the second.

What Chimera does, and this does
--------------------------------
* a list of the features on the left with each one's **value at the current
  frame** beside it;
* selecting one or several plots them **across every frame** in the graph on
  the right, one colour each, with a legend;
* a **dashed vertical line at the current frame**, and dragging it scrubs the
  trajectory -- "moving the dashed vertical line is one way to control
  trajectory playback" (the manual page). A click's x becomes a frame here too.

Where it differs: chimol's RMF reader collects the file's ``stat`` keys as
per-frame series (:mod:`chimol.io.rmf`), so the "features" here are the scores
the file records rather than a tree of restraint objects. A restraint tree
with per-frame scores needs the reader to walk features per frame, which is a
larger change to the reader and not this panel's business.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from emtk.painter import ALIGN_LEFT, ALIGN_RIGHT, ALIGN_VCENTER
from emtk import style
from emtk.widgets.list_view import ListView, Row
from emtk.widgets.plot import DEEP_PALETTE, Plot
from chimol.i18n import mark, tr

from ...ui.gui import GuiWindow

logger = logging.getLogger(__name__)

__all__ = ["ScoresPanel", "make_scores_panel"]

_PAD = 6.0
_ROW = 14.0
#: How wide the series list is, as a fraction of the window.
_LIST_FRACTION = 0.38
#: The dashed marker's dash and gap, in pixels.
_DASH = (5.0, 4.0)


class _SeriesRows:
    """The frame series of the active object, as rows.

    A model rather than a list the panel walks: the value column has to be
    re-read every frame, and the list view asks only for the rows it draws.

    The series are cached per object: the ones the file recorded are a
    dictionary lookup, but the computed ones (:mod:`.series`) are a pass over
    every frame, and a panel that recomputed them sixty times a second would
    be the most expensive thing on screen.
    """

    def __init__(self, viewer) -> None:
        self.viewer = viewer
        self.revision = 0
        self.names: list[str] = []
        self.series: dict[str, np.ndarray] = {}
        self._frame = -1
        self._cache_key: tuple | None = None

    def refresh(self) -> None:
        """Re-read the active object's series and the current frame."""
        key = _object_key(self.viewer)
        if key != self._cache_key:
            self._cache_key = key
            self.series = _series_of(self.viewer)
            self.names = sorted(self.series)
            self._frame = -1
            self.revision += 1
        frame = _current_frame(self.viewer)
        if frame != self._frame:
            self._frame = frame
            self.revision += 1

    def row_count(self) -> int:
        return len(self.names)

    def row(self, index: int) -> Row:
        name = self.names[index]
        values = self.series.get(name)
        value = ""
        if values is not None and 0 <= self._frame < len(values):
            v = float(values[self._frame])
            value = "-" if not np.isfinite(v) else f"{v:.6g}"
        return Row(text=name, right=value, key=name)


class ScoresPanel:
    """The features/scores window: a series list, and their plot over frames."""

    KEY = "scores"

    def __init__(self, viewer, cmd=None) -> None:
        self.viewer = viewer
        self.cmd = cmd
        self.rows = _SeriesRows(viewer)
        self.list = ListView(self.rows, row_height=_ROW, multi_select=True)
        self._plot_box: tuple[float, float, float, float] | None = None
        self._axis = None
        self._scrubbing = False
        self._gui = None

    @property
    def window_key(self) -> str:
        return self.KEY

    def attach(self, gui) -> None:
        self._gui = gui

    def window(self, **kwargs) -> GuiWindow:
        options = dict(key=self.KEY, title=mark("Scores"), x=70.0, y=140.0,
                       w=560.0, h=280.0, transient=False, resizable=True,
                       min_w=320.0, min_h=180.0)
        options.update(kwargs)
        return GuiWindow(body=self.draw, on_press=self.press, on_drag=self.drag,
                         on_release=self.release, on_wheel=self.wheel, **options)

    def refresh(self) -> None:
        self.rows.refresh()
        self._select_something()

    def _select_something(self) -> None:
        """Open with the first series chosen, so the graph is not empty."""
        if self.rows.row_count() and not self.list.selection.selection():
            self.list.selection.set_count(self.rows.row_count())
            self.list.selection.click(0)

    # -- drawing ------------------------------------------------------------ #

    def draw(self, p, rect) -> None:
        self.rows.refresh()
        self._select_something()
        if not self.rows.row_count():
            p.text(rect.x + _PAD, rect.y + _PAD, rect.w - 2 * _PAD, _ROW,
                   ALIGN_VCENTER | ALIGN_LEFT,
                   tr("This object records no per-frame scores."), style.DIM)
            self._plot_box = None
            return

        list_w = max(rect.w * _LIST_FRACTION, 120.0)
        head = rect.y + _PAD
        p.text(rect.x + _PAD, head, list_w - _PAD, _ROW,
               ALIGN_VCENTER | ALIGN_LEFT, tr("Feature"), style.DIM)
        p.text(rect.x, head, list_w - _PAD, _ROW,
               ALIGN_VCENTER | ALIGN_RIGHT, tr("Value"), style.DIM)
        self.list.draw(p, rect.x + _PAD, head + _ROW, list_w - _PAD,
                       max(rect.h - 2 * _PAD - _ROW, _ROW))

        plot_x = rect.x + list_w + _PAD
        plot_y = rect.y + _PAD + _ROW
        plot_w = max(rect.w - list_w - 2 * _PAD - 30.0, 60.0)
        plot_h = max(rect.h - 2 * _PAD - _ROW - 14.0, 40.0)
        self._draw_plot(p, plot_x + 30.0, plot_y, plot_w, plot_h)

    def _draw_plot(self, p, x: float, y: float, w: float, h: float) -> None:
        chosen = [self.rows.names[i] for i in self.list.selection.selection()
                  if 0 <= i < len(self.rows.names)]
        plot = Plot(x, y, w, h, show_ticks=True)
        drawn = 0
        for index, name in enumerate(chosen):
            values = np.asarray(self.rows.series.get(name, ()), dtype=float)
            if values.size == 0 or not np.isfinite(values).any():
                continue
            xs = np.arange(values.size, dtype=float)
            good = np.isfinite(values)
            plot.line(name, xs[good], values[good],
                      colour=DEEP_PALETTE[index % len(DEEP_PALETTE)])
            drawn += 1
        plot.draw(p)
        self._plot_box = (x, y, w, h)
        self._axis = plot._x_axis
        if not drawn:
            p.text(x, y + h * 0.5 - 8.0, w, 16.0, ALIGN_VCENTER | ALIGN_LEFT,
                   tr("  no scores to display"), style.DIM)
            return
        self._draw_frame_marker(p, x, y, w, h)

    def _draw_frame_marker(self, p, x: float, y: float, w: float, h: float) -> None:
        """The dashed line at the current frame -- Chimera's, and draggable."""
        frame = _current_frame(self.viewer)
        if frame < 0 or self._axis is None:
            return
        px = self._axis.to_pixels(float(frame))
        if not (x <= px <= x + w):
            return
        on, off = _DASH
        at = y
        while at < y + h:
            p.fill_rect(px, at, 1.0, min(on, y + h - at), style.GOLD)
            at += on + off
        p.text(px + 3.0, y + 1.0, 60.0, 12.0, ALIGN_VCENTER | ALIGN_LEFT,
               str(frame), style.TEXT)

    # -- input --------------------------------------------------------------- #

    def press(self, x: float, y: float, rect) -> bool:
        if self._inside_plot(x, y):
            self._scrubbing = True
            self._seek_to(x)
            return True
        return self.list.press(x, y)

    def drag(self, x: float, y: float, rect) -> bool:
        if self._scrubbing:
            self._seek_to(x)
            return True
        return self.list.drag(x, y)

    def release(self) -> None:
        self._scrubbing = False
        self.list.release()

    def wheel(self, x: float, y: float, steps: int, rect) -> bool:
        if self._inside_plot(x, y):
            # Consumed with nothing to do: a notch over a panel must never
            # reach the camera and dolly the molecule behind it.
            return True
        return self.list.wheel(steps)

    def _inside_plot(self, x: float, y: float) -> bool:
        if self._plot_box is None:
            return False
        bx, by, bw, bh = self._plot_box
        return bx <= x <= bx + bw and by <= y <= by + bh

    def _seek_to(self, x: float) -> None:
        """Put the trajectory where the pointer is, in frames."""
        if self._axis is None:
            return
        frame = int(round(self._axis.to_plot(x)))
        total = _frame_count(self.viewer)
        frame = min(max(frame, 0), max(total - 1, 0))
        if frame == _current_frame(self.viewer):
            return
        if self.cmd is not None:
            # Through the command, so a scrub is echoed at the prompt exactly
            # like `frame 12` typed there -- which is how anyone learns the
            # command that a gesture stands for.
            self.cmd.do(f"frame {frame}")
            return
        try:
            self.viewer.set_current_frame(frame)
        except Exception:  # noqa: BLE001 - a panel is not worth a frame
            logger.debug("scores: could not set the frame", exc_info=True)


def make_scores_panel(ctx) -> ScoresPanel:
    """Panel factory for the registry (``PANELS.toggle`` calls this)."""
    return ScoresPanel(ctx.viewer, ctx.cmd)


# -- reading the viewer ------------------------------------------------------ #


def _active_state(viewer) -> Any:
    try:
        object_id = viewer.get_active_object_id()
        entry = viewer.objects.get(str(object_id)) if object_id else None
        return getattr(entry, "state", None)
    except Exception:  # noqa: BLE001
        return None


def _object_key(viewer) -> tuple:
    """What identifies "the same object, unchanged" for the series cache."""
    try:
        object_id = viewer.get_active_object_id()
        entry = viewer.objects.get(str(object_id)) if object_id else None
        state = getattr(entry, "state", None)
        frames = getattr(state, "frames", None)
        shape = tuple(getattr(frames, "shape", ()) or ())
        return (str(object_id), shape, int(getattr(entry, "revision", 0) or 0))
    except Exception:  # noqa: BLE001
        return ("", (), 0)


def _series_of(viewer) -> dict[str, np.ndarray]:
    """Everything worth plotting for the active object.

    The file's own scores first (Chimera's *features*), then what the motion
    implies -- ``Rg``, ``RMSD``, ``thickness``, ``particles`` -- because most
    trajectories record no scores at all and a graph that is empty for the
    demo everybody opens first teaches the wrong lesson about the panel.
    """
    from .series import series_of  # noqa: PLC0415

    state = _active_state(viewer)
    if state is None:
        return {}
    try:
        return series_of(state)
    except Exception:  # noqa: BLE001 - a panel is not worth a frame
        logger.debug("scores: could not build the series", exc_info=True)
        return {}


def _current_frame(viewer) -> int:
    try:
        return int(viewer.get_current_frame())
    except Exception:  # noqa: BLE001
        return -1


def _frame_count(viewer) -> int:
    state = _active_state(viewer)
    frames = getattr(state, "frames", None) if state is not None else None
    try:
        return int(len(frames))
    except Exception:  # noqa: BLE001
        return 0
