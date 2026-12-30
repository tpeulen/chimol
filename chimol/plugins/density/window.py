"""The density map's contour controls, drawn inside the viewport.

Why a drag does not contour the whole map
-----------------------------------------
A contour level is a *number*, and turning a number into a picture means
marching cubes over the whole grid. A full isosurface per mouse move is, on a
180x180x180 map, millions of cells per frame, and the drag falls behind the
cursor and stays behind it.

So the drag does what the reference viewer does: the marker moves every
frame, and the *surface follows at a coarser step* — a throttled re-contour
under a reduced voxel budget, cheap enough to keep up with the mouse — with the
full-quality contour drawn once, on release. A model that does not understand
the ``preview`` keyword gets the old behaviour (marker only, contour on
release), so the window never demands more of its host than the host offers.

What it draws
-------------
The histogram of the map's values with the contour levels standing on it,
because choosing a contour is an act of *looking* at the distribution — a
number typed into a box says nothing about whether it sits on the noise floor
or in the shoulder.

The controls follow the reference viewer's volume panel, translated to the
gestures this chrome has (a press, a drag, a release — no buttons, no
modifier keys):

* one threshold is **selected**, and stays selected after the mouse is
  released — the colour well, the alpha slider and the level readout all act
  on it. The first version bound them to "the marker being dragged, else the
  first one", which made a second contour impossible to recolour at all;
* the colour well opens a **palette drawn in the panel** (hue columns, tint
  to shade rows, a grey row), because the reference viewer's colour well
  opens its system colour editor and this panel also runs in a browser where
  there is none. Picking a colour recolours the selected contour immediately
  — the contour itself is memoised, so only the colours change;
* a marker **dragged off the histogram** is deleted on release (the reference
  viewer's gesture for removing a threshold), except the last one — an empty
  level list would fall back to the opening contour and the map would
  reappear, which reads as a refusal that redraws;
* clicking empty histogram still adds a threshold there, and selects it.

Everything is drawn through :mod:`emtk.painter`'s six operations,
so this panel runs wherever the chrome runs: the desktop viewport and the
browser, from one implementation.
"""
from __future__ import annotations

import colorsys
import logging
import time

import numpy as np

from chimol.i18n import mark, tr

from ...ui import palette, parts
from ...ui.gui import GuiWindow
from emtk import boxes, style
from emtk.widgets.icons import draw_eye
from emtk.painter import ALIGN_LEFT, ALIGN_RIGHT, ALIGN_VCENTER
from emtk.widgets.basic import SliderFloat
from emtk.widgets.text_field import TextField

logger = logging.getLogger(__name__)


def _draw_slider(slider, p, x, y, w, h) -> None:
    """Paint an emtk slider with its label translated (the label stays the source)."""
    source = slider.label
    slider.label = tr(source)
    try:
        slider.draw(p, x, y, w, h)
    finally:
        slider.label = source

__all__ = ["DensityWindow", "MODES"]

#: How a map may be drawn. `surface` and `mesh` share an isosurface and differ
#: in whether it is filled; `solid` is the reference tool's volume rendering —
#: the markers become a colour/opacity transfer function and the map is
#: composited through it as translucent fog.
MODES: tuple[str, ...] = (mark("surface"), mark("mesh"), mark("solid"))

#: Surface-quality presets, ordered cheap to fine. The names wrap the
#: reference tool's rendering options: `coarse` shrinks the voxel budget,
#: `smooth` is its surface_smoothing, `fine` its subdivide_surface on top.
QUALITIES: tuple[str, ...] = (mark("coarse"), mark("normal"), mark("smooth"), mark("fine"))

#: The colour of a level that has none of its own, the pink of a selection.
_MARKER = (255, 96, 176)

#: Row height and margin. Tight on purpose: this panel sits *over* the map it
#: describes, and the space it takes is map. The header used to be two lines of
#: text and three 22-pixel button rows -- 108 fixed pixels of a 242-pixel body,
#: before the histogram, which is the only part anybody drags.
_ROW = 13.0
_PAD = 5.0
#: The gap between two control rows.
_GAP = 3.0
#: Room left at the bottom-right for the window's resize grip.
_GRIP_ROOM = 16.0
#: How near a marker a press has to land, in pixels.
_GRAB = 6.0

#: Seconds between preview contours while a marker is dragged. Mouse moves
#: arrive faster than a contour can be cut; anything between two previews only
#: moves the marker.
_PREVIEW_INTERVAL = 0.05
#: A preview slower than this (seconds) stops the live surface for the rest of
#: the drag — on such a map the marker-only drag is the responsive behaviour,
#: and the release still contours in full.
_PREVIEW_TOO_SLOW = 0.25

#: How far (pixels) a marker must be dragged past the histogram's edge before
#: releasing it deletes the level. Small enough to be discoverable, large
#: enough that overshooting a drag to the minimum does not eat the contour.
_DELETE_MARGIN = 18.0


def _build_palette() -> list[list[tuple[int, int, int]]]:
    """Build the colour well's palette: hue columns, tint-to-shade rows, greys.

    Computed rather than listed so the well offers the whole wheel evenly —
    the reference viewer's well opens a full colour editor, and a hand-picked
    handful of favourites is what made the old control a dead end: five
    presets indexed by marker number, so pressing the well repeatedly changed
    nothing.
    """
    columns = 12
    rows: list[list[tuple[int, int, int]]] = []
    for saturation, value in ((0.32, 0.98), (0.85, 0.95), (0.95, 0.68), (0.95, 0.42)):
        row = []
        for column in range(columns):
            r, g, b = colorsys.hsv_to_rgb(column / columns, saturation, value)
            row.append((int(round(r * 255)), int(round(g * 255)), int(round(b * 255))))
        rows.append(row)
    greys = [
        (v, v, v)
        for v in (int(round(255 * i / (columns - 1))) for i in range(columns))
    ]
    rows.append(greys)
    return rows


_PALETTE = _build_palette()


class DensityWindow:
    """Contour controls for the active map, as a viewport window.

    Parameters
    ----------
    model : VolumeViewModel
        Exposes the histogram, the value range and the levels.
    on_change : callable, optional
        Called when the levels have actually changed and the map needs
        re-contouring. Deliberately **not** called during a drag.
    """

    def __init__(self, model, on_change=None) -> None:
        self.model = model
        self.on_change = on_change
        self._held: int | None = None
        self._pending: float | None = None
        self._last_preview = 0.0
        self._plot = None          # the histogram's rectangle, set while drawing
        self._mode_rects: list[tuple[object, str]] = []
        self._quality_rects: list[tuple[object, str]] = []
        self._row_swatches: list[tuple[_Box, str]] = []
        #: Continuous coarseness: relaxation passes over the contour, 0 (the
        #: raw marching-cubes staircase) to 10 (heavily relaxed). The quality
        #: presets discretise exactly this; the slider is the same control
        #: without the gaps, because "a bit smoother than smooth" is a
        #: setting, not a new preset.
        # Whole passes only: the slider snaps to integers, and a click on the
        # track sets the value where the click landed (no drag needed).
        # The labels are sources: `_draw_slider` translates them as it paints.
        self._smooth_slider = SliderFloat(mark("Smooth"), 0.0, 10.0, value=0.0, fmt="%.0f", step=1.0)
        self._slice_scrubber = SliderFloat(mark("Slice Z"), 0.0, 1.0, value=0.5, fmt="%.2f")
        self._gamma_slider = SliderFloat(mark("Gamma"), 0.3, 3.0, value=1.0, fmt="%.2f")
        #: Vaa3D's threshold floor: everything below the first
        #: transfer-function stop is transparent -- ice stays ice. The slider
        #: *is* that stop, so the histogram marker and the slider cannot
        #: disagree.
        self._floor_slider = SliderFloat(mark("Floor"), 0.0, 1.0, value=0.0, fmt="%.2f")
        #: Every density's stacked histogram, as ``(box, object_id)`` in
        #: draw order -- one row per density in the scene, not one histogram
        #: for whichever the panel is editing. A click on a row selects that
        #: density; the rows replace the ‹ › switcher.
        self._plot_boxes: list[tuple[_Box, str]] = []
        #: The **whole-row** rectangles, for click-to-select: the histogram
        #: is only the row's middle, and a click on the name or the eye's
        #: margin still means "this density".
        self._row_boxes: list[tuple[_Box, str]] = []
        #: One eye per row -- each density is shown or hidden on its own,
        #: the way the reference volume viewer's per-row display boxes work.
        self._row_eyes: list[tuple[_Box, str]] = []
        #: One alpha slider per row, keyed by the density's object id. An
        #: alpha edit changes no geometry, so dragging it costs a colour
        #: patch, not a contour.
        self._row_alpha: dict[str, tuple[_Box, SliderFloat]] = {}
        #: The slider objects, by density id -- persistent across draws so a
        #: held slider stays held while frames are drawn under the drag.
        self._alpha_sliders: dict[str, SliderFloat] = {}
        #: Coalescing state for :meth:`_changed` during drags.
        self._last_changed = 0.0
        self._changed_due = False
        #: The open row context menu: ``(object id, x, y)``. Opened by a
        #: right-press on a row, closed by a choice or a click elsewhere --
        #: the same open/closed shape as the colour picker.
        self._ctx_oid: str | None = None
        self._ctx_origin: tuple[float, float] = (0.0, 0.0)
        self._ctx_rows: list[tuple[_Box, str, str, str]] = []
        self._smooth_box: _Box | None = None
        self._last_smooth_preview = 0.0
        #: The threshold the colour well, alpha slider and level readout act
        #: on. Persists across releases -- the reference viewer keeps a
        #: selected threshold, and without one a second contour can never be
        #: recoloured.
        self._selected = 0
        self._picker_open = False
        self._picker_box: _Box | None = None
        self._picker_cells: list[tuple[_Box, tuple[int, int, int]]] = []
        #: The per-map eye (show/hide) and close (unload) buttons, laid out
        #: on the header line while drawing.
        self._eye_box: _Box | None = None
        self._close_box: _Box | None = None
        #: Set while a held marker sits past the histogram's edge; releasing
        #: there deletes the level.
        self._delete_armed = False
        #: The exact-level entry in the footer and the button that removes the
        #: selected level. A marker is the
        #: gesture for *about here*; a number is for a level already known.
        self.level_field = TextField(placeholder=mark("level"))
        self._level_box: _Box | None = None
        self._remove_box: _Box | None = None
        self._editing_level = False
        self._gui = None

    @property
    def _viewer(self):
        """The viewer, read through the model -- the window holds no scene.

        The volume controls added for PRD-126 (WP1/WP4) reach the viewer to
        push a slider write into the frame, and read the object entry for the
        row context menu. The attribute they read was never assigned, so every
        one of those writes died on AttributeError -- the sliders *did* move
        the value before dying, which is why the panel looked half-alive --
        and an open context menu, whose **draw** reads the entry, took the
        whole chrome down with it: one right-click on a row and not another
        frame could be painted until the window went away.
        """
        return getattr(self.model, "_viewer", None)

    # ------------------------------------------------------------------ #
    # The window
    # ------------------------------------------------------------------ #
    def attach(self, gui) -> None:
        """Remember the chrome, so the level entry can take the keyboard."""
        self._gui = gui

    def wants_keys(self) -> bool:
        """Whether a keystroke has somewhere to go: only while the level entry is being edited."""
        return self._editing_level

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        """Type into the level entry; Return applies the number."""
        from emtk.keys import KEY_ENTER, KEY_RETURN  # noqa: PLC0415

        if key in (KEY_RETURN, KEY_ENTER):
            self._commit_level_text()
            self._release_keyboard()
            return True
        return bool(self.level_field.key(key, text, modifiers))

    def _release_keyboard(self) -> None:
        """Give the keys back to the command line."""
        self._editing_level = False
        gui = self._gui
        if gui is not None and getattr(gui, "focused_field", None) is self:
            gui.focus_field(None)

    def _commit_level_text(self) -> None:
        """Apply the typed number to the selected level, clamped into the map's range."""
        try:
            value = float(self.level_field.text.strip().replace(",", "."))
        except ValueError:
            return
        if value != value or value in (float("inf"), float("-inf")):
            return
        low, high = self.model.value_range()
        value = min(max(value, float(low)), float(high))
        levels = [dict(entry) for entry in self.model.levels]
        if not (0 <= self._selected < len(levels)):
            return
        levels[self._selected]["level"] = value
        self.model.set_levels(levels, rebuild=True)
        self._changed()

    def remove_selected_level(self) -> bool:
        """Remove the selected level; the last one stays. Whether a level went."""
        levels = [dict(entry) for entry in self.model.levels]
        if len(levels) <= 1 or not (0 <= self._selected < len(levels)):
            return False
        del levels[self._selected]
        self.model.set_levels(levels, rebuild=True)
        self._selected = min(self._selected, len(levels) - 1)
        self._changed()
        return True

    def window(self, **kwargs) -> GuiWindow:
        """Return a :class:`GuiWindow` wired to this panel."""
        # Smaller by default: the panel floats over the map it describes, and
        # the histogram -- the only part anybody drags -- keeps the remainder,
        # about 70 px. The resize grip is there for whoever wants it larger.
        options = dict(
            key="density", title=mark("Density"), x=24.0, y=90.0, w=300.0,
            # Narrow by default: the plot only has to show the histogram's
            # shape and its markers, and a tall panel covered the molecule
            # it was contouring. It grows per density in the stack; the user
            # drags it taller if they want to.
            h=self.DEFAULT_H,
            # The floor: the header, the three control rows, one histogram
            # row at its minimum, and the status line -- below that a control
            # sits under another and the panel is not usable.
            min_h=self.MIN_H,
            # And a width floor: below this the histogram row collapses to a
            # sliver beside the eye, swatch and alpha slider, and the row's
            # right-hand controls end up under the resize grip, which takes
            # their presses. A persisted narrow layout used to shrink this
            # window to 120 px and the markers became undraggable.
            min_w=240.0,
        )
        options.update(kwargs)
        options.setdefault("on_tooltip", self.tooltip)
        options.setdefault("on_context", self.context_press)
        options.setdefault("on_double", self.double_press)
        return GuiWindow(
            body=self.draw,
            on_press=self.press,
            on_drag=self.drag,
            on_release=self.release,
            on_key=self,
            **options,
        )

    # ------------------------------------------------------------------ #
    # The hover tooltip: what each control does, in words
    # ------------------------------------------------------------------ #
    def tooltip(self, x: float, y: float, rect) -> str | None:
        """The tooltip for the control under the cursor, or ``None``."""
        for box, oid in self._row_eyes:
            if box.contains(x, y):
                return tr("show or hide this density in the 3-D view")
        for box, oid in self._row_swatches:
            if box.contains(x, y):
                return tr("this density's selected level colour; opens a palette")
        for oid, (box, _slider) in self._row_alpha.items():
            if box.contains(x, y):
                return tr("this density's contour opacity -- colour-only, "
                          "nothing re-contours")
        # The histogram sits inside its row, so it is asked first: over the
        # plot the gestures matter (add, move, delete a level), and the row's
        # own tip covers the rest of the row.
        for box, _oid in self._plot_boxes:
            if box.contains(x, y):
                return tr("this density's value histogram: drag a marker to "
                          "move its level; double-click empty plot to add a "
                          "level; drag a marker off the plot to delete it; "
                          "right-click the row for its settings")
        for box, _oid in self._row_boxes:
            if box.contains(x, y):
                return tr("every density in the scene, stacked; click one to "
                          "edit its levels here")
        if self._level_box is not None and self._level_box.contains(x, y):
            return tr("the selected level as a number: type one and press Return "
                      "(held to the map's value range)")
        if self._remove_box is not None and self._remove_box.contains(x, y):
            return tr("remove the selected level (the last one stays)")
        if self._eye_box is not None and self._eye_box.contains(x, y):
            return tr("show or hide this map in the 3-D view")
        if self._close_box is not None and self._close_box.contains(x, y):
            return tr("unload this map (the window stays; the map goes)")
        for box, mode in self._mode_rects:
            if box.contains(x, y):
                tip = {
                    "surface": mark("a filled contour at each level"),
                    "mesh": mark("the same contour as a wire net (grid-plane edges)"),
                    "solid": mark("translucent fog: the levels become a colour and "
                                  "opacity ramp through the data"),
                }.get(mode)
                return tr(tip) if tip else None
        for box, quality in self._quality_rects:
            if box.contains(x, y):
                tip = {
                    "coarse": mark("quarter voxel budget: fastest, roughest"),
                    "normal": mark("the raw contour"),
                    "smooth": mark("relax the staircase and noise "
                                   "(surface smoothing)"),
                    "fine": mark("subdivide each triangle, then smooth: "
                                 "finest, slowest"),
                }.get(quality)
                return tr(tip) if tip else None
        if self._smooth_box is not None and self._smooth_box.contains(x, y):
            return tr("relaxation passes over the contour: 0 is the raw "
                      "staircase, higher is smoother -- continuous, unlike "
                      "the presets above")
        if self._plot is not None and self._plot.contains(x, y):
            return tr("the map's value histogram: drag a marker to move its "
                      "level; double-click empty plot to add a level; drag a "
                      "marker off the plot to delete it; right-click a row "
                      "for its settings")
        return None

    # ------------------------------------------------------------------ #
    # Drawing
    # ------------------------------------------------------------------ #
    def draw(self, p, rect) -> None:
        """Paint the summary, the mode buttons, histogram and color/alpha controls."""
        grid = self.model._grid()
        if grid is None:
            p.text(rect.x + _PAD, rect.y + _PAD, rect.w - 2 * _PAD, _ROW,
                   ALIGN_VCENTER | ALIGN_LEFT,
                   tr("No map loaded.  load_map file.mrc"), style.DIM)
            self._plot = None
            self._mode_rects = []
            self._quality_rects = []
            self._eye_box = None
            self._close_box = None
            return

        low, high = self.model.value_range()
        y = rect.y + _PAD
        shape = grid.shape
        # The map's own controls, right-aligned on the header line: the x
        # unloads the edited density. The eye lives here only for a **single**
        # density -- stacked rows each carry their own (the reference volume
        # viewer's per-row display boxes), and a second eye for the selected
        # row would be one control in two places.
        try:
            stacked = len(self.model.density_objects()) > 1
        except AttributeError:
            stacked = False
        button_w = _ROW + 4.0
        close_box = _Box(rect.x + rect.w - _PAD - button_w, y, button_w, _ROW)
        eye_box = _Box(close_box.x - 2.0 - button_w, y, button_w, _ROW)
        if not stacked:
            shown = True
            try:
                shown = bool(self.model.map_visible())
            except AttributeError:
                pass
            parts.button(p, eye_box.x, eye_box.y, eye_box.w, eye_box.h)
            draw_eye(p, eye_box, style.TEXT if shown else style.DIM, shown=shown)
            self._eye_box = eye_box
        else:
            self._eye_box = None
        parts.button(p, close_box.x, close_box.y, close_box.w, close_box.h)
        parts.cross(p, close_box.x, close_box.y, close_box.w, close_box.h, style.TEXT)
        self._close_box = close_box

        # One line, not two: the name, the shape and the range are one fact
        # about the map. But the painter does **not** clip text to the width it
        # is given, so "fits" has to be arranged rather than assumed -- drawn
        # full-width the name ran under the range and the two read as one
        # string of nonsense ("EMD-3061.map 27 180x180x180o" in a screenshot).
        #
        # `x`, not `×`: the baked chrome atlas has no multiplication sign, and
        # a glyph it does not have draws as nothing -- the dimensions read as
        # "28 28 28".
        try:
            title = str(self.model.map_title() or grid.name)
        except AttributeError:
            title = str(grid.name)
        size = f"{shape[0]}x{shape[1]}x{shape[2]}"
        right = f"{low:.3g} … {high:.3g}"
        right_w = p.text_width(right) + _PAD
        left_w = max(rect.w - 3 * _PAD - 2 * button_w - right_w, 40.0)

        # Shed the least useful part first: the file name in brackets, which
        # `map_title` adds only when it differs from the object's name. Then
        # elide the name itself, and only then the size.
        candidates = [f"{title}  {size}"]
        if "  (" in title:
            candidates.append(f"{title.split('  (')[0]}  {size}")
        left = candidates[-1]
        for candidate in candidates:
            if p.text_width(candidate) <= left_w:
                left = candidate
                break
        else:
            stem = left[: -len(size) - 2] if left.endswith(size) else left
            while len(stem) > 4 and p.text_width(f"{stem[:-1]}…  {size}") > left_w:
                stem = stem[:-1]
            left = f"{stem[:-1]}…  {size}" if len(stem) > 4 else size

        p.text(rect.x + _PAD, y, left_w, _ROW,
               ALIGN_VCENTER | ALIGN_LEFT, left, style.TEXT)
        p.text(rect.x + _PAD, y,
               rect.w - 3 * _PAD - 2 * button_w - 2.0, _ROW,
               ALIGN_VCENTER | ALIGN_RIGHT, right, style.DIM)
        y += _ROW + _GAP

        # The levels can change under the panel (a command, a new map), so the
        # selection is clamped where everything that uses it starts.
        count = len(self.model.levels)
        if count and self._selected >= count:
            self._selected = count - 1

        y = self._draw_modes(p, rect, y)
        y = self._draw_quality(p, rect, y)
        y = self._draw_smooth_slider(p, rect, y)
        y = self._draw_slice_scrubber(p, rect, y)
        y = self._draw_volume_colors(p, rect, y)
        self._draw_stacked_histograms(p, rect, y)
        if self._picker_open:
            self._draw_picker(p, rect, y)
        else:
            self._picker_box = None
            self._picker_cells = []
        self._draw_context_menu(p, rect)

    @staticmethod
    def _draw_choice(p, box, label: str, chosen: bool) -> None:
        """One button of a row of which one is chosen."""
        parts.button(p, box.x, box.y, box.w, box.h,
                     style.fit_text(p, label, box.w - 4.0), on=chosen)

    def _draw_modes(self, p, rect, y: float) -> float:
        """Draw the rendering-mode buttons; returns the next free y.

        For a `.tomo.pto` volume the labels switch to the tomography modes
        (slices / MIP / composite); for maps they stay surface / mesh / solid.
        Both route through the same `display_mode` / `set_display_mode` pair.
        """
        self._mode_rects = []
        current = self.model.display_mode()
        grid = self.model._grid()
        is_volume = hasattr(grid, "set_lut_levels")
        modes = (mark("slices"), mark("MIP"), mark("composite")) if is_volume else MODES
        current = current if is_volume else current
        width = (rect.w - 2 * _PAD) / len(modes)
        for index, mode in enumerate(modes):
            x = rect.x + _PAD + index * width
            box = _Box(x, y, width - 2.0, _ROW)
            # the current mode string from the model may be the *mapped* one
            # (e.g. "slices+mip" for mesh); highlight by prefix match
            is_current = mode.lower() in str(current).lower() or current == mode
            self._draw_choice(p, box, tr(mode), is_current)
            self._mode_rects.append((box, mode))
        return y + _ROW + _GAP

    def _draw_quality(self, p, rect, y: float) -> float:
        """Draw the coarse / normal / smooth / fine buttons; returns the next free y.

        The reference tool buries these as rendering options; a row of named
        presets is what a panel this size can carry, and the option values
        behind the names are exactly its defaults.
        """
        self._quality_rects = []
        current = "normal"
        try:
            current = self.model.display_quality()
        except Exception:
            logger.debug("density window: no quality to read", exc_info=True)
        width = (rect.w - 2 * _PAD) / len(QUALITIES)
        for index, quality in enumerate(QUALITIES):
            x = rect.x + _PAD + index * width
            box = _Box(x, y, width - 2.0, _ROW)
            self._draw_choice(p, box, tr(quality), quality == current)
            self._quality_rects.append((box, quality))
        return y + _ROW + _GAP

    def _draw_smooth_slider(self, p, rect, y: float) -> float:
        """The continuous smoothing row; returns the next free y."""
        # The model's value is the truth *between* interactions; while the
        # thumb is held the slider is. Overwriting it on every repaint was
        # why a click and a drag snapped straight back (BUG: the smooth
        # slider "only worked on release, sometimes").
        if not self._smooth_slider._held:
            try:
                pinned = int(self.model.smoothing())
            except AttributeError:
                pinned = -1
            self._smooth_slider.value = 0.0 if pinned < 0 else float(pinned)
        self._smooth_box = _Box(rect.x + _PAD, y, rect.w - 2 * _PAD, _ROW)
        _draw_slider(
            self._smooth_slider, p, self._smooth_box.x, self._smooth_box.y,
            self._smooth_box.w, self._smooth_box.h,
        )
        return y + _ROW + _GAP

    def _draw_slice_scrubber(self, p, rect, y: float) -> float:
        """A z-slice scrubber for the open `.toto.pto`; returns the next y.

        Hidden when the grid is not a volume (maps use orthoplanes, not a
        scrubber). Dragging sets `view.slice_positions[2]`.
        """
        grid = self.model._grid()
        if grid is None or not hasattr(grid, "set_lut_levels"):
            # No box, no hit-test: a stale rectangle here eats presses aimed
            # at the histogram after the selection moved to a map.
            self._scrub_box = None
            return y
        if not self._slice_scrubber._held:
            frac = getattr(self.model._viewer, "slice_fraction", 0.5) \
                if hasattr(self.model._viewer, "slice_fraction") else 0.5
            positions = getattr(grid, "slice_positions", None)
            if positions is not None:
                lo, hi = grid.value_range()
                extent = grid.index.meta["world_bounds"]
                span_z = extent[1][2] - extent[0][2]
                if span_z > 0:
                    frac = (positions[2] - extent[0][2]) / span_z
            self._slice_scrubber.value = np.clip(frac, 0.0, 1.0)
        self._scrub_box = _Box(rect.x + _PAD, y, rect.w - 2 * _PAD, _ROW)
        _draw_slider(
            self._slice_scrubber, p, self._scrub_box.x, self._scrub_box.y,
            self._scrub_box.w, self._scrub_box.h,
        )
        # When the user drags the scrubber, push the new position.
        held = getattr(self._slice_scrubber, "_held", False)
        if held:
            self._scrub_slice_z(self._slice_scrubber.value)
        return y + _ROW + _GAP

    def _scrub_slice_z(self, fraction: float) -> None:
        """Set the z-slice from a 0..1 fraction of the volume's extent."""
        grid = self.model._grid()
        if grid is None or not hasattr(grid, "set_lut_levels"):
            return
        extent = grid.index.meta["world_bounds"]
        z = extent[0][2] + fraction * (extent[1][2] - extent[0][2])
        positions = getattr(grid, "slice_positions", None)
        if positions is None:
            positions = grid.center
        positions = np.array(positions, dtype=np.float64)
        positions[2] = z
        grid.slice_positions = positions
        self._viewer.update_view()

    def _apply_gamma_from_slider(self) -> None:
        """The gamma slider's live write (Vaa3D brightness)."""
        grid = self.model._grid()
        if grid is not None and hasattr(grid, "set_lut_levels"):
            grid.gamma = float(self._gamma_slider.value)
            self._viewer.update_view()

    def _apply_floor_from_slider(self) -> None:
        """The threshold floor slider's live write: the first LUT stop."""
        grid = self.model._grid()
        if grid is None or not hasattr(grid, "set_lut_levels"):
            return
        stops = list(getattr(grid, "lut_levels", None)
                     or grid.default_levels())
        lo, hi = grid.value_range()
        span = max(float(hi) - float(lo), 1e-12)
        fresh = [dict(e) for e in stops]
        if fresh:
            fresh[0]["level"] = float(lo) + float(
                self._floor_slider.value) * span
            grid.set_lut_levels(fresh)
            self._viewer.update_view()

    def _draw_volume_colors(self, p, rect, y: float) -> float:
        """Gamma slider + colormap buttons for a `.tomo.pto` volume.

        Vaa3D has the same two controls beside its volume. The colormaps are
        those of `chimol.render.colormaps`.
        """
        grid = self.model._grid()
        if grid is None or not hasattr(grid, "set_lut_levels"):
            self._gamma_box = None
            self._floor_box = None
            self._cmap_rects = []
            self._channel_rects = []
            return y
        # gamma slider
        if not self._gamma_slider._held:
            self._gamma_slider.value = float(getattr(grid, "gamma", 1.0))
        self._gamma_box = _Box(rect.x + _PAD, y, rect.w - 2 * _PAD, _ROW)
        _draw_slider(
            self._gamma_slider, p, self._gamma_box.x, self._gamma_box.y,
            self._gamma_box.w, self._gamma_box.h,
        )
        if getattr(self._gamma_slider, "_held", False):
            grid.gamma = float(self._gamma_slider.value)
            self._viewer.update_view()
        y += _ROW + _GAP
        # threshold floor (Vaa3D's intensity min): the first LUT stop. The
        # slider's 0..1 is a fraction of the value range, the stop wants
        # the value itself.
        stops = list(getattr(grid, "lut_levels", None) or grid.default_levels())
        lo, hi = grid.value_range()
        span = max(float(hi) - float(lo), 1e-12)
        floor_value = float(stops[0]["level"]) if stops else float(lo)
        if not self._floor_slider._held:
            self._floor_slider.value = min(
                max((floor_value - float(lo)) / span, 0.0), 1.0)
        self._floor_box = _Box(rect.x + _PAD, y, rect.w - 2 * _PAD, _ROW)
        _draw_slider(
            self._floor_slider, p, self._floor_box.x, self._floor_box.y,
            self._floor_box.w, self._floor_box.h,
        )
        if getattr(self._floor_slider, "_held", False):
            wanted = float(lo) + float(self._floor_slider.value) * span
            fresh = [dict(e) for e in stops]
            if fresh:
                fresh[0]["level"] = wanted
                grid.set_lut_levels(fresh)
                self._viewer.update_view()
        y += _ROW + _GAP
        # colormap buttons (abbreviated names to fit)
        self._cmap_rects = []
        from ...render.colormaps import colormap_names
        names = colormap_names()
        short = {"inv-gray": "inv", "blue-white-red": "bwr", "red-hot": "red",
                 "green-hot": "grn", "blue-hot": "blu"}
        n = len(names)
        w = (rect.w - 2 * _PAD) / n
        current = str(getattr(grid, "colormap", "gray")).lower()
        for i, name in enumerate(names):
            label = short.get(name, name[:4])
            x = rect.x + _PAD + i * w
            box = _Box(x, y, w - 1.0, _ROW)
            is_on = name.lower() == current
            self._draw_choice(p, box, label, is_on)
            self._cmap_rects.append((box, name))
        y += _ROW + _GAP
        # The channel table (PRD-126 WP4, Vaa3D's ChannelTable): one toggle
        # per channel. Clicking a channel makes it the *active* one (what
        # the histogram, gamma and floor edit) if it was hidden, and toggles
        # whether it draws if it already was.
        self._channel_rects = []
        channels = list(getattr(grid.index, "channels", None) or [])
        if len(channels) > 1:
            visible = list(getattr(grid, "channels_visible", None)
                           or [True] * len(channels))
            active = int(getattr(grid, "channel", 0))
            w = (rect.w - 2 * _PAD) / len(channels)
            for i, name in enumerate(channels):
                x = rect.x + _PAD + i * w
                box = _Box(x, y, w - 1.0, _ROW)
                shown = i < len(visible) and bool(visible[i])
                label = f"{str(name)[:6]}*" if i == active else str(name)[:7]
                parts.button(p, box.x, box.y, box.w, box.h, label,
                             on=shown and i == active, enabled=shown)
                self._channel_rects.append((box, i))
            y += _ROW + _GAP
        return y

    def _draw_picker(self, p, rect, top: float) -> None:
        """Draw the colour well's palette over the histogram while it is open.

        Cells are laid out here and remembered, so :meth:`press` hit-tests the
        rectangles that were actually painted rather than a second copy of the
        layout arithmetic.
        """
        columns = len(_PALETTE[0])
        cell_w = (rect.w - 2 * _PAD - 2.0) / columns
        # Clamped into the body: on the compact panel a fixed cell height ran
        # the palette past the histogram into the footer, where the click
        # meant to *dismiss* it landed on a grey cell and recoloured instead.
        room = max(rect.y + rect.h - _ROW - 2.0 - top - 2.0, 20.0)
        cell_h = min(15.0, room / len(_PALETTE))
        box = _Box(
            rect.x + _PAD, top,
            columns * cell_w + 2.0, len(_PALETTE) * cell_h + 2.0,
        )
        self._picker_box = box
        self._picker_cells = []
        boxes.popup(p, box.x - 3.0, box.y - 3.0, box.w + 6.0, box.h + 6.0,
                    palette.MENU_EDGE, palette.MENU_BG)
        for row_index, row in enumerate(_PALETTE):
            for column, rgb in enumerate(row):
                cell = _Box(
                    box.x + 1.0 + column * cell_w,
                    box.y + 1.0 + row_index * cell_h,
                    cell_w - 1.0, cell_h - 1.0,
                )
                p.fill_rect(cell.x, cell.y, cell.w, cell.h, rgb + (255,))
                self._picker_cells.append((cell, rgb))

    #: The panel's default and minimum frame heights (title bar included).
    #: Fixed furniture: header, modes, quality, smoothing (four rows with
    #: gaps), the status line, and the pads; the rest is the histogram stack.
    _FIXED_BODY_H = 4 * (13.0 + 3.0) + 13.0 + 2 * 5.0 + 2.0
    MIN_H = 20.0 + _FIXED_BODY_H + 30.0
    DEFAULT_H = 20.0 + _FIXED_BODY_H + 72.0

    #: Tallest and shortest one stacked histogram row may be. The stack
    #: shares the plot area equally, but a row squeezed under the minimum
    #: stops reading as a histogram at all -- and a lone density still gets
    #: the tall plot the panel always had.
    _STACK_MIN_H = 30.0

    def _draw_stacked_histograms(self, p, rect, top: float) -> None:
        """One row per density in the scene, stacked -- not one histogram for
        whichever the panel is editing.

        The row is the reference volume viewer's shape: an eye, the
        histogram with its level markers, an alpha slider -- one of each per
        density, so showing, contouring and fading *one* dye never reaches
        into another's controls. Clicking a row's middle selects that
        density and everything above the rows follows.
        """
        try:
            entries = list(self.model.density_objects())
        except AttributeError:
            entries = []
        self._row_boxes = []
        self._row_eyes = []
        # The *boxes* are re-laid every draw; the slider objects are not.
        # A draw lands between a press and the first move on every host
        # that draws a frame per event (the page), and a
        # slider rebuilt fresh here forgot it was held -- so the alpha
        # slider took the press and ignored the drag, and only a double
        # click (two presses, no frame between the second and its release)
        # ever moved it. The subprocess probe never drew mid-gesture and so
        # never saw it.
        self._row_alpha = {}
        self._row_swatches = []
        if not entries:
            # Unreachable in practice -- `draw` bails without a grid first --
            # but the clears keep stale hit-test boxes from surviving a
            # frame in which every density was deleted.
            return
        current = getattr(self.model, "_object_id", None)

        area = rect.y + rect.h - top - _PAD - _ROW - 2.0
        per = max(area / len(entries), self._STACK_MIN_H)
        self._plot_boxes = []
        self._plot = None
        for index, (oid, _name) in enumerate(entries):
            # Rows stop short of the resize grip's corner -- the footer's
            # own rule. Full-width rows put the last row's alpha slider
            # under the grip, and a drag on its right end resized the
            # window instead of moving the alpha.
            row = _Box(rect.x + _PAD, top + index * per,
                       max(rect.w - 2 * _PAD - _GRIP_ROOM, 1.0), per - 2.0)
            selected = oid == current
            hist = self._draw_one_stack_row(p, row, oid, selected, named=len(entries) > 1)
            self._row_boxes.append((row, oid))
            if hist is not None:
                self._plot_boxes.append((hist, oid))
                if selected:
                    self._plot = hist
        rng = self.model.value_range() or (0.0, 1.0)
        self._draw_footer(p, rect, float(rng[0]), float(rng[1]))

    #: The row's furniture: the eye's width and the alpha slider's.
    _ROW_EYE_W = 13.0
    _ROW_ALPHA_W = 54.0

    #: The strip above a histogram for the density's name.
    _ROW_NAME_H = 13.0

    def _draw_one_stack_row(self, p, row: _Box, oid: str, selected: bool, named: bool = True):
        """One density's row: eye, histogram with markers, alpha slider.

        *named* writes the density's name above its histogram; a single density has its name
        in the window's first line.

        Returns the histogram's box (the markers' frame); ``None`` when the
        density has no values to plot.
        """
        rng = self.model.range_for(oid)
        if rng is None:
            return None
        low, high = rng
        span = float(high - low) or 1.0
        # The edited row is lit; the others sit recessed, so the stack reads
        # as reference material with one working row.
        boxes.frame(p, row.x, row.y, row.w, row.h,
                    style.NAV_CURSOR if selected else style.BORDER, style.PLOT_BG)

        # The eye. Shown/hidden is this object's own state, toggled here.
        eye = _Box(row.x + 2.0, row.y + (row.h - self._ROW_EYE_W) / 2.0,
                   self._ROW_EYE_W, self._ROW_EYE_W)
        shown = True
        try:
            shown = self.model.visible_for(oid)
        except AttributeError:
            pass
        draw_eye(p, eye, style.TEXT if shown else style.DIM, shown=shown)
        self._row_eyes.append((eye, oid))

        # The colour swatch: this row's **selected** level's colour (a
        # density may carry several levels with several colours; picking a
        # marker first picks which one the swatch acts on). A press selects
        # the row and opens the palette.
        swatch = _Box(eye.x + eye.w + 2.0,
                      row.y + (row.h - 10.0) / 2.0, 11.0, 10.0)
        levels = self.model.levels_for(oid)
        pick = self._selected if selected and 0 <= self._selected < len(levels) else 0
        swatch_c = _MARKER
        if levels and pick < len(levels):
            c = levels[pick].get("color", (0.96, 0.6, 0.2, 1.0))
            if isinstance(c, (list, tuple)) and len(c) >= 3:
                swatch_c = tuple(
                    int(round(float(v) * (255 if float(v) <= 1.0 else 1)))
                    for v in c[:3]
                ) + (255,)
        p.fill_rect(swatch.x, swatch.y, swatch.w, swatch.h, swatch_c)
        p.stroke_rect(swatch.x, swatch.y, swatch.w, swatch.h, style.BORDER, None)
        self._row_swatches.append((swatch, oid))

        # The alpha slider, right of the histogram -- one per density.
        alpha = _Box(row.x + row.w - self._ROW_ALPHA_W - 2.0,
                     row.y + 2.0, self._ROW_ALPHA_W, row.h - 4.0)
        try:
            value = float(self.model.alpha_for(oid))
        except AttributeError:
            value = 1.0
        slider = self._alpha_sliders.get(oid)
        if slider is None:
            slider = self._alpha_sliders[oid] = SliderFloat(
                "", 0.0, 1.0, value=value, fmt="%.2f"
            )
        if not slider._held:
            # Mid-drag the thumb is the hand's, not the model's: the slide is
            # free and the release applies. Snapping it back to the stored
            # alpha on every frame is what made the thumb never leave home.
            slider.value = value
        self._row_alpha[oid] = (alpha, slider)
        slider.draw(p, alpha.x, alpha.y, alpha.w, alpha.h)

        # The histogram, between the swatch and the alpha slider.
        strip = self._ROW_NAME_H if named else 0.0
        hist = _Box(swatch.x + swatch.w + 3.0, row.y + 1.0 + strip,
                    max(alpha.x - swatch.x - swatch.w - 6.0, 8.0), row.h - 2.0 - strip)
        data = self.model.histogram_for(oid)
        if data is not None:
            counts = np.asarray(data[0], dtype=float)
            if counts.size and counts.max() > 0:
                log_counts = np.log10(counts + 1.0)
                max_log = log_counts.max()
                if max_log > 0:
                    columns = max(int(hist.w - 2.0), 1)
                    idx = np.linspace(0, counts.size - 1, columns).astype(int)
                    tall = log_counts[idx] / max_log
                    for column in range(columns):
                        height = float(tall[column]) * (hist.h - 2.0)
                        if height <= 0.0:
                            continue
                        p.fill_rect(hist.x + 1.0 + column,
                                    hist.y + hist.h - 1.0 - height,
                                    1.0, height, palette.HISTOGRAM)
        for entry in self.model.levels_for(oid):
            try:
                level = float(entry.get("level"))
            except (TypeError, ValueError):
                continue
            x = hist.x + (level - low) / span * hist.w
            raw_c = entry.get("color", (0.26, 0.59, 0.98, 1.0))
            if isinstance(raw_c, (list, tuple)) and len(raw_c) >= 3:
                marker_c = tuple(
                    int(round(float(v) * (255 if float(v) <= 1.0 else 1)))
                    for v in raw_c[:3]
                ) + (240,)
            else:
                marker_c = _MARKER
            p.fill_rect(x - 1.0, hist.y + 1.0, 2.0, hist.h - 2.0, marker_c)

        if named:
            p.text(hist.x + 2.0, row.y + 1.0, hist.w - 4.0, strip,
                   ALIGN_VCENTER | ALIGN_LEFT,
                   style.fit_text(p, self.model.name_for(oid), hist.w - 4.0), style.TEXT)
        return hist

    def _draw_histogram(self, p, rect, top: float, low: float, high: float) -> None:
        """Draw the value distribution (log scale like Chimera) with a marker per level."""
        plot = _Box(
            rect.x + _PAD, top,
            max(rect.w - 2 * _PAD, 1.0),
            max(rect.y + rect.h - top - _PAD - _ROW, 1.0),
        )
        self._plot = plot
        p.fill_rect(plot.x, plot.y + plot.h, plot.w, 1.0, style.BORDER)

        data = self.model.level_histogram_data()
        if data is not None:
            counts, _edges = data
            counts = np.asarray(counts, dtype=float)
            if counts.size and counts.max() > 0:
                # Log-scale heights (Chimera style) so background counts don't squash signal bins
                log_counts = np.log10(counts + 1.0)
                max_log = log_counts.max()
                if max_log > 0:
                    columns = int(max(plot.w, 1))
                    idx = np.linspace(0, counts.size - 1, columns).astype(int)
                    tall = log_counts[idx] / max_log
                    for column in range(columns):
                        height = float(tall[column]) * plot.h
                        if height <= 0.0:
                            continue
                        p.fill_rect(plot.x + column, plot.y + plot.h - height,
                                    1.0, height, palette.HISTOGRAM)

        span = float(high - low) or 1.0
        for index, entry in enumerate(self.model.levels):
            try:
                level = float(entry.get("level"))
            except (TypeError, ValueError):
                continue
            if index == self._held and self._pending is not None:
                level = self._pending
            # Clamped into the plot: the opening bracket of a polar map can
            # carry a level past the data's own range (the symmetric pair is
            # a fraction of the values, not a data bound), and a marker
            # drawn at its raw fraction landed on whatever sits left of the
            # histogram -- visible, but ungrabbable, since `press` only acts
            # inside the plot. The edge is where the user can reach it.
            x = min(max(plot.x + (level - low) / span * plot.w,
                        plot.x), plot.x + plot.w)
            raw_c = entry.get("color", (0.26, 0.59, 0.98, 1.0))
            if isinstance(raw_c, (list, tuple)) and len(raw_c) >= 3:
                marker_c = tuple(int(round(float(v) * (255 if float(v) <= 1.0 else 1))) for v in raw_c[:3]) + (240,)
            else:
                marker_c = _MARKER
            if index == self._held:
                marker_c = style.GOLD

            # Marker line + top handle box (Chimera style). The selected one
            # gets the gold handle so what the colour well and alpha slider
            # will act on is visible at a glance.
            handle = style.GOLD if index == self._selected else style.TEXT
            p.fill_rect(x - 1.0, plot.y, 2.0, plot.h, marker_c)
            p.stroke_rect(x - 4.0, plot.y, 8.0, 6.0, handle, marker_c)

        self._draw_footer(p, rect, low, high)

    def _draw_footer(self, p, rect, low: float, high: float) -> None:
        """The status line under the plot area: the level being dragged or
        selected, and the gestures the plot accepts."""
        if self._delete_armed:
            text = tr("release to delete this level")
        elif self._held is not None:
            text = tr("level {level:.4g}").format(level=self._level_of(self._held))
        else:
            self._draw_level_entry(p, rect, low, high)
            return
        self._level_box = self._remove_box = None
        # The last line stops short of the corner: the window's resize grip
        # sits there and text run under it reads as clipped.
        p.text(rect.x + _PAD, rect.y + rect.h - _ROW - 2.0,
               rect.w - 2 * _PAD - _GRIP_ROOM, _ROW,
               ALIGN_VCENTER | ALIGN_LEFT, text, style.DIM)

    def _draw_level_entry(self, p, rect, low: float, high: float) -> None:
        """The footer at rest: ``level [ value ] [-]``, or the range when no level exists."""
        y = rect.y + rect.h - _ROW - 2.0
        if not self.model.levels:
            self._level_box = self._remove_box = None
            p.text(rect.x + _PAD, y, rect.w - 2 * _PAD - _GRIP_ROOM, _ROW,
                   ALIGN_VCENTER | ALIGN_LEFT,
                   tr("min {low:.3g}   max {high:.3g}").format(low=low, high=high), style.DIM)
            return
        label = tr("level")
        label_w = float(p.text_width(label)) + _PAD
        editing = self._editing_level and (
            self._gui is None or getattr(self._gui, "focused_field", None) is self)
        if self._editing_level and not editing:
            self._editing_level = False
        if not editing:
            self.level_field.set_text(f"{self._level_of(self._selected):.4g}")
        box_w = min(max(rect.w - label_w - 2 * _PAD - _GRIP_ROOM - _ROW - _PAD, 40.0), 90.0)
        self._level_box = _Box(rect.x + _PAD + label_w, y, box_w, _ROW)
        self._remove_box = _Box(self._level_box.x + box_w + _PAD, y, _ROW, _ROW)
        p.text(rect.x + _PAD, y, label_w, _ROW, ALIGN_VCENTER | ALIGN_LEFT, label, style.DIM)
        box = self._level_box
        parts.field(p, box.x, box.y, box.w, box.h, editing)
        p.text(box.x + 3.0, box.y, box.w - 6.0, box.h, ALIGN_VCENTER | ALIGN_LEFT,
               self.level_field.text, style.TEXT)
        if editing:
            try:
                offset = float(p.text_width(self.level_field.text[: self.level_field.cursor]))
            except Exception:  # noqa: BLE001 - a painter that cannot measure puts the caret at the start
                offset = 0.0
            p.fill_rect(box.x + 3.0 + offset, box.y + 1.5, 1.5, box.h - 3.0, style.TEXT)
        rm = self._remove_box
        enabled = len(self.model.levels) > 1
        parts.button(p, rm.x, rm.y, rm.w, rm.h, "-", enabled=enabled)

    # ------------------------------------------------------------------ #
    # The row context menu: this density's own settings
    # ------------------------------------------------------------------ #
    #: What a row's menu offers, in order: ``(kind, value, label)``. A
    #: ``kind`` of ``section`` is an inert heading; the rest are settings
    #: applied to the row's density the moment they are picked.
    def _ctx_entries(self, oid: str) -> list[tuple[str, str, str]]:
        try:
            mode = str(self.model.mode_for(oid)).lower()
        except AttributeError:
            mode = "surface"
        try:
            quality = str(self.model.quality_for(oid)).lower()
        except AttributeError:
            quality = "normal"
        try:
            smooth = int(self.model.smoothing()) if oid == getattr(
                self.model, "_object_id", None) else -1
        except AttributeError:
            smooth = -1
        rows: list[tuple[str, str, str]] = [("section", "", "display")]
        rows += [
            ("mode", "surface", tr("Surface") + ("  *" if mode == "surface" else "")),
            ("mode", "mesh", tr("Mesh") + ("  *" if mode == "mesh" else "")),
            ("mode", "solid", tr("Solid") + ("  *" if mode == "solid" else "")),
        ]
        # A `.tomo.pto` volume row gets the Vaa3D transfer-function actions
        #: reset, auto contrast from the data, invert. The
        # quality/smoothing ladder is contouring -- meaningless for a volume
        # that draws through the streaming path.
        from ...render.vol import is_vol_view  # noqa: PLC0415

        entry = self._viewer.objects.get(oid) if self._viewer else None
        grid = getattr(entry.state, "volume", None) if entry else None
        if is_vol_view(grid):
            rows += [
                ("section", "", "transfer function"),
                ("vol_reset", "", tr("Reset")),
                ("vol_auto", "", tr("Auto contrast")),
                ("vol_invert", "", tr("Invert colormap")),
            ]
        else:
            rows += [
                ("section", "", "quality"),
                ("quality", "coarse", tr("Coarse") + ("  *" if quality == "coarse" else "")),
                ("quality", "normal", tr("Normal") + ("  *" if quality == "normal" else "")),
                ("quality", "smooth", tr("Smooth") + ("  *" if quality == "smooth" else "")),
                ("quality", "fine", tr("Fine") + ("  *" if quality == "fine" else "")),
                ("section", "", "smoothing"),
                ("smoothing", "-1", tr("Preset") + ("  *" if smooth == -1 else "")),
                ("smoothing", "0", tr("Raw (0)") + ("  *" if smooth == 0 else "")),
                ("smoothing", "2", tr("2 passes") + ("  *" if smooth == 2 else "")),
                ("smoothing", "4", tr("4 passes") + ("  *" if smooth == 4 else "")),
            ]
        rows += [
            ("section", "", ""),
            ("select", "", tr("Edit levels here")),
            ("visible", "", tr("Show / hide")),
        ]
        return rows

    def context_press(self, x: float, y: float, rect) -> bool:
        """A right-press on a stacked row opens **that density's** settings.

        Display style, contour quality and smoothing are per density -- a
        wireframe dye beside a solid map is a setting, not a global mode --
        and the menu belongs to the row: it names the density in the title
        and every choice lands on that object alone, selected or not.
        """
        for box, oid in self._row_boxes:
            if box.contains(x, y):
                self._ctx_oid = oid
                self._ctx_origin = (x, y)
                self._ctx_rows = []
                self._changed()
                return True
        # A right-press off every row closes an open menu, like the picker.
        if self._ctx_oid is not None:
            self._ctx_oid = None
            self._changed()
        return False

    def _draw_context_menu(self, p, rect) -> None:
        """Paint the open row menu: a floating list over the rows."""
        if self._ctx_oid is None:
            self._ctx_rows = []
            return
        entries = self._ctx_entries(self._ctx_oid)
        column_w = 118.0
        row_h = _ROW + 1.0
        # The menu lives inside the body: rows the body has no room for are
        # not drawn -- and not hit-tested (the picker's rule: hit what was
        # painted). A 17-entry menu in a short window used to draw its head
        # above the window frame, where the body's clip hid it and no click
        # could reach it -- while the press that dismissed it elsewhere was
        # spent on the phantom.
        #
        # Entries that do not fit one column go into the next, so a short
        # window still offers every choice: cutting them made the smoothing
        # section and "Show / hide" unreachable exactly where the menu is
        # needed. Only what does not fit the columns the body is wide enough
        # for is left out.
        room = rect.h - _ROW - 6.0
        max_rows = max(int(room // row_h), 3)
        max_columns = max(int((rect.w - 2 * _PAD) // column_w), 1)
        columns = min(-(-len(entries) // max_rows), max_columns)
        entries = entries[:max_rows * columns]
        rows_used = min(len(entries), max_rows)
        width = column_w * columns
        height = _ROW + 6.0 + row_h * rows_used
        x0, y0 = self._ctx_origin
        x0 = min(max(x0, rect.x + _PAD), rect.x + rect.w - width - _PAD)
        y0 = min(max(y0, rect.y + _PAD), rect.y + rect.h - height - _PAD)
        boxes.popup(p, x0, y0, width, height, palette.MENU_EDGE, palette.MENU_BG)
        title = self.model.name_for(self._ctx_oid)
        while p.text_width(title) > width - 2 * _PAD and len(title) > 4:
            title = title[:-2] + "..."
        p.text(x0 + _PAD, y0 + 2.0, width - 2 * _PAD, _ROW,
               ALIGN_VCENTER | ALIGN_LEFT, title, style.DIM)
        self._ctx_rows = []
        for index, (kind, value, label) in enumerate(entries):
            column, row = divmod(index, max_rows)
            ry = y0 + _ROW + 4.0 + row * row_h
            box = _Box(x0 + 2.0 + column * column_w, ry, column_w - 4.0, row_h - 1.0)
            self._ctx_rows.append((box, kind, value, label))
            if kind != "section":
                p.text(box.x + 4.0, ry, box.w - 8.0, row_h,
                       ALIGN_VCENTER | ALIGN_LEFT, label, style.TEXT)

    def _apply_context(self, kind: str, value: str) -> None:
        """Carry one menu choice onto the row's density."""
        oid = self._ctx_oid
        if oid is None:
            return
        if kind == "mode":
            self.model.set_mode_for(oid, value)
        elif kind == "quality":
            self.model.set_quality_for(oid, value)
        elif kind == "smoothing":
            # The smoothing setter writes the *selected* object, so the row
            # becomes the selection for the write -- and stays it: the menu
            # was about this density, and the panel's smoothing slider below
            # now shows this row's value, which is the honest aftermath.
            try:
                self.model.select_object(oid)
                self.model.set_smoothing(int(value), preview=False)
            except AttributeError:
                pass
        elif kind == "select":
            try:
                self.model.select_object(oid)
            except AttributeError:
                pass
            self._selected = 0
        elif kind == "visible":
            try:
                self.model.set_visible_for(oid, not self.model.visible_for(oid))
            except AttributeError:
                pass
        elif kind in ("vol_reset", "vol_auto", "vol_invert"):
            self._apply_volume_context(oid, kind)
        self._ctx_oid = None
        self._changed()

    def _apply_volume_context(self, oid: str, kind: str) -> None:
        """The transfer-function menu actions for a `.tomo.pto` row."""
        from ...render.vol import is_vol_view  # noqa: PLC0415

        entry = self._viewer.objects.get(oid) if self._viewer else None
        view = getattr(entry.state, "volume", None) if entry else None
        if not is_vol_view(view):
            return
        if kind == "vol_reset":
            view.lut_levels = None
            view.gamma = 1.0
            view.set_lut_levels(view.default_levels())
        elif kind == "vol_auto":
            # Auto contrast: the default quantile stops ARE the data's own
            # contrast, computed on the voxel histogram at convert time.
            view.set_lut_levels(view.default_levels())
        elif kind == "vol_invert":
            view.colormap = ("gray" if str(view.colormap) == "inv-gray"
                             else "inv-gray")
        self._viewer.update_view()

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #
    def press(self, x: float, y: float, rect) -> bool:
        """Take a marker, switch mode, pick a colour, or add a level.

        Returns True to start a body drag. While the palette is open it takes
        the press first: a cell recolours the selected level, anywhere else
        closes it — either way the click is spent, so a stray dismiss cannot
        also move a marker.
        """
        if self._picker_open:
            self._picker_open = False
            for cell, rgb in self._picker_cells:
                if cell.contains(x, y):
                    self._apply_color(rgb)
                    break
            return False

        if self._ctx_oid is not None:
            for box, kind, value, _label in self._ctx_rows:
                if box.contains(x, y) and kind != "section":
                    self._apply_context(kind, value)
                    return False
            self._ctx_oid = None
            self._changed()
            return False

        # The footer's level entry and remove button. A histogram row that a
        # too-short window lets run under the footer keeps its presses.
        under_row = any(box.contains(x, y) for box, _oid in self._row_boxes)
        if not under_row and self._level_box is not None and self._level_box.contains(x, y):
            self._editing_level = True
            self.level_field.select_all()
            self._changed()
            return False
        if not under_row and self._remove_box is not None and self._remove_box.contains(x, y):
            self._release_keyboard()
            self.remove_selected_level()
            return False
        if self._editing_level:
            # A press anywhere else leaves the entry, applying what was typed.
            self._commit_level_text()
            self._release_keyboard()
            self._changed()
        # The rows' own controls first -- a swatch, an eye or an alpha
        # slider press is not a selection change and must not become one.
        for box, oid in self._row_swatches:
            if box.contains(x, y):
                # The palette that opens acts on the **selected level of the
                # selected row**: selecting the row here is what makes the
                # swatch *this row's* colour control.
                if oid != getattr(self.model, "_object_id", None):
                    try:
                        self.model.select_object(oid)
                    except AttributeError:
                        pass
                    self._selected = 0
                    self._changed()
                self._picker_open = True
                return False
        for box, oid in self._row_eyes:
            if box.contains(x, y):
                try:
                    self.model.set_visible_for(
                        oid, not self.model.visible_for(oid)
                    )
                except AttributeError:
                    logger.debug("density window: model cannot toggle a row")
                self._changed()
                return False
        for oid, (box, slider) in self._row_alpha.items():
            if box.contains(x, y):
                # The thumb jumps, nothing is written: the slider slides
                # **free**, and the release applies once. A per-tick write
                # here -- even the colour-patch path -- is what made the
                # slider feel slow again; a free thumb cannot lag.
                slider.press(x, y, box.x, box.y, box.w, box.h)
                self._changed()
                return True

        # A press on a stacked row selects that density: the modes,
        # quality, smoothing, colour and alpha below all act on the panel's
        # selection, and the marker grab that follows this hit must act on
        # the same object the row belongs to. `_plot` is repointed at the
        # row's histogram here rather than waiting for a redraw, so the grab
        # logic measures against the rectangle the user is actually looking
        # at.
        for box, oid in self._row_boxes:
            if box.contains(x, y):
                if oid != getattr(self.model, "_object_id", None):
                    try:
                        self.model.select_object(oid)
                    except AttributeError:
                        pass
                    self._selected = 0
                    self._held = None
                    self._changed()
                for hist, hist_oid in self._plot_boxes:
                    if hist_oid == oid:
                        self._plot = hist
                        break
                break

        if self._eye_box is not None and self._eye_box.contains(x, y):
            try:
                self.model.set_map_visible(not self.model.map_visible())
            except AttributeError:
                logger.debug("density window: model has no visibility toggle")
            self._changed()
            return False

        if self._close_box is not None and self._close_box.contains(x, y):
            try:
                self.model.close_map()
            except AttributeError:
                logger.debug("density window: model cannot close the map")
            self._changed()
            return False

        for box, mode in self._mode_rects:
            if box.contains(x, y):
                self.model.set_display_mode(mode)
                self._changed()
                return False

        # colormap buttons for `.tomo.pto` volumes
        for box, name in getattr(self, "_cmap_rects", []):
            if box.contains(x, y):
                grid = self.model._grid()
                if grid is not None and hasattr(grid, "set_lut_levels"):
                    grid.colormap = name
                    self._viewer.update_view()
                    self._changed()
                return False

        # the channel table (multi-channel volumes, PRD-126 WP4): a hidden
        # channel click shows + selects it; the active one's click hides it.
        for box, index in getattr(self, "_channel_rects", []):
            if box.contains(x, y):
                grid = self.model._grid()
                if grid is not None and hasattr(grid, "set_lut_levels"):
                    channels = list(grid.index.channels)
                    visible = list(
                        getattr(grid, "channels_visible", None)
                        or [True] * len(channels))
                    while len(visible) < len(channels):
                        visible.append(True)
                    if index < len(visible):
                        was_visible = bool(visible[index])
                        is_active = int(getattr(grid, "channel", 0)) == index
                        if not was_visible:
                            visible[index] = True
                        elif is_active:
                            visible[index] = False
                        grid.channels_visible = visible
                        grid.channel = index
                        self._viewer.update_view()
                        self._changed()
                return False

        for box, quality in self._quality_rects:
            if box.contains(x, y):
                try:
                    self.model.set_display_quality(quality)
                except AttributeError:
                    logger.debug("density window: model has no quality setter")
                self._changed()
                return False

        if self._smooth_box is not None and self._smooth_box.contains(x, y):
            if self._smooth_slider.press(x, y, self._smooth_box.x, self._smooth_box.y, self._smooth_box.w, self._smooth_box.h):
                # A click is a value: preview it now, so the contour follows
                # the press and not only a release that may never come.
                self._apply_smoothing(self._smooth_slider.value, preview=True, force=True)
                self._changed()
                return True

        # The volume sliders: these had draw code and no press
        # routing -- controls that could never be held, which reads as "the
        # buttons do not work" (the frozen-control lesson, slider edition).
        for box, slider, apply in (
                (getattr(self, "_scrub_box", None), self._slice_scrubber,
                 lambda: self._scrub_slice_z(float(self._slice_scrubber.value))),
                (getattr(self, "_gamma_box", None), self._gamma_slider,
                 self._apply_gamma_from_slider),
                (getattr(self, "_floor_box", None), self._floor_slider,
                 self._apply_floor_from_slider)):
            if box is None or not box.contains(x, y):
                continue
            slider.press(x, y, box.x, box.y, box.w, box.h)
            apply()
            self._changed()
            return True

        plot = self._plot
        if plot is None or not plot.contains(x, y):
            return False

        found = self._marker_at(x)
        if found is not None:
            self._selected = found
            self._held = found
            self._pending = None
            self._delete_armed = False
        # Empty plot: nothing is grabbed and nothing is added -- an
        # accidental click must not conjure a contour (the compute it
        # triggers is the most expensive thing this panel can ask for); a
        # **double** press adds one (`double_press`). The press is still
        # **consumed**: True is what tells the chrome a body drag may
        # follow, and False here is what made the sliders and the marker
        # drags stop answering the mouse -- press only ever "worked" on
        # the direct API path.
        return True

    def double_press(self, x: float, y: float, rect) -> bool:
        """A double press on the histogram adds a level there (Chimera style).

        Deliberately the **double**: adding a contour is the heaviest thing
        this panel can ask for, and a single click that did it made every
        stray click on the plot a stall. The chrome knows a double when it
        sees one (`on_double`); no timing guess here.
        """
        plot = self._plot
        if plot is None or not plot.contains(x, y):
            return False
        if self._marker_at(x) is not None:
            # On a marker a double press is two grabs, not an add.
            return False
        low, high = self.model.value_range()
        span = float(high - low) or 1.0
        fraction = (x - plot.x) / max(plot.w, 1.0)
        new_level = float(low + min(max(fraction, 0.0), 1.0) * span)
        levels = [dict(e) for e in self.model.levels]
        levels.append({"level": new_level, "color": [0.26, 0.59, 0.98, 1.0], "style": "surface"})
        self.model.set_levels(levels, rebuild=True)
        self._selected = len(levels) - 1
        self._held = self._selected
        self._pending = None
        self._delete_armed = False
        self._changed()
        return True

    def drag(self, x: float, y: float, rect) -> bool:
        """Move the held marker, smoothing or alpha slider; surface follows."""
        for oid, (box, slider) in self._row_alpha.items():
            if slider._held:
                # **Free slide**: the tick moves the thumb and nothing else.
                # The alpha write (and its colour patch) happens once, on
                # release -- a per-tick patch is cheap in isolation and still
                # made the slider lag behind the mouse, which is the
                # definition of not free.
                if slider.drag(x, y, box.x, box.y, box.w, box.h):
                    self._changed()
                return True

        if self._smooth_slider._held and self._smooth_box:
            if self._smooth_slider.drag(x, y, self._smooth_box.x, self._smooth_box.y, self._smooth_box.w, self._smooth_box.h):
                self._apply_smoothing(self._smooth_slider.value, preview=True)
                self._changed()
            return True

        # The volume sliders drag live (PRD-126 WP1: every control answers
        # during the drag, no release needed).
        for box, slider, apply in (
                (getattr(self, "_scrub_box", None), self._slice_scrubber,
                 lambda: self._scrub_slice_z(float(self._slice_scrubber.value))),
                (getattr(self, "_gamma_box", None), self._gamma_slider,
                 self._apply_gamma_from_slider),
                (getattr(self, "_floor_box", None), self._floor_slider,
                 self._apply_floor_from_slider)):
            if box is not None and slider._held:
                if slider.drag(x, y, box.x, box.y, box.w, box.h):
                    apply()
                    self._changed()
                return True

        if self._held is None or self._plot is None:
            return False
        plot = self._plot
        # Past the histogram's edge the drag stops meaning "move" and starts
        # meaning "remove" -- the reference viewer's delete gesture. The level
        # itself stops updating so an aborted delete leaves it where it was.
        outside = (
            x < plot.x - _DELETE_MARGIN or x > plot.x + plot.w + _DELETE_MARGIN
            or y < plot.y - _DELETE_MARGIN or y > plot.y + plot.h + _DELETE_MARGIN
        )
        if outside and len(self.model.levels) > 1:
            self._delete_armed = True
            return True
        self._delete_armed = False
        low, high = self.model.value_range()
        span = float(high - low) or 1.0
        fraction = (x - plot.x) / max(plot.w, 1.0)
        self._pending = float(low + min(max(fraction, 0.0), 1.0) * span)
        self._apply_pending(rebuild=False)
        self._preview_contour()
        return True

    def _preview_contour(self) -> None:
        """Dispatch the preview contour off the UI thread; the marker already moved.

        Throttled to one job per interval; each dispatch supersedes the last
        for the same object, so the queue holds at most one stale contour
        however fast the mouse moves. The marker quad follows the mouse on
        the calling thread (`_apply_pending(rebuild=False)` + the chrome
        revision) -- that is the "immediate" half; this is the "lands later"
        half.
        """
        if self._held is None or self._pending is None:
            return
        now = time.monotonic()
        if now - self._last_preview < _PREVIEW_INTERVAL:
            return
        self._last_preview = now
        self._dispatch_contour(preview=True)

    #: The preview voxel budget the viewer's contour path uses; mirrored so
    #: a warmed memo entry is the one the apply will read.
    _PREVIEW_BUDGET_M = 2.0

    def _dispatch_contour(self, *, preview: bool) -> None:
        """Warm the contour for the pending level on the worker; apply on land.

        The job runs ``grid.isosurface(level, budget)`` -- pure numpy, and
        memoised per ``(level, budget)`` -- so the apply that lands back on
        the UI thread hits a warm cache and costs an upload, not a march.
        Without a worker (the browser) the same job runs at the next frame's
        poll: the UI has still answered first.
        """
        if self._held is None or self._pending is None:
            return
        levels = [dict(entry) for entry in self.model.levels]
        if not (0 <= self._held < len(levels)):
            return
        index = self._held
        level = float(self._pending)
        levels[index] = dict(levels[index], level=level)
        oid = getattr(self.model, "_object_id", None)
        grid = self.model._grid_for(oid) if oid is not None else None
        if grid is None or oid is None:
            # No grid to warm (or an older model): apply directly -- smaller
            # scenes contour fast enough that the fallback is honest.
            try:
                self.model.set_levels(levels, rebuild=True, preview=preview)
            except TypeError:
                self.model.set_levels(levels, rebuild=True)
            self._changed()
            return

        budget = self._PREVIEW_BUDGET_M if preview else None
        name = self.model.name_for(oid)

        def _warm():
            # Exactly the call the apply will make, so the memo key matches:
            # the full-quality path asks with **no** budget argument (its
            # default), and a different spelling would be a different key.
            if budget is None:
                grid.isosurface(level)
            else:
                grid.isosurface(level, voxel_limit_m=budget)
            return None

        def _apply(_result, _levels=levels, _oid=oid, _preview=preview):
            # Stale by now (the drag moved on)? The newest dispatch for the
            # same key lands moments later and overwrites this one. The
            # write is pinned to the object the contour was warmed for: by
            # the time a job lands the user may be editing another row, and
            # a write that followed the *selection* would paint this map's
            # levels onto that one.
            #
            # **And stale in content:** the snapshot was taken when the job
            # was dispatched. If the levels were edited since (a level added,
            # removed or typed, or a newer drag tick) writing the snapshot
            # back would undo that edit -- the marker a user had just added
            # vanished, and an index held across the write pointed past the
            # end. The newer edit rebuilt its own contour, so there is
            # nothing left to land.
            try:
                current = [dict(e) for e in self.model.levels_for(_oid)]
            except Exception:  # noqa: BLE001 - a model that cannot say: write as before
                current = None
            if current is not None and current != _levels:
                self._changed()
                return
            try:
                self.model.set_levels(
                    _levels, object_id=_oid, rebuild=True, preview=_preview)
            except TypeError:
                self.model.set_levels(_levels, rebuild=True)
            self._changed()

        from ...core.services import compute_dispatch  # noqa: PLC0415

        compute_dispatch.dispatch(
            f"contour:{oid}", _warm, _apply,
            note=(tr("contouring {name} ...") if preview
                  else tr("contouring {name} (full) ...")).format(name=name),
        )

    def release(self) -> None:
        """Re-contour once, delete an armed marker, or just settle the alpha."""
        # A drag's coalesced ticks end here: whatever the throttle swallowed
        # is flushed now, so the settled thumb is drawn where it landed.
        if self._changed_due:
            self._changed_due = False
            self._last_changed = 0.0
            self._changed()
        for oid, (_box, slider) in self._row_alpha.items():
            if slider._held:
                slider.release()
                # Alpha never re-contours: the stored levels are already the
                # final ones and the mesh's colours were patched per tick.
                try:
                    self.model.set_alpha_for(oid, slider.value)
                except AttributeError:
                    pass
                self._changed()
        if self._smooth_slider._held:
            self._smooth_slider.release()
            self._apply_smoothing(self._smooth_slider.value, preview=False)
        for slider in (self._slice_scrubber, self._gamma_slider,
                       self._floor_slider):
            if slider._held:
                slider.release()
        if self._held is not None and self._delete_armed:
            self._delete_held()
        elif self._held is not None and self._pending is not None:
            # The full-quality contour goes through the dispatcher too: the
            # marker settles now, the surface lands one poll later.
            self._apply_pending(rebuild=False)
            self._dispatch_contour(preview=False)
        self._held = None
        self._pending = None
        self._delete_armed = False

    def _delete_held(self) -> None:
        """Remove the level whose marker was dragged off the histogram."""
        levels = [dict(entry) for entry in self.model.levels]
        if not (0 <= self._held < len(levels)) or len(levels) <= 1:
            return
        del levels[self._held]
        self.model.set_levels(levels, rebuild=True)
        self._selected = min(self._selected, len(levels) - 1)
        self._changed()

    def _apply_color(self, rgb: tuple[int, int, int]) -> None:
        """Recolour the selected level from the palette, keeping its alpha."""
        levels = [dict(entry) for entry in self.model.levels]
        if not (0 <= self._selected < len(levels)):
            return
        current = list(levels[self._selected].get("color", [0.5, 0.7, 1.0, 1.0]))
        alpha = float(current[3]) if len(current) >= 4 else 1.0
        levels[self._selected]["color"] = [
            rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, alpha,
        ]
        # The contour for this level is memoised, so the rebuild only recolours.
        self.model.set_levels(levels, rebuild=True)
        self._changed()

    def _apply_alpha(self, alpha_val: float) -> None:
        """Update the alpha component of the selected level -- without contouring.

        An alpha edit changes no geometry: the marching-cubes mesh, the dust
        mask and the smoothing chain are all functions of the *level*, which
        did not move. This used to ask for a full re-contour on release, which
        is why the transparency slider read as slow -- the panel was paying
        for a contour it already had. The colours are patched onto the live
        mesh instead (`recolor`), which costs an upload and nothing else.
        """
        levels = [dict(e) for e in self.model.levels]
        if not (0 <= self._selected < len(levels)):
            return
        color = list(levels[self._selected].get("color", [0.5, 0.7, 1.0, 1.0]))
        if len(color) < 4:
            color = (color + [1.0] * 4)[:4]
        color[3] = float(min(max(alpha_val, 0.0), 1.0))
        levels[self._selected]["color"] = color
        self.model.set_levels(levels, rebuild=False)
        try:
            self.model.recolor()
        except AttributeError:
            # An older model without the fast path: fall back to rebuilding.
            self.model.set_levels(levels, rebuild=True)
        self._changed()

    def _apply_smoothing(self, passes: float, *, preview: bool, force: bool = False) -> None:
        """Pin the contour's smoothing passes; throttled while dragging (``force`` skips the throttle)."""
        if preview and not force:
            now = time.monotonic()
            if now - self._last_smooth_preview < _PREVIEW_INTERVAL:
                return
            self._last_smooth_preview = now
        wanted = int(round(passes))
        try:
            current = int(self.model.smoothing())
        except AttributeError:
            current = -1
        if preview and wanted == current:
            return
        try:
            self.model.set_smoothing(int(round(passes)), preview=preview)
        except AttributeError:
            logger.debug("density window: model has no smoothing setter")
        self._changed()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _marker_at(self, x: float) -> int | None:
        """Index of the marker within :data:`_GRAB` pixels of ``x``."""
        plot = self._plot
        low, high = self.model.value_range()
        span = float(high - low) or 1.0
        best, best_gap = None, _GRAB
        for index, entry in enumerate(self.model.levels):
            try:
                level = float(entry.get("level"))
            except (TypeError, ValueError):
                continue
            # The same clamp the draw applies: hit-test what was painted, so
            # a marker clamped to the plot's edge grabs at the edge.
            mx = min(max(plot.x + (level - low) / span * plot.w,
                         plot.x), plot.x + plot.w)
            gap = abs(mx - x)
            if gap <= best_gap:
                best, best_gap = index, gap
        return best

    def _level_of(self, index: int | None) -> float:
        if index is None:
            return float("nan")
        if self._pending is not None:
            return self._pending
        try:
            return float(self.model.levels[index].get("level"))
        except Exception:
            return float("nan")

    def _apply_pending(self, *, rebuild: bool) -> None:
        """Write the dragged level back, optionally asking for a redraw."""
        if self._held is None or self._pending is None:
            return
        levels = [dict(entry) for entry in self.model.levels]
        if not (0 <= self._held < len(levels)):
            return
        levels[self._held]["level"] = self._pending
        self.model.set_levels(levels, rebuild=rebuild)
        # **Always**: the marker the drag is moving is a chrome quad, cached
        # until the revision moves. This is the half of "snappy" that runs
        # on the calling thread, ahead of any compute at all.
        self._changed()

    #: How often a running drag may invalidate the chrome, in seconds. The
    #: mouse moves faster than frames: without a floor here, every tick
    #: bumped the revision and the frame rebuilt the chrome's ~7k quads per
    #: *mouse event*, several per frame -- the "something accumulates and
    #: makes slow" of a long drag. Coalesced to the frame rate, N ticks
    #: between paints cost one rebuild, and the thumb still cannot lag a
    #: frame behind the mouse.
    _CHANGED_MIN_INTERVAL = 1.0 / 60.0

    def _changed(self) -> None:
        """Invalidate the chrome -- at most once per frame while dragging.

        The release path and one-off presses always fire: only a *stream* of
        ticks (a drag) coalesces, because only a stream can outpace the
        frame that would draw it.
        """
        if self.on_change is not None:
            now = time.monotonic()
            dragging = (
                self._held is not None
                or any(s._held for _b, s in self._row_alpha.values())
                or self._smooth_slider._held
                or self._slice_scrubber._held
                or self._gamma_slider._held
                or self._floor_slider._held
            )
            if dragging and now - self._last_changed < self._CHANGED_MIN_INTERVAL:
                self._changed_due = True
                return
            self._last_changed = now
            self._changed_due = False
            try:
                self.on_change()
            except Exception:
                logger.debug("density window: change callback failed", exc_info=True)

class _Box:
    """A rectangle with a ``contains``; the chrome's `Rect` without the import."""

    __slots__ = ("x", "y", "w", "h")

    def __init__(self, x: float, y: float, w: float, h: float) -> None:
        self.x, self.y, self.w, self.h = float(x), float(y), float(w), float(h)

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h
