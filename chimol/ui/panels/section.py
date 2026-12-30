"""The section-plane panel: cut the model open from several sides at once.

Why a panel and not just the `slice` command
--------------------------------------------
A section is *positioned*, not declared. The command can put a plane at an
exact coordinate, which is what you want once you know the coordinate -- but
finding the interesting depth means sliding a plane back and forth and
watching, and typing a number between each look is not that. Fusion 360's
Section Analysis is the shape this borrows: a list of planes, each with its own
axis and offset, each independently movable and removable.

The panel edits the viewer's planes through the same methods the command uses
(`add_section`, `update_section`, `remove_section`), so the two cannot disagree
about what is cutting: there is one list, on the viewer, and this draws it.
"""
from __future__ import annotations

from chimol.i18n import mark, tr

from emtk.painter import ALIGN_LEFT, ALIGN_RIGHT, ALIGN_VCENTER
from emtk.style import fit_text

from .. import palette, parts
from ..gui import GuiWindow

#: The axis buttons across the top, and the world normal each adds.
_AXES = (("X", (1.0, 0.0, 0.0)), ("Y", (0.0, 1.0, 0.0)), ("Z", (0.0, 0.0, 1.0)),
         (mark("View"), None))


class _Box:
    """The four numbers `emtk.widgets.icons` wants, as attributes.

    The icons take a structural `Cell`; this panel lays out in plain floats,
    so one is made where it is handed over rather than threading a rect type
    through the drawing code.
    """

    __slots__ = ("x", "y", "w", "h")

    def __init__(self, x: float, y: float, w: float, h: float) -> None:
        self.x, self.y, self.w, self.h = x, y, w, h


class SectionWindow:
    """Section planes, listed and adjustable."""

    #: What the window is called, and the key panels are looked up by.
    KEY = "section"

    #: One rhythm, the density window's: a 13-high control, 5 of padding, 3
    #: between things. A row is a chip plus one gap, so the list is as tight as
    #: the controls in it allow.
    PAD = 5.0
    GAP = 3.0
    #: A chip's height -- the density window's `_ROW`, so a button here and a
    #: button there are the same object.
    CHIP_H = 13.0
    ROW_H = CHIP_H + GAP
    #: The eye's box, **13 square, the same as the density window's**.
    #:
    #: `draw_glyph` scales the 9x7 picture by `floor(min(w/9, h/7))`, so the
    #: size does not creep -- it *doubles*. At 20x18 that floor lands on 2 and
    #: the eye came out twice the one every other panel shows; 13 square lands
    #: on 1, as density's does.
    EYE_W = 13.0

    def __init__(self, viewer=None, on_change=None) -> None:
        self.viewer = viewer
        self.on_change = on_change
        self._hits: list[tuple[float, float, float, float, object]] = []

    # ------------------------------------------------------------------ #
    def window(self, **kwargs) -> GuiWindow:
        # **Not transient.** A transient window is dismissed by Escape and by a
        # click anywhere else (see `GuiWindow.transient`), which is right for
        # something consulted and closed like Settings and wrong for a tool
        # held open while working: positioning a cut means clicking in the
        # viewport between every adjustment, and each of those clicks was
        # closing the panel. It keeps its title-bar `x` -- `closable` is a
        # separate flag -- so it still goes away when it is asked to.
        options = dict(key=self.KEY, title=mark("Section"), x=24.0, y=90.0,
                       w=330.0, h=210.0, transient=False)
        options.update(kwargs)
        return GuiWindow(body=self.draw, on_press=self.press, **options)

    def attach(self, gui) -> None:            # noqa: D401 - protocol hook
        """The chrome calls this; nothing here needs it."""

    # ------------------------------------------------------------------ #
    def _planes(self) -> list:
        """Every plane, **hidden ones included**, in `section_planes` order.

        Not `viewer.sections`: that is the flattened list of the *enabled*
        ones, which is what the renderer takes, while `update_section` and
        `remove_section` index the full list. The two agree only while nothing
        is hidden -- so reading the short one and writing the long one moved
        the wrong plane the moment an eye was closed.
        """
        planes = getattr(self.viewer, "section_planes", None)
        if planes is not None:
            return list(planes)
        # A viewer with only the flat API: wrap so the drawing code is one
        # shape either way.
        from ...core.camera.section import coerce  # noqa: PLC0415

        return [coerce(v) for v in (getattr(self.viewer, "sections", ()) or ())]

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()
            return
        update = getattr(self.viewer, "update_view", None)
        if callable(update):
            update()

    def _centre(self):
        container = getattr(self.viewer, "container", None)
        if container is not None:
            return container.center
        return (0.0, 0.0, 0.0)

    def _view_normal(self):
        """The direction the camera faces, for a cut square to the screen."""
        try:
            import numpy as np  # noqa: PLC0415

            state = self.viewer.get_view_state()
            rotation = np.asarray(state[:9], dtype=float).reshape(3, 3)
            return tuple(-rotation[2])
        except Exception:  # noqa: BLE001 - no camera to ask
            return (0.0, 0.0, 1.0)

    # ------------------------------------------------------------------ #
    def draw(self, p, rect) -> None:
        """Paint the axis buttons and one row per live plane."""
        self._hits.clear()
        x, y = rect.x + self.PAD, rect.y + self.PAD
        width = rect.w - self.PAD * 2.0

        # Add buttons, filled chips across the top.
        button_w = (width - 3.0 * self.GAP) / 4.0
        for index, (label, _normal) in enumerate(_AXES):
            bx = x + index * (button_w + self.GAP)
            self._button(p, bx, y, button_w, self.CHIP_H, tr(label), ("add", index))
        y += self.CHIP_H + self.GAP * 2.0

        planes = self._planes()
        if not planes:
            p.text(x, y, width, self.ROW_H, ALIGN_VCENTER | ALIGN_LEFT,
                   tr("no section - pick an axis above"), palette.WINDOW_DIM_FG)
            return

        for index, plane in enumerate(planes):
            nx, ny, nz, d = plane.vector
            live = bool(plane.enabled)
            # A hidden plane is still listed, dimmed: it is a cut you have set
            # up and put aside, and losing it from the list would make the eye
            # a delete button with extra steps.
            ink = palette.ENABLED_FG if live else palette.DISABLED_FG
            top = y + (self.ROW_H - self.CHIP_H) * 0.5
            # A row: eye, then the cut, then its controls **right-aligned**.
            self._eye(p, x, y + (self.ROW_H - self.EYE_W) * 0.5,
                      self.EYE_W, self.EYE_W, live, ("enable", index))

            # Right to left, from the panel's edge, so the last button is
            # always inside it. Laid out from a fixed left offset before, and
            # at the window's default width the remove button fell off the
            # right-hand edge entirely.
            controls = (
                ("x", 20.0, ("remove", index)),
                (tr("flip"), 30.0, ("flip", index)),
                ("+", 20.0, ("nudge", index, +1)),
                ("-", 20.0, ("nudge", index, -1)),
            )
            bx = x + width
            for label, wide, action in controls:
                bx -= wide
                self._button(p, bx, top, wide, self.CHIP_H, label, action)
                bx -= self.GAP

            # Whatever is left belongs to the text; the offset sits against the
            # controls so the two columns line up down the list.
            text_x = x + self.EYE_W + self.GAP
            text_w = max(bx - self.GAP - text_x, 40.0)
            # The painter does **not** clip text to the width it is given, so
            # "it fits" has to be arranged rather than assumed: the offset is
            # measured first and the normal trimmed to what is left, or the two
            # run together into one string of nonsense.
            offset = f"{-d:,.0f}"
            offset_w = p.text_width(offset) + self.GAP * 2.0
            normal = fit_text(p, f"{index}  {nx:+.2f} {ny:+.2f} {nz:+.2f}",
                              max(text_w - offset_w, 20.0))
            p.text(text_x, y, text_w - offset_w, self.ROW_H,
                   ALIGN_VCENTER | ALIGN_LEFT, normal, ink)
            p.text(text_x, y, text_w, self.ROW_H, ALIGN_VCENTER | ALIGN_RIGHT,
                   offset, ink)
            y += self.ROW_H

    def _eye(self, p, x, y, w, h, open_: bool, action) -> None:
        """The shared eye: open means this plane is cutting, shut means not.

        `emtk.widgets.icons.draw_eye` rather than one drawn here, because the
        density window and the object list already use it and a second eye that
        looked *nearly* the same would read as a different control.
        """
        from emtk.widgets.icons import draw_eye  # noqa: PLC0415

        # Without a box: a box beside the row's buttons reads as one of them.
        draw_eye(p, _Box(x, y, w, h),
                 palette.ENABLED_FG if open_ else palette.DISABLED_FG, shown=open_)
        self._hits.append((x, y, w, h, action))

    def _button(self, p, x, y, w, h, label, action) -> None:
        """A small button, the same one the density window uses."""
        parts.button(p, x, y, w, h, label)
        self._hits.append((x, y, w, h, action))

    # ------------------------------------------------------------------ #
    def press(self, x: float, y: float, rect) -> bool:
        for bx, by, bw, bh, action in self._hits:
            if bx <= x <= bx + bw and by <= y <= by + bh:
                self._act(action)
                return True
        return True

    def _act(self, action) -> None:
        viewer = self.viewer
        if viewer is None:
            return
        kind = action[0]
        try:
            if kind == "add":
                label, normal = _AXES[action[1]]
                normal = normal if normal is not None else self._view_normal()
                centre = self._centre()
                offset = sum(a * b for a, b in zip(normal, centre))
                viewer.add_section((*normal, -offset))
            elif kind == "remove":
                viewer.remove_section(action[1])
            elif kind == "enable":
                viewer.enable_section(action[1])
            elif kind == "flip":
                nx, ny, nz, d = self._planes()[action[1]].vector
                viewer.update_section(action[1], (-nx, -ny, -nz, -d))
            elif kind == "nudge":
                nx, ny, nz, d = self._planes()[action[1]].vector
                # A tenth of the scene's radius a click: a fixed step in
                # angstroms is unusable across a thousandfold zoom, and this
                # panel is used on both a whole cell and one protein.
                container = getattr(viewer, "container", None)
                span = float(getattr(container, "radius", 0.0) or 100.0)
                viewer.update_section(
                    action[1], (nx, ny, nz, d + action[2] * span * 0.05))
        except Exception:  # noqa: BLE001 - a full table or a vanished plane
            return
        self._changed()


__all__ = ["SectionWindow"]
