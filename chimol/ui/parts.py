"""The parts ChiMOL's panels are drawn with: buttons, tabs, fields, scroll bars, sliders.

One look for each, in the theme's colours and with the theme's corners (:mod:`emtk.boxes`), so
that a button of the section window and one of a dialog are the same button.
"""
from __future__ import annotations

from emtk import boxes, style
from emtk.painter import ALIGN_CENTER, ALIGN_LEFT, ALIGN_VCENTER, line

from . import palette

__all__ = ["arrow", "button", "check_box", "cross", "field", "scroll_bar", "section",
           "slider", "tabs"]


#: Which way an arrow points -> its corners, in halves of its width from its middle.
_ARROWS = {
    "up": ((-1.0, 0.6), (1.0, 0.6), (0.0, -0.6)),
    "down": ((-1.0, -0.6), (1.0, -0.6), (0.0, 0.6)),
    "right": ((-0.6, -1.0), (-0.6, 1.0), (0.6, 0.0)),
}


def arrow(p, x: float, y: float, w: float, h: float, direction: str, colour) -> None:
    """A small arrow (``up``, ``down`` or ``right``) in the middle of the box ``x, y, w, h``."""
    half = min(w, h) * 0.22
    cx, cy = x + w * 0.5, y + h * 0.5
    p.fill_triangle(*((cx + a * half, cy + b * half) for a, b in _ARROWS[direction]), colour)


def cross(p, x: float, y: float, w: float, h: float, colour) -> None:
    """The cross that closes or removes, in the middle of the box ``x, y, w, h``."""
    half = min(w, h) * 0.2
    cx, cy = x + w * 0.5, y + h * 0.5
    line(p, cx - half, cy - half, cx + half, cy + half, 1.3, colour)
    line(p, cx - half, cy + half, cx + half, cy - half, 1.3, colour)


def button(p, x: float, y: float, w: float, h: float, label: str = "", *, hovered: bool = False,
           on: bool = False, primary: bool = False, enabled: bool = True,
           corners: int = boxes.ALL) -> None:
    """A button: a box in the theme's button colour with *label* in its middle.

    Parameters
    ----------
    hovered : bool
        The pointer is over it.
    on : bool
        A switch that is on: the theme's accent.
    primary : bool
        The one button that goes on with the window's task.
    enabled : bool
        ``False`` for one that cannot be pressed now.
    corners : int
        Which corners are round (:mod:`emtk.boxes`); buttons that touch share straight ones.
    """
    ink = palette.BUTTON_FG
    if not enabled:
        ground, ink = palette.BUTTON_OFF_BG, palette.BUTTON_OFF_FG
    elif primary:
        ground = palette.PRIMARY_HOVER_BG if hovered else palette.PRIMARY_BG
        ink = palette.PRIMARY_FG
    elif on:
        ground = palette.BUTTON_ON_BG
    else:
        ground = palette.HOVER_BG if hovered else palette.BUTTON_BG
    boxes.frame(p, x, y, w, h, palette.BUTTON_EDGE, ground, corners=corners)
    if label:
        p.text(x, y, w, h, ALIGN_CENTER, label, ink)


def check_box(p, x: float, y: float, side: float, on: bool) -> None:
    """A box of *side* pixels, with the theme's mark in it when *on*."""
    boxes.fill(p, x, y, side, side, style.CHECK_BG_ON if on else style.FRAME_BG, "row_rounding")
    if not on:
        boxes.outline(p, x, y, side, side, style.SCROLLBAR_GRAB_HOVERED, "row_rounding")
    else:
        style.check_mark(p, x, y, side, style.CHECK_MARK_ON)


def field(p, x: float, y: float, w: float, h: float, focused: bool = False) -> None:
    """The ground of a text field; its outline tells that it has the keyboard."""
    boxes.frame(p, x, y, w, h, style.NAV_CURSOR if focused else style.BORDER, style.FRAME_BG)


def section(p, x: float, y: float, w: float, h: float, title: str) -> None:
    """The heading of a part of a panel: a bar across it with *title*."""
    boxes.row(p, x, y, w, h, palette.HEADER_BG)
    p.text(x + 6.0, y, w - 12.0, h, ALIGN_VCENTER | ALIGN_LEFT, title, palette.HEADER_FG)


def tabs(p, x: float, y: float, w: float, h: float, titles, chosen: int) -> list:
    """A row of tabs as wide as each other; returns ``(left, right, index)`` of each."""
    each = w / max(len(titles), 1)
    places = []
    boxes.fill(p, x, y, w, h, style.TAB, "tab_rounding")
    for index, title in enumerate(titles):
        left = x + index * each
        if index == chosen:
            boxes.fill(p, left, y, each, h, style.HEADER, "tab_rounding")
        p.text(left, y, each, h, ALIGN_CENTER, style.fit_text(p, title, each - 4.0),
               style.TEXT if index == chosen else style.DIM)
        places.append((left, left + each, index))
    return places


def scroll_bar(p, track, thumb) -> None:
    """A scroll bar along *track* with its *thumb*, both with ``x``, ``y``, ``w`` and ``h``."""
    p.fill_rect(track.x, track.y, track.w, track.h, palette.SCROLL_TRACK)
    # the thumb is a little thinner than its track, which is what takes the pointer
    thin = 1.0 if min(track.w, track.h) < 8.0 else 1.5
    if track.w < track.h:
        box = (thumb.x + thin, thumb.y, thumb.w - 2.0 * thin, thumb.h)
    else:
        box = (thumb.x, thumb.y + thin, thumb.w, thumb.h - 2.0 * thin)
    boxes.fill(p, *box, palette.SCROLL_THUMB, "grab_rounding")


def slider(p, x: float, y: float, w: float, h: float, share: float, held: bool = False) -> None:
    """A slider in the box ``x, y, w, h``: a thin bar filled to *share* (0 to 1), and its thumb."""
    share = min(max(float(share), 0.0), 1.0)
    knob = 6.0
    bar_h = 4.0
    top = y + (h - bar_h) * 0.5
    boxes.fill(p, x, top, w, bar_h, palette.SLIDER_TRACK, "grab_rounding")
    at = x + share * max(w - knob, 0.0)
    if share > 0.0:
        boxes.part(p, x, top, w, bar_h, 0.0, min((at - x + knob * 0.5) / max(w, 1.0), 1.0),
                   palette.SLIDER_FILL, "grab_rounding")
    boxes.fill(p, at, y + 2.0, knob, h - 4.0,
               palette.SLIDER_THUMB_HELD if held else palette.SLIDER_THUMB, "grab_rounding")
