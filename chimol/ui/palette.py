"""The colours of ChiMOL's interface, taken from emtk's theme.

ChiMOL names a colour by what it is for (``ENABLED_FG``, ``SEQ_BG``); :data:`ROLES` says which
colour of :mod:`emtk.style` that is. The name is looked up **while drawing**::

    from chimol.ui import palette
    p.fill_rect(x, y, w, h, palette.PANEL_BG)

so that a change of the theme (:func:`emtk.theme.apply_theme`) reaches everything that is drawn
after it. Never import a colour by name (``from ..palette import PANEL_BG``) and never keep one
in a constant: that is the colour of the theme that was there at the import.
``tests/test_interface_theme.py`` checks both.

A few colours are not a theme's to choose:

* the pink of a selected residue, which is the pink of the selection in the 3-D view;
* the rainbow of the colour button and the colours of the residues, which are the molecule's.
  The letters of the sequence strip are drawn in them through :func:`readable`.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from emtk import style

__all__ = ["DERIVED", "FIXED", "READABLE_PAIRS", "ROLES", "blend", "readable"]

#: The name in ChiMOL -> the name in :mod:`emtk.style`.
ROLES: dict[str, str] = {
    # the object list, the mouse block and the wizard
    "PANEL_BG": "WINDOW_BG",
    "ROW_HOVER_BG": "HEADER_HOVERED",
    "HEADER_BG": "PANEL_HEADER",
    "HEADER_FG": "TEXT",
    "ENABLED_FG": "TEXT",
    "DISABLED_FG": "DIM",
    "BUTTON_BG": "BUTTON",
    "BUTTON_FG": "TEXT",
    "BUTTON_EDGE": "BORDER",
    "HOVER_BG": "BUTTON_HOVERED",
    "BUTTON_ON_BG": "BUTTON_ACTIVE",
    "BUTTON_OFF_FG": "DIM",
    "BLOCK_LINK_FG": "TEXT_LINK",
    "BLOCK_HEAD_FG": "DIM",
    "BLOCK_FG": "TEXT",
    "SPLITTER_FG": "SEPARATOR",
    # scroll bars and sliders
    "SCROLL_TRACK": "SCROLLBAR_BG",
    "SCROLL_THUMB": "SCROLLBAR_GRAB",
    "SLIDER_TRACK": "TRACK_BG",
    "SLIDER_FILL": "SLIDER_GRAB",
    "SLIDER_THUMB": "SCROLLBAR_GRAB_ACTIVE",
    "SLIDER_THUMB_HELD": "THUMB_HELD",
    #: The bars of a histogram whose levels are drawn over it in their own colours.
    "HISTOGRAM": "SCROLLBAR_GRAB",
    # menus and tooltips
    "MENU_BG": "POPUP_BG",
    "MENU_FG": "TEXT",
    "MENU_DISABLED_FG": "TEXT_DISABLED",
    "MENU_SEL_BG": "MENU_ITEM_HOVERED",
    "MENU_EDGE": "BORDER",
    "MENU_TITLE_FG": "DIM",
    # the bars along the top
    "MENUBAR_BG": "MENU_BAR_BG",
    "MENUBAR_FG": "TEXT",
    "MENUBAR_SEL_BG": "MENU_ITEM_HOVERED",
    "TOOLBAR_BG": "WINDOW_BG",
    "TOOLBAR_FG": "TEXT",
    "TOOLBAR_HOVER_BG": "HEADER_HOVERED",
    "TOOLBAR_ON_BG": "HEADER",
    "TOOLBAR_ON_FG": "TEXT",
    # the sequence strip: a field, on whose ground the colours of the residues show best
    "SEQ_BG": "FRAME_BG",
    "SEQ_FG": "TEXT",
    "SEQ_NAME_FG": "TEXT",
    "SEQ_NUMBER_FG": "DIM",
    # windows
    "WINDOW_BG": "WINDOW_BG",
    "WINDOW_TITLE_BG": "TITLE_BG",
    "WINDOW_TITLE_ACTIVE_BG": "TITLE_BG_ACTIVE",
    "WINDOW_BORDER": "BORDER",
    "WINDOW_GRIP": "SCROLLBAR_GRAB_HOVERED",
    "WINDOW_FG": "TEXT",
    "WINDOW_DIM_FG": "DIM",
    "WINDOW_ERROR_FG": "TEXT_DANGER",
    #: What marks the edge a dragged window sticks to.
    "SNAP_HINT": "NAV_CURSOR",
    # the guided tour; its ring is the one warm colour, so that it is found at a glance
    "TOUR_RING": "DRAG_DROP_TARGET",
    "TOUR_BG": "POPUP_BG",
    "TOUR_TITLE_FG": "TEXT",
    "TOUR_FG": "TEXT",
    "TOUR_DIM_FG": "DIM",
    "TOUR_CODE_FG": "TEXT",
    "TOUR_CODE_BG": "CODE_BG",
    # the text over the scene: the info panel, the command line, the frame's numbers
    "INFO_FG": "TEXT",
    "INFO_EDGE": "BORDER",
    "CMD_PROMPT_FG": "TEXT_LINK",
    "CMD_TEXT_FG": "TEXT",
    "CMD_HINT_FG": "DIM",
    "CMD_ECHO_FG": "TEXT_LINK",
    "CMD_MESSAGE_FG": "TEXT",
    "CMD_ERROR_FG": "TEXT_DANGER",
    "CMD_CARET_FG": "TEXT",
}

#: The opacity of a ground that lies over the scene, 0 to 255. The scene behind may be black or
#: white: this much of the theme's ground keeps the text on it readable over both.
OVERLAY_ALPHA = 248


def blend(over, under, share: float) -> tuple[int, int, int]:
    """*share* of the colour *over* and the rest of *under*, opaque."""
    return tuple(round(a * share + b * (1.0 - share)) for a, b in zip(over[:3], under[:3]))


def _button_off() -> tuple:
    """The box of a button on an object that is switched off: a third of the button's colour."""
    ground = style.composite(style.WINDOW_BG, (0, 0, 0, 255))
    return blend(style.composite(style.BUTTON, ground), ground, 0.35)


def _role(name: str, part: str) -> tuple:
    return getattr(style.button_role(name, style.WINDOW_BG), part)


#: The names that are made from more than one of the theme's colours.
DERIVED: dict[str, Callable[[], tuple]] = {
    "BUTTON_OFF_BG": _button_off,
    "OVERLAY_BG": lambda: style.with_alpha(style.WINDOW_BG, OVERLAY_ALPHA),
    # the one button of a window that goes on with its task
    "PRIMARY_BG": lambda: _role("primary", "fill"),
    "PRIMARY_HOVER_BG": lambda: _role("primary", "hovered"),
    "PRIMARY_FG": lambda: _role("primary", "text"),
}

#: The names whose colour is the same in every theme.
FIXED: dict[str, tuple] = {
    "SEQ_SELECTED_BG": (255, 96, 176),
    "SEQ_SELECTED_FG": (0, 0, 0),
}

#: ``(text, ground)`` of what is read in the interface. Each pair keeps 4.5:1 in every theme of
#: emtk. An entry of a menu that cannot be chosen (``MENU_DISABLED_FG``) is not among them.
READABLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("ENABLED_FG", "PANEL_BG"), ("DISABLED_FG", "PANEL_BG"), ("ENABLED_FG", "ROW_HOVER_BG"),
    ("HEADER_FG", "HEADER_BG"), ("BUTTON_FG", "BUTTON_BG"), ("BUTTON_FG", "HOVER_BG"),
    ("BUTTON_FG", "BUTTON_ON_BG"),
    ("BUTTON_OFF_FG", "BUTTON_OFF_BG"), ("BLOCK_LINK_FG", "PANEL_BG"),
    ("BLOCK_HEAD_FG", "PANEL_BG"), ("BLOCK_FG", "PANEL_BG"),
    ("MENU_FG", "MENU_BG"), ("MENU_FG", "MENU_SEL_BG"), ("MENU_TITLE_FG", "MENU_BG"),
    ("MENUBAR_FG", "MENUBAR_BG"), ("MENUBAR_FG", "MENUBAR_SEL_BG"),
    ("TOOLBAR_FG", "TOOLBAR_BG"), ("TOOLBAR_FG", "TOOLBAR_HOVER_BG"),
    ("TOOLBAR_ON_FG", "TOOLBAR_ON_BG"),
    ("SEQ_FG", "SEQ_BG"), ("SEQ_NAME_FG", "SEQ_BG"), ("SEQ_NUMBER_FG", "SEQ_BG"),
    ("SEQ_SELECTED_FG", "SEQ_SELECTED_BG"),
    ("WINDOW_FG", "WINDOW_BG"), ("WINDOW_FG", "WINDOW_TITLE_BG"),
    ("WINDOW_FG", "WINDOW_TITLE_ACTIVE_BG"), ("WINDOW_DIM_FG", "WINDOW_BG"),
    ("WINDOW_ERROR_FG", "WINDOW_BG"), ("WINDOW_FG", "HISTOGRAM"),
    ("PRIMARY_FG", "PRIMARY_BG"),
    ("PRIMARY_FG", "PRIMARY_HOVER_BG"),
    ("TOUR_TITLE_FG", "TOUR_BG"), ("TOUR_FG", "TOUR_BG"), ("TOUR_DIM_FG", "TOUR_BG"),
    ("TOUR_CODE_FG", "TOUR_CODE_BG"),
    ("INFO_FG", "OVERLAY_BG"), ("CMD_PROMPT_FG", "OVERLAY_BG"), ("CMD_TEXT_FG", "OVERLAY_BG"),
    ("CMD_HINT_FG", "OVERLAY_BG"), ("CMD_ECHO_FG", "OVERLAY_BG"),
    ("CMD_MESSAGE_FG", "OVERLAY_BG"), ("CMD_ERROR_FG", "OVERLAY_BG"),
)


def __getattr__(name: str) -> tuple:
    role = ROLES.get(name)
    if role is not None:
        return getattr(style, role)
    if name in DERIVED:
        return DERIVED[name]()
    if name in FIXED:
        return FIXED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@lru_cache(maxsize=4096)
def readable(colour: tuple, ground: tuple, ratio: float = 4.5) -> tuple[int, int, int]:
    """*colour*, made lighter or darker until text in it can be read on *ground*.

    Parameters
    ----------
    colour, ground : tuple of int
        0-255. The ground counts as opaque.
    ratio : float
        The contrast to reach; 4.5 is what WCAG asks of body text.

    Returns
    -------
    tuple of int
        The colour itself when it can be read; else mixed with as little white or black as it
        takes, so that a blue stays a blue.
    """
    colour = tuple(int(part) for part in colour[:3])
    if style.contrast_ratio(colour, ground) >= ratio:
        return colour
    end = (255, 255, 255) if style.is_dark(ground) else (0, 0, 0)
    for step in range(1, 20):
        mixed = blend(end, colour, step / 20.0)
        if style.contrast_ratio(mixed, ground) >= ratio:
            return mixed
    return end
