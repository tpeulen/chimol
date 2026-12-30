"""The chrome, as one stack, bottom to top.

There were four hand-written orders of the same fifteen things, and they had to
be exact inverses of one another:

* ``paint_under`` -- what is drawn below the floating windows,
* ``paint_over`` -- what is drawn above them,
* ``hit_test`` -- a ladder of ``if`` tests, front to back,
* ``wheel_at`` -- another ladder, front to back.

Nothing checked that they agreed, and they did not. The source records two bugs
from the drift in its own words -- "Order matters and cost a test: ... Hit order
has to match paint order, and the windows are painted last" -- and both are the
same fault: a thing you can see on top of another thing does not receive the
click, or does receive one meant for what is under it. It is unpunished until
some panel grows enough to overlap something it did not overlap yesterday, and
then it is a bug report about transparency.

A stack cannot drift from itself. Each layer says how it is drawn, how it is
hit, and what it does with a wheel notch; painting walks it upwards and both
kinds of pointer test walk it downwards. Adding a panel is one entry, and the
entry is the only place its z-order is written.

Each ``paint``/``hit``/``wheel`` names a method on
:class:`~chimol.ui.gui.InternalGui`. Every one of them **guards itself**: a
layer that is not showing paints nothing and answers ``None``, rather than the
caller knowing which layers are conditional -- that knowledge was the fourth
copy of this list.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Layer:
    """One layer of chrome, and everything that depends on where it is."""

    key: str
    #: ``(painter) -> None``. Draws nothing when the layer is not showing.
    paint: str
    #: ``(x, y) -> Hit | None``. ``None`` means "not mine", so the layer below
    #: is asked. A layer that is drawn but not clickable -- a tooltip, the
    #: progress scrim's backdrop -- leaves this ``None``.
    hit: str | None = None
    #: ``(x, y, steps) -> bool``. True when the notch was taken. A layer that
    #: does not scroll but *covers* the scene still takes it: zooming the
    #: molecule behind a panel is the failure the wheel routing exists to
    #: prevent.
    wheel: str | None = None
    #: Drawn even with the panel hidden. PyMOL's ``internal_prompt`` and
    #: ``internal_gui`` are separate settings: hiding the object list to see
    #: the molecule is not a reason to lose the only way of typing at it --
    #: which in a browser is the only way.
    reduced: bool = False


#: The key of the layer that *is* the floating windows. Everything before it is
#: drawn under them, everything after over them -- which is also where the
#: paint cache splits (see ``paint_blocks``).
WINDOWS = "windows"


#: Bottom to top. The order on screen, and so the order of every test.
CHROME_LAYERS: tuple[Layer, ...] = (
    Layer("info", paint="_paint_info", hit="_hit_info", wheel="_wheel_info",
          reduced=True),
    Layer("sequence", paint="_paint_sequence", hit="_hit_sequence",
          wheel="_wheel_sequence"),
    # The docked column's background: one continuous column rather than two
    # floating boxes with the scene showing between them, which reads as a hole
    # in the panel. It is backdrop, so it is not hit -- the rows above it are.
    Layer("column", paint="_paint_column", wheel="_wheel_column"),
    Layer("panel", paint="_paint_docked_panel", hit="_hit_panel"),
    Layer("wizard", paint="_paint_wizard", hit="_hit_wizard"),
    # The mouse-mode block is *backdrop*, and a panel dragged over it must
    # cover it: drawn after the windows it covered the Demo window's own title
    # bar, which is the window you opened to switch it on.
    Layer("block", paint="_paint_docked_block", hit="_hit_block"),
    Layer("prompt", paint="_paint_prompt"),
    Layer("command", paint="_paint_command", hit="_hit_command", reduced=True),
    # In the scene rather than in a window: the question it answers -- "why is
    # this frame slow" -- is asked while the scene is being driven, and a
    # window would have to be dragged out of the way of the thing measured.
    Layer("nerd", paint="_paint_nerd", hit="_hit_nerd"),

    Layer(WINDOWS, paint="_paint_all_windows", hit="_window_hit",
          wheel="_wheel_windows"),

    Layer("menubar", paint="_paint_menubar", hit="_hit_menubar", reduced=True),
    Layer("toolbar", paint="_paint_toolbar", hit="_hit_toolbar", reduced=True),
    Layer("splitter", paint="_paint_splitter", hit="_hit_splitter"),
    Layer("status", paint="_paint_status", hit="_hit_status"),
    # Under the menus: a tour points *at* a menu, so it must not cover the one
    # it has just told the user to open. It was painted over them and hit-tested
    # under them, which is both ways round at once.
    Layer("tour", paint="_paint_tour", hit="_hit_tour"),
    Layer("menu", paint="_paint_menus", hit="_hit_menu", wheel="_wheel_menu"),
    Layer("tooltip", paint="_paint_tooltip"),
    # Last, and after the tooltip: it is modal, so nothing may draw over it. A
    # tooltip surfacing above a scrim would say the chrome beneath is live,
    # which is exactly what the scrim is there to deny.
    Layer("progress", paint="_paint_progress"),
)

#: Split at the windows, so the two furniture halves can be cached apart.
UNDER_LAYERS = CHROME_LAYERS[:[l.key for l in CHROME_LAYERS].index(WINDOWS)]
OVER_LAYERS = CHROME_LAYERS[[l.key for l in CHROME_LAYERS].index(WINDOWS) + 1:]

__all__ = ["CHROME_LAYERS", "OVER_LAYERS", "UNDER_LAYERS", "WINDOWS", "Layer"]
