"""PyMOL's object panel, drawn inside the viewport instead of beside it.

PyMOL puts its object list *in* the 3-D window: the names and their A/S/H/L/C
menus sit over the scene in the top-right corner, and the sequence runs along
the top. That is not decoration. A panel docked next to the view is a second
widget with its own font, its own metrics and its own idea of how much room it
needs, and it drifts out of step with the thing it is describing -- which is why
the spacing of five buttons became a question at all.

Drawn here, the panel is part of the picture: it scales with the view, it costs
no layout negotiation, and a screenshot of the viewport contains it.

The geometry is deliberately separate from the drawing. Layout and hit-testing
are plain arithmetic over rectangles and can be tested without a GL context or a
window; only :meth:`InternalGui.paint` needs a painter. Every click is turned
into a **command string** rather than a direct call, so the panel drives the
viewer through exactly the path a typed command takes, and nothing can be done
here that could not be scripted.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from chimol.i18n import mark

logger = logging.getLogger(__name__)

from ..input.mouse_modes import (
    BUTTON_COLUMNS,
    DEFAULT_RING,
    MODE_NAMES,
    next_mode,
    rows_for,
)
from ..menus.objects import OBJECT_MENUS, MenuEntry, quote_selection_name, targets_for
import emtk
from emtk.widgets.command_line import HINT, CommandLine

#: What the prompt says. emtk draws a command line for whoever asks and
#: cannot know whose it is, so the name is chimol's to supply -- here, once,
#: for both the widget's echo and the chrome that paints the prompt.
PROMPT = "ChiMOL>"
from emtk.widgets.icons import draw_eye
from emtk.widgets.text_field import TextField
from emtk.widgets.progress import ProgressOverlay
from emtk.painter import (
    ALIGN_CENTER,
    ALIGN_LEFT,
    ALIGN_RIGHT,
    ALIGN_VCENTER,
)

from emtk.events import CONTROL_MODIFIER, SHIFT_MODIFIER

from .. import palette
from ..text import BASE_FONT_PT, char_width, code_face, text_width  # noqa: F401

#: The zones a window press can land in, reported as `Hit.row`.
_WINDOW_TITLE = 0
_WINDOW_BODY = 1
_WINDOW_RESIZE = 2
_WINDOW_COLLAPSE = 3
_WINDOW_CLOSE = 4

#: How thick the band along an edge is that a dragged window sticks to, in logical pixels.
SNAP_HINT_BAND = 3.0


def _tour_lines(text: str, width: float, colour, measure=len) -> list:
    """Wrap *text* into ``(line, colour, is_code)``, keeping code spans whole.

    A command marked with backticks gets its own line rather than being wrapped
    into the prose: split across a line break it is no longer something anyone
    can read off and type, which is the one thing a tour's instruction is for.
    """
    out: list = []
    for paragraph in str(text).split("\n"):
        for chunk in _split_code(paragraph):
            body, is_code = chunk
            if not body.strip():
                continue
            wrapped = [body] if is_code else _wrap_lines(body, width, measure)
            for line in wrapped:
                out.append((line, colour, is_code))
    return out


def _split_code(text: str) -> list:
    """Split on backticks into ``(text, is_code)`` runs."""
    parts = str(text).split("`")
    return [(part, index % 2 == 1) for index, part in enumerate(parts)]


def _letters_that_fit(text: str, width: float, measure) -> int:
    """How many letters of *text* fit in *width*; at least one, so that a wrap ends."""
    low, high = 1, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if measure(text[:middle]) <= width:
            low = middle
        else:
            high = middle - 1
    return low


def _wrap_lines(text: str, width: float, measure=len) -> list[str]:
    """Break *text* into lines no wider than *width*.

    *measure* gives the width of a text: ``len`` for text in the ``code`` face,
    whose letters are all as wide as each other, or a function that measures
    the interface face in pixels (:func:`chimol.ui.text.text_width`). Existing
    newlines are kept -- the info text is written as lines -- and a long run
    with nowhere to break is cut rather than allowed to run off the panel,
    which is what a file path does.

    It must not invent blank lines, and that is not hypothetical: this split on
    ``" "``, so the *padding* in a column-aligned listing became a run of empty
    "words". Each one appended a space, the line overflowed at exactly the wrap
    width, and the remainder came out as a whitespace-only line -- so
    ``help_settings`` was double-spaced, with every third name cut mid-word
    (``cartoon_flat_she``). Any text laid out in columns hit it.
    """
    out: list[str] = []
    for paragraph in str(text).splitlines() or [""]:
        if not paragraph.strip():
            # A real blank line in the source, kept: `help` separates its
            # heading from its listing with one.
            out.append("")
            continue
        rest = paragraph
        while measure(rest) > width:
            fits = _letters_that_fit(rest, width, measure)
            # Break at the last space that fits, so a name is not cut in half.
            cut = rest.rfind(" ", 0, fits + 1)
            if cut <= 0:
                cut = fits           # one unbroken run: cut it, as a path needs
            out.append(rest[:cut].rstrip())
            rest = rest[cut:].lstrip(" ")
            if not rest:
                break
        if rest:
            out.append(rest.rstrip())
    return out

#: The movie transport, left to right: glyph and the command it runs.
MOVIE_BUTTONS: tuple[tuple[str, str], ...] = (
    ("|\u25c0", "frame 1"),
    ("\u25c0", "frame -1"),
    ("\u25a0", "mstop"),
    ("\u25b6", "mplay"),
    ("\u25b6\u25b6", "frame +1"),
    ("\u25b6|", "frame last"),
    # PyMOL's three at the right of the transport, which were missing: the
    # sequence, rocking, and full screen.
    ("S", "set seq_view, toggle"),
    ("\u25bc", "rock"),
    ("F", "full_screen"),
)

#: What each transport button does, by the command it issues -- its tooltip.
#: A tooltip that echoes "frame -1" says nothing to someone who never typed it.
MOVIE_TOOLTIPS: dict[str, str] = {
    "mplay": mark("play the movie"), "mstop": mark("stop the movie"),
    "frame 1": mark("go to the first frame"), "frame first": mark("go to the first frame"),
    "frame -1": mark("step one frame back"), "backward": mark("step one frame back"),
    "frame +1": mark("step one frame forward"), "forward": mark("step one frame forward"),
    "frame last": mark("go to the last frame"), "mtoggle": mark("play / stop"),
    "set seq_view, toggle": mark("show or hide the sequence strip"),
    "rock": mark("rock the view back and forth"),
    "full_screen": mark("full screen on / off"),
}

#: The C button's rainbow, left to right.
#:
#: RGB triples, so nothing has to parse a hex colour.
COLOR_BUTTON_STOPS = (
    (255, 0, 0),
    (255, 255, 0),
    (0, 255, 0),
    (0, 255, 255),
    (0, 0, 255),
)


def _grey_of(colour: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the dimmed grey a disabled ``C`` button shows instead of *colour*.

    Parameters
    ----------
    colour : tuple of int
        An RGB triple, 0-255.

    Returns
    -------
    tuple of int
        A neutral grey of the same lightness band.

    Notes
    -----
    A third of the HSV *value*, which is simply the largest of the three
    components, plus 60. Every rainbow stop is fully saturated, so this is 145
    for all five of them: the disabled button is a flat grey, which is the
    point.
    """
    grey = max(colour[:3]) // 3 + 60
    return grey, grey, grey


@dataclass
class GuiWindow:
    """A draggable window drawn inside the viewport.

    What every panel is drawn in: the panels are part of the scene's viewport,
    so that the desktop app and the browser run one code path, and each can be
    moved and folded away.

    Behaviour is Dear ImGui's, from its own source rather than from memory:
    a 32x32 floor (`WindowMinSize`), a 1-pixel border, a **4-pixel** grab
    reach outside the edge so a resize is catchable (`WindowBorderHoverPadding`
    -- an edge exactly one pixel wide is not a target), a corner grip roughly
    1.1 line-heights across, and **double-clicking the title bar collapses**.

    Attributes
    ----------
    key : str
        Identity, for hit reporting and for whoever owns the contents.
    title : str
        Drawn in the title bar.
    x, y, w, h : float
        Frame rectangle in logical pixels. ``h`` is the *uncollapsed* height and
        is kept while collapsed, so unfolding restores the size.
    collapsed : bool
        Only the title bar is drawn.
    visible : bool
        Off means not drawn and not hit-testable.
    closable, resizable, movable : bool
        Which decorations the window carries.
    body : callable or None
        ``(painter, rect) -> None``, drawing the contents. Kept as a callback so
        this class stays what it is -- a frame -- and knows nothing about
        density contours or hierarchies.
    on_press, on_drag : callable or None
        ``(x, y, rect) -> bool``, the input half of ``body``. A panel that can
        be drawn but not touched is a picture, and every panel moving in here
        has something to drag -- a contour level, a hierarchy row. Returning
        true consumes the event, which is what stops a drag inside a window
        also rotating the molecule behind it.
    on_release : callable or None
        ``() -> None``, for a panel that batches work until the drag ends --
        which is how a contour drag avoids rebuilding an isosurface per mouse
        move.
    lines : list of str
        Drawn instead when there is no ``body``; enough for a text panel.
    """

    key: str
    title: str = ""
    x: float = 40.0
    y: float = 40.0
    w: float = 260.0
    h: float = 160.0
    collapsed: bool = False
    visible: bool = True
    closable: bool = True
    #: What this window was created with, for `reset_windows`. Filled in when
    #: it is added, so a layout dragged into a corner can always be undone.
    defaults: Optional[dict] = None
    #: The size the window asked for, kept so a clamp can be undone.
    #:
    #: `layout_windows` used to clamp `w`/`h` in place, which is destructive:
    #: the clamp only ever shrinks, so a viewport that was briefly narrow --
    #: including the **0x0** one every window sees before the first frame is
    #: laid out -- collapsed the window to `WINDOW_MIN_W` at (0, 0) forever.
    #: A window opened before the first draw was 102px wide with its close
    #: button nowhere near where it appeared to be. Clamping from this instead
    #: means a window shrinks to fit and grows back when there is room.
    desired_w: float = 0.0
    desired_h: float = 0.0
    #: Whether Escape and a click elsewhere put this window away.
    #:
    #: False for chrome -- the object list and the mouse block are *part of the
    #: viewport*, and dismissing them with a stray click is how someone loses
    #: the panel they were using and has to find the menu entry that brings it
    #: back. True for a window that is consulted and closed, like Settings.
    #: Distinct from `closable`, which only says whether the title bar has an
    #: `x`: the chrome windows have one and still must not vanish on a miss.
    transient: bool = False
    resizable: bool = True
    movable: bool = True
    #: A corner this window is glued to ("top-right", "bottom-left", ...).
    #: Set when a drag snaps it into a corner, cleared when a drag takes it
    #: away; an anchored window follows its corner when the viewport resizes.
    anchor: str | None = None
    #: The smallest frame this window's contents can be used at, in logical
    #: pixels. The framework clamps a resize and a restored layout to it, so
    #: a panel is never squeezed below the height at which its controls stop
    #: being controls (a histogram row that is not a histogram, a slider
    #: under a button). Zero means the framework floor (``WINDOW_MIN_W/H``);
    #: a panel that knows its own floor sets it when it builds the window.
    min_w: float = 0.0
    min_h: float = 0.0
    #: Folded by the layout because the viewport is narrow, not by the user: unfolded again when it widens.
    #: A user who unfolds it while narrow keeps it open (`narrow_user`) until the viewport widens.
    narrow_auto: bool = False
    narrow_user: bool = False
    body: Optional[Callable[[object, "Rect"], None]] = None
    on_press: Optional[Callable[[float, float, "Rect"], bool]] = None
    #: ``(x, y, rect) -> bool`` -- a **right**-press in the body. The context
    #: menu hook: a panel that offers per-item settings (the density stack)
    #: opens them on the row under the cursor rather than growing permanent
    #: controls. Optional and separate from `on_press`, which keeps its
    #: left-press-only meaning everywhere else.
    on_context: Optional[Callable[[float, float, "Rect"], bool]] = None
    #: ``(x, y, steps, rect) -> bool`` -- a **wheel notch** in the body, for
    #: the panels with more rows than pixels. Routed by the renderer's wheel
    #: handler, which otherwise zooms the molecule behind a list too long to
    #: read -- exactly the failure the menu and info-panel scrolls exist to
    #: stop.
    on_wheel: Optional[Callable[[float, float, int, "Rect"], bool]] = None
    #: Bumped by a body that **owns** the state it draws and just changed it:
    #: a list it scrolled, a field it typed into. Cheap, local, and next to
    #: the mutation, which is the only place a counter is honest.
    #:
    #: It is not the general answer, and was never enough on its own. A body
    #: that draws state written from *outside* it -- the playback loop's frame
    #: number, the object list -- has no such moment to bump in, and the
    #: counter's rule ("everything that writes must bump") then lives in code
    #: that has never heard of this window. See `body_key` for that half.
    body_revision: int = 0
    #: ``() -> object`` -- what the body is about to draw, as a comparable
    #: value (:mod:`emtk.redraw`). Given one, the chrome keys this window's
    #: cached vertices on it and the revision above becomes optional: a body
    #: that *says* what it draws cannot be cached past a change, and nothing
    #: has to remember to bump anything.
    #:
    #: Leaving it ``None`` is not a hole: a window that does not say what it
    #: draws is keyed on the whole `chrome_fingerprint`, which is what a
    #: window's block compared before windows had blocks of their own, and is
    #: still cached through camera motion -- the only time anyone is watching
    #: the frame rate. Declare one to be cached more tightly than that, or
    #: when the body draws something the fingerprint has never heard of.
    body_key: Optional[Callable[[], object]] = None
    #: ``(x, y, rect) -> bool`` -- a **double**-press in the body. Distinct
    #: from `on_press` for the panels whose single press already means
    #: something else (the density histogram: press grabs a marker, a double
    #: on empty space adds one) -- without the hook those had to guess from
    #: timing, and the chrome already knows.
    on_double: Optional[Callable[[float, float, "Rect"], bool]] = None
    #: An object with ``key(key, text, modifiers) -> bool``. Set by a window
    #: whose body hosts something typable; pressing in the body focuses it.
    on_key: Optional[object] = None
    on_drag: Optional[Callable[[float, float, "Rect"], bool]] = None
    on_release: Optional[Callable[[], None]] = None
    #: ``(x, y, rect) -> bool`` -- where the pointer is, with no button down.
    #:
    #: Called on **every** window that wants it, whether or not the pointer is
    #: inside its body, so a panel that lights something up under the cursor
    #: can also put it out again when the cursor leaves. (The alternative --
    #: telling only the window under the pointer -- means the last thing
    #: hovered stays lit for ever, which is worse than no hover at all.)
    #: Returning true asks for a repaint.
    #:
    #: The chrome had no hover for bodies at all: the dbg window carried a
    #: `hover()` method that nothing ever called, and highlighting the dye
    #: position under the cursor in the 3-D view is not something a panel can
    #: do from presses.
    on_hover: Optional[Callable[[float, float, "Rect"], bool]] = None
    #: ``(x, y, rect) -> str | None``: what the control under the cursor does,
    #: for the chrome's hover tooltip. The body knows its own controls.
    on_tooltip: Optional[Callable[[float, float, "Rect"], Optional[str]]] = None
    lines: list[str] = field(default_factory=list)

    def content_key(self) -> object:
        """What this body is about to draw -- :mod:`emtk.redraw`'s protocol.

        `emtk.redraw.content_key` asks for this by name, which is where the
        exception safety lives: a body whose summary raises is redrawn rather
        than taking the window down.
        """
        if self.body_key is None:
            return emtk.redraw.always()
        return self.body_key()


@dataclass
class SequenceRow:
    """One object's sequence, as the strip shows it.

    Attributes
    ----------
    name : str
        Object name, drawn at the left as PyMOL's ``seq_view_label_mode 0`` does.
    codes : str
        One-letter residue codes -- PyMOL's ``seq_view_format 0``, its default.
    numbers : list of int
        Residue numbers, labelled every ``LABEL_SPACING`` as PyMOL labels them.
    selected : set of int
        Indices currently selected, highlighted the way PyMOL highlights them.
    """

    name: str
    codes: str
    #: The object this row belongs to, so its colours can be re-read without
    #: going back through the window that built the row.
    object_id: str = ""
    #: The chain this row is, or ``""`` for an object with none. PyMOL's
    #: sequence viewer is one row **per chain**, and its label is the object
    #: and the chain in slash syntax (`1f5n/A`) -- a single row per object
    #: cannot say which chain a residue number belongs to, and residue numbers
    #: repeat across chains.
    chain: str = ""
    #: Column -> residue index in the *object*. A per-chain row is a slice of
    #: the object's residues, so its columns are not the object's indices and
    #: everything downstream -- the selection, the 3-D highlight -- speaks the
    #: object's.
    residue_indices: list[int] = field(default_factory=list)
    numbers: list[int] = field(default_factory=list)
    selected: set[int] = field(default_factory=set)
    #: Per-residue RGB, as the structure is coloured. A sequence in one colour
    #: is a different picture from the molecule it indexes: colouring by chain
    #: or by spectrum means nothing if the strip does not show it.
    colors: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class WizardRow:
    """One line of the wizard panel, in PyMOL's own shape.

    PyMOL's `Wizard.get_panel` returns `[code, label, action]` per row, where
    the code is 1 for the banner, 2 for a button whose action is a command, and
    3 for a pop-up whose action names a menu the wizard supplies. That is the
    whole vocabulary, and it is enough for every wizard it ships -- so it is
    the vocabulary here, with the codes spelled out.

    Attributes
    ----------
    kind : {"title", "button", "menu"}
        What the row is.
    label : str
        What it says. A pop-up row carries its current value in the label, as
        PyMOL's do (`Mutate to LYS`, `Hydrogens: auto`), because there is
        nowhere else to show it.
    action : str
        A command for a button; a menu **tag** for a pop-up, resolved by
        whoever supplied the panel.
    """

    kind: str
    label: str
    action: str = ""


@dataclass
class GuiRow:
    """One line of the panel: a molecule, a group, or the ``all`` header."""

    name: str
    enabled: bool = True
    is_header: bool = False
    is_group: bool = False
    #: Whether a group row is expanded. Drawn as the disclosure marker, and it
    #: is what a click on the name toggles -- a group has no visibility of its
    #: own to switch, so the click has to mean something else than it does on a
    #: molecule.
    group_open: bool = True
    #: PyMOL's ``sele`` pseudo-object: always present, pinned to the bottom of
    #: the list, and not backed by a real molecule.
    is_selection: bool = False
    #: A measurement (`distance`, `angle`, ...). Listed under `sele` because a
    #: measurement **is an object** in PyMOL -- it has a name and an on/off
    #: switch -- and they are derived from the molecules above them.
    is_measurement: bool = False
    indent: int = 0
    detail: str = ""
    #: A small picture for this row (a volume's MIP thumbnail, PRD-126
    #: WP11), drawn before the name; ``None`` on every other row. An
    #: opaque host object -- the painter blits it through the chrome image
    #: atlas and never looks inside.
    image: object = None


@dataclass(frozen=True)
class Rect:
    """An axis-aligned rectangle in widget pixels."""

    x: float
    y: float
    w: float
    h: float

    def contains(self, px: float, py: float) -> bool:
        """Whether ``(px, py)`` lies inside."""
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h


@dataclass(frozen=True)
class Hit:
    """What sits under the cursor."""

    kind: str            # "name" | "button" | "menu" | "" (nothing)
    row: int = -1
    key: str = ""        # button key, for kind == "button"
    entry: MenuEntry | None = None
    submenu: bool = False


@dataclass
class _OpenMenu:
    """A menu currently on screen.

    Attributes
    ----------
    owner : MenuEntry or None
        The parent's entry this menu hangs off. Held by identity rather than by
        label: two submenus at different depths share a label -- ``by element``
        opens a menu whose one entry is also ``by element`` -- and matching on
        the text kept the wrong one open.
    affinity : int
        Which side of its parent the menu was placed on: ``+1`` right, ``-1``
        left. PyMOL's ``PlacementAffinity``, and inherited for the same reason:
        once a chain has flipped left against the window edge, its own children
        keep going left rather than zig-zagging back across the parent.
    """

    title: str
    target: str
    entries: Sequence[MenuEntry]
    x: float
    y: float
    parent: _OpenMenu | None = None
    item_rects: list[tuple[Rect, MenuEntry]] = field(default_factory=list)
    rect: Rect = Rect(0, 0, 0, 0)
    owner: MenuEntry | None = None
    affinity: int = 1
    #: Pixels the content is shifted up when the menu is taller than the
    #: window, and how far it may go. PyMOL scrolls a long pop-up rather than
    #: wrapping it into columns, because the column break lands wherever the
    #: window height happens to put it and takes the grouping with it.
    scroll: float = 0.0
    max_scroll: float = 0.0
    #: Height of one screenful of entries, set by the layout. A menu too tall
    #: for the window is read a **page** at a time -- the arrows in its title
    #: row turn the page -- because a wheel is not available to every hand and
    #: a menu whose remainder can only be reached by scrolling is a menu whose
    #: remainder most people never see.
    page_px: float = 0.0




def _glyph_of(command: str) -> str:
    """Return the transport glyph bound to *command*."""
    for glyph, bound in MOVIE_BUTTONS:
        if bound == command:
            return glyph
    return "?"


def _residue_color(row: SequenceRow, index: int) -> tuple[int, int, int]:
    """Return the colour a residue is drawn in, from the structure's own.

    A sequence in one flat colour is a different picture from the molecule it
    indexes: colouring by chain or by spectrum says nothing if the strip does
    not show the same thing.
    """
    if index < len(row.colors):
        red, green, blue = row.colors[index][:3]
        return (
            int(max(0.0, min(1.0, red)) * 255),
            int(max(0.0, min(1.0, green)) * 255),
            int(max(0.0, min(1.0, blue)) * 255),
        )
    return palette.SEQ_FG
