"""InternalGui: the class -- its attributes, ``__init__`` and what no mixin took.

The topical halves are the mixins beside this file; ``_common.py`` is the
module level they all share. Split by tools/split_class.py, bodies verbatim.
"""
from __future__ import annotations

from ._common import (  # noqa: F401
    Any,
    Callable,
    CommandLine,
    DEFAULT_RING,
    GuiRow,
    GuiWindow,
    Hit,
    MenuEntry,
    Optional,
    PROMPT,
    ProgressOverlay,
    Rect,
    Sequence,
    SequenceRow,
    TextField,
    WizardRow,
    _OpenMenu,
)

from chimol.i18n import mark

from .tours import ToursMixin
from .info_panel import InfoPanelMixin
from .windows import WindowsMixin
from .capture import CaptureMixin
from .command_line import CommandLineMixin
from .toolbar import ToolbarMixin
from .menubar import MenubarMixin
from .sequence import SequenceMixin
from .object_panel import ObjectPanelMixin
from .input import InputMixin
from .paint import PaintMixin


class InternalGui(CaptureMixin, ToursMixin, InfoPanelMixin, WindowsMixin, CommandLineMixin, ToolbarMixin, MenubarMixin, SequenceMixin, ObjectPanelMixin, InputMixin, PaintMixin):
    """The object panel, laid out and drawn in the viewport.

    Parameters
    ----------
    run_command : callable, optional
        Receives a command string. Everything the panel does goes through it.
    """

    ROW_H = 17
    #: Pixels of viewport the object list leaves free below itself. A list
    #: that reaches the bottom edge covers the command line and the mouse
    #: block, which are the two things a long list makes you want.
    OBJECT_LIST_MARGIN = 120.0
    #: Width of the object list's scroll bar, when it has one.
    OBJECT_BAR_W = 6.0
    BUTTON_W = 17
    PAD = 6
    MARGIN = 8
    FONT_PT = 8
    MENU_ITEM_H = 18
    MENU_PAD = 6
    #: The gap a separator leaves between two groups of entries.
    SEPARATOR_H = 5
    #: Gap between a submenu and the parent it hangs off, on either side.
    CHILD_GAP = 3
    #: How far one wheel notch scrolls a menu too tall for the window. PyMOL's
    #: `CPopUp::release` translates the block by ten pixels a notch; a row is
    #: the better unit, because ten pixels is not a multiple of the row height
    #: and every notch then slices the rows at both edges in half.
    MENU_SCROLL_PX = float(MENU_ITEM_H)
    #: Residue numbers every this many columns -- PyMOL's
    #: ``seq_view_label_spacing``, whose default is 5.
    LABEL_SPACING = 5
    #: Height of one sequence line.
    SEQ_ROW_H = 15
    #: Height of the scrollbar under the strip.
    #: The most of the viewport the sequence strip may take.
    SEQ_MAX_FRACTION = 0.33
    SEQ_BAR_H = 9
    #: Line height inside the mouse-mode block. Tighter than a panel row: it is
    #: a dense reference table, and PyMOL sets it close enough that the whole
    #: matrix reads as one thing rather than eight loose lines.
    BLOCK_ROW_H = 14
    #: Grab width of the splitter, in pixels.
    SPLITTER_W = 6
    #: The width at which a tooltip and the tour's text wrap, in font sizes.
    TOOLTIP_EM = 40.0
    #: Height of one row of the command line and of its feedback log.
    CMD_ROW_H = 16
    #: A viewport smaller than this keeps its chrome at full size and folds a window instead of letting it overprint
    #: the others and the molecule: ``{window key: (width, height)}``, folded while the viewport is narrower or lower.
    #: The mouse block goes first; the object list only in a viewport too small to hold it beside the info panel.
    NARROW_FOLDED = {"mouse": (640.0, 420.0), "objects": (420.0, 300.0)}
    #: How narrow and how wide the column may be dragged.
    #: The transport needs a hit target per button, whatever else is in the
    #: column: below this the buttons stop being clickable rather than merely
    #: looking cramped.
    MIN_BUTTON_W = 14.0
    MAX_COLUMN_FRACTION = 0.6

    #: Every length the chrome is laid out with, at scale 1.0. `set_ui_scale`
    #: multiplies each of them onto the instance, so the whole panel -- text,
    #: rows, menus, title bars -- changes size together. Scaling the font alone
    #: leaves 17-pixel rows around 11-pixel text, which is not smaller chrome,
    #: only emptier chrome.
    SCALED_LENGTHS = (
        "ROW_H", "BUTTON_W", "PAD", "MARGIN", "FONT_PT", "MENU_ITEM_H",
        "MENU_PAD", "SEPARATOR_H", "CHILD_GAP", "MENU_SCROLL_PX", "SEQ_ROW_H",
        "SEQ_BAR_H", "MOUSE_LINE_H", "MENUBAR_H", "TOOLBAR_H",
        "WINDOW_TITLE_H", "WINDOW_MIN_W", "WINDOW_MIN_H", "WINDOW_GRIP",
        "BLOCK_ROW_H", "CMD_ROW_H", "INFO_ROW_H",
    )

    #: How big the chrome is drawn, as a multiple of the sizes above. Smaller
    #: than one by default: the chrome is read at a glance and then looked
    #: past, and every pixel it takes is a pixel of the molecule it covers.
    DEFAULT_UI_SCALE = 1.0

    #: What the slider (and `set_ui_scale`) will accept.
    UI_SCALE_MIN = 0.5
    UI_SCALE_MAX = 2.0

    #: The scales the **slider** snaps to. Not every value between 0.5 and 2.0
    #: is worth stopping at: the glyph atlas is baked once, so a scale that
    #: puts a character's advance on a fractional pixel resamples every glyph
    #: and the text goes soft. That is what made 0.85 look pixelated.
    #:
    #: The baked advance is 7 px, so a whole-pixel advance means the scale is a
    #: multiple of 1/7 -- which is the ladder below. Typing an exact value with
    #: ``set internal_gui_scale`` is still honoured to the digit: this snapping
    #: is for the *gesture*, where the user is choosing a size by eye and has
    #: no reason to land between two crisp ones.
    UI_SCALE_STEPS: tuple[float, ...] = tuple(
        round(n / 7.0, 3) for n in range(4, 15)
    )





    def __init__(self, run_command: Callable[[str], None] | None = None) -> None:
        self.visible = True
        #: The gesture holding the pointer (see capture.py); every drag
        #: flag below is a property over this one slot.
        self._capture = None
        #: The live panel objects behind the windows, by key -- parked here by
        #: ``chrome.panels.PanelRegistry`` so a panel outlives the command that
        #: opened it (its window holds a bound method and nothing else keeps it).
        self.panels: dict[str, Any] = {}
        #: Set before anything is laid out, so a panel that is never told a
        #: scale is still smaller than the baked one rather than being the one
        #: place the default does not apply.
        self.ui_scale = 1.0
        self.set_ui_scale(self.DEFAULT_UI_SCALE)
        #: Docked into a column of its own, PyMOL-style. Off by default since
        #: the object list and the mouse block became windows of their own --
        #: draggable, closable, snapped to the right-hand corners at first
        #: start -- but the column code remains for whoever turns it back on.
        self.docked = False
        self.rows: list[GuiRow] = []
        #: The wizard panel, PyMOL's `get_panel()`: rows drawn under the object
        #: list while a wizard is running, and nothing at all when none is.
        self.wizard_rows: list[WizardRow] = []
        #: PyMOL's `get_prompt()`: the line in the top-left of the viewport
        #: telling you what the wizard is waiting for. It is the whole of the
        #: instruction, and a wizard without one is a panel of buttons whose
        #: order nobody can guess.
        self.wizard_prompt: list[str] = []
        #: Resolves a pop-up row's tag into menu entries, supplied with the
        #: panel by whoever is running the wizard.
        self.wizard_menu: Callable[[str], Sequence[MenuEntry]] | None = None
        self._wizard_rect = Rect(0, 0, 0, 0)
        self._wizard_row_rects: list[tuple[Rect, WizardRow]] = []
        self._run_command = run_command
        self._row_rects: list[Rect] = []
        self._button_rects: list[dict[str, Rect]] = []
        self._eye_rects: list[Rect] = []
        #: The hover tooltip: ``(x, y, text)`` while something explains itself.
        self._tooltip: tuple[float, float, str] | None = None

        #: The running guided tour (`chimol.ui.tours.Tour`), or None. A tour points
        #: at one real control at a time and waits for the user to use it; see
        #: :mod:`chimol.ui.tours` for why it waits on *commands* rather than on the
        #: painted control it rings.
        self.tour = None
        self._tour_rect = Rect(0, 0, 0, 0)
        self._tour_next_rect = Rect(0, 0, 0, 0)
        self._tour_close_rect = Rect(0, 0, 0, 0)
        #: The control the current step points at, resolved during paint so the
        #: ring follows a chrome that has since been resized or scrolled.
        self._tour_target = Rect(0, 0, 0, 0)
        self._panel = Rect(0, 0, 0, 0)
        self._hover = Hit("")
        self._menus: list[_OpenMenu] = []
        #: Modal progress reporting. Public, because everything that takes long
        #: enough to notice drives it -- a load, a trace, a surface -- and none
        #: of those live in this class.
        self.progress = ProgressOverlay()
        #: Whether the developer instruments are drawn -- the chrome-size
        #: slider and the frame-rate readout. A figure does not want either.
        self.debug_overlays = False
        #: Nerd mode: the block of numbers in the backdrop. A superset of
        #: `debug_overlays` -- that shows the rate and the chrome-size slider,
        #: this shows where the frame went and what the machine is.
        self.nerd = False
        #: The block's contents, published by the renderer a few times a
        #: second rather than every frame. A readout that changes every frame
        #: invalidates the chrome every frame, which is how switching on an
        #: instrument destroys the thing it measures.
        self.nerd_lines: tuple[str, ...] = ()
        #: The graph series, published on the same cadence and for the same
        #: reason. Tuples, not the collector's deques: the chrome caches on a
        #: fingerprint of what it draws, and a mutable sequence compares equal
        #: to itself after changing.
        self.nerd_graphs: tuple = ()
        #: Where the reader dragged the block to, as fractions of the room it
        #: has -- ``(0.0, 0.0)`` is the corner it starts in. Fractions rather
        #: than pixels so a position saved on one viewport means the same
        #: thing on another. ``None`` means "not dragged this session": read
        #: the display config's ``nerd.position`` instead, which is where a
        #: drag is persisted.
        self._nerd_pos: tuple[float, float] | None = None
        #: The grab offset while the block is being dragged, in pixels.
        self._nerd_drag: tuple[float, float] | None = None
        #: Frames per second, pushed by the renderer. 0 means "not measured",
        #: which is what a still frame and a headless host both are.
        self.fps = 0.0
        self._width = 0
        self._height = 0
        #: Widest name seen, so the panel does not change width every frame.
        self._name_width = 90.0
        #: The mouse mode the bottom-right block describes.
        self.mouse_mode = "three_button_viewing"

        #: Which ring the mode line cycles within.
        self.mouse_ring = DEFAULT_RING
        #: What a click selects, and where the movie is -- both shown there.
        self.selecting = "Residues"
        self.state = (1, 1)
        #: Frames advanced per playback step, and the window a trajectory is
        #: averaged over. PyMOL has neither: a long trajectory is watched at
        #: whatever rate it was written, and a noisy one jitters. Both are
        #: shown in the block and clicking cycles them.
        self.stride = 1
        self.average = 0
        self._stride_rect = Rect(0, 0, 0, 0)
        self._timeline_track = Rect(0, 0, 0, 0)
        self._timeline_thumb = Rect(0, 0, 0, 0)
        #: Called with a 1-based frame when the timeline is dragged.
        self.on_frame_change: Callable[[int], None] | None = None
        self._average_rect = Rect(0, 0, 0, 0)
        #: Grooves under the stride and average cells, and which one a drag
        #: is holding. Sliders, because these are values people sweep until
        #: the picture is right rather than step one at a time.
        self._stride_groove = Rect(0, 0, 0, 0)
        self._average_groove = Rect(0, 0, 0, 0)
        self._dragging_playback: str | None = None
        #: Called with ``(stride, average)`` when either is clicked.
        self.on_playback_change: Callable[[int, int], None] | None = None
        #: Called with ``(line, placeholder)`` for a menu entry that needs a
        #: typed value. The host puts the line in its command box with the
        #: placeholder selected; there is nowhere in the viewport to type.
        self.on_prompt_command: Callable[[str, str], None] | None = None
        #: Called with ``(line, mode, title, name_filter)`` for a menu entry
        #: that names a **file**. The host opens its file dialog, fills
        #: ``{text}`` with the chosen path and runs the line; left unset (the
        #: browser has no dialog) the entry falls back to the command-line
        #: placeholder like any other prompted value.
        self.on_file_prompt: Callable[[str, str, str, str], None] | None = None
        self._mode_rect = Rect(0, 0, 0, 0)
        self._selecting_rect = Rect(0, 0, 0, 0)
        #: Width of the column the panel and the block live in. The scene is
        #: rendered to the *left* of it, as PyMOL does, rather than under it:
        #: an overlay hides the molecule it is describing, and the part it hides
        #: is the part you just moved out of the way.
        #: PyMOL's `internal_gui_width`, as a *starting* value: `layout` raises
        #: it to `minimum_column_width()` when the contents need more, which at
        #: this font is 267.
        self.column_width = 220.0
        # Folding the fixed docks was built and **removed** on 2026-08-11, at
        # the user's request: "do not allow to fold, difficult to unfold". A
        # folded dock leaves only a chevron, and a 14-pixel chevron at the edge
        # of a dark viewport is not a target anyone finds -- so the fold was a
        # one-way door in practice. The docks are shown or hidden as wholes
        # instead (`set seq_view, off`, the panel's own visibility), which is
        # reversible by a control that is still there.
        self._splitter = Rect(0, 0, 0, 0)
        #: PyMOL's `seq_view`, off by default there and here.
        self.sequence_visible = False
        self.sequences: list[SequenceRow] = []
        self._seq_strip = Rect(0, 0, 0, 0)
        self._seq_rows: list[Rect] = []
        self._seq_origin = 0.0
        self._seq_scroll = 0
        #: How far the object list is scrolled, and by how much it overflows.
        #: A scene with a labelling network in it has thirty-odd objects.
        self._objects_scroll = 0.0
        self._panel_overflow = 0.0
        #: Where the bar was drawn, and the grab offset while it is dragged.
        self._objects_bar = None
        self._objects_bar_drag = None
        self._seq_drag: tuple[int, int] | None = None
        #: The residue a shift-click extends from -- PyMOL's ``Seeker`` keeps
        #: the previous drag gesture alive for a shift continuation.
        self._seq_anchor: int | None = None
        #: Whether the press that started the drag carried a modifier, so the
        #: drag merges instead of replacing.
        self._seq_drag_additive = False
        self._seq_track = Rect(0, 0, 0, 0)
        self._seq_thumb = Rect(0, 0, 0, 0)
        #: Where in the thumb the drag was started, so it keeps that point
        #: under the cursor instead of snapping its edge there.
        self._thumb_grab = 0.0
        self._dragging_timeline = False
        #: Called with ``(object name, indices, additive)`` when the strip
        #: selects. Kept separate from `run_command`: a selection is not a
        #: command string, and round-tripping one through the parser would lose
        #: the indices.
        self.on_select: Callable[[str, list[int], bool], None] | None = None
        self._movie_rects: list[tuple[Rect, str]] = []
        self._block = Rect(0, 0, 0, 0)
        #: The widths of the block's columns, after what they were measured for.
        self._block_measured: tuple = (None, (0.0, 0.0, 0.0))
        #: PyMOL's *internal* prompt: the command line drawn in the viewport,
        #: bottom-left of the scene. The docked console is the external one, and
        #: both drive the same command layer -- which is what lets a browser,
        #: where there is no console to dock, still be typed at.
        self.command_line = CommandLine(run_command, prompt=PROMPT)
        self._cmd_rect = Rect(0, 0, 0, 0)
        self._cmd_log_rect = Rect(0, 0, 0, 0)
        #: The system-info panel: what is loaded, from where, how big. Chrome
        #: like everything else here, so it is drawn by the same GPU path and
        #: laid out by the same object that places the prompt -- which is what
        #: stops the two overlapping.
        self.info_visible = False
        #: Given a name from the info panel, a one-line description -- filled in
        #: by the host, which is what knows the command registry and the setting
        #: registry. ``None`` for a word that names neither.
        self.info_describe: Callable[[str], str | None] | None = None
        #: Called when the panel closes itself, so the host can clear the flag
        #: it is re-asserted from every frame. Without it the panel cannot be
        #: closed by anything except the control that owns that flag.
        self.on_info_close: Callable[[], None] | None = None
        #: Where the panel's text actually lives. `refresh_gui_state` copies
        #: the viewer's `_info_text` onto this chrome every frame, so a listing
        #: written straight to `info_text` survives exactly one frame -- the
        #: same trap `on_info_close` exists for.
        self.on_info_text: Callable[[str], None] | None = None
        #: Whether the user *asked* for the info panel, as opposed to something
        #: opening it for them. A pinned panel is not dismissed by a click in
        #: empty space -- only by Escape or its own pin box (the square in the
        #: panel's top-right corner). Auto-shows (a structure finishing
        #: loading, `help` answering) leave it unpinned, so clicking away still
        #: puts them down; `keys` opens pinned, because the keyboard table is
        #: something to keep beside the view while trying the keys, not
        #: something to read once and close.
        self.info_pinned = False
        #: Typing a scale instead of aiming at it. Every slider should offer
        #: this: a drag is for choosing by eye, and a keyboard is for the times
        #: the user already knows the number. Double-click opens it.
        self.ui_scale_field = TextField(placeholder=mark("scale"))
        #: The listing behind the info panel, as ``(name, description)`` pairs.
        #: Set by `help` and `help_settings`; empty for prose answers, which is
        #: what decides whether a filter box is drawn at all.
        self._info_items: list[tuple[str, str]] = []
        #: Entries whose click **runs** rather than types, by listed name --
        #: a listing of actions (the demos) rather than vocabulary (commands).
        self._info_commands: dict[str, str] = {}
        #: The listing's heading, e.g. ``"Commands"``.
        self._info_title = ""
        #: Body-content revision, bumped by :meth:`invalidate_chrome`. The
        #: chrome's vertex cache is keyed on :meth:`chrome_fingerprint`, whose
        #: window members cover **geometry** -- position, size, visibility --
        #: and nothing about what a window's body draws. A panel whose body
        #: changes without any of those moving (a slider thumb dragged, a
        #: marker walked, a popup opened) therefore kept the *stale* quads:
        #: the scene behind it updated every tick while the panel froze until
        #: hover or a status line happened to change the fingerprint. Panels
        #: call ``invalidate_chrome`` through their ``on_change``; the
        #: fingerprint carries the number.
        self.chrome_revision: int = 0
        #: The filter. A field rather than a prompt because it filters *as you
        #: type* -- 178 commands is a list you search, not one you read.
        self.info_filter = TextField(
            on_change=lambda _text: self._rebuild_info_listing(),
            placeholder=mark("filter"),
        )
        #: Given a toolbar button's command, whether it is currently *on*, or
        #: ``None`` for a button that is an action rather than a state. Set by
        #: the host for the things the chrome cannot see (a representation);
        #: the chrome answers for its own panels itself.
        self.toolbar_state: Callable[[str], bool | None] | None = None
        #: Given a name from the info panel, do something with it. The host
        #: wires this to the command line, so clicking a name in `help` types
        #: it at the prompt rather than running it -- a listing is something you
        #: browse, and a click that ran `delete` would be unforgivable.
        self.on_info_activate: Callable[[str], None] | None = None
        self.info_text = ""
        #: The colours the user set for it in the display config; the others are the theme's.
        self.info_colors: dict = {}
        self._info_rect = Rect(0, 0, 0, 0)
        self._info_lines: list[str] = []
        #: First line drawn, so a panel taller than its box can be read. `help`
        #: is routed here and prints far more than a corner of the viewport
        #: holds, which is what made scrolling necessary rather than pleasant.
        self._info_scroll = 0
        #: The menu bar's ``(title, entries)`` pairs, left to right. Empty
        #: until the host supplies them -- the panel owns *drawing* menus, not
        #: knowing which ones an application has.
        self.menubar: list = []
        #: `(label, command, tooltip)` per button, left to right. Filled by the
        #: host for the same reason as `menubar`: the panel draws a toolbar, it
        #: does not know which buttons an application has.
        self.toolbar: list = []
        self._toolbar_rects: list = []
        self.menus_visible = True
        #: The chrome, piece by piece -- each fed from its display setting
        #: (`show_menubar`, `show_toolbar`, `show_status`) so an embedded or
        #: kiosk view can strip down to the bare 3-D scene.
        self.menubar_visible = True
        self.toolbar_visible = True
        self.status_visible = True
        #: Where the chrome-size slider sits, bottom-right in the status band.
        self._ui_scale_rect = Rect(0, 0, 0, 0)
        #: The groove within it: what a drag position maps onto.
        self._ui_scale_groove = Rect(0, 0, 0, 0)
        #: True while it is being dragged, and the track pinned for that drag.
        self._ui_scale_track = None
        #: The own status line, bottom-right (object, atom, residue counts),
        #: drawn by the chrome so it also exists in the browser and can be
        #: switched off like the rest.
        self.status_text = ""
        self._menubar_rects: list = []
        #: Which title is showing its menu, or ``-1``.
        self._menubar_open = -1
        #: In-viewport windows, back to front -- the last one is on top and
        #: takes the click where two overlap.
        #: The text field with the caret, if any -- a window's search box. One
        #: at a time and owned here rather than by the window, because the key
        #: arrives at the panel and something has to say where it goes.
        self.focused_field: Optional[object] = None
        self.windows: list[GuiWindow] = []
        #: Cleared while rendering for export. `ray` and `png` produce a picture
        #: of the *scene*, and a floating panel across it is not part of the
        #: molecule -- the same reason PyMOL's ray output carries no GUI.
        self.draw_windows = True
        self._window_drag: tuple[str, float, float] | None = None
        self._window_resize: tuple[str, float, float, float, float] | None = None
        #: The window whose *body* is mid-drag, if any.
        self._window_body_drag: str | None = None

        #: Saved window placements. Empty until :meth:`enable_persistence` --
        #: the shipped app turns it on; a bare `InternalGui()` in a test never
        #: touches the user's settings, which is exactly the class of test
        #: that once rewrote real preferences.
        self._window_states: dict = {}
        self._persist_enabled = False
        #: Whether dragged windows snap to the viewport's edges. Fed each
        #: frame from the `window_snap` display setting, so toggling it in
        #: the settings panel takes effect on the next drag.
        self.window_snap = True
        #: The edges the window being dragged is snapped against right now
        #: ("left", "top", ...) -- the visual hint's data. Empty when the
        #: drag is in the open, or there is no drag.
        self._snap_hint: tuple[str, ...] = ()
        #: Windows the dragged one is snapped flush against, for the hint.
        self._snap_hint_keys: set[str] = set()
        #: The stuck group riding along with the current window drag, as
        #: ``(key, offset_x, offset_y)`` from the lead window.
        self._drag_followers: list[tuple[str, float, float]] = []
        #: Whether the press that may start a window drag held shift -- a
        #: shift-drag moves the window alone, out of its stuck group.
        self._press_shift = False
        #: The object list and the mouse block, as windows. Auto-sized to
        #: their content (so not resizable), anchored to the right-hand
        #: corners until the user drags them elsewhere.
        # The mouse block first, the object list second: on a viewport too
        # small to keep them apart they overlap, and the list -- the thing
        # clicks act on -- must be the one on top.
        self.mouse_window = self.add_window(GuiWindow(
            key="mouse", title=mark("Mouse"),
            resizable=False, anchor="bottom-right",
            body=lambda p, rect: self._paint_block(p),
        ))
        self.objects_window = self.add_window(GuiWindow(
            key="objects", title=mark("Object List"),
            resizable=False, anchor="top-right",
            body=lambda p, rect: self._paint_panel(p),
            on_wheel=lambda x, y, steps, rect: self.scroll_objects(steps * self.ROW_H * 3),
        ))

        #: How the chrome stood before anything was loaded, for
        #: :meth:`restore_baseline`. Filled on the **first paint**, not here:
        #: several fields are settled by the first frame's sync with the
        #: viewer, and a baseline taken mid-construction restores values the
        #: panel never actually had. Restoring `info_text` to the `""` it holds
        #: for the length of one constructor reads to that sync as a change,
        #: which opens the info panel -- so the reset ended with a panel on
        #: screen that a fresh viewer does not show.
        self._baseline: dict | None = None

    # ── model ────────────────────────────────────────────────────────────
    def set_run_command(self, run_command: Callable[[str], None] | None) -> None:
        """Set the sink every click is turned into a command for.

        The in-viewport prompt gets the same sink: a line typed there and a
        button pressed here are the same command, and giving them separate
        routes is how the two stop agreeing about what a click means.
        """
        self._run_command = run_command
        self.command_line.set_run(run_command)












    #: Widest the info panel may get, in characters. PyMOL's own equivalent is
    #: a fixed column; this keeps a long path from taking half the viewport.
    INFO_MAX_CHARS = 42
    #: And the shortest it is worth drawing at all.
    INFO_MIN_CHARS = 22
    #: Beyond this many lines the panel stops hugging its content and takes the
    #: whole band -- the difference between reading `help` and glimpsing it.
    INFO_TALL_AFTER = 8
    #: Columns a long answer may use.
    #:
    #: Wide enough for the three-column listings `help` and `help_settings`
    #: produce: the longest setting name is 26 characters and `_columns` pads
    #: to the longest plus two, so three of them plus the two-space indent need
    #: 86. At 78 every such line wrapped, and a wrapped line loses the column
    #: alignment that made the listing readable -- the continuation starts at
    #: the left margin and reads as a row of its own.
    #:
    #: It is still a ceiling, not a width: the panel takes the lesser of this
    #: and the room actually available, so a narrow viewport still wraps.
    INFO_WIDE_CHARS = 88
    #: Leading for the info panel's own lines.
    #:
    #: It used ``CMD_ROW_H``, which is the *prompt's* row height -- sized for
    #: one editable line with a caret in it, and 1.8x the font. Over a hundred
    #: lines of `help` that reads as a page of gaps: the listing is dense text
    #: and wants dense leading, which is what every other listing in this panel
    #: (the object rows, the mouse block) already uses.
    INFO_ROW_H = 12






    #: Toolbar commands that toggle a window this chrome owns, by window key.
    #: The chrome can answer for these without asking the host, which is what
    #: keeps a button's light honest when the panel is closed by other means --
    #: Escape, a click outside, or its own close box.
    TOOLBAR_WINDOWS = {
        "density_panel toggle": "density",
        "hierarchy_panel toggle": "hierarchy",
        "settings_panel": "settings",
        "settings_panel toggle": "settings",
        # The toolbar's *Cfg* runs `config`, which is an alias for
        # `settings_panel`. Keyed on the command the button actually runs, not
        # on the one it means: the button stayed dark with the panel open
        # because the alias was missing here.
        "config": "settings",
    }


    #: Chrome state `reinitialize` puts back, captured once when the panel is
    #: built. Named rather than swept out of ``__dict__``, so that a new flag
    #: does not silently start or stop being reset -- the same rule as the
    #: camera's baseline, and for the same reason: what resets has to be a
    #: decision somebody made, not a shape that happens to match.
    #:
    #: The layout (window positions, sizes) is **not** here; it has its own
    #: saved file and its own reset, :meth:`reset_windows`.
    BASELINE_FIELDS = (
        "info_visible", "info_pinned", "info_text", "info_title",
        "sequence_visible", "status_visible", "status_text",
        "mouse_mode", "selecting", "stride", "average", "debug_overlays",
        # Nerd mode is *session* state, so `reinit` puts it back to off with
        # everything else. It used to be a saved setting, which is how it came
        # to be reported as "always on, and on/off not working": switching it
        # on wrote `layout.nerd` into the user's display config, so it came
        # back at every launch and no amount of switching it off made the next
        # start any different. An instrument you switch on to look at one slow
        # frame is not a preference.
        "nerd",
        "_seq_scroll", "_info_scroll", "_objects_scroll",
    )




    #: Names per row in a filtered listing.
    INFO_COLUMNS = 3




    #: The pin box's side, in pixels. A square the height of one text row, in
    #: the panel's top-right corner -- flush with the first line, so it reads
    #: as part of the panel's furniture rather than something floating over
    #: the text.
    INFO_PIN = 12.0











    #: Width of the info panel's scroll bar, and its two colours.
    INFO_BAR_W = 6.0


    # ── in-viewport windows ──────────────────────────────────────────────
    #: Title-bar height and the floor a window may shrink to. ImGui's own
    #: `WindowMinSize` is 32x32.
    WINDOW_TITLE_H = 20.0
    WINDOW_MIN_W = 120.0
    WINDOW_MIN_H = 32.0


    #: Reach *outside* the corner that still grabs the resize grip. ImGui's
    #: `WindowBorderHoverPadding`, and the reason it exists: an edge one pixel
    #: wide is not something a mouse can be expected to hit.
    WINDOW_GRAB_PAD = 4.0
    #: Corner grip, ~1.1 line-heights across, as ImGui sizes it.
    WINDOW_GRIP = 14.0

















    #: How near two window edges must be to count as touching (stuck), and to
    #: snap flush while dragging.
    WINDOW_STICK = 8.0

















    # ── the toolbar ──────────────────────────────────────────────────────
    TOOLBAR_H = 22.0






    # ── the menu bar ─────────────────────────────────────────────────────
    MENUBAR_H = 20.0







































    #: What each mouse-mode abbreviation means, for the block's hover tooltip.
    #: PyMOL's own vocabulary, spelled out.
    MODE_ACTION_WORDS: dict[str, str] = {
        "Rota": mark("rotate the scene"),
        "Move": mark("translate in the view plane"),
        "MovZ": mark("translate along the view axis"),
        "Slab": mark("thicken or thin the slab"),
        "MovS": mark("move the slab"),
        "MvSZ": mark("move slab and zoom"),
        "+Box": mark("box-select: add"),
        "-Box": mark("box-select: subtract"),
        "Clip": mark("move the clipping planes"),
        "PkAt": mark("pick an atom"),
        "Pk1": mark("pick the first atom"),
        "Sele": mark("make the click the selection"),
        "Orig": mark("set the origin"),
        "Cent": mark("centre the view"),
        "Menu": mark("open the context menu"),
        "+/-": mark("toggle in or out of the selection"),
        "-": mark("nothing"),
    }


















    # ── drawing ──────────────────────────────────────────────────────────
    #: Above this many selected residues the chrome cache stops trying to
    #: fingerprint the selection and simply rebuilds. Hashing a set is exact
    #: but linear, and "select everything" on an integrative model is 234,184
    #: residues -- more than the paint it would be saving.
    SELECTION_HASH_MAX = 4096

    #: Where the stride and averaging sliders top out. A stride past this is a
    #: different way of watching a trajectory (use `frame`), and an averaging
    #: window past it stops being a smoother and starts being a mean structure.
    STRIDE_MAX = 50
    AVERAGE_MAX = 50





    #: Padding around the nerd block. Top-left: the panel is down the right and
    #: the sequence strip across the top, so the top-left corner is the one
    #: part of the viewport nothing else claims.
    NERD_PAD = 8.0

    #: Fixed width of the nerd block, in characters. Not derived from the
    #: longest current line: `FrameStats.lines()`'s content changes size
    #: frame to frame (pipeline names, an object count gaining a digit, a
    #: longer machine string), and sizing the panel to it made the block
    #: resize under the reader's eye while they were trying to read it --
    #: reported directly ("must be fixed width and not vary"). Content that
    #: does not fit is clipped rather than grown around
    #: (`test_dbg_window.py::test_nerd_lines_fit_the_fixed_width` is the
    #: "assert enough space" half: it fails the build if `FrameStats.lines()`
    #: ever produces something this width cannot hold, so a clip silently
    #: eating real content is a test failure, not a runtime surprise).
    NERD_WIDTH_CHARS = 68






    #: Height of one graph's plot area, in pixels. Tall enough that a doubled
    #: frame time is visibly double; short enough that five of them fit in a
    #: corner without becoming the picture.
    NERD_GRAPH_H = 26.0
    #: The gap under each graph, in pixels.
    NERD_GRAPH_GAP = 2.0

    #: Reference lines, as ``(value, name of the colour in emtk.style)`` per unit. The point of a
    #: frame-rate graph is *where the line is* -- 60 and 30 for a rate, the
    #: 16.7 ms budget for a time. A graph without them is a shape.
    #: Opaque, not a wash: the line is drawn *over* a solid field of bars, and
    #: at the alpha these started on it was invisible against them -- a guide
    #: nobody can see is a guide that is not there.
    NERD_GUIDES: dict = {
        "fps": ((60.0, "TEXT_TIP"), (30.0, "TEXT_WARNING")),
        "ms": ((16.7, "TEXT_TIP"), (33.3, "TEXT_WARNING")),
    }















