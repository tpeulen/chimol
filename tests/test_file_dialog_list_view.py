"""The file dialog's two panes, on emtk's :class:`~emtk.widgets.list_view.ListView`.

The dialog used to hand-roll both panes: a per-frame layout that rebuilt every
row rect and scrollbar thumb, run again on every press and drag, plus its own
wheel and thumb arithmetic per pane. Now two ``ListView`` instances own the
rows, the scrollbars, the wheel and the selection; the dialog keeps only the
*meaning* -- what a selection is, what entering and choosing do.

Two layers, per the repo rule that a panel is proved on what it draws, not on
its model state alone:

* a stub painter that records its calls, so assertions land on drawn quads;
* the offscreen canvas, replaying the host's real event order against the
  rendered chrome quads (``renderer._chrome_quads()``).
"""
from __future__ import annotations

import pytest

from emtk.keys import KEY_BACKSPACE, KEY_PAGE_DOWN, KEY_RETURN
from emtk import style
from emtk.widgets.list_view import ListView
from chimol.ui.dialogs.file_dialog import ROW_H, FileDialog
from chimol.ui.gui import Rect

_BODY = Rect(0.0, 0.0, 560.0, 400.0)
_PANE_BG = (0, 0, 0, 140)


def _make_root(tmp_path, n_files=55, n_folders=4):
    """A directory with more files than one pane shows."""
    root = tmp_path / "picker"
    root.mkdir()
    for i in range(n_folders):
        (root / f"dir_{i}").mkdir()
    for i in range(n_files):
        (root / f"file_{i:02d}.pdb").write_text("ATOM\n")
    return root


class _Gui:
    """Enough chrome for the dialog: somewhere to focus."""

    def __init__(self):
        self.focused_field = None

    def focus_field(self, field):
        self.focused_field = field


class _Painter:
    """A recording painter: enough for the dialog and the lists it draws."""

    def __init__(self):
        self.calls = []

    @staticmethod
    def _r(v):
        return round(float(v), 3)

    def fill_rect(self, x, y, w, h, colour, *a, **k):
        self.calls.append(("fill", self._r(x), self._r(y), self._r(w),
                           self._r(h), tuple(colour)))

    def stroke_rect(self, x, y, w, h, colour, *a, **k):
        self.calls.append(("stroke", self._r(x), self._r(y), self._r(w),
                           self._r(h), tuple(colour)))

    def fill_triangle(self, p0, p1, p2, colour):
        self.calls.append(("triangle", *(self._r(v) for p in (p0, p1, p2) for v in p),
                           tuple(colour)))

    def text(self, x, y, w, h, align, string, colour, *a, **k):
        self.calls.append(("text", self._r(x), self._r(y), self._r(w),
                           self._r(h), str(string), tuple(colour)))

    def text_width(self, string):
        return len(str(string)) * 7.0

    def push_clip(self, x, y, w, h):
        self.calls.append(("clip", self._r(x), self._r(y),
                           self._r(w), self._r(h)))

    def pop_clip(self):
        self.calls.append(("unclip",))

    def line_height(self):
        return ROW_H


@pytest.fixture
def dialog(tmp_path):
    root = _make_root(tmp_path)
    return FileDialog(start_dir=root), root


def _paint(dialog):
    p = _Painter()
    dialog.paint(p, _BODY, _Gui())
    return p


def _press(dialog, x, y, double=False, gui=None):
    return dialog.press(x, y, _BODY, gui or _Gui(), double=double)


def _row_xy(box, row):
    """The middle of a pane row, as a click would land on it."""
    return box.x + 20.0, box.y + (row + 0.5) * ROW_H


def _highlights_at(p, y, box):
    """Row fills that are neither the zebra nor the pane behind them."""
    plain = {style.TABLE_ROW_BG, style.TABLE_ROW_BG_ALT, _PANE_BG}  # of the theme now in use
    return [c for c in p.calls
            if c[0] == "fill" and abs(c[2] - y) < 0.5 and c[5] not in plain
            and box.y - 0.5 <= c[2] < box.y + box.h
            and box.x - 0.5 <= c[1] < box.x + box.w]


def _texts_in(p, box):
    """The strings drawn inside a pane, top row first."""
    rows = [c for c in p.calls
            if c[0] == "text" and box.y - 0.5 <= c[2] < box.y + box.h
            and box.x - 1.0 <= c[1] < box.x + box.w]
    rows.sort(key=lambda c: c[2])
    return [c[5] for c in rows]


# -- selection, drawn ------------------------------------------------------ #

def test_a_click_selects_and_the_picture_agrees(dialog):
    dialog, root = dialog
    p = _paint(dialog)
    box = dialog._boxes["files"]
    x, y = _row_xy(box, 2)
    _press(dialog, x, y)
    p = _paint(dialog)
    assert dialog.selected_file == "file_02.pdb"      # secondary: the model
    assert _highlights_at(p, box.y + 2 * ROW_H, box), \
        "the picked row draws no highlight"


def test_the_two_panes_select_exclusively(dialog):
    dialog, root = dialog
    _paint(dialog)
    files = dialog._boxes["files"]
    folders = dialog._boxes["folders"]
    x, y = _row_xy(files, 1)
    _press(dialog, x, y)
    assert dialog.selected_file == "file_01.pdb"
    x, y = _row_xy(folders, 1)                        # dir_0 sits under ".."
    _press(dialog, x, y)
    assert dialog.selected_folder == "dir_0"
    assert dialog.selected_file == ""
    p = _paint(dialog)
    assert _highlights_at(p, folders.y + ROW_H, folders)
    assert not _highlights_at(p, files.y + ROW_H, files), \
        "the file the folder click displaced still draws selected"


def test_clicking_dotdot_selects_nothing(dialog):
    dialog, root = dialog
    _paint(dialog)
    files = dialog._boxes["files"]
    folders = dialog._boxes["folders"]
    x, y = _row_xy(files, 1)
    _press(dialog, x, y)
    x, y = _row_xy(folders, 0)                        # ".." is row 0
    _press(dialog, x, y)
    assert dialog.selected_folder == ""
    assert dialog.selected_file == ""
    p = _paint(dialog)
    assert not _highlights_at(p, folders.y, folders)
    assert not _highlights_at(p, files.y + ROW_H, files)


# -- activation ------------------------------------------------------------ #

def test_a_double_click_on_a_folder_enters_it(dialog):
    dialog, root = dialog
    chosen = []
    dialog.on_choose = chosen.append
    _paint(dialog)
    folders = dialog._boxes["folders"]
    x, y = _row_xy(folders, 2)                        # dir_1
    _press(dialog, x, y)
    _press(dialog, x, y, double=True)
    assert dialog.path == (root / "dir_1").resolve()
    assert chosen == [], "entering a folder is not choosing a file"


def test_a_double_click_on_a_file_chooses_it(dialog):
    dialog, root = dialog
    chosen = []
    dialog.on_choose = chosen.append
    _paint(dialog)
    files = dialog._boxes["files"]
    x, y = _row_xy(files, 3)
    _press(dialog, x, y)
    _press(dialog, x, y, double=True)
    assert chosen == [str(dialog.path / "file_03.pdb")]


# -- wheel ----------------------------------------------------------------- #

def test_the_wheel_scrolls_the_pane_under_the_pointer(tmp_path):
    """Folders over folders, files over files -- and the distances are the
    list view's now, not the dialog's (one notch is ``WHEEL_ROWS`` rows).

    The root carries 55 of each: the folder pane has to hold enough rows to
    scroll, or the folders-over-folders half of this test asserts nothing
    (the fixture default's 4 folders + ".." cannot scroll at all).
    """
    root = _make_root(tmp_path, n_files=55, n_folders=55)
    dialog = FileDialog(start_dir=root)
    _paint(dialog)
    folders = dialog._boxes["folders"]
    box = dialog._boxes["files"]
    # A host hands the dialog notches in its own convention -- negative is
    # "toward the user", i.e. deeper into the list -- exactly as the
    # history panel and the object list receive them.
    dialog.wheel(-2, _BODY, box.x + box.w * 0.5, box.y + box.h * 0.5)
    assert dialog._file_list.scrollbar.top == 2 * ListView.WHEEL_ROWS
    p = _paint(dialog)
    assert _texts_in(p, box)[0] == "file_06.pdb", \
        "the files pane draws from where the wheel took it"
    assert dialog._folder_list.scrollbar.top == 0, \
        "a notch over the files pane moved the folders pane"
    dialog.wheel(-2, _BODY, folders.x + 10.0, folders.y + 10.0)
    assert dialog._folder_list.scrollbar.top == 2 * ListView.WHEEL_ROWS, \
        "the folders pane did not scroll under the wheel"
    assert dialog._file_list.scrollbar.top == 2 * ListView.WHEEL_ROWS, \
        "a notch over the folders pane moved the files pane"
    p = _paint(dialog)
    top = 2 * ListView.WHEEL_ROWS
    assert _texts_in(p, folders)[0] == dialog._folder_model.row(top).text, \
        "the folders pane draws from where the wheel took it"
    assert _texts_in(p, box)[0] == "file_06.pdb"


# -- keyboard -------------------------------------------------------------- #

def test_page_down_moves_a_page_and_chases(dialog):
    dialog, root = dialog
    _paint(dialog)
    box = dialog._boxes["files"]
    visible = int(box.h // ROW_H)
    assert dialog.key(KEY_PAGE_DOWN)
    assert dialog.selected_file == dialog.files[visible]
    assert dialog._file_list.scrollbar.top == 1, "the selection was chased"
    p = _paint(dialog)
    texts = _texts_in(p, box)
    assert dialog.selected_file in texts, "the selection is off the pane"
    assert "file_00.pdb" not in texts


def test_enter_takes_the_selection_and_backspace_goes_up(dialog):
    dialog, root = dialog
    chosen = []
    dialog.on_choose = chosen.append
    _paint(dialog)
    folders = dialog._boxes["folders"]
    x, y = _row_xy(folders, 1)                        # dir_0
    _press(dialog, x, y)
    assert dialog.key(KEY_RETURN)
    assert dialog.path == (root / "dir_0").resolve()
    assert chosen == []
    assert dialog.key(KEY_BACKSPACE)
    assert dialog.path == root.resolve()


def test_going_up_leaves_you_where_you_came_from(dialog):
    dialog, root = dialog
    _paint(dialog)
    folders = dialog._boxes["folders"]
    x, y = _row_xy(folders, 1)
    _press(dialog, x, y)
    dialog.key(KEY_RETURN)                            # into dir_0
    dialog.key(KEY_BACKSPACE)                         # back out
    assert dialog.selected_folder == "dir_0"
    p = _paint(dialog)
    assert _highlights_at(p, folders.y + ROW_H, folders), \
        "the pane no longer says where you were"


def test_choose_with_nothing_selected_says_so(dialog):
    dialog, root = dialog
    chosen = []
    dialog.on_choose = chosen.append
    _paint(dialog)
    choose = dialog._boxes["choose"]
    _press(dialog, choose.x + choose.w * 0.5, choose.y + choose.h * 0.5)
    assert dialog.error == "select a file"
    assert chosen == []


def test_save_mode_still_focuses_and_chooses(tmp_path):
    root = _make_root(tmp_path, n_files=3, n_folders=1)
    chosen = []
    dialog = FileDialog(mode="save", start_dir=root, on_choose=chosen.append)
    gui = _Gui()
    _paint(dialog)
    box = dialog._boxes["selected"]
    _press(dialog, box.x + box.w * 0.5, box.y + box.h * 0.5, gui=gui)
    assert gui.focused_field is dialog, "the field, not the bare TextField"
    dialog.name_field.set_text("run.out")
    assert dialog.key(KEY_RETURN)
    assert chosen == [str(root / "run.out")]


# -- drawing stability and the model contract ------------------------------ #

def test_a_second_paint_draws_the_same_bytes(dialog):
    dialog, root = dialog
    first = _paint(dialog).calls
    second = _paint(dialog).calls
    assert first == second


def test_the_models_bump_only_on_change(dialog, tmp_path):
    """The history panel's pattern: a refresh that re-reads the same
    directory bumps nothing."""
    dialog, root = dialog
    _paint(dialog)
    before = (dialog._folder_model.revision, dialog._file_model.revision)
    dialog.refresh()
    assert (dialog._folder_model.revision, dialog._file_model.revision) == before
    (root / "late.pdb").write_text("ATOM\n")
    dialog.refresh()
    assert dialog._file_model.revision == before[1] + 1
    assert dialog._folder_model.revision == before[0], \
        "the folder list did not change"


def test_the_thumb_drag_still_scrolls(dialog):
    dialog, root = dialog
    _paint(dialog)
    box = dialog._boxes["files"]
    bar_x = box.x + box.w - 3.0                       # inside the list's bar
    _press(dialog, bar_x, box.y + 4.0)
    assert dialog.drag(bar_x, box.y + box.h - 5.0, _BODY)
    dialog.release()
    top = dialog._file_list.scrollbar.top
    assert top > 0
    p = _paint(dialog)
    assert _texts_in(p, box)[0] == dialog.files[top], \
        "the pane draws from where the thumb took it"


# -- the canvas layer: the chrome's own quads ------------------------------ #

@pytest.fixture(scope="module")
def app():
    pytest.importorskip("wgpu")
    from chimol.hosts.native.app import ChimolApp
    return ChimolApp(backend="offscreen", size=(1000, 700))


def _open_on_canvas(app, tmp_path, chosen, **kwargs):
    from chimol.ui.dialogs.file_dialog import open_file_dialog

    root = _make_root(tmp_path, **kwargs)
    dialog = open_file_dialog(
        app.renderer._internal_gui, start_dir=str(root),
        on_choose=chosen.append)
    # A re-opened dialog with identical state matches the previous block
    # key, so the cache would keep the last body painted. Any routed input
    # bumps the revision; the test forces the frame the same way.
    win = app.renderer._internal_gui.window("file_dialog")
    win.body_revision = win.body_revision + 1
    app.renderer._chrome_quads()          # one frame: layout and boxes
    return dialog, root


def test_the_canvas_wheel_scrolls_and_the_quads_follow(app, tmp_path):
    from emtk.events import NO_MODIFIER

    chosen = []
    dialog, root = _open_on_canvas(app, tmp_path, chosen)
    quads0 = app.renderer._chrome_quads()
    box = dialog._boxes["files"]
    assert app.renderer.on_wheel(box.x + box.w * 0.5, box.y + box.h * 0.5,
                                 -3, NO_MODIFIER)
    quads1 = app.renderer._chrome_quads()
    assert not np_array_equal(quads0, quads1), \
        "the pane scrolled but the chrome drew the old moment"
    assert np_array_equal(quads1, app.renderer._chrome_quads()), \
        "the chrome changed with nothing changed"
    assert dialog._file_list.scrollbar.top == 3 * ListView.WHEEL_ROWS


def test_a_click_selects_on_the_canvas(app, tmp_path):
    from emtk.events import LEFT_BUTTON

    chosen = []
    dialog, root = _open_on_canvas(app, tmp_path, chosen)
    quads0 = app.renderer._chrome_quads()
    box = dialog._boxes["files"]
    x, y = _row_xy(box, 2)
    assert app.renderer.on_pointer_press(x, y, LEFT_BUTTON)
    assert app.renderer.on_pointer_release(x, y, LEFT_BUTTON)
    quads1 = app.renderer._chrome_quads()
    assert not np_array_equal(quads0, quads1), \
        "the selection drew no new quads"
    assert dialog.selected_file == "file_02.pdb"


def test_the_thumb_drag_moves_the_quads_on_the_canvas(app, tmp_path):
    from emtk.events import LEFT_BUTTON

    chosen = []
    dialog, root = _open_on_canvas(app, tmp_path, chosen)
    quads0 = app.renderer._chrome_quads()
    box = dialog._boxes["files"]
    bar_x = box.x + box.w - 3.0
    assert app.renderer.on_pointer_press(bar_x, box.y + 6.0, LEFT_BUTTON)
    app.renderer.on_pointer_move(bar_x, box.y + box.h - 6.0)
    assert app.renderer.on_pointer_release(bar_x, box.y + box.h - 6.0,
                                           LEFT_BUTTON)
    quads1 = app.renderer._chrome_quads()
    assert not np_array_equal(quads0, quads1), \
        "the thumb dragged but the chrome drew the old moment"
    assert dialog._file_list.scrollbar.top > 0


def test_the_hosts_double_click_order_chooses(app, tmp_path):
    """The desktop's double-click order, replayed through the dialog: press, release,
    press-with-double-flag, release. The DOM's real order is *not* this --
    there the ``dblclick`` arrives as an extra press with NO trailing
    release, and that sequence is what the page-level tests
    replay; this one pins the desktop contract the engine is written
    against."""
    from emtk.events import LEFT_BUTTON

    chosen = []
    dialog, root = _open_on_canvas(app, tmp_path, chosen)
    quads0 = app.renderer._chrome_quads()
    box = dialog._boxes["files"]
    x, y = _row_xy(box, 2)
    app.renderer.on_pointer_press(x, y, LEFT_BUTTON)
    app.renderer.on_pointer_release(x, y, LEFT_BUTTON)
    app.renderer.on_pointer_press(x, y, LEFT_BUTTON, double=True)
    app.renderer.on_pointer_release(x, y, LEFT_BUTTON)
    assert chosen == [str(dialog.path / "file_02.pdb")], \
        "the double click did not fire the choose callback"
    assert not np_array_equal(quads0, app.renderer._chrome_quads()), \
        "the dialog closed but the chrome kept drawing it"


def test_a_same_title_reopen_repaints_without_routed_input(app, tmp_path):
    """Reopening the dialog in place must repaint its body by itself.

    ``open_file_dialog`` reuses the window ``"file_dialog"``: a new
    FileDialog, new list views, a new directory -- but the window's block
    key (place, size, title) cannot see any of that, so with the same title
    and the same corner the block cache replayed the previous directory's
    pixels until routed input happened to bump the revision. The frames
    here are forced the way ordinary life produces them: draws with no
    press, no wheel, no key -- the thing routed input would NOT do.
    """
    from chimol.ui.dialogs.file_dialog import open_file_dialog

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _make_root(tmp_path / "a", n_files=3, n_folders=0)
    b = _make_root(tmp_path / "b", n_files=40, n_folders=0)
    open_file_dialog(app.renderer._internal_gui, start_dir=str(a))
    quads_a = app.renderer._chrome_quads()      # A's listing is on screen
    open_file_dialog(app.renderer._internal_gui, start_dir=str(b))
    quads_b = app.renderer._chrome_quads()      # no input of any kind
    assert np_array_equal(quads_b, app.renderer._chrome_quads()), \
        "two draws with nothing in between disagree"
    assert not np_array_equal(quads_a, quads_b), \
        "the reopened dialog kept the previous directory's pixels"


def np_array_equal(a, b):
    import numpy as np
    return np.array_equal(a, b)
