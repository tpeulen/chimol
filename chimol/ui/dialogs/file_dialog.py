"""The file dialog, drawn in the viewport -- no toolkit, no host dialogs.

It behaves as `L2DFileDialog` (Limeoats) does, in code of its own: two
panes with folders left and files right, ".." goes up, a single click
selects, a double click enters a folder or takes a file, a read-only line
carries ``current path + selection``, and Cancel / Choose sit at the
bottom with a red error line when Choose is pressed with nothing chosen.
What it deliberately does not have: the sortable metadata columns, the
new-folder / delete-folder popups (a viewer must not mutate the
filesystem from a rendering panel), and SelectFolder mode.

Why here rather than a dialog per host: in a browser Pyodide cannot spawn a
process at all, so the operating system's panel is out of reach. This panel is
one code path
drawn by the same engine that draws the menus, so every host that can
render a frame can pick a file, and the wiring a host needs is one
callback.

The panel is a :class:`~chimol.ui.gui.GuiWindow` body:
the window supplies the frame, the drag and the close button, and this
class supplies the contents -- the L2D part. Save mode edits its filename
through a :class:`~emtk.widgets.text_field.TextField`, which is how the
chrome already takes typed text, and takes the keyboard through the same
``focused_field`` route every other field uses.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Callable

from emtk import boxes, style
from emtk.painter import ALIGN_LEFT, ALIGN_VCENTER
from emtk.router import Event
from emtk.widgets.list_view import ListView, Row
from emtk.widgets.text_field import TextField
from chimol.i18n import tr

from .. import palette, parts
from ..gui import GuiWindow, Rect, text_width

__all__ = ["FileDialog", "open_file_dialog"]

#: Dialog row height. Two screen lines of the chrome font, so a name has
#: air around it and a pane full of rows is still a lot of rows.
ROW_H = 15.0
PAD = 6.0
#: The room the buttons leave for the window's grip, which takes the pointer in the corner.
GRIP = 12.0


def parse_filter(file_type: str) -> list[tuple[str, list[str]]]:
    """Split a file filter string into ``(label, patterns)`` pairs.

    ``"Structures (*.pdb *.cif);;All files (*.*)"`` becomes two pairs. The
    shape is what every call site in chimol and chisurf already uses, so a
    menu entry's ``file_prompt`` filter and this panel agree for free. An
    unparsable section is dropped rather than raising -- a dialog that shows
    one filter too few beats one that refuses to open.
    """
    sections: list[tuple[str, list[str]]] = []
    for section in str(file_type or "").split(";;"):
        if "(" not in section or ")" not in section:
            continue
        label = section[: section.rindex("(")].strip()
        body = section[section.rindex("(") + 1 : section.rindex(")")]
        patterns = [p.strip() for p in body.split() if p.strip()]
        if label and patterns:
            sections.append((label, patterns))
    return sections or [(tr("All files"), ["*"])]


class _PaneRows:
    """One pane's names as a :class:`~emtk.widgets.list_view.RowModel`.

    The folders pane carries ``..`` as row 0 -- L2D's door up. ``revision`` moves only when the names change
    (the history panel's pattern), so a repaint that changed nothing asks
    the view for nothing new.

    Parameters
    ----------
    dialog : FileDialog
        Read for the pane's names; refreshed by :meth:`FileDialog.refresh`.
    pane : str
        ``"folders"`` or ``"files"``.
    """

    def __init__(self, dialog: "FileDialog", pane: str) -> None:
        self.dialog = dialog
        self.pane = pane
        self.revision = 0
        self._names: list[str] = []

    def refresh(self) -> None:
        names = ([".."] + list(self.dialog.folders) if self.pane == "folders"
                 else list(self.dialog.files))
        if names != self._names:
            self._names = names
            self.revision += 1

    def row_count(self) -> int:
        return len(self._names)

    def row(self, index: int) -> Row:
        return Row(
            text=self._names[index],
            key=self._names[index],
        )

    def name_at(self, index: int) -> str:
        """The file or folder a row stands for."""
        return self._names[index]

    def index_of(self, name: str) -> int | None:
        """The row a name stands for, or ``None`` when it is gone."""
        try:
            return self._names.index(name)
        except ValueError:
            return None


class FileDialog:
    """One open or save dialog, as the body of a floating window.

    Parameters
    ----------
    mode : str
        ``"open"`` (pick an existing file) or ``"save"`` (type a name; the
        file need not exist).
    file_type : str
        Filter string; :func:`parse_filter` shape. Clicking the filter corner
        cycles its sections.
    default_name : str
        Save mode's starting filename.
    start_dir : str or Path, optional
        Where to open. Falls back to the buffer's parent when it names a
        file, then the home directory, then the process directory -- L2D's
        initial-path rule, minus its Windows separators.
    on_choose : callable, optional
        ``on_choose(path)`` with the chosen absolute path, when Choose is
        pressed with a valid selection. The dialog is closed before the
        callback runs, so a load triggered by it cannot land on a panel
        that is still listening.
    """

    def __init__(
        self,
        mode: str = "open",
        file_type: str | None = None,
        default_name: str = "",
        start_dir: str | os.PathLike | None = None,
        on_choose: Callable[[str], None] | None = None,
    ) -> None:
        self.mode = "save" if str(mode) == "save" else "open"
        self.filters = parse_filter(file_type or tr("All files (*.*)"))
        self.filter_index = 0
        self.on_choose = on_choose
        self.error = ""
        self.selected_file = ""
        self.selected_folder = ""
        self.name_field = TextField(placeholder=tr("filename"),
                                    on_change=lambda _t: self._touch())
        if default_name:
            self.name_field.set_text(str(default_name))
        #: Laid out on every paint; the press handler needs the same boxes.
        self._boxes: dict[str, Rect] = {}
        #: The two panes as list views. Each owns its rows, its scrollbar and
        #: its wheel; the dialog keeps what a selection *means*.
        self._folder_model = _PaneRows(self, "folders")
        self._file_model = _PaneRows(self, "files")
        self._folder_list = ListView(self._folder_model, row_height=ROW_H,
                                     zebra=True)
        self._file_list = ListView(self._file_model, row_height=ROW_H,
                                   zebra=True)
        self._folder_list.on_activate = self._enter_index
        self._file_list.on_activate = self._take_index
        #: Set by :func:`open_file_dialog`; the close-this-dialog callable.
        self._closer: Callable[[], None] | None = None
        #: Bumps the window's body_revision; set by :func:`open_file_dialog`.
        #: Without it the chrome cache keeps the frame it already built --
        #: the dialog scrolls on the model and never on the screen.
        self._touch: Callable[[], None] = lambda: None
        self.path = self._initial_path(start_dir)
        self.refresh()

    # -- state -------------------------------------------------------------

    @staticmethod
    def _initial_path(start_dir: str | os.PathLike | None) -> Path:
        """L2D's initial-path rule: the given dir, the file's dir, home."""
        candidate = Path(start_dir or "").expanduser()
        if candidate.is_dir():
            return candidate
        if candidate.exists():
            return candidate.parent
        home = Path.home()
        if home.is_dir():
            return home
        return Path.cwd()

    def refresh(self) -> None:
        """Re-read the current directory into the two lists."""
        self.folders: list[str] = []
        self.files: list[str] = []
        try:
            with os.scandir(self.path) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir():
                            self.folders.append(entry.name)
                        elif self.matches(entry.name):
                            self.files.append(entry.name)
                    except OSError:  # a dangling symlink answers neither question
                        continue
        except OSError as exc:
            self.error = str(exc)
            return
        self.folders.sort(key=str.lower)
        self.files.sort(key=str.lower)
        self._folder_model.refresh()
        self._file_model.refresh()
        for view in (self._folder_list, self._file_list):
            view.selection.clear()
            view.scrollbar.top = 0
        self.selected_folder = ""
        self.selected_file = ""
        self.error = ""
        self._touch()

    def matches(self, name: str) -> bool:
        """Whether *name* passes the active filter section."""
        return any(
            fnmatch.fnmatch(name, pattern)
            for pattern in self.filters[self.filter_index][1]
        )

    def enter(self, folder: str) -> None:
        """Open a folder: ".." is the parent, as in L2D's tree."""
        target = self.path / folder
        if folder == "..":
            target = self.path.parent
        if target.is_dir():
            came_from = self.path.name
            self.path = target.resolve()
            self.refresh()
            # Going up selects the folder you came from -- the natural next
            # Enter goes back down, and the pane says where you were.
            if folder == ".." and came_from in self.folders:
                self.selected_folder = came_from
                row = self._folder_model.index_of(came_from)
                if row is not None:
                    self._folder_list.selection.click(row)
                    self._folder_list.scroll_to(row)
        self._touch()

    def selected_path(self) -> Path | None:
        """The path Choose would act on, or ``None`` when there is not one.

        Open mode takes the selected file (entering a selected folder is the
        double click's job, and Choose on a folder would hand the caller a
        directory a load would choke on). Save mode takes the typed name,
        given the filter's default extension when the name carries none --
        a name typed without its suffix is the ordinary way people type
        names, and it used to be saved exactly as typed.
        """
        if self.mode == "save":
            name = self.name_field.text.strip()
            if not name:
                return None
            path = Path(name)
            if not path.suffix:
                for pattern in self.filters[self.filter_index][1]:
                    if pattern.startswith("*.") and len(pattern) > 2:
                        path = path.with_suffix(pattern[1:])
                        break
            return self.path / path
        if self.selected_file:
            return self.path / self.selected_file
        return None

    def choose(self) -> bool:
        """Accept the selection: validate, close, and hand over the path."""
        path = self.selected_path()
        self._touch()
        if path is None:
            self.error = (
                tr("enter a filename")
                if self.mode == "save"
                else tr("select a file")
            )
            return False
        if self._closer is not None:
            try:
                self._closer()
            except Exception:  # noqa: BLE001 - closing must not block choosing
                pass
        if self.on_choose is not None:
            try:
                self.on_choose(str(path))
            except Exception:  # noqa: BLE001 - the caller's failure is reported there
                pass
        return True

    # -- what the lists' gestures mean ------------------------------------- #

    def _enter_index(self, index: int) -> None:
        """The folders list activated a row: a double click goes in."""
        self.enter(self._folder_model.name_at(index))

    def _take_index(self, index: int) -> None:
        """The files list activated a row: a double click takes the file."""
        self.selected_file = self._file_model.name_at(index)
        self.choose()

    def _pane_picked(self, pane: str) -> None:
        """Say a pane's selection in dialog state: one pick per dialog.

        The lists own the click; this owns the meaning. Clearing the other
        pane's view is what leaves one highlight on screen.
        """
        view, model = ((self._folder_list, self._folder_model)
                       if pane == "folders"
                       else (self._file_list, self._file_model))
        anchor = view.selection.anchor
        if anchor is None or not (0 <= anchor < model.row_count()):
            return
        name = model.name_at(anchor)
        if pane == "folders":
            # ".." is a door, not a place: it selects nothing, itself
            # included -- the list forgets it was ever clicked.
            self.selected_folder = "" if name == ".." else name
            self.selected_file = ""
            if name == "..":
                view.selection.clear()
            self._file_list.selection.clear()
        else:
            self.selected_file = name
            self.selected_folder = ""
            self._folder_list.selection.clear()
        self._touch()

    # -- layout, paint, input ----------------------------------------------

    def layout(self, rect: Rect) -> None:
        """Compute every box the paint and the press handler share."""
        self._boxes.clear()
        if rect.w <= 2 * PAD or rect.h <= 4 * ROW_H:
            return
        inner = Rect(rect.x + PAD, rect.y + PAD,
                     rect.w - 2 * PAD, rect.h - 2 * PAD)

        # Header: Up | path | filter
        head_h = ROW_H + 2.0
        up_w = text_width(tr("up")) + 16.0
        filter_w = min(
            max(text_width(label) for label, _p in self.filters) + 16.0,
            inner.w * 0.4,
        )
        self._boxes["up"] = Rect(inner.x, inner.y, up_w, head_h)
        self._boxes["filter"] = Rect(
            inner.x + inner.w - filter_w, inner.y, filter_w, head_h)
        self._boxes["path"] = Rect(
            inner.x + up_w + PAD, inner.y,
            inner.w - up_w - filter_w - 2 * PAD, head_h)

        # Footer: the selection line, then Cancel | Choose
        choose_w, cancel_w = (max(text_width(label) + 24.0, 64.0)
                              for label in (tr("choose"), tr("cancel")))
        buttons_y = inner.y + inner.h - ROW_H - 2.0
        right = inner.x + inner.w - GRIP
        self._boxes["cancel"] = Rect(
            right - choose_w - PAD - cancel_w, buttons_y,
            cancel_w, ROW_H + 2.0)
        self._boxes["choose"] = Rect(
            right - choose_w, buttons_y, choose_w, ROW_H + 2.0)
        self._boxes["selected"] = Rect(
            inner.x, buttons_y - ROW_H - 2.0, inner.w, ROW_H)

        # Two panes between header and footer. Their rows, scrollbars, wheel
        # and thumbs belong to the two ListViews; only the boxes are kept,
        # for the wheel's pane routing and the tests that aim at a pane.
        top = inner.y + head_h + PAD
        bottom = self._boxes["selected"].y - PAD
        list_h = max(bottom - top, ROW_H)
        folder_w = inner.w * 0.34
        self._boxes["folders"] = Rect(inner.x, top, folder_w - PAD // 2, list_h)
        self._boxes["files"] = Rect(
            inner.x + folder_w, top, inner.w - folder_w, list_h)

    def paint(self, p, rect: Rect, gui) -> None:
        """Draw the dialog into the window body *rect*."""
        self.layout(rect)
        text = lambda x, y, w, s, colour: p.text(  # noqa: E731 - local shorthand
            x, y, w, ROW_H, ALIGN_VCENTER | ALIGN_LEFT, s, colour)

        up = self._boxes["up"]
        parts.button(p, up.x, up.y, up.w, up.h, tr("up"))
        path_box = self._boxes["path"]
        text(path_box.x, path_box.y, path_box.w,
             style.elide(p.text_width, str(self.path), path_box.w, start=True),
             palette.WINDOW_FG)
        flt = self._boxes["filter"]
        parts.button(p, flt.x, flt.y, flt.w, flt.h,
                     style.fit_text(p, self.filters[self.filter_index][0], flt.w - 8.0))

        folders, files = self._boxes["folders"], self._boxes["files"]
        for box in (folders, files):
            boxes.frame(p, box.x, box.y, box.w, box.h, style.BORDER, style.TABLE_ROW_BG)
        # The virtualised lists: only the visible rows are asked for, and
        # each pane carries its own scrollbar.
        self._folder_list.draw(p, folders.x, folders.y, folders.w, folders.h)
        self._file_list.draw(p, files.x, files.y, files.w, files.h)

        sel = self._boxes["selected"]
        if self.mode == "save":
            field = self.name_field
            focused = gui.focused_field is field
            parts.field(p, sel.x, sel.y, sel.w, sel.h, focused)
            shown = field.text or field.placeholder
            p.text(sel.x + 4.0, sel.y, sel.w - 8.0, sel.h,
                   ALIGN_VCENTER | ALIGN_LEFT, shown,
                   palette.WINDOW_FG if field.text else palette.WINDOW_DIM_FG)
            if focused and field.cursor <= len(shown):
                p.fill_rect(sel.x + 4.0 + p.text_width(shown[:field.cursor]), sel.y + 2.0,
                            1.0, sel.h - 4.0, palette.WINDOW_FG)
        else:
            picked = self.selected_path()
            text(sel.x, sel.y, sel.w,
                 style.fit_text(p, str(picked), sel.w) if picked else "",
                 palette.WINDOW_DIM_FG)

        for key, label in (("cancel", tr("cancel")), ("choose", tr("choose"))):
            box = self._boxes[key]
            parts.button(p, box.x, box.y, box.w, box.h, label, primary=key == "choose")

        if self.error:
            cancel = self._boxes["cancel"]
            room = cancel.x - inner_x(rect) - PAD
            text(inner_x(rect), cancel.y, room, style.fit_text(p, self.error, room),
                 palette.WINDOW_ERROR_FG)

    def press(self, x: float, y: float, rect: Rect, gui,
              double: bool = False) -> bool:
        """Handle a press in the body. A dialog press is always consumed."""
        self.layout(rect)
        self._touch()
        for key in ("up", "filter", "cancel", "choose"):
            if self._boxes.get(key, Rect(0, 0, 0, 0)).contains(x, y):
                if key == "up":
                    self.enter("..")
                elif key == "filter":
                    self.filter_index = (self.filter_index + 1) % len(self.filters)
                    self.refresh()
                elif key == "cancel":
                    self._close()
                else:
                    self.choose()
                return True
        if self.mode == "save" and self._boxes["selected"].contains(x, y):
            # Focus the **dialog**, not the field: the focused object is who
            # the chrome offers keys to, and the dialog is what turns Enter
            # into Choose. Focusing the bare field made Enter do nothing --
            # the field ignores it and Choose never hears about it.
            gui.focus_field(self)
            return True
        # The two panes are the lists' to take: a click selects (the list
        # does it), a double click activates, and the scrollbar inside each
        # pane is the list's too. The dialog only translates afterwards.
        clicks = 2 if double else 1
        folders = self._boxes.get("folders", Rect(0, 0, 0, 0))
        files = self._boxes.get("files", Rect(0, 0, 0, 0))
        if folders.contains(x, y):
            row = self._folder_list.row_at(x, y)
            self._folder_list.press(x, y, clicks=clicks)
            if row is not None:
                self._pane_picked("folders")
            return True
        if files.contains(x, y):
            row = self._file_list.row_at(x, y)
            self._file_list.press(x, y, clicks=clicks)
            if row is not None:
                self._pane_picked("files")
            return True
        self._touch()
        return True

    def drag(self, x: float, y: float, rect: Rect) -> bool:
        """Move a thumb being dragged, or hover, in either pane's list.

        The lists remember their own holds (the thumb drag is a capture of
        theirs), so no per-pane drag state survives here.
        """
        moved = self._folder_list.drag(x, y)
        moved = self._file_list.drag(x, y) or moved
        return moved

    def release(self) -> None:
        """End any thumb drag."""
        self._folder_list.release()
        self._file_list.release()

    def wheel(self, steps: int, rect: Rect, x: float = -1.0, y: float = -1.0,
              gui=None) -> None:
        """Scroll the pane under the pointer -- folders over folders,
        files over files, files when the pointer is nowhere either."""
        self.layout(rect)
        folders = self._boxes.get("folders", Rect(0, 0, 0, 0))
        view = self._folder_list if folders.contains(x, y) else self._file_list
        view.wheel(steps)
        self._touch()

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        """One key, through the focused-field route.

        Open mode navigates the files list: the list's own key handling moves
        its selection (Up/Down one row, PageUp/PageDn a pane, Home/End to the
        ends) and chases it with the scroll; Enter takes the selected file or
        enters the selected folder, Backspace goes up a directory. Save mode
        edits the filename -- every key but Enter goes to the field, and Enter
        is Choose. A dialog with a list and nowhere to type was the "keys not
        working" report: the chrome offered keys only to windows that wanted
        them, and this one decided it did not.
        """
        from emtk.keys import (
            KEY_BACKSPACE,
            KEY_DOWN,
            KEY_END,
            KEY_ENTER,
            KEY_HOME,
            KEY_PAGE_DOWN,
            KEY_PAGE_UP,
            KEY_RETURN,
            KEY_UP,
        )

        self._touch()
        if key in (KEY_RETURN, KEY_ENTER):
            if self.mode == "save" or self.selected_file:
                self.choose()
                return True
            if self.selected_folder:
                self.enter(self.selected_folder)
            return True
        if key == KEY_BACKSPACE and self.mode == "open":
            self.enter("..")
            return True
        if self.mode == "open":
            if key in (KEY_UP, KEY_DOWN, KEY_PAGE_UP, KEY_PAGE_DOWN,
                       KEY_HOME, KEY_END):
                self._file_list.event(Event("key_press", key=key))
                self._pane_picked("files")
            return True          # every key is taken, as in any open list
        return self.name_field.key(key, text, modifiers)

    def wants_keys(self) -> bool:
        """Both modes have somewhere for a keystroke to go."""
        return True

    def _close(self) -> None:
        if self._closer is not None:
            try:
                self._closer()
            except Exception:  # noqa: BLE001
                pass


def inner_x(rect: Rect) -> float:
    """The body's left content edge, for the error line."""
    return rect.x + PAD


def open_file_dialog(
    gui,
    *,
    mode: str = "open",
    title: str | None = None,
    file_type: str | None = None,
    default_name: str = "",
    start_dir: str | os.PathLike | None = None,
    on_choose: Callable[[str], None] | None = None,
) -> FileDialog:
    """Show the file dialog as a floating window on *gui*.

    One window, keyed ``"file_dialog"``: opening it again (File ▸ Open after
    Save As) re-uses the window rather than stacking a second one, and the
    remembered placement of one dialog is the placement of all of them --
    which is what a person expects of something they keep moving out of the
    way of the molecule.

    Parameters
    ----------
    gui : chimol.ui.gui.InternalGui
        The chrome to open the window on.
    mode, title, file_type, default_name, start_dir, on_choose
        As :class:`FileDialog`.

    Returns
    -------
    FileDialog
        The dialog now showing.
    """
    title = title or tr("Open file")
    dialog = FileDialog(
        mode=mode, file_type=file_type, default_name=default_name,
        start_dir=start_dir, on_choose=on_choose,
    )

    def body(painter, rect: Rect) -> None:
        dialog.paint(painter, rect, gui)

    def on_press(x: float, y: float, rect: Rect) -> bool:
        return dialog.press(x, y, rect, gui)

    def on_double(x: float, y: float, rect: Rect) -> bool:
        return dialog.press(x, y, rect, gui, double=True)

    def on_drag(x: float, y: float, rect: Rect) -> bool:
        return dialog.drag(x, y, rect)

    def on_release() -> None:
        dialog.release()

    def on_wheel(x: float, y: float, steps: int, rect: Rect) -> bool:
        dialog.wheel(steps, rect, x, y)
        return True

    existing = gui.window("file_dialog")
    win = existing
    if win is None:
        width = float(getattr(gui, "_width", 0) or 0)
        centre_x = max((width - 560.0) / 2.0, 20.0) if width else 60.0
        win = GuiWindow(
            key="file_dialog", title=title,
            x=centre_x, y=60.0, w=560.0, h=400.0,
            transient=True,
        )
        gui.add_window(win)
    win.title = title
    win.body = body
    win.on_press = on_press
    win.on_double = on_double
    win.on_drag = on_drag
    win.on_release = on_release
    win.on_wheel = on_wheel
    win.on_key = dialog
    win.collapsed = False
    win.visible = True
    dialog._closer = lambda: setattr(win, "visible", False)

    def _bump() -> None:
        win.body_revision = win.body_revision + 1

    dialog._touch = _bump
    # The rebinding above replaced the body wholesale -- a new FileDialog,
    # new list views, a new directory -- and the window block key (place,
    # size, title) cannot see any of it, so a same-title reopen in the same
    # corner replayed the previous dialog's pixels until routed input
    # happened to bump the revision. The body owns this change; bump it here.
    _bump()
    gui.raise_window("file_dialog")
    return dialog
