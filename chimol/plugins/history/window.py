"""The action list: what has happened to the scene, newest last.

Every change to the object list passes through one place
(:mod:`~chimol.core.model.objects`), so there is something to show. This
is that something: one row per action, the undone ones struck through, and the
point at which ``undo`` would take you marked.

Why it is worth a panel rather than a log line
----------------------------------------------
An undo stack you cannot see is a stack you have to keep in your head. The
question a user actually has -- *what will Ctrl+Z do next, and how far back can
I go* -- has no answer without a list, and the answer changes with every
command.

It is read-only on purpose. Clicking a row to jump there means replaying or
inverting an arbitrary run of changes, and half of them are not invertible (a
visibility touch does not record the value it replaced). Offering a jump that
silently does something else at some rows would be worse than not offering one.

It is drawn by :class:`~emtk.widgets.list_view.ListView`, which is what
gives it a scrollbar and a wheel: before that it showed the tail of the ring
that happened to fit and there was no way to look further back, which for a
panel whose whole job is "how far can I go" was the wrong end of the list to
lose.
"""
from __future__ import annotations

from chimol.i18n import mark, tr

from ...ui.gui import GuiWindow
from emtk import style
from emtk.painter import ALIGN_LEFT, ALIGN_VCENTER
from emtk.widgets.list_view import ListView, Row

__all__ = ["HistoryWindow"]

_PAD = 6.0
_ROW = 15.0


class HistoryWindow:
    """A list of the scene's changes, as a viewport window.

    Parameters
    ----------
    viewer : chimol.core.viewer.Viewer
        Read for :meth:`~chimol.core.viewer.Viewer.object_history`. Nothing
        is cached: the list is short, and a cached copy is one more thing that
        can be stale in a panel that exists to show what is current.
    """

    KEY = "history"

    def __init__(self, viewer) -> None:
        self.viewer = viewer
        #: The rows, rebuilt from the viewer whenever the history has moved.
        #: A model rather than a list because the view asks it only for the
        #: rows it is about to draw.
        self.rows = _HistoryRows(viewer)
        self.list = ListView(self.rows, row_height=_ROW, zebra=True)

    def window(self, **kwargs) -> GuiWindow:
        """A :class:`GuiWindow` wired to this panel."""
        options = dict(key=self.KEY, title=mark("History"), x=40.0, y=120.0,
                       w=280.0, h=200.0, transient=True,
                       on_drag=self.on_drag, on_release=self.on_release,
                       on_press=self.on_press, on_wheel=self.on_wheel)
        options.update(kwargs)
        return GuiWindow(body=self.draw, **options)

    # -- input, forwarded to the list ------------------------------------- #

    def on_press(self, x: float, y: float, rect) -> bool:
        return self.list.press(x, y)

    def on_drag(self, x: float, y: float, rect) -> bool:
        return self.list.drag(x, y)

    def on_release(self) -> None:
        self.list.release()

    def on_wheel(self, x: float, y: float, steps: int, rect) -> bool:
        return self.list.wheel(steps)

    def draw(self, p, rect) -> None:
        """Paint the action list, newest last."""
        self.rows.refresh()
        if not self.rows.row_count():
            p.text(rect.x + _PAD, rect.y + _PAD, rect.w - 2 * _PAD, _ROW,
                   ALIGN_VCENTER | ALIGN_LEFT,
                   tr("Nothing has changed yet."), style.DIM)
            return

        # The newest is what anybody is looking for, so the list opens at the
        # bottom -- and, unlike the tail it used to draw, the rest is still
        # there above it.
        if self.rows.grew:
            self.list.scroll_to(self.rows.row_count() - 1)
            self.rows.grew = False
        self.list.draw(p, rect.x, rect.y + _PAD, rect.w,
                       max(rect.h - _ROW - 2 * _PAD, _ROW))

        # What Ctrl+Z would do, spelled out: the panel exists to answer that.
        try:
            registry = self.viewer.objects
            nxt = registry._undo[-1].label if registry.can_undo() else ""
        except Exception:  # noqa: BLE001
            nxt = ""
        if nxt:
            p.text(rect.x + _PAD, rect.y + rect.h - _ROW - 2.0,
                   rect.w - 2 * _PAD, _ROW, ALIGN_VCENTER | ALIGN_LEFT,
                   tr("ctrl+z: {nxt}").format(nxt=nxt), style.GOLD)


class _HistoryRows:
    """The undo ring as rows: what happened, and how far back it is.

    Kept as a model rather than as a list the panel walks, because that is what
    lets the view ask for the twenty rows it draws instead of the thousand the
    ring holds. ``revision`` moves when the history does, which is also what
    tells the panel to scroll to the newest entry.
    """

    def __init__(self, viewer) -> None:
        self.viewer = viewer
        self.revision = 0
        self.grew = True
        self._changes: list = []
        self._undone: set[int] = set()

    def refresh(self) -> None:
        """Re-read the ring. Cheap: it is a list copy and a set of revisions."""
        try:
            changes = list(self.viewer.object_history())
        except Exception:  # noqa: BLE001 - a panel is not worth a frame
            changes = []
        try:
            undone = {c.revision for c in self.viewer.objects._redo}
        except Exception:  # noqa: BLE001
            undone = set()
        if len(changes) != len(self._changes):
            self.grew = True
        if changes != self._changes or undone != self._undone:
            self._changes, self._undone = changes, undone
            self.revision += 1

    def row_count(self) -> int:
        return len(self._changes)

    def row(self, index: int) -> Row:
        change = self._changes[index]
        last = index == len(self._changes) - 1
        # Gold for the live edge, dim for what has been undone.
        colour = (style.DIM if change.revision in self._undone
                  else style.GOLD if last else style.TEXT)
        return Row(
            text=str(change.label or change.kind),
            right=str(change.revision),
            colour=colour,
            right_colour=style.DIM,
        )
