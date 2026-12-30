"""``EditorPanel``: the code editor in a viewport window, on every host.

What ``editor <file>`` opens: the
:class:`~emtk.widgets.text_editor.TextEditor` in a
:class:`~chimol.ui.gui.GuiWindow`: a title row with the path and a *Save*
button (also ``ctrl+s``), the editor with its scrollbar below, wheel to scroll,
drag to select. Several files open as several windows (``editor:<name>`` keys).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

from emtk import style
from emtk.painter import ALIGN_LEFT, ALIGN_RIGHT, ALIGN_VCENTER
from chimol.i18n import tr

from .. import parts
from ..gui import GuiWindow

logger = logging.getLogger(__name__)

_ROW = 22.0
_PAD = 4.0

#: The name chimol's own script language answers to in a language picker.
LANGUAGE_NAME = "chimol"


def chimol_language(commands=()):
    """Build the highlighting language for a chimol script.

    emtk knows the *shape* of a command script -- verbs, ``#`` comments,
    strings, numbers -- and holds no vocabulary of its own; a widget toolkit
    that knew what ``byres`` meant would be a toolkit with a molecular viewer
    inside it. Both vocabularies chimol does own are already enumerated: the
    verbs by the command registry, the argument words by the selection
    grammar. So both are read from where they live, and a command or a
    keyword added there colours in the editor with nobody editing a list.

    Parameters
    ----------
    commands : iterable of str, optional
        Command names, usually a registry's keys.

    Returns
    -------
    emtk.widgets.text_editor.Language
    """
    from emtk.widgets import text_editor as te  # noqa: PLC0415

    from ...core.selection.keywords import KEYWORDS  # noqa: PLC0415

    return te.Language.commands(commands, KEYWORDS, name=LANGUAGE_NAME)


class EditorPanel:
    """One editor window over one file (or a scratch buffer)."""

    def __init__(self, editor, path: Optional[Path] = None, *, title: str = "",
                 on_save: Optional[Callable[[Path, str], None]] = None,
                 on_change=None) -> None:
        self.editor = editor
        self.path = Path(path) if path is not None else None
        self.title = title or (self.path.name if self.path is not None else tr("Editor"))
        self.on_save = on_save
        self.on_change = on_change
        self.status = ""
        self._save_box: tuple[float, float, float, float] | None = None
        self._body: tuple[float, float, float, float] | None = None
        self._gui = None

    @property
    def window_key(self) -> str:
        return f"editor:{self.path.name if self.path is not None else 'scratch'}"

    def attach(self, gui) -> None:
        self._gui = gui

    def window(self, **kwargs) -> GuiWindow:
        options = dict(key=self.window_key, title=tr("Editor -- {title}").format(title=self.title), x=80.0, y=80.0,
                       w=640.0, h=420.0, transient=False, resizable=True, min_w=280.0, min_h=160.0)
        options.update(kwargs)
        return GuiWindow(body=self.draw, on_press=self.press, on_drag=self.drag,
                         on_release=self.release, on_wheel=self.wheel, on_key=self, **options)

    # -- drawing --------------------------------------------------------- #
    def draw(self, p, rect) -> None:
        x, y, w = rect.x + _PAD, rect.y + _PAD, rect.w - 2 * _PAD
        where = str(self.path) if self.path is not None else tr("(scratch)")
        label = tr("Save") + (" *" if getattr(self.editor, "modified", False) else "")
        bw = max(p.text_width(label) + 16.0, 52.0)
        self._save_box = (x + w - bw, y + 2.0, bw, _ROW - 4.0)
        parts.button(p, *self._save_box, label)
        room = w - bw - 8.0
        if self.status:
            p.text(x, y, room, _ROW, ALIGN_RIGHT | ALIGN_VCENTER, self.status, style.DIM)
            room -= p.text_width(self.status) + 8.0
        p.text(x, y, room, _ROW, ALIGN_LEFT | ALIGN_VCENTER, style.fit_text(p, where, room),
               style.DIM)
        top = y + _ROW + 2.0
        self._body = (x, top, w, max(rect.y + rect.h - _PAD - top, _ROW))
        self.editor.draw(p, *self._body)

    # -- input ---------------------------------------------------------------- #
    def press(self, x: float, y: float, rect) -> bool:
        if self._save_box and _inside(self._save_box, x, y):
            self.save()
            return True
        if self._body and _inside(self._body, x, y):
            self.editor.press(x, y, *self._body)
            return True
        return True

    def drag(self, x: float, y: float, rect) -> bool:
        if self._body is None:
            return False
        self.editor.drag(x, y, *self._body)
        return True

    def release(self) -> None:
        self.editor.release()

    def wheel(self, x: float, y: float, steps: int, rect) -> bool:
        self.editor.scroll(3 * int(steps))
        return True

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        from emtk.events import CONTROL_MODIFIER, META_MODIFIER  # noqa: PLC0415

        if text.lower() == "s" and modifiers & (CONTROL_MODIFIER | META_MODIFIER):
            self.save()
            return True
        handled = bool(self.editor.key(key, text, modifiers))
        if handled and callable(self.on_change):
            try:
                self.on_change()
            except Exception:  # noqa: BLE001
                pass
        return handled

    # -- saving ------------------------------------------------------------------ #
    @property
    def text(self) -> str:
        return self.editor.text

    def save(self) -> bool:
        if self.path is None:
            self.status = tr("no file to save to")
            return False
        try:
            self.path.write_text(self.editor.text, encoding="utf-8")
        except OSError as exc:
            self.status = tr("could not save: {exc}").format(exc=exc)
            logger.warning("editor: %s", self.status)
            return False
        self.status = tr("saved")
        mark = getattr(self.editor, "mark_saved", None)
        if callable(mark):
            mark()
        if callable(self.on_save):
            try:
                self.on_save(self.path, self.editor.text)
            except Exception:  # noqa: BLE001 - a hook must not undo the save
                logger.warning("editor: on_save hook failed", exc_info=True)
        return True


def _inside(box, x: float, y: float) -> bool:
    bx, by, bw, bh = box
    return bx <= x <= bx + bw and by <= y <= by + bh


__all__ = ["EditorPanel", "LANGUAGE_NAME", "chimol_language"]
