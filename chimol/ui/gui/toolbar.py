"""InternalGui: the toolbar methods (a mixin; see gui.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    ALIGN_CENTER,
    Rect,
    logger,
)

from emtk import boxes

from chimol.i18n import tr

from .. import palette
from ._surface import Base


class ToolbarMixin(Base):
    def _toolbar_row_count(self) -> int:
        """How many rows the buttons wrap to in the room the bar has (see ``_menubar_row_count``)."""
        if self._width <= 0:
            return 1
        room = float(self._width) - self.effective_column_width()
        x, rows = self.PAD, 1
        for label, _command, _note in self.toolbar:
            w = self._text_w(tr(label)) + 2 * self.MENU_PAD
            if x > self.PAD and x + w > room:
                rows += 1
                x = self.PAD
            x += w + 2.0
        return rows
    def toolbar_height(self) -> float:
        """Height the toolbar takes from the top of the scene."""
        if not (self.menus_visible and self.toolbar_visible and self.toolbar):
            return 0.0
        return self.TOOLBAR_H * self._toolbar_row_count()
    def layout_toolbar(self, width: int, height: int) -> None:
        """Lay the buttons out left to right, under the menu bar, wrapping onto further rows when they do not fit."""
        self._toolbar_rects = []
        if not self.toolbar_height():
            return
        room = float(width) - self.effective_column_width() if width > 0 else float("inf")
        x, row = self.PAD, 0
        top = self.menubar_height()
        for label, command, note in self.toolbar:
            w = self._text_w(tr(label)) + 2 * self.MENU_PAD
            if x > self.PAD and x + w > room:
                row += 1
                x = self.PAD
            self._toolbar_rects.append(
                (Rect(x, top + row * self.TOOLBAR_H, w, self.TOOLBAR_H), label, command, note)
            )
            x += w + 2.0
    def _toolbar_hit(self, x: float, y: float):
        if not self.toolbar_height():
            return None
        for index, (rect, *_rest) in enumerate(self._toolbar_rects):
            if rect.contains(x, y):
                return index
        return None
    def press_toolbar(self, index: int) -> bool:
        """Run the button's command."""
        if not (0 <= index < len(self._toolbar_rects)):
            return False
        _rect, _label, command, _note = self._toolbar_rects[index]
        if not command or self._run_command is None:
            return False
        self._run_command(command)
        return True
    def _paint_toolbar(self, p) -> None:
        if not self.toolbar_height():
            return
        width = float(self._width) - self.effective_column_width()
        top = self.menubar_height()
        p.fill_rect(0.0, top, max(width, 1.0), self.toolbar_height(),
                    palette.TOOLBAR_BG)
        hover = self._hover.row if self._hover.kind == "toolbar" else -1
        for index, (rect, label, command, _note) in enumerate(self._toolbar_rects):
            checked = self.toolbar_checked(command)
            # A box behind the label, not merely a brighter label: the whole point is to answer
            # "is this on?" at a glance, for a colour-blind reader and on a washed-out
            # projector too.
            if checked or index == hover:
                boxes.fill(p, rect.x, rect.y + 2.0, rect.w, rect.h - 4.0,
                           palette.TOOLBAR_ON_BG if checked else palette.TOOLBAR_HOVER_BG,
                           "frame_rounding")
            p.text(rect.x, rect.y, rect.w, rect.h, ALIGN_CENTER, tr(label),
                   palette.TOOLBAR_ON_FG if checked else palette.TOOLBAR_FG)
    def toolbar_checked(self, command: str) -> bool | None:
        """Whether a toolbar button is *on*, or ``None`` if it has no state.

        Parameters
        ----------
        command : str
            The command the button runs.

        Returns
        -------
        bool or None
        """
        key = str(command).strip()
        if key.startswith("info_panel"):
            return bool(self.info_visible)
        window_key = self.TOOLBAR_WINDOWS.get(key)
        if window_key is not None:
            win = self.window(window_key)
            return bool(win is not None and win.visible)
        if self.toolbar_state is not None:
            try:
                return self.toolbar_state(key)
            except Exception:  # noqa: BLE001 - a light is not worth a frame
                logger.debug("toolbar state lookup failed", exc_info=True)
        return None
