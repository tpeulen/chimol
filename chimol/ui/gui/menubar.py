"""InternalGui: the menubar methods (a mixin; see gui.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    ALIGN_CENTER,
    ALIGN_LEFT,
    ALIGN_VCENTER,
    MenuEntry,
    Rect,
    _OpenMenu,
)

from emtk import boxes, style

from chimol.i18n import tr

from .. import palette, parts
from ._surface import Base


class MenubarMixin(Base):
    def _menubar_row_count(self) -> int:
        """How many rows the titles wrap to in the room the bar has.

        A bar wider than a narrow viewport used to run off its right edge, so the last menus (Density, Tree)
        could not be reached; the titles now wrap onto a second row instead of shrinking the interface.
        """
        if self._width <= 0:
            return 1
        room = float(self._width) - self.effective_column_width()
        x, rows = self.PAD, 1
        for title, _entries in self.menubar:
            w = self._text_w(tr(title)) + 2 * self.MENU_PAD
            if x > self.PAD and x + w > room:
                rows += 1
                x = self.PAD
            x += w
        return rows
    def menubar_height(self) -> float:
        """Height the menu bar takes from the top of the scene."""
        if not (self.menus_visible and self.menubar_visible and self.menubar):
            return 0.0
        return self.MENUBAR_H * self._menubar_row_count()
    def layout_menubar(self, width: int, height: int) -> None:
        """Lay the titles out left to right along the top, wrapping onto further rows when they do not fit."""
        self._menubar_rects = []
        if not self.menubar_height():
            return
        room = float(width) - self.effective_column_width() if width > 0 else float("inf")
        x, row = self.PAD, 0
        for title, entries in self.menubar:
            w = self._text_w(tr(title)) + 2 * self.MENU_PAD
            if x > self.PAD and x + w > room:
                row += 1
                x = self.PAD
            self._menubar_rects.append((Rect(x, row * self.MENUBAR_H, w, self.MENUBAR_H), title, entries))
            x += w
    def _menubar_hit(self, x: float, y: float):
        """The bar entry under ``(x, y)``, or ``None``."""
        if not self.menubar_height():
            return None
        for index, (rect, _title, _entries) in enumerate(self._menubar_rects):
            if rect.contains(x, y):
                return index
        return None
    def open_context_menu(self, x: float, y: float, target: str = "sele") -> bool:
        """Open the object menus at the cursor -- a right-click in the scene.

        PyMOL's own mouse-mode block promises this: the `SnglClk` row reads
        `R  Menu`. The five per-object menus were reachable only from the object
        list's buttons, so the promise on screen was not kept anywhere.

        Parameters
        ----------
        x, y : float
            Where to open it.
        target : str, optional
            What the entries act on -- the picked object, or `sele`.
        """
        if not self.menus_visible:
            return False
        self.close_menus()
        entries = tuple(
            MenuEntry(title, None, "", children=tuple(rows))
            for _key, title, rows in self.object_menus()
        )
        self._open_menu(f"{target}:", target, entries, x, y)
        return True
    def open_menubar(self, index: int) -> bool:
        """Drop the menu at *index* open under its title."""
        if not (0 <= index < len(self._menubar_rects)):
            return False
        rect, title, entries = self._menubar_rects[index]
        self.close_menus()
        if not entries:
            return False
        self._menubar_open = index
        self._open_menu(f"{tr(title)}:", "", entries, rect.x, rect.y + rect.h)
        return True
    def _paint_menubar(self, p) -> None:
        """Draw the bar; the open title stays lit while its menu is down."""
        if not self.menubar_height():
            return
        width = float(self._width) - self.effective_column_width()
        p.fill_rect(0.0, 0.0, max(width, 1.0), self.menubar_height(), palette.MENUBAR_BG)
        hover = self._hover.row if self._hover.kind == "menubar" else -1
        for index, (rect, title, _entries) in enumerate(self._menubar_rects):
            lit = index == self._menubar_open or index == hover
            if lit:
                boxes.row(p, rect.x, rect.y + 2.0, rect.w, rect.h - 4.0,
                          palette.MENUBAR_SEL_BG)
            p.text(rect.x, rect.y, rect.w, rect.h, ALIGN_CENTER, tr(title),
                   palette.MENUBAR_FG)
    def top_band_height(self) -> float:
        """Everything the chrome takes off the top of the scene.

        The menu bar and the sequence strip stack, and the renderer needs one
        number for where the 3-D view starts -- asking for the strip alone put
        the molecule under the bar.
        """
        return self.menubar_height() + self.toolbar_height() + self.sequence_height()
    def has_menu(self) -> bool:
        """Whether a menu is currently open."""
        return bool(self._menus)
    def close_menus(self) -> None:
        """Dismiss any open menu, and unlight the bar title that opened it."""
        self._menubar_open = -1
        self._menus = []
    def _menu_at(self, x: float, y: float) -> tuple[int | None, MenuEntry | None]:
        """Return ``(depth, entry)`` for the deepest open menu under the cursor.

        Deepest first, because a child is drawn over its parent and, on a window
        too narrow to hold the chain, may still be sitting on top of it.
        ``entry`` is ``None`` when the cursor is on the menu but not on a row --
        the title, the padding, or the gap a separator leaves.
        """
        for depth in range(len(self._menus) - 1, -1, -1):
            menu = self._menus[depth]
            for rect, entry in menu.item_rects:
                # A scrolled-out row keeps its rectangle -- it is the same list
                # the painter walks -- so the visibility test has to be here as
                # well, or a menu would take clicks through its own title.
                if rect.contains(x, y) and self._menu_row_visible(menu, rect):
                    return depth, entry
            if menu.rect.contains(x, y):
                return depth, None
        return None, None
    def _track_menu_hover(self, x: float, y: float) -> bool:
        """Open the submenu under the cursor and close the branch it left.

        A submenu opening on hover is only half of the behaviour; PyMOL's
        ``PopUp`` drag also *frees the child* the moment the cursor moves to
        another row of the parent, and walks back up when the cursor re-enters
        it. Without that half, every submenu passed over stayed on screen and
        the menu became a pile of overlapping boxes.

        Returns whether anything opened or closed.
        """
        depth, entry = self._menu_at(x, y)
        if depth is None:
            # Off the menus -- but not off the *gap between* them. A submenu
            # opens beside its parent with `CHILD_GAP` of nothing in between, so
            # the straight line from the parent's row to the child's first item
            # crosses pixels that belong to neither menu. Collapsing on those
            # closed the child under the cursor on its way there, which made
            # every submenu unreachable by the obvious gesture.
            #
            # So the branch still collapses when the cursor genuinely leaves --
            # into the scene, into the object list -- and tolerates the seam.
            if self._within_menu_reach(x, y):
                return False
            return self._collapse_to(1)
        if entry is not None and entry.is_submenu:
            child = self._menus[depth + 1] if len(self._menus) > depth + 1 else None
            if child is not None and child.owner is entry:
                return self._collapse_to(depth + 2)   # its own children, though
            self._collapse_to(depth + 1)
            self._open_submenu(entry)
            return True
        return self._collapse_to(depth + 1)
    def _within_menu_reach(self, x: float, y: float) -> bool:
        """Whether ``(x, y)`` is inside the open menus' bounds, plus the seam.

        Parameters
        ----------
        x, y : float
            Cursor position, in logical pixels.

        Returns
        -------
        bool
            ``True`` for a point between two open menus -- the ``CHILD_GAP``
            seam a diagonal move across has to survive -- and ``False`` for one
            genuinely outside them.
        """
        if not self._menus:
            return False
        pad = float(self.CHILD_GAP) + 1.0
        left = min(menu.rect.x for menu in self._menus) - pad
        right = max(menu.rect.x + menu.rect.w for menu in self._menus) + pad
        top = min(menu.rect.y for menu in self._menus) - pad
        bottom = max(menu.rect.y + menu.rect.h for menu in self._menus) + pad
        return left <= x <= right and top <= y <= bottom
    def _collapse_to(self, depth: int) -> bool:
        """Close every menu deeper than *depth*. Returns whether any was open."""
        if len(self._menus) <= depth:
            return False
        del self._menus[depth:]
        return True
    # ── menus ────────────────────────────────────────────────────────────
    def _open_menu(self, title, target, entries, x, y, parent=None,
                   owner=None) -> None:
        menu = _OpenMenu(title=title, target=target, entries=list(entries), x=x, y=y,
                         parent=parent, owner=owner,
                         affinity=parent.affinity if parent is not None else 1)
        self._layout_menu(menu)
        self._menus.append(menu)
        # The hover tip of the control that opened this menu would otherwise
        # stay up beside it until the pointer moves: `mouse_move` suppresses
        # tips while a menu is open, but a press does not move the pointer.
        self._tooltip = None
    def _open_submenu(self, entry: MenuEntry) -> None:
        """Open *entry*'s children beside the row they hang off."""
        if self._menus and self._menus[-1].owner is entry:
            return                       # already open, and on the right row
        for depth in range(len(self._menus) - 1, -1, -1):
            parent = self._menus[depth]
            for rect, candidate in parent.item_rects:
                if candidate is not entry:
                    continue
                del self._menus[depth + 1:]
                # Beside the row, with the child's first *entry* on it rather
                # than the child's title -- PyMOL's `target_y` correction. The
                # x here is a starting point only; `_layout_menu` decides the
                # side, because it is the only place the width is known.
                self._open_menu(
                    tr(entry.label), parent.target, entry.children,
                    parent.rect.x + parent.rect.w + self.CHILD_GAP,
                    rect.y - self.MENU_PAD - self.MENU_ITEM_H,
                    parent, owner=entry,
                )
                return
    def _place_child(
        self, parent: Rect, width: float, affinity: int
    ) -> tuple[float, int]:
        """Return ``(x, affinity)`` for a submenu *width* wide beside *parent*.

        PyMOL's ``PopPlaceChild``: try the preferred side, and if the menu had
        to be shoved back on screen to fit there, flip to the other side and try
        again. That flip is the whole point -- the panel is docked against the
        right edge, so a submenu opened to the right never fits, and clamping it
        into the window instead of flipping is what drew it *on top of its own
        parent*.
        """
        sides = {
            1: parent.x + parent.w + self.CHILD_GAP,
            -1: parent.x - width - self.CHILD_GAP,
        }
        limit = max(self._width - width, 0.0)
        preferred = 1 if affinity >= 0 else -1
        for side in (preferred, -preferred):
            if 0.0 <= sides[side] <= limit:
                return sides[side], side
        # Neither side fits: take the one with more room and clamp into it, so
        # what is lost is at the window edge rather than over the parent.
        side = -1 if parent.x >= self._width - (parent.x + parent.w) else 1
        return min(max(sides[side], 0.0), limit), side
    def _layout_menu(self, menu: _OpenMenu) -> None:
        """Size a menu from its entries and keep every item on screen.

        PyMOL's Action menu is two dozen entries long, which is taller than a
        viewport that is sharing its height with a sequence strip and a console.
        A menu that runs off the bottom is worse than a small font: the entries
        are simply unreachable, and nothing says they are there. So it wraps
        into columns, the way a long menu does everywhere, and the item
        rectangles stay the single source of truth for both drawing and hit
        testing -- they cannot disagree about where an entry is.
        """
        title_h = self.MENU_ITEM_H
        content = title_h + 2 * self.MENU_PAD + sum(
            self.SEPARATOR_H if e.is_separator else self.MENU_ITEM_H
            for e in menu.entries
        )
        height = min(content, float(self._height))
        # A paged menu's title carries "2/3" and the arrows beside it, and both
        # are in the title *row*: without the allowance the page number is
        # drawn underneath the arrows on any menu whose entries are short.
        paged = content > height
        width = max(
            [self._text_w(menu.title)
             + (self._text_w("  00/00") + self._menu_page_width() if paged else 0.0)]
            + [self._text_w(tr(e.label)) + (18 if e.is_submenu else 0) for e in menu.entries]
        ) + 2 * self.MENU_PAD + 12
        if height < content:
            # A whole number of rows, so the bottom one is not sliced through
            # the middle of its text -- which reads as a rendering fault rather
            # than as "there is more below".
            rows = max(int((height - title_h - 2 * self.MENU_PAD) // self.MENU_ITEM_H), 1)
            height = title_h + 2 * self.MENU_PAD + rows * self.MENU_ITEM_H
        menu.max_scroll = max(content - height, 0.0)
        menu.page_px = max(height - title_h - 2 * self.MENU_PAD, self.MENU_ITEM_H)
        menu.scroll = min(max(menu.scroll, 0.0), menu.max_scroll)

        if menu.parent is None:
            x = min(max(menu.x, 0.0), max(self._width - width, 0.0))
        else:
            # A submenu is placed *beside* its parent, never clamped into it.
            x, menu.affinity = self._place_child(
                menu.parent.rect, width, menu.affinity
            )
        y = min(max(menu.y, 0.0), max(self._height - height, 0.0))
        menu.rect = Rect(x, y, width, height)

        menu.item_rects = []
        iy = y + self.MENU_PAD + title_h - menu.scroll
        for entry in menu.entries:
            if entry.is_separator:
                iy += self.SEPARATOR_H
                continue
            menu.item_rects.append((Rect(x, iy, width, self.MENU_ITEM_H), entry))
            iy += self.MENU_ITEM_H
    @staticmethod
    def menu_pages(menu: _OpenMenu) -> tuple[int, int]:
        """Which page of a too-tall menu is showing, and how many there are.

        Returns
        -------
        tuple of int
            ``(page, pages)``, one-based. ``(1, 1)`` when it all fits.
        """
        if menu.max_scroll <= 0.0 or menu.page_px <= 0.0:
            return (1, 1)
        pages = int(menu.max_scroll // menu.page_px) + 2 \
            if menu.max_scroll % menu.page_px else int(menu.max_scroll // menu.page_px) + 1
        page = int(round(menu.scroll / menu.page_px)) + 1
        return (min(page, pages), pages)
    def page_menu(self, delta: int, depth: int | None = None) -> bool:
        """Turn a too-tall menu's page. Returns whether anything moved.

        Parameters
        ----------
        delta : int
            ``+1`` forward, ``-1`` back.
        depth : int, optional
            Which open menu; the innermost by default.
        """
        if not self._menus:
            return False
        menu = self._menus[depth if depth is not None else -1]
        if menu.max_scroll <= 0.0:
            return False
        wanted = min(max(menu.scroll + delta * menu.page_px, 0.0), menu.max_scroll)
        wanted = self._snap_scroll(menu, wanted)
        if wanted == menu.scroll:
            return False
        menu.scroll = wanted
        # Children hang off a row that has just moved, so they cannot stay.
        del self._menus[self._menus.index(menu) + 1:]
        self._layout_menu(menu)
        return True
    def _menu_page_width(self) -> float:
        """The width of the two arrows that turn the page of a menu."""
        return 2.0 * self.MENU_ITEM_H
    def _menu_page_button(self, menu: _OpenMenu) -> Rect:
        """The arrows in a menu's title row, as a press target."""
        rect = menu.rect
        width = self._menu_page_width()
        return Rect(rect.x + rect.w - width - self.MENU_PAD, rect.y + self.MENU_PAD,
                    width, self.MENU_ITEM_H)
    def _snap_scroll(self, menu: _OpenMenu, wanted: float) -> float:
        """Round a scroll offset to the nearest row boundary.

        So the first visible row starts flush with the top of the list instead
        of being sliced through its text. The separators are why a fixed step
        cannot do this on its own: they are five pixels, not a row, so the
        entries below one are off the row grid.
        """
        offsets = [0.0]
        y = 0.0
        for entry in menu.entries:
            y += self.SEPARATOR_H if entry.is_separator else self.MENU_ITEM_H
            if y <= menu.max_scroll:
                offsets.append(y)
        offsets.append(menu.max_scroll)
        return min(offsets, key=lambda candidate: abs(candidate - wanted))
    def _menu_row_visible(self, menu: _OpenMenu, rect: Rect) -> bool:
        """Whether a row is inside the menu's window rather than scrolled out."""
        top = menu.rect.y + self.MENU_PAD + self.MENU_ITEM_H
        return rect.y >= top - 1 and rect.y + rect.h <= menu.rect.y + menu.rect.h + 1
    def scroll_menu(self, x: float, y: float, steps: int) -> bool:
        """Scroll the menu under the cursor by *steps* notches. Returns if it moved.

        PyMOL's ``CPopUp::release`` translates the whole pop-up by ten pixels a
        notch rather than wrapping a long menu into columns, and that is the
        behaviour: a wrapped menu loses its **grouping**, which is most of what
        a menu's order is saying. chimol's Action menu wrapped on any short
        window and the two columns then read as one list broken in an arbitrary
        place, with the separators dropped to keep the columns aligned.
        """
        if self.scroll_info(x, y, steps):
            return True
        depth, _entry = self._menu_at(x, y)
        if depth is None:
            return False
        menu = self._menus[depth]
        if menu.max_scroll <= 0.0:
            return False
        before = menu.scroll
        wanted = min(
            max(menu.scroll - steps * self.MENU_SCROLL_PX, 0.0), menu.max_scroll
        )
        menu.scroll = self._snap_scroll(menu, wanted)
        if menu.scroll == before:
            return False
        # The children hang off rows that have just moved, so they are stale.
        del self._menus[depth + 1:]
        self._layout_menu(menu)
        return True
    def _paint_menu(self, p, menu: _OpenMenu) -> None:
        """Draw one open menu, its title row, and its scroll marks."""
        rect = menu.rect
        boxes.popup(p, rect.x, rect.y, rect.w, rect.h, palette.MENU_EDGE, palette.MENU_BG)

        page, pages = self.menu_pages(menu)
        title = menu.title if pages == 1 else f"{menu.title}  {page}/{pages}"
        room = rect.w - (self._menu_page_button(menu).w if pages > 1 else 0.0)
        p.text(
            rect.x + self.MENU_PAD + 4.0, rect.y + self.MENU_PAD - 1.0,
            max(room - self.MENU_PAD - 4.0, 1.0), self.MENU_ITEM_H,
            ALIGN_VCENTER | ALIGN_LEFT, title, palette.MENU_TITLE_FG,
        )

        # Say which way there is more, when the menu is taller than the window.
        # In the *title* row, not at the edges of the list: an arrow on the last
        # row would sit on top of that row's own text and its submenu marker.
        # PyMOL draws nothing at all and simply scrolls, which leaves a menu
        # that is silently cut off at the window edge -- the complaint that the
        # column-wrapping this replaces was trying to answer.
        if menu.max_scroll > 0.0:
            button = self._menu_page_button(menu)
            half = button.w * 0.5
            for index, (way, more) in enumerate((
                ("up", menu.scroll > 0.0), ("down", menu.scroll < menu.max_scroll),
            )):
                parts.button(p, button.x + index * half, button.y + 1.0, half - 1.0,
                             button.h - 2.0, enabled=more,
                             corners=boxes.RIGHT if index else boxes.LEFT)
                parts.arrow(p, button.x + index * half, button.y, half - 1.0, button.h, way,
                            palette.BUTTON_FG if more else palette.BUTTON_OFF_FG)

        # Below the title, so a scrolled row cannot be drawn over it.
        p.push_clip(
            rect.x,
            rect.y + self.MENU_PAD + self.MENU_ITEM_H,
            rect.w,
            max(rect.h - self.MENU_PAD - self.MENU_ITEM_H, 0.0),
        )
        try:
            above = None
            for item_rect, entry in menu.item_rects:
                if above is not None and item_rect.y - above > 1.0:
                    # the gap a separator leaves between two groups of entries
                    p.fill_rect(item_rect.x + self.MENU_PAD, (above + item_rect.y) * 0.5 - 0.5,
                                item_rect.w - 2 * self.MENU_PAD, 1.0, style.SEPARATOR)
                above = item_rect.y + item_rect.h
                hovered = (self._hover.kind == "menu" and self._hover.entry is entry)
                if hovered and (entry.command is not None or entry.is_submenu):
                    boxes.row(p, item_rect.x + 3.0, item_rect.y,
                              item_rect.w - 6.0, item_rect.h, palette.MENU_SEL_BG)
                enabled = entry.is_submenu or entry.command is not None
                colour = palette.MENU_FG if enabled else palette.MENU_DISABLED_FG
                p.text(
                    item_rect.x + self.MENU_PAD + 4.0, item_rect.y,
                    item_rect.w - 2 * self.MENU_PAD, item_rect.h,
                    ALIGN_VCENTER | ALIGN_LEFT, tr(entry.label), colour,
                )
                if entry.is_submenu:
                    parts.arrow(p, item_rect.x + item_rect.w - item_rect.h - 2.0,
                                item_rect.y, item_rect.h, item_rect.h, "right", colour)
        finally:
            p.pop_clip()
