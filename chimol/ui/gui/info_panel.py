"""InternalGui: the info panel methods (a mixin; see gui.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    ALIGN_LEFT,
    ALIGN_VCENTER,
    Rect,
    _wrap_lines,
    char_width,
    code_face,
    logger,
)

from emtk import boxes, style

from chimol.i18n import tr

from .. import palette, parts
from ._surface import Base


class InfoPanelMixin(Base):
    def layout_info(self, width: int, height: int) -> None:
        """Place the system-info panel above the prompt, bottom-left.

        Above the prompt because this object lays out both. The bottom left is
        also the emptiest corner of a framed structure -- the strip and the
        object list already own the top.
        """
        if not self.info_visible or not self.info_text:
            self._info_rect = Rect(0, 0, 0, 0)
            self._info_lines = []
            return

        char_w = char_width(self.FONT_PT)
        room = max(float(width) - self.effective_column_width(), 1.0)
        # A long answer gets a wider box as well as a taller one: 42 columns
        # wraps a docstring into a ribbon, and the reading is the point.
        # A *listing* always gets the wide ceiling, however few rows survive the
        # filter: its rows are fixed-width columns, so narrowing the box wraps
        # them and the continuation lands at the left margin, reading as a row
        # of its own. Filtering 178 commands down to 13 did exactly that.
        ceiling = (
            self.INFO_WIDE_CHARS
            if (self._info_items
                or len(str(self.info_text).splitlines()) > self.INFO_TALL_AFTER)
            else self.INFO_MAX_CHARS
        )
        max_chars = int(min(ceiling,
                            max((room - 2 * self.MARGIN) / char_w, 1)))
        wrapped = _wrap_lines(self.info_text, max(max_chars, 1))
        if wrapped != self._info_lines:
            # New text starts at the top: a scroll position carried over from
            # the previous answer lands in the middle of this one.
            self._info_scroll = 0
        self._info_lines = wrapped
        if not self._info_lines:
            self._info_rect = Rect(0, 0, 0, 0)
            return

        longest = max(len(line) for line in self._info_lines)
        box_w = max(longest, self.INFO_MIN_CHARS) * char_w + 2 * self.PAD
        box_h = len(self._info_lines) * self.INFO_ROW_H + 2 * self.PAD

        # The strip owns the top of the scene and the prompt the bottom; the
        # panel gets what is between them and is *clipped* to it rather than
        # growing past either. A viewport too short to hold even one line
        # leaves the panel out entirely -- a box drawn over the strip or the
        # prompt is worse than no box, and both of those are how the widget
        # this replaced behaved.
        top = self.top_band_height() + self.MARGIN
        bottom = float(height) - self.command_area_height() - self.MARGIN
        available = bottom - top
        if available < self.CMD_ROW_H + 2 * self.PAD:
            self._info_rect = Rect(0, 0, 0, 0)
            self._info_lines = []
            return
        # Take the room rather than hug the content. The panel is where `help`
        # answers now, and a box sized to a two-line summary showed the first
        # fifteen lines of a hundred-line answer -- reported as "the help text
        # should occupy more vertical space, must fit in the window". Long text
        # therefore fills the band between the strip and the prompt; a short
        # summary still shrinks to fit, because a mostly-empty box over the
        # molecule is its own defect.
        if len(self._info_lines) > self.INFO_TALL_AFTER:
            box_h = available
        else:
            box_h = min(box_h, available)
        self._info_rect = Rect(self.MARGIN, bottom - box_h, box_w, box_h)
        self._info_scroll = min(self._info_scroll, self.info_max_scroll())
    def info_visible_rows(self) -> int:
        """How many lines the info panel can show at its current height."""
        if self._info_rect.h <= 0.0:
            return 0
        room = self._info_rect.h - 2 * self.PAD
        if self._info_items:
            room -= self.INFO_ROW_H + 2.0        # the filter box
        return max(int(room // self.INFO_ROW_H), 0)
    def info_max_scroll(self) -> int:
        """The furthest the info panel may be scrolled, in lines."""
        return max(len(self._info_lines) - self.info_visible_rows(), 0)
    def info_token_at(self, x: float, y: float) -> str | None:
        """The word under ``(x, y)`` in the info panel, if there is one.

        ``help`` and ``help_settings`` answer with names laid out in fixed-width
        columns, so what looks like a table is a list of strings. Making those
        names live needs only the inverse of the way they are drawn: the font is
        monospaced, so a point maps to a line and a character offset, and the
        word is whatever whitespace-delimited run contains that offset.

        Deliberately generic rather than parsing the column layout that
        :meth:`Cmd._columns` happens to use today. A hit test written against
        that layout answers confidently and wrongly the moment a listing is
        formatted any other way, and nothing about the wrong answer looks wrong.

        Parameters
        ----------
        x, y : float
            A point in viewport pixels.

        Returns
        -------
        str or None
            The word, or ``None`` when the point is outside the panel, past the
            end of a line, or on whitespace.
        """
        if not self.info_contains(x, y):
            return None
        rect = self._info_rect
        row = int((y - rect.y - self.PAD) // self.INFO_ROW_H)
        index = self._info_scroll + row
        if row < 0 or not (0 <= index < len(self._info_lines)):
            return None
        line = self._info_lines[index]

        char_w = char_width(self.FONT_PT)
        if char_w <= 0.0:
            return None
        column = int((x - rect.x - self.PAD) // char_w)
        if column < 0 or column >= len(line) or line[column].isspace():
            return None

        start = column
        while start > 0 and not line[start - 1].isspace():
            start -= 1
        end = column
        while end < len(line) and not line[end].isspace():
            end += 1
        token = line[start:end].strip()
        # Punctuation is layout, not a name: the listings put a colon after a
        # heading and parentheses around a count.
        token = token.strip("():,.")
        return token or None
    def set_info_listing(self, title: str, items) -> None:
        """Show a filterable listing in the info panel.

        Parameters
        ----------
        title : str
            The heading, e.g. ``"Commands"``.
        items : iterable of (str, str) or (str, str, str)
            ``(name, description)`` pairs, or triples carrying a third element:
            the **command a click runs**. A two-item entry is typed at the
            prompt on click (a command list is browsed, and a click that *ran*
            the name under it would eventually run ``delete``); a three-item
            entry runs, because what it names is an action the reader is
            choosing -- a demo, not a vocabulary word. The description is not
            drawn -- it is what the filter also searches, so typing ``colour``
            finds ``spectrum`` even though the word is not in its name.
        """
        self._info_title = str(title)
        self._info_items = []
        self._info_commands = {}
        for item in items:
            name = str(item[0])
            doc = str(item[1]) if len(item) > 1 and item[1] else ""
            command = str(item[2]) if len(item) > 2 and item[2] else ""
            self._info_items.append((name, doc))
            if command:
                self._info_commands[name] = command
        self.info_filter.text = ""
        self.info_filter.cursor = 0
        self._rebuild_info_listing()
    def _rebuild_info_listing(self) -> None:
        """Re-lay the listing for the current filter."""
        if not self._info_items:
            return
        query = self.info_filter.text.strip().lower()
        matched = [
            name for name, doc in self._info_items
            if not query or query in name.lower() or query in doc.lower()
        ]
        if query:
            heading = tr("{title} ({shown} of {total}):").format(
                title=self._info_title, shown=len(matched), total=len(self._info_items))
        else:
            heading = tr("{title} ({total}):").format(
                title=self._info_title, total=len(matched))
        if matched:
            width = max(len(n) for n in matched) + 2
            rows = [
                "  " + "".join(n.ljust(width) for n in matched[i:i + self.INFO_COLUMNS])
                for i in range(0, len(matched), self.INFO_COLUMNS)
            ]
        else:
            rows = ["  " + tr("(nothing matches)")]
        text = heading + "\n\n" + "\n".join(rows)
        self.info_text = text
        if self.on_info_text is not None:
            try:
                self.on_info_text(text)
            except Exception:  # noqa: BLE001 - a listing is not worth a frame
                logger.debug("info text callback failed", exc_info=True)
    def info_filter_box(self) -> "Rect":
        """Where the filter box sits, or an empty rect when there is none."""
        rect = self._info_rect
        if not self._info_items or rect.w <= 0:
            return Rect(0, 0, 0, 0)
        # Narrowed by the pin box: the two share the panel's top row, and a
        # filter box running to the edge would sit under the pin.
        width = max(rect.w - 2 * self.PAD - self.INFO_PIN - 4.0, 1.0)
        return Rect(rect.x + self.PAD, rect.y + self.PAD, width,
                    float(self.INFO_ROW_H))
    def info_pin_box(self) -> "Rect":
        """Where the pin box sits, or an empty rect when there is no panel."""
        rect = self._info_rect
        if rect.w <= 0:
            return Rect(0, 0, 0, 0)
        return Rect(rect.x + rect.w - self.PAD - self.INFO_PIN,
                    rect.y + self.PAD, self.INFO_PIN, self.INFO_PIN)
    def press_info_pin(self, x: float, y: float) -> bool:
        """Flip the pin if the press landed in its box.

        The pin is what keeps a page of reference floating beside the view:
        unpinned, the panel answers a click in the scene by putting itself
        away -- right behaviour for an answer, wrong for a table the reader
        is still consulting.
        """
        box = self.info_pin_box()
        if box.w <= 0 or not box.contains(x, y):
            return False
        self.info_pinned = not self.info_pinned
        return True
    def press_info_filter(self, x: float, y: float) -> bool:
        """Give the filter box the keyboard if the press landed in it."""
        box = self.info_filter_box()
        if box.w <= 0 or not box.contains(x, y):
            return False
        self.focus_field(self.info_filter)
        return True
    def clear_info_listing(self, *, text: bool = False) -> None:
        """Forget the listing, so the panel shows prose again.

        Called when something writes plain text into the panel: without it the
        listing keeps ownership of `info_text` and the next `help <name>` shows
        the previous command list.

        Parameters
        ----------
        text : bool, optional
            Also drop what the panel is *displaying*. Off by default, because
            the ordinary caller is about to write its own text in and clearing
            it first would blank the panel for a frame. ``reinitialize`` asks
            for it: it closed the panel but left the last ``help`` listing in
            `info_text`, so anything that reopened the panel -- the next
            structure loading, a `?` -- showed a command list from before the
            reset. A reinitialised viewer has nothing to say yet.
        """
        self._info_items = []
        self._info_commands = {}
        self._info_title = ""
        self.info_filter.text = ""
        self.info_filter.cursor = 0
        if self.focused_field is self.info_filter:
            self.focus_field(None)
        if text:
            self.info_text = ""
            self._info_lines = []
            self._info_scroll = 0
    def hide_info(self) -> None:
        """Put the info panel away and forget where it was scrolled to.

        The scroll is reset because the panel is reused for every answer: kept,
        it would open the next one part-way down for no reason the reader can
        see.
        """
        self.info_visible = False
        self.info_pinned = False
        self._info_scroll = 0
        # And tell whoever *owns* that flag. `refresh_gui_state` re-asserts
        # `gui.info_visible` from the viewer's `_info_visible` on every frame,
        # so clearing only the chrome's copy closed the panel for exactly one
        # frame and the next one put it straight back -- which is why the panel
        # appeared to ignore Escape, a click outside and a click on a name,
        # while the Info button (which flips the viewer's flag) worked.
        if self.on_info_close is not None:
            try:
                self.on_info_close()
            except Exception:  # noqa: BLE001 - closing must not raise
                logger.debug("info close callback failed", exc_info=True)
    def info_contains(self, x: float, y: float) -> bool:
        """Whether the info panel is showing and covers ``(x, y)``.

        Separate from :meth:`scroll_info` because "the pointer is over the
        panel" and "the panel moved" are different questions, and a wheel
        router that conflates them sends the notch to the molecule behind the
        panel whenever the text is already at one end of its travel.

        Parameters
        ----------
        x, y : float
            A point in viewport pixels.

        Returns
        -------
        bool
        """
        return bool(self.info_visible) and self._info_rect.contains(x, y)
    def scroll_info(self, x: float, y: float, steps: int) -> bool:
        """Scroll the info panel under the cursor. Returns whether it moved.

        The panel became scrollable when `help` started printing into it: the
        command list is far longer than a corner of the viewport, and a panel
        that silently shows the first fifteen lines of an answer is worse than
        one that says nothing.
        """
        if not self.info_visible or not self._info_rect.contains(x, y):
            return False
        ceiling = self.info_max_scroll()
        if ceiling <= 0:
            return False
        before = self._info_scroll
        self._info_scroll = min(max(self._info_scroll - int(steps), 0), ceiling)
        return self._info_scroll != before
    def _paint_info(self, p) -> None:
        """Draw the system-info panel."""
        if not self.info_visible:
            return
        rect = self._info_rect
        if rect.w <= 0.0 or not self._info_lines:
            return
        colours = self.info_colors or {}
        back = colours.get("background", palette.OVERLAY_BG)
        fore = colours.get("text", palette.INFO_FG)
        edge = colours.get("border", palette.INFO_EDGE)

        boxes.fill(p, rect.x, rect.y, rect.w, rect.h, back, "window_rounding")
        boxes.outline(p, rect.x, rect.y, rect.w, rect.h, edge, "window_rounding")
        rows = self.info_visible_rows()
        total = len(self._info_lines)
        # The panel has scrolled since it learned to hold `help`, and nothing
        # said so: a wheel is not discoverable and a page of text that ends
        # mid-sentence reads as truncated rather than scrolled.
        bar = self.INFO_BAR_W if total > rows else 0.0
        # The pin box owns the top-right corner (see :meth:`info_pin_box`), so
        # both the text and the scroll track stop short of it.
        text_w = rect.w - 2 * self.PAD - bar - (self.INFO_PIN + 4.0)

        # The pin: lit when the panel is pinned to stay. Drawn before the
        # text so a line that ignores `text_w` runs under it rather than over
        # it -- the box is furniture, and furniture goes underneath nothing.
        pin = self.info_pin_box()
        if pin.w > 0:
            parts.check_box(p, pin.x, pin.y, pin.w, self.info_pinned)

        # The filter box, when this is a listing rather than prose.
        box = self.info_filter_box()
        text_top = rect.y + self.PAD
        if box.w > 0:
            focused = self.focused_field is self.info_filter
            parts.field(p, box.x, box.y, box.w, box.h, focused)
            shown = self.info_filter.text or tr(self.info_filter.placeholder)
            colour = style.TEXT if self.info_filter.text else style.DIM
            p.text(box.x + 4.0, box.y, max(box.w - 8.0, 1.0), box.h,
                   ALIGN_VCENTER | ALIGN_LEFT, shown, colour)
            text_top = box.y + box.h + 2.0

        p.push_clip(rect.x, rect.y, rect.w, rect.h)
        try:
            first = self._info_scroll
            with code_face(p):          # listings stand in columns, and a click finds a word
                for index, line in enumerate(
                    self._info_lines[first: first + max(rows, 0)]
                ):
                    p.text(
                        rect.x + self.PAD,
                        text_top + index * self.INFO_ROW_H,
                        text_w,
                        float(self.INFO_ROW_H),
                        ALIGN_VCENTER | ALIGN_LEFT,
                        line,
                        fore,
                    )
            if bar:
                track_x = rect.x + rect.w - self.PAD - self.INFO_BAR_W
                track_y = rect.y + self.PAD + self.INFO_PIN + 4.0
                track_h = max(rect.h - 2 * self.PAD - self.INFO_PIN - 4.0, 1.0)
                thumb_h = max(track_h * rows / float(total), 14.0)
                travel = max(track_h - thumb_h, 0.0)
                offset = travel * (
                    self._info_scroll / float(max(self.info_max_scroll(), 1))
                )
                parts.scroll_bar(
                    p, Rect(track_x, track_y, self.INFO_BAR_W, track_h),
                    Rect(track_x, track_y + offset, self.INFO_BAR_W, thumb_h),
                )
        finally:
            p.pop_clip()
