"""InternalGui: the object panel methods (a mixin; see gui.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    ALIGN_CENTER,
    ALIGN_LEFT,
    ALIGN_RIGHT,
    ALIGN_VCENTER,
    BUTTON_COLUMNS,
    COLOR_BUTTON_STOPS,
    GuiRow,
    Hit,
    MODE_NAMES,
    MOVIE_BUTTONS,
    OBJECT_MENUS,
    Rect,
    Sequence,
    _glyph_of,
    _grey_of,
    code_face,
    draw_eye,
    next_mode,
    rows_for,
)

from emtk import boxes, style

from emtk.i18n import generation as i18n_generation

from chimol.i18n import tr

from .. import palette, parts
from ..theme import look_key
from ._surface import Base


class ObjectPanelMixin(Base):
    def set_rows(self, rows: Sequence[GuiRow]) -> None:
        """Replace the panel's contents.

        A menu is dismissed only when the rows actually changed: an open
        menu targets a row, and a row that is gone or renamed leaves it
        pointing at nothing. A refresh that reproduces the same list is not a
        change -- hosts refresh on all sorts of occasions (a release, an
        object-list revision that touched only visibility), and each one
        used to close whatever menu had just opened.
        """
        rows = list(rows)
        if rows != self.rows:
            self.close_menus()
        self.rows = rows
    # ── layout ───────────────────────────────────────────────────────────
    def layout(self, width: int, height: int, name_width: float | None = None) -> None:
        """Place the rows for a viewport of *width* x *height*.

        Anchored top-right, as PyMOL's is. Rows are laid out downward from the
        top margin; the panel is exactly as wide as it needs to be, because a
        fixed width either truncates a long name or wastes the view.
        """
        self._width, self._height = int(width), int(height)
        if name_width is not None:
            self._name_width = float(name_width)

        if self.docked:
            # The column must be at least as wide as the things inside it. It
            # starts at PyMOL's `internal_gui_width` of 220, and only the
            # *splitter drag* used to consult `minimum_column_width` -- so until
            # someone dragged it, the mouse-mode block was laid out wider than
            # the column that positions it and ran off the right edge of the
            # window (`Mouse Mode 3-Button Viewin...`).
            #
            # Not capped to the window. On a viewport narrower than the panel's
            # own minimum the two cannot both be satisfied, and the minimum
            # wins: a panel that overhangs a 200 px window is still readable,
            # where one truncated to fit it is the defect this whole clamp
            # exists to prevent.
            self.column_width = max(self.column_width, self.minimum_column_width())

        column = self.effective_column_width()
        self._splitter = Rect(
            width - column - self.SPLITTER_W / 2, 0.0, self.SPLITTER_W, float(height)
        ) if self.docked else Rect(0, 0, 0, 0)

        buttons_w = self.BUTTON_W * len(OBJECT_MENUS)
        # One extra button-width at the left: the eye. Visibility moved off
        # the name (users toggled objects while trying to select them) onto
        # an explicit control, like the density panel's.
        panel_w = (self.PAD + self.BUTTON_W + self._name_width
                   + self.PAD + buttons_w + self.PAD)
        # The bar gets a column of its own when there is one, rather than
        # being drawn over the row's right-hand buttons.
        if self._panel_overflow > 0.0:
            panel_w += self.OBJECT_BAR_W
        if self.docked:
            panel_w = max(panel_w, column)
        wanted_h = self.ROW_H * len(self.rows) + 2 * self.PAD if self.rows else 0
        # As tall as its rows, but never taller than the viewport it hangs in.
        # A scene with a dye network in it has thirty-odd objects, and a list
        # that grows without limit runs off the bottom of the window: the rows
        # past the edge cannot be clicked, cannot be scrolled to, and take the
        # mouse block with them. Capped and scrolled, the list stays a list.
        # Measured from where the list actually starts, not from the top of
        # the viewport: it hangs under the sequence strip, so a cap taken from
        # the viewport's height still ran off the bottom by exactly that much.
        top = 0.0 if self.docked else float(self.objects_window.y)
        room = max(float(height) - top - self.OBJECT_LIST_MARGIN, self.ROW_H * 3)
        if not self.docked:
            room = min(room, self._room_above_mouse_block(top, float(height)))
            room -= self.WINDOW_TITLE_H
        panel_h = min(wanted_h, room) if wanted_h else 0
        self._panel_overflow = max(wanted_h - panel_h, 0.0)
        self._objects_scroll = min(max(self._objects_scroll, 0.0), self._panel_overflow)
        if self.docked:
            self._panel = Rect(width - column, 0.0, column, panel_h)
        else:
            # The object list is a window now: auto-sized to its rows, placed
            # wherever the user left it (its corner anchor keeps it glued
            # top-right until a drag takes it away), and the panel rectangle
            # is simply that window's body.
            win = self.objects_window
            win.w = panel_w
            win.h = self.WINDOW_TITLE_H + panel_h
            self._apply_window_anchor(win, width, height)
            if win.visible and not win.collapsed:
                self._panel = Rect(
                    win.x, win.y + self.WINDOW_TITLE_H, panel_w, panel_h
                )
            else:
                # A closed or folded window keeps no live hit rectangles, or
                # clicks would land on rows that are not on screen.
                self._panel = Rect(0, 0, 0, 0)
                panel_h = 0

        self._row_rects = []
        self._button_rects = []
        self._eye_rects = []
        y = self._panel.y + self.PAD - self._objects_scroll
        bottom = self._panel.y + panel_h
        for row in self.rows if panel_h else ():
            # A row scrolled out keeps an *empty* rectangle rather than being
            # skipped: the lists are indexed by row number everywhere else --
            # the hit test, the hover, the buttons -- and a list that skips
            # rows renumbers them, which is how a click on one object toggles
            # another.
            visible = y + self.ROW_H > self._panel.y and y < bottom
            self._row_rects.append(
                Rect(self._panel.x, y, panel_w, self.ROW_H) if visible
                else Rect(0, 0, 0, 0)
            )
            self._eye_rects.append(
                Rect(self._panel.x + self.PAD, y, self.BUTTON_W, self.ROW_H)
                if visible else Rect(0, 0, 0, 0)
            )
            bar_room = self.OBJECT_BAR_W if self._panel_overflow > 0.0 else 0.0
            bx = self._panel.x + panel_w - self.PAD - buttons_w - bar_room
            keys: dict[str, Rect] = {}
            for index, (key, _title, _entries) in enumerate(OBJECT_MENUS):
                keys[key] = (
                    Rect(bx + index * self.BUTTON_W, y, self.BUTTON_W, self.ROW_H)
                    if visible else Rect(0, 0, 0, 0)
                )
            self._button_rects.append(keys)
            y += self.ROW_H

        self.layout_menubar(width, height)
        self.layout_toolbar(width, height)
        self.layout_wizard(width, height)
        self.layout_block(width, height)
        self.layout_sequence(width, height)
        self.layout_command(width, height)
        # After the command line: the info panel sits above it, and asking
        # where "above it" is means the prompt has to be placed first.
        self.layout_info(width, height)
        self.layout_windows(width, height)
    def _room_above_mouse_block(self, top: float, height: float) -> float:
        """The height from *top* to the mouse block, while both windows hang in their right-hand corners.

        A long list lay over the block; it scrolls above it instead. On a viewport that leaves no
        three rows above the block, or with a window the user has placed, there is no such limit.
        """
        block = self.mouse_window
        corners = self.objects_window.anchor and block.anchor
        if not (corners and block.visible) or self._window_suppressed(block):
            return height
        block_h = self.WINDOW_TITLE_H + (0.0 if block.collapsed else self._block_height())
        room = height - self._bottom_chrome_height() - block_h - self.PAD - top
        return room if room >= self.WINDOW_TITLE_H + self.ROW_H * 3 else height

    def scroll_objects(self, by: float) -> bool:
        """Scroll the object list by *by* pixels. Returns whether it moved."""
        if self._panel_overflow <= 0.0:
            return False
        before = self._objects_scroll
        self._objects_scroll = min(
            max(self._objects_scroll - float(by), 0.0), self._panel_overflow
        )
        moved = self._objects_scroll != before
        if moved:
            self.objects_window.body_revision += 1
        return moved

    def objects_bar(self) -> Rect | None:
        """The scroll bar's thumb, or ``None`` when the list fits."""
        if self._panel_overflow <= 0.0 or self._panel.h <= 0.0:
            return None
        total = self._panel.h + self._panel_overflow
        height = max(self._panel.h * (self._panel.h / total), 18.0)
        span = self._panel.h - height
        at = (self._objects_scroll / self._panel_overflow) if self._panel_overflow else 0.0
        return Rect(
            self._panel.x + self._panel.w - self.OBJECT_BAR_W,
            self._panel.y + span * at,
            self.OBJECT_BAR_W, height,
        )

    def press_objects_bar(self, x: float, y: float) -> bool:
        """Grab the bar, or jump to where the track was clicked."""
        thumb = self.objects_bar()
        if thumb is None:
            return False
        if not (self._panel.x + self._panel.w - self.OBJECT_BAR_W <= x
                <= self._panel.x + self._panel.w
                and self._panel.y <= y <= self._panel.y + self._panel.h):
            return False
        if thumb.y <= y <= thumb.y + thumb.h:
            self._objects_bar_drag = y - thumb.y
        else:
            self._objects_bar_drag = thumb.h / 2.0
            self.drag_objects_bar(y)
        return True

    def drag_objects_bar(self, y: float) -> bool:
        """Move the list to where the thumb has been dragged."""
        if self._objects_bar_drag is None or self._panel_overflow <= 0.0:
            return False
        thumb = self.objects_bar()
        if thumb is None:
            return False
        span = max(self._panel.h - thumb.h, 1.0)
        at = min(max((y - self._objects_bar_drag - self._panel.y) / span, 0.0), 1.0)
        return self.scroll_objects(self._objects_scroll - at * self._panel_overflow)

    def release_objects_bar(self) -> None:
        """Let the bar go."""
        self._objects_bar_drag = None

    def effective_column_width(self) -> float:
        """What the object column actually takes, folded or not.

        Every place that reserved `column_width` has to ask this instead, or a
        folded panel keeps its space and the fold does nothing visible -- which
        is the whole point of folding it.
        """
        if not (self.visible and self.docked):
            return 0.0
        return self.column_width
    @property
    def movie_panel_visible(self) -> bool:
        """Whether there is a movie to scrub, and therefore a panel for it.

        PyMOL's own rule, from ``MovieGetPanelHeight`` (``layer1/Movie.cpp``):
        the panel has zero height unless a movie is defined or the scene has
        more than one frame. In chimol ``mset`` sets the frame count, so the two
        conditions collapse into one.

        Without it a single-state PDB -- the ordinary case -- got a full-width
        scrubber and a nine-button transport for a timeline of one, which is the
        loudest thing in the panel and controls nothing.
        """
        return int(self.state[1]) > 1
    def object_menus(self):
        """The A/S/H/L/C menus, minus what the loaded scene cannot use.

        The Action menu's ``state`` entry points at the timeline -- the frame
        transport -- and is noise on a single-state structure, which is the
        ordinary thing to have loaded: an entry about frames nobody can step
        reads as a control that is broken rather than one that is hiding.
        Listed only when the scene actually has more than one frame, the same
        rule :attr:`movie_panel_visible` gives the transport.
        """
        from ..menus.bar import object_menu_contributions  # noqa: PLC0415

        # Plugins' rows (``api.add_menu("object:Action", ...)``) after the shipped ones.
        menus = tuple(
            (key, title, tuple(rows) + object_menu_contributions(title))
            for key, title, rows in OBJECT_MENUS
        )
        if self.movie_panel_visible:
            return menus
        return tuple(
            (key, title, tuple(entry for entry in rows if entry.label != "state"))
            for key, title, rows in menus
        )
    def block_columns(self) -> tuple[float, float, float]:
        """``(label_w, cell_w, inner_w)`` of the mouse-mode block, in pixels.

        Measured from the *translated* text of every mode, so a German or
        French label widens its column rather than running into the next one
        -- and measured over all modes, so cycling the mode never resizes the
        block.
        """
        # Every frame lays the block out, and the texts of all modes are four hundred: they
        # are measured again when the language, the face or the size has changed.
        key = (i18n_generation(), look_key(), self.FONT_PT)
        if self._block_measured[0] != key:
            self._block_measured = (key, self._measure_block())
        return self._block_measured[1]
    def _measure_block(self) -> tuple[float, float, float]:
        """:meth:`block_columns`, measured now."""
        width = self._text_w
        gutter = self.block_gutter()
        labels = [tr("Buttons"), tr("Selecting"), tr("State"), tr("Stride")]
        cells = [tr(heading) for _key, heading in BUTTON_COLUMNS] + [tr("Avg")]
        for mode in MODE_NAMES:
            for label, row in rows_for(mode):
                labels.append(tr(label))
                cells.extend(tr(cell) for cell in row if cell)
        label_w = max(width(text) for text in labels) + gutter
        cell_w = max(width(text) for text in cells) + gutter
        widest_mode = max((width(tr(name)) for name in MODE_NAMES.values()), default=0.0)
        title_w = max(label_w + cell_w, width(tr("Mouse Mode")) + gutter)
        inner_w = max(label_w + 4 * cell_w, title_w + widest_mode)
        return label_w, cell_w, inner_w
    def block_gutter(self) -> float:
        """The space between two columns of the mouse-mode block."""
        return self.FONT_PT * 0.9
    def _block_height(self) -> float:
        """The mouse-mode block's height, with the movie transport when it is shown."""
        rows = len(rows_for(self.mouse_mode))
        # +6, not +5: the stride and averaging sliders take a line of their own
        # under the cells that label them. Sized here rather than overlapped --
        # laid on the line below without growing the block, the grooves landed
        # on the timeline track and every press went to the scrubber instead.
        block_h = self.PAD + self.BLOCK_ROW_H * (rows + 6) + self.PAD
        if self.movie_panel_visible:
            block_h += self.SEQ_BAR_H + 4 + self.ROW_H + self.PAD
        return block_h

    def layout_block(self, width: int, height: int) -> None:
        """Place the mouse-mode block and the movie transport, bottom-right.

        Where PyMOL puts them, and for the same reason: it is reference material
        you glance at without leaving the view, so it belongs in the view.
        """
        line_h = self.BLOCK_ROW_H
        label_w, cell_w, inner_w = self.block_columns()
        # Wide enough for **both** rows, not just the widest-looking one. The
        # binding grid needs `label + 4 cells`; the title row needs
        # `label + one cell` of right-aligned "Mouse Mode" and then the mode
        # *name* beside it -- and the longest of those is 16 characters, one
        # more than the grid leaves. Sized from the grid alone (as it was), the
        # title row overflowed by a character in nine of the ten modes, so
        # "3-Button Viewing" drew as "3-Button Viewin" and the `Wheel` heading
        # lost its `l`. Clipped at the window edge it read as a rendering fault
        # rather than a window a character too narrow.
        block_w = self.PAD + inner_w + self.PAD
        # title, the L/M/R/Wheel heading, six binding rows, selecting, state
        rows = len(rows_for(self.mouse_mode))
        movie = self.movie_panel_visible
        block_h = self._block_height()

        if self.docked:
            column = self.effective_column_width()
            block_w = max(block_w, column)
            self._block = Rect(
                width - column, height - block_h, block_w, block_h
            )
        else:
            # The mouse block is a window: auto-sized, glued bottom-right by
            # its anchor until the user drags it, its rectangle the window's
            # body.
            win = self.mouse_window
            win.w = block_w
            win.h = self.WINDOW_TITLE_H + block_h
            self._apply_window_anchor(win, width, height)
            if win.visible and not win.collapsed:
                self._block = Rect(
                    win.x, win.y + self.WINDOW_TITLE_H, block_w, block_h
                )
            else:
                self._block = Rect(0, 0, 0, 0)
        if self._block.w <= 0:
            # A hidden or folded mouse window leaves no live hit rectangles;
            # its sub-rects are all placed relative to the block and would
            # otherwise pile up clickable ghosts at the origin.
            self._mode_rect = Rect(0, 0, 0, 0)
            self._selecting_rect = Rect(0, 0, 0, 0)
            self._stride_rect = Rect(0, 0, 0, 0)
            self._average_rect = Rect(0, 0, 0, 0)
            self._stride_groove = Rect(0, 0, 0, 0)
            self._average_groove = Rect(0, 0, 0, 0)
            self._timeline_track = Rect(0, 0, 0, 0)
            self._timeline_thumb = Rect(0, 0, 0, 0)
            self._movie_rects = []
            return
        self._mode_rect = Rect(
            self._block.x + self.PAD, self._block.y + self.PAD, block_w, line_h
        )
        # The "Selecting" row, two lines under the last binding row (the title
        # and the "Buttons" header come first). PyMOL cycles the selection
        # level from this line, and until it was hit-testable the word was
        # decorative -- it said "Residues" and residues was all a click could
        # ever select.
        self._selecting_rect = Rect(
            self._block.x,
            self._block.y + self.PAD + line_h * (rows + 2),
            block_w,
            line_h,
        )

        # Stride and average share the line under the state.
        stride_y = self._block.y + self.PAD + line_h * (rows + 4)
        label_w, cell_w, _inner_w = self.block_columns()
        split = self.PAD + label_w + cell_w      # label column + one cell
        self._stride_rect = Rect(self._block.x, stride_y, split, line_h)
        self._average_rect = Rect(
            self._block.x + split, stride_y, block_w - split, line_h
        )
        # A groove under each. Both were click-to-step only, which is fine for
        # 1 -> 2 and useless for 1 -> 30: a smoothing window is a value people
        # sweep until the jitter goes, not click at thirty times.
        slider_y = stride_y + line_h
        groove_w = (block_w - 3 * self.PAD) * 0.5
        self._stride_groove = Rect(
            self._block.x + self.PAD, slider_y, groove_w, line_h
        )
        self._average_groove = Rect(
            self._block.x + 2 * self.PAD + groove_w, slider_y, groove_w, line_h
        )

        self._movie_rects = []
        if not movie:
            # Nothing to play: no track, no thumb, no buttons -- and an empty
            # rect fails `contains`, so the hit tests fall through by themselves.
            self._timeline_track = Rect(0, 0, 0, 0)
            self._timeline_thumb = Rect(0, 0, 0, 0)
            return

        # The timeline runs the width of the block, above the transport: the
        # state counter says *where* you are, and this is how you get somewhere
        # else without stepping frame by frame.
        self._timeline_track = Rect(
            self._block.x + self.PAD,
            self._block.y + block_h - self.PAD - self.ROW_H - self.SEQ_BAR_H - 4,
            block_w - 2 * self.PAD,
            self.SEQ_BAR_H,
        )
        current, total = self.state
        span = max(int(total), 1)
        fraction = (max(int(current), 1) - 1) / max(span - 1, 1)
        thumb_w = max(self._timeline_track.w / span, 10.0)
        self._timeline_thumb = Rect(
            self._timeline_track.x + fraction * (self._timeline_track.w - thumb_w),
            self._timeline_track.y, thumb_w, self.SEQ_BAR_H,
        )

        # The transport sits on the block's last line, spread across its width.
        self._movie_rects = []
        count = len(MOVIE_BUTTONS)
        button_w = min(28.0, (block_w - 2 * self.PAD) / count - 2)
        gap = ((block_w - 2 * self.PAD) - button_w * count) / max(count - 1, 1)
        bx = self._block.x + self.PAD
        by = self._block.y + block_h - self.PAD - self.ROW_H
        for glyph, command in MOVIE_BUTTONS:
            self._movie_rects.append((Rect(bx, by, button_w, self.ROW_H), command))
            bx += button_w + gap
    @property
    def block_rect(self) -> Rect:
        """Where the mouse-mode block currently sits."""
        return self._block
    def minimum_column_width(self) -> float:
        """Return the narrowest the column can be and still show what it holds.

        Measured from the contents rather than fixed: the object rows need the
        widest name plus five boxes, the mouse-mode block needs its label column
        and four action columns, and the transport needs a clickable target for
        each of its nine buttons. A constant floor either cuts one of them off
        or stops the splitter well before it needs to.
        """
        rows_w = (
            self.PAD + self._name_width + self.PAD
            + self.BUTTON_W * len(OBJECT_MENUS) + self.PAD
        )
        # Same two rows as `layout_block`, and it has to agree with it: the
        # docked column and the floating window show identical content, so a
        # floor derived from a different formula makes one of them clip.
        block_w = self.PAD + self.block_columns()[2] + self.PAD
        transport_w = 2 * self.PAD + self.MIN_BUTTON_W * len(MOVIE_BUTTONS)
        return max(rows_w, block_w, transport_w)
    def cycle_mouse_mode(self) -> None:
        """Step to the next mode in the ring, as PyMOL's mode line does.

        Within the ring, not through all ten modes: a viewing ring steps
        viewing -> editing -> viewing and never lands on lights or maestro
        unless the ring is changed, which is the point of having one.
        """
        self.mouse_mode = next_mode(self.mouse_mode, self.mouse_ring)
    def cycle_selecting(self, back: bool = False) -> None:
        """Step the selection level, and tell the viewer through the setting.

        The level is a *setting* (`mouse_selection_mode`), not panel state, so
        this goes out as a command rather than being written here: typing
        ``set mouse_selection_mode, chains`` and clicking the row have to end
        up in the same place, and the word drawn on this line is read back from
        the viewer. Right-click steps back, as the stride and average rows do.
        """
        from ..input.mouse_modes import SELECTION_LEVELS, normalize_selection_level

        current = normalize_selection_level(self.selecting)
        step = -1 if back else 1
        index = (SELECTION_LEVELS.index(current) + step) % len(SELECTION_LEVELS)
        wanted = SELECTION_LEVELS[index]
        if self._run_command is None:
            # No command sink (a bare panel in a test): still move, so the row
            # is not dead where the rest of the block works.
            self.selecting = wanted
            return
        self._run_command(f"set mouse_selection_mode, {wanted}")
    @property
    def panel_rect(self) -> Rect:
        """Where the panel currently sits."""
        return self._panel
    def _panel_sub_hit(self, x: float, y: float) -> Hit:
        """What the object list would do with a press at ``(x, y)``."""
        thumb = self.objects_bar()
        if thumb is not None and x >= self._panel.x + self._panel.w - self.OBJECT_BAR_W:
            if self._panel.y <= y <= self._panel.y + self._panel.h:
                return Hit("objects_bar")
        for index, rect in enumerate(self._row_rects):
            if not rect.contains(x, y):
                continue
            if (index < len(self._eye_rects)
                    and self._eye_rects[index].contains(x, y)):
                return Hit("eye", row=index)
            for key, brect in self._button_rects[index].items():
                if brect.contains(x, y):
                    return Hit("button", row=index, key=key)
            return Hit("name", row=index)
        return Hit("panel")
    def _block_sub_hit(self, x: float, y: float) -> Hit:
        """What the mouse block would do with a press at ``(x, y)``."""
        if self._mode_rect.contains(x, y):
            return Hit("mode")
        if self._selecting_rect.contains(x, y):
            return Hit("selecting")
        if self._timeline_track.contains(x, y):
            return Hit("timeline")
        if self._stride_rect.contains(x, y):
            return Hit("stride")
        if self._stride_groove.contains(x, y):
            return Hit("playback_slider", key="stride")
        if self._average_groove.contains(x, y):
            return Hit("playback_slider", key="average")
        if self._average_rect.contains(x, y):
            return Hit("average")
        for rect, command in self._movie_rects:
            if rect.contains(x, y):
                return Hit("movie", key=command)
        return Hit("block")
    def _set_playback_from(self, x: float) -> None:
        """Set whichever playback slider is being dragged from a cursor x."""
        which = self._dragging_playback
        if which == "stride":
            groove, ceiling, floor = self._stride_groove, self.STRIDE_MAX, 1
        elif which == "average":
            groove, ceiling, floor = self._average_groove, self.AVERAGE_MAX, 0
        else:
            return
        if groove.w <= 0.0:
            return
        fraction = (float(x) - groove.x) / groove.w
        fraction = min(max(fraction, 0.0), 1.0)
        value = int(round(fraction * ceiling))
        value = max(floor, value)
        if which == "stride":
            if value == self.stride:
                return
            self.stride = value
        else:
            if value == self.average:
                return
            self.average = value
        if self.on_playback_change is not None:
            try:
                self.on_playback_change(self.stride, self.average)
            except Exception:  # noqa: BLE001 - a listener is not worth the drag
                pass
    def _paint_panel(self, p) -> None:
        """Draw the object list: one row per molecule, group or selection.

        Without a ground of its own: that is the window's, or the column's.
        """
        # Clipped, because a scrolled list has a row straddling each edge and
        # half a row drawn outside the panel reads as a drawing bug.
        p.push_clip(self._panel.x, self._panel.y, self._panel.w, self._panel.h)
        try:
            self._paint_rows(p)
        finally:
            p.pop_clip()
        thumb = self.objects_bar()
        if thumb is not None:
            track_x = self._panel.x + self._panel.w - self.OBJECT_BAR_W
            parts.scroll_bar(p, Rect(track_x, self._panel.y, self.OBJECT_BAR_W,
                                     self._panel.h), thumb)

    def _paint_rows(self, p) -> None:
        """The rows themselves, as scrolled.

        Only the ones on screen. The clip stops an off-screen row from showing
        but not from being *emitted*: a hundred-and-forty-row list drew a
        hundred and forty rows' worth of quads on every repaint, which is most
        of what a scroll used to cost. A row that was laid out at an empty
        rectangle is a row that is not visible, and its rectangle already says
        so -- see `layout`. A row added since the last layout has no rectangle
        yet; the next frame draws it.
        """
        for index, (row, rect) in enumerate(zip(self.rows, self._row_rects)):
            if rect.w <= 0:
                continue
            hovered_row = (self._hover.kind in ("name", "eye", "button")
                           and self._hover.row == index)
            if hovered_row or row.is_header:
                boxes.row(p, rect.x + 2.0, rect.y, rect.w - 4.0, rect.h,
                          palette.ROW_HOVER_BG if hovered_row else palette.HEADER_BG)

            label = row.name
            if row.detail:
                label = f"{label} {row.detail}"
            colour = (
                palette.HEADER_FG if row.is_header
                else (palette.ENABLED_FG if row.enabled else palette.DISABLED_FG)
            )
            # The selection row gets an eye like everything else. It was the
            # one row without one, and `sele` is exactly the object a user most
            # often wants to show and hide -- `enable sele` / `disable sele` is
            # what the eye already emits, and PyMOL's own list shows it.
            if index < len(self._eye_rects):
                shown = bool(row.enabled or row.is_header)
                draw_eye(
                    p, self._eye_rects[index],
                    palette.ENABLED_FG if shown else palette.DISABLED_FG,
                    shown=shown,
                )
            text_x = rect.x + self.PAD + self.BUTTON_W + row.indent * 10
            text_w = max(self._name_width - row.indent * 10, 20.0)
            if row.is_group:
                parts.arrow(p, text_x - 3.0, rect.y, rect.h * 0.8, rect.h,
                            "down" if row.group_open else "right", colour)
                text_x += rect.h * 0.8
                text_w -= rect.h * 0.8
            if row.image is not None and not row.is_header:
                # A volume's MIP thumbnail: the strip sits
                # between the eye and the name, the way the reference's
                # data manager previews its volumes.
                thumb_h = rect.h - 3.0
                thumb_w = thumb_h * (48.0 / 14.0)
                p.image(text_x, rect.y + 1.5, thumb_w, thumb_h, row.image)
                text_x += thumb_w + 4.0
                text_w = max(text_w - thumb_w - 4.0, 40.0)
            p.text(
                text_x, rect.y,
                text_w, rect.h,
                ALIGN_VCENTER | ALIGN_LEFT, style.fit_text(p, label, text_w), colour,
            )

            for key, brect in self._button_rects[index].items():
                self._paint_button(
                    p, key, brect,
                    hovered=(self._hover.kind == "button"
                             and self._hover.row == index
                             and self._hover.key == key),
                    enabled=row.enabled or row.is_header,
                )
    def _paint_block(self, p) -> None:
        """Draw the mouse-mode reference, the state, and the transport."""
        rect = self._block
        gutter = self.block_gutter()     # between a right-aligned label and its values
        label_w, cell_w, _inner_w = self.block_columns()
        title_w = max(label_w + cell_w, self._text_w(tr("Mouse Mode")) + gutter)
        left = rect.x + self.PAD
        line = rect.y + self.PAD

        def draw(x, y, text, colour, width=None, right=False):
            box_w = width or cell_w
            if right:
                # Shrink from the right so the text ends a gutter short of the
                # column beside it; right-aligning into the full width puts the
                # last glyph hard against the first value ("ButtonsL").
                box_w -= gutter
            p.text(
                x, y, box_w, self.BLOCK_ROW_H,
                ALIGN_VCENTER | (ALIGN_RIGHT if right else ALIGN_LEFT),
                text, colour,
            )

        draw(left, line, tr("Mouse Mode"), palette.BLOCK_LINK_FG, title_w, right=True)
        draw(left + title_w, line,
             tr(MODE_NAMES.get(self.mouse_mode, self.mouse_mode)), palette.BLOCK_LINK_FG,
             rect.w)
        line += self.BLOCK_ROW_H

        draw(left, line, tr("Buttons"), palette.BLOCK_HEAD_FG, label_w, right=True)
        for index, (_key, heading) in enumerate(BUTTON_COLUMNS):
            draw(left + label_w + index * cell_w, line, tr(heading),
                 palette.BLOCK_HEAD_FG)
        line += self.BLOCK_ROW_H

        for label, cells in rows_for(self.mouse_mode):
            draw(left, line, tr(label), palette.BLOCK_HEAD_FG, label_w, right=True)
            for index, cell in enumerate(cells):
                if cell:
                    draw(left + label_w + index * cell_w, line, tr(cell),
                         palette.BLOCK_FG)
            line += self.BLOCK_ROW_H

        draw(left, line, tr("Selecting"), palette.BLOCK_LINK_FG, label_w, right=True)
        draw(left + label_w, line, tr(self.selecting), palette.BLOCK_FG, rect.w)
        line += self.BLOCK_ROW_H
        current, total = self.state
        draw(left, line, tr("State"), palette.BLOCK_HEAD_FG, label_w, right=True)
        draw(left + label_w, line, f"{current} / {total}", palette.BLOCK_FG, cell_w * 3)
        line += self.BLOCK_ROW_H

        # Stride and averaging: PyMOL has neither, and a long or noisy
        # trajectory needs both -- one to watch it end to end without waiting,
        # the other to see the motion rather than the jitter.
        draw(left, line, tr("Stride"), palette.BLOCK_HEAD_FG, label_w, right=True)
        draw(left + label_w, line, f"x{self.stride}", palette.BLOCK_FG, cell_w)
        draw(left + label_w + cell_w, line, tr("Avg"), palette.BLOCK_HEAD_FG, cell_w)
        draw(left + label_w + cell_w * 2, line,
             tr("off") if self.average <= 1 else str(self.average),
             palette.BLOCK_FG, cell_w * 2)

        for groove, value, ceiling, held in (
            (self._stride_groove, self.stride, self.STRIDE_MAX, "stride"),
            (self._average_groove, self.average, self.AVERAGE_MAX, "average"),
        ):
            if groove.w <= 0.0:
                continue
            parts.slider(p, groove.x, groove.y, groove.w, groove.h,
                         float(value) / float(ceiling),
                         held=self._dragging_playback == held)

        if not self.movie_panel_visible:
            return

        track, thumb = self._timeline_track, self._timeline_thumb
        boxes.fill(p, track.x, track.y, track.w, track.h, palette.SLIDER_TRACK,
                   "grab_rounding")
        boxes.fill(p, thumb.x, thumb.y, thumb.w, thumb.h, palette.SLIDER_FILL,
                   "grab_rounding")

        with code_face(p):              # it has all the glyphs of the transport
            for button_rect, command in self._movie_rects:
                parts.button(
                    p, button_rect.x, button_rect.y, button_rect.w, button_rect.h,
                    _glyph_of(command),
                    hovered=self._hover.kind == "movie" and self._hover.key == command,
                )
    def _paint_button(self, p, key, rect, hovered, enabled=True) -> None:
        """Draw one A/S/H/L/C box.

        A switched-off object keeps its boxes -- they are how it gets switched
        back on -- but they are drawn dim, so the row says at a glance which
        state it is in rather than only in the colour of its name.

        The five of a row stand side by side like one box cut in five: only
        its outer corners are round.
        """
        first, last = OBJECT_MENUS[0][0], OBJECT_MENUS[-1][0]
        corners = {first: boxes.LEFT, last: boxes.RIGHT}.get(key, 0)
        x, y, w, h = rect.x, rect.y + 1.0, rect.w - 1.0, rect.h - 2.0
        parts.button(p, x, y, w, h, hovered=hovered, enabled=enabled, corners=corners)
        ink = palette.BUTTON_FG if enabled else palette.BUTTON_OFF_FG
        if key != "C":
            p.text(x, y, w, h, ALIGN_CENTER, key, ink)
            return
        # The colour menu says so with a strip of the rainbow under its letter.
        stops = [_grey_of(stop) if not enabled else stop for stop in COLOR_BUTTON_STOPS]
        p.text(x, y - 1.0, w, h, ALIGN_CENTER, key, ink)
        p.gradient_rect(x + 3.0, y + h - 3.5, w - 6.0, 2.0, stops)
    def _block_cell_tooltip(self, x: float, y: float) -> str | None:
        """Spell out the mouse-binding cell under the cursor."""
        block = self._block
        if not block.contains(x, y):
            return None
        line_h = self.BLOCK_ROW_H
        label_w, cell_w, _inner_w = self.block_columns()
        row = int((y - (block.y + self.PAD)) // line_h)
        rows = rows_for(self.mouse_mode)
        # Row 0 is the title, row 1 the L/M/R/Wheel header; bindings follow.
        if row < 2 or row - 2 >= len(rows):
            return tr("the mouse bindings of the current mode, per button and key")
        label, cells = rows[row - 2]
        column = int((x - (block.x + self.PAD + label_w)) // cell_w)
        buttons = (tr("left"), tr("middle"), tr("right"), tr("wheel"))
        if 0 <= column < len(cells):
            word = str(cells[column])
            meaning = tr(self.MODE_ACTION_WORDS.get(word, word))
            key = label.strip().rstrip(":")
            if key in ("& Keys",):
                return tr("{button}: {meaning}").format(button=buttons[column], meaning=meaning)
            return tr("{key} + {button}: {meaning}").format(
                key=tr(key), button=buttons[column], meaning=meaning)
        return tr("bindings while holding {key}").format(key=tr(label.strip()))
    def layout_wizard(self, width: int, height: int) -> None:
        """Place the wizard panel directly under the object list.

        Where PyMOL puts it: the wizard is a *block* in the internal GUI
        column, below the object list and above the mouse-mode block, so the
        thing you are being asked to do sits next to the objects you would do
        it to.
        """
        self._wizard_row_rects = []
        if not self.wizard_rows:
            self._wizard_rect = Rect(0, 0, 0, 0)
            return
        column = self.effective_column_width() or max(self._panel.w, 160.0)
        top = self._panel.y + self._panel.h + self.PAD
        panel_h = self.PAD + self.ROW_H * len(self.wizard_rows) + self.PAD
        x = width - column if self.docked else self._panel.x
        self._wizard_rect = Rect(x, top, column, panel_h)

        y = top + self.PAD
        for row in self.wizard_rows:
            self._wizard_row_rects.append((Rect(x, y, column, self.ROW_H), row))
            y += self.ROW_H
    def _paint_wizard(self, p) -> None:
        """Draw the wizard panel, PyMOL's three row kinds and nothing else.

        A banner, pop-ups that carry their current value in the label, and
        buttons. PyMOL draws a pop-up and a button the same way and tells them
        apart by what happens on the click; here a pop-up keeps the menu
        marker, because a row that opens a menu and a row that acts are worth
        distinguishing before the click rather than after it.
        """
        if not (self.visible and self.wizard_rows):
            return
        rect = self._wizard_rect
        if self.docked:
            p.fill_rect(rect.x, rect.y, rect.w, rect.h, palette.PANEL_BG)
        else:
            boxes.fill(p, rect.x, rect.y, rect.w, rect.h, palette.PANEL_BG,
                       "window_rounding")
            boxes.outline(p, rect.x, rect.y, rect.w, rect.h, palette.WINDOW_BORDER,
                          "window_rounding")

        for row_rect, row in self._wizard_row_rects:
            hovered = (
                self._hover.kind == "wizard"
                and 0 <= self._hover.row < len(self._wizard_row_rects)
                and self._wizard_row_rects[self._hover.row][1] is row
            )
            if row.kind == "title":
                boxes.row(p, row_rect.x + 2.0, row_rect.y, row_rect.w - 4.0, row_rect.h,
                          palette.HEADER_BG)
                colour = palette.HEADER_FG
            else:
                if hovered:
                    boxes.row(p, row_rect.x + 2.0, row_rect.y,
                              row_rect.w - 4.0, row_rect.h, palette.MENU_SEL_BG)
                colour = palette.MENU_FG
            p.text(
                row_rect.x + self.PAD, row_rect.y,
                row_rect.w - 2 * self.PAD, row_rect.h,
                ALIGN_VCENTER | ALIGN_LEFT, row.label, colour,
            )
            if row.kind == "menu":
                parts.arrow(p, row_rect.x + row_rect.w - row_rect.h - 2.0, row_rect.y,
                            row_rect.h, row_rect.h, "down", colour)
    def dismiss_overlays(self, x: float, y: float) -> bool:
        """Close the info panel, and any closable window, that ``(x, y)`` misses.

        What a reader expects of anything that covers the view: clicking away
        puts it down. The panel and the Settings window both had to be closed
        by the command that opened them, which means leaving the thing being
        read in order to dismiss it.

        Menus are **not** included: they close through their own path, which
        also has to handle a click landing on a parent menu rather than outside
        the whole stack.

        Parameters
        ----------
        x, y : float
            Where the press landed.

        Returns
        -------
        bool
            Whether anything was closed -- so the caller can consume the press
            rather than also rotating the molecule.
        """
        closed = False
        if self.info_visible and not self.info_pinned and not self.info_contains(x, y):
            self.hide_info()
            closed = True
        for win in list(self.windows):
            if not (win.visible and win.transient) or self._window_suppressed(win):
                continue
            if not self.window_frame(win).contains(x, y):
                win.visible = False
                closed = True
        if closed:
            self.persist_windows()
        return closed
