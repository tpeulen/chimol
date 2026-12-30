"""InternalGui: the sequence methods (a mixin; see gui.py)."""
from __future__ import annotations

from chimol.i18n import tr

from ._common import (  # noqa: F401
    ALIGN_CENTER,
    ALIGN_LEFT,
    ALIGN_VCENTER,
    Rect,
    Sequence,
    SequenceRow,
    _residue_color,
    char_width,
    code_face,
)
from .. import palette, parts
from ._surface import Base


class SequenceMixin(Base):
    def set_sequences(self, rows: Sequence[SequenceRow]) -> None:
        """Replace the sequences the strip shows."""
        self.sequences = list(rows)
    def sequence_height(self) -> float:
        """Height the strip takes from the top of the scene.

        Zero when there is nothing to show. PyMOL's ``seq_view_overlay`` is off
        by default, meaning the sequence gets a band of its own rather than
        covering the molecule -- so this is height the scene does not get, and
        the renderer has to know it.
        """
        if not (self.sequence_visible and self.sequences):
            return 0.0
        # Bounded: the strip is reference material, and an integrative model
        # with a row per chain took the whole viewport and left no molecule.
        # A third of the height at most, whatever the host hands over.
        rows = min(len(self.sequences), self.max_sequence_rows())
        if len(self.sequences) > rows:
            rows += 1                      # the "and N more" line
        return self.SEQ_ROW_H * (rows + 1) + self.SEQ_BAR_H + 2 * self.PAD
    def max_sequence_rows(self) -> int:
        """How many rows the strip may draw at the current height."""
        room = max(float(self._height) * self.SEQ_MAX_FRACTION, self.SEQ_ROW_H)
        return max(int((room - self.SEQ_BAR_H - 2 * self.PAD) // self.SEQ_ROW_H) - 1, 1)
    def layout_sequence(self, width: int, height: int) -> None:
        """Place the strip across the top of the scene, left of the column."""
        strip_h = self.sequence_height()
        scene_w = width - self.effective_column_width()
        # Under the menu bar, not over it.
        self._seq_strip = Rect(
            0.0, self.menubar_height() + self.toolbar_height(),
            max(scene_w, 1.0), strip_h,
        )
        self._seq_rows = []
        if not strip_h:
            return

        char_w = char_width(self.FONT_PT)
        name_w = max(
            [len(row.name) for row in self.sequences] + [4]
        ) * char_w + self.PAD
        self._seq_origin = self.PAD + name_w
        # From the strip's own top, not from the window's: the strip moved down
        # when the toolbar arrived, and rows placed from an absolute origin
        # stayed where they were -- drawn over the toolbar while the strip's
        # background sat correctly below it.
        y = self._seq_strip.y + self.PAD + self.SEQ_ROW_H
        for _row in self.sequences[: self.max_sequence_rows()]:
            self._seq_rows.append(
                Rect(self._seq_origin, y, self._seq_strip.w - self._seq_origin,
                     self.SEQ_ROW_H)
            )
            y += self.SEQ_ROW_H
        if len(self.sequences) > len(self._seq_rows):
            # Leave the "and N more" line its own row, or the scrollbar is
            # drawn straight over it.
            y += self.SEQ_ROW_H

        # The scrollbar, under the rows. Without it a long sequence simply ends
        # at the edge of the window with nothing to say there is more of it.
        track_w = self._seq_strip.w - self._seq_origin - self.PAD
        self._seq_track = Rect(self._seq_origin, y + 2, max(track_w, 1.0), self.SEQ_BAR_H)
        longest = max((len(row.codes) for row in self.sequences), default=0)
        visible = self.visible_columns()
        if longest > visible > 0:
            # The thumb's *width* is the visible fraction, and its *travel* is
            # what is left of the track -- the two are not the same number and
            # `_scroll_to` reads them back exactly this way. Placing it at
            # `scroll / longest` instead put the thumb short of the pointer by
            # a factor that grew across the track, which is the stutter.
            width = max(track_w * visible / float(longest), 12.0)
            steps = max(longest - visible, 1)
            offset = (track_w - width) * min(self._seq_scroll / float(steps), 1.0)
            self._seq_thumb = Rect(
                self._seq_track.x + max(offset, 0.0), self._seq_track.y,
                width, self.SEQ_BAR_H,
            )
        else:
            self._seq_thumb = Rect(self._seq_track.x, self._seq_track.y,
                                   self._seq_track.w, self.SEQ_BAR_H)
    def sequence_strip_contains(self, x: float, y: float) -> bool:
        """Whether ``(x, y)`` is over the sequence strip."""
        return bool(self.sequence_visible and self._seq_strip.contains(x, y))
    def _emit_select(self, row, columns, additive: bool) -> None:
        """Report a strip selection in the *object's* terms.

        A row is one chain, so its columns are a slice of the object's residues
        -- ``row.residue_indices`` is the map, and without it a click on chain
        B's third residue would select the object's third, which is chain A's.
        The row is identified by ``object_id`` rather than by its label for the
        same reason: the label now carries the chain (`1f5n/A`), and two
        objects may share a name where they cannot share an id.
        """
        if self.on_select is None:
            return
        mapping = getattr(row, "residue_indices", None)
        if mapping:
            # Negative entries are the chain-id markers: columns that name no
            # residue. Clicking one must select nothing, not residue -1.
            indices = [
                int(mapping[c]) for c in columns
                if 0 <= int(c) < len(mapping) and int(mapping[c]) >= 0
            ]
        else:
            indices = [int(c) for c in columns]
        self.on_select(row.object_id or row.name, indices, additive)
    def clear_selection(self) -> None:
        """Drop every selected residue and tell whoever is listening.

        Clicking empty space clears the selection, as it does in PyMOL: a
        selection you cannot see the edges of is one you cannot get rid of.
        """
        changed = any(row.selected for row in self.sequences)
        for row in self.sequences:
            row.selected = set()
        if changed and self.on_select is not None:
            for row in self.sequences:
                try:
                    self._emit_select(row, [], False)
                except Exception:
                    pass
    def visible_columns(self) -> int:
        """How many residues fit across the strip."""
        char_w = char_width(self.FONT_PT)
        return max(int((self._seq_strip.w - self._seq_origin - self.PAD) / char_w), 1)
    def max_scroll(self) -> int:
        """Return the furthest the sequence can be scrolled."""
        longest = max((len(row.codes) for row in self.sequences), default=0)
        return max(longest - self.visible_columns(), 0)
    def scroll_sequence(self, columns: int) -> bool:
        """Scroll by *columns*; returns whether anything moved."""
        before = self._seq_scroll
        self._seq_scroll = min(max(self._seq_scroll + int(columns), 0), self.max_scroll())
        if self._seq_scroll != before:
            self.layout_sequence(self._width, self._height)
        return self._seq_scroll != before
    def sequence_index_at(self, x: float, y: float) -> tuple[int, int] | None:
        """Return ``(row, residue index)`` under the cursor, or ``None``."""
        char_w = char_width(self.FONT_PT)
        for index, rect in enumerate(self._seq_rows):
            if not rect.contains(x, y):
                continue
            column = int((x - rect.x) / char_w) + self._seq_scroll
            row = self.sequences[index]
            if 0 <= column < len(row.codes):
                return index, column
            return None
        return None
    def _seek_to(self, x: float) -> None:
        """Jump the movie to the frame under the cursor."""
        track = self._timeline_track
        if track.w <= 0:
            return
        _current, total = self.state
        span = max(int(total), 1)
        fraction = min(max((x - track.x) / track.w, 0.0), 1.0)
        frame = int(round(fraction * (span - 1))) + 1
        if frame != self.state[0]:
            self.state = (frame, span)
            self.layout_block(self._width, self._height)
            if self.on_frame_change is not None:
                try:
                    self.on_frame_change(frame)
                except Exception:
                    pass
    def _scroll_to(self, x: float) -> None:
        """Put the thumb under the cursor and scroll to match.

        The thumb's **left edge** travels ``track.w - thumb.w``, not the whole
        track: the thumb has width and its right edge has to stop at the end of
        the track. Reading the cursor against the full width instead is what
        made dragging the strip feel like it stuttered -- the layout placed the
        thumb at ``scroll / longest`` of the track while the drag computed
        ``fraction * max_scroll``, so the two disagreed by a factor of
        ``1 - visible / longest``. The thumb crept along behind the pointer,
        and because the scroll is a whole number of residues it did so in
        visible jerks: the pointer moved smoothly, the thumb moved in steps,
        and the gap between them grew across the track.

        ``_thumb_grab`` is where in the thumb the drag started, so the thumb
        keeps that point under the cursor rather than jumping its edge there.
        """
        track = self._seq_track
        span = self.max_scroll()
        travel = track.w - self._seq_thumb.w
        if track.w <= 0 or span <= 0:
            return
        if travel <= 0:
            target = 0
        else:
            fraction = (x - self._thumb_grab - track.x) / travel
            target = int(round(min(max(fraction, 0.0), 1.0) * span))
        if target != self._seq_scroll:
            self._seq_scroll = target
            self.layout_sequence(self._width, self._height)
    def _toggle_residue(self, row_index: int, column: int) -> None:
        """Flip one residue in and out of the selection.

        PyMOL's ``Seeker`` toggles on a click: a selected column is deselected,
        an unselected one selected. The whole selected set is emitted, because
        whoever mirrors the strip into the 3-D view replaces, not merges.
        """
        row = self.sequences[row_index]
        if column in row.selected:
            row.selected.discard(column)
        else:
            row.selected.add(column)
        if self.on_select is not None:
            try:
                self._emit_select(row, sorted(row.selected), False)
            except Exception:
                pass
    def _select_range(self, row_index: int, start: int, end: int, additive: bool) -> None:
        """Select the residues between *start* and *end* on one row."""
        row = self.sequences[row_index]
        lo, hi = (start, end) if start <= end else (end, start)
        chosen = set(range(lo, hi + 1))
        row.selected = (row.selected | chosen) if additive else chosen
        if self.on_select is not None:
            try:
                self._emit_select(row, sorted(row.selected), additive)
            except Exception:
                pass
    def _paint_sequence(self, p) -> None:
        """Draw the sequence strip: numbers, names, residues, selection.

        One-letter codes with a number every fifth column, which is PyMOL's
        default (``seq_view_format 0``, ``seq_view_label_mode 2``,
        ``seq_view_label_spacing 5``).
        """
        if not (self.sequence_visible and self.sequences):
            return
        strip = self._seq_strip
        p.fill_rect(strip.x, strip.y, strip.w, strip.h, palette.SEQ_BG)
        # The letters stand in columns, one under the other: the face they are set in has
        # letters of one width, whatever the interface is set in.
        with code_face(p):
            self._paint_sequence_text(p, strip)
        parts.scroll_bar(p, self._seq_track, self._seq_thumb)
    def _paint_sequence_text(self, p, strip) -> None:
        """The numbers, the names and the letters of the strip."""
        char_w = char_width(self.FONT_PT)
        visible = max(int((strip.w - self._seq_origin) / char_w), 1)

        # The number line, above the rows it labels.
        first = self.sequences[0] if self.sequences else None
        if first is not None:
            for column in range(self._seq_scroll, min(self._seq_scroll + visible,
                                                      len(first.codes))):
                if column % self.LABEL_SPACING:
                    continue
                number = (
                    first.numbers[column] if column < len(first.numbers) else column + 1
                )
                p.text(
                    self._seq_origin + (column - self._seq_scroll) * char_w,
                    strip.y + self.PAD, char_w * 6, self.SEQ_ROW_H,
                    ALIGN_VCENTER | ALIGN_LEFT, str(number), palette.SEQ_NUMBER_FG,
                )

        # A row is one object with all its chains, and the host hands over every
        # row: what is missing below the strip are objects.
        hidden = len(self.sequences) - len(self._seq_rows)
        if hidden > 0 and self._seq_rows:
            last = self._seq_rows[-1]
            more = tr("… and 1 more object") if hidden == 1 else tr(
                "… and {hidden} more objects").format(hidden=hidden)
            p.text(
                self.PAD, last.y + self.SEQ_ROW_H, self._seq_origin + strip.w,
                self.SEQ_ROW_H, ALIGN_VCENTER | ALIGN_LEFT,
                more, palette.SEQ_NUMBER_FG,
            )

        ground = palette.SEQ_BG
        for index, row in enumerate(self.sequences[: len(self._seq_rows)]):
            rect = self._seq_rows[index]
            p.text(
                self.PAD, rect.y, self._seq_origin - self.PAD, rect.h,
                ALIGN_VCENTER | ALIGN_LEFT, row.name, palette.SEQ_NAME_FG,
            )
            for column in range(self._seq_scroll,
                                min(self._seq_scroll + visible, len(row.codes))):
                x = self._seq_origin + (column - self._seq_scroll) * char_w
                if column in row.selected:
                    p.fill_rect(x, rect.y, char_w, rect.h, palette.SEQ_SELECTED_BG)
                    colour = palette.SEQ_SELECTED_FG
                else:
                    colour = palette.readable(_residue_color(row, column), ground)
                p.text(x, rect.y, char_w, rect.h,
                       ALIGN_CENTER, row.codes[column], colour)
