"""InternalGui: the paint methods (a mixin; see gui.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    ALIGN_LEFT,
    ALIGN_RIGHT,
    ALIGN_VCENTER,
    Rect,
    _wrap_lines,
    char_width,
    code_face,
    emtk,
    logger,
    text_width,
)
from emtk import boxes, redraw, style
from emtk.i18n import generation as i18n_generation

from .. import palette, parts
from ..theme import look_key

from ._surface import Base
from .layers import OVER_LAYERS, UNDER_LAYERS


class PaintMixin(Base):
    def invalidate_chrome(self) -> None:
        """Say the chrome's *contents* changed, where its geometry did not.

        The renderer reuses the previous frame's chrome vertices unless the
        fingerprint moved; this is the half of the contract a live panel
        body owns. Cheap on purpose -- a counter -- so a drag can call it
        per tick.
        """
        self.chrome_revision += 1
    def chrome_fingerprint(self) -> tuple:
        """Everything the chrome draws from, as one comparable value.

        The chrome is immediate mode: :meth:`paint` rebuilds ~2,800 quads from
        scratch every frame, and on a large model that is most of the frame
        while the *molecule* is about a millisecond. But the chrome changes on
        hover, focus and state -- not on camera motion, which is exactly when
        frames matter. So the caller compares this against the previous frame's
        and reuses the vertices when it has not moved.

        The design rule here is **conservative**: it is always safe to include
        something that changes too often (it merely rebuilds), and never safe to
        omit something that changes the picture (it draws a stale one). Where a
        value is expensive to hash -- a sequence row's per-residue colours, of
        which there are 234,184 on the nuclear pore -- the cheap signature
        already computed for it upstream is used rather than the colours.

        Two members deliberately force a rebuild every frame while they are on:
        the progress overlay animates and counts elapsed seconds, and the
        frame-rate readout is a number that changes by construction. Both are
        transient, and both are wrong to freeze.

        Returns
        -------
        tuple
            Comparable with ``==``. Never raises: a member that cannot be read
            contributes ``None``, which is a value like any other.
        """
        def rows_key(rows):
            return tuple(
                (
                    getattr(r, "name", None), getattr(r, "enabled", None),
                    getattr(r, "is_header", None), getattr(r, "is_group", None),
                    getattr(r, "group_open", None), getattr(r, "detail", None),
                    getattr(r, "indent", None), getattr(r, "object_id", None),
                )
                for r in (rows or ())
            )

        def menus_key():
            return tuple(
                (
                    getattr(m, "title", None), getattr(m, "scroll", None),
                    getattr(m, "owner", None), getattr(m, "hover", None),
                    len(getattr(m, "entries", ()) or ()),
                )
                for m in (getattr(self, "_menus", None) or ())
            )

        def selection_key(row):
            """A token for one row's selected residues.

            The selection is highlighted in the strip, so it has to be seen --
            and it is mutated **in place** in three different places, so
            watching the set object's identity is not enough either.

            Hashing it is exact and costs O(n), which is fine for what a
            selection normally is (a click, a dragged range) and not fine for
            "select everything" on a 234,184-residue model. So a large
            selection returns a value that is never equal to itself, which
            makes the frame rebuild -- the behaviour there was before any of
            this, and therefore never worse.
            """
            selected = getattr(row, "selected", None)
            if not selected:
                return 0
            count = len(selected)
            if count > self.SELECTION_HASH_MAX:
                return object()
            try:
                return (count, hash(frozenset(selected)))
            except TypeError:
                return object()

        def sequences_key():
            # `_colors_from` is the signature `refresh_gui_state` already
            # computes; hashing the colours again here would cost more than the
            # paint this is trying to avoid.
            return tuple(
                (
                    getattr(r, "object_id", None), getattr(r, "label", None),
                    getattr(r, "name", None), getattr(r, "chain", None),
                    len(getattr(r, "codes", "") or ""),
                    len(getattr(r, "text", "") or ""),
                    getattr(r, "_colors_from", None),
                    getattr(r, "offset", None),
                    selection_key(r),
                )
                for r in (getattr(self, "sequences", None) or ())
            )

        def cmd_log_key():
            line = getattr(self, "command_line", None)
            log = getattr(line, "visible_log", None)
            if not callable(log):
                return None
            try:
                return tuple(
                    (getattr(e, "kind", None), getattr(e, "text", None))
                    for e in (log() or ())
                )
            except Exception:  # noqa: BLE001
                return object()

        field = self.focused_field
        progress = self.progress
        try:
            return (
                self._width, self._height, self.ui_scale, self.docked, self.visible,
                # The language: every label is looked up as it is drawn, so a
                # switch must repaint chrome that nothing else has touched.
                i18n_generation(),
                # The theme and the faces: a colour is looked up as it is
                # drawn, so another theme must repaint everything.
                look_key(),
                # Live panel bodies: bumped by `invalidate_chrome`, read here,
                # so a dragged thumb repaints with the frame it belongs to.
                self.chrome_revision,
                self.sequence_visible, self.status_visible, self.status_text,
                # Set from the display config on every frame by the renderer,
                # so they belong here even though nothing else changes them.
                getattr(self, "menubar_visible", None),
                getattr(self, "toolbar_visible", None),
                getattr(self, "window_snap", None),
                getattr(getattr(self, "command_line", None), "visible", None),
                getattr(getattr(self, "command_line", None), "text", None),
                getattr(getattr(self, "command_line", None), "cursor", None),
                getattr(getattr(self, "command_line", None), "focused", None),
                # The feedback log above the prompt. Every command appends to
                # it, so it is the part of the chrome that changes most often
                # and it is drawn as text -- which is how "select everything"
                # was found redrawing nine quads with nothing else moving. It
                # is a handful of lines, so reading it costs nothing.
                cmd_log_key(),
                self.selecting, self.state, self.mouse_mode, self.mouse_ring,
                self._name_width, self.debug_overlays,
                self.stride, self.average, self._dragging_playback,
                # Changes every frame while it is shown, and should.
                self.fps if self.debug_overlays else None,
                # Republished a few times a second by the renderer, so this
                # rebuilds the chrome at that rate and no faster.
                self.nerd, self.nerd_lines, self.nerd_graphs,
                # Where the block sits, read the same way the paint reads it
                # (a live drag, else the persisted ``nerd.position``): the
                # position is not derivable from anything else in this tuple,
                # and without it a drag changed state and put not one pixel on
                # screen -- the `_seq_scroll` lesson again.
                self.nerd_position(),
                self.info_visible, self.info_pinned, self.info_text,
                self._info_scroll,
                len(getattr(self, "_info_items", ()) or ()),
                tuple(sorted((self.info_colors or {}).items())),
                self._hover, self._tooltip,
                # The tour's bubble and ring. Cheap to read, and stale chrome
                # here means a ring left around a control the tour has moved on
                # from -- pointing confidently at the wrong thing.
                (getattr(self.tour, "name", None),
                 getattr(self.tour, "index", None)) if self.tour else None,
                # Where the sequence strip is scrolled to. Absent, the strip
                # was drawn from a cached frame that did not know it had
                # moved: scrolling changed `_seq_scroll`, laid the rows out
                # again, and put not one pixel on screen. It appeared to move
                # only when something *else* in this tuple changed -- a hover
                # crossing a row, the status line -- so the strip advanced in
                # bursts while the pointer moved smoothly. That is the
                # "stuttering", and it is a repaint that never happened rather
                # than a slow one.
                self._seq_scroll,
                rows_key(self.rows), rows_key(getattr(self, "wizard_rows", None)),
                tuple(getattr(self, "wizard_prompt", None) or ()),
                sequences_key(),
                # The windows are *not* here, and that is the point: their own
                # state belongs to their own blocks (see `paint_blocks`), so a
                # scroll in one panel costs that panel rather than the menu
                # bar, the sequence strip and every other window with it.
                #
                # This used to take a `with_windows` flag, defaulting to True,
                # to include them anyway. Nothing in the product ever passed
                # it: `paint_blocks` asks for the furniture alone, and the flag
                # survived only because tests reached for it -- so the default
                # was the expensive shape the split exists to avoid, waiting
                # for the next caller to pick it up by writing the obvious
                # thing.
                menus_key(),
                id(field), getattr(field, "text", None),
                getattr(field, "cursor", None),
                # Animates, and counts seconds.
                (progress.active, progress.title, progress.message,
                 progress.fraction, progress.cancellable, progress.cancelled,
                 progress.status_text() if progress.active else None),
                tuple(sorted(self.toolbar_checked.items()))
                if isinstance(getattr(self, "toolbar_checked", None), dict) else None,
            )
        except Exception:  # noqa: BLE001 - a fingerprint must never break a frame
            # Unique every call, so an unreadable member degrades to "always
            # rebuild" rather than to "never rebuild".
            return (object(),)
    def paint_blocks(self, make_painter):
        """The chrome as separately cacheable blocks, in draw order.

        One buffer built from scratch whenever *anything* changes is what made
        scrolling cost a full chrome repaint: measured, 11 ms of a 14 ms frame
        with a labelling network open, of which ten were the *windows* -- every
        window, because one of them had scrolled. The fingerprint is
        whole-chrome, so it cannot tell "the object list scrolled" from "the
        menu bar changed".

        So the paint is split where the invalidation naturally splits: the
        furniture drawn under the windows, each window on its own, and the
        furniture drawn over them. Each block carries a key; a caller keeps the
        vertices it built last time and re-emits only the blocks whose key
        moved. A scroll then costs one window.

        Parameters
        ----------
        make_painter : callable
            ``() -> Painter`` -- a fresh painter per block, since a block's
            vertices are its own.

        Returns
        -------
        list of tuple
            ``(key, paint)`` in draw order, where *paint* takes a painter.
        """
        base = self.chrome_fingerprint()
        blocks = [
            (("under", base), lambda p: self.paint(p, windows=(), over=False)),
        ]
        if self.draw_windows:
            for win in self.windows:
                if not getattr(win, "visible", True):
                    continue
                if self._window_suppressed(win):
                    continue
                blocks.append((
                    (
                        "window", win.key, win.x, win.y, win.w, win.h,
                        win.collapsed, win.title, win.body_revision,
                        i18n_generation(), look_key(), self._window_control_hover(win),
                        # What the body is about to draw. A body that says
                        # (`GuiWindow.body_key`) is keyed on exactly that and
                        # repaints when it moves. A body that does not say
                        # falls back to `base` -- everything the chrome draws
                        # from -- which is what this block compared before it
                        # was split out of the whole-chrome fingerprint, and
                        # is still cached through the frames that matter
                        # (camera motion moves the scene, not the chrome).
                        #
                        # Falling back to `base` rather than to nothing is the
                        # point: the ingredients a live panel draws are
                        # already in the fingerprint -- the Mouse block's
                        # `state`, `stride`, `mouse_mode` have always been
                        # there -- and splitting windows into their own blocks
                        # is what stopped them from being consulted. That is
                        # the whole of the "the slider does not work" bug: the
                        # panel was drawn from a cached frame that predated
                        # every press.
                        redraw.content_key(win) if win.body_key is not None
                        else base,
                        win is (self.windows[-1] if self.windows else None),
                    ),
                    (lambda w: lambda p: self._paint_windows(p, only=(w,)))(win),
                ))
        blocks.append((("over", base), lambda p: self.paint_over(p)))
        return blocks

    def paint_over(self, p) -> None:
        """The chrome drawn *above* the windows, bottom to top."""
        self._paint_layers(p, OVER_LAYERS)

    def paint_under(self, p) -> None:
        """Everything drawn *below* the floating windows, bottom to top."""
        if self._baseline is None:
            # The first frame is the baseline: by here the panel has been
            # synced with the viewer once, so this is a state it really held.
            self._baseline = self.capture_baseline()
        self._paint_layers(p, UNDER_LAYERS)

    def _reduced_chrome(self) -> bool:
        """Whether only the `reduced` layers are live.

        The panel is hidden and no menu is open, so the chrome is down to what
        must survive it: the prompt and the info panel. PyMOL's
        ``internal_prompt`` and ``internal_gui`` are separate settings, and
        hiding the object list to see the molecule is not a reason to lose the
        only way of typing at it -- which in a browser is the only way.

        The gate belongs to the *stack*, not to painting: a layer that is not
        drawn must not be clicked or take a wheel notch either. Applied only to
        the paint walk, the sequence strip could be clicked while it was not on
        screen -- which is the same class of fault as the orders themselves
        drifting.
        """
        return not self.visible and not self._menus

    def _paint_layers(self, p, layers) -> None:
        """Draw *layers* in order. Each one decides whether it shows."""
        reduced = self._reduced_chrome()
        for layer in layers:
            if reduced and not layer.reduced:
                continue
            getattr(self, layer.paint)(p)

    def paint(self, p, windows=None, over: bool = True) -> None:
        """Draw the panel and any open menu.

        Three parts, in the order they are stacked: what is drawn under the
        floating windows, the windows themselves, and what is drawn over them.
        The order *within* each part is :data:`~chimol.ui.gui.layers.
        CHROME_LAYERS`, which is also the order the pointer tests walk, so the
        thing you can see on top is the thing that takes the click.

        Parameters
        ----------
        p : emtk.painter.Painter
            The surface to draw on. Six operations, each carrying its own
            colour -- see :mod:`emtk.painter`.
        windows : sequence, optional
            Draw only these windows. ``None`` draws them all.
        over : bool, optional
            Draw the over-window half. ``False`` is for a caller assembling the
            parts itself.
        """
        self.paint_under(p)
        self._paint_windows(p, only=windows)
        if over:
            self.paint_over(p)

    # -- the layers that were inline statements ---------------------------- #
    #
    # Each is a layer of `CHROME_LAYERS` and so has to be a method, and each
    # guards itself: which of them show was the fourth copy of the draw order.

    def _paint_all_windows(self, p) -> None:
        """The windows layer. `paint` passes a subset; the stack does not."""
        self._paint_windows(p, only=None)

    def _paint_docked_panel(self, p) -> None:
        """The object list *in the column*.

        A wrapper, because `_paint_panel` draws the rows wherever it is asked
        to and the objects **window** asks it too: putting "only when docked"
        inside it blanked the floating object list, which is the one everybody
        uses.
        """
        if self.docked and self.visible and self.rows:
            self._paint_panel(p)

    def _paint_docked_block(self, p) -> None:
        """The mouse-mode block in the column -- windowed, its window draws it."""
        if self.docked and self.visible:
            self._paint_block(p)

    def _paint_column(self, p) -> None:
        if not (self.visible and self.docked):
            return
        column = self.effective_column_width()
        p.fill_rect(
            self._width - column, 0.0, column, float(self._height), palette.PANEL_BG,
        )

    def _paint_splitter(self, p) -> None:
        if not (self.visible and self.docked):
            return
        p.fill_rect(
            self._splitter.x + self.SPLITTER_W / 2 - 1, 0.0,
            2.0, self._height, palette.SPLITTER_FG,
        )

    def _paint_menus(self, p) -> None:
        for menu in self._menus:
            self._paint_menu(p, menu)

    def _paint_progress(self, p) -> None:
        self.progress.paint(p, self._width, self._height, self.ui_scale)

    def _paint_nerd(self, p) -> None:
        """The frame's numbers, drawn into the backdrop.

        Deliberately *in* the scene rather than in a window: the question this
        answers -- "why is this frame slow" -- is asked while the scene is
        being driven, and a window would have to be dragged out of the way of
        the thing being measured. It is drawn over a dim plate so it stays
        readable against a light background.

        The block **is** draggable, though (see :meth:`nerd_position`): the
        corner it starts in is the one nobody else claims, but the thing being
        measured can be anywhere, and "move the instrument" beats "work around
        it". A press anywhere on the plate picks the whole block up.
        """
        lines = self.nerd_lines
        if not self.nerd or not lines:
            return
        char_w = char_width(self.FONT_PT)
        row = float(self.CMD_ROW_H)
        x, y, width, height = self.nerd_rect()

        boxes.fill(p, x, y, width, height, palette.OVERLAY_BG, "window_rounding")
        # The numbers stand in columns, so they are set in the code face.
        with code_face(p):
            p.push_clip(x, y, width, height)
            for index, line in enumerate(lines):
                p.text(x + char_w, y + self.NERD_PAD * 0.5 + index * row,
                       width - char_w * 2, row,
                       ALIGN_VCENTER | ALIGN_LEFT, line,
                       palette.BLOCK_LINK_FG if index == 0 else palette.WINDOW_DIM_FG)
            p.pop_clip()

            top = y + self.NERD_PAD * 0.5 + row * len(lines)
            for graph in self.nerd_graphs:
                top = self._paint_nerd_graph(
                    p, x + char_w, top, width - char_w * 2, row, graph,
                )
    def _nerd_size(self) -> tuple[float, float]:
        """The block's ``(width, height)`` in pixels, at the current content."""
        char_w = char_width(self.FONT_PT)
        row = float(self.CMD_ROW_H)
        width = char_w * self.NERD_WIDTH_CHARS
        graph_h = (self.NERD_GRAPH_H + self.NERD_GRAPH_GAP + row) * len(self.nerd_graphs)
        height = row * len(self.nerd_lines or ()) + graph_h + self.NERD_PAD
        return width, height
    def nerd_position(self) -> tuple[float, float]:
        """The block's top-left as fractions of the room it has.

        ``(0.0, 0.0)`` is the stock corner (under the top chrome, left edge);
        ``(1.0, 1.0)`` the opposite one. Fractions rather than pixels so a
        position saved on one viewport means the same thing on another. Read
        from the live drag while one is on, then the in-session override, then
        the persisted ``nerd.position`` setting.
        """
        if self._nerd_pos is not None:
            return self._nerd_pos
        try:
            from ...core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

            section = _DISPLAY_CONFIG.get("nerd")
            stored = section.get("position") if isinstance(section, dict) else None
            if stored and len(stored) == 2:
                return (
                    min(max(float(stored[0]), 0.0), 1.0),
                    min(max(float(stored[1]), 0.0), 1.0),
                )
        except Exception:  # noqa: BLE001 - a bad setting is not a crash
            pass
        return (0.0, 0.0)
    def nerd_rect(self) -> tuple[float, float, float, float]:
        """The block's ``(x, y, width, height)``, wherever it currently sits.

        The same arithmetic the paint uses, so a hit test and a painted pixel
        cannot disagree about where the plate is.
        """
        width, height = self._nerd_size()
        fx, fy = self.nerd_position()
        top = self._top_chrome_height()
        travel_x = max(float(self._width) - width - 2 * self.NERD_PAD, 0.0)
        travel_y = max(float(self._height) - top - height - 2 * self.NERD_PAD, 0.0)
        x = self.NERD_PAD + fx * travel_x
        y = top + self.NERD_PAD + fy * travel_y
        return x, y, width, height
    def persist_nerd_position(self) -> None:
        """Write the dragged position to ``nerd.position`` and save it.

        Best-effort: a host with nowhere to write (a browser page's read-only
        home, a test) keeps the position for the session and that is all.
        """
        fx, fy = self._nerd_pos if self._nerd_pos is not None else (0.0, 0.0)
        try:
            from ...core.settings.config import _DISPLAY_CONFIG, save_user_display_config  # noqa: PLC0415

            section = _DISPLAY_CONFIG.setdefault("nerd", {})
            section["position"] = [round(fx, 4), round(fy, 4)]
            save_user_display_config()
        except Exception:  # noqa: BLE001 - persistence must never break a drag
            logger.debug("could not save the nerd block position", exc_info=True)
    def _paint_nerd_graph(self, p, x, y, width, row, graph) -> float:
        """Draw one graph -- a caption, a plot, and its reference lines.

        The stacked "breakdown" series is still bars: each bar's height is the
        *sum* of its parts, which is a stacked-bar question, not a line-plot
        one, and emtk does not have a stacked series type yet. Every other series -- fps, frame
        time, cpu load, submitted instances -- is a real polyline through
        :mod:`emtk`, emtk's first production caller: bars used
        to stand in here only because the painter had no line primitive.

        Returns
        -------
        float
            The y to draw the next graph at.
        """
        key, label, unit, samples = graph
        stacked = key == "breakdown"
        plot_y = y + row
        plot_h = self.NERD_GRAPH_H

        p.text(x, y, width, row, ALIGN_VCENTER | ALIGN_LEFT, label, palette.WINDOW_DIM_FG)
        if stacked:
            length = max((len(one[3]) for one in samples), default=0)
            latest = "  ".join(
                f"{one[1]} {one[3][-1]:.1f}" for one in samples if one[3]
            ) if length else ""
        else:
            length = len(samples)
            latest = f"{samples[-1]:,.0f} {unit}" if length else ""
        p.text(x, y, width, row, ALIGN_VCENTER | ALIGN_RIGHT, latest, palette.WINDOW_DIM_FG)

        if not stacked:
            with emtk.begin_plot(p, x, plot_y, width, plot_h, y_range=(0.0, None)) as plot:
                if length:
                    # No label: the caption drawn above the plot already
                    # names it, and a legend swatch on a 26px-tall graph
                    # would cover more of it than it explains.
                    plot.line("", list(range(length)), list(samples),
                               colour=style.PLOT_HISTOGRAM, width=1.2)
                for value, colour in self.NERD_GUIDES.get(unit, ()):
                    plot.hline(value, getattr(style, colour))
            return plot_y + plot_h + self.NERD_GRAPH_GAP

        boxes.fill(p, x, plot_y, width, plot_h, style.PLOT_BG, "frame_rounding")
        if not length:
            return plot_y + plot_h + self.NERD_GRAPH_GAP

        # A stacked bar's height is the sum of its parts, so the scale has to
        # come from the sums -- scaling by the tallest single part draws
        # every bar off the top of the plot.
        peak = max(
            (sum(one[3][index] for one in samples if index < len(one[3]))
             for index in range(length)),
            default=0.0,
        )
        peak = max(peak, 1e-6)

        # Right-aligned, so the newest frame is always at the same edge: a
        # graph that grows from the left moves under the eye while it fills.
        bar = max(width / max(length, 1), 1.0)
        for index in range(length):
            left = x + width - (length - index) * bar
            bottom = plot_y + plot_h
            for _k, _l, colour, values in samples:
                if index >= len(values):
                    continue
                part = plot_h * (values[index] / peak)
                if part <= 0.0:
                    continue
                bottom -= part
                p.fill_rect(left, bottom, max(bar - 0.5, 0.5), part,
                            colour or style.PLOT_HISTOGRAM)

        # After the bars, not before. Drawn underneath they are hidden by the
        # very data they exist to be read against -- and "where is the 60 Hz
        # line" is the entire question a frame-rate graph answers.
        self._paint_nerd_guides(p, x, plot_y, width, plot_h, unit, peak)
        return plot_y + plot_h + self.NERD_GRAPH_GAP
    def _paint_nerd_guides(self, p, x, plot_y, width, plot_h, unit, peak) -> None:
        """Draw the stacked breakdown graph's reference lines (16.7/33.3 ms).

        The non-stacked graphs' guides are drawn by emtk's ``Plot.hline``
        instead (see :meth:`_paint_nerd_graph`); this is the one caller left,
        for the stacked bars, which have their own peak-relative scale.
        """
        for value, colour in self.NERD_GUIDES.get(unit, ()):
            if 0.0 < value <= peak:
                p.fill_rect(x, plot_y + plot_h * (1.0 - value / peak),
                            width, 1.0, getattr(style, colour))
    def _paint_tooltip(self, p) -> None:
        """The hover tooltip, beside the cursor, above everything else."""
        if self._tooltip is None:
            return
        x, y, text = self._tooltip
        room = self.TOOLTIP_EM * self.FONT_PT
        lines = _wrap_lines(str(text), room, self._text_w)
        pad = self.PAD + 1.0
        width = max(self._text_w(line) for line in lines) + 2 * pad
        height = len(lines) * self.CMD_ROW_H + 6.0
        # Beside the cursor, flipped to stay on screen.
        bx = max(min(x + 14.0, float(self._width) - width - 2.0), 0.0)
        by = max(min(y + 18.0, float(self._height) - height - 2.0), 0.0)
        boxes.popup(p, bx, by, width, height, palette.MENU_EDGE, palette.MENU_BG)
        for index, line in enumerate(lines):
            p.text(bx + pad, by + 3.0 + index * self.CMD_ROW_H,
                   width - 2 * pad, float(self.CMD_ROW_H),
                   ALIGN_VCENTER | ALIGN_LEFT, line, palette.MENU_FG)
    def _text_w(self, text: str) -> float:
        """The width of *text* in the interface face, at the size the chrome is drawn in."""
        return text_width(text, self.FONT_PT)
    def _paint_status(self, p) -> None:
        """The own status line, bottom-right of the viewport.

        Replaces the toolkit's status bar: drawn by the chrome, so it exists
        in the browser too, and it is a display setting (`show_status`) like
        every other piece of the chrome rather than a strip the toolkit owns.
        """
        height = float(self.CMD_ROW_H)
        y = float(self._height) - height - 2.0

        # The chrome-size slider and the frame-rate readout are **developer
        # instruments**, so both are behind `debug`. They were shown to
        # everyone, and a permanent slider plus a permanent number in the
        # corner of a figure is chrome that earns its space only while someone
        # is measuring. Off, the status band is just the status band.
        if not self.debug_overlays:
            # An *empty* rect, not None. `Rect(0, 0, 0, 0).contains(...)` is
            # False, which is what "not there" means everywhere else in this
            # class -- and it is what `hit_test` and the drag handler already
            # assume, both of which dereference these without a guard. Using
            # None here made every click raise AttributeError the moment the
            # instruments were switched off, which is the default.
            self._ui_scale_rect = Rect(0, 0, 0, 0)
            self._ui_scale_groove = Rect(0, 0, 0, 0)
            self._paint_status_text(p, y, height, float(self._width) - 2.0)
            return

        # Frame rate, immediately left of the size slider: the two are read
        # together -- the question is always "what does this cost", and the
        # slider is the thing most likely to change the answer.
        fps_w = 0.0
        if self.fps > 0.0:
            fps_label = f"{self.fps:.0f} fps"
            # as wide as three digits, so that it does not change with the rate
            fps_w = self._text_w("000 fps") + 2 * self.PAD
        # The number gets its own column and the groove gets the rest. Drawn on
        # top of each other, the thumb crossed the digits and both became hard
        # to read -- and the one thing a slider owes is a legible value.
        label = f"{self.ui_scale:.2f}"
        label_w = self._text_w("0.000")
        groove_w = 70.0
        total_w = groove_w + label_w + 2 * self.PAD
        box_x = float(self._width) - total_w - 2.0
        self._ui_scale_rect = Rect(box_x, y, total_w, height)

        boxes.fill(p, box_x - fps_w, y, total_w + fps_w, height, palette.OVERLAY_BG,
                   "frame_rounding")
        if fps_w > 0.0:
            p.text(box_x - fps_w, y, fps_w - self.PAD, height,
                   ALIGN_VCENTER | ALIGN_RIGHT, fps_label, palette.WINDOW_DIM_FG)

        groove_x = box_x + self.PAD
        low, high = self.UI_SCALE_MIN, self.UI_SCALE_MAX
        fraction = (float(self.ui_scale) - low) / max(high - low, 1e-6)
        fraction = min(max(fraction, 0.0), 1.0)
        parts.slider(p, groove_x, y, groove_w, height, fraction,
                     held=self._dragging_ui_scale)
        editing = self.focused_field is self.ui_scale_field
        p.text(groove_x + groove_w + self.PAD, y, label_w, height,
               ALIGN_VCENTER | ALIGN_RIGHT,
               (self.ui_scale_field.text + "|") if editing else label,
               palette.BLOCK_LINK_FG if editing else palette.WINDOW_DIM_FG)
        #: The groove alone, which is what a drag maps onto.
        self._ui_scale_groove = Rect(groove_x, y, groove_w, height)

        self._paint_status_text(p, y, height, box_x - fps_w)
    def _paint_status_text(self, p, y: float, height: float, right: float) -> None:
        """The status message, right-aligned against *right*.

        Split out because the band's right edge depends on what else is in it:
        the size slider and the frame counter are debug-only, so with them off
        the message may use the full width.

        This used to end at ``x = track_x - width``, and ``track_x`` is a name
        from a *different* method -- the info panel's scrollbar. Any code that
        set a status message would have raised ``NameError`` from inside the
        paint pass. Nothing sets one today, which is the only reason it was
        never seen.
        """
        if not (self.status_visible and self.status_text):
            return
        text = str(self.status_text)
        width = self._text_w(text) + 2 * self.PAD
        x = max(right - width - 4.0, 0.0)
        boxes.fill(p, x, y, width, height, palette.OVERLAY_BG, "frame_rounding")
        p.text(x + self.PAD, y, width - 2 * self.PAD, height,
               ALIGN_VCENTER | ALIGN_RIGHT, text, palette.WINDOW_DIM_FG)
