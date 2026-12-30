"""InternalGui: the input methods (a mixin; see gui.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    CONTROL_MODIFIER,
    Hit,
    MOVIE_TOOLTIPS,
    SHIFT_MODIFIER,
    logger,
    quote_selection_name,
    targets_for,
)

from chimol.i18n import tr

from ._surface import Base
from .layers import CHROME_LAYERS


class InputMixin(Base):
    # ── hit testing ──────────────────────────────────────────────────────
    def hit_test(self, x: float, y: float) -> Hit:
        """Return what is under ``(x, y)``: the stack, walked downwards.

        Front to back is simply :data:`~chimol.ui.gui.layers.CHROME_LAYERS`
        reversed -- the thing drawn last is the thing you can see, so it is the
        thing that gets the click. It was a hand-written ladder of ``if`` tests
        that had to be kept the exact inverse of two hand-written paint orders,
        and was not: the status band and the info panel were each drawn over
        something they were tested *under*.
        """
        reduced = self._reduced_chrome()
        for layer in reversed(CHROME_LAYERS):
            if layer.hit is None or (reduced and not layer.reduced):
                continue
            found = getattr(self, layer.hit)(x, y)
            if found is not None:
                return found
        return Hit("")

    # -- one method per layer, each answering only for itself -------------- #

    def _hit_menu(self, x: float, y: float) -> Hit | None:
        """An open menu takes every press, including one beside it.

        Menus are modal: a press that misses closes them, and must not also
        reach whatever it landed on.
        """
        depth, entry = self._menu_at(x, y)
        if depth is None:
            return None
        if entry is None:
            return Hit("menu")
        return Hit("menu", entry=entry, submenu=entry.is_submenu)

    def _hit_tour(self, x: float, y: float) -> Hit | None:
        """The tour's **buttons**, and deliberately not its bubble.

        A tour exists to make someone press the real controls, so a panel of
        text that swallowed every click over the area it happens to cover is
        the one thing it must not be. Only Next and Close belong to the tour;
        the rest of the press goes wherever it would have gone.
        """
        if self._tour_next_rect.contains(x, y):
            return Hit("tour", key="next")
        if self._tour_close_rect.contains(x, y):
            return Hit("tour", key="close")
        return None

    def _hit_menubar(self, x: float, y: float) -> Hit | None:
        row = self._menubar_hit(x, y)
        return None if row is None else Hit("menubar", row=row)

    def _hit_toolbar(self, x: float, y: float) -> Hit | None:
        row = self._toolbar_hit(x, y)
        return None if row is None else Hit("toolbar", row=row)

    def _hit_splitter(self, x: float, y: float) -> Hit | None:
        if self.docked and self.visible and self._splitter.contains(x, y):
            return Hit("splitter")
        return None

    def _hit_status(self, x: float, y: float) -> Hit | None:
        """The chrome-size slider in the status band."""
        return Hit("uiscale") if self._ui_scale_rect.contains(x, y) else None

    def _hit_nerd(self, x: float, y: float) -> Hit | None:
        if not (self.nerd and self.nerd_lines):
            # An absent block must not shadow the corner it would occupy.
            return None
        nx, ny, nw, nh = self.nerd_rect()
        return Hit("nerd") if nx <= x < nx + nw and ny <= y < ny + nh else None

    def _hit_command(self, x: float, y: float) -> Hit | None:
        """Before the panel's own visibility gate: the prompt is drawn when the
        panel is hidden, and a control that draws and cannot be clicked is
        worse than one that is not drawn at all."""
        if self.command_line.visible and self._cmd_rect.contains(x, y):
            return Hit("command")
        return None

    def _hit_info(self, x: float, y: float) -> Hit | None:
        """It had no hit kind at all, so a press over a page of `help` fell
        through to the camera and rotated the molecule under the text."""
        return Hit("info") if self.info_contains(x, y) else None

    def _hit_sequence(self, x: float, y: float) -> Hit | None:
        if not self.sequence_visible:
            return None
        if self._seq_track.contains(x, y):
            return Hit("scrollbar")
        if self._seq_strip.contains(x, y):
            found = self.sequence_index_at(x, y)
            if found is not None:
                return Hit("residue", row=found[0], key=str(found[1]))
            return Hit("sequence")
        return None

    def _hit_wizard(self, x: float, y: float) -> Hit | None:
        if not self.visible:
            return None
        for index, (rect, row) in enumerate(self._wizard_row_rects):
            if rect.contains(x, y):
                # A title row takes the click and does nothing, so a stray
                # press on the wizard's banner does not fall through to the
                # scene and start rotating the molecule behind it.
                return Hit("wizard", row=index, key=row.kind)
        return Hit("wizard") if self._wizard_rect.contains(x, y) else None

    def _hit_block(self, x: float, y: float) -> Hit | None:
        """The mouse-mode block and the playback controls drawn in it.

        Docked only, exactly as `_paint_docked_block` draws it: floating, the
        block is a *window*, and the windows layer above resolves the press. A
        layer that answers where it did not draw is a click landing on nothing
        -- the rects are still laid out when the window is closed.
        """
        if not (self.visible and self.docked):
            return None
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
        if self._block.contains(x, y):
            return Hit("block")   # reference text: takes the click, does nothing
        return None

    def _hit_panel(self, x: float, y: float) -> Hit | None:
        """The object list *in the column* -- see `_hit_block` for why docked."""
        if not (self.visible and self.docked):
            return None
        for rect in self._row_rects:
            if rect.contains(x, y):
                # The same row/eye/button resolution the windowed panel uses,
                # so docked and windowed clicks cannot drift apart.
                return self._panel_sub_hit(x, y)
        return None

    def wants(self, x: float, y: float) -> bool:
        """Whether the panel would take a click here, rather than the camera.

        The whole reason a mouse press has to be offered to the panel first: a
        click that opens a menu must not also start rotating the molecule.
        """
        return bool(self.hit_test(x, y).kind)
    # ── interaction ──────────────────────────────────────────────────────
    def drag(self, x: float, y: float) -> bool:
        """Continue a splitter drag. Returns whether anything moved."""
        if self._dragging_ui_scale:
            self._set_ui_scale_from(x)
            return True
        if self._nerd_drag is not None:
            gx, gy = self._nerd_drag
            width, height = self._nerd_size()
            top = self._top_chrome_height()
            travel_x = max(float(self._width) - width - 2 * self.NERD_PAD, 1.0)
            travel_y = max(
                float(self._height) - top - height - 2 * self.NERD_PAD, 1.0,
            )
            fx = (x - gx - self.NERD_PAD) / travel_x
            fy = (y - gy - top - self.NERD_PAD) / travel_y
            self._nerd_pos = (
                min(max(fx, 0.0), 1.0),
                min(max(fy, 0.0), 1.0),
            )
            return True
        if (
            self._window_drag is not None
            or self._window_resize is not None
            or self._window_body_drag is not None
            # The chrome-size slider. Without it here the host never calls
            # `drag` for this gesture -- it gates on `is_dragging` -- so the
            # slider took a press and then ignored every movement, which reads
            # as an unresponsive control rather than a missing case.
            or self._dragging_ui_scale
        ):
            return self._drag_window(x, y)

        if self._dragging_timeline:
            self._seek_to(x)
            return True

        if self._dragging_thumb:
            self._scroll_to(x)
            return True

        if self.captured("objects_bar"):
            return self.drag_objects_bar(y)

        if self._seq_drag is not None:
            found = self.sequence_index_at(x, y)
            if found is not None and found[0] == self._seq_drag[0]:
                self._select_range(self._seq_drag[0], self._seq_drag[1], found[1],
                                   additive=self._seq_drag_additive)
                return True
            return False

        if not self._dragging_splitter:
            return False
        # The upper bound has to clear the lower one on a narrow window, or the
        # clamp inverts and the column snaps to the *widest* it may be.
        floor = self.minimum_column_width()
        widest = max(self._width * self.MAX_COLUMN_FRACTION, floor)
        self.column_width = min(max(self._width - x, floor), widest)
        self.layout(self._width, self._height)
        return True
    def release(self) -> None:
        """End the drag the panel had started -- whichever it was.

        One capture slot (see ``capture.py``), so this is: notice what was
        held, tell whoever needs to know, drop it. It used to clear ten flags
        in an order that had to match ``drag``'s ladder and ``is_dragging``'s
        OR, and a gesture missing from any of the three read as an
        unresponsive control (BUG-001, BUG-002).
        """
        held = self._capture
        kind = held.kind if held is not None else ""
        body_key = held.data if kind == "window_body" else None
        self._clear_capture()
        self._seq_drag_additive = False
        self._ui_scale_track = None
        if kind == "nerd":
            # The drag is over; this placement is the one worth keeping.
            self.persist_nerd_position()
        if kind == "objects_bar":
            self.release_objects_bar()
        if body_key is not None:
            win = self.window(body_key)
            if win is not None and win.on_release is not None:
                # Where a panel that batched work during the drag does it: a
                # contour rebuild belongs here, not once per mouse move.
                try:
                    win.on_release()
                except Exception:
                    logger.debug("window body refused a release", exc_info=True)
        if kind in ("window_move", "window_resize"):
            # The drag is over; this placement is the one worth keeping.
            self.persist_windows()
        self._snap_hint = ()
        self._snap_hint_keys = set()
        self._drag_followers = []
    def mouse_move(self, x: float, y: float) -> bool:
        """Track hover, opening and collapsing submenus. Returns whether to redraw."""
        hit = self.hit_test(x, y)
        changed = hit != self._hover
        self._hover = hit
        # The hover tooltip: what the thing under the cursor does, in words.
        # Suppressed while a menu is open -- the menu rows carry their own
        # meaning and a box floating beside them reads as a second menu.
        tip = None if self._menus else self._tooltip_text_at(x, y, hit)
        new_tip = (x, y, tip) if tip else None
        if new_tip != self._tooltip:
            self._tooltip = new_tip
            changed = True
        # With a menu already down, sliding along the bar opens the next one --
        # every menu bar does this, and without it each title has to be clicked.
        if self._menus and hit.kind == "menubar" and hit.row != self._menubar_open:
            return self.open_menubar(hit.row) or changed
        if self._menus:
            changed = self._track_menu_hover(x, y) or changed
        return self._hover_windows(x, y) or changed

    def wheel_at(self, x: float, y: float, steps: int) -> bool:
        """Give a wheel notch to whatever chrome is under the pointer.

        **The rule, in one place: the wheel belongs to what the pointer is
        over.** The camera gets a notch only when the pointer is over the
        scene, and the chrome is asked in the order it is *drawn* -- an open
        menu is over a window, a window is over the sequence strip and the
        docked column.

        It used to be a ladder of ``if gui.<thing>_contains(x, y)`` in the
        renderer, which is the wrong place twice over: the renderer does not
        own the chrome's layout, so every panel added had to be remembered
        there by hand, and a panel that was forgotten quietly dollied the
        molecule behind itself instead. The one that was forgotten is how this
        was found -- the wheel over an editor zoomed the scene.

        Parameters
        ----------
        x, y : float
            Pointer position, in logical pixels.
        steps : int
            Notches, positive away from the user.

        Returns
        -------
        bool
            Whether the chrome took it. ``False`` means the pointer is over the
            scene and the camera may have it.
        """
        reduced = self._reduced_chrome()
        for layer in reversed(CHROME_LAYERS):
            if layer.wheel is None or (reduced and not layer.reduced):
                continue
            if getattr(self, layer.wheel)(x, y, steps):
                return True
        return False

    def _wheel_menu(self, x: float, y: float, steps: int) -> bool:
        if not self._menus:
            return False
        self.scroll_menu(x, y, steps)
        # A notch that landed off the menu is still the chrome's, or the
        # molecule moves behind an open menu.
        return True

    def _wheel_windows(self, x: float, y: float, steps: int) -> bool:
        return bool(self.wheel_window(x, y, steps))

    def _wheel_info(self, x: float, y: float, steps: int) -> bool:
        if not self.info_contains(x, y):
            return False
        if self.info_max_scroll() > 0:
            self.scroll_info(x, y, steps)
        return True

    def _wheel_sequence(self, x: float, y: float, steps: int) -> bool:
        if not (self.sequence_visible and self.sequence_strip_contains(x, y)):
            return False
        self.scroll_sequence(-steps * 5)
        return True

    def _wheel_column(self, x: float, y: float, steps: int) -> bool:
        """The docked column: nothing in it scrolls yet, and the notch is still
        not the camera's -- the pointer is on a panel, and zooming what is
        *behind* a panel is the failure every branch here exists to prevent."""
        if self.docked and self.panel_rect.contains(x, y):
            return True
        if self.objects_window.visible and not self.objects_window.collapsed:
            if self.window_body(self.objects_window).contains(x, y):
                return True
        return False

    def _hover_windows(self, x: float, y: float) -> bool:
        """Tell every window that asked for it where the pointer is.

        Every one, not only the one under the cursor: a panel that lights up
        the thing beneath the pointer has to be told when the pointer leaves,
        and it is the panel -- not the chrome -- that knows what "inside" means
        for the shape it drew. The body rect it is handed is the same one
        `on_press` gets, so a panel hit-tests hover and press the same way.
        """
        changed = False
        for win in list(getattr(self, "windows", ()) or ()):
            handler = getattr(win, "on_hover", None)
            if handler is None or not getattr(win, "visible", True):
                continue
            try:
                changed = bool(handler(x, y, self.window_body(win))) or changed
            except Exception:  # noqa: BLE001 - a hover is not worth the frame
                logger.debug("window body refused a hover", exc_info=True)
        return changed
    def _tooltip_text_at(self, x: float, y: float, hit: Hit) -> str | None:
        """The hover tooltip for whatever is under the cursor, or ``None``."""
        if hit.kind == "nerd":
            return (tr("drag to move this readout; "
                    "set nerd.position, 0 0 puts it back"))
        # The info panel first: it is a listing of names, and what a reader
        # wants from a name is what it does.
        if self.info_contains(x, y):
            if self.info_pin_box().contains(x, y):
                return (tr("keep this panel open while you click the scene; "
                        "click again to unpin"))
            token = None
            if self.info_describe is not None:
                token = self.info_token_at(x, y)
            if token:
                try:
                    return self.info_describe(token)
                except Exception:  # noqa: BLE001 - a tooltip is a convenience
                    logger.debug("info describe failed", exc_info=True)
            return None
        # Windows first, matching the hit order: their bodies know their own
        # controls, and the title bar's affordances are the same everywhere.
        for win in reversed(self.windows):
            if not win.visible or self._window_suppressed(win):
                continue
            frame = self.window_frame(win)
            if not frame.contains(x, y):
                continue
            if y <= frame.y + self.WINDOW_TITLE_H:
                right = frame.x + frame.w
                if win.closable and x >= right - self.WINDOW_TITLE_H:
                    return tr("close this window (reopen it from the menus)")
                if x <= frame.x + self.WINDOW_TITLE_H:
                    return tr("fold the window to its title bar")
                return (tr("drag to move -- windows stuck to this one follow; "
                        "shift-drag moves it alone; drop on an edge or "
                        "another window to stick"))
            if win.on_tooltip is not None:
                try:
                    tip = win.on_tooltip(x, y, self.window_body(win))
                except Exception:
                    tip = None
                if tip:
                    return str(tip)
            break

        if hit.kind == "toolbar":
            for rect, _label, _command, note in self._toolbar_rects:
                if rect.contains(x, y):
                    return tr(note) if note else None
            return None
        if hit.kind == "eye":
            return tr("show or hide this object in the 3-D view")
        if hit.kind == "name":
            return (tr("click to make this the active object; the eye shows or "
                    "hides it; right-click for its action menu"))
        if hit.kind == "button":
            return {
                "A": tr("Actions: presets, zoom, rename, delete…"),
                "S": tr("Show a representation on this object"),
                "H": tr("Hide a representation"),
                "L": tr("Labels"),
                "C": tr("Colour this object"),
            }.get(hit.key)
        if hit.kind == "mode":
            return tr("click to cycle the mouse mode")
        if hit.kind == "selecting":
            return (tr("what a viewport click selects; click to cycle "
                    "(right-click steps back)"))
        if hit.kind == "stride":
            return tr("play every Nth frame; click to raise, right-click to lower")
        if hit.kind == "average":
            return tr("smooth playback over N frames; right-click lowers it")
        if hit.kind == "timeline":
            return tr("drag to scrub through the trajectory")
        if hit.kind == "movie":
            return tr(MOVIE_TOOLTIPS.get(str(hit.key), str(hit.key)))
        if hit.kind == "block":
            return self._block_cell_tooltip(x, y)
        if hit.kind == "command":
            return tr("type a command; Return runs it, Tab completes, Up recalls")
        if hit.kind == "splitter":
            return tr("drag to resize the panel column")
        return None
    def mouse_press(
        self,
        x: float,
        y: float,
        right: bool = False,
        modifiers=None,
        double: bool = False,
    ) -> bool:
        """Handle a press. Returns whether the panel consumed it."""
        # The progress overlay is modal and takes every press, including the
        # ones that miss its Cancel button. Letting one through would reach the
        # menu behind the scrim and start a second load on top of the first,
        # which is the failure this widget exists to prevent.
        if self.progress.active:
            return self.progress.handle_press(x, y)
        hit = self.hit_test(x, y)

        try:
            ctrl = bool(modifiers is not None and (modifiers & CONTROL_MODIFIER))
            shift = bool(modifiers is not None and (modifiers & SHIFT_MODIFIER))
        except Exception:
            ctrl = False
            shift = False

        if hit.kind == "tour":
            if hit.key == "close":
                self.end_tour()
            elif hit.key == "next":
                self.advance_tour()
            return True

        if hit.kind == "nerd":
            # Pick the readout up by its plate. The grab holds the point that
            # was grabbed, so the block follows the hand rather than jumping
            # its origin to the cursor.
            nx, ny, _nw, _nh = self.nerd_rect()
            self._nerd_drag = (x - nx, y - ny)
            return True

        if hit.kind == "uiscale":
            if double:
                # Type it. The slider spans 0.5 to 2.0 across sixty pixels, so
                # aiming at 1.25 is a fiddle even with the snapping.
                self.ui_scale_field.set_text(f"{self.ui_scale:.2f}")
                self.focus_field(self.ui_scale_field)
                return True
            self._dragging_ui_scale = True
            # Pinned for the whole gesture: changing the scale re-lays out the
            # chrome, which moves and resizes this very slider. Reading the
            # live rect mid-drag makes the track slide out from under the
            # cursor, so the value jumps around instead of following the hand.
            self._ui_scale_track = getattr(self, "_ui_scale_groove", None) or self._ui_scale_rect
            self._set_ui_scale_from(x)
            return True

        if hit.kind == "info":
            if self.press_info_pin(x, y):
                return True
            if self.press_info_filter(x, y):
                return True
            token = self.info_token_at(x, y)
            if token:
                # An entry that carries a command **runs**: it names an action
                # the reader is choosing (a demo), not a word to type. Only
                # such a listing runs -- everything else keeps the browse-then-
                # decide contract, because a click that ran the name under it
                # would eventually run `delete`.
                command = self._info_commands.get(token, "")
                if command and self._run_command is not None:
                    self._run_command(command)
                elif self.on_info_activate is not None:
                    self.on_info_activate(token)
                # And put the listing away -- unless the reader pinned it. A
                # pinned panel was kept open *on purpose*, to be consulted
                # while working; picking a name out of it is part of that,
                # not a reason to take the reference away. The panel closes
                # on all three otherwise: Escape, a click outside, and a hit.
                if not self.info_pinned:
                    self.hide_info()
            # Consumed either way: a press on the panel is a press on the panel,
            # and letting a miss reach the camera means the text slides.
            return True

        if hit.kind == "toolbar":
            self.close_menus()
            return self.press_toolbar(hit.row)

        if hit.kind == "menubar":
            if self._menubar_open == hit.row and self._menus:
                # A second click on the open title puts it away, which is what
                # every menu bar does.
                self.close_menus()
                return True
            return self.open_menubar(hit.row)

        if hit.kind == "window":
            self.close_menus()
            # Remembered for the drag the press may start: a shift-drag moves
            # a window *alone*, out of whatever it is stuck to.
            self._press_shift = shift
            return self._press_window(hit, x, y, double, right)

        if hit.kind == "command":
            self.close_menus()
            self.focus_command(True)
            self.command_line.cursor = self._cmd_cursor_at(x)
            return True
        if self.command_line.focused:
            # A press anywhere else takes focus away, so the next ``r`` rotates
            # the representation instead of appearing in a prompt the user has
            # stopped looking at.
            self.focus_command(False)

        if hit.kind == "menu":
            if hit.entry is None or hit.entry.is_separator:
                # The title row's arrows are the page control. Everything else
                # in the frame is deliberately inert -- a press on a menu's own
                # padding must not close it.
                for menu in reversed(self._menus):
                    if menu.max_scroll <= 0.0:
                        continue
                    button = self._menu_page_button(menu)
                    if button.contains(x, y):
                        # The left half goes back, the right half forward.
                        self.page_menu(-1 if x < button.x + button.w * 0.5 else 1,
                                       depth=self._menus.index(menu))
                        break
                return True
            if hit.entry.is_submenu:
                self._open_submenu(hit.entry)
                return True
            if hit.entry.command is None:
                return True          # shown, disabled, and says why
            target = self._menus[-1].target if self._menus else ""
            self._emit(hit.entry.command, target, prompt=hit.entry.prompt,
                       file_prompt=getattr(hit.entry, "file_prompt", None))
            self.close_menus()
            return True

        if hit.kind == "button":
            row = self.rows[hit.row]
            self.close_menus()
            for key, title, entries in self.object_menus():
                if key == hit.key:
                    rect = self._button_rects[hit.row][key]
                    self._open_menu(f"{title}:", row.name, entries, rect.x, rect.y + rect.h)
                    break
            return True

        if hit.kind == "wizard":
            self.close_menus()
            if hit.row < 0 or hit.row >= len(self._wizard_row_rects):
                return True                        # the panel's own background
            rect, row = self._wizard_row_rects[hit.row]
            if row.kind == "button":
                self._emit(row.action, "")
            elif row.kind == "menu":
                entries = ()
                if self.wizard_menu is not None:
                    try:
                        entries = self.wizard_menu(row.action) or ()
                    except Exception:
                        entries = ()
                if entries:
                    self._open_menu(
                        row.label, "", entries, rect.x, rect.y + rect.h
                    )
            return True

        if hit.kind == "objects_bar":
            # The object list's own bar. Through the capture slot like every
            # other drag in the chrome, so releasing anywhere ends it.
            self.capture("objects_bar")
            self.press_objects_bar(x, y)
            return True

        if hit.kind == "scrollbar":
            self._dragging_thumb = True
            # Grabbing the thumb holds the point that was grabbed; pressing the
            # bare track centres the thumb on the cursor and drags from there,
            # which is what a scrollbar does everywhere else.
            if self._seq_thumb.contains(x, y):
                self._thumb_grab = float(x) - self._seq_thumb.x
            else:
                self._thumb_grab = self._seq_thumb.w * 0.5
            self._scroll_to(x)
            return True

        if hit.kind == "residue":
            row_index, column = hit.row, int(hit.key)
            self._seq_drag = (row_index, column)
            self._seq_drag_additive = bool(ctrl or shift)
            prev_anchor = self._seq_anchor
            self._seq_anchor = column
            if shift and prev_anchor is not None:
                # PyMOL's Seeker: shift continues the previous drag gesture,
                # extending the range from where it left off -- additively.
                self._select_range(row_index, prev_anchor, column, additive=True)
            else:
                # PyMOL's Seeker: a click toggles the residue (ctrl does the
                # same and additionally centres the view).
                self._toggle_residue(row_index, column)
            return True

        if hit.kind == "sequence":
            # PyMOL's Seeker clears the selection on a double-click on blank
            # sequence area.
            if double:
                self.clear_selection()
            return True

        if hit.kind == "splitter":
            self._dragging_splitter = True
            return True

        if hit.kind == "mode":
            self.cycle_mouse_mode()
            return True

        if hit.kind == "selecting":
            self.cycle_selecting(back=right)
            return True

        if hit.kind == "timeline":
            self._dragging_timeline = True
            self._seek_to(x)
            return True

        if hit.kind in ("stride", "average"):
            # Right-click steps back, so a value overshot is one click away
            # rather than a full trip round the cycle.
            step = -1 if right else 1
            if hit.kind == "stride":
                self.stride = max(1, self.stride + step)
            else:
                self.average = max(0, self.average + step)
            if self.on_playback_change is not None:
                try:
                    self.on_playback_change(self.stride, self.average)
                except Exception:
                    pass
            return True

        if hit.kind == "playback_slider":
            self._dragging_playback = str(hit.key)
            self._set_playback_from(x)
            return True

        if hit.kind == "movie":
            self.close_menus()
            self._emit(hit.key, "")
            return True

        if hit.kind == "block":
            return True

        if hit.kind == "panel":
            # The object list's background clears the selection. It took the
            # click and did nothing, which is a dead area in the one panel that
            # is *about* selection -- and "click away to deselect" is what the
            # viewport itself already does.
            self.close_menus()
            self._emit("deselect", "")
            return True

        if hit.kind == "eye":
            # Visibility lives on the eye now, like the density panel's: the
            # name used to toggle the object, so making one *active* switched
            # it off on the way.
            row = self.rows[hit.row]
            self.close_menus()
            if row.is_group:
                self._emit("group {sele}, toggle", row.name)
            elif row.is_measurement:
                self._emit("measurement {sele}, toggle", row.name)
            elif row.is_header:
                self._emit("disable all" if row.enabled else "enable all", "")
            else:
                self._emit("disable {sele}" if row.enabled else "enable {sele}", row.name)
            return True

        if hit.kind == "name":
            row = self.rows[hit.row]
            self.close_menus()
            if right:
                # PyMOL's right-click on a name is its action menu.
                _key, title, entries = self.object_menus()[0]
                self._open_menu(f"{title}:", row.name, entries, x, y)
            elif row.is_group:
                # A group is a container row, so its name is the disclosure
                # control -- the same click the docked panel's marker takes.
                self._emit("group {sele}, toggle", row.name)
            elif row.is_selection or row.is_header:
                pass
            elif row.is_measurement:
                self._emit("measurement {sele}, toggle", row.name)
            else:
                # The name makes the object *active*; the eye is what hides it.
                self._emit("activate {sele}", row.name)
            return True

        if self._menus:
            self.close_menus()
            self.dismiss_overlays(x, y)
            return True
        if self.dismiss_overlays(x, y):
            return True
        return False
    def _emit(self, command: str, target: str, prompt=None,
              file_prompt=None) -> None:
        """Run *command* with ``{sele}`` bound to *target*.

        An entry needing a typed value is written into the **command line**
        instead of being run, with the placeholder selected so the next
        keystroke replaces it. Skipping it -- which is what happened before, on
        the grounds that "a prompted value has no place to be typed in the
        viewport" -- made a menu entry that did nothing at all when clicked, and
        the viewport panel is now the primary one. The command line sits
        directly beneath it, which is where PyMOL would have you type anyway.

        Parameters
        ----------
        command : str
            Template, with ``{sele}`` for the target and ``{text}`` for a value.
        target : str
            Object, group or selection the menu was opened on.
        prompt : tuple of str, optional
            ``(title, question)`` from the menu entry; the question names the
            placeholder, so ``Group name:`` becomes ``<group name>``.
        """
        if self._run_command is None:
            return
        for line in str(command).splitlines():
            line = line.strip()
            if not line:
                continue
            # Quoted unless it is a bare identifier: an object called
            # `EMD-3061` otherwise reaches the selection parser as
            # `EMD` `-` `3061`.
            # A group runs the entry once per member -- see
            # `object_menus.targets_for`. `targets` is `[target]` for an
            # ordinary object, so the loop costs nothing in the common case.
            ref = getattr(self, "_viewer_ref", None)
            viewer = ref() if callable(ref) else None
            targets = targets_for(viewer, line, target)
            if len(targets) > 1 and "{text}" not in line:
                for one in targets:
                    self._run_command(
                        line.replace("{sele}", quote_selection_name(one))
                    )
                continue
            line = line.replace("{sele}", quote_selection_name(target))
            if "{text}" in line:
                # An entry that names a *file* opens a real dialog on hosts
                # that have one: a filename typed blind lands wherever the
                # process happens to be running. The command line keeps
                # taking paths as text -- the dialog is the menu's
                # affordance, not the CLI's. Hosts without a dialog (the
                # browser) fall through to the placeholder below.
                if file_prompt is not None and self.on_file_prompt is not None:
                    try:
                        mode, title, name_filter = file_prompt
                        self.on_file_prompt(line, mode, tr(title), name_filter)
                    except Exception:
                        # A menu entry that names a file must not fail in
                        # total silence: swallowing this used to mean a
                        # broken dialog (a host method that raised, a title
                        # or filter the toolkit rejected) looked identical to
                        # "nothing happened", which is unreachable from the
                        # user's chair -- there is nothing to report. The
                        # command line is the one error channel every host
                        # already has.
                        logger.exception(
                            "menu file dialog failed for %r (title=%r)",
                            line, title if "title" in locals() else None,
                        )
                        self.command_line.append_error(
                            tr("error: could not open the file dialog for {line!r}").format(line=line)
                        )
                    continue
                # The placeholder is a hint the next keystroke replaces, so it
                # reads in the user's language; the command around it does not.
                question = tr(str((prompt or ("", "value"))[-1])).strip().rstrip(":")
                placeholder = f"<{question.lower() or tr('value')}>"
                filled = line.replace("{text}", placeholder)
                # Into the viewport's own prompt first, with the caret on the
                # placeholder. That is the one that exists everywhere: the host
                # console is a desktop widget, and in a browser the entry would
                # otherwise be clickable and inert.
                if self.command_line.visible:
                    self.focus_command(True)
                    self.command_line.set_text(
                        filled, cursor=filled.find(placeholder)
                    )
                if self.on_prompt_command is not None:
                    try:
                        self.on_prompt_command(filled, placeholder)
                    except Exception:
                        pass
                continue
            try:
                self._run_command(line)
            except Exception:
                pass
