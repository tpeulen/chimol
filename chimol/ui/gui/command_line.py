"""InternalGui: the command line methods (a mixin; see gui.py)."""
from __future__ import annotations

from ._common import (  # noqa: F401
    ALIGN_LEFT,
    ALIGN_VCENTER,
    HINT,
    PROMPT,
    Rect,
    char_width,
    code_face,
    logger,
)

from emtk import boxes, style

from chimol.i18n import tr

from .. import palette
from ._surface import Base


class CommandLineMixin(Base):
    def layout_command(self, width: int, height: int) -> None:
        """Place the command line along the bottom of the scene.

        An *overlay*, not a band the scene gives up. The prompt is one row of a
        viewport that is usually a thousand pixels tall, and taking that row
        away from the molecule would change the camera's aspect every time the
        prompt was shown -- so it is drawn over the scene, as PyMOL's is, and
        the renderer needs to know nothing about it.

        Left of the panel column, because the column is where the object list
        already is and a prompt underneath it would be reading the two as one
        block.
        """
        self._width, self._height = int(width), int(height)
        line = self.command_line
        if not line.visible:
            self._cmd_rect = Rect(0, 0, 0, 0)
            self._cmd_log_rect = Rect(0, 0, 0, 0)
            return

        scene_w = max(float(width) - self.effective_column_width(), 1.0)
        rows = len(line.visible_log())
        bottom = float(height) - self.MARGIN
        self._cmd_rect = Rect(
            0.0, bottom - self.CMD_ROW_H, scene_w, float(self.CMD_ROW_H)
        )
        self._cmd_log_rect = Rect(
            0.0, self._cmd_rect.y - rows * self.CMD_ROW_H,
            scene_w, float(rows * self.CMD_ROW_H),
        )
    def command_area_height(self) -> float:
        """Height the prompt and its feedback can ever take, in logical pixels.

        The **maximum**, not the current one: the log grows and shrinks as
        commands are run, and anything laying itself out around this -- the
        system-info panel, which is in the same corner -- would
        otherwise have to be told every time a line was printed, and would
        overlap the prompt in the window between the line appearing and the
        next relayout. `visible_log` is capped at `feedback`, so the ceiling is
        a constant and reserving it needs no upkeep.
        """
        line = self.command_line
        if not line.visible:
            return 0.0
        rows = max(int(getattr(line, "feedback", 0)), 0)
        return float(self.MARGIN + self.CMD_ROW_H * (1 + rows))
    def command_rect(self) -> Rect:
        """Where the prompt sits, for a host that wants to place a caret."""
        return self._cmd_rect
    # ── the command line ─────────────────────────────────────────────────
    def focus_field(self, field) -> None:
        """Give the caret to *field*, or take it away with ``None``.

        Taking the prompt's focus with it: two carets on screen is two places a
        keystroke could be going, and the user cannot tell which.
        """
        if field is not None:
            self.focus_command(False)
        self.focused_field = field
    def focus_command(self, focused: bool = True) -> None:
        """Give the prompt the keyboard, or take it away.

        Closing any open menu with it: a menu and a text cursor both claim the
        next keystroke, and the one that is drawn on top is not necessarily the
        one that would get it.
        """
        if focused:
            self.close_menus()
        self.command_line.set_focus(focused)
    def _cmd_cursor_at(self, x: float) -> int:
        """Character index under *x* on the prompt line.

        The prompt is drawn in the ``code`` face, whose letters are all as wide as
        each other, so this is division rather than a walk over glyph metrics.
        """
        advance = char_width(self.FONT_PT)
        origin = self._cmd_rect.x + self.MARGIN + advance * (len(PROMPT) + 1)
        return max(0, min(
            int(round((float(x) - origin) / max(advance, 1e-6))),
            len(self.command_line.text),
        ))
    def key_press(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        """Offer a key to the chrome. Returns whether it was consumed.

        Every host calls this before its own shortcuts, and the answer decides
        whether they run. Three things can take a key: an open menu takes
        Escape, a focused prompt takes everything, and an unfocused prompt takes
        Return -- which is how it gets focus without the mouse, and the only
        gesture a browser page can offer that costs nothing else.

        Parameters
        ----------
        key : int
            One of :mod:`emtk.keys`' constants, ``0`` for a key that only
            produces text.
        text : str
            The character produced, if any.
        modifiers : int
            A mask of :mod:`emtk.events`' ``*_MODIFIER`` values.
        """
        from emtk.keys import KEY_ENTER, KEY_ESCAPE, KEY_RETURN

        if key == KEY_ESCAPE and self._menus:
            self.close_menus()
            return True
        # Then the info panel. `help` fills it with something that covers most
        # of the viewport, and the only way to put it away was the command that
        # opened it -- so the reader had to leave the thing they were reading in
        # order to type. Escape is what every other panel here already answers
        # to, and it is what a reader tries first.
        #
        # After the menu and before the prompt: a menu drawn *over* the panel
        # must close first, and Escape must still be able to leave a focused
        # prompt rather than closing the panel behind it.
        if (key == KEY_ESCAPE and self.info_visible
                and self.focused_field is None and not self.command_line.focused):
            self.hide_info()
            return True
        # Then a floating window -- the Settings panel is one, and it had no way
        # to close from the keyboard at all. Topmost first, and only closable
        # ones: the object list and the mouse block are chrome, not dialogs.
        if key == KEY_ESCAPE and not self.command_line.focused:
            for win in reversed(self.windows):
                if win.visible and win.transient and not self._window_suppressed(win):
                    win.visible = False
                    self.persist_windows()
                    return True
        # A focused text field takes everything, exactly as the prompt does --
        # a search box with a caret in it must get the `r` that was typed
        # rather than the representation switching underneath.
        #
        # **Everything it consumes.** A field that declines a key must not
        # swallow it: this used to `return` the field's answer either way, so a
        # focused object that handled nothing was a black hole -- Return
        # stopped reaching the prompt and the command line could not be typed
        # into at all until something cleared the focus. Falling through is the
        # difference between "this field is not interested" and "nobody gets
        # this key", and only the first is ever what was meant.
        field = self.focused_field
        if field is not None:
            # A field hosted by a window body: every keystroke it takes is a
            # routed input, and the same rule as a press applies -- the body's
            # picture may change, the framework cannot know, the revision
            # moves. (The `ui_scale_field` is chrome, owned by no window.)
            for host in self.windows:
                if host.on_key is field:
                    host.body_revision = host.body_revision + 1
                    break
            if key == KEY_ESCAPE:
                self.focus_field(None)
                return True
            if field is self.ui_scale_field and key in (KEY_RETURN, KEY_ENTER):
                self._commit_ui_scale_field()
                return True
            try:
                if field.key(key, text, modifiers):
                    return True
            except Exception:
                logger.debug("text field refused a key", exc_info=True)
        if self.command_line.focused:
            return self.command_line.key(key, text, modifiers)
        if key in (KEY_RETURN, KEY_ENTER) and self.command_line.visible:
            self.focus_command(True)
            return True
        return False
    def _paint_prompt(self, p) -> None:
        """Draw the wizard's instruction, top-left of the scene, as PyMOL does.

        Not in the panel: the prompt says what to do *in the view* -- "pick a
        residue" -- and putting it in the corner where the panel is means
        looking away from the molecule to read it.
        """
        if not self.wizard_prompt:
            return
        # Below the top band (menu bar, toolbar, and sequence strip), not over it.
        y = self.top_band_height() + self.MARGIN
        lines = [str(line) for line in self.wizard_prompt]
        # On a ground of its own: the scene behind may be of any colour.
        width = max(self._text_w(line) for line in lines) + 2 * self.PAD
        boxes.fill(p, self.MARGIN, y, width, len(lines) * self.ROW_H + self.PAD,
                   palette.OVERLAY_BG, "frame_rounding")
        y += self.PAD * 0.5
        for line in lines:
            p.text(
                self.MARGIN + self.PAD, y, width, self.ROW_H,
                ALIGN_VCENTER | ALIGN_LEFT, line, palette.CMD_PROMPT_FG,
            )
            y += self.ROW_H
    def _paint_command(self, p) -> None:
        """Draw the feedback log and the prompt across the bottom of the scene.

        The caret is a filled rectangle rather than a glyph. A ``|`` sits inside
        a cell and reads as a character of the command; a block between two
        cells reads as a position, which is what it is -- and it needs nothing
        baked into the atlas.
        """
        if not self.command_line.visible:
            return
        line = self.command_line
        rect = self._cmd_rect
        if rect.w <= 0.0:
            return

        log = line.visible_log()
        box = self._cmd_log_rect
        # One ground from the first line of the log to the lower edge of the view, and the
        # prompt on it as a field.
        top = (box.y if log else rect.y) - self.PAD * 0.5
        p.fill_rect(rect.x, top, rect.w, float(self._height) - top, palette.OVERLAY_BG)
        inset = self.MARGIN * 0.5
        boxes.fill(p, rect.x + inset, rect.y, max(rect.w - 2 * inset, 1.0), rect.h,
                   style.FRAME_BG, "frame_rounding")
        with code_face(p):
            self._paint_command_text(p, rect, box, log)
    def _paint_command_text(self, p, rect, box, log) -> None:
        """The text of the command line, in the ``code`` face."""
        line = self.command_line
        for index, entry in enumerate(log):
            colour = {
                "echo": palette.CMD_ECHO_FG,
                "error": palette.CMD_ERROR_FG,
            }.get(entry.kind, palette.CMD_MESSAGE_FG)
            room = box.w - 2 * self.MARGIN
            p.text(
                box.x + self.MARGIN, box.y + index * self.CMD_ROW_H, room, float(self.CMD_ROW_H),
                ALIGN_VCENTER | ALIGN_LEFT, style.fit_text(p, entry.text, room), colour,
            )

        if not line.focused:
            p.text(
                rect.x + self.MARGIN, rect.y, rect.w - 2 * self.MARGIN, rect.h,
                ALIGN_VCENTER | ALIGN_LEFT, tr(HINT), palette.CMD_HINT_FG,
            )
            return

        x = rect.x + self.MARGIN
        p.text(x, rect.y, p.text_width(PROMPT), rect.h,
               ALIGN_VCENTER | ALIGN_LEFT, PROMPT, palette.CMD_PROMPT_FG)
        text_x = x + p.text_width(PROMPT + " ")
        p.text(
            text_x, rect.y, max(rect.w - text_x - self.MARGIN, 1.0), rect.h,
            ALIGN_VCENTER | ALIGN_LEFT, line.text, palette.CMD_TEXT_FG,
        )
        caret = text_x + p.text_width(line.text[: line.cursor])
        p.fill_rect(caret, rect.y + 2.0, 1.5, rect.h - 4.0, palette.CMD_CARET_FG)
    def _commit_ui_scale_field(self) -> None:
        """Apply the typed scale, if it is a number, and close the field.

        A value typed by hand is **not** snapped to the slider's ladder: the
        snapping exists because a drag cannot aim, and someone who typed 1.15
        meant 1.15.
        """
        text = self.ui_scale_field.text.strip()
        self.focus_field(None)
        try:
            value = float(text)
        except ValueError:
            return
        value = min(max(value, self.UI_SCALE_MIN), self.UI_SCALE_MAX)
        if self._run_command is None:
            self.set_ui_scale(value)
        else:
            self._run_command(f"set internal_gui_scale, {value}")
    def _set_ui_scale_from(self, x: float) -> None:
        """Set the chrome scale from a pointer position on the slider.

        Through the command layer, like every other control here: typing
        ``set internal_gui_scale, 1.2`` and dragging this have to end in the
        same place, and the slider draws whatever the setting says.

        Parameters
        ----------
        x : float
            Pointer position in viewport pixels.
        """
        rect = (getattr(self, "_ui_scale_track", None)
                or getattr(self, "_ui_scale_groove", None)
                or self._ui_scale_rect)
        if rect.w <= 0:
            return
        fraction = min(max((x - rect.x) / rect.w, 0.0), 1.0)
        value = self.UI_SCALE_MIN + fraction * (self.UI_SCALE_MAX - self.UI_SCALE_MIN)
        # Snap to a scale that draws on whole pixels; see `UI_SCALE_STEPS`.
        value = self.snap_ui_scale(value)
        if abs(value - float(self.ui_scale)) < 5e-3:
            return
        if self._run_command is None:
            self.set_ui_scale(value)
            return
        self._run_command(f"set internal_gui_scale, {value}")
    def drag_ui_scale(self, x: float) -> bool:
        """Continue a slider drag. Returns whether it is active."""
        if not self._dragging_ui_scale:
            return False
        self._set_ui_scale_from(x)
        return True
    @classmethod
    def snap_ui_scale(cls, value: float) -> float:
        """The nearest scale that draws text on whole pixels.

        Parameters
        ----------
        value : float
            A scale, typically from a slider position.

        Returns
        -------
        float
            The closest entry of :data:`UI_SCALE_STEPS`.
        """
        value = min(max(float(value), cls.UI_SCALE_MIN), cls.UI_SCALE_MAX)
        return min(cls.UI_SCALE_STEPS, key=lambda step: abs(step - value))
    @classmethod
    def suggest_ui_scale(cls, pixel_ratio: float = 1.0) -> float:
        """A starting scale for this display.

        The chrome is already drawn at the device pixel ratio, so on a HiDPI
        screen the *effective* magnification is ``pixel_ratio * ui_scale``. Text
        is crisp when that lands on a whole number, so the answer is the scale
        that makes it so -- 1.0 on an ordinary display, and on a fractional
        ratio (1.5, say) the scale that brings the product back to an integer
        rather than leaving every glyph resampled.

        Parameters
        ----------
        pixel_ratio : float, optional
            Device pixels per logical pixel, from the canvas.

        Returns
        -------
        float
            A scale from :data:`UI_SCALE_STEPS`.
        """
        ratio = float(pixel_ratio) if pixel_ratio and pixel_ratio > 0 else 1.0
        if abs(ratio - round(ratio)) < 1e-3:
            return 1.0          # already whole: 1.0 keeps the baked size
        target = round(ratio) / ratio
        return cls.snap_ui_scale(target)
    def set_ui_scale(self, scale: float) -> float:
        """Scale the whole chrome -- text and the boxes around it.

        Parameters
        ----------
        scale : float
            Multiplier on the class' own lengths. Clamped to a range that
            stays legible at one end and leaves room for the scene at the
            other.

        Returns
        -------
        float
            The scale actually applied.
        """
        scale = min(max(float(scale), self.UI_SCALE_MIN), self.UI_SCALE_MAX)
        if scale == getattr(self, "ui_scale", None):
            return scale
        self.ui_scale = scale
        cls = type(self)
        for name in self.SCALED_LENGTHS:
            base = getattr(cls, name, None)
            if base is None:
                continue
            # `MENU_SCROLL_PX` is a float and `ROW_H` an int; keeping each
            # one's own type matters, because a fractional row height puts
            # every row below the first on a half pixel. `FONT_PT` is the
            # exception and stays fractional: it is what `char_width` divides
            # by, so rounding it there would budget boxes for text of a size
            # nothing draws.
            value = base * scale
            keep_int = isinstance(base, int) and name != "FONT_PT"
            setattr(self, name, int(round(value)) if keep_int else float(value))
        self._menus = []
        return scale
