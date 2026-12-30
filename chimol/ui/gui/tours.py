"""InternalGui: the tours methods (a mixin; see gui.py)."""
from __future__ import annotations

from chimol.i18n import tr

from ._common import (  # noqa: F401
    ALIGN_LEFT,
    ALIGN_VCENTER,
    Rect,
    _tour_lines,
    char_width,
    code_face,
    logger,
)
from emtk import boxes

from .. import palette, parts
from ._surface import Base


class ToursMixin(Base):
    # ------------------------------------------------------------------ #
    # Guided tours
    # ------------------------------------------------------------------ #
    def start_tour(self, tour) -> None:
        """Begin a guided tour (see :mod:`chimol.ui.tours`)."""
        self.tour = tour
        self._run_tour_setup()
    def _run_tour_setup(self) -> None:
        """Put on screen what the current step is about.

        A step's `setup` is not the action it teaches -- that is `run`, and the
        user presses it. This is the panel or window the step *describes*, and
        without it the step rings nothing and talks about something that is not
        there.
        """
        if self.tour is None or self._run_command is None:
            return
        step = self.tour.current
        setup = getattr(step, "setup", "") if step is not None else ""
        if not setup:
            return
        try:
            self._run_command(setup)
        except Exception:  # noqa: BLE001 - a step that cannot set up still reads
            logger.debug("tour setup %r failed", setup, exc_info=True)
    def end_tour(self) -> None:
        """Stop the running tour and clear its rectangles.

        The rectangles matter as much as the tour: they are hit-tested, and a
        bubble that is no longer drawn but still claims its area would swallow
        clicks on the chrome underneath it.
        """
        self.tour = None
        self._tour_rect = Rect(0, 0, 0, 0)
        self._tour_next_rect = Rect(0, 0, 0, 0)
        self._tour_close_rect = Rect(0, 0, 0, 0)
        self._tour_target = Rect(0, 0, 0, 0)
    def advance_tour(self) -> None:
        """Move on: run the step's command if it has one, else just step.

        A waiting step's button **runs the command** rather than skipping it.
        The tour's rule -- never press the control on the user's behalf --
        is about the *ringed control*, which still has to be found and pressed.
        It was never about making someone retype a line of text they can read
        on screen, and treating those the same made the tour tedious in exactly
        the place it should have been easy.

        What is run goes through the ordinary command path, so it is echoed at
        the prompt like anything else, and the step advances because the
        command ran -- not because a button was pressed. One rule, whichever
        route was taken.
        """
        if self.tour is None:
            return
        step = self.tour.current
        if step is not None and step.waits and self._run_command is not None:
            try:
                self._run_command(step.command)
            except Exception:  # noqa: BLE001 - a failed step must not kill the tour
                logger.debug("tour step %r failed", step.command, exc_info=True)
            # `observe` moves the tour when the command runs, so a successful
            # one has already advanced by here. Falling through would skip the
            # step after it.
            if self.tour is None or self.tour.current is not step:
                return
        self.tour.advance()
        if self.tour is not None and self.tour.finished:
            self.end_tour()
        else:
            self._run_tour_setup()
    def observe_command(self, line: str) -> bool:
        """Tell the running tour that *line* was executed.

        Returns
        -------
        bool
            Whether it advanced the tour, so a caller can redraw.
        """
        if self.tour is None:
            return False
        moved = self.tour.observe(line)
        if moved:
            if self.tour.finished:
                self.end_tour()
            else:
                self._run_tour_setup()
        return moved
    def tour_target_rect(self, target: dict) -> "Rect":
        """The painted control a tour step points at.

        The vocabulary, and it is deliberately small -- a tour that can point
        anywhere is a tour nobody can read:

        ``{}``
            nothing in particular; the bubble is centred.
        ``{"menu": "File"}``
            a menu-bar title.
        ``{"toolbar": "Ray"}``
            a toolbar button, matched on its label.
        ``{"command": true}``
            the command prompt, which is where most steps point because most
            of this viewer is reached by typing.
        ``{"wizard": true}``
            the running wizard's panel, under the object list. Only when a
            wizard is running: the rows are not there otherwise.
        ``{"object": "148l"}``
            a row of the object list, matched on its name.
        ``{"window": "density"}``
            a window drawn in the viewport, by key -- ``density``, ``objects``,
            ``mouse``, ``history``, ``settings``. Only when it is **open**: a
            step that rings a window nobody opened points at nothing, so the
            step should open it (through ``run``) before pointing at it.
        ``{"movie": true}``
            the playback transport.
        ``{"sequence": true}``
            the sequence strip.

        An unresolvable target returns an empty rectangle rather than raising:
        a chrome piece may simply be switched off (`show_toolbar`), and a tour
        that died because a panel was hidden would be worse than one that
        points at nothing for a step.
        """
        empty = Rect(0, 0, 0, 0)
        if not target:
            return empty
        try:
            name = str(target.get("menu", "")).strip().lower()
            if name:
                for rect, title, *_rest in self._menubar_rects:
                    if str(title).strip().lower() == name:
                        return rect
                return empty

            label = str(target.get("toolbar", "")).strip().lower()
            if label:
                for rect, button, *_rest in self._toolbar_rects:
                    if label in str(button).strip().lower():
                        return rect
                return empty

            key = str(target.get("window", "")).strip().lower()
            control = str(target.get("control", "")).strip()
            if key and control:
                # A control *inside* a window: the panel says where it drew
                # it (`control_rect(name)`), so a tour can ring one button of
                # a form rather than the whole window around it.
                win = next((w for w in self.windows
                            if str(getattr(w, "key", "")).strip().lower() == key), None)
                panel = (getattr(self, "panels", None) or {}).get(getattr(win, "key", None))
                locate = getattr(panel, "control_rect", None)
                box = locate(control) if callable(locate) and getattr(win, "visible", False) else None
                return Rect(*box) if box else empty
            if key:
                for win in self.windows:
                    if str(getattr(win, "key", "")).strip().lower() == key:
                        return (
                            Rect(win.x, win.y, win.w, win.h)
                            if getattr(win, "visible", False)
                            else empty
                        )
                return empty

            if target.get("command"):
                return self._cmd_rect
            if target.get("wizard"):
                return self._wizard_rect
            if target.get("movie"):
                return self._timeline_track
            if target.get("sequence"):
                return self._seq_strip

            wanted = str(target.get("object", "")).strip().lower()
            if wanted:
                for index, row in enumerate(self.rows):
                    if str(getattr(row, "name", "")).strip().lower() == wanted:
                        if index < len(self._row_rects):
                            return self._row_rects[index]
                return empty
        except Exception:  # noqa: BLE001 - a tour must never break a frame
            return empty
        return empty
    def _paint_tour(self, p) -> None:
        """The guided tour: a ring around the control, and a bubble beside it.

        The ring is the whole point. A bubble alone is a slideshow -- it can be
        read from top to bottom without ever finding the control it describes,
        which is the thing someone actually needs to learn. So the target is
        resolved *here*, at paint time, against rectangles that were laid out
        this frame: the chrome may have been resized, the panel scrolled, or a
        window dragged since the step began.
        """
        tour = self.tour
        step = None if tour is None else tour.current
        if step is None:
            self._tour_rect = Rect(0, 0, 0, 0)
            self._tour_next_rect = Rect(0, 0, 0, 0)
            self._tour_close_rect = Rect(0, 0, 0, 0)
            self._tour_target = Rect(0, 0, 0, 0)
            return

        target = self.tour_target_rect(step.target)
        self._tour_target = target
        if target.w > 0.0 and target.h > 0.0:
            # Two rings rather than one: at this line width a single rectangle
            # against the chrome's own borders reads as a border. Two, with a
            # gap, reads as a marker.
            for inset in (-3.0, -1.0):
                boxes.outline(
                    p, target.x + inset, target.y + inset,
                    target.w - 2 * inset, target.h - 2 * inset,
                    palette.TOUR_RING, "frame_rounding",
                )

        row = float(self.CMD_ROW_H)
        room = self.TOOLTIP_EM * self.FONT_PT
        # `(text, colour, is_code)`. A command is wrapped on its own so it is
        # never split across a line break -- half a command is not a command,
        # and the reader has to be able to copy it in one go.
        lines: list[tuple[str, tuple, bool]] = [(tr(step.title), palette.TOUR_TITLE_FG, False)]
        lines.extend(_tour_lines(tr(step.text) if step.text else "", room,
                                 palette.TOUR_FG, self._text_w))
        if step.waits:
            lines.append(("", palette.TOUR_FG, False))
            lines.extend(_tour_lines(step.prompt(), room, palette.TOUR_DIM_FG, self._text_w))

        counter = f"{tour.index + 1} / {len(tour.steps)}"
        # `Next` is absent while a step waits -- see below -- and `Run` takes its place.
        label = tr("Run") if step.waits else tr("Next")
        next_w, close_w = (self._text_w(text) + 4 * self.MENU_PAD
                           for text in (label, tr("Close")))
        char_w = char_width(self.FONT_PT)

        def line_width(text: str, is_code: bool) -> float:
            return len(text) * char_w + 8.0 if is_code else self._text_w(text)

        width = max(
            max((line_width(text, is_code) for text, _c, is_code in lines), default=0.0),
            self._text_w(counter) + 2 * self.PAD + next_w + 4.0 + close_w,
        ) + 4 * self.PAD
        height = (len(lines) + 1.6) * row + 3 * self.PAD

        bx, by = self._tour_bubble_at(target, width, height)
        self._tour_rect = Rect(bx, by, width, height)

        boxes.popup(p, bx, by, width, height, palette.TOUR_RING, palette.TOUR_BG)
        left = bx + 2 * self.PAD
        for index, (text, colour, is_code) in enumerate(lines):
            if not text:
                continue
            line_y = by + 1.5 * self.PAD + index * row
            if is_code:
                # A strip behind it, the width of the command rather than of
                # the bubble: the eye finds a short block faster than a colour.
                boxes.fill(p, left, line_y, line_width(text, True), row - 1.0,
                           palette.TOUR_CODE_BG, "row_rounding")
                with code_face(p):
                    p.text(left + 4.0, line_y, width - 4 * self.PAD, row - 1.0,
                           ALIGN_VCENTER | ALIGN_LEFT, text, palette.TOUR_CODE_FG)
                continue
            p.text(left, line_y, width - 4 * self.PAD, row,
                   ALIGN_VCENTER | ALIGN_LEFT, text, colour, bold=index == 0)

        # The controls. `Next` is absent while a step waits: offering it would
        # be offering to skip the one action the step exists to teach, and
        # `Close` is always there so waiting is never a trap.
        button_h = row + 2.0
        button_y = by + height - button_h - 1.5 * self.PAD
        p.text(
            left, button_y, width - 4 * self.PAD, button_h,
            ALIGN_VCENTER | ALIGN_LEFT, counter, palette.TOUR_DIM_FG,
        )
        close_x = bx + width - close_w - 2 * self.PAD
        self._tour_close_rect = Rect(close_x, button_y, close_w, button_h)
        over = self._hover.key if self._hover.kind == "tour" else ""
        parts.button(p, close_x, button_y, close_w, button_h, tr("Close"),
                     hovered=over == "close")

        # A waiting step gets a button too, and it **runs the command**. The
        # first design refused to: someone who watched a button being pressed
        # has not learned where it is. That holds for a *control* the step is
        # pointing at, and not for a line of text somebody would otherwise
        # retype from a screenshot -- so the ringed control still has to be
        # pressed by hand, and a step whose instruction is "type this" offers
        # to type it. What it runs is echoed at the prompt like any command,
        # which is where the reading happens.
        next_x = close_x - next_w - 4.0
        self._tour_next_rect = Rect(next_x, button_y, next_w, button_h)
        parts.button(p, next_x, button_y, next_w, button_h, label, primary=True,
                     hovered=over == "next")
    def _tour_bubble_at(self, target, width: float, height: float):
        """Where to put the tour's bubble so it never covers its own target.

        The first version put the bubble to the right of the ring, or to the
        left when there was no room, and clamped it into the viewport. That is
        right for a small control and wrong for a wide one: the command prompt
        spans the whole width, so neither side fits, the clamp put the bubble
        back over the prompt -- and the step it was covering said *type this at
        the prompt*. A tour that hides the control it is talking about is worse
        than no tour, because the user cannot even see what they are being
        asked to do.

        So all four sides are tried, and a placement is only accepted if it
        clears the target completely. Above and below are what save the wide
        controls; right and left are preferred for the narrow ones because a
        bubble beside a button reads as attached to it.

        Returns
        -------
        tuple of float
            The bubble's top-left corner.
        """
        pad = 12.0
        edge = 4.0
        right = float(self._width) - width - edge
        bottom = float(self._height) - height - edge

        if target.w <= 0.0 or target.h <= 0.0:
            return (0.5 * (float(self._width) - width),
                    0.5 * (float(self._height) - height))

        def clamp(x, y):
            return (min(max(x, edge), max(right, edge)),
                    min(max(y, edge), max(bottom, edge)))

        def clears(x, y):
            """Whether the bubble at (x, y) misses the target entirely."""
            return (
                x + width <= target.x
                or x >= target.x + target.w
                or y + height <= target.y
                or y >= target.y + target.h
            )

        # Beside first, then above or below. A press on the ringed control has
        # to stay reachable, so overlapping is never traded for tidiness.
        beside_y = min(max(target.y - self.CMD_ROW_H, edge), max(bottom, edge))
        candidates = [
            (target.x + target.w + pad, beside_y),
            (target.x - width - pad, beside_y),
            (min(max(target.x, edge), max(right, edge)),
             target.y + target.h + pad),
            (min(max(target.x, edge), max(right, edge)),
             target.y - height - pad),
        ]
        for x, y in candidates:
            if edge <= x <= right and edge <= y <= bottom and clears(x, y):
                return (x, y)

        # Nothing fits cleanly -- a target as large as the viewport. Take the
        # placement that overlaps least, still clamped on screen.
        def overlap(x, y):
            x, y = clamp(x, y)
            wide = max(0.0, min(x + width, target.x + target.w) - max(x, target.x))
            tall = max(0.0, min(y + height, target.y + target.h) - max(y, target.y))
            return wide * tall

        return clamp(*min(candidates, key=lambda c: overlap(*c)))
