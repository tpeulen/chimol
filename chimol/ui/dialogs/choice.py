"""A question with labelled answers, drawn in the viewport -- no toolkit dialog.

The in-viewport counterpart of a message box with custom buttons ("Use the new
defaults / Keep mine"), a tick box ("Don't ask again") and folded details. The
question is a :class:`~chimol.ui.gui.GuiWindow` body like the file dialog: one
code path every host can render.

It is not modal -- nothing in the viewport is -- so the answer arrives through
``on_answer`` rather than a return value. Escape answers ``None``, which callers
treat as "change nothing", the same as dismissing a message box; the window has
no ``x``, because hiding it that way would leave the question unanswered.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

from emtk import boxes, style
from emtk.painter import ALIGN_LEFT, ALIGN_VCENTER

from chimol.i18n import tr

from .. import palette, parts
from ..gui import GuiWindow, Rect, text_width
from ..gui import _wrap_lines as wrap

__all__ = ["Answer", "ChoiceDialog", "open_choice_dialog"]

ROW_H = 15.0
PAD = 8.0
#: The tick box's side.
BOX = 11.0
#: The room the buttons leave for the window's grip, which takes the pointer in the corner.
GRIP = 12.0


class Answer(NamedTuple):
    """What was answered: the option's key (``None`` when dismissed) and the tick box."""

    key: str | None
    checked: bool


def _bold_width(text: str) -> float:
    """The width of the question, which is set bold: a little more than the plain text."""
    return text_width(text) * 1.08


class ChoiceDialog:
    """The contents of a question window.

    Parameters
    ----------
    message : str
        The question, in one or two sentences.
    options : mapping or sequence of (key, label)
        The answers, in order, as buttons. Keys are what ``on_answer`` reports;
        labels are shown (translated where they are passed in).
    default : str, optional
        The answer Enter gives, drawn as the main button.
    informative : str, optional
        Second-tier text below the question.
    detail : str, optional
        Longer text folded behind a *Details* button (the list of what differs).
    checkbox : str, optional
        Label of a tick box reported with the answer ("Don't ask again").
    checkbox_default : bool
        Its initial state.
    on_answer : callable, optional
        ``(Answer) -> None``, called once, when a button is pressed or the
        window is dismissed.
    """

    def __init__(
        self,
        message: str,
        options,
        *,
        default: str | None = None,
        informative: str = "",
        detail: str = "",
        checkbox: str = "",
        checkbox_default: bool = False,
        on_answer: Callable[[Answer], None] | None = None,
    ) -> None:
        items = options.items() if hasattr(options, "items") else options
        self.options: list[tuple[str, str]] = [(str(k), str(v)) for k, v in items]
        self.message = str(message)
        self.default = default
        self.informative = str(informative or "")
        self.detail = str(detail or "")
        self.checkbox = str(checkbox or "")
        self.checked = bool(checkbox_default)
        self.show_detail = False
        self.on_answer = on_answer
        #: The answer once given; ``None`` while the question is open.
        self.answer: Answer | None = None
        self.hover: str | None = None
        self._boxes: dict[str, Rect] = {}
        self._closer: Callable[[], None] | None = None
        self._touch: Callable[[], None] = lambda: None

    # -- answering -----------------------------------------------------------

    def choose(self, key: str | None) -> Answer:
        """Answer with *key* (``None``: dismissed), report it once and close."""
        if self.answer is None:
            self.answer = Answer(key, self.checked)
            if self.on_answer is not None:
                self.on_answer(self.answer)
        self._close()
        return self.answer

    def toggle_checkbox(self) -> bool:
        """Flip the tick box; returns its new state."""
        self.checked = not self.checked
        self._touch()
        return self.checked

    def toggle_detail(self) -> bool:
        """Fold or unfold the details; returns whether they are shown."""
        self.show_detail = not self.show_detail
        self._touch()
        return self.show_detail

    # -- layout, paint, input ------------------------------------------------

    def _text_lines(self, width: float) -> tuple[list[str], list[str], list[str]]:
        room = width - 2 * PAD
        message = wrap(self.message, room, _bold_width)
        informative = wrap(self.informative, room, text_width) if self.informative else []
        detail = (
            [ln for ln in self.detail.split("\n")] if (self.detail and self.show_detail) else []
        )
        return message, informative, detail

    def preferred_height(self, width: float) -> float:
        """The body height that fits everything at *width* (the window adds its title bar)."""
        message, informative, detail = self._text_lines(width)
        rows = len(message) + len(informative) + (1 if informative else 0)
        height = PAD + rows * ROW_H + PAD
        if self.checkbox:
            height += ROW_H + PAD
        height += ROW_H + 4.0 + PAD  # the button row
        if detail:
            # the detail box's frame sits 2 px outside its rows
            height += len(detail) * ROW_H + PAD + 4.0
        return height

    def _button_width(self, label: str) -> float:
        return max(text_width(label) + 24.0, 56.0)

    def layout(self, rect: Rect) -> dict[str, Rect]:
        """Compute every box the paint and the press handler share."""
        self._boxes.clear()
        message, informative, detail = self._text_lines(rect.w)
        y = rect.y + PAD
        self._boxes["message"] = Rect(rect.x + PAD, y, rect.w - 2 * PAD, len(message) * ROW_H)
        y += len(message) * ROW_H
        if informative:
            y += ROW_H * 0.5
            self._boxes["informative"] = Rect(
                rect.x + PAD, y, rect.w - 2 * PAD, len(informative) * ROW_H
            )
            y += len(informative) * ROW_H + ROW_H * 0.5
        y += PAD
        if self.checkbox:
            width = BOX + 6.0 + text_width(tr(self.checkbox))
            self._boxes["checkbox"] = Rect(rect.x + PAD, y, width, ROW_H)
            y += ROW_H + PAD
        x = rect.x + rect.w - PAD - GRIP
        for key, label in reversed(self.options):
            w = self._button_width(tr(label))
            x -= w
            self._boxes[f"option:{key}"] = Rect(x, y, w, ROW_H + 4.0)
            x -= PAD
        if self.detail:
            label = self._detail_label()
            self._boxes["details"] = Rect(rect.x + PAD, y, self._button_width(label), ROW_H + 4.0)
        y += ROW_H + 4.0 + PAD
        if detail:
            self._boxes["detail"] = Rect(rect.x + PAD, y, rect.w - 2 * PAD, len(detail) * ROW_H)
        return dict(self._boxes)

    def _detail_label(self) -> str:
        return tr("Hide details") if self.show_detail else tr("Show details")

    def paint(self, p, rect: Rect, gui=None) -> None:
        """Draw the question into the window body *rect*."""
        self.layout(rect)
        message, informative, detail = self._text_lines(rect.w)

        def lines(box: Rect, rows: list[str], colour, bold=False) -> None:
            for i, row in enumerate(rows):
                p.text(box.x, box.y + i * ROW_H, box.w, ROW_H,
                       ALIGN_VCENTER | ALIGN_LEFT, row, colour, bold)

        lines(self._boxes["message"], message, palette.WINDOW_FG, True)
        if "informative" in self._boxes:
            lines(self._boxes["informative"], informative, palette.WINDOW_DIM_FG)
        tick = self._boxes.get("checkbox")
        if tick is not None:
            top = tick.y + (ROW_H - BOX) / 2.0
            parts.check_box(p, tick.x, top, BOX, self.checked)
            p.text(tick.x + BOX + 6.0, tick.y, tick.w - BOX - 6.0, ROW_H,
                   ALIGN_VCENTER | ALIGN_LEFT, tr(self.checkbox), palette.WINDOW_FG)
        buttons = [(f"option:{key}", tr(label)) for key, label in self.options]
        if self.detail:
            buttons.append(("details", self._detail_label()))
        for name, label in buttons:
            box = self._boxes[name]
            parts.button(p, box.x, box.y, box.w, box.h, label, hovered=self.hover == name,
                         primary=name == f"option:{self.default}")
        if "detail" in self._boxes:
            box = self._boxes["detail"]
            boxes.frame(p, box.x - 2.0, box.y - 2.0, box.w + 4.0, box.h + 4.0,
                        style.BORDER, style.FRAME_BG)
            lines(Rect(box.x + 2.0, box.y, box.w - 4.0, box.h),
                  [style.fit_text(p, row, box.w - 4.0) for row in detail], palette.WINDOW_FG)

    def hit(self, x: float, y: float) -> str | None:
        """The name of the control at ``(x, y)`` of the last layout, or ``None``."""
        for name, box in self._boxes.items():
            if name.startswith("option:") or name in ("checkbox", "details"):
                if box.contains(x, y):
                    return name
        return None

    def press(self, x: float, y: float, rect: Rect, gui=None, double: bool = False) -> bool:
        """Handle a press in the body. A press on the question is always consumed."""
        self.layout(rect)
        name = self.hit(x, y)
        if name == "checkbox":
            self.toggle_checkbox()
        elif name == "details":
            self.toggle_detail()
        elif name is not None:
            self.choose(name.split(":", 1)[1])
        self._touch()
        return True

    def hover_at(self, x: float, y: float, rect: Rect) -> bool:
        """The button under the pointer lights up; returns whether that changed."""
        self.layout(rect)
        hover = self.hit(x, y)
        if hover == self.hover:
            return False
        self.hover = hover
        self._touch()
        return True

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        """Enter answers with the default, Escape dismisses, Space ticks the box."""
        from emtk.keys import KEY_ENTER, KEY_ESCAPE, KEY_RETURN, KEY_SPACE

        if key in (KEY_RETURN, KEY_ENTER):
            if self.default is not None:
                self.choose(self.default)
            return True
        if key == KEY_ESCAPE:
            self.choose(None)
            return True
        if key == KEY_SPACE and self.checkbox:
            self.toggle_checkbox()
            return True
        return False

    def wants_keys(self) -> bool:
        """Enter, Escape and Space have somewhere to go."""
        return True

    def _close(self) -> None:
        if self._closer is not None:
            try:
                self._closer()
            except Exception:  # noqa: BLE001 - the window may already be gone
                pass


def open_choice_dialog(
    gui,
    title: str,
    message: str,
    options,
    *,
    key: str = "choice_dialog",
    width: float = 460.0,
    view_width: float | None = None,
    **dialog_options,
) -> ChoiceDialog:
    """Ask a question in a window on *gui*; the answer goes to ``on_answer``.

    Parameters
    ----------
    gui : chimol.ui.gui.InternalGui
        The chrome to open the window on.
    title : str
        The window's title (shown as given; translate before passing).
    message, options
        As :class:`ChoiceDialog`.
    key : str
        The window's identity: asking again with the same key replaces the
        question rather than stacking a second window.
    width : float
        The window's width in logical pixels; the height follows the text.
    view_width : float, optional
        The viewport's width, to centre the window in. The chrome's own width
        when omitted -- which is zero before its first frame, so a host asking
        at start-up passes its canvas width.
    **dialog_options
        ``default``, ``informative``, ``detail``, ``checkbox``,
        ``checkbox_default``, ``on_answer`` -- as :class:`ChoiceDialog`.

    Returns
    -------
    ChoiceDialog
        The question now showing.
    """
    dialog = ChoiceDialog(message, options, **dialog_options)
    win = gui.window(key)
    if win is None:
        view_w = float(view_width or getattr(gui, "_width", 0) or 0)
        x = max((view_w - width) / 2.0, 20.0) if view_w else 60.0
        win = GuiWindow(key=key, title=title, x=x, y=80.0, w=width, h=200.0)
        gui.add_window(win)

    def body(painter, rect: Rect) -> None:
        dialog.paint(painter, rect, gui)
        # The details unfolding changes the height the window needs.
        wanted = dialog.preferred_height(rect.w) + (win.h - rect.h)
        if abs(wanted - win.h) > 0.5:
            win.h = wanted
            win.desired_h = wanted

    def on_press(x: float, y: float, rect: Rect) -> bool:
        return dialog.press(x, y, rect, gui)

    def on_hover(x: float, y: float, rect: Rect) -> bool:
        return dialog.hover_at(x, y, rect)

    win.title = title
    win.body = body
    win.on_press = on_press
    win.on_hover = on_hover
    win.on_key = dialog
    win.collapsed = False
    win.visible = True
    # Not transient: a stray click on the molecule must not answer the
    # question. Not closable either: the title bar's x would hide the window
    # without an answer (the chrome has no close callback), so the way out
    # without choosing is Escape, which answers None.
    win.transient = False
    win.closable = False
    win.h = dialog.preferred_height(width) + float(getattr(gui, "WINDOW_TITLE_H", 20.0))
    win.desired_h = win.h

    def _closed() -> None:
        win.visible = False

    dialog._closer = _closed

    def _bump() -> None:
        win.body_revision = win.body_revision + 1

    dialog._touch = _bump
    _bump()
    gui.raise_window(key)
    return dialog
