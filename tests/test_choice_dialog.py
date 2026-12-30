"""The in-viewport question window and the display-defaults offer it asks.

The question is a chrome window every host draws, so it is proved two
ways: on a recording painter (what it draws, what a press does) and on the
offscreen canvas, with the host's real pointer events against the rendered
chrome, the way a person answers it.
"""
from __future__ import annotations

import json

import pytest

from chimol.ui.dialogs.choice import Answer, ChoiceDialog, wrap
from chimol.ui.gui import Rect

_BODY = Rect(0.0, 0.0, 460.0, 220.0)


class _Painter:
    """Records text and boxes, which is what the question is made of."""

    def __init__(self):
        self.texts = []

    def fill_rect(self, *a, **k):
        pass

    def stroke_rect(self, *a, **k):
        pass

    def fill_triangle(self, *a, **k):
        pass

    def text(self, x, y, w, h, align, string, colour, *a, **k):
        self.texts.append(str(string))

    def text_width(self, string):
        return len(string) * 7.0


def _dialog(**kwargs):
    answers = []
    options = dict(
        default="keep",
        informative="Settings you changed on purpose are worth keeping.",
        detail="metaball.sigma_factor: 3.0 -> 4.0",
        checkbox="Don't ask again",
        on_answer=answers.append,
    )
    options.update(kwargs)
    dialog = ChoiceDialog(
        "1 display setting differs.", {"update": "Use the new defaults", "keep": "Keep mine"},
        **options,
    )
    return dialog, answers


def _centre(box):
    return box.x + box.w / 2.0, box.y + box.h / 2.0


def test_every_part_of_the_question_is_drawn():
    dialog, _ = _dialog()
    painter = _Painter()
    dialog.paint(painter, _BODY)
    drawn = " | ".join(painter.texts)
    for part in ("1 display setting differs.", "worth keeping", "Don't ask again",
                 "Use the new defaults", "Keep mine", "Show details"):
        assert part in drawn, part
    assert "sigma_factor" not in drawn, "the details are folded until asked for"


def test_details_unfold_and_the_window_grows():
    dialog, _ = _dialog()
    folded = dialog.preferred_height(_BODY.w)
    dialog.layout(_BODY)
    dialog.press(*_centre(dialog._boxes["details"]), _BODY)
    assert dialog.show_detail
    painter = _Painter()
    dialog.paint(painter, _BODY)
    assert any("sigma_factor" in t for t in painter.texts)
    assert "Hide details" in painter.texts
    assert dialog.preferred_height(_BODY.w) > folded


def test_a_button_answers_once_with_the_tick_box():
    dialog, answers = _dialog()
    dialog.layout(_BODY)
    dialog.press(*_centre(dialog._boxes["checkbox"]), _BODY)
    dialog.press(*_centre(dialog._boxes["option:keep"]), _BODY)
    dialog.press(*_centre(dialog._boxes["option:update"]), _BODY)
    assert answers == [Answer("keep", True)]


def test_enter_is_the_default_and_escape_dismisses():
    from emtk.keys import KEY_ESCAPE, KEY_RETURN

    dialog, answers = _dialog()
    assert dialog.key(KEY_RETURN)
    assert answers == [Answer("keep", False)]
    dialog, answers = _dialog()
    assert dialog.key(KEY_ESCAPE)
    assert answers == [Answer(None, False)]


def test_wrapping_keeps_every_word_and_respects_the_width():
    text = "Settings you changed on purpose are worth keeping and a verylongwordthatdoesnotfit"
    lines = wrap(text, 20)
    assert all(len(line) <= 20 for line in lines)
    assert "".join(lines).replace(" ", "") == text.replace(" ", "")


# -- the display-defaults offer ------------------------------------------- #

@pytest.fixture
def settings(tmp_path, monkeypatch):
    """A scratch settings folder whose file differs from the package in one value."""
    from chimol.core.settings import config

    snapshot = json.loads(json.dumps(config._DISPLAY_CONFIG))
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    shipped = json.loads(config.get_package_display_config_path().read_text(encoding="utf-8"))
    mine = json.loads(json.dumps(shipped))
    mine["metaball"]["sigma_factor"] = 3.0
    (tmp_path / "chimol_display.json").write_text(json.dumps(mine), encoding="utf-8")
    yield tmp_path
    config._merge_in_place(config._DISPLAY_CONFIG, snapshot)


def test_nothing_is_asked_when_nothing_differs(tmp_path, monkeypatch):
    from chimol.ui.dialogs.display_defaults import offer_package_display_defaults
    from chimol.ui.gui import InternalGui

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    assert offer_package_display_defaults(InternalGui()) is None


def test_the_offer_lists_what_differs_and_adopts_on_update(settings):
    from chimol.core.settings import config
    from chimol.ui.dialogs.display_defaults import WINDOW_KEY, offer_package_display_defaults
    from chimol.ui.gui import InternalGui

    gui = InternalGui()
    said = []
    dialog = offer_package_display_defaults(gui, on_status=said.append)
    assert dialog is not None and gui.window(WINDOW_KEY).visible
    assert "metaball.sigma_factor: 3.0 -> " in dialog.detail
    assert "1 display setting differs" in dialog.message
    dialog.choose("update")
    assert config.diff_against_package() == {}
    assert said == ["Adopted 1 display default from this version"]
    assert not gui.window(WINDOW_KEY).visible


def test_keep_with_the_tick_stops_the_asking(settings):
    from chimol.core.settings import config
    from chimol.ui.dialogs.display_defaults import offer_package_display_defaults
    from chimol.ui.gui import InternalGui

    gui = InternalGui()
    dialog = offer_package_display_defaults(gui)
    dialog.toggle_checkbox()
    dialog.choose("keep")
    assert "metaball.sigma_factor" in config.diff_against_package()
    assert config.get_update_prompt_enabled() is False
    assert offer_package_display_defaults(gui) is None


# -- on the canvas: answered with the pointer ------------------------------ #

def test_the_question_is_answered_with_the_pointer_on_the_canvas(settings):
    pytest.importorskip("wgpu")
    from emtk.events import LEFT_BUTTON

    from chimol.core.settings import config
    from chimol.hosts.native.app import ChimolApp
    from chimol.ui.dialogs.display_defaults import WINDOW_KEY

    app = ChimolApp(backend="offscreen", size=(1000, 700))
    try:
        dialog = app.offer_display_defaults()
        assert dialog is not None
        app.renderer._chrome_quads()  # one frame: the window is laid out and painted
        gui = app.renderer._internal_gui
        assert gui.window(WINDOW_KEY).visible
        for name in ("checkbox", "option:update"):
            x, y = _centre(dialog._boxes[name])
            assert app.renderer.on_pointer_press(x, y, LEFT_BUTTON)
            app.renderer.on_pointer_release(x, y, LEFT_BUTTON)
            app.renderer._chrome_quads()
        assert dialog.answer == Answer("update", True)
        assert config.diff_against_package() == {}
        assert config.get_update_prompt_enabled() is False
        assert not gui.window(WINDOW_KEY).visible
    finally:
        app.close()
