"""An object that is added between the layout and the drawing of a frame does not cost the frame.

The list then has one row more than rectangles. Drawing it raised an IndexError, and nothing of that
frame reached the window. The new row is drawn after the next layout.
"""
from __future__ import annotations

import pytest

from chimol.ui.gui import GuiRow, InternalGui


class _Painter:
    """Notes the texts; every other call is accepted."""

    def __init__(self):
        self.texts: list[str] = []

    def line_height(self):
        return 14.0

    def text_width(self, text, *args, **kwargs):
        return 7.0 * len(str(text))

    def text(self, *args, **kwargs):
        self.texts += [a for a in args if isinstance(a, str)]

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _drawn(gui) -> list[str]:
    painter = _Painter()
    gui._paint_rows(painter)
    return [text for text in painter.texts if text.startswith("object_")]


@pytest.mark.parametrize("before", [0, 1, 3])
def test_a_row_without_a_rectangle_is_left_for_the_next_frame(before):
    names = [f"object_{i}" for i in range(before + 1)]
    gui = InternalGui()
    gui.set_rows([GuiRow(name=name) for name in names[:before]])
    gui.layout(1000, 700)
    gui.set_rows([GuiRow(name=name) for name in names])
    assert len(gui.rows) == len(gui._row_rects) + 1
    assert _drawn(gui) == names[:before]
    gui.layout(1000, 700)
    assert _drawn(gui) == names


def test_a_row_that_is_gone_leaves_no_trace():
    gui = InternalGui()
    gui.set_rows([GuiRow(name="object_0"), GuiRow(name="object_1")])
    gui.layout(1000, 700)
    gui.set_rows([GuiRow(name="object_1")])
    assert _drawn(gui) == ["object_1"]
