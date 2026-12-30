"""A narrow viewport keeps the chrome at its size and folds or wraps it, instead of overprinting.

An embedding host (ChiSurf's FPS editor) that gave chimol a region under about 760 x 420 used to render at a
larger size and scale the picture down, which made the menus illegible. The chrome itself has to cope: the menu
bar and the toolbar wrap onto a second row, the mouse block folds to its title bar (the object list too, in a
tiny viewport), and unfolding by hand sticks until the viewport widens again.
"""
from __future__ import annotations

import pytest

pytest.importorskip("wgpu")


def _gui(size):
    from chimol.hosts.native.app import ChimolApp

    app = ChimolApp(backend="offscreen", size=size)
    app.renderer.draw_frame()
    return app, app.renderer._internal_gui


def test_the_bars_wrap_instead_of_running_off_the_right_edge():
    app, gui = _gui((300, 300))
    try:
        assert gui.menubar_height() >= 2 * gui.MENUBAR_H
        right = max(rect.x + rect.w for rect, *_ in gui._menubar_rects)
        assert right <= 300 - gui.effective_column_width() + 1
        titles = [title for _rect, title, _entries in gui._menubar_rects]
        assert "Density" in titles and "Help" in titles  # every menu is still on the bar
        right = max(rect.x + rect.w for rect, *_ in gui._toolbar_rects)
        assert right <= 300 - gui.effective_column_width() + 1
        assert min(rect.y for rect, *_ in gui._toolbar_rects) >= gui.menubar_height()
    finally:
        app.close() if hasattr(app, "close") else None


def test_a_wide_viewport_keeps_one_row_and_the_open_panels():
    app, gui = _gui((1000, 700))
    try:
        assert gui.menubar_height() == gui.MENUBAR_H and gui.toolbar_height() == gui.TOOLBAR_H
        assert not gui.window("mouse").collapsed and not gui.window("objects").collapsed
    finally:
        app.close() if hasattr(app, "close") else None


def test_the_mouse_block_folds_when_narrow_and_unfolds_when_wide_again():
    app, gui = _gui((520, 360))
    try:
        mouse = gui.window("mouse")
        assert mouse.collapsed and mouse.narrow_auto
        assert not gui.window("objects").collapsed  # the list still fits beside the molecule
        assert gui.window_frame(mouse).h == gui.WINDOW_TITLE_H
        gui.layout_windows(1000, 700)
        assert not mouse.collapsed and not mouse.narrow_auto
    finally:
        app.close() if hasattr(app, "close") else None


def test_a_panel_the_user_unfolds_stays_open_while_the_viewport_is_narrow():
    app, gui = _gui((520, 360))
    try:
        mouse = gui.window("mouse")
        gui._toggle_collapse(mouse)
        assert not mouse.collapsed and mouse.narrow_user and not mouse.narrow_auto
        gui.layout_windows(520, 360)
        assert not mouse.collapsed
        gui.layout_windows(1000, 700)
        assert not mouse.narrow_user  # forgotten once the room is back
        gui.layout_windows(520, 360)
        assert mouse.collapsed  # and the next narrow viewport folds it again
    finally:
        app.close() if hasattr(app, "close") else None


def test_a_tiny_viewport_also_folds_the_object_list_and_never_saves_the_fold(monkeypatch):
    app, gui = _gui((300, 300))
    try:
        assert gui.window("objects").collapsed and gui.window("mouse").collapsed
        saved = {}
        monkeypatch.setattr("chimol.ui.gui.windows.save_states", lambda states, path: saved.update(states))
        gui._persist_enabled = True
        gui.persist_windows()
        assert saved["mouse"]["collapsed"] is False and saved["objects"]["collapsed"] is False
    finally:
        app.close() if hasattr(app, "close") else None


def test_a_squeezed_size_is_never_saved_and_a_saved_squeeze_is_not_restored(monkeypatch):
    """The labelling editor came up at 309 x 316 -- below its own 320 floor.

    A small viewport had squeezed it and the squeezed size was persisted;
    every later run, at any size, restored the squeeze. What is saved is what
    the user asked for (``desired_*``), and a saved size under the window's
    floor is ignored.
    """
    from chimol.ui.gui import GuiWindow

    app, gui = _gui((1000, 700))
    try:
        win = gui.add_window(GuiWindow(key="squeezed", title="t", body=lambda p, r: None,
                                       w=640.0, h=600.0, resizable=True, min_w=320.0, min_h=320.0))
        gui.layout_windows(400, 380)
        assert win.w < 640.0
        saved = {}
        monkeypatch.setattr("chimol.ui.gui.windows.save_states", lambda states, path: saved.update(states))
        gui._persist_enabled = True
        gui.persist_windows()
        assert saved["squeezed"]["w"] == 640.0 and saved["squeezed"]["h"] == 600.0

        gui._window_states["fresh"] = {"w": 309.2, "h": 315.9, "x": 0.0, "y": 93.0}
        fresh = gui.add_window(GuiWindow(key="fresh", title="t", body=lambda p, r: None,
                                         w=640.0, h=600.0, resizable=True, min_w=320.0, min_h=320.0))
        assert (fresh.w, fresh.h) == (640.0, 600.0)
    finally:
        app.close() if hasattr(app, "close") else None


def test_a_long_object_list_stops_above_the_mouse_block():
    """With forty objects the list lay over the mouse block in the corner below it."""
    from chimol.ui.gui._common import GuiRow

    app, gui = _gui((1400, 900))
    try:
        gui.set_rows([GuiRow(name=f"object_{i:02d}") for i in range(40)])
        gui.layout(1400, 900)
        objects, mouse = (gui.window_frame(gui.window(key)) for key in ("objects", "mouse"))
        assert objects.y + objects.h <= mouse.y
        assert objects.h > 20 * gui.ROW_H and gui.objects_bar() is not None  # it scrolls instead
        gui.window("mouse").visible = False
        gui.layout(1400, 900)
        assert gui.window_frame(gui.window("objects")).h > objects.h
    finally:
        app.close() if hasattr(app, "close") else None
