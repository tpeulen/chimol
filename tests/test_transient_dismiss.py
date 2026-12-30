"""Transient windows dismiss themselves through the routed press path.

The press that put a transient down used to be consumed *before* the router:
``on_pointer_press`` asked ``gui.wants`` and answered ``dismiss_overlays``
itself, so a click beside an open menu closed the Settings window but left the
menu hanging, and the dismissal bypassed the routing every other chrome
interaction goes through. Here the gestures are replayed at the canvas -- the
one place every host's events meet -- and asserted on the **emitted chrome
quads**, never on model state alone (model-level assertions have passed every
frozen-cache bug there has ever been).
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from chimol.hosts.native.app import ChimolApp

    application = ChimolApp(backend="offscreen", size=(1000, 700))
    yield application


def _gui(app):
    return app.renderer._internal_gui


def _settings(app):
    gui = _gui(app)
    win = gui.window("settings")
    assert win is not None, "the settings window is not in the chrome"
    return win


def _open_settings(app):
    """``settings_panel on`` from a known-closed state, then a real draw."""
    app.cmd.do("settings_panel off")
    app.cmd.do("settings_panel on")
    app.draw_frame()
    assert _settings(app).visible, "settings_panel on opened nothing"


def _miss_point(app):
    """A canvas point no hit-testable chrome claims -- menus, windows, all."""
    gui = _gui(app)
    w, h = float(app.renderer.width()), float(app.renderer.height())
    for fy in (0.6, 0.45, 0.7, 0.35, 0.8):
        for fx in (0.7, 0.5, 0.85, 0.3, 0.9, 0.15):
            x, y = w * fx, h * fy
            if not gui.hit_test(x, y).kind:
                return x, y
    raise AssertionError("every probed point hit some chrome")


def test_click_away_closes_the_transient_window(app):
    """A press outside every window puts the Settings window down."""
    from emtk.events import LEFT_BUTTON

    _open_settings(app)
    win, canvas = _settings(app), app.renderer
    before = canvas._chrome_quads()
    x, y = _miss_point(app)
    assert canvas.on_pointer_press(x, y, LEFT_BUTTON)
    assert not win.visible, "the click-away left the Settings window open"
    canvas.on_pointer_release(x, y, LEFT_BUTTON)
    after = canvas._chrome_quads()
    assert not np.array_equal(before, after), \
        "the chrome repainted an older moment after the window closed"
    assert np.array_equal(after, canvas._chrome_quads()), \
        "the chrome changed with nothing changed"
    assert np.array_equal(canvas._chrome_quads(), after), \
        "the chrome did not hold still across the next draw"


def test_a_double_click_without_its_release_still_leaves_a_working_window(app):
    """The DOM's dblclick (press, release, press, *no* release) heals.

    The second press takes the pointer and its release never comes; the
    click-away then runs through the router's cancel-on-press, and
    the close box must still answer a full press+release afterwards.
    """
    from emtk.events import LEFT_BUTTON

    _open_settings(app)
    win, canvas, gui = _settings(app), app.renderer, _gui(app)
    frame = gui.window_frame(win)
    tx, ty = frame.x + frame.w / 2.0, frame.y + gui.WINDOW_TITLE_H / 2.0
    assert canvas.on_pointer_press(tx, ty, LEFT_BUTTON)
    canvas.on_pointer_release(tx, ty, LEFT_BUTTON)
    assert canvas.on_pointer_press(tx, ty, LEFT_BUTTON, double=True)
    assert canvas._gui_grab, "the double press did not take the pointer"
    assert win.visible, "the window folded away before the click-away"
    x, y = _miss_point(app)
    assert canvas.on_pointer_press(x, y, LEFT_BUTTON)
    assert not win.visible, "the click-away after the lost release did nothing"
    canvas.on_pointer_release(x, y, LEFT_BUTTON)
    # and the healed router still closes through the close box
    app.cmd.do("settings_panel on")
    app.draw_frame()
    frame = gui.window_frame(win)
    cx = frame.x + frame.w - gui.WINDOW_TITLE_H / 2.0
    cy = frame.y + gui.WINDOW_TITLE_H / 2.0
    assert canvas.on_pointer_press(cx, cy, LEFT_BUTTON)
    canvas.on_pointer_release(cx, cy, LEFT_BUTTON)
    assert not win.visible, "the close box stopped answering after the lost release"
    assert not canvas._gui_grab, "the chrome kept the pointer after the release"
    win.collapsed = False   # the title dblclick folded it; leave it open for the rest


def test_a_press_beside_an_open_menu_closes_menu_and_transient(app):
    """One press, missed by everything: the menu *and* the window go down.

    Before the change the canvas answered this press before the router
    (`gui.wants` -> `dismiss_overlays` -> consume), so the window closed but
    the menu was never asked and hung open under it.
    """
    from emtk.events import LEFT_BUTTON

    _open_settings(app)
    gui, canvas, win = _gui(app), app.renderer, _settings(app)
    rects = gui._menubar_rects
    assert rects, "the menubar never laid out"
    rect, _title, _entries = rects[0]
    mx, my = rect.x + rect.w / 2.0, rect.y + rect.h / 2.0
    assert canvas.on_pointer_press(mx, my, LEFT_BUTTON)
    canvas.on_pointer_release(mx, my, LEFT_BUTTON)
    assert gui.has_menu(), "the menubar press opened no menu"
    x, y = _miss_point(app)
    assert canvas.on_pointer_press(x, y, LEFT_BUTTON)
    assert not gui.has_menu(), "the press left the menu open"
    assert not win.visible, "the press left the transient window open"
    canvas.on_pointer_release(x, y, LEFT_BUTTON)


def test_click_away_respects_the_info_panel_pin(app):
    """The info panel's own contract survives the routed dismissal."""
    from emtk.events import LEFT_BUTTON

    viewer, gui, canvas = app.viewer, _gui(app), app.renderer
    app.cmd.do("settings_panel off")

    def _open_info():
        viewer.set_system_info_text("a page to read")
        viewer.set_system_info_visible(True)
        app.draw_frame()

    _open_info()
    assert gui.info_visible, "the info panel did not open"
    x, y = _miss_point(app)
    assert canvas.on_pointer_press(x, y, LEFT_BUTTON)
    canvas.on_pointer_release(x, y, LEFT_BUTTON)
    assert not gui.info_visible, "an unpinned info panel ignored the click-away"

    _open_info()
    gui.info_pinned = True
    x, y = _miss_point(app)
    assert canvas.on_pointer_press(x, y, LEFT_BUTTON)
    canvas.on_pointer_release(x, y, LEFT_BUTTON)
    assert gui.info_visible, "the pin did not survive a click-away"
    gui.hide_info()
