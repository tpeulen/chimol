"""The map panel's exact-level entry and remove button.

A marker is the gesture for "about here"; a typed number is for a level already
known. Both are replayed through the real event path on a real MRC map, then the
panel is drawn so the footer's boxes exist.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

from emtk.keys import KEY_RETURN  # noqa: E402

from test_density_gui_path import _press, _write_mrc  # noqa: E402


@pytest.fixture(scope="module")
def panel_app(tmp_path_factory):
    from chimol.hosts.native.app import ChimolApp

    application = ChimolApp(backend="offscreen", size=(1000, 700))
    gui = application.renderer._internal_gui
    gui._persist_enabled = False
    tmp = tmp_path_factory.mktemp("level_entry")
    rng = np.random.default_rng(3)
    values = rng.normal(size=(40, 40, 40)).astype(np.float32) * 0.2
    values[14:26, 14:26, 14:26] += 2.0
    application.cmd.do(f"load_map {_write_mrc(tmp / 'map.mrc', values, 1.5)}")
    application.cmd.do("density_panel")
    win = next(w for w in gui.windows if w.key == "density")
    gui._window_states.clear()
    win.w, win.h = 420.0, 300.0
    application.renderer._chrome_quads()
    return application, gui, win, win.body.__self__


def _type(gui, text):
    for ch in text:
        gui.key_press(0, ch, 0)


def test_typed_level_moves_the_selected_level(panel_app):
    app, gui, win, panel = panel_app
    panel.draw(_NullPainter(), gui.window_body(win))
    assert panel._level_box is not None, "the footer drew no level entry"
    low, high = panel.model.value_range()
    target = low + 0.5 * (high - low)
    box = panel._level_box
    _press(app.renderer, box.x + 2, box.y + 2)
    assert panel._editing_level and gui.focused_field is panel
    panel.level_field.select_all()
    _type(gui, f"{target:.6f}")
    gui.key_press(KEY_RETURN, "", 0)
    assert panel.model.levels[panel._selected]["level"] == pytest.approx(target, abs=1e-4)
    assert not panel._editing_level and gui.focused_field is None


def test_out_of_range_is_held_to_the_range(panel_app):
    app, gui, win, panel = panel_app
    _, high = panel.model.value_range()
    panel.level_field.set_text(str(high * 10.0))
    panel._commit_level_text()
    assert panel.model.levels[panel._selected]["level"] == pytest.approx(high)


def test_remove_button_keeps_the_last_level(panel_app):
    app, gui, win, panel = panel_app
    panel.draw(_NullPainter(), gui.window_body(win))
    low, high = panel.model.value_range()
    levels = [dict(e) for e in panel.model.levels]
    levels.append({"level": low + 0.3 * (high - low), "color": [1, 0, 0, 1], "style": "surface"})
    panel.model.set_levels(levels, rebuild=True)
    panel._selected = 1
    n = len(panel.model.levels)
    panel.draw(_NullPainter(), gui.window_body(win))
    rm = panel._remove_box
    _press(app.renderer, rm.x + 2, rm.y + 2)
    assert len(panel.model.levels) == n - 1
    while len(panel.model.levels) > 1:
        assert panel.remove_selected_level()
    assert panel.remove_selected_level() is False  # the last one stays
    assert len(panel.model.levels) == 1


class _NullPainter:
    def fill_rect(self, *a, **k): pass
    def stroke_rect(self, *a, **k): pass
    def text(self, *a, **k): pass
    def push_clip(self, *a, **k): pass
    def pop_clip(self, *a, **k): pass
    def text_width(self, s): return len(str(s)) * 7.0
    def line_height(self): return 16.0
    def __getattr__(self, name): return lambda *a, **k: None


def test_a_late_contour_does_not_undo_a_newer_level_edit(panel_app):
    """A contour job landing after the levels changed must not write its stale snapshot back.

    Forced ordering: dispatch a contour for a held marker, add a level *before* the
    job lands, then let it land. The added level (and any index held across the
    landing) must survive; the flake this pins was the snapshot resetting levels.
    """
    import time

    from chimol.core.services import compute_dispatch

    app, gui, win, panel = panel_app
    low, high = panel.model.value_range()
    base = [dict(e) for e in panel.model.levels][:1]
    panel.model.set_levels(base, rebuild=True)
    panel._held, panel._pending = 0, float(low + 0.4 * (high - low))
    panel._dispatch_contour(preview=False)
    added = base + [{"level": float(low + 0.7 * (high - low)),
                     "color": [1, 0, 0, 1], "style": "surface"}]
    panel.model.set_levels(added, rebuild=True)
    panel._held = panel._pending = None
    deadline = time.monotonic() + 10.0
    while compute_dispatch.pending() and time.monotonic() < deadline:
        compute_dispatch.poll()
        time.sleep(0.01)
    for _ in range(5):
        compute_dispatch.poll()
        time.sleep(0.01)
    assert len(panel.model.levels) == 2, "a stale contour landing removed the added level"
