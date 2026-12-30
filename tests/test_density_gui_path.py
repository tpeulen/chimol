"""The density window's GUI path, replayed as the hosts deliver it.

Nothing in the suite had ever touched ``DensityWindow`` -- 1,700 lines of
in-viewport panel with zero coverage -- and the PRD-126 check that found the
triview and shortcut defects found this window just as broken once its real
event path was replayed (offscreen ``ChimolApp``, canvas presses, the
chrome's quad cache). Each test replays a sequence that once failed:

* a routed press never grabbed a histogram marker: a stray ``return True``
  in ``press()`` consumed every body click, so the window's core gesture --
  dragging a contour level along the histogram -- did nothing, and the
  gamma and floor sliders below the same loop were dead with it;
* the volume controls read ``self._viewer``, an attribute nothing ever
  assigned: the sliders moved their value and then died on
  ``AttributeError`` (masked by the chrome's silent refusal log), the
  colormap and channel buttons died, and an open row context menu -- whose
  *draw* reads the entry -- took the whole chrome down with it;
* the opening bracket of a polar map can carry a level past the data's own
  range; the marker drew unclamped beside the histogram, visible but
  ungrabbable;
* the window had no ``min_w``: a persisted narrow layout collapsed the
  histogram to a sliver and put the alpha slider's right end under the
  window's resize grip, which took its presses;
* a row context menu is taller than a short body allows: it drew clamped
  above the frame, where the body's clip hid rows the hit-test still
  answered for -- the picker's rule (hit what was painted) was violated.
"""
from __future__ import annotations

import struct

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

from emtk.events import LEFT_BUTTON, RIGHT_BUTTON

WINDOW_W = 420.0
WINDOW_H = 300.0


def _write_mrc(path, values: np.ndarray, step: float = 1.0):
    """A minimal mode-2 (float32) MRC map, for ``load_map``."""
    nz, ny, nx = values.shape
    header = bytearray(1024)
    struct.pack_into("<3i", header, 0, nx, ny, nz)
    struct.pack_into("<i", header, 12, 2)
    struct.pack_into("<3i", header, 28, nx, ny, nz)
    struct.pack_into("<3f", header, 40, nx * step, ny * step, nz * step)
    struct.pack_into("<3i", header, 64, 1, 2, 3)
    struct.pack_into("<3f", header, 196, 0.0, 0.0, 0.0)
    header[208:212] = b"MAP "
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(np.ascontiguousarray(values, dtype="<f4").tobytes())
    return path


@pytest.fixture(scope="module")
def density(tmp_path_factory):
    """App + map + volume, with the density window open at a known size.

    Persistence is off and the saved layout is dropped: a window the suite
    resized must not steer the tests (and the suite must not rewrite the
    user's placements).
    """
    from chimol.core.model.volume import VolumeGrid
    from chimol.hosts.native.app import ChimolApp
    from chimol.render.vol import build_volume

    application = ChimolApp(backend="offscreen", size=(1000, 700))
    gui = application.renderer._internal_gui
    gui._persist_enabled = False

    tmp = tmp_path_factory.mktemp("density_gui")
    rng = np.random.default_rng(7)
    values = rng.normal(size=(48, 48, 48)).astype(np.float32) * 0.2
    values[18:30, 18:30, 18:30] += 2.0
    application.cmd.do(
        f"load_map {_write_mrc(tmp / 'probe_map.mrc', values)}")
    application.cmd.do("density_panel")

    values3 = rng.normal(size=(32, 32, 32)).astype(np.float32) * 0.1
    values3[12:20, 12:20, 12:20] += 1.5
    volume_path = build_volume(
        VolumeGrid.from_array(values3, name="tomo"), tmp / "tomo")
    application.viewer.open_volume(volume_path)
    application.sync_panel()

    win = next(w for w in gui.windows if w.key == "density")
    gui._window_states.clear()
    win.w, win.h = WINDOW_W, WINDOW_H
    application.renderer._chrome_quads()

    panel = win.body.__self__
    return application, win, panel


def _press(canvas, x, y, button=None, **kwargs):
    from emtk.events import LEFT_BUTTON
    canvas.on_pointer_press(x, y, button or LEFT_BUTTON, **kwargs)
    canvas.on_pointer_release(x, y, button or LEFT_BUTTON)


def _select_row(density, index):
    """Click a stacked row, the way the panel is steered between densities."""
    app, _win, panel = density
    box = panel._row_boxes[index][0]
    _press(app.renderer, box.x + box.w / 2, box.y + box.h / 2)
    app.renderer._chrome_quads()
    return panel._row_boxes[index][1]


def _marker_x(panel, index):
    """Where marker *index* is drawn -- clamped into the plot, as the draw."""
    plot = panel._plot
    low, high = panel.model.value_range()
    span = float(high - low) or 1.0
    level = float(panel.model.levels[index]["level"])
    return min(max(plot.x + (level - low) / span * plot.w,
                   plot.x), plot.x + plot.w)


def test_marker_grab_drag_release_moves_a_level(density):
    """The core gesture: press a marker, drag it, and the level follows."""
    app, _win, panel = density
    canvas = app.renderer
    _select_row(density, 0)  # the map's row
    plot = panel._plot
    assert plot is not None, "the histogram never drew"
    low, high = panel.model.value_range()
    span = float(high - low) or 1.0
    before = float(panel.model.levels[0]["level"])

    mx = _marker_x(panel, 0)
    y = plot.y + plot.h / 2
    canvas.on_pointer_press(mx, y, LEFT_BUTTON)
    assert panel._held == 0, \
        f"a routed press did not grab the marker (_held={panel._held})"
    target = plot.x + 0.75 * plot.w
    canvas.on_pointer_move(target, y)
    assert panel._pending is not None, "the drag set no pending level"
    canvas.on_pointer_release(target, y, LEFT_BUTTON)
    after = float(panel.model.levels[0]["level"])
    assert abs(after - (low + 0.75 * span)) < 0.05 * span, (before, after)


def test_out_of_range_marker_grabs_at_the_plot_edge(density):
    """A level past the data range clamps to the edge -- and grabs there."""
    app, _win, panel = density
    canvas = app.renderer
    _select_row(density, 0)  # the map's row
    plot = panel._plot
    low, _high = panel.model.value_range()
    levels = [dict(e) for e in panel.model.levels]
    levels.append({"level": float(low) - 0.1 - 0.05 * abs(float(low)),
                   "color": [0.2, 0.4, 0.9, 1.0], "style": "surface"})
    panel.model.set_levels(levels, rebuild=False)
    canvas._chrome_quads()
    index = len(levels) - 1
    try:
        mx = _marker_x(panel, index)
        assert mx == plot.x, "an out-of-range level should clamp to the edge"
        y = plot.y + plot.h / 2
        canvas.on_pointer_press(mx, y, LEFT_BUTTON)
        try:
            assert panel._held == index, \
                "the clamped marker did not grab at the plot's edge"
        finally:
            canvas.on_pointer_release(mx, y, LEFT_BUTTON)
    finally:
        panel.model.set_levels(levels[:-1], rebuild=False)
        canvas._chrome_quads()


def test_double_press_on_empty_plot_adds_a_level(density):
    app, _win, panel = density
    canvas = app.renderer
    _select_row(density, 0)  # the map's row
    plot = panel._plot
    before = len(panel.model.levels)
    # the plot's right edge: inside the plot, clear of every marker's grab
    x = plot.x + plot.w - 2.0
    y = plot.y + plot.h / 2
    _press(canvas, x, y)
    _press(canvas, x, y, double=True)
    assert len(panel.model.levels) == before + 1, \
        "a double press on empty plot added no level"


def test_chrome_survives_an_open_context_menu(density):
    """Right-press a row, then draw: the chrome must not raise.

    The menu's draw reads the object entry; with ``_viewer`` missing this
    raised out of every frame until the window went away.
    """
    app, _win, panel = density
    canvas = app.renderer
    oid = panel._row_boxes[0][1]
    box = panel._row_boxes[0][0]
    x, y = box.x + box.w / 2, box.y + box.h / 2
    _press(canvas, x, y, RIGHT_BUTTON)
    try:
        assert panel._ctx_oid == oid, "the row menu did not open"
        canvas._chrome_quads()  # the draw that used to brick the chrome
        assert panel._ctx_rows, "the open menu drew no rows"
    finally:
        panel._ctx_oid = None
        canvas._chrome_quads()


def test_context_menu_applies_a_mode_and_closes(density):
    """A menu choice lands on that row's density -- and cannot pass vacuously."""
    app, _win, panel = density
    canvas = app.renderer
    oid = panel._row_boxes[0][1]
    before = str(panel.model.mode_for(oid)).lower()
    box = panel._row_boxes[0][0]
    x, y = box.x + box.w / 2, box.y + box.h / 2
    _press(canvas, x, y, RIGHT_BUTTON)
    canvas._chrome_quads()
    try:
        entries = [(k, v) for _b, k, v, _l in panel._ctx_rows if k == "mode"]
        assert entries, "the menu offered no display modes"
        target = next(v for _k, v in entries if v.lower() not in before)
        mrow = next(r for r in panel._ctx_rows
                    if r[1] == "mode" and r[2] == target)
        _press(canvas, mrow[0].x + mrow[0].w / 2, mrow[0].y + mrow[0].h / 2)
        got = str(panel.model.mode_for(oid)).lower()
        assert target.lower() in got, (before, got)
        assert panel._ctx_oid is None, "the menu stayed open after a choice"
    finally:
        panel._ctx_oid = None


def test_volume_sliders_route_press_and_drag(density):
    """The scrubber, gamma and floor answer presses and drags -- live."""
    app, _win, panel = density
    canvas = app.renderer
    view = app.viewer.volume
    assert view is not None, "no volume open"
    # the volume's row becomes the edited density
    box = panel._row_boxes[-1][0]
    _press(canvas, box.x + box.w / 2, box.y + box.h / 2)
    assert panel.model._object_id == panel._row_boxes[-1][1]
    canvas._chrome_quads()  # a frame: the furniture follows the selection

    # gamma: drag right, the value follows above its start
    gbox = panel._gamma_box
    assert gbox is not None, "the gamma slider never drew for the volume"
    gx, gy = gbox.x + 0.2 * gbox.w, gbox.y + gbox.h / 2
    canvas.on_pointer_press(gx, gy, LEFT_BUTTON)
    assert panel._gamma_slider._held, "the gamma slider did not take the press"
    g1 = gbox.x + 0.95 * gbox.w
    canvas.on_pointer_move(g1, gy)
    canvas.on_pointer_release(g1, gy, LEFT_BUTTON)
    assert float(view.gamma) > 1.5, view.gamma

    # floor: dragged to 80% of the track, the first stop sits at lo+0.8*span
    fbox = panel._floor_box
    stops = list(view.lut_levels or view.default_levels())
    fx, fy = fbox.x + 0.1 * fbox.w, fbox.y + fbox.h / 2
    canvas.on_pointer_press(fx, fy, LEFT_BUTTON)
    f1 = fbox.x + 0.8 * fbox.w
    canvas.on_pointer_move(f1, fy)
    canvas.on_pointer_release(f1, fy, LEFT_BUTTON)
    stops = list(view.lut_levels or view.default_levels())
    low, high = view.value_range()
    want = float(low) + 0.8 * float(high - low)
    assert abs(float(stops[0]["level"]) - want) < 0.02 * float(high - low), \
        (stops[0], want)

    # the scrubber moves the z slice
    sbox = panel._scrub_box
    pos0 = np.asarray(view.slice_positions if view.slice_positions is not None
                      else view.center, dtype=float)
    canvas.on_pointer_press(sbox.x + 0.3 * sbox.w, sbox.y + sbox.h / 2, LEFT_BUTTON)
    s1 = sbox.x + 0.9 * sbox.w
    canvas.on_pointer_move(s1, sbox.y + sbox.h / 2)
    canvas.on_pointer_release(s1, sbox.y + sbox.h / 2, LEFT_BUTTON)
    pos1 = np.asarray(view.slice_positions if view.slice_positions is not None
                      else view.center, dtype=float)
    assert abs(pos1[2] - pos0[2]) > 1.0, (pos0[2], pos1[2])


def test_row_alpha_slider_changes_alpha(density):
    """The per-row alpha slider writes its density's colour alpha."""
    app, _win, panel = density
    canvas = app.renderer
    oid = panel._row_boxes[0][1]
    box, slider = panel._row_alpha[oid]
    before = panel.model.alpha_for(oid)
    x, y = box.x + 0.9 * box.w, box.y + box.h / 2
    canvas.on_pointer_press(x, y, LEFT_BUTTON)
    assert slider._held, "the alpha slider did not take the press"
    x1 = box.x + 0.05 * box.w
    canvas.on_pointer_move(x1, y)
    canvas.on_pointer_release(x1, y, LEFT_BUTTON)
    after = panel.model.alpha_for(oid)
    assert abs(after - before) > 0.3, (before, after)


def test_window_has_a_width_floor(density):
    """A narrow layout must not put the row controls under the resize grip."""
    _app, win, _panel = density
    assert float(getattr(win, "min_w", 0.0) or 0.0) >= 240.0, \
        "the density window shrank below its usable width"


def _texts_over_the_histograms(density) -> tuple[list, list]:
    """``(every text drawn, those that lie on a histogram)`` of one drawing of the panel."""
    from emtk.testing import RecordingPainter

    app, win, panel = density
    painter = RecordingPainter()
    panel.draw(painter, app.renderer._internal_gui.window_body(win))
    names = {panel.model.name_for(oid) for _box, oid in panel._plot_boxes}
    over = [t for t in painter.texts if t[5] in names for box, _oid in panel._plot_boxes
            if t[0] < box.x + box.w and t[0] + t[2] > box.x
            and t[1] < box.y + box.h and t[1] + t[3] > box.y]
    return [t[5] for t in painter.texts if t[5] in names], over


def test_the_names_stand_above_the_histograms(density):
    """A density's name lay on its histogram, the level's line ran through it."""
    drawn, over = _texts_over_the_histograms(density)
    assert len(set(drawn)) == 2 and not over


def test_close_button_unloads_the_edited_map(density):
    """The header's x unloads the density being edited."""
    app, _win, panel = density
    canvas = app.renderer
    viewer = app.viewer
    # edit the map explicitly, so the test does not depend on selection drift
    map_oid = next(oid for oid, entry in viewer.objects.items()
                   if getattr(entry.state, "volume", None) is not None
                   and not hasattr(entry.state.volume, "set_lut_levels"))
    panel.model.select_object(map_oid)
    n0 = len(viewer.objects)
    box = panel._close_box
    _press(canvas, box.x + box.w / 2, box.y + box.h / 2)
    assert len(viewer.objects) == n0 - 1, "the close button unloaded nothing"


def test_a_single_density_is_named_in_the_first_line_only(density):
    """The map of the test before is gone; the one that is left needs no name at its histogram."""
    _drawn, over = _texts_over_the_histograms(density)
    assert len(density[2]._plot_boxes) == 1 and not over
