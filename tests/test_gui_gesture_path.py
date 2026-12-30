"""The GUI path, replayed as the hosts deliver it (PRD-126 check, 2026-08-30).

The PRD's own WP tests drive ``panel.press()`` and ``wizard.on_gesture()``
directly against stub renderers -- and four shipped defects lived in the
layer those tests skip. This file is the missed layer: the offscreen
``ChimolApp``, the canvas's ``on_pointer_press``/``on_wheel``/``on_key_press``,
the chrome's quad cache, and the command surface a user actually types.
Each test replays a sequence that once failed:

* the triview window crashed the chrome on its first draw
  (``ALIGN_VCENTER`` was never imported -- no test had ever drawn it);
* every single-key shortcut raised ``AttributeError`` building the
  runners dict (``Viewer.toggle_sidechains`` never existed) and the
  canvas swallowed the exception, so ``[``/``]``/``1``/``2``/``3`` were dead;
* the first landmark placement made the annotations object active, and
  ``world_point_at`` resolved "the volume" to it -- every later gesture
  answered ``(None, None)``;
* ``crop`` refused the wizard's own slice-drawn box: a zero-thickness
  axis read as "outside the volume".
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from chimol.core.model.volume import VolumeGrid
    from chimol.hosts.native.app import ChimolApp
    from chimol.render.vol import build_volume

    application = ChimolApp(backend="offscreen", size=(1000, 700))
    values = np.random.default_rng(5).normal(size=(64, 64, 64)) \
        .astype(np.float32) * 0.05
    values[28:44, 28:44, 28:44] += 1.0
    tmp = tmp_path_factory.mktemp("gui_path")
    path = build_volume(
        VolumeGrid.from_array(values, name="probe"), tmp / "probe")
    application.viewer.open_volume(path)
    return application


def _pane_rects(gui):
    win = next(w for w in gui.windows if w.key == "volume_views")
    panel = win.body.__self__
    rects = [p.rect for p in panel._panes]
    assert all(r is not None for r in rects), "the panes never drew"
    return panel, rects


def _positions(viewer):
    view = viewer.volume
    return np.asarray(
        view.slice_positions if view.slice_positions is not None
        else view.center, dtype=float)


def test_the_command_opens_the_window_and_the_window_draws(app):
    """``volume_views`` opens the triview, and drawing it does not raise.

    The draw is the regression: the window body named ``ALIGN_VCENTER``
    it had never imported, so the first frame with the window open raised
    ``NameError`` out of the chrome. Only a real draw catches that.
    """
    from emtk.events import LEFT_BUTTON

    gui = app.renderer._internal_gui
    app.cmd.do("volume_views")
    assert "volume_views" in [w.key for w in gui.windows]
    quads = app.renderer._chrome_quads()
    assert quads is not None and len(quads)
    _, rects = _pane_rects(gui)
    # and the routed click the WP8 test proved at panel level, at canvas level
    r = rects[0]
    x, y = r[0] + 0.75 * r[2], r[1] + 0.25 * r[3]
    before = _positions(app.viewer).copy()
    assert app.renderer.on_pointer_press(x, y, LEFT_BUTTON)
    app.renderer.on_pointer_release(x, y, LEFT_BUTTON)
    after = _positions(app.viewer)
    assert not np.allclose(after[:2], before[:2])
    assert abs(after[2] - before[2]) < 1e-6


def test_the_wheel_scrubs_a_pane_through_the_canvas(app):
    from emtk.events import NO_MODIFIER

    gui = app.renderer._internal_gui
    panel, rects = _pane_rects(gui)
    app.viewer.volume.render_mode = "slices"
    r = rects[1]                              # the yz pane: its own axis is x
    before = _positions(app.viewer)[0]
    assert app.renderer.on_wheel(r[0] + r[2] / 2, r[1] + r[3] / 2, -3,
                                 NO_MODIFIER)
    assert _positions(app.viewer)[0] == pytest.approx(before - 3.0)


def test_the_chrome_quads_follow_a_scrub_and_hold_still(app):
    """The frozen-cache rule where it lives: the emitted quad array."""
    quads_before = app.renderer._chrome_quads()
    app.viewer.step_volume_slice(2, -1)
    quads_after = app.renderer._chrome_quads()
    assert not np.array_equal(quads_before, quads_after), \
        "the chrome repainted an older moment after the planes moved"
    assert np.array_equal(quads_after, app.renderer._chrome_quads()), \
        "the chrome changed with nothing changed"


def test_the_volume_keys_reach_the_viewer_through_the_canvas(app):
    """``]`` steps z, ``2``/``1`` switch mode -- via on_key_press.

    The runners dict is built on the first key, so one missing ``Viewer``
    method (``toggle_sidechains``, never defined) raised for *every* key,
    and the canvas swallowed it: consumed=False, no log, dead keys.
    """
    from emtk.events import NO_MODIFIER

    canvas, viewer = app.renderer, app.viewer
    viewer.volume.render_mode = "slices"
    before = _positions(viewer)[2]
    assert canvas.on_key_press(0, "]", NO_MODIFIER)
    assert _positions(viewer)[2] == pytest.approx(before + 1.0)
    assert canvas.on_key_press(0, "2", NO_MODIFIER)
    assert viewer.volume.render_mode == "mip"
    assert canvas.on_key_press(0, "1", NO_MODIFIER)
    assert viewer.volume.render_mode == "slices"


def test_a_placed_landmark_does_not_deaf_en_the_next_gesture(app):
    """Landmark one, then ask where a click means: still the volume.

    The first placement created the shared annotations object and made it
    active; ``world_point_at`` resolved "the volume" through the active
    object and answered ``(None, None)`` for the rest of the session.
    """
    from emtk.events import LEFT_BUTTON

    canvas, viewer = app.renderer, app.viewer
    app.cmd.do("wizard landmarks")
    assert viewer.wizard is not None and viewer.wizard.name == "landmarks"
    n0 = _annotation_count(viewer)
    canvas.on_pointer_press(500.0, 371.0, LEFT_BUTTON)
    canvas.on_pointer_release(500.0, 371.0, LEFT_BUTTON)
    assert _annotation_count(viewer) > n0, "the click placed no landmark"
    point, axis = viewer.world_point_at(500.0, 371.0)
    assert point is not None and axis is not None, \
        "after one landmark the volume stopped answering the pointer"
    app.cmd.do("done")


def _annotation_count(viewer) -> int:
    return sum(
        len(e.state.annotations)
        for e in viewer.objects.values()
        if getattr(e, "name", "") == "annotations"
        and getattr(e.state, "annotations", None))


def test_an_roi_dragged_on_one_slice_crops(app, tmp_path, monkeypatch):
    """Drag a box on the centre plane, then ``crop``: a volume of its own.

    The wizard draws on a slice plane, so its box has zero thickness on
    that axis -- which ``crop_volume`` read as "outside the volume" and
    refused. The feature's headline flow could never run as gestured.

    ``crop`` without a file name writes ``<volume>_crop.tomo.pto`` into the
    working directory, as a user typing it expects -- so the test runs in a
    temporary one. Run from the checkout, it once left
    ``probe.tomo_crop.tomo.pto`` in the repository root, and it was committed.
    """
    monkeypatch.chdir(tmp_path)
    from emtk.events import LEFT_BUTTON

    from chimol.plugins.annotations import roi as roi_mod

    canvas, viewer = app.renderer, app.viewer
    centre = viewer.world_point_at(500.0, 371.0)[0]
    assert centre is not None
    a_x, a_y, _ = canvas.project_to_screen(
        np.asarray([centre + np.array([-8.0, -8.0, 0.0])]))
    b_x, b_y, _ = canvas.project_to_screen(
        np.asarray([centre + np.array([8.0, 8.0, 0.0])]))
    app.cmd.do("wizard roi")
    canvas.on_pointer_press(float(a_x[0]), float(a_y[0]), LEFT_BUTTON)
    canvas.on_pointer_move(float(b_x[0]), float(b_y[0]))
    canvas.on_pointer_release(float(b_x[0]), float(b_y[0]), LEFT_BUTTON)
    box = roi_mod.last_box()
    assert box is not None, "the drag recorded no box"
    source = viewer.volume
    n_objects = len(viewer.objects)
    app.cmd.do("crop")
    assert len(viewer.objects) > n_objects, "crop produced no object"
    cropped = viewer.volume
    assert cropped is not None and cropped is not source, \
        "the crop did not open as its own volume object"
    assert cropped.index.shape[0] < source.index.shape[0], \
        "the crop covers the whole source"
    app.cmd.do("done")


def test_a_session_round_trips_the_volume_and_its_view(app, tmp_path):
    current = app.viewer.volume
    current.render_mode = "slices"
    expected = np.asarray(current.center, dtype=float) + 2.0
    current.slice_positions = expected
    session = tmp_path / "gui_path.cml"
    app.cmd.do(f"session_save {session}")
    app.viewer.close_volume()
    app.cmd.do(f"session_load {session}")
    restored = app.viewer.volume
    assert restored is not None, "the session did not reopen the volume"
    positions = np.asarray(
        restored.slice_positions if restored.slice_positions is not None
        else restored.center)
    assert np.allclose(positions, expected, atol=1e-4)
