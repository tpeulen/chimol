"""PRD-128 WP10: colour key, scale bar, 2-D labels and arrows, depth-tested 3-D labels.

Asserted on rendered pixels: the overlays are in an exported ``png`` (and the
chrome-free grab ``png`` falls back to), the scale bar spans what ten
angstroms project to and follows the zoom, an export twice the size draws it
twice as long, a 3-D label whose atom is hidden disappears under
``label_occlusion`` while a front one stays, the 3-D labels reach an export
(they were chrome and did not), and ``ray`` gets the overlays laid over its
traced picture.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"
MAGENTA = np.array([255, 0, 255])


@pytest.fixture()
def app(tmp_path):
    import os

    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(480, 320), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    app.cmd.do(f"load {PDB}")
    app.cmd.do("as spheres")
    app.cmd.do("bg_color black")
    app.cmd.do("set label_occlusion, 0")
    app.draw_frame()
    yield app
    app.cmd.do("set label_occlusion, 0")
    app.close()


def _viewer(app):
    return app.cmd._viewer if hasattr(app.cmd, "_viewer") else app.viewer


def _magenta(img) -> np.ndarray:
    return (np.abs(img[..., :3].astype(int) - MAGENTA).max(-1) < 40)


def _bar_length(img) -> int:
    """The longest horizontal run of magenta pixels."""
    mask = _magenta(img)
    best = 0
    for row in mask:
        if row.any():
            best = max(best, int(row.sum()))
    return best


def _ten_angstroms_px(canvas, height: float) -> float:
    """What 10 A at the centre of rotation spans, in pixels of an image ``height`` tall."""
    from chimol.render.wgpu_backend import perspective, unpack_view_state

    state = unpack_view_state(canvas.get_view_state())
    proj = perspective(state.fov, 1.0, 1.0, 10.0)
    scale = float(canvas._figure.get("scene_scale", 1.0))
    return 10.0 * scale * proj[1, 1] * 0.5 * height / state.distance


def test_the_overlays_are_in_the_exported_png(app):
    canvas = app.renderer
    bare = canvas.export_image(480, 320, supersample=1)
    app.cmd.do("label2d title, Lysozyme, x=0.05, y=0.85, size=24, color=magenta")
    app.cmd.do("arrow2d a, 0.6, 0.2, 0.8, 0.5, color=magenta")
    app.cmd.do("key red:low white: blue:high")
    dressed = canvas.export_image(480, 320, supersample=1)
    assert _magenta(dressed).sum() > 300
    assert _magenta(bare).sum() < 5
    # The title is in the upper left, the arrow in the lower right.
    assert _magenta(dressed[:80, :240]).sum() > 100
    assert _magenta(dressed[160:, 280:]).sum() > 100
    # The key: red, white and blue swatches near the bottom left.
    bottom = dressed[250:300, 20:170].reshape(-1, 3).astype(int)
    for colour in ([255, 0, 0], [255, 255, 255], [0, 0, 255]):
        assert (np.abs(bottom - colour).max(-1) < 30).sum() > 50, colour
    # And the grab `png` falls back to on a host without the export path.
    grabbed = canvas.grab_image(chrome=False)
    assert _magenta(grabbed).sum() > 300
    # `off` removes them.
    app.cmd.do("label2d off")
    app.cmd.do("arrow2d off")
    app.cmd.do("key off")
    assert _magenta(canvas.export_image(480, 320, supersample=1)).sum() < 5


def test_the_scale_bar_measures_ten_angstroms_and_follows_the_zoom(app):
    canvas = app.renderer
    app.cmd.do("hide everything")
    app.cmd.do("scalebar 10, A, color=magenta, label=off")
    img = canvas.export_image(480, 320, supersample=1)
    want = _ten_angstroms_px(canvas, 320)
    assert want > 8
    assert abs(_bar_length(img) - want) <= 2, (_bar_length(img), want)
    app.cmd.do("move z, 200")
    app.draw_frame()
    closer = canvas.export_image(480, 320, supersample=1)
    want_closer = _ten_angstroms_px(canvas, 320)
    assert want_closer > want * 1.1
    assert abs(_bar_length(closer) - want_closer) <= 2, (_bar_length(closer), want_closer)
    # An export twice the size draws it twice as long -- tiled, too.
    big = canvas.export_image(960, 640, supersample=1, max_tile=256)
    assert abs(_bar_length(big) - 2 * want_closer) <= 3, (_bar_length(big), 2 * want_closer)
    # nm: ten times as long.
    app.cmd.do("scalebar 2, nm")
    two_nm = canvas.export_image(480, 320, supersample=1)
    assert abs(_bar_length(two_nm) - 2 * want_closer) <= 3


def _front_and_back_atoms(canvas, scale: float):
    """An atom nearest the camera, and one far behind it near the same pixel."""
    from chimol.render.wgpu_backend import unpack_view_state, view_matrix

    scene = canvas._frame_scene()
    positions = np.concatenate([
        np.asarray(o.geometry.positions, dtype=float) for o in scene.objects
        if o.geometry.kind == "points" and len(o.geometry.positions)])
    state = unpack_view_state(canvas.get_view_state())
    anchor = np.asarray(getattr(scene, "center_f64", scene.center), dtype=float)
    view = view_matrix(state.rotation, np.asarray(state.target) - anchor, state.distance,
                       state.shift)
    eye = np.c_[positions - anchor, np.ones(len(positions))] @ view.T
    x, y, _v = canvas.project_to_screen(positions)
    inside = (x > 120) & (x < 360) & (y > 80) & (y < 240)
    z = eye[:, 2]
    front = int(np.argmax(np.where(inside, z, -np.inf)))
    near_px = np.hypot(x - x[front], y - y[front]) < 25
    back = int(np.argmin(np.where(near_px & inside, z, np.inf)))
    assert z[front] - z[back] > 20.0 * scale, (z[front] - z[back], scale)
    return positions[front], positions[back]


def _label_pixels(app, pos) -> int:
    from chimol.viewport.canvas import Label

    canvas = app.renderer
    canvas._labels = [Label(np.asarray(pos), "XXXX", (1.0, 0.0, 1.0, 1.0))]
    return int(_magenta(canvas.grab_image(chrome=False)).sum())


def test_label_occlusion_hides_a_label_behind_the_molecule(app):
    canvas = app.renderer
    front, back = _front_and_back_atoms(canvas, _viewer(app)._scale_factor)
    on_top_front = _label_pixels(app, front)
    on_top_back = _label_pixels(app, back)
    assert on_top_front > 40 and on_top_back > 40
    app.cmd.do("set label_occlusion, 1")
    hidden_front = _label_pixels(app, front)
    hidden_back = _label_pixels(app, back)
    # The front label stays (most of it: glyphs over a nearer neighbour may
    # go); the one behind the molecule goes.
    assert hidden_front > 0.6 * on_top_front, (hidden_front, on_top_front)
    assert hidden_back < 0.15 * on_top_back, (hidden_back, on_top_back)


def test_3d_labels_reach_the_export_and_leave_the_chrome(app):
    canvas = app.renderer
    from chimol.viewport.canvas import Label

    centre = np.asarray(canvas.get_view_state()[12:15], dtype=float)
    canvas._labels = [Label(centre, "XXXX", (1.0, 0.0, 1.0, 1.0))]
    exported = canvas.export_image(480, 320, supersample=1)
    assert _magenta(exported).sum() > 40
    # Not chrome any more: the chrome quads carry no magenta glyphs.
    chrome = canvas._chrome_quads()
    if chrome is not None and len(chrome):
        colours = np.asarray(chrome)[:, 4:8]
        assert not (np.abs(colours[:, :3] - [1.0, 0.0, 1.0]).max(-1) < 0.05).any()


def test_ray_lays_the_overlays_over_its_picture(app):
    canvas = app.renderer
    traced = np.zeros((200, 300, 3), dtype=np.uint8)
    traced[:] = (10, 20, 30)
    assert canvas.with_figure(traced) is traced or (canvas.with_figure(traced) == traced).all()
    app.cmd.do("label2d title, Lysozyme, x=0.05, y=0.8, size=24, color=magenta")
    dressed = canvas.with_figure(traced)
    assert dressed.shape == traced.shape
    assert _magenta(dressed[:100, :150]).sum() > 80
    # Elsewhere the traced picture is untouched.
    assert (dressed[150:, 200:] == (10, 20, 30)).all()


def test_composite_is_premultiplied_over():
    from chimol.render.figure import composite

    image = np.full((2, 2, 3), 100, np.uint8)
    layer = np.zeros((2, 2, 4), np.uint8)
    layer[0, 0] = (128, 0, 0, 128)  # half-covered red
    out = composite(image, layer)
    assert tuple(out[0, 0]) == (178, 50, 50)
    assert tuple(out[1, 1]) == (100, 100, 100)
    rgba = np.zeros((2, 2, 4), np.uint8)
    out = composite(rgba, layer)
    assert tuple(out[0, 0]) == (255, 0, 0, 128)


def test_key_auto_follows_spectrum_and_the_figure_travels_in_sessions(app, tmp_path):
    canvas = app.renderer
    app.cmd.do("key auto")
    assert canvas._figure is None  # nothing coloured by spectrum yet
    app.cmd.do("spectrum b, blue_white_red")
    app.cmd.do("key auto")
    img = canvas.export_image(480, 320, supersample=1)
    strip = img[250:300, 20:170].reshape(-1, 3).astype(int)
    assert (np.abs(strip - [0, 0, 255]).max(-1) < 40).sum() > 20
    assert (np.abs(strip - [255, 0, 0]).max(-1) < 40).sum() > 20
    from chimol.core.services.session import load_session, save_session

    viewer = _viewer(app)
    path = tmp_path / "s.chs"
    save_session(viewer, path)
    viewer.set_figure(None)
    assert canvas._figure is None
    load_session(viewer, path)
    assert viewer.figure["key"]["auto"] is True
    assert canvas._figure is not None


def test_ray_writes_the_overlays_into_its_png(app, tmp_path):
    from PIL import Image

    app.cmd.do("hide everything")
    app.cmd.do("show spheres, resi 1-10")
    app.cmd.do("label2d title, Lysozyme, x=0.05, y=0.8, size=24, color=magenta")
    out = tmp_path / "traced.png"
    app.cmd.do(f"ray {out}, 240, 160")
    assert out.exists()
    img = np.asarray(Image.open(out).convert("RGB"))
    assert img.shape == (160, 240, 3)
    assert _magenta(img[:80, :120]).sum() > 60


def test_pictures_draw_with_the_windows_atlas(app, monkeypatch):
    """Each picture (``png``, a frame of ``movie``) has a renderer of its own. With an overlay in the
    scene every one decoded and uploaded the 62 MB glyph atlas again: 225 ms a frame instead of 62."""
    from chimol.render import wgpu_backend

    canvas = app.renderer
    app.cmd.do("label name CA and resi 20, 'one label'")
    try:
        first = canvas.grab_image(chrome=False)
        read = []
        original = wgpu_backend._read_atlas_rgba
        monkeypatch.setattr(
            wgpu_backend, "_read_atlas_rgba", lambda path: read.append(path) or original(path)
        )
        again = canvas.grab_image(chrome=False)
        assert not read, "the atlas was decoded again for one picture"
        assert np.array_equal(first, again)
        # A renderer that shares nothing draws the same picture.
        monkeypatch.setattr(
            wgpu_backend.WgpuMeshRenderer, "share_ui_atlas", lambda self, owner: None
        )
        alone = canvas.grab_image(chrome=False)
        assert len(read) == 1 and np.array_equal(first, alone)
    finally:
        app.cmd.do("label all, ''")
