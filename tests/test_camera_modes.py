"""PRD-128 WP14: stereo pairs and 360 panoramas.

Asserted on rendered pixels: of two spheres, the one nearer than the
convergence point has crossed disparity (it sits further right in the left
eye) and the one on the convergence point has none; ``png ..., camera=sbs``
writes the two eyes side by side, ``tb`` stacked, ``anaglyph`` the left eye
in red; the panorama puts what is in front at its centre, what is behind at
its edges and what is above along its top.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


def _centroid_x(img):
    lit = img.max(-1) > 20
    ys, xs = np.nonzero(lit)
    return float(xs.mean()) if xs.size else float("nan")


def test_the_near_sphere_has_crossed_disparity_and_the_converged_one_none():
    from chimol.render import pack, scene, stereo
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    def sphere(centre):
        geom = scene.Geometry(kind="points", positions=np.array([centre], np.float32),
                              colors=np.array([[0.9, 0.9, 0.9, 1.0]], np.float32),
                              radii=np.array([[1.0]], np.float32), meta={"world_radius": True})
        return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("s", geom)],
                                           center=(0.0, 0.0, 0.0), radius=10.0))

    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -30.0, 0.0, 0.0, 0.0, 1.0, 100.0, -40.0]
    left, right = stereo.eye_states(state, separation=3.0)
    try:
        r = WgpuMeshRenderer(240, 180)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    on_plane = sphere((0.0, 0.0, 0.0))                 # the centre of rotation
    near = sphere((0.0, 0.0, 12.0))                    # 12 units nearer the camera
    dx_plane = _centroid_x(r.render(on_plane, left)) - _centroid_x(r.render(on_plane, right))
    dx_near = _centroid_x(r.render(near, left)) - _centroid_x(r.render(near, right))
    assert abs(dx_plane) < 0.5, dx_plane
    assert dx_near > 3.0, dx_near


def test_compose_lays_the_eyes_out():
    from chimol.render.stereo import compose

    left = np.zeros((4, 6, 3), np.uint8)
    left[..., 0] = 200
    right = np.zeros((4, 6, 3), np.uint8)
    right[..., 1:] = 100
    assert compose("sbs", left, right).shape == (4, 12, 3)
    assert compose("tb", left, right).shape == (8, 6, 3)
    ana = compose("anaglyph", left, right)
    assert ana.shape == (4, 6, 3)
    assert ana[0, 0, 0] == round(0.299 * 200) and ana[0, 0, 1] == 100


def test_the_panorama_puts_front_centre_back_edges_up_top():
    from chimol.render.stereo import _FACES, equirectangular

    def face(view_state, size):
        # Each face filled with its own index, read back from its forward.
        from chimol.core.camera.view_state import unpack_view_state

        f = -np.asarray(unpack_view_state(view_state).rotation)[2]
        k = int(np.argmax([float(np.dot(f, np.asarray(fw))) for fw, _u in _FACES]))
        return np.full((size, size, 3), 10 * (k + 1), np.uint8)

    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -30.0, 0.0, 0.0, 0.0, 1.0, 100.0, -40.0]
    pano = equirectangular(face, state, 256)
    assert pano.shape == (128, 256, 3)
    assert pano[64, 128, 0] == 10          # front at the centre
    assert pano[64, 1, 0] == 20 and pano[64, 254, 0] == 20   # back at both edges
    assert pano[1, 128, 0] == 50           # up along the top
    assert pano[126, 128, 0] == 60         # down along the bottom
    assert pano[64, 192, 0] == 30          # right a quarter turn right


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    errors = []
    app.cmd.set_error_callback(errors.append)
    app.errors = errors
    app.cmd.do(f"load {PDB}")
    app.cmd.do("as spheres")
    app.cmd.do("orient")
    yield app
    from chimol.core.settings.registry import set_setting

    set_setting("stereo_mode", "mono")
    app.close()


def test_png_writes_stereo_pairs_and_panoramas(app, tmp_path):
    from PIL import Image

    def shot(name, line):
        path = tmp_path / name
        app.cmd.do(line.format(path=path))
        return np.asarray(Image.open(path).convert("RGB")).astype(int)

    mono = shot("mono.png", "png {path}, 200, 150, supersample=1")
    sbs = shot("sbs.png", "png {path}, 200, 150, supersample=1, camera=sbs")
    tb = shot("tb.png", "png {path}, 200, 150, supersample=1, camera=tb")
    app.cmd.do("camera anaglyph, separation=4")
    ana = shot("ana.png", "png {path}, 200, 150, supersample=1")
    pano = shot("pano.png", "png {path}, 400, supersample=1, camera=360")
    assert not app.errors, app.errors
    assert mono.shape == (150, 200, 3)
    assert sbs.shape == (150, 400, 3) and tb.shape == (300, 200, 3)
    # Two different eyes, each close to the mono view.
    assert (np.abs(sbs[:, :200] - sbs[:, 200:]).max(-1) > 30).mean() > 0.005
    assert (np.abs(sbs[:, :200] - mono).max(-1) > 30).mean() < 0.3
    assert ana.shape == (150, 200, 3)
    assert pano.shape == (200, 400, 3)
    # The molecule is in front of the camera: the panorama's centre.
    lit = pano.max(-1) > 20
    assert lit[:, 150:250].sum() > 10 * max(lit[:, :50].sum() + lit[:, 350:].sum(), 1)
