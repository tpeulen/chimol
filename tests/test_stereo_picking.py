"""PRD-128 round 5: picking in the live stereo modes.

`camera sbs|tb` draws each eye into its half of the scene column with its own
camera. A click there must pick with **that eye's** camera, in that half --
the mono camera over the whole column puts every atom somewhere else, so a
click on a drawn atom picked its neighbour or nothing.

Asserted against the drawn frame: one atom is shown as a sphere, the stereo
frame is rendered, the sphere's centroid is found in each half, and a click
there picks that atom (and the ray through it passes the atom); the mono
projection of the same click does not.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture(autouse=True)
def _restore_display_config():
    import copy

    from chimol.core.settings.config import _DISPLAY_CONFIG

    before = copy.deepcopy(dict(_DISPLAY_CONFIG))
    yield
    _DISPLAY_CONFIG.clear()
    _DISPLAY_CONFIG.update(before)


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(480, 320), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    app.cmd.do(f"load {PDB}")
    app.cmd.do("hide everything")
    yield app
    app.cmd.do("camera mono")
    app.close()


class _Click:
    def __init__(self, x, y):
        self._x, self._y = float(x), float(y)

    def x(self):
        return self._x

    def y(self):
        return self._y


def _frame(canvas):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    args = canvas.frame_arguments()
    r = WgpuMeshRenderer(canvas._gpu.width, canvas._gpu.height,
                         device=canvas._gpu.device, format=canvas._gpu.format)
    r.set_volumes([])
    img = r.render(args["scene"], args["view_state"], viewport=args["viewport"],
                   background=args["background"], lighting=args["lighting"],
                   target_radius=args["target_radius"], stereo=args["stereo"])
    return args, img.astype(int)


def _centroids(img, viewport, mode, ratio):
    """The sphere's centroid in each eye's part of the column, in logical pixels."""
    x, y, w, h = (int(round(v)) for v in viewport)
    column = img[y:y + h, x:x + w].max(-1) > 60
    out = []
    if mode == "sbs":
        parts = [(0, 0, w // 2, h), (w // 2, 0, w - w // 2, h)]
    else:
        parts = [(0, 0, w, h // 2), (0, h // 2, w, h - h // 2)]
    for px, py, pw, ph in parts:
        ys, xs = np.nonzero(column[py:py + ph, px:px + pw])
        assert xs.size > 20, "the sphere is not drawn in this eye"
        out.append(((x + px + xs.mean() + 0.5) / ratio, (y + py + ys.mean() + 0.5) / ratio))
    return out


@pytest.mark.parametrize("mode", ["sbs", "tb"])
def test_a_click_on_either_eye_picks_with_that_eyes_camera(app, mode):
    from chimol.render.picking import pick_atom_from_click

    viewer = app.viewer
    canvas = app.renderer
    # One atom off the centre of rotation, so the eyes see it in different places.
    app.cmd.do("show spheres, resi 3 and name CA")
    app.cmd.do("set depth_cue, 0")
    coords = np.asarray(viewer._all_atom_coords, dtype=float)
    atoms = viewer.objects[viewer.get_active_object_id()].state.atoms
    names = np.char.strip(atoms["atom_name"].astype(str))
    resi = np.asarray(atoms["res_id"]).astype(int)
    target = int(np.flatnonzero((names == "CA") & (resi == 3))[0])

    app.cmd.do(f"camera {mode}")
    args, img = _frame(canvas)
    assert args["stereo"]["mode"] == mode
    ratio = float(canvas._ratio())
    for cx, cy in _centroids(img, args["viewport"], mode, ratio):
        # The click on the drawn sphere picks its atom.
        assert pick_atom_from_click(coords, canvas, _Click(cx, cy), 4.0) == target
        # The ray through that pixel passes within the sphere of the atom.
        origin, direction = canvas.unproject_to_ray(cx, cy)
        offset = coords[target] - origin
        miss = np.linalg.norm(offset - direction * float(offset @ direction))
        assert miss < 1.0 * float(viewer._scale_factor)      # inside the CA's sphere
        # The mono camera would have put the atom elsewhere: no pick there.
        sx, sy, _ = canvas.project_to_screen(coords[target:target + 1])
        assert np.hypot(sx[0] - cx, sy[0] - cy) > 6.0


def test_mono_and_anaglyph_keep_the_one_camera(app):
    viewer = app.viewer
    canvas = app.renderer
    pts = np.asarray(viewer._all_atom_coords, dtype=float)[:50]
    mono = canvas.project_to_screen(pts)
    for mode in ("mono", "anaglyph"):
        app.cmd.do(f"camera {mode}")
        for at in ((10.0, 10.0), (400.0, 200.0)):
            got = canvas.project_to_screen_at(pts, at)
            assert np.array_equal(got[0], mono[0]) and np.array_equal(got[1], mono[1])
