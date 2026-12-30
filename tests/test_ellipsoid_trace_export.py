"""PRD-128: ANISOU ellipsoids in the ray tracer and in mesh export.

Asserted: the traced picture of three differently oriented ellipsoids covers
what the rasteriser's analytic impostor covers (IoU >= 0.97 on a
black/white background pair), and is lit (its shading varies across each
ellipsoid); the tessellation puts every vertex on its ellipsoid's surface
with the inverse-transpose normal; the mesh export carries one closed
ellipsoid per atom.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("wgpu")


@pytest.fixture(autouse=True)
def _restore_display_config():
    """The display config is process-wide: undo what a test `set`."""
    import copy

    from chimol.core.settings.config import _DISPLAY_CONFIG

    before = copy.deepcopy(dict(_DISPLAY_CONFIG))
    yield
    _DISPLAY_CONFIG.clear()
    _DISPLAY_CONFIG.update(before)

ANISOU = [((0.0, 0.0, 0.0), (4000, 400, 900, 0, 0, 0)),
          ((9.0, 3.0, 0.0), (1500, 1500, 400, 900, 0, 0)),
          ((-8.0, -4.0, 2.0), (800, 2500, 800, 0, 300, -500))]


def _pdb(tmp_path):
    lines = []
    for k, (xyz, u) in enumerate(ANISOU, 1):
        lines.append("ATOM  %5d  C   ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C"
                     % (k, k, *xyz))
        lines.append("ANISOU%5d  C   ALA A%4d  %7d%7d%7d%7d%7d%7d       C" % (k, k, *u))
    path = tmp_path / "aniso.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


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
    app.cmd.do(f"load {_pdb(tmp_path)}")
    app.cmd.do("hide everything")
    app.cmd.do("show ellipsoids")
    app.cmd.do("set depth_cue, 0")
    app.cmd.do("set antialias, 1")
    app.cmd.do("set_view (1,0,0, 0,1,0, 0,0,1, 0,0,-650, 0,0,0, 400,900,-20)")
    yield app
    app.close()


def test_the_tessellation_lies_on_the_ellipsoid():
    from chimol.geometry.ellipsoid_mesh import ellipsoid_mesh

    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    axes = (q * np.array([3.0, 1.0, 0.5])[:, None])[None]      # rows: semi-axes
    centre = np.array([[1.0, -2.0, 0.5]])
    verts, normals, faces, _ = ellipsoid_mesh(centre, axes)
    local = (verts - centre) @ np.linalg.inv(axes[0])
    np.testing.assert_allclose(np.linalg.norm(local, axis=1), 1.0, atol=1e-9)
    # The gradient of |x A^-1|^2 is the normal direction.
    grad = local @ np.linalg.inv(axes[0]).T
    grad /= np.linalg.norm(grad, axis=1, keepdims=True)
    np.testing.assert_allclose(np.abs((grad * normals).sum(1)), 1.0, atol=1e-9)
    # Outward-wound: each face normal points away from the centre.
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert ((n * (tri.mean(1) - centre)).sum(1) > 0).all()


def _coverage(app, tmp_path, ray):
    from PIL import Image

    shots = []
    for bg in ("black", "white"):
        app.cmd.do(f"bg_color {bg}")
        path = tmp_path / f"{bg}_{ray}.png"
        app.cmd.do(f"png {path}, 320, 240{', ray=1' if ray else ''}, supersample=1")
        shots.append(np.asarray(Image.open(path).convert("RGB"), dtype=int))
    black, white = shots
    return np.abs(black - white).max(-1) < 60, black


def test_the_tracer_draws_ellipsoids_where_the_raster_does(app, tmp_path):
    raster, _ = _coverage(app, tmp_path, False)
    traced, image = _coverage(app, tmp_path, True)
    assert not app.errors, app.errors
    assert raster.sum() > 300
    iou = (raster & traced).sum() / (raster | traced).sum()
    assert iou >= 0.97, iou
    lum = image[traced].mean(-1)
    assert lum.std() > 10.0          # lit, not a flat silhouette


def test_mesh_export_carries_the_ellipsoids(app):
    from chimol.io.mesh_export import scene_mesh_objects

    canvas = app.renderer
    objects = [o for o in scene_mesh_objects(canvas._packed, hollow=False)
               if "ellipsoid" in o["name"]]
    assert len(objects) == 1
    entry = objects[0]
    from chimol.geometry.ellipsoid_mesh import icosphere

    per = icosphere(3)[0].shape[0]
    assert entry["verts"].shape[0] == len(ANISOU) * per
    assert entry["faces"].max() < entry["verts"].shape[0]
    # Closed: every edge is shared by exactly two faces.
    f = entry["faces"]
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 2).all()
