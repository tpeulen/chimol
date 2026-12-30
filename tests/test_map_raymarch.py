"""PRD-128 WP12: in-memory maps on the GPU raymarch -- one volume renderer.

A map's image style is drawn by the `.tomo.pto` raymarch, placed in its
object's scene frame. Asserted on pixels: an off-centre Gaussian blob in an
anisotropic grid lands on the atom it was centred on (within a pixel; half a
voxel of misplacement is ~4 px here, the scene scale or the raw centre a
whole picture); a map on its own lands where the CPU planes put it; the map
is drawn by the raymarch (no plane mesh in the scene, raymarch tiles drawn),
and below the first transfer-function stop the volume is transparent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"
LEVELS = [{"level": 0.3, "color": (1, 1, 1, 1.0), "style": "image"},
          {"level": 1.0, "color": (1, 1, 1, 1.0), "style": "image"}]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setenv("CHIMOL_MAP_CACHE", str(tmp_path / "maps"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(480, 360), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    errors = []
    app.cmd.set_error_callback(errors.append)
    app.errors = errors
    yield app
    app.close()


def _blob(target, *, index=(10, 30, 8), shape=(48, 40, 32), step=(0.8, 1.0, 1.25)):
    from chimol.core.model.volume import VolumeGrid

    step = np.asarray(step, dtype=float)
    origin = np.asarray(target, dtype=float) - np.asarray(index) * step
    pos = origin + np.indices(shape).reshape(3, -1).T * step
    r2 = ((pos - target) ** 2).sum(1)
    values = np.exp(-r2 / (2 * 1.5 ** 2)).reshape(shape).astype(np.float32)
    return VolumeGrid.from_array(values, origin=origin, step=step, name="blob")


def _centroid(img):
    mask = img.max(-1) > 40
    ys, xs = np.nonzero(mask)
    return mask.sum(), np.array([xs.mean(), ys.mean()]) if mask.any() else None


def _grab(app):
    return app.renderer.grab_image(chrome=False)[..., :3].astype(int)


def test_an_off_centre_blob_lands_on_its_atom(app):
    app.cmd.do(f"load {PDB}")
    viewer = app.viewer
    entry = next(iter(viewer.objects.values()))
    atoms = entry.state.atoms
    ca = (np.char.strip(atoms["atom_name"].astype(str)) == "CA") & (atoms["res_id"] == 10)
    target = np.asarray(atoms["xyz"][ca][0], dtype=float)
    map_id = viewer.add_volume(_blob(target), levels=LEVELS)
    app.cmd.do("hide everything")
    assert not app.errors, app.errors

    # Drawn by the raymarch: no plane mesh for the map, a volume view pushed.
    scene = viewer.get_current_scene()
    assert not [o for o in scene.objects if str(o.id).startswith(f"{map_id}:volume")]
    assert map_id in viewer.__dict__.get("_map_volume_views", {})
    count, blob = _centroid(_grab(app))
    # Transparent below the first stop: a blob, not the grid's box.
    assert 100 < count < 3000, count

    viewer.set_object_visible(map_id, False)
    app.cmd.do("show spheres, resi 10 and name CA")
    _count, atom = _centroid(_grab(app))
    assert np.linalg.norm(blob - atom) < 1.0, (blob, atom)


def test_a_map_alone_lands_where_the_planes_put_it(app, monkeypatch):
    from chimol.render import map_volume

    target = np.array([31.0, -12.0, 7.5])
    viewer = app.viewer
    map_id = viewer.add_volume(_blob(target, index=(36, 8, 22)), levels=LEVELS)
    _n, marched = _centroid(_grab(app))
    assert map_id in viewer.__dict__.get("_map_volume_views", {})

    monkeypatch.setattr(map_volume, "ENABLED", False)
    entry = viewer.objects[map_id]
    entry.built_scene_objects = None
    viewer.update_view()
    assert map_id not in viewer.__dict__.get("_map_volume_views", {})
    _n, planes = _centroid(_grab(app))
    # The planes sample the blob on the grid's own lattice, so their
    # centroid is good to about a pixel.
    assert np.linalg.norm(marched - planes) < 1.5, (marched, planes)
    # And off-centre: the blob is not at the middle of the picture.
    assert np.linalg.norm(marched - np.array([240.0, 180.0])) > 20.0
