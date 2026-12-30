"""PRD-128 WP18: sticks through the application -- occlusion, lonely atoms,
``color atomic``, the ray tracer.

Asserted on rendered pixels: the per-atom baked occlusion darkens buried
side chains in the default (performance) mode, an atom shown as sticks with
no bond to draw is a ball, ``color atomic`` colours heteroatoms by element and
leaves carbons, and the ray-traced sticks cover what the rasteriser covers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(480, 360), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    errors = []
    app.cmd.set_error_callback(errors.append)
    app.errors = errors
    app.cmd.do(f"load {PDB}")
    yield app
    app.close()


def _img(app):
    return app.renderer.grab_image(chrome=False)[:, :, :3].astype(float)


def _residue_burial():
    """Residues of 148L (chain E) ranked by atoms within 10 A of their centroid."""
    xyz, resi = [], []
    for line in PDB.read_text().splitlines():
        if line.startswith("ATOM") and line[21] == "E":
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            resi.append(int(line[22:26]))
    xyz, resi = np.array(xyz), np.array(resi)
    ids = np.unique(resi)
    count = []
    for r in ids:
        c = xyz[resi == r].mean(axis=0)
        count.append(int((np.linalg.norm(xyz - c, axis=1) < 10.0).sum()))
    order = ids[np.argsort(count)]
    return order[-15:], order[:15]


def _red_luma(app, residues):
    """Mean red of the pixels the red residues own, the rest drawn blue."""
    sel = "+".join(str(int(r)) for r in residues)
    app.cmd.do("color blue")
    app.cmd.do(f"color red, resi {sel}")
    img = _img(app)
    mine = (img[:, :, 0] > img[:, :, 2] + 30) & (img[:, :, 0] > 30)
    assert mine.sum() > 200, mine.sum()
    return float(img[:, :, 0][mine].mean())


def test_buried_sticks_are_darker(app):
    """Performance mode: core residues' sticks are >= 15% darker than surface ones."""
    core, surface = _residue_burial()
    app.cmd.do("as sticks")
    app.cmd.do("orient")
    dark = _red_luma(app, core)
    light = _red_luma(app, surface)
    print(f"core/surface red luma {dark:.1f} / {light:.1f} = {dark / light:.3f}")
    assert dark <= 0.85 * light, (dark, light)


def test_an_atom_with_no_bond_shown_as_sticks_is_a_ball(app):
    app.cmd.do("hide everything")
    app.cmd.do("show sticks, resi 24 and name OH")
    app.cmd.do("orient resi 24")
    img = _img(app)
    drawn = np.abs(img - img[0, 0]).max(-1) > 8
    assert drawn.sum() > 30, "the lonely atom drew nothing"
    ys, xs = np.nonzero(drawn)
    # A disc: as wide as it is tall.
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    assert abs(w - h) <= 2, (w, h)


def test_color_atomic_colours_heteroatoms_and_keeps_carbon(app):
    app.cmd.do("color green")
    app.cmd.do("color atomic")
    assert not app.errors, app.errors
    app.cmd.do("hide everything")
    app.cmd.do("show spheres, resi 24 and name OH")
    app.cmd.do("orient resi 24 and name OH")
    oxygen = _img(app)
    app.cmd.do("hide everything")
    app.cmd.do("show spheres, resi 24 and name CZ")
    app.cmd.do("orient resi 24 and name CZ")
    carbon = _img(app)

    def dominant(img):
        drawn = np.abs(img - img[0, 0]).max(-1) > 8
        return img[drawn].mean(axis=0)

    o, c = dominant(oxygen), dominant(carbon)
    assert o[0] > o[1] + 40, o          # red oxygen
    assert c[1] > c[0] + 40, c          # green carbon kept

    # `byhetero` is the same verb, scoped to a selection: resi 25's oxygen
    # turns, resi 24's stays as it was set.
    app.cmd.do("color green")
    app.cmd.do("color byhetero, resi 25")
    app.cmd.do("hide everything")
    app.cmd.do("show spheres, resi 24 and name OH")
    app.cmd.do("orient resi 24 and name OH")
    still = dominant(_img(app))
    assert still[1] > still[0] + 40, still


def test_ray_traced_sticks_cover_the_raster(app, tmp_path):
    """The traced sticks and the raster sticks have the same silhouette.

    Coverage is read from the difference between a render over black and one
    over white (a pixel the sticks own does not change with the background),
    one sample per pixel centre on both sides, depth cue off -- so shading,
    the two renderers' lighting models and their filters drop out and only
    the geometry is compared.
    """
    from PIL import Image

    app.cmd.do("hide everything")
    app.cmd.do("show sticks, resi 24-26")
    app.cmd.do("util.cbag")
    app.cmd.do("orient resi 24-26")
    app.cmd.do("set depth_cue, 0")
    app.cmd.do("set antialias, 1")

    def coverage(kind):
        imgs = []
        for bg in ("black", "white"):
            app.cmd.do(f"bg_color {bg}")
            path = tmp_path / f"{kind}_{bg}.png"
            if kind == "raster":
                app.cmd.do(f"png {path}, 480, 360, supersample=1")
            else:
                app.cmd.do(f"ray {path}, 480, 360")
            imgs.append(np.asarray(Image.open(path).convert("RGB"), float))
        return 1.0 - (imgs[1] - imgs[0]).mean(-1) / 255.0 > 0.5

    raster, traced = coverage("raster"), coverage("traced")
    assert not app.errors, app.errors
    iou = (raster & traced).sum() / max((raster | traced).sum(), 1)
    assert raster.sum() > 3000
    assert iou >= 0.99, iou
