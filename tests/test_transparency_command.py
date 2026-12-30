"""PRD-128 WP8: ``transparency <percent>, <selection>, target=...`` per object and family.

Asserted on rendered pixels (raster and ray traced): the target family alone
turns see-through, on the selected object alone; ``transparency 0`` makes the
shipped translucent surface opaque; a session keeps it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture
def app(tmp_path):
    import os

    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    app.cmd.do(f"load {PDB}")
    app.cmd.do("bg_color white")
    yield app
    app.close()


def _img(app):
    return app.renderer.grab_image(chrome=False)[:, :, :3].astype(float)


def _drawn(img):
    return np.abs(img - 255.0).max(-1) > 8


def test_atoms_turn_see_through_and_the_cartoon_does_not(app):
    app.cmd.do("as cartoon")
    app.cmd.do("show spheres")
    base = _img(app)
    app.cmd.do("transparency 70, target=atoms")
    see = _img(app)
    assert see[_drawn(base)].mean() > base[_drawn(base)].mean() + 15   # white shows through
    app.cmd.do("hide spheres")
    cartoon_alone = _img(app)
    app.cmd.do("transparency 70, target=atoms")
    assert np.abs(_img(app) - cartoon_alone).max() <= 1


def test_transparency_0_makes_the_shipped_surface_opaque(app):
    app.cmd.do("as surface")
    shipped = _img(app)
    app.cmd.do("transparency 0")
    opaque = _img(app)
    app.cmd.do("transparency 60")
    clear = _img(app)
    mask = _drawn(opaque)
    # Against white: the more opaque, the darker.
    assert opaque[mask].mean() < shipped[mask].mean() < clear[mask].mean()


def test_only_the_selected_object(app):
    app.cmd.do(f"load {PDB}, other")
    app.cmd.do("as spheres")
    app.cmd.do("translate [60, 0, 0], other")
    app.cmd.do("zoom all")
    base = _img(app)
    app.cmd.do("transparency 70, other, target=atoms")
    after = _img(app)
    changed = np.abs(after - base).max(-1) > 2
    xs = np.nonzero(changed)[1]
    assert len(xs) > 50
    side = xs.mean() > base.shape[1] / 2
    assert ((xs > base.shape[1] / 2) == side).mean() > 0.98


def test_the_ray_tracer_honours_it(app, tmp_path):
    from PIL import Image

    app.cmd.do("as spheres")
    solid, clear = tmp_path / "solid.png", tmp_path / "clear.png"
    app.cmd.do(f"png {solid}, 160, 120, ray=1")
    app.cmd.do("transparency 70, target=atoms")
    app.cmd.do(f"png {clear}, 160, 120, ray=1")
    a = np.asarray(Image.open(solid).convert("RGB"), float)
    b = np.asarray(Image.open(clear).convert("RGB"), float)
    mask = _drawn(a)
    assert mask.mean() > 0.05
    assert b[mask].mean() > a[mask].mean() + 15


def test_a_session_keeps_it(app, tmp_path):
    app.cmd.do("as spheres")
    app.cmd.do("transparency 70, target=atoms")
    image = _img(app)
    path = tmp_path / "t.chimol"
    app.cmd.do(f"save {path}")
    app.cmd.do("delete all")
    app.cmd.do(f"load {path}")
    assert np.abs(_img(app) - image).max() <= 2
