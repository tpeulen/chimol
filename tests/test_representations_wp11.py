"""PRD-128 WP11: tube helices and helix cross-sections, nucleotide styles,
wide lines, per-chain surfaces and thermal ellipsoids.

Asserted on rendered pixels: a tube helix is a solid cylinder where a ribbon
helix shows the background between its turns; every cross-section and every
nucleotide style draws its own picture; a line drawn ``n`` pixels wide is
``n`` pixels across; two chains surfaced separately leave a seam the joint
envelope fills; an ANISOU ellipsoid's silhouette has the tensor's aspect
ratio and grows with the probability level as the chi distribution says.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")

ROOT = Path(__file__).resolve().parents[1]
PDB = ROOT / "chimol" / "data" / "demos" / "148l.pdb"
DNA = ROOT / "tests" / "data" / "dna_fragment.pdb"


@pytest.fixture(autouse=True)
def _restore_display_config():
    """The display config is process-wide: undo what a test `set`."""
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
        app = ChimolApp(size=(480, 360), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    errors = []
    app.cmd.set_error_callback(errors.append)
    app.errors = errors
    yield app
    app.close()


def _img(app):
    return app.renderer.grab_image(chrome=False)[:, :, :3].astype(int)


def _drawn(img):
    return img.max(-1) > 12


def test_tube_helices_are_solid_where_ribbons_show_daylight(app):
    ndimage = pytest.importorskip("scipy.ndimage")
    app.cmd.do(f"load {PDB}")
    app.cmd.do("as cartoon")
    app.cmd.do("orient")

    def holes(img):
        d = _drawn(img)
        return int((ndimage.binary_fill_holes(d) & ~d).sum())

    ribbon = _img(app)
    app.cmd.do("set cartoon_helix_style, tube")
    tube = _img(app)
    assert not app.errors, app.errors
    assert (np.abs(ribbon - tube).max(-1) > 30).mean() > 0.05
    assert holes(tube) < 0.5 * holes(ribbon), (holes(tube), holes(ribbon))


def test_each_helix_cross_section_draws_its_own_picture(app):
    app.cmd.do(f"load {PDB}")
    app.cmd.do("as cartoon")
    app.cmd.do("orient")
    shots = {}
    for style in ("oval", "rectangle", "round", "barbell"):
        app.cmd.do(f"set cartoon_xsection, {style}")
        shots[style] = _img(app)
    assert not app.errors, app.errors
    names = list(shots)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert (np.abs(shots[a] - shots[b]).max(-1) > 30).mean() > 0.005, (a, b)
    app.cmd.do("set cartoon_xsection, wobbly")
    assert app.errors, "an unknown cross-section must be refused"


def test_barbell_profile_is_a_plate_between_two_beads():
    from chimol.geometry.cartoon_styles import make_barbell_shape

    v, n = make_barbell_shape(16, 0.5, 1.4)
    assert np.isclose(v[:, 1].max(), 1.4) and np.isclose(v[:, 1].min(), -1.4)
    assert np.isclose(np.abs(v[:, 2]).max(), 0.5, atol=0.02)
    # The plate's vertices (normals along +-z) are half the beads' thickness.
    plate = np.abs(n[:, 2]) > 0.999
    assert plate.sum() == 4 and np.allclose(np.abs(v[plate, 2]), 0.25)
    assert np.allclose(np.linalg.norm(n[:, 1:], axis=1), 1.0)


def test_each_nucleotide_style_draws_its_own_picture(app):
    app.cmd.do(f"load {DNA}")
    app.cmd.do("as cartoon")
    app.cmd.do("orient")
    shots = {}
    for style in ("ladder", "slab", "stubs", "tube"):
        app.cmd.do(f"set cartoon_nuc_style, {style}")
        shots[style] = _img(app)
    assert not app.errors, app.errors
    names = list(shots)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert (np.abs(shots[a] - shots[b]).max(-1) > 30).mean() > 0.002, (a, b)
    # The bases are drawn at all: a DNA-only file has a nucleic trace (the
    # built-in reader used to make one of proteins' CA atoms only).
    assert _drawn(shots["slab"]).mean() > _drawn(shots["stubs"]).mean()


@pytest.mark.parametrize("width", [1.0, 3.0, 6.0])
def test_a_line_is_as_wide_as_it_says(width):
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    pts = np.array([[-8.0, 0.0, 0.0], [8.0, 0.0, 0.0]], np.float32)
    obj = scene.SceneObject("l", scene.Geometry(
        kind="line", positions=pts, colors=np.ones((2, 4), np.float32),
        meta={"width": width}))
    packed = pack.pack_scene(scene.Scene(objects=[obj], center=(0, 0, 0), radius=10.0))
    try:
        r = WgpuMeshRenderer(240, 180)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -40.0, 0, 0, 0, 1.0, 100.0, -45.0]
    img = r.render(packed, state, depth_cue={"enabled": False}).astype(int)
    column = _drawn(img[:, 120:121, :3])[:, 0]
    assert abs(int(column.sum()) - width) <= 1, (column.sum(), width)


def _two_chains(tmp_path, gap=4.4):
    lines, k = [], 1
    for chain, cx in (("A", -gap), ("B", gap)):
        for dx in (-1.5, 0.0, 1.5):
            for dy in (-1.5, 0.0, 1.5):
                for dz in (-1.5, 0.0, 1.5):
                    lines.append("ATOM  %5d  C   ALA %s%4d    %8.3f%8.3f%8.3f  1.00  0.00"
                                 "           C" % (k, chain, k, cx + dx, dy, dz))
                    k += 1
    path = tmp_path / "two.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


def test_a_surface_per_chain_leaves_the_seam_open(app, tmp_path):
    app.cmd.do(f"load {_two_chains(tmp_path)}")
    app.cmd.do("hide everything")
    app.cmd.do("transparency 0, target=all")
    app.cmd.do("surface")
    app.cmd.do("orient")
    app.cmd.do("zoom all, 15")
    joined = _drawn(_img(app))
    app.cmd.do("surface by_chain=1")
    apart = _drawn(_img(app))
    assert not app.errors, app.errors
    col = joined.shape[1] // 2
    assert apart[:, col].sum() < 0.85 * joined[:, col].sum(), (
        apart[:, col].sum(), joined[:, col].sum())
    # Away from the seam the two pictures agree.
    assert (joined[:, :col - 40] != apart[:, :col - 40]).mean() < 0.02


def _aniso(tmp_path):
    lines = []
    for k, (xyz, u) in enumerate([((0.0, 0.0, 0.0), (4000, 400, 400, 0, 0, 0))], 1):
        lines.append("ATOM  %5d  C   ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C"
                     % (k, k, *xyz))
        lines.append("ANISOU%5d  C   ALA A%4d  %7d%7d%7d%7d%7d%7d       C" % (k, k, *u))
    path = tmp_path / "aniso.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


def test_an_ellipsoid_has_its_tensors_shape(app, tmp_path):
    from chimol.plugins.representations.ellipsoids import probability_scale

    assert probability_scale(0.5) == pytest.approx(1.5382, abs=1e-3)
    app.cmd.do(f"load {_aniso(tmp_path)}")
    app.cmd.do("hide everything")
    app.cmd.do("show ellipsoids")
    app.cmd.do("set_view (1,0,0, 0,1,0, 0,0,1, 0,0,-800, 0,0,0, 600,1000,-8)")

    def extent():
        d = _drawn(_img(app))
        ys, xs = np.nonzero(d)
        assert xs.size > 50
        return xs.max() - xs.min() + 1, ys.max() - ys.min() + 1

    w50, h50 = extent()
    assert not app.errors, app.errors
    # U11 = 0.4, U22 = 0.04 A^2: the long axis is sqrt(10) times the short one.
    assert w50 / h50 == pytest.approx(np.sqrt(10.0), rel=0.12), (w50, h50)
    app.cmd.do("set ellipsoid_probability, 0.9")
    w90, _h90 = extent()
    assert w90 / w50 == pytest.approx(probability_scale(0.9) / probability_scale(0.5), rel=0.08)
