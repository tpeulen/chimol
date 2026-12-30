"""PRD-128: pseudobonds -- dashed bonds between atom pairs, from files.

Asserted on rendered pixels: a pseudobond is drawn dashed between its two
atoms in its own colour; `pbond_color satisfied, d` paints it green within
``d`` and red beyond, and a trajectory frame that stretches it turns it red
(the bond is re-measured on the current frame); hiding the group's object
removes it. The two file formats are parsed (and the shipped examples load
against 148L).
"""
from __future__ import annotations

from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[1]
PDB = ROOT / "chimol" / "data" / "demos" / "148l.pdb"
EXAMPLES = ROOT / "examples" / "pseudobonds"


# -- files and geometry (no GPU) ------------------------------------------- #

def test_dash_pieces_start_and_stop_at_the_atoms():
    from chimol.geometry.pseudobonds import dash_pieces

    a = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    b = np.array([[9.0, 0.0, 0.0], [1.0, 1.0, 8.0]])
    pieces, owner = dash_pieces(a, b, 5)
    assert pieces.shape == (10, 2, 3)
    assert list(owner) == [0] * 5 + [1] * 5
    np.testing.assert_allclose(pieces[0, 0], a[0])
    np.testing.assert_allclose(pieces[4, 1], b[0])
    # Five dashes and four gaps of one ninth of the length each.
    np.testing.assert_allclose(np.linalg.norm(pieces[:5, 1] - pieces[:5, 0], axis=1), 1.0)
    np.testing.assert_allclose(pieces[1, 0, 0] - pieces[0, 1, 0], 1.0)
    whole, _ = dash_pieces(a, b, 0)
    assert whole.shape == (2, 2, 3)


def test_pair_list_and_crosslink_table_are_parsed(tmp_path):
    from chimol.plugins.pseudobonds.files import read_pseudobond_file, spec_to_selection

    pairs = read_pseudobond_file(EXAMPLES / "t4l_fret_pairs.pb")
    assert pairs.kind == "pairs" and len(pairs.records) == 4 and pairs.dashes == 7
    assert pairs.records[0].a == "E/8/CA" and pairs.records[0].color == "orange"
    assert pairs.records[0].radius == pytest.approx(0.35)
    assert pairs.records[3].color == "0.4,0.9,0.4"
    xl = read_pseudobond_file(EXAMPLES / "t4l_crosslinks.csv")
    assert xl.kind == "crosslinks" and len(xl.records) == 11
    assert xl.records[0].residues == ("16", "19") and xl.records[0].notes == {"score": "12.1"}

    alt = tmp_path / "xinet.csv"
    alt.write_text("Protein1,SeqPos1,Protein2,SeqPos2\nE,5,E,9\n")
    assert read_pseudobond_file(alt).records[0].residues == ("5", "9")

    names = ["148l", "other"]
    assert spec_to_selection("E/124/CA", names) == "chain E and resi 124 and name CA"
    assert spec_to_selection("/148l//E/124/CA", names) == \
        "148l and chain E and resi 124 and name CA"
    assert spec_to_selection("#2/B:30@CB", names) == "other and chain B and resi 30 and name CB"
    assert spec_to_selection("/A:57", names) == "chain A and resi 57"
    assert spec_to_selection("resi 4 and name CA", names) == "resi 4 and name CA"


# -- rendered ------------------------------------------------------------- #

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
    app.cmd.do("hide everything")
    app.cmd.do("set depth_cue, 0")
    yield app
    app.close()


def _img(app):
    return app.renderer.grab_image(chrome=False)[:, :, :3].astype(int)


def _structure(app):
    return next(e for e in app.viewer.objects.values()
                if getattr(e.state, "pseudobonds", None) is None)


def _face_on_pair(app):
    """Two CA residues 20-30 A apart across the screen, the camera looking
    down the scene's -z (identity rotation), so the bond is seen side on."""
    view = list(app.viewer.get_view_state())
    view[:9] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    app.viewer.set_view_state(view)
    atoms = _structure(app).state.atoms
    ca = np.char.strip(atoms["atom_name"].astype(str)) == "CA"
    xyz = np.asarray(atoms["xyz"], dtype=float)[ca]
    resi = np.asarray(atoms["res_id"]).astype(int)[ca]
    d = xyz[:, None, :] - xyz[None, :, :]
    length = np.linalg.norm(d, axis=-1)
    good = (length > 20) & (length < 30) & (np.abs(d[..., 2]) < 1.5)
    good &= resi[:, None] < resi[None, :]
    i, j = np.argwhere(good)[0]
    return int(resi[i]), int(resi[j]), float(length[i, j])


def test_a_pseudobond_is_a_dashed_cylinder_in_its_colour(app):
    r1, r2, _ = _face_on_pair(app)
    app.cmd.do(f"pbond E/{r1}/CA, E/{r2}/CA, color=red, radius=0.8")
    app.cmd.do("pbond_style labels=off")
    assert not app.errors, app.errors
    img = _img(app)
    red = (img[..., 0] > 60) & (img[..., 1] < 0.3 * img[..., 0]) & (img[..., 2] < 0.3 * img[..., 0])
    assert red.sum() > 150, red.sum()
    assert (img.max(-1) > 30).sum() < red.sum() * 1.2      # nothing else drawn
    # Walk the drawn line's principal axis: the coverage switches on and off
    # once per gap (nine dashes, eight gaps).
    ys, xs = np.nonzero(red)
    pts = np.stack([xs, ys], 1).astype(float)
    centre = pts.mean(0)
    axis = np.linalg.svd(pts - centre, full_matrices=False)[2][0]
    t = (pts - centre) @ axis
    bins = np.histogram(t, bins=np.arange(t.min(), t.max() + 1.0, 1.0))[0] > 0
    runs = int((bins[1:] & ~bins[:-1]).sum()) + int(bins[0])
    assert runs == 9, runs

    app.cmd.do("pbond_style dashes=0")
    solid = _img(app)
    ys, xs = np.nonzero(solid[..., 0] > 60)
    t = (np.stack([xs, ys], 1) - centre) @ axis
    bins = np.histogram(t, bins=np.arange(t.min(), t.max() + 1.0, 1.0))[0] > 0
    assert bins.all()


def test_satisfaction_colour_follows_the_trajectory(app):
    viewer = app.viewer
    entry = _structure(app)
    atoms = entry.state.atoms
    xyz = np.asarray(atoms["xyz"], dtype=float)
    resi = np.asarray(atoms["res_id"]).astype(int)
    stretched = xyz.copy()
    r1, r2, d0 = _face_on_pair(app)
    stretched[resi == r2] += np.array([25.0, 0.0, 0.0])
    viewer.set_frames(np.stack([xyz, stretched]), object_id=entry.object_id, active_frame=0)
    app.cmd.do(f"pbond E/{r1}/CA, E/{r2}/CA, radius=0.8")
    app.cmd.do("pbond_style labels=off")
    app.cmd.do(f"pbond_color satisfied, {d0 + 3.0:.1f}")
    assert not app.errors, app.errors

    def tally(img):
        green = (img[..., 1] > 80) & (img[..., 0] < 0.6 * img[..., 1])
        red = (img[..., 0] > 80) & (img[..., 1] < 0.4 * img[..., 0])
        return int(green.sum()), int(red.sum())

    g0, r0 = tally(_img(app))
    viewer.set_active_frame(1, object_id=entry.object_id)
    g1, r1 = tally(_img(app))
    assert g0 > 200 and r0 < 0.05 * g0, (g0, r0)
    assert r1 > 200 and g1 < 0.05 * r1, (g1, r1)
    lengths = next(e for e in viewer.objects.values()
                   if getattr(e.state, "pseudobonds", None))
    assert lengths.state.pseudobonds["lengths"][0] > d0 + 3.0


def test_hiding_the_group_removes_it(app):
    r1, r2, _ = _face_on_pair(app)
    app.cmd.do(f"pbond E/{r1}/CA, E/{r2}/CA, color=red, radius=0.8, name=xl")
    shown = _img(app)
    assert (shown.max(-1) > 30).sum() > 150
    app.cmd.do("disable xl")
    assert not app.errors, app.errors
    assert (_img(app).max(-1) > 30).sum() == 0


def test_the_examples_load_with_their_colours(app):
    app.cmd.do(f"pbond_load {EXAMPLES / 't4l_fret_pairs.pb'}")
    app.cmd.do(f"pbond_load {EXAMPLES / 't4l_crosslinks.csv'}")
    assert not app.errors, app.errors
    groups = {e.name: e.state.pseudobonds for e in app.viewer.objects.values()
              if getattr(e.state, "pseudobonds", None)}
    assert set(groups) == {"t4l_fret_pairs", "t4l_crosslinks"}
    fret = groups["t4l_fret_pairs"]
    assert len(fret["bonds"]) == 4 and fret["dashes"] == 7
    np.testing.assert_allclose(fret["radii"], 0.35)
    np.testing.assert_allclose(fret["colors"][3], (0.4, 0.9, 0.4, 1.0))
    assert len(groups["t4l_crosslinks"]["bonds"]) == 11
    app.cmd.do("pbond_style t4l_fret_pairs, labels=off")
    app.cmd.do("disable t4l_crosslinks")
    img = _img(app)
    cyan = (img[..., 2] > 80) & (img[..., 1] > 80) & (img[..., 0] < 0.4 * img[..., 2])
    orange = (img[..., 0] > 100) & (img[..., 1] > 0.3 * img[..., 0]) \
        & (img[..., 1] < 0.85 * img[..., 0]) & (img[..., 2] < 0.3 * img[..., 0])
    assert cyan.sum() > 50 and orange.sum() > 100, (cyan.sum(), orange.sum())


def test_the_ray_tracer_draws_pseudobonds_at_their_radius(app, tmp_path):
    from PIL import Image

    r1, r2, _ = _face_on_pair(app)
    app.cmd.do(f"pbond E/{r1}/CA, E/{r2}/CA, color=red, radius=0.8, name=thick")
    app.cmd.do(f"pbond E/{r1}/CA, E/{r2}/CA, color=red, radius=0.2, name=thin")
    app.cmd.do("pbond_style labels=off")
    app.cmd.do("disable thin")
    raster = (_img(app)[..., 0] > 60).sum()
    out = tmp_path / "pb.png"
    app.cmd.do(f"png {out}, 480, 360, ray=1")
    assert not app.errors, app.errors
    traced = np.asarray(Image.open(out).convert("RGB"), dtype=int)
    thick = (traced[..., 0] > 60).sum()
    assert 0.6 * raster < thick < 1.6 * raster, (raster, thick)
    app.cmd.do("enable thin")
    app.cmd.do("disable thick")
    app.cmd.do(f"png {out}, 480, 360, ray=1")
    thin = (np.asarray(Image.open(out).convert("RGB"), dtype=int)[..., 0] > 60).sum()
    assert thin < 0.5 * thick, (thin, thick)


# -- round 5: sessions and menus -------------------------------------------- #

def _groups(app):
    return {e.name: e.state.pseudobonds for e in app.viewer.objects.values()
            if getattr(e.state, "pseudobonds", None)}


def test_groups_survive_a_session_round_trip(app, tmp_path):
    """`session_save` / `session_load` bring the groups back, pointing at the reloaded atoms."""
    app.cmd.do(f"pbond_load {EXAMPLES / 't4l_fret_pairs.pb'}")
    app.cmd.do(f"pbond_load {EXAMPLES / 't4l_crosslinks.csv'}")
    app.cmd.do("pbond_color satisfied, 15, t4l_crosslinks")
    app.cmd.do("pbond_style t4l_fret_pairs, labels=off")
    app.cmd.do("pbond_style t4l_crosslinks, labels=off")
    assert not app.errors, app.errors
    before = _img(app)
    saved = {name: (len(g["bonds"]), g["dashes"], np.asarray(g["colors"]).copy(),
                    np.asarray(g["radii"]).copy()) for name, g in _groups(app).items()}

    path = tmp_path / "pb.cms"
    app.cmd.do(f"session_save {path}")
    app.cmd.do("delete all")
    assert not _groups(app) and _img(app).max() < 30
    app.cmd.do(f"session_load {path}")
    assert not app.errors, app.errors

    groups = _groups(app)
    assert set(groups) == set(saved)
    for name, (n, dashes, colors, radii) in saved.items():
        g = groups[name]
        assert len(g["bonds"]) == n and g["dashes"] == dashes
        np.testing.assert_allclose(g["colors"], colors)
        np.testing.assert_allclose(g["radii"], radii)
        for a, _ra, b, _rb in g["bonds"]:   # the references reach this viewer's objects
            assert a in app.viewer.objects and b in app.viewer.objects
    assert groups["t4l_crosslinks"]["color_mode"]["mode"] == "satisfied"
    assert groups["t4l_crosslinks"]["color_mode"]["threshold"] == 15
    # and they are drawn: the same picture as before the round trip
    after = _img(app)

    def coloured(img):
        return (img.max(-1) - img.min(-1)) > 60

    assert coloured(after).sum() > 100
    assert abs(int(coloured(after).sum()) - int(coloured(before).sum())) \
        < 0.05 * coloured(before).sum()


def test_the_menus_reach_the_commands(app):
    """Tools > Pseudobonds on the bar, and a pseudobonds submenu on every row's A menu."""
    from chimol.ui.menus.bar import menu_bar

    tools = dict(menu_bar())["Tools"]
    sub = next(e for e in tools if e.label == "Pseudobonds")
    commands = {e.label: e.command for e in sub.children}
    assert commands["Load pseudobonds…"] == "pbond_load {text}"
    assert "object:Action" not in dict(menu_bar())

    gui = app.renderer._internal_gui
    action = next(rows for key, _t, rows in gui.object_menus() if key == "A")
    pb = next(e for e in action if e.label == "pseudobonds")
    by_label = {e.label: e.command for e in pb.children}

    app.cmd.do(f"pbond_load {EXAMPLES / 't4l_fret_pairs.pb'}")
    said = []
    app.cmd.set_message_callback(said.append)
    # What a click on the row's entries runs (`{sele}` is the row's object).
    app.cmd.do(by_label["labels off"].replace("{sele}", "t4l_fret_pairs"))
    app.cmd.do(by_label["solid"].replace("{sele}", "t4l_fret_pairs"))
    app.cmd.do(by_label["lengths"].replace("{sele}", "t4l_fret_pairs"))
    assert not app.errors, app.errors
    g = _groups(app)["t4l_fret_pairs"]
    assert g["labels"] is False and g["dashes"] == 0
    assert any("t4l_fret_pairs: 4 pseudobond(s)" in line for line in said), said
