"""Accessible volumes where IMP is not importable -- the browser page.

The obstacle radii of an AV are IMP's (``IMP.bff.imp_atom_radius``) times one
scale, and ``load_structure_with_vdw`` used to raise without IMP.bff. A page
has no IMP, so every ``add_dye`` there failed ("accessible volumes take IMP's
atom radii from IMP.bff, which is not importable") -- the labelling demo, the
T4L network, the NPC demo, the labelling tour and the FPS circle. The same
table now ships as data; these tests pin that it *is* IMP.bff's table, that the
IMP-free reader gives IMP.bff's rows, and that ``add_dye`` makes an AV with IMP
blocked.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

import chimol
from chimol.plugins.labelling import av

_DEMOS = pathlib.Path(chimol.__file__).resolve().parent / "data" / "demos"
_PDBS = sorted(str(p) for p in _DEMOS.glob("*.pdb"))


@pytest.fixture
def no_imp(monkeypatch):
    """IMP and LabelLib unimportable, and backend discovery re-run (the page)."""
    for name in ("IMP", "IMP.bff", "LabelLib"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(av, "_BACKENDS", [])
    monkeypatch.setattr(av, "_ACTIVE", "auto")
    monkeypatch.setattr(av, "_IMP_BFF_ABSENT", None)
    monkeypatch.setattr(av, "_FALLBACK_WARNED", False)


def test_the_shipped_table_is_imp_bffs():
    bff = pytest.importorskip("IMP.bff")
    table, default = av._imp_atom_radii()
    assert len(table) == bff.get_number_of_imp_atom_radii()
    assert default == bff.get_imp_atom_default_radius()
    for (res, atom), value in table.items():
        assert bff.imp_atom_radius(res, atom) == value, (res, atom)


@pytest.mark.parametrize("pdb", _PDBS, ids=[pathlib.Path(p).stem for p in _PDBS])
def test_without_imp_the_rows_and_radii_are_imp_bffs(pdb):
    bff = pytest.importorskip("IMP.bff")
    for scale in (bff.AV_DEFAULT_RADIUS_SCALE, 0.7):
        ours = av._load_structure_with_imp_table(pdb, scale)
        theirs = np.asarray(bff.load_structure_with_vdw(pdb, scale), dtype=float).reshape(-1, 4)
        assert ours.shape == theirs.shape
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_load_structure_with_vdw_needs_no_imp(no_imp):
    pdb = str(_DEMOS / "148l.pdb")
    xyzr = av.load_structure_with_vdw(pdb)
    assert xyzr.shape[1] == 4 and len(xyzr) > 1000
    # IMP's radii, not one constant: a backbone N and a carbonyl O differ
    assert len(np.unique(np.round(xyzr[:, 3], 6))) > 3


def test_add_dye_makes_an_av_without_imp(no_imp):
    """The page's failing command, replayed with IMP and LabelLib blocked."""
    from chimol.commands.command import Cmd
    from chimol.core.viewer import Viewer
    from chimol.hosts.base import ViewerHost
    from chimol.viewport.headless import SceneSink

    viewer = Viewer(renderer_factory=SceneSink)
    host = ViewerHost(viewer)
    cmd = Cmd(None)
    host.cmd = cmd
    cmd.set_window(host)
    errors: list[str] = []
    cmd.set_error_callback(errors.append)
    cmd.do(f'load "{_DEMOS / "148l.pdb"}"')
    cmd.do("add_dye resi 119 and name CB, AV1 20 4.5 3.5")
    assert errors == [], errors
    assert av.select_backend("auto") == "numpy"
    avs = [e.state.av for e in viewer.objects.values() if getattr(e.state, "av", None) is not None]
    assert len(avs) == 1
    assert avs[0].n_points > 100
    assert np.isfinite(avs[0].mean_position).all()


def test_positions_computed_at_the_same_time_all_find_a_backend(monkeypatch):
    """Of three clouds of a plan one was missing: its thread saw a half-filled list."""
    import threading
    import time

    from chimol.plugins.labelling import av

    real = av._find_backends

    def slowly():
        found = real()
        time.sleep(0.1)
        return found

    monkeypatch.setattr(av, "_BACKENDS", [])
    monkeypatch.setattr(av, "_ACTIVE", "auto")
    monkeypatch.setattr(av, "_find_backends", slowly)
    seen = []
    threads = [threading.Thread(target=lambda: seen.append(av.available_backends())) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(seen) == 8 and all("numpy" in names for names in seen)
    assert len(av._BACKENDS) == 3
