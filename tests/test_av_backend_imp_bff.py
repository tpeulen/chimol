"""The IMP.bff AV backend is the one that runs when IMP.bff is installed.

It was not: the backend imported ``IMP.bff.fret.av``, a Python subpackage
IMP.bff no longer ships, so the import failed, the backend registered as
disabled, and every AV silently came from LabelLib or the coarse numpy model.
These tests pin the door IMP.bff actually has, the defaults an omitted
parameter takes there, and the warning a genuinely absent IMP.bff produces.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from chimol.plugins.labelling import av

PDB = str(Path(av.__file__).resolve().parents[2] / "data" / "demos" / "148l.pdb")
SITE = {"chain_identifier": "E", "residue_seq_number": 72, "atom_name": "CB"}


@pytest.fixture
def fresh_backends(monkeypatch):
    """Backend discovery re-run from scratch, restored afterwards."""
    monkeypatch.setattr(av, "_BACKENDS", [])
    monkeypatch.setattr(av, "_ACTIVE", "auto")
    monkeypatch.setattr(av, "_IMP_BFF_ABSENT", None)
    monkeypatch.setattr(av, "_FALLBACK_WARNED", False)


def test_imp_bff_installed_means_imp_bff_computes_with_its_declared_defaults(
    fresh_backends, monkeypatch
):
    bff = pytest.importorskip("IMP.bff")
    calls = []
    real = bff.get_av_from_pdb

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(bff, "get_av_from_pdb", spy)

    assert av.imp_bff_absent_reason() is None
    assert av.available_backends()[0] == "imp-bff"
    result = av.compute_av(PDB, dict(SITE))
    assert av.active_backend() == "imp-bff"
    assert len(calls) == 1, "the AV did not come from IMP.bff"

    _, chain, resseq, atom, ll, lw, r1, r2, r3, grid, clearance, stencil, scale = calls[0]
    assert (chain, resseq, atom) == ("E", 72, "CB")
    assert ll == bff.AV_DEFAULT_LINKER_LENGTH
    assert lw == bff.AV_DEFAULT_LINKER_WIDTH
    assert (r1, r2, r3) == (bff.AV_DEFAULT_RADIUS1, 0.0, 0.0)
    assert grid == pytest.approx(bff.AV_DEFAULT_SIMULATION_GRID_RESOLUTION)
    # Undeclared clearance is the allowed sphere, on (owner, 2026-10-12): FPS's
    # 0.5 x linker width, IMP.bff's AV_DEFAULT_ALLOWED_SPHERE at this width
    # (was the -1 "derive" sentinel, the same volume).
    assert clearance == bff.AV_DEFAULT_ALLOWED_SPHERE == 2.25
    # Undeclared link search is IMP.bff's default: the hop out of the seed only.
    assert stencil == bff.av_default_search_stencil() == 74
    # The obstacles are IMP's radii times IMP.bff's one scale (owner, 2026-10-12).
    assert scale == bff.AV_DEFAULT_RADIUS_SCALE == 0.84

    assert result.n_points > 1000
    assert result.grid_step == pytest.approx(bff.AV_DEFAULT_SIMULATION_GRID_RESOLUTION)
    # The grid IMP.bff returns describes its own cloud (no rebuild needed).
    assert result._grid_describes_the_cloud(result.density, result.grid_origin)


def test_a_declared_clearance_reaches_imp_bff_exactly(fresh_backends, monkeypatch):
    bff = pytest.importorskip("IMP.bff")
    calls = []
    real = bff.get_av_from_pdb
    monkeypatch.setattr(
        bff, "get_av_from_pdb", lambda *a: calls.append(a) or real(*a)
    )
    av.compute_av(PDB, {**SITE, "allowed_sphere_radius": 2.75})
    assert calls[0][-3] == 2.75


def test_an_undeclared_clearance_is_the_allowed_sphere_on(fresh_backends, monkeypatch):
    """Owner, 2026-10-12: the allowed sphere is on by default, at FPS's 2.25 A."""
    bff = pytest.importorskip("IMP.bff")
    calls = []
    real = bff.get_av_from_pdb
    monkeypatch.setattr(
        bff, "get_av_from_pdb", lambda *a: calls.append(a) or real(*a)
    )
    av.compute_av(PDB, dict(SITE))
    assert calls[0][-3] == bff.AV_DEFAULT_ALLOWED_SPHERE == 2.25


def test_a_declared_link_search_reaches_imp_bff(fresh_backends, monkeypatch):
    """A position's fps.json ``link_search`` picks the stencil; without one IMP.bff's setting does."""
    bff = pytest.importorskip("IMP.bff")
    calls = []
    real = bff.get_av_from_pdb
    monkeypatch.setattr(
        bff, "get_av_from_pdb", lambda *a: calls.append(a) or real(*a)
    )
    fast = av.compute_av(PDB, dict(SITE))
    fps = av.compute_av(PDB, {**SITE, "link_search": "fps"})
    monkeypatch.setenv("IMP_BFF_AV_LINK_SEARCH", "fps")
    av.compute_av(PDB, dict(SITE))
    assert [c[-2] for c in calls] == [74, 342, 342]
    # FPS's search reaches what the stencil walks around: more volume, never less.
    assert fps.n_points > fast.n_points


def test_a_declared_radius_scale_reaches_imp_bff(fresh_backends, monkeypatch):
    """A position's ``radius_scale`` is the factor on IMP's radii at the file door."""
    bff = pytest.importorskip("IMP.bff")
    calls = []
    real = bff.get_av_from_pdb
    monkeypatch.setattr(
        bff, "get_av_from_pdb", lambda *a: calls.append(a) or real(*a)
    )
    small = av.compute_av(PDB, {**SITE, "radius_scale": 0.7})
    default = av.compute_av(PDB, dict(SITE))
    assert [c[-1] for c in calls] == [0.7, bff.AV_DEFAULT_RADIUS_SCALE]
    # smaller obstacles leave the dye more room
    assert small.n_points > default.n_points


def test_obstacle_radii_are_imps_times_the_scale():
    """No private radius table: every row is IMP.bff's radius for that atom, scaled."""
    bff = pytest.importorskip("IMP.bff")
    xyzr = av.load_structure_with_vdw(PDB)
    records = bff.read_pdb_records(PDB)
    expected = [
        bff.imp_atom_radius(r.res_name, r.atom_name) * bff.AV_DEFAULT_RADIUS_SCALE
        for r in records
    ]
    assert xyzr[:, 3].tolist() == pytest.approx(expected)
    assert not hasattr(av, "VDW_RADII")


def test_absent_imp_bff_falls_back_with_a_warning_naming_why(
    fresh_backends, monkeypatch, caplog
):
    # ``None`` in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, "IMP.bff", None)
    with caplog.at_level(logging.WARNING, logger=av.logger.name):
        chosen = av.select_backend("auto")
    assert chosen != "imp-bff"
    reason = av.imp_bff_absent_reason()
    assert reason and "IMP.bff" in reason
    warnings = [r.getMessage() for r in caplog.records if "IMP.bff" in r.getMessage()]
    assert warnings, "the fallback was silent"
    assert reason in warnings[0] and repr(chosen) in warnings[0]
