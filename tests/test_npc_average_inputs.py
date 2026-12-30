"""Measured input provenance, independent of averaging or desired pore geometry.

SMAP v220809 MLE_GPU_Yiming takes sqrt(CRLB) for position uncertainties;
fitloc2locdata scales x/y by pixel size and saves zerr as locprecznm.
LocMoFit treats these as sigma, with covariance diag(sigma**2):
https://pmc.ncbi.nlm.nih.gov/articles/PMC9834062/
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "chimol/data/demos"
MEMBER = "U2OS_Nup96_BG-AF647_demo_sml.mat"


def asset(name):
    from chimol.plugins.demos.material import cache_dir

    candidates = [DEMOS / name, cache_dir() / name]
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        pytest.skip("Reference data are generated on first use; tests do not download them")
    return found


def test_localization_provenance_and_particle_identity():
    with np.load(asset("npc_localizations.smlm.npz"), allow_pickle=False) as data:
        meta = json.loads(str(data["__meta__"]))
        assert meta["species"] == "Homo sapiens" and meta["cell_line"] == "U2OS"
        assert meta["label"] == "Nup96-SNAP, BG-Alexa Fluor 647"
        assert meta["dimensions"] == 3 and meta["units"] == "angstrom"
        assert meta["source"] == "https://www.embl.de/download/ries/LocMoFit/tutorials_data.zip"
        assert meta["source_member"] == MEMBER
        assert meta["sigma_fields"] == ["xnmerr", "ynmerr", "locprecznm"]
        assert data["coords"].shape == data["sigmas"].shape == (37129, 3)
        assert np.isfinite(data["coords"]).all()
        assert np.isfinite(data["sigmas"]).all() and (data["sigmas"] > 0).all()
        np.testing.assert_array_equal(data["source_rows"], np.arange(37129))
        np.testing.assert_array_equal(data["weights"], np.ones(37129))
        groups = data["particle_ids"]
        assert len(np.unique(groups[groups > 0])) == 99
        assert np.count_nonzero(groups == -1) == 706
        assert meta["rejected_rows"] == 0


def test_localizations_equal_source_coordinates_and_crlb_sigmas_times_ten():
    scipy_io = pytest.importorskip("scipy.io", reason="independent MAT source reader")
    candidates = [ROOT.parent / "smlm/okf/data/tutorials_data.zip",
                  ROOT / ".omx/artifacts/npc_sources/tutorials_data.zip"]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        pytest.skip("Original tutorial archive is not installed; no test downloads")
    with zipfile.ZipFile(source) as archive:
        raw = archive.read(MEMBER)
    session = scipy_io.loadmat(io.BytesIO(raw), simplify_cells=True)["saveloc"]
    loc = session["loc"]
    coords = np.column_stack([loc[name] for name in ("xnm", "ynm", "znm")])
    sigmas = np.column_stack([loc[name] for name in ("xnmerr", "ynmerr", "locprecznm")])
    valid = np.isfinite(coords).all(axis=1) & np.isfinite(sigmas).all(axis=1) & (sigmas > 0).all(axis=1)
    rows = np.flatnonzero(valid)
    with np.load(asset("npc_localizations.smlm.npz"), allow_pickle=False) as data:
        meta = json.loads(str(data["__meta__"]))
        assert meta["source_zip_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert meta["source_member_sha256"] == hashlib.sha256(raw).hexdigest()
        np.testing.assert_array_equal(data["source_rows"], rows)
        np.testing.assert_array_equal(data["coords"], (coords[rows].astype(np.float64) * 10).astype(np.float32))
        np.testing.assert_array_equal(data["sigmas"], (sigmas[rows].astype(np.float64) * 10).astype(np.float32))
        np.testing.assert_array_equal(data["particle_ids"], np.where(loc["sitenumbers"][rows] > 0, loc["sitenumbers"][rows], -1))
        for name, values in loc.items():
            if name not in ("xnm", "ynm", "znm"):
                np.testing.assert_array_equal(data[name], values[rows])
    # These are coordinate-parameter standard deviations, not photon/PSF errors.
    pixel_nm = np.asarray(session["file"]["info"]["cam_pixelsize_um"]).ravel() * 1000
    np.testing.assert_allclose(loc["xnmerr"], loc["xpixerr"] * pixel_nm[0], rtol=2e-7)
    np.testing.assert_allclose(loc["ynmerr"], loc["ypixerr"] * pixel_nm[1], rtol=2e-7)
    np.testing.assert_allclose(loc["locprecnm"], np.sqrt((loc["xnmerr"] ** 2 + loc["ynmerr"] ** 2) / 2), rtol=2e-7)
    fitter = session["file"]["savefit"]["fitparameters"]["MLE_GPU_Yiming"]
    assert fitter["fitmode"]["selection"] == "Spline"


def test_human_scaffold_is_the_deposited_assembly_in_a_rigid_frame():
    # Independent numeric landmarks copied from the deposited 7R5J atom_site:
    # atom 2 (A/SER4/CA), and the last Nup96 C-alpha in KB/LB/MB/NB (LEU937).
    first_ca = np.array([484.356, 991.167, 1249.945])
    terminal_ca = np.array([[461.291, 1104.500, 1237.538],
                            [438.050, 1222.926, 1269.250],
                            [455.175, 1112.518, 721.235],
                            [396.180, 1015.676, 694.460]])
    with np.load(asset("npc_human_scaffold.ihm.npz"), allow_pickle=False) as data:
        meta = json.loads(str(data["__meta__"]))
        assert meta["species"] == "Homo sapiens"
        assert meta["source"] == "https://files.rcsb.org/download/7R5J.cif.gz"
        assert meta["accession"] == "7R5J assembly 1"
        assert meta["dimensions"] == 3 and meta["units"] == "angstrom"
        assert len(meta["source_sha256"]) == 64
        assert meta["prototype_ca_count"] == 78030
        assert data["coords"].shape == (624240, 3)
        assert len(meta["chain_labels"]) == len(np.unique(data["chains"])) == 808
        assert set(meta["assembly_operators"]) == set("12345678")
        assert len(meta["assembly_generators"]) == 8
        center = np.asarray(meta["deposited_frame_center_A"])
        np.testing.assert_allclose(center[2], terminal_ca[:, 2].mean(), atol=1e-10)
        np.testing.assert_allclose(meta["frame_translation_A"], -center, atol=0)
        for op_id, matrix in meta["assembly_operators"].items():
            m = np.asarray(matrix)
            np.testing.assert_allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-7)
            np.testing.assert_allclose(np.linalg.det(m[:3, :3]), 1, atol=1e-7)
            axis = np.asarray(meta["deposited_pore_axis_point_A"])
            np.testing.assert_allclose(m[:3, :3] @ axis + m[:3, 3], axis, atol=1e-4)
            first = np.flatnonzero((data["operator_ids"] == int(op_id)) & (data["prototype_rows"] == 0))
            assert len(first) == 1
            np.testing.assert_allclose(data["coords"][first[0]], m[:3, :3] @ first_ca + m[:3, 3] - center, atol=1e-4, rtol=0)
        terminals = meta["nup96_terminal_proxy"]
        assert terminals["assembled_count"] == 32
        assert terminals["source_chains"] == ["KB", "LB", "MB", "NB"]
        assert terminals["label_seq_ids"] == [937] * 4
        np.testing.assert_allclose(np.asarray(terminals["coords_A"])[:4], terminal_ca - center, atol=1e-9)
        nup96_chains = {chain for chain, label in meta["chain_labels"].items() if label["entity_id"] == "15"}
        assert len(nup96_chains) == 32
        mask = np.isin(data["chains"], list(nup96_chains)) & (data["res_ids"] == 937)
        assert np.count_nonzero(mask) == 32
        np.testing.assert_allclose(data["coords"][mask], terminals["coords_A"], atol=1e-4, rtol=0)
        assert meta["entities"]["15"] == "Nuclear pore complex protein Nup96"
        assert np.all(data["occlusion"] == 0)


def test_zero_occlusion_leaves_bead_colors_unchanged(monkeypatch):
    from chimol.core.viewer import scene

    monkeypatch.setattr(scene, "occlusion_wanted", lambda draft: True)
    points = np.array([[0., 0., 0.], [1., 0., 0.]])
    colors = np.array([[0.2, 0.4, 0.6], [0.8, 0.5, 0.3]])
    query = {"radius": 4.0, "max_neighbors": 24, "values": np.zeros(2)}
    obj = SimpleNamespace(_scale_factor=1.0, _draft_quality=False)
    config = {"ao_strength": 0.5, "ao_radius": 4.0, "ao_max_neighbors": 24}
    shade = scene.SceneMixin._shade_beads_by_crowding
    np.testing.assert_array_equal(shade(obj, points, colors, config, precomputed=query), colors)
    query["values"] = np.ones(2)
    np.testing.assert_allclose(shade(obj, points, colors, config, precomputed=query), colors * 0.5)
