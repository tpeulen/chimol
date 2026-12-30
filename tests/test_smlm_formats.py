"""SMLM table readers: every format, one currency, honest fallbacks.

Grounded in the real SMAP tutorial file (`U2OS_Nup96_BG-AF647_demo_sml.mat`,
37k localizations with nm columns and per-axis precisions) and in synthetic
picasso/ThunderSTORM files written the way those tools write them.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from chimol.io.smlm_formats import (
    SmlmTable,
    read_smap_csv,
    read_smap_mat,
    read_smlm_table,
    read_thunderstorm,
)

TUTORIAL_ZIP = Path(os.environ.get("CHIMOL_SMLM_TUTORIAL", "tutorials_data.zip"))


def _smap_csv_text(n=5):
    rows = ["xnm,ynm,znm,frame,locprecnm,locprecznm,phot,bg,layer,LLrel,"
            "sitenumbers"]
    rng = np.random.default_rng(1)
    for i in range(n):
        rows.append(f"{100+i:.2f},{200+i:.2f},{10+i:.3f},{1000+i},"
                    f"{3.1:.4f},{8.2:.4f},{9000+i}.1,100.5,1,-0.7,{i}")
    return "\n".join(rows) + "\n"


def test_smap_csv_columns_become_the_table(tmp_path):
    path = tmp_path / "cell1_sml.csv"
    path.write_text(_smap_csv_text())
    table = read_smap_csv(path)
    assert isinstance(table, SmlmTable)
    assert table.is_3d
    assert np.allclose(table.xyz_nm[:, 0], np.arange(5) + 100)
    assert np.allclose(table.sigma_xy_nm[:, 0], 3.1)
    assert np.allclose(table.sigma_z_nm, 8.2)
    assert (table.brightness > 0).all() and (table.brightness <= 1).all()
    assert table.columns["sitenumbers"][-1] == 4


def test_smap_csv_2d_without_z(tmp_path):
    path = tmp_path / "2d_sml.csv"
    path.write_text("xnm,ynm,frame,locprecnm,phot\n1,2,3,4,5000\n")
    table = read_smap_csv(path)
    assert not table.is_3d
    assert table.sigma_z_nm is None
    assert np.allclose(table.xyz_nm, [[1, 2, 0]])


def test_smap_mat_reads_the_real_tutorial_file():
    if not TUTORIAL_ZIP.exists():
        pytest.skip("tutorial data not on this machine")
    out = Path(__file__).parent / "_tutorial_extract"
    if not (out / "U2OS_Nup96_BG-AF647_demo_sml.mat").exists():
        with zipfile.ZipFile(TUTORIAL_ZIP) as bundle:
            bundle.extract("U2OS_Nup96_BG-AF647_demo_sml.mat", out)
    table = read_smap_mat(out / "U2OS_Nup96_BG-AF647_demo_sml.mat")
    assert len(table.xyz_nm) == 37129
    assert table.is_3d
    # the tutorial's locprecnm is one xy precision; xnmerr/ynmerr exist too
    assert table.sigma_xy_nm.shape == (37129, 2)
    assert 1.0 < np.median(table.sigma_xy_nm) < 15.0
    assert 5.0 < np.median(table.sigma_z_nm) < 25.0
    assert (table.brightness > 0).all()
    # per-site numbers travel along for the converter's sidecars
    assert "sitenumbers" in table.columns


def test_thunderstorm_units_are_honoured(tmp_path):
    path = tmp_path / "ts.csv"
    path.write_text(
        '"frame","x [nm]","y [nm]","sigma [nm]","intensity","uncertainty '
        '[nm]"\n'
        "1,10.5,20.5,120.0,4000.0,25.0\n"
        "2,30.5,40.5,118.0,3000.0,27.0\n")
    table = read_thunderstorm(path)
    assert not table.is_3d
    assert np.allclose(table.xyz_nm[:, :2], [[10.5, 20.5], [30.5, 40.5]])
    # sigma (the fitted width) doubles as the rendering precision
    assert np.allclose(table.sigma_xy_nm[:, 0], [120.0, 118.0])


def test_thunderstorm_pixel_units_are_scaled(tmp_path):
    path = tmp_path / "ts_px.csv"
    path.write_text('"x [px]","y [px]","sigma [px]","intensity"\n'
                    "15.3,25.7,1.4,900\n")
    table = read_thunderstorm(path)
    assert np.allclose(table.xyz_nm[0, :2], [1530.0, 2570.0])


def test_fallback_sigma_when_no_precision(tmp_path):
    rng = np.random.default_rng(2)
    xs = rng.uniform(0, 5000, 800)
    path = tmp_path / "bare_sml.csv"
    lines = ["xnm,ynm,frame"]
    lines += [f"{x:.1f},{(x*0.7)%4000:.1f},{i}" for i, x in enumerate(xs)]
    path.write_text("\n".join(lines) + "\n")
    table = read_smap_csv(path)
    assert (table.sigma_xy_nm[:, 0] > 0).all()
    # a fraction of the cloud's spacing, not degenerate
    assert np.all(table.sigma_xy_nm[:, 0] < 50.0)


def test_dispatch_by_suffix_and_content(tmp_path):
    csv_path = tmp_path / "cell1_sml.csv"
    csv_path.write_text(_smap_csv_text(3))
    table = read_smlm_table(csv_path)
    assert len(table.xyz_nm) == 3

    ts_path = tmp_path / "export.csv"
    ts_path.write_text('"x [nm]","y [nm]","sigma [nm]"\n1,2,3\n')
    table = read_smlm_table(ts_path)
    assert np.allclose(table.xyz_nm[0, :2], [1, 2])
