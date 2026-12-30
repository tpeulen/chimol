"""The convert command and CLI: community formats in, containers out.

End to end, with the readers and the real builders: an SMAP CSV becomes an
openable ``.smlm.pto``, an MRC becomes an openable ``.tomo.pto``, an IMOD
model becomes a PDB. The `python -m chimol convert` front door is exercised
as a subprocess, because that is how it is used.
"""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from chimol.commands.builtin.loader import LoaderCommands
from chimol.commands.builtin.convert import (
    convert_imod,
    convert_smlm,
    convert_volume,
)
from chimol.io.imod import OBJFLAG_SCAT, read_imod_model
from chimol.render.chm import ChmIndex
from chimol.render.vol import VolIndex

TUTORIAL_ZIP = Path(os.environ.get("CHIMOL_SMLM_TUTORIAL", "tutorials_data.zip"))


def _smap_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(6)
    n = 4000
    lines = ["xnm,ynm,znm,frame,locprecnm,locprecznm,phot,bg,layer,LLrel,"
             "sitenumbers"]
    for i in range(n):
        lines.append(
            f"{rng.uniform(0, 2000):.1f},{rng.uniform(0, 2000):.1f},"
            f"{rng.uniform(-100, 100):.2f},{i},"
            f"{rng.uniform(2, 6):.2f},{rng.uniform(5, 12):.2f},"
            f"{rng.uniform(2000, 30000):.0f},100.5,1,-0.8,{i % 8}")
    path = tmp_path / "cell1_sml.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_smlm_csv_to_container_round_trip(tmp_path):
    source = _smap_csv(tmp_path)
    out = convert_smlm(source, tmp_path / "cell1")
    assert out.name == "cell1.smlm.pto"
    index = ChmIndex.open(out)
    try:
        assert index.meta["profile"] == "smlm"
        assert index.meta["n_atoms"] == 4000
        assert index.meta["source"].endswith("cell1_sml.csv")
    finally:
        index.close()


def test_min_sigma_flows_through(tmp_path):
    source = _smap_csv(tmp_path)
    out = convert_smlm(source, tmp_path / "blurry", min_sigma_nm=20.0)
    index = ChmIndex.open(out)
    try:
        # 20 nm floor -> 200 A stored
        assert float(index.table["r_min"][0]) == pytest.approx(200.0, rel=0.05)
    finally:
        index.close()


def test_mrc_to_volume_container(tmp_path):
        # the MRC writer lives beside the MRC tests; import it without a package
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mrc_windowed", Path(__file__).parent / "test_mrc_windowed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _write_mrc = module._write_mrc

    rng = np.random.default_rng(3)
    values = rng.normal(size=(72, 72, 72)).astype(np.float32)
    source = tmp_path / "tomo.rec"
    _write_mrc(source, values)
    out = convert_volume(source, tmp_path / "tomo")
    assert out.name == "tomo.tomo.pto"
    index = VolIndex.open(out)
    try:
        assert index.shape == (72, 72, 72)
        assert index.levels > 1
        view = index.meta["value_range"]
        assert view[1] > view[0]
    finally:
        index.close()


def test_imod_model_to_pdb(tmp_path):
    import struct

    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    out = bytearray()
    out += b"IMOD" + b"V1.2" + b"m".ljust(128, b"\0")
    out += struct.pack(">3i", 10, 10, 10) + struct.pack(">i", 1)
    out += struct.pack(">I", 0) + struct.pack(">4i", 1, 1, 0, 255)
    out += struct.pack(">3f", 0, 0, 0) + struct.pack(">3f", 1, 1, 1)
    out += struct.pack(">3i", 0, 0, 0) + struct.pack(">2i", 2, 128)
    out += struct.pack(">f", 1.35) + struct.pack(">i", -9)      # nm
    out += struct.pack(">i", 0) + struct.pack(">3f", 0, 0, 0)
    out += b"OBJT" + b"pores".ljust(64, b"\0") + struct.pack(">16I", *([0] * 16))
    out += struct.pack(">i", 1) + struct.pack(">I", OBJFLAG_SCAT)
    out += struct.pack(">2i", 0, 1) + struct.pack(">3f", 1.0, 0.2, 0.2)
    out += struct.pack(">i", 3) + bytes([1, 3, 1, 1, 0, 0, 0, 20])
    out += struct.pack(">2i", 0, 1)
    out += b"CONT" + struct.pack(">i", 2) + struct.pack(">I", 0)
    out += struct.pack(">2i", 0, 0)
    out += np.ascontiguousarray(points, dtype=">f4").tobytes()
    out += b"IEOF"
    source = tmp_path / "model.mod"
    source.write_bytes(bytes(out))

    pdb = convert_imod(source, tmp_path / "model")
    assert pdb.name == "model.pdb"
    text = pdb.read_text()
    # nm -> A: (1, 2, 3) * 13.5
    assert "ATOM" in text
    assert "13.500" in text or "40.500" in text


def test_cli_convert_smlm(tmp_path):
    source = _smap_csv(tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "chimol", "convert", str(source),
         str(tmp_path / "cli_out")],
        capture_output=True, text=True, cwd=str(Path(__file__).parents[1]),
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "cli_out.smlm.pto").exists()


def test_cli_convert_names_the_output(tmp_path):
    source = _smap_csv(tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "chimol", "convert", str(source)],
        capture_output=True, text=True, cwd=str(Path(__file__).parents[1]),
    )
    assert result.returncode == 0, result.stderr
    # no destination named: the source's stem carries the _sml tag along
    assert (tmp_path / "cell1_sml.smlm.pto").exists()


def test_the_real_tutorial_mat_converts(tmp_path):
    if not TUTORIAL_ZIP.exists():
        pytest.skip("tutorial data not on this machine")
    out = Path(__file__).parent / "_tutorial_extract"
    if not (out / "U2OS_Nup96_BG-AF647_demo_sml.mat").exists():
        with zipfile.ZipFile(TUTORIAL_ZIP) as bundle:
            bundle.extract("U2OS_Nup96_BG-AF647_demo_sml.mat", out)
    container = convert_smlm(out / "U2OS_Nup96_BG-AF647_demo_sml.mat",
                             tmp_path / "npc")
    index = ChmIndex.open(container)
    try:
        assert index.meta["n_atoms"] == 37129
        assert index.meta["profile"] == "smlm"
    finally:
        index.close()


def test_shareloc_smlm_file_converts(tmp_path):
    """A real ShareLoc `.smlm` archive (zip + manifest + binary tables)."""
    source = Path("/tmp/cell8.smlm")
    if not source.exists():
        pytest.skip("ShareLoc cell-8 sample not downloaded")
    out = convert_smlm(source, tmp_path / "cell8")
    index = ChmIndex.open(out)
    try:
        assert index.meta["n_atoms"] == 2_699_359
        assert index.meta["profile"] == "smlm"
    finally:
        index.close()


def test_shareloc_fetch_source_routes():
    import re

    from chimol.commands.builtin.loader import _shareloc_file_url, _shareloc_record_id
    spec = LoaderCommands.REPOSITORIES["shareloc"]
    assert re.match(spec["pattern"], "shareloc-7234161")
    assert not re.match(spec["pattern"], "1crn")
    assert _shareloc_record_id("shareloc-7182237") == "7182237"
    # the resolver asks the Zenodo record API; offline it answers None
    # rather than guessing a URL
    import urllib.request
    try:
        urllib.request.urlopen("https://zenodo.org", timeout=5)
    except Exception:
        pytest.skip("offline")
    url = _shareloc_file_url("7234161")
    assert url is None or ".smlm" in url or ".h5" in url or ".csv" in url
