"""The MAT5 reader against real SMAP files, cross-checked with scipy.

The tutorial localizations (`U2OS_Nup96_BG-AF647_demo_sml.mat`, the Ries lab
Nup96 dataset behind the LocMoFit paper) are the reader's target corpus: a
compressed MAT5 with a ``saveloc`` struct whose ``loc`` field is the
localization table. The cross-check runs wherever scipy is importable, and
is the reason the reader is trusted without carrying scipy.
"""
from __future__ import annotations

import os
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from chimol.io.mat5 import (MI_INT32, MI_UINT32, MI_UINT8,
                          MI_MATRIX, read_mat5)

#: The tutorial bundle, if it is on this machine (the SMLM knowledge
#: workspace keeps it downloaded).
TUTORIAL_ZIP = Path(os.environ.get("CHIMOL_SMLM_TUTORIAL", "tutorials_data.zip"))


@pytest.fixture(scope="module")
def sml_mat() -> Path:
    if not TUTORIAL_ZIP.exists():
        pytest.skip(f"tutorial data not on this machine: {TUTORIAL_ZIP}")
    out = Path(__file__).parent / "_tutorial_extract"
    if not (out / "U2OS_Nup96_BG-AF647_demo_sml.mat").exists():
        with zipfile.ZipFile(TUTORIAL_ZIP) as bundle:
            bundle.extract("U2OS_Nup96_BG-AF647_demo_sml.mat", out)
    return out / "U2OS_Nup96_BG-AF647_demo_sml.mat"


def _write_mat5(path: Path, variables: dict) -> None:
    """A tiny MAT5 writer for round-trip fixtures (uncompressed, LE)."""

    def element(kind: int, payload: bytes) -> bytes:
        pad = (-len(payload)) % 8          # subelements pad to 8 bytes
        return kind.to_bytes(4, "little") + len(payload).to_bytes(
            4, "little") + payload + b"\0" * pad

    def numeric(name: str, values: np.ndarray, mi: int = 9) -> bytes:
        dims = element(MI_INT32, np.asarray(values.shape, dtype="<i4").tobytes())
        nm = element(MI_UINT8, name.encode())
        # array flags: class in the low byte of the first word (6 = double)
        flags = element(MI_UINT32, np.array([6, 0], dtype="<u4").tobytes())
        data = element(mi, values.astype("<f8").tobytes())
        return element(MI_MATRIX, flags + dims + nm + data)

    # 116 text + 8 subsys + version (0x0100, LE) + 'IM' = 128 bytes.
    header = b"\0" * 124 + b"\x00\x01" + b"IM"
    body = b"".join(numeric(k, v) for k, v in variables.items())
    path.write_bytes(header + body)


def test_numeric_round_trip(tmp_path):
    path = tmp_path / "nums.mat"
    want = {"frame": np.array([[1.0, 2.0, 3.0]]),
            "xnm": np.array([[10.5, 20.5, 30.5]])}
    _write_mat5(path, want)
    got = read_mat5(path)
    assert set(got) == set(want)
    assert np.allclose(got["frame"], want["frame"])
    assert np.allclose(got["xnm"], want["xnm"])


def test_v73_is_refused_not_misparsed(tmp_path):
    path = tmp_path / "new.mat"
    path.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 120 + b"IM")
    with pytest.raises(ValueError, match="v7.3"):
        read_mat5(path)


def test_real_smap_file_reads(sml_mat):
    table = read_mat5(sml_mat)
    assert "saveloc" in table
    loc = table["saveloc"]["loc"]
    for column in ("xnm", "ynm", "znm", "locprecnm", "phot"):
        assert column in loc, sorted(loc)
    assert len(loc["xnm"]) == len(loc["ynm"]) == 37129


def test_against_scipy_where_importable(sml_mat):
    scipy_io = pytest.importorskip("scipy.io", reason="scipy cross-check")
    theirs = scipy_io.loadmat(str(sml_mat), squeeze_me=False)
    ours = read_mat5(sml_mat)
    their_loc = theirs["saveloc"][0, 0]["loc"][0, 0]
    our_loc = ours["saveloc"]["loc"]
    for column in ("xnm", "ynm", "znm", "locprecnm", "locprecznm", "phot"):
        a = np.asarray(our_loc[column], dtype=np.float64).ravel()
        b = np.asarray(their_loc[column], dtype=np.float64).ravel()
        assert a.shape == b.shape, (column, a.shape, b.shape)
        assert np.allclose(a, b, rtol=1e-6), column
