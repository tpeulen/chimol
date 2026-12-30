"""The windowed MRC reader: header-only open, windows equal the whole-file read.

Covers the Grid read contract (`core.model.volume.Grid`) as :class:`MrcGrid`
implements it, against :func:`load_mrc_grid` -- the same file read two ways
must agree, whatever the axis order, byte order, compression or window.
"""
from __future__ import annotations

import gzip
import os
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.io.mrc import MrcGrid, load_mrc_grid, parse_mrc_header


def _write_mrc(path: Path, values: np.ndarray, *, origin=(0.0, 0.0, 0.0),
               step=(1.0, 1.0, 1.0), mapc=1, mapr=2, maps=3, order="<",
               mode=2, start=(0, 0, 0), mrc2000=True) -> None:
    """Write a small MRC with the stored axes permuted per (mapc, mapr, maps)."""
    nx, ny, nz = values.shape
    # world axis a lives on stored axis 2 - ijk_to_crs[a]; invert: stored axis
    # q holds world axis ijk_to_crs... simplest is to build the inverse table.
    ijk_to_crs = [0, 0, 0]
    crs = (mapc, mapr, maps)
    for stored_axis, world_axis_tag in enumerate(crs):
        ijk_to_crs[world_axis_tag - 1] = stored_axis
    perm = tuple(2 - ijk_to_crs[a] for a in range(3))
    dtype = {2: "f4", 1: "i2", 6: "u2"}[mode]
    if order == ">":
        dtype = ">" + dtype
    # nc/nr/ns count the column/row/section axes, which need not be x/y/z
    counts = [(nx, ny, nz)[crs[q] - 1] for q in range(3)]
    nc, nr, ns = (int(round(c)) for c in counts)
    stored = np.empty((ns, nr, nc), dtype=dtype)
    stored.transpose(perm)[...] = values
    data = np.ascontiguousarray(stored).tobytes()

    header = bytearray(1024)
    struct.pack_into(order + "3i", header, 0, nc, nr, ns)
    struct.pack_into(order + "i", header, 12, mode)
    struct.pack_into(order + "3i", header, 16, *start)
    mx, my, mz = nx, ny, nz                      # a full-cell map: count = n
    struct.pack_into(order + "3i", header, 28, mx, my, mz)
    struct.pack_into(order + "3f", header, 40,
                     *(n * s for n, s in zip(values.shape, step)))
    struct.pack_into(order + "3i", header, 64, mapc, mapr, maps)
    struct.pack_into(order + "i", header, 92, 0)             # nsymbt
    struct.pack_into(order + "3f", header, 196, *origin)
    if mrc2000:
        header[208:212] = b"MAP "
        header[212:216] = (0x44440000 if order == ">" else 0x11110000).to_bytes(
            4, "little" if order == "<" else "big")
    path.write_bytes(bytes(header) + data)


def _demo_values():
    rng = np.random.default_rng(7)
    return rng.normal(size=(9, 11, 13)).astype(np.float32)


def test_windowed_read_equals_whole_file(tmp_path):
    values = _demo_values()
    path = tmp_path / "a.mrc"
    _write_mrc(path, values)
    with MrcGrid(path) as grid:
        assert grid.shape == (9, 11, 13)
        whole = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        assert np.allclose(whole, values)
        window = grid.read_region((2, 3, 4), (5, 5, 5), (1, 1, 1))
        assert np.allclose(window, values[2:7, 3:8, 4:9])
        assert window.dtype == np.float32


def test_windowed_read_is_permutation_aware(tmp_path):
    values = _demo_values()
    for mapc, mapr, maps in ((1, 2, 3), (3, 1, 2), (2, 3, 1)):
        path = tmp_path / f"perm{mapc}{mapr}{maps}.mrc"
        _write_mrc(path, values, mapc=mapc, mapr=mapr, maps=maps)
        with MrcGrid(path) as grid:
            whole = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
            assert np.allclose(whole, values), (mapc, mapr, maps)
            # and a window, which exercises the per-axis slice mapping
            window = grid.read_region((1, 2, 3), (4, 4, 4), (1, 1, 1))
            assert np.allclose(window, values[1:5, 2:6, 3:7])


def test_windowed_read_strides_and_clips(tmp_path):
    values = _demo_values()
    path = tmp_path / "b.mrc"
    _write_mrc(path, values)
    with MrcGrid(path) as grid:
        strided = grid.read_region((0, 0, 0), grid.shape, (2, 3, 4))
        assert strided.shape == (5, 4, 4)
        assert np.allclose(strided, values[::2, ::3, ::4])
        # an overhanging window is clipped, not an error
        overhang = grid.read_region((7, 9, 11), (8, 8, 8), (1, 1, 1))
        assert overhang.shape == (2, 2, 2)
        assert np.allclose(overhang, values[7:, 9:, 11:])


def test_windowed_read_gzipped(tmp_path):
    values = _demo_values()
    plain = tmp_path / "c.mrc"
    _write_mrc(plain, values)
    packed = tmp_path / "c.mrc.gz"
    packed.write_bytes(gzip.compress(plain.read_bytes()))
    with MrcGrid(packed) as grid:
        whole = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        assert np.allclose(whole, values)


def test_windowed_read_big_endian(tmp_path):
    values = _demo_values()
    path = tmp_path / "be.mrc"
    _write_mrc(path, values, order=">")
    with MrcGrid(path) as grid:
        whole = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        assert np.allclose(whole, values)


def test_header_only_open_of_a_huge_sparse_file(tmp_path):
    """A 100 GB tomogram opens by its header and serves a window immediately."""
    nx, ny, nz = 4096, 4096, 3072
    total = nx * ny * nz * 2                       # mode 1, int16 -> 100.6 GB
    path = tmp_path / "huge.rec"
    values = (_demo_values() * 1000).astype("i2")
    stored_window = np.ascontiguousarray(values.transpose(2, 1, 0))
    header = bytearray(1024)
    struct.pack_into("<3i", header, 0, nx, ny, nz)
    struct.pack_into("<i", header, 12, 1)          # int16
    struct.pack_into("<3f", header, 40, float(nx), float(ny), float(nz))
    struct.pack_into("<3i", header, 64, 1, 2, 3)
    struct.pack_into("<3f", header, 196, 0.0, 0.0, 0.0)
    header[208:212] = b"MAP "
    with open(path, "wb") as handle:
        handle.write(bytes(header))
        handle.truncate(1024 + total)
    # Only the window's pages are written -- in the file's true (s, r, c)
    # layout, which for this window is a scatter of short row fragments.
    mapped = np.memmap(path, mode="r+", dtype="<i2", offset=1024,
                       shape=(nz, ny, nx))
    mapped[0:13, 0:11, 0:9] = stored_window
    del mapped
    parsed = parse_mrc_header(path)
    assert parsed.shape == (nx, ny, nz)
    assert parsed.n_voxels == nx * ny * nz
    with MrcGrid(path) as grid:
        window = grid.read_region((0, 0, 0), (9, 11, 13), (1, 1, 1))
        assert np.allclose(window, values)


def test_sample_stats_of_a_windowed_grid(tmp_path):
    values = _demo_values()
    path = tmp_path / "s.mrc"
    _write_mrc(path, values)
    with MrcGrid(path) as grid:
        low, high, counts = grid.sample_stats(max_voxels=64)
        assert low <= high
        assert counts.sum() == 9 * 11 * 13 or counts.sum() <= 9 * 11 * 13


def test_load_mrc_grid_still_round_trips(tmp_path):
    values = _demo_values()
    path = tmp_path / "r.mrc"
    _write_mrc(path, values, origin=(10.0, 20.0, 30.0), step=(0.5, 0.6, 0.7))
    grid = load_mrc_grid(path)
    assert isinstance(grid, VolumeGrid)
    assert np.allclose(grid.values, values)
    assert np.allclose(grid.origin, (10.0, 20.0, 30.0))
    assert np.allclose(grid.step, (0.5, 0.6, 0.7))
    # and the in-memory grid answers the same window contract
    window = grid.read_region((1, 1, 1), (4, 4, 4), (2, 2, 2))
    assert window.shape == (2, 2, 2)
    assert np.allclose(window, values[1:5:2, 1:5:2, 1:5:2])


def test_gzip_without_suffix_is_detected(tmp_path):
    values = _demo_values()
    plain = tmp_path / "d.mrc"
    _write_mrc(plain, values)
    sneaky = tmp_path / "d_no_suffix"
    sneaky.write_bytes(gzip.compress(plain.read_bytes()))
    with MrcGrid(sneaky) as grid:
        whole = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        assert np.allclose(whole, values)
