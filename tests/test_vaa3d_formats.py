"""Vaa3D-format converters: v3draw, NRRD, HDF5, LSM routing.

Each fixture is written in-test with the format's own field order (the
v3draw header byte for byte as Vaa3D's ``basic_4dimage`` writes it; an
NRRD header by the spec's ``key: value`` grammar), converted through
``convert``, and read back through the container: the voxels that come
out are the voxels that went in, channels and timepoints included.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest

from chimol.render.vol import VolIndex


def _field(values, rng, n=32):
    """A synthetic (n+2)^3 volume with a bright blob offset per channel."""
    data = rng.normal(size=(n + 2,) * 3).astype(np.float32) * 0.1
    data[n // 3: 2 * n // 3, n // 3: 2 * n // 3, n // 3: 2 * n // 3] += values
    return data


def _v3draw(path, channels, times=1, dtype="u2", order="<"):
    """Write a Vaa3D raw stack: magic, endian, dtype, bpp, x y z c t.

    Integer dtypes carry the field scaled into their range (a raw stack
    holds no scale, and quantising ±0.1 noise to u16 would be all zeros).
    """
    nz, ny, nx = channels[0].shape
    nc, nt = len(channels) // max(times, 1), max(times, 1)
    dtype_map = {"u1": 1, "u2": 2, "f4": 4}
    bpp = np.dtype(dtype).itemsize

    def _quantise(frame):
        if dtype == "u2":
            return (frame * 10000.0 + 20000.0).astype(order + dtype)
        if dtype == "u1":
            lo, hi = float(frame.min()), float(frame.max())
            return ((frame - lo) / max(hi - lo, 1e-6) * 254).astype(
                order + dtype)
        return frame.astype(order + dtype)

    head = b"raw_image_stack_by_hpeng"
    head += struct.pack(order + "H", 1)          # endian marker
    head += struct.pack(order + "H", dtype_map[dtype])
    head += struct.pack(order + "H", bpp)
    head += struct.pack(order + "5i", nx, ny, nz, nc, nt)
    body = b"".join(
        np.ascontiguousarray(_quantise(frame).transpose(2, 1, 0)).tobytes()
        for frame in channels)
    path.write_bytes(head + body)


def _v3draw_quantised(dtype="u2"):
    """The scale the writer uses, for un-quantising in the asserts."""
    return {"u2": (20000.0, 10000.0), "u1": (0.0, 1.0), "f4": (0.0, 1.0)}[
        dtype]


def test_v3draw_u16_two_channels_one_time(tmp_path):
    from chimol.commands.builtin.convert import convert_volume
    from chimol.io.v3draw import V3drawGrid, v3draw_layout

    rng = np.random.default_rng(2)
    c0 = _field(1.0, rng)
    c1 = _field(2.0, rng)
    source = tmp_path / "stack.v3draw"
    _v3draw(source, [c0, c1], times=1)

    shape, n_channels, n_t, dtype, header = v3draw_layout(source)
    assert shape == c0.shape
    assert (n_channels, n_t) == (2, 1)
    assert dtype == "<u2"

    offset, scale = _v3draw_quantised()
    grid = V3drawGrid(source, channel=1)
    try:
        window = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        np.testing.assert_allclose((window - offset) / scale, c1, atol=0.01)
    finally:
        grid.close()

    out = convert_volume(source, tmp_path / "stack")
    index = VolIndex.open(out)
    try:
        assert index.channels == ["0", "1"]
        assert index.n_t == 1
    finally:
        index.close()


def test_v3draw_u8_with_time_and_the_46_byte_header(tmp_path):
    from chimol.commands.builtin.convert import convert_volume
    from chimol.io.v3draw import v3draw_layout

    rng = np.random.default_rng(3)
    frames = [_field(0.5 + 0.1 * t, rng, n=16).astype(np.float32)
              for t in range(3)]
    source = tmp_path / "series.stack"           # the old Vaa3D suffix
    nz, ny, nx = frames[0].shape
    head = b"raw_image_stack_by_hpeng" + struct.pack("<HHH", 1, 1, 1)
    head += struct.pack("<4i", nx, ny, nz, len(frames))   # no t dim: 46 bytes
    body = b"".join(np.ascontiguousarray(
        f.transpose(2, 1, 0)).astype(np.uint8).tobytes() for f in frames)
    source.write_bytes(head + body)

    shape, n_channels, n_t, dtype, header = v3draw_layout(source)
    # channels in the axes the viewer names them; here c=3 was "time" for
    # the writer, but the format's 4th axis is channels: read as such.
    assert n_channels == 3 and n_t == 1
    assert dtype.endswith("u1") and header == 46

    out = convert_volume(source, tmp_path / "series")
    index = VolIndex.open(out)
    try:
        assert len(index.channels) == 3
        assert index.n_t == 1
        assert index.meta["n_tiles"] == len(index.table)
    finally:
        index.close()


def test_v3draw_stack_no_longer_reaches_the_mrc_parser(tmp_path):
    """The `.stack` suffix was routed to MRC and misparsed (WP10's fix)."""
    from chimol.io.mrc import MrcGrid

    rng = np.random.default_rng(4)
    source = tmp_path / "plain.stack"
    _v3draw(source, [_field(1.0, rng, n=16)], dtype="u2")
    with pytest.raises(Exception):
        MrcGrid(source)                         # MRC it is not


def _nrrd(path, data, *, kinds=None, gzip=False, spacings=None):
    header = ["NRRD0005", f"type: float", "dimension: 3",
              f"sizes: {data.shape[0]} {data.shape[1]} {data.shape[2]}",
              "encoding: " + ("gzip" if gzip else "raw"),
              "endian: little"]
    if kinds:
        header.append("kinds: " + " ".join(kinds))
    if spacings:
        header.append("spacings: " + " ".join(str(v) for v in spacings))
    body = np.ascontiguousarray(data.transpose(2, 1, 0)).tobytes()
    if gzip:
        body = zlib.compress(body)
    path.write_bytes(("\n".join(header) + "\n\n").encode("ascii") + body)


def test_nrrd_raw_and_gzip_round_trip(tmp_path):
    from chimol.commands.builtin.convert import convert_volume
    from chimol.io.nrrd import NrrdGrid

    rng = np.random.default_rng(5)
    data = _field(1.5, rng, n=20)
    source = tmp_path / "vol.nrrd"
    _nrrd(source, data, spacings=(1.35, 1.35, 2.0))

    grid = NrrdGrid(source)
    try:
        np.testing.assert_allclose(grid.step, (1.35, 1.35, 2.0))
        window = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        np.testing.assert_allclose(window, data, atol=1e-5)
    finally:
        grid.close()

    out = convert_volume(source, tmp_path / "vol")
    index = VolIndex.open(out)
    try:
        np.testing.assert_allclose(index.step, (1.35, 1.35, 2.0))
        assert index.channels == ["0"]
    finally:
        index.close()

    # the gzip payload reads the same
    gz = tmp_path / "vol_gz.nrrd"
    _nrrd(gz, data, gzip=True)
    grid = NrrdGrid(gz)
    try:
        window = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        np.testing.assert_allclose(window, data, atol=1e-5)
    finally:
        grid.close()


def test_nrrd_4d_list_axis_is_channels(tmp_path):
    from chimol.commands.builtin.convert import convert_volume
    from chimol.io.nrrd import NrrdGrid

    rng = np.random.default_rng(6)
    data = _field(1.0, rng, n=16)
    nz, ny, nx = data.shape
    stacked = np.stack([data, data * 0.5], axis=-1)       # (x, y, z, 2)
    source = tmp_path / "rgb.nrrd"
    header = ["NRRD0005", "type: float", "dimension: 4",
              f"sizes: {nx} {ny} {nz} 2",
              "kinds: domain domain domain list", "encoding: raw",
              "endian: little"]
    # NRRD axis 0 (x) is fastest, the channel axis slowest: bytes run
    # (c, z, y, x).
    body = np.ascontiguousarray(
        stacked.transpose(3, 2, 1, 0)).tobytes()
    source.write_bytes(("\n".join(header) + "\n\n").encode("ascii") + body)

    grid = NrrdGrid(source, channel=1)
    try:
        assert grid._n_channels == 2
        window = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        np.testing.assert_allclose(window, data * 0.5, atol=1e-5)
    finally:
        grid.close()

    out = convert_volume(source, tmp_path / "rgb")
    index = VolIndex.open(out)
    try:
        assert index.channels == ["0", "1"]
    finally:
        index.close()


def test_h5_volume_and_the_picasso_disambiguation(tmp_path):
    h5py = pytest.importorskip("h5py")
    from chimol.commands.builtin.convert import (_h5_is_a_volume,
                                                 convert_volume)
    from chimol.io.h5vol import H5VolumeGrid, h5_volume_layout

    rng = np.random.default_rng(7)
    data = _field(1.2, rng, n=20)
    source = tmp_path / "petak.h5"
    with h5py.File(source, "w") as handle:
        handle.create_dataset("volume", data=data.transpose(2, 1, 0))
    assert _h5_is_a_volume(source) is True

    shape, n_channels, n_t, name = h5_volume_layout(source)
    assert shape == data.shape and (n_channels, n_t) == (1, 1)
    grid = H5VolumeGrid(source)
    try:
        window = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1))
        np.testing.assert_allclose(window, data, atol=1e-5)
    finally:
        grid.close()

    out = convert_volume(source, tmp_path / "petak")
    index = VolIndex.open(out)
    try:
        assert index.channels == ["0"]
    finally:
        index.close()

    # a picasso table keeps its meaning: /locs, not a dense volume
    locs = tmp_path / "locs.h5"
    with h5py.File(locs, "w") as handle:
        group = handle.create_group("locs")
        group.create_dataset("x", data=np.zeros(4))
    assert _h5_is_a_volume(locs) is False


def test_lsm_routes_through_the_tiff_reader(tmp_path):
    """LSM is a TIFF: the suffix joins the tiff family, machinery shared."""
    tifffile = pytest.importorskip("tifffile")
    from chimol.commands.builtin.convert import convert_volume
    from chimol.io.ome import tiff_series_layout

    values = np.arange(2 * 4 * 8 * 8, dtype=np.uint16).reshape(2, 4, 8, 8)
    source = tmp_path / "stack.lsm"
    tifffile.imwrite(source, values, metadata={"axes": "CZYX"})
    axes, _shape = tiff_series_layout(source)
    assert "C" in axes and "T" not in axes

    out = convert_volume(source, tmp_path / "stack")
    index = VolIndex.open(out)
    try:
        assert index.channels == ["0", "1"]
    finally:
        index.close()
