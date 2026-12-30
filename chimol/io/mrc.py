"""MRC / CCP4 / MAP reading: windowed, header-first, into a VolumeGrid or a Grid.

Two things in this format are easy to miss and wrong in a way that looks like
data rather than like a bug, so both are taken from the reference
implementation's reader (``map_data/mrc/mrc_format.py``) rather than guessed:

**The axes need not be stored in x, y, z order.** ``mapc``/``mapr``/``maps`` say
which spatial axis each of the file's fast, medium and slow axes is. Ignoring
them loads the map transposed — which for anything but a cube is not even the
right shape, and for a cube is a silently rotated map.

**There are two competing origin conventions.** The MRC 2000 header carries
``xorigin``/``yorigin``/``zorigin``, while older files place the map with
``ncstart``/``nrstart``/``nsstart`` in *voxels*. Many new files leave the former
zero while the latter is correct, so the rule is: prefer the xyz origin when it
is non-zero and plausible, otherwise use the start indices. Getting this wrong
puts a cryo-EM map somewhere near the model instead of around it.

This module parses the format itself rather than taking a dependency. ``IMP.em``
also reads MRC and is present in a full ChiSurf install, but ChiMOL runs
standalone and carries no IMP dependency of its own; the format is short and
documented, and one reader means one behaviour to keep correct. The test suite
cross-checks this reader against IMP's wherever IMP is importable, so the choice
costs no confidence.

**A tomogram is not read whole.** A cryo-ET reconstruction runs to tens of
gigabytes, so :class:`MrcGrid` opens the file by its 1024-byte header alone and
implements the :class:`~chimol.core.model.volume.Grid` read contract --
``read_region(origin, size, step)`` -- over a memory mapping (a seek loop for
gzipped files). Only the displayed box, at the displayed binning, is ever
brought into memory; a 100 GB file opens in the time it takes to read a
kilobyte, which is the ChimeraX lesson and the whole point of the contract.
"""

from __future__ import annotations

import mmap
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import gzip
import struct

import numpy as np

from ..core.model.volume import Grid, VolumeGrid

#: Byte offsets of the header fields used here (MRC2014 / CCP4 layout).
_OFF_NC, _OFF_NR, _OFF_NS = 0, 4, 8
_OFF_MODE = 12
_OFF_NCSTART, _OFF_NRSTART, _OFF_NSSTART = 16, 20, 24
_OFF_MX, _OFF_MY, _OFF_MZ = 28, 32, 36
_OFF_XLEN, _OFF_YLEN, _OFF_ZLEN = 40, 44, 48
_OFF_MAPC, _OFF_MAPR, _OFF_MAPS = 64, 68, 72
_OFF_NSYMBT = 92
_OFF_XORIGIN, _OFF_YORIGIN, _OFF_ZORIGIN = 196, 200, 204
_OFF_MAP_MAGIC = 208

_HEADER_BYTES = 1024

#: MRC mode -> sample dtype. Modes 3 and 4 hold complex transforms, which are
#: not densities and are refused rather than reinterpreted as one.
_MODE_DTYPES = {
    0: np.int8,
    1: np.int16,
    2: np.float32,
    6: np.uint16,
    12: np.float16,
}


def _read_raw(path: Path) -> bytes:
    """File contents, transparently decompressed when gzipped."""
    raw = Path(path).read_bytes()
    if not raw:
        raise ValueError(f"Empty MRC file: {path}")
    if raw[:2] == b"\x1f\x8b" or str(path).lower().endswith(".gz"):
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
    if len(raw) < _HEADER_BYTES:
        raise ValueError(f"MRC file too short to contain a header: {path}")
    return raw


def _byte_order(header: bytes) -> str:
    """``"<"`` or ``">"``, decided by whether the sizes read plausibly.

    The machine stamp is unreliable in the wild, so this uses the test a person
    would: if the grid dimensions come out absurd one way round, it is the other
    way round.
    """
    for order in ("<", ">"):
        nc, nr, ns = struct.unpack_from(order + "3i", header, _OFF_NC)
        mode = struct.unpack_from(order + "i", header, _OFF_MODE)[0]
        if (
            0 < nc < 1 << 20 and 0 < nr < 1 << 20 and 0 < ns < 1 << 20
            and 0 <= mode <= 32
        ):
            return order
    return "<"


def _axis_permutation(
    mapc: int, mapr: int, maps: int
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """``(crs_to_ijk, ijk_to_crs)`` from the header's axis assignment.

    Falls back to the identity when the three values are not a permutation of
    1, 2, 3 -- some writers leave them zero, and a partial permutation would
    scramble the map rather than merely misplace it.
    """
    if {mapc, mapr, maps} == {1, 2, 3}:
        crs_to_ijk = (mapc - 1, mapr - 1, maps - 1)
        ijk_to_crs = [0, 0, 0]
        for axis in range(3):
            ijk_to_crs[crs_to_ijk[axis]] = axis
        return crs_to_ijk, (ijk_to_crs[0], ijk_to_crs[1], ijk_to_crs[2])
    return (0, 1, 2), (0, 1, 2)


def _data_origin(header, ijk_to_crs, step, data_size, unit_cell, i32, f32):
    """Where index ``(0, 0, 0)`` sits, by the reference reader's preference rule.

    The MRC 2000 xyz origin wins when it is non-zero and finite; otherwise the
    start indices are used, in voxels, mapped through the axis permutation. Many
    modern files leave one of the two at zero while the other is right, which is
    why this is a preference rather than a choice of format version.
    """
    is_mrc2000 = header[_OFF_MAP_MAGIC:_OFF_MAP_MAGIC + 4] == b"MAP "
    xyz_origin = (f32(_OFF_XORIGIN), f32(_OFF_YORIGIN), f32(_OFF_ZORIGIN))
    if (
        is_mrc2000
        and any(value != 0.0 for value in xyz_origin)
        and all(np.isfinite(value) for value in xyz_origin)
    ):
        return xyz_origin

    crs_start = (i32(_OFF_NCSTART), i32(_OFF_NRSTART), i32(_OFF_NSSTART))
    ijk_start = [crs_start[a] for a in ijk_to_crs]
    # Uninitialised start values show up as absurd numbers rather than as zero;
    # placing a map by them would put it far outside the scene.
    limit = 10 * max(max(unit_cell), max(data_size))
    if any(abs(value) > limit for value in ijk_start):
        return (0.0, 0.0, 0.0)
    return tuple(
        float(start) * float(spacing) for start, spacing in zip(ijk_start, step)
    )


@dataclass
class _MrcHeader:
    """Everything the 1024-byte header says, resolved once at open.

    The heavy fields are already in **x, y, z** order -- ``shape``, ``perm``,
    ``step``, ``origin`` -- so the windowed reader never re-derives them. ``perm``
    is the transpose that turns the stored ``(s, r, c)`` array into ``(x, y, z)``.
    """

    shape: Tuple[int, int, int]        # x, y, z voxel counts
    crs_shape: Tuple[int, int, int]    # nc, nr, ns as stored (fast to slow)
    step: Tuple[float, float, float]   # x, y, z spacing
    origin: Tuple[float, float, float]
    dtype: np.dtype                    # with byte order applied
    perm: Tuple[int, int, int]         # array-axis transpose (s,r,c) -> (x,y,z)
    data_offset: int
    file_size: int
    n_voxels: int


def _parse_header(header_bytes: bytes, file_size: int, name: str) -> _MrcHeader:
    """Resolve a 1024-byte header against the file it came from.

    Raises the same :class:`ValueError` s the whole-file reader raised, for the
    same reason: a truncated file, an unsupported mode, or dimensions that make
    no sense look like data rather than like an error when they are guessed at.
    """
    if len(header_bytes) < _HEADER_BYTES:
        raise ValueError(f"MRC file too short to contain a header: {name}")

    order = _byte_order(header_bytes)

    def i32(offset: int) -> int:
        return int(struct.unpack_from(order + "i", header_bytes, offset)[0])

    def f32(offset: int) -> float:
        return float(struct.unpack_from(order + "f", header_bytes, offset)[0])

    nc, nr, ns = i32(_OFF_NC), i32(_OFF_NR), i32(_OFF_NS)
    if nc <= 0 or nr <= 0 or ns <= 0:
        raise ValueError(f"Invalid MRC grid dimensions in {name}: {nc} x {nr} x {ns}")

    mode = i32(_OFF_MODE)
    dtype = _MODE_DTYPES.get(mode)
    if dtype is None:
        raise ValueError(
            f"Unsupported MRC mode {mode} in {name} "
            f"(supported: {sorted(_MODE_DTYPES)})"
        )

    nsymbt = i32(_OFF_NSYMBT)
    if nsymbt < 0 or nsymbt > file_size - _HEADER_BYTES:
        nsymbt = 0
    data_offset = _HEADER_BYTES + nsymbt

    n_voxels = nc * nr * ns
    itemsize = np.dtype(dtype).itemsize
    if data_offset + n_voxels * itemsize > file_size:
        raise ValueError(
            f"MRC file {name} is truncated: expected at least "
            f"{data_offset + n_voxels * itemsize} bytes, got {file_size}"
        )

    _crs_to_ijk, ijk_to_crs = _axis_permutation(
        i32(_OFF_MAPC), i32(_OFF_MAPR), i32(_OFF_MAPS)
    )
    # Array axis ``2 - q`` holds crs axis ``q``, so spatial axis ``a`` lives on
    # array axis ``2 - ijk_to_crs[a]``: that index is ``perm[a]``, and
    # ``stored.transpose(perm)`` is the map in x, y, z order.
    perm = tuple(2 - ijk_to_crs[axis] for axis in range(3))
    shape = tuple((nc, nr, ns)[ijk_to_crs[axis]] for axis in range(3))

    mx, my, mz = i32(_OFF_MX), i32(_OFF_MY), i32(_OFF_MZ)
    xlen, ylen, zlen = f32(_OFF_XLEN), f32(_OFF_YLEN), f32(_OFF_ZLEN)
    if mx > 0 and my > 0 and mz > 0 and xlen > 0 and ylen > 0 and zlen > 0:
        step = (xlen / mx, ylen / my, zlen / mz)
    else:
        step = (1.0, 1.0, 1.0)

    origin = _data_origin(
        header_bytes, ijk_to_crs, step, shape, (mx, my, mz), i32, f32
    )
    return _MrcHeader(
        shape=shape, crs_shape=(nc, nr, ns), step=step, origin=origin,
        dtype=np.dtype(dtype).newbyteorder(order),
        perm=perm, data_offset=data_offset, file_size=file_size,
        n_voxels=n_voxels,
    )


def parse_mrc_header(path) -> _MrcHeader:
    """Read and resolve the header alone -- no samples cross into memory."""
    path = Path(path)
    with open(path, "rb") as handle:
        header_bytes = handle.read(_HEADER_BYTES + 1)
        if not header_bytes:
            raise ValueError(f"Empty MRC file: {path}")
        if header_bytes[:2] == b"\x1f\x8b" or str(path).lower().endswith(".gz"):
            raise ValueError(f"{path} is gzip-compressed; open it with MrcGrid")
        file_size = handle.seek(0, 2)
    return _parse_header(header_bytes[:_HEADER_BYTES], file_size, str(path))


class MrcGrid(Grid):
    """An MRC/CCP4/MAP file as a :class:`~chimol.core.model.volume.Grid`.

    Opens by header alone; :meth:`read_region` brings only the asked-for box,
    at the asked-for stride, into memory. Uncompressed files are memory-mapped
    -- a region read is a slice of the mapping and the kernel pages in what it
    touches -- while a gzipped file is inflated once on open, because a member
    of a gzip stream cannot be seeked into any other way.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.stem
        self._map = None
        self._file = None
        self._raw: bytes = b""
        if str(self.path).lower().endswith(".gz") or self._is_gzip():
            self._raw = _read_raw(self.path)
            self.header = _parse_header(
                self._raw[:_HEADER_BYTES], len(self._raw), str(self.path))
        else:
            self.header = parse_mrc_header(self.path)
            self._file = open(self.path, "rb")
            self._map = mmap.mmap(
                self._file.fileno(), 0, access=mmap.ACCESS_READ)
        source = self._map if self._map is not None else self._raw
        # Stored slowest axis first: a plain ``(ns, nr, nc)`` view of the file
        # bytes; every read transposes its window into x, y, z order.
        nc, nr, ns = self.header.crs_shape
        self._stored = np.frombuffer(
            source, dtype=self.header.dtype,
            count=self.header.n_voxels, offset=self.header.data_offset,
        ).reshape((ns, nr, nc))
        self.shape = tuple(int(n) for n in self.header.shape)
        self.origin = np.asarray(self.header.origin, dtype=float)
        self.step = np.asarray(self.header.step, dtype=float)

    def _is_gzip(self) -> bool:
        """The magic bytes, for a gzipped file without the suffix."""
        try:
            with open(self.path, "rb") as handle:
                return handle.read(2) == b"\x1f\x8b"
        except OSError:
            return False

    # -- the Grid read contract ------------------------------------------ #
    def read_region(self, origin, size, step) -> np.ndarray:
        """One window of the map, subsampled, as a float32 ``(x, y, z)`` array.

        ``origin``/``size``/``step`` are in x, y, z voxels; the window is
        clipped to the grid, as a caller asking for the whole map through
        ``(0, 0, 0), shape, 1`` should not have to clip it itself.
        """
        sl = []
        for axis in range(3):
            begin = int(origin[axis])
            count = int(size[axis])
            stride = max(int(step[axis]), 1)
            begin = max(min(begin, self.shape[axis]), 0)
            stop = max(min(begin + max(count, 0), self.shape[axis]), begin)
            sl.append(slice(begin, stop, stride))
        stored = [slice(None)] * 3
        for axis in range(3):
            stored[self.header.perm[axis]] = sl[axis]
        window = self._stored[tuple(stored)].transpose(self.header.perm)
        return np.ascontiguousarray(window, dtype=np.float32)

    def sample_stats(self, max_voxels: int = 4_000_000):
        """``(low, high, histogram_256)`` over a uniform strided sample.

        A tomogram's full histogram is a scan of tens of gigabytes; a uniform
        stride that lands around ``max_voxels`` samples gives the same shape of
        distribution for the defaults and the transfer function, at no cost
        that scales with the file.
        """
        stride = 1
        while np.prod([((n + stride - 1) // stride) for n in self.shape]) \
                > max_voxels and stride < 64:
            stride += 1
        sample = self.read_region((0, 0, 0), self.shape, (stride,) * 3).ravel()
        finite = sample[np.isfinite(sample)]
        if finite.size == 0:
            return 0.0, 0.0, np.zeros(256, dtype=np.int64)
        low, high = float(finite.min()), float(finite.max())
        counts, _ = np.histogram(finite, bins=256, range=(low, high))
        return low, high, counts.astype(np.int64)

    def close(self) -> None:
        self._stored = None
        self._raw = b""
        if self._map is not None:
            try:
                self._map.close()
            except BufferError:
                pass
            self._map = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "MrcGrid":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_mrc_grid(path: Path) -> VolumeGrid:
    """Read an MRC/CCP4/MAP file into a :class:`~chimol.core.model.volume.VolumeGrid`.

    Parameters
    ----------
    path : pathlib.Path
        File to read; ``.gz`` is handled.

    Returns
    -------
    VolumeGrid
        The map, with its axes in x, y, z order and placed at its true origin.

    Raises
    ------
    ValueError
        For a truncated file, an unsupported mode, or header dimensions that make
        no sense. All are refused rather than guessed at, because a map drawn in
        the wrong place looks like a result.
    """
    with MrcGrid(path) as grid:
        return VolumeGrid.from_array(
            grid.read_region((0, 0, 0), grid.shape, (1, 1, 1)),
            origin=tuple(grid.origin), step=tuple(grid.step),
            name=grid.name,
        )


def load_mrc_as_points(path: Path, max_points: int = 250_000) -> Tuple[np.ndarray, dict]:
    """A map as a thinned point cloud above its default contour.

    Kept for callers that predate :class:`~chimol.core.model.volume.VolumeGrid`, and now
    derived from it rather than parsing the file a second time -- two parsers of
    one format is two behaviours to keep correct. New code should load the grid
    and contour it, which is what a map object does.

    Returns
    -------
    tuple
        ``(positions, meta)`` -- ``(N, 3)`` float32 world coordinates and a
        summary dict.
    """
    grid = load_mrc_grid(Path(path))
    level = grid.default_level()

    mask = np.isfinite(grid.values) & (grid.values >= level)
    if not mask.any():
        mask = np.isfinite(grid.values)
    i_idx, j_idx, k_idx = np.nonzero(mask)
    if i_idx.size == 0:
        raise ValueError(f"MRC map in {path} has no finite values to show")

    positions = grid.index_to_world(
        np.column_stack((i_idx, j_idx, k_idx)).astype(float)
    ).astype(np.float32, copy=False)

    n_points = positions.shape[0]
    if max_points > 0 and n_points > max_points:
        positions = positions[:: max(1, n_points // max_points)]
        n_points = positions.shape[0]

    finite = grid.values[np.isfinite(grid.values)]
    meta = {
        "shape": tuple(int(n) for n in reversed(grid.shape)),
        "voxel_size": tuple(float(s) for s in grid.step),
        "n_voxels": grid.voxel_count,
        "threshold": float(level),
        "mean": float(finite.mean()) if finite.size else 0.0,
        "std": float(finite.std()) if finite.size else 0.0,
        "n_points": int(n_points),
        "origin": tuple(float(o) for o in grid.origin),
    }
    return positions, meta


__all__ = ["load_mrc_as_points", "load_mrc_grid", "MrcGrid", "parse_mrc_header"]


def write_mrc(path, density: np.ndarray, origin, step: float) -> Path:
    """Write a density on a regular grid as an MRC2014 map (mode 2, float32).

    Parameters
    ----------
    path : str or pathlib.Path
        Destination file.
    density : numpy.ndarray
        ``(nx, ny, nz)`` values, indexed ``[x, y, z]`` -- the layout
        :class:`~chimol.core.model.volume.VolumeGrid` and the labelling AVs use.
    origin : sequence of float
        World position of voxel ``(0, 0, 0)``, in angstrom.
    step : float
        Voxel edge, in angstrom (cubic voxels).

    Returns
    -------
    pathlib.Path
        The file written. :func:`load_mrc_grid` reads it back to the same grid.
    """
    data = np.asarray(density, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"an MRC map is three-dimensional, not {data.ndim}-dimensional")
    nx, ny, nz = (int(n) for n in data.shape)
    step = float(step)
    header = bytearray(_HEADER_BYTES)
    struct.pack_into("<3i", header, _OFF_NC, nx, ny, nz)
    struct.pack_into("<i", header, _OFF_MODE, 2)
    struct.pack_into("<3i", header, _OFF_NCSTART, 0, 0, 0)
    struct.pack_into("<3i", header, _OFF_MX, nx, ny, nz)
    struct.pack_into("<3f", header, _OFF_XLEN, nx * step, ny * step, nz * step)
    struct.pack_into("<3f", header, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", header, _OFF_MAPC, 1, 2, 3)
    finite = data[np.isfinite(data)]
    lo, hi, mean = ((float(finite.min()), float(finite.max()), float(finite.mean()))
                    if finite.size else (0.0, 0.0, 0.0))
    struct.pack_into("<3f", header, 76, lo, hi, mean)
    struct.pack_into("<i", header, 88, 1)                        # ispg
    struct.pack_into("<i", header, _OFF_NSYMBT, 0)
    struct.pack_into("<i", header, 152, 20140)                   # nversion
    ox, oy, oz = (float(v) for v in np.asarray(origin, dtype=float).reshape(3))
    struct.pack_into("<3f", header, _OFF_XORIGIN, ox, oy, oz)
    header[_OFF_MAP_MAGIC:_OFF_MAP_MAGIC + 4] = b"MAP "
    header[212:216] = bytes((0x44, 0x44, 0x00, 0x00))            # little-endian stamp
    struct.pack_into("<f", header, 216, float(finite.std()) if finite.size else 0.0)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fp:
        fp.write(bytes(header))
        # Columns (x) fastest: the [x, y, z] array written z-major.
        fp.write(np.ascontiguousarray(data.transpose(2, 1, 0)).astype("<f4").tobytes())
    return out
