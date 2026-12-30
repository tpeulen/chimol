"""Vaa3D raw image stacks (``.v3draw``/``.raw``/``.stack``) as a Grid.

PRD-126 WP10: the format Vaa3D itself writes for converted stacks -- the
plainest volume format there is, and the one a Vaa3D user's data is
already in. Opened by header alone (a 46- or 50-byte prologue), the bytes
memory-mapped uncompressed, so a converter's tile reads page in exactly
what they touch.

The layout is Vaa3D's ``basic_4dimage`` raw: a 24-byte magic string, a
uint16 whose value carries the file's endianness, a uint16 datatype
(1 = uint8, 2 = uint16, 4 = float32), a uint16 bytes-per-voxel (the same
number again), then int32 dimensions ``x y z c`` and -- in the newer,
50-byte header -- ``t``. Samples run x-fastest, i.e. C order of
``(t, c, z, y, x)``, channels interleaved per file rather than per voxel.
"""
from __future__ import annotations

import mmap
from pathlib import Path

import numpy as np

__all__ = ["V3drawGrid", "v3draw_layout"]

MAGIC = b"raw_image_stack_by_hpeng"

#: datatype field -> (numpy base, itemsize)
_DTYPES = {1: ("u1", 1), 2: ("u2", 2), 4: ("f4", 4)}


def v3draw_layout(path):
    """``(shape_xyz, n_channels, n_t, dtype, byte_order)`` by header alone.

    Shared by the converter (which enumerates channels and timepoints
    before converting any of them) and the grid.
    """
    path = Path(path)
    with open(path, "rb") as handle:
        head = handle.read(50)
        size = handle.seek(0, 2)
    if len(head) < 46 or not head.startswith(MAGIC):
        raise ValueError(
            f"{path.name}: not a Vaa3D raw stack (magic {MAGIC!r} missing)")
    endian_flag = int(np.frombuffer(head, "<u2", 1, 24)[0])
    little = endian_flag in (1, 0x0100) and endian_flag == 1
    order = "<" if little else ">"
    dtype_field = int(np.frombuffer(head, order + "u2", 1, 28)[0])
    if dtype_field not in _DTYPES:
        raise ValueError(f"{path.name}: v3draw datatype {dtype_field} "
                         "is not one of 1 (u8), 2 (u16), 4 (f32)")
    base, itemsize = _DTYPES[dtype_field]
    dims = [int(v) for v in np.frombuffer(head, order + "i4", 5, 30)]
    nx, ny, nz, nc = (max(d, 1) for d in dims[:4])
    nt_candidate = max(dims[4], 1)
    per_frame = nx * ny * nz * nc * itemsize
    nbytes = size - 50
    if nbytes == per_frame * nt_candidate:
        nt = nt_candidate                    # the 50-byte, 5-dim header
    elif size - 46 == per_frame:
        nt = 1                               # the 46-byte, 4-dim header
    else:
        raise ValueError(
            f"{path.name}: {size} bytes with dims {dims[:5]} fits neither "
            "v3draw header size; the file is truncated or not raw")
    return (nx, ny, nz), nc, nt, order + base, 50 if nt > 1 or \
        size - 50 == per_frame else 46


class V3drawGrid:
    """One channel and timepoint of a stack, read by window."""

    def __init__(self, path, *, channel: int = 0, time: int = 0):
        self.path = Path(path)
        self.name = self.path.stem
        shape, n_channels, n_t, dtype, header = v3draw_layout(self.path)
        self._n_channels, self._n_t = n_channels, n_t
        self._channel = int(channel) % n_channels
        self._time = int(time) % n_t
        self._file = open(self.path, "rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        frame_shape = (shape[2], shape[1], shape[0])       # (z, y, x)
        self._frames = np.frombuffer(
            self._map, dtype=dtype, offset=header,
        ).reshape(n_t, n_channels, *frame_shape)
        self.shape = shape
        self.origin = np.zeros(3, dtype=float)
        self.step = np.ones(3, dtype=float)     # raw carries no physical size

    def read_region(self, origin, size, step) -> np.ndarray:
        frame = self._frames[self._time, self._channel]
        sl = []
        for axis in range(3):                  # grid (x, y, z) -> stored z,y,x
            begin = max(min(int(origin[axis]), self.shape[axis]), 0)
            stop = max(min(begin + max(int(size[axis]), 0),
                           self.shape[axis]), begin)
            stride = max(int(step[axis]), 1)
            sl.append(slice(begin, stop, stride))
        window = frame[tuple(sl[::-1])].transpose(2, 1, 0)
        return np.ascontiguousarray(window, dtype=np.float32)

    def sample_stats(self, max_voxels: int = 4_000_000):
        """``(low, high, histogram_256)`` over a uniform strided sample."""
        stride = 1
        while np.prod([((n + stride - 1) // stride) for n in self.shape]) \
                > max_voxels and stride < 64:
            stride += 1
        sample = self.read_region((0, 0, 0), self.shape,
                                  (stride,) * 3).ravel()
        finite = sample[np.isfinite(sample)]
        if finite.size == 0:
            return 0.0, 0.0, np.zeros(256, dtype=np.int64)
        low, high = float(finite.min()), float(finite.max())
        counts, _ = np.histogram(finite, bins=256, range=(low, high))
        return low, high, counts.astype(np.int64)

    def close(self) -> None:
        self._frames = None
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._file is not None:
            self._file.close()
            self._file = None
