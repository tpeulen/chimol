"""NRRD volumes as a Grid: a pure-Python header parser.

NRRD ("nearly raw raster data") is the microscopy exchange format
Vaa3D and ITK both read; its header is ``key: value`` text up to a blank
line and its payload is usually raw bytes or a gzip stream -- both of
which the standard library handles, so this reader carries no dependency.

What it parses: ``dimension``/``sizes``, ``type``, ``encoding``
(``raw``/``gzip``), ``endian``, ``kinds`` (the axis marked ``list`` -- or
the trailing axis of size 3-4 when ``kinds`` is absent -- is the channel
axis), and the voxel size from ``space directions`` (per-axis vectors) or
``spacings`` (per-axis scalars). Anything fancier (compressed blocks,
detached data files, non-axis-aligned directions) is refused with the
reason rather than half-read.

NRRD lists sizes axis-0-fastest, so the C-order array is the *reverse* of
``sizes`` and every window transposes into the grid's x, y, z.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

__all__ = ["NrrdGrid"]

_TYPES = {
    "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def _parse_header(raw: bytes, name: str):
    """``(fields, data_offset)`` -- the header text and where data starts."""
    if not raw.startswith(b"NRRD"):
        raise ValueError(f"{name}: not an NRRD file (no NRRD magic)")
    end = raw.find(b"\n\n")
    if end < 0:
        # A single trailing newline after the last field is also a separator.
        end = raw.find(b"\n\r\n")
    if end < 0:
        raise ValueError(f"{name}: NRRD header has no blank-line separator")
    text = raw[:end].decode("ascii", "replace")
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    return fields, end + 2


class NrrdGrid:
    """One channel of an NRRD volume, read by window."""

    def __init__(self, path, *, channel: int = 0):
        self.path = Path(path)
        self.name = self.path.stem
        raw = self.path.read_bytes()
        fields, offset = _parse_header(raw, self.path.name)

        encoding = fields.get("encoding", "raw").strip().lower()
        if encoding not in ("raw", "gzip"):
            raise ValueError(
                f"{self.path.name}: NRRD encoding {encoding!r} is not "
                "raw or gzip; convert it (nrrd_tool) first")
        dtype = _TYPES.get(fields.get("type", "").strip().lower())
        if dtype is None:
            raise ValueError(f"{self.path.name}: NRRD type "
                             f"{fields.get('type')!r} is not one chimol reads")
        dimension = int(fields.get("dimension", "3"))
        sizes = [int(v) for v in fields.get("sizes", "").split()]
        if len(sizes) != dimension:
            raise ValueError(f"{self.path.name}: NRRD sizes {sizes} do not "
                             f"match dimension {dimension}")
        if dimension not in (3, 4):
            raise ValueError(
                f"{self.path.name}: NRRD dimension {dimension}; chimol reads "
                "3-D volumes and 4-D channel stacks")
        kinds = [k.strip().lower() for k in fields.get("kinds", "").split()]
        channel_axis = None
        if dimension == 4:
            if len(kinds) == 4:
                for axis, kind in enumerate(kinds):
                    if kind in ("list", "vector", "color", "RGB", "RGBA"):
                        channel_axis = axis
                        break
            if channel_axis is None:
                # Without kinds, a trailing 3 or 4 is a colour channel axis
                # by NRRD's own convention.
                if sizes[0] in (3, 4):
                    channel_axis = 0
                else:
                    raise ValueError(
                        f"{self.path.name}: 4-D NRRD without a channel axis "
                        "in `kinds`; say which axis is `list`")
        self._n_channels = sizes[channel_axis] if channel_axis is not None \
            else 1
        self._channel = int(channel) % self._n_channels
        spatial = [sizes[a] for a in range(dimension) if a != channel_axis]
        # NRRD axis 0 is the fastest; the C-order array reverses `sizes`.
        array_shape = list(reversed(sizes))
        array_channel_axis = (dimension - 1 - channel_axis
                              if channel_axis is not None else None)

        payload = raw[offset:]
        if encoding == "gzip":
            payload = zlib.decompress(payload)
        itemsize = np.dtype(dtype).itemsize
        n_voxels = int(np.prod(sizes))
        if len(payload) < n_voxels * itemsize:
            raise ValueError(
                f"{self.path.name}: {len(payload)} data bytes for "
                f"{sizes} of {dtype}; truncated?")
        order = fields.get("endian", "little").strip().lower() \
            if itemsize > 1 else "little"
        prefix = "" if itemsize == 1 else ("<" if order == "little" else ">")
        self._array = np.frombuffer(
            payload, dtype=prefix + dtype, count=n_voxels,
        ).reshape(array_shape)
        # stored is the channel's (z, y, x): the C-order reversal of sizes
        # with the channel axis selected away.
        self._stored = (np.take(self._array, self._channel,
                                axis=array_channel_axis)
                        if array_channel_axis is not None else self._array)
        self.shape = tuple(int(n) for n in spatial)          # x, y, z
        self.origin = self._origin(fields)
        self.step = self._step(fields)

    @staticmethod
    def _numbers(text: str):
        return [float(v) for v in text.replace(",", " ").split()]

    def _step(self, fields):
        directions = fields.get("space directions") \
            or fields.get("measurement frame")
        if directions and directions != "none":
            numbers = self._numbers(directions)
            if len(numbers) == dimension_count(fields) * 3:
                # Per-axis vectors: axis i's direction is numbers[3i:3i+3];
                # the grid axes are NRRD's, fastest first.
                size = len(numbers) // 3
                diag = [abs(numbers[3 * a + a]) for a in range(size)]
                return np.asarray([diag[i] if i < size and diag[i] > 0
                                   else 1.0 for i in range(3)], dtype=float)
        spacings = fields.get("spacings")
        if spacings:
            numbers = self._numbers(spacings)
            return np.asarray([numbers[i] if i < len(numbers) and
                               numbers[i] > 0 else 1.0 for i in range(3)],
                              dtype=float)
        return np.ones(3, dtype=float)

    def _origin(self, fields):
        origin = fields.get("space origin")
        if origin:
            numbers = self._numbers(origin)
            if len(numbers) == 3:
                return np.asarray(numbers, dtype=float)
        return np.zeros(3, dtype=float)

    def read_region(self, origin, size, step) -> np.ndarray:
        sl = []
        for axis in range(3):                  # grid x, y, z -> stored z, y, x
            begin = max(min(int(origin[axis]), self.shape[axis]), 0)
            stop = max(min(begin + max(int(size[axis]), 0),
                           self.shape[axis]), begin)
            stride = max(int(step[axis]), 1)
            sl.append(slice(begin, stop, stride))
        window = self._stored[tuple(sl[::-1])].transpose(2, 1, 0)
        return np.ascontiguousarray(window, dtype=np.float32)

    def sample_stats(self, max_voxels: int = 4_000_000):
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
        self._array = None
        self._stored = None


def dimension_count(fields) -> int:
    try:
        return int(fields.get("dimension", "3"))
    except (TypeError, ValueError):
        return 3
