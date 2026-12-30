"""HDF5 volumes as a Grid.

``h5py`` is optional (refused with the cure named when absent), because a
viewer build without HDF data should not carry the dependency. The reader
is deliberately generic: HDF5 volume layouts vary (PetaKit5D's pipeline,
IMOD's, napari's writers), so it takes the largest dense 3-5-D dataset in
the file unless one is named, and reads the trailing three axes as the
grid -- ``(x, y, z)`` fastest-last, an optional channel axis before them,
an optional time axis before that. A layout that does not fit that shape
converts its data to raw/NRRD instead; guessing further is how a viewer
ends up displaying a transposed tomogram confidently.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["H5VolumeGrid", "h5_volume_layout"]


def _datasets(handle):
    """``[(path, dataset), ...]`` for every dense array in the file."""
    found = []

    def _visit(name, value):
        if hasattr(value, "shape") and getattr(value, "dtype", None) \
                and value.dtype.kind in "iuf" and 3 <= value.ndim <= 5:
            found.append((name, value))

    handle.visititems(_visit)
    if not found and hasattr(handle, "shape"):        # the file IS a dataset
        found.append(("/", handle))
    return found


def h5_volume_layout(path, dataset: str = ""):
    """``(shape_xyz, n_channels, n_t, dataset_name)`` by metadata alone."""
    try:
        import h5py                                   # noqa: PLC0415
    except ImportError as error:
        raise ValueError(
            f"reading {Path(path).name} needs h5py "
            "(pip install h5py)") from error
    with h5py.File(path, "r") as handle:
        if dataset:
            chosen = handle[dataset]
        else:
            candidates = _datasets(handle)
            if not candidates:
                raise ValueError(
                    f"{Path(path).name}: no 3-5 D dense dataset in the file")
            chosen = max(candidates, key=lambda pair: int(
                np.prod(pair[1].shape)))[1]
        dims = [int(n) for n in chosen.shape]
        if len(dims) == 3:
            nz, ny, nx = dims
            nc = nt = 1
        elif len(dims) == 4:
            nt = 1
            nc, nz, ny, nx = dims
        else:
            nt, nc, nz, ny, nx = dims
        return (nx, ny, nz), max(nc, 1), max(nt, 1), chosen.name


class H5VolumeGrid:
    """One channel and timepoint of an HDF5 dataset, read by window."""

    def __init__(self, path, *, channel: int = 0, time: int = 0,
                 dataset: str = ""):
        self.path = Path(path)
        self.name = self.path.stem
        try:
            import h5py                               # noqa: PLC0415
        except ImportError as error:
            raise ValueError(
                f"reading {self.path.name} needs h5py "
                "(pip install h5py)") from error
        shape, n_channels, n_t, name = h5_volume_layout(path, dataset)
        self._n_channels, self._n_t = n_channels, n_t
        self._channel, self._time = int(channel) % n_channels, \
            int(time) % n_t
        self._file = h5py.File(path, "r")
        self._data = self._file[name[1:] if name.startswith("/") else name]
        self.shape = shape
        self.origin = np.zeros(3, dtype=float)
        self.step = np.ones(3, dtype=float)     # layouts carry no units

    def read_region(self, origin, size, step) -> np.ndarray:
        sl = []
        for axis in range(3):                  # grid x, y, z -> stored z, y, x
            begin = max(min(int(origin[axis]), self.shape[axis]), 0)
            stop = max(min(begin + max(int(size[axis]), 0),
                           self.shape[axis]), begin)
            stride = max(int(step[axis]), 1)
            sl.append(slice(begin, stop, stride))
        full = [slice(None)] * self._data.ndim
        if self._data.ndim >= 4:
            full[0] = self._time
        if self._data.ndim >= 5:
            full[1] = self._channel
        elif self._data.ndim == 4:
            full[0] = self._channel
        full[-3:] = sl[::-1]
        window = np.asarray(self._data[tuple(full)]).transpose(2, 1, 0)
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
        if self._file is not None:
            self._file.close()
            self._file = None
