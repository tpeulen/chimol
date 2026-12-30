"""OME-TIFF / TIFF stacks as volumes, through tifffile when it is present.

Confocal and light-sheet stacks arrive as multi-page TIFF or OME-TIFF; the
pages are z slices and the OME metadata carries the physical voxel size.
tifffile reads every flavour of these and is an *optional* dependency: the
reader refuses with the cure named when it is missing, and nothing else in
chimol needs it. The result is an in-memory
:class:`~chimol.core.model.volume.VolumeGrid` -- an image stack is a few
gigabytes at most, and the tens-of-gigabytes road runs through
:class:`~chimol.io.mrc.MrcGrid` and the tiled container instead.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.model.volume import VolumeGrid


def _ome_voxel_size(text: str) -> tuple[tuple[float, float, float], str]:
    """``PhysicalSizeX/Y/Z`` and their unit from OME-XML, or unit voxels."""
    def find(axis: str) -> Optional[float]:
        hit = re.search(rf'PhysicalSize{axis}="([0-9.eE+-]+)"', text)
        return float(hit.group(1)) if hit else None

    x, y, z = find("X"), find("Y"), find("Z")
    unit_hit = re.search(r'PhysicalSizeXUnit="([^"]+)"', text)
    unit = unit_hit.group(1) if unit_hit else "µm"
    if x is None or y is None or z is None:
        return (1.0, 1.0, 1.0), unit
    # to Angstroms: the scene's unit, so a model overlays the stack honestly
    to_a = {"µm": 1.0e4, "um": 1.0e4, "nm": 10.0, "mm": 1.0e7,
            "cm": 1.0e8, "m": 1.0e10, "A": 1.0, "Å": 1.0}.get(unit, 1.0e4)
    return (x * to_a, y * to_a, z * to_a), unit


def tiff_series_layout(path):
    """``(axes, shape)`` of a stack's first series, without the samples.

    The converter's channel/time enumeration: it needs to know how many
    channels and timepoints a file carries *before* deciding what to loop
    over, and reading the samples to find out would materialise the whole
    stack once per question.
    """
    try:
        import tifffile                             # noqa: PLC0415
    except ImportError as error:
        raise ValueError(
            f"reading {Path(path).name} needs tifffile "
            "(pip install tifffile)") from error

    with tifffile.TiffFile(Path(path)) as tif:
        series = tif.series[0]
        return (getattr(series, "axes", "") or "").upper(), \
            tuple(int(n) for n in series.shape)


def read_tiff_volume(path, *, channel: int = 0, time: int = 0) -> VolumeGrid:
    """A multi-page / OME-TIFF stack as a :class:`VolumeGrid`.

    Selects one ``channel`` and one ``time`` of the series (whichever of
    those axes the file carries) and returns the 3-D field. The converter
    calls this once per (channel, timepoint) it wants in the container.
    """
    try:
        import tifffile                             # noqa: PLC0415
    except ImportError as error:
        raise ValueError(
            f"reading {Path(path).name} needs tifffile "
            "(pip install tifffile)") from error

    path = Path(path)
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes = getattr(series, "axes", "") or ""
        pages = np.asarray(series.asarray())
        ome = tif.ome_metadata or ""

    pages = np.asarray(pages)
    if pages.ndim == 2:
        pages = pages[None]
    upper = axes.upper()
    for name, index in (("C", channel), ("T", time)):
        pos = upper.find(name)
        if pos >= 0 and pages.ndim > 3:
            pages = np.take(pages, int(index) % pages.shape[pos], axis=pos)
            upper = upper.replace(name, "")
    if pages.ndim != 3:
        raise ValueError(
            f"{path.name}: a stack must be 3-D after channel/time "
            f"selection; got shape {pages.shape}")
    # z, y, x -> the grid's (x, y, z)
    values = np.ascontiguousarray(pages.transpose(2, 1, 0),
                                  dtype=np.float32)
    step, unit = _ome_voxel_size(ome) if ome else ((1.0, 1.0, 1.0), "px")
    return VolumeGrid.from_array(values, step=step, name=path.stem)


def read_tiff_stack(path, *, channel: int = 0) -> VolumeGrid:
    """The first-series stack as a grid; see :func:`read_tiff_volume`.

    Kept for the callers that always meant "channel ``channel`` of this
    stack, one timepoint": the panel's map path and the tests.
    """
    return read_tiff_volume(path, channel=channel)


__all__ = ["read_tiff_stack"]
