"""In-memory maps on the GPU raymarch (PRD-128 WP12: one volume renderer).

A map object (`load map.mrc`, `volume`, a density a plugin computed) used to
draw its *image* style as three CPU-built stacks of translucent planes, while
a `.tomo.pto` container drew through the GPU raymarch. This module puts the
map on the raymarch too: the grid is written once as a `.tomo.pto` in a
cache directory **in scene coordinates**, opened as a
:class:`~chimol.render.vol.VolView`, and handed to the renderer with the
containers.

The placement is the whole difficulty, and it has three parts, each of which
puts the map somewhere plausible and wrong on its own:

1. **The scene frame.** The renderer draws everything in scene units --
   ``(world - raw_center) * scale_factor`` per object -- minus the scene
   anchor. A container's tiles are placed from its own ``origin``/``step``
   minus that anchor, so a map must be written with its origin and step
   already in scene units: ``origin_s = (origin - raw_center) * scale``,
   ``step_s = step * scale``. Written in Å it lands ``scale``-times too small
   and off by the raw centre (the structure is drawn in Å x 10).
2. **Voxel centres vs voxel boxes.** A grid's sample ``i`` sits *at*
   ``origin + i * step``; a container's voxel ``i`` *covers*
   ``[origin + i*step, origin + (i+1)*step]`` and its texel centre is half a
   step further on. The container is therefore written with its origin half
   a step back.
3. **Axis order.** A grid's ``values`` are ``(nx, ny, nz)``, x first, which is
   also the order `build_volume` reads regions in and the renderer's brick
   upload expects (it transposes each tile to x-fastest itself); nothing to
   do but not to transpose a second time.

A rotated grid (a non-identity ``rotation``) cannot be expressed by an
origin and a step, and keeps the planes.
"""
from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

#: ``CHIMOL_MAP_RAYMARCH=0`` keeps the CPU planes for the image style.
ENABLED = os.environ.get("CHIMOL_MAP_RAYMARCH", "1") != "0"


def _cache_dir() -> Path:
    root = Path(os.environ.get("CHIMOL_MAP_CACHE")
                or Path(tempfile.gettempdir()) / "chimol-map-volumes")
    root.mkdir(parents=True, exist_ok=True)
    return root


def scene_placement(grid, raw_center, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """``(origin, step)`` of the container that draws ``grid`` in scene units.

    See the module docstring: the scene frame, and half a voxel back so the
    container's texel centres land on the grid's samples.
    """
    origin = np.asarray(grid.origin, dtype=np.float64).reshape(3)
    step = np.asarray(grid.step, dtype=np.float64).reshape(3)
    centre = (np.zeros(3) if raw_center is None
              else np.asarray(raw_center, dtype=np.float64).reshape(3))
    scale = float(scale) or 1.0
    step_s = step * scale
    origin_s = (origin - centre) * scale - 0.5 * step_s
    return origin_s, step_s


def can_raymarch(grid) -> bool:
    """Whether ``grid`` can be drawn by the raymarch (axis-aligned, 3-D)."""
    if not ENABLED:
        return False
    values = getattr(grid, "values", None)
    if values is None or np.ndim(values) != 3 or min(np.shape(values)) < 2:
        return False
    rotation = np.asarray(getattr(grid, "rotation", np.eye(3)), dtype=float)
    return bool(np.allclose(rotation, np.eye(3)))


def map_volume_view(grid, raw_center, scale: float, levels, *, previous=None):
    """The :class:`VolView` that draws ``grid`` in scene units, or ``None``.

    ``previous`` (the view this object drew last time) is reused when the
    grid and its placement are unchanged, so a transfer-function edit only
    repaints the LUT. The container is written once per (grid, placement)
    and cached on disk under a digest of both.
    """
    from ..core.model.volume import VolumeGrid  # noqa: PLC0415
    from .vol import VolView, build_volume  # noqa: PLC0415

    if not can_raymarch(grid):
        return None
    origin_s, step_s = scene_placement(grid, raw_center, scale)
    values = np.asarray(grid.values)
    key = (id(values), values.shape, tuple(np.round(origin_s, 9)), tuple(np.round(step_s, 9)))
    if previous is not None and getattr(previous, "_map_key", None) == key:
        view = previous
    else:
        digest = hashlib.sha1()
        digest.update(np.ascontiguousarray(values, dtype=np.float32).tobytes())
        digest.update(np.asarray(origin_s, dtype=np.float64).tobytes())
        digest.update(np.asarray(step_s, dtype=np.float64).tobytes())
        path = _cache_dir() / f"map_{digest.hexdigest()[:20]}.tomo.pto"
        if not path.exists():
            placed = VolumeGrid.from_array(
                np.asarray(values, dtype=np.float32), origin=origin_s, step=step_s,
                name=getattr(grid, "name", "map"))
            tmp = path.with_name(path.name + f".{os.getpid()}.part.tomo.pto")
            built = build_volume(placed, tmp)
            os.replace(built, path)
        view = VolView.open(path)
        view._map_key = key
        view.render_mode = "composite"
        view.adaptive = False
    view.set_lut_levels(list(levels or []))
    return view


__all__ = ["ENABLED", "can_raymarch", "map_volume_view", "scene_placement"]
