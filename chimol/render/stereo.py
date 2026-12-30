"""Camera modes for pictures: stereo pairs and 360 panoramas.

Every mode is built from ordinary renders of the scene with other cameras --
the one renderer, unchanged -- and composed here in numpy:

* **side-by-side / top-bottom / anaglyph**: two eyes, each a camera moved half
  the eye separation along the view's right axis and turned in to look at the
  convergence point (the centre of rotation by default, so it sits on the
  screen plane). ``sbs`` puts left beside right, ``tb`` left over right;
  ``anaglyph`` takes the left eye's luminance for red and the right eye's
  green and blue for cyan.
* **360**: six 90-degree square views from the camera's own position (a cube
  map), resampled into an equirectangular image twice as wide as it is high
  -- the format panorama viewers take. Export only.

View states are PyMOL's 18 floats (:mod:`chimol.core.camera.view_state`):
rows of the rotation are the camera's right, up and back in the world, and
the camera sits ``distance`` behind the target along ``back``.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

STEREO_MODES = ("sbs", "tb", "anaglyph")
MODES = ("mono", *STEREO_MODES, "360")


def _camera(state):
    from ..core.camera.view_state import unpack_view_state  # noqa: PLC0415

    vs = unpack_view_state(state)
    rot = np.asarray(vs.rotation, dtype=float)
    position = np.asarray(vs.target, dtype=float) + float(vs.distance) * rot[2]
    return vs, rot, position


def _look(vs, position, forward, up_hint, fov=None, distance=None) -> list:
    """A view state at ``position`` looking along ``forward``."""
    from ..core.camera.view_state import pack_view_state  # noqa: PLC0415

    f = np.asarray(forward, dtype=float)
    f = f / np.linalg.norm(f)
    back = -f
    right = np.cross(np.asarray(up_hint, dtype=float), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    d = float(distance if distance is not None else vs.distance)
    target = np.asarray(position, dtype=float) + f * d
    return pack_view_state(np.vstack([right, up, back]), d, target, vs.near, vs.far,
                           fov=float(fov if fov is not None else vs.fov),
                           orthoscopic=bool(getattr(vs, "orthoscopic", False)))


def eye_states(state, separation: float, convergence: float = 0.0) -> tuple[list, list]:
    """``(left, right)`` view states for a stereo pair (toe-in).

    ``separation`` is the distance between the eyes and ``convergence`` the
    distance to the point both look at -- 0 means the centre of rotation,
    which then has no parallax. Scene units.
    """
    vs, rot, position = _camera(state)
    conv = float(convergence) if convergence and convergence > 0 else float(vs.distance)
    point = position - rot[2] * conv
    half = 0.5 * float(separation)
    eyes = []
    for sign in (-1.0, 1.0):
        eye = position + rot[0] * (sign * half)
        eyes.append(_look(vs, eye, point - eye, rot[1], distance=np.linalg.norm(point - eye)))
    return eyes[0], eyes[1]


def compose(mode: str, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The two eyes as one picture: ``sbs``, ``tb`` or ``anaglyph``."""
    left = np.asarray(left)
    right = np.asarray(right)
    if mode == "sbs":
        return np.concatenate([left, right], axis=1)
    if mode == "tb":
        return np.concatenate([left, right], axis=0)
    if mode == "anaglyph":
        lum = (0.299 * left[..., 0].astype(float) + 0.587 * left[..., 1]
               + 0.114 * left[..., 2])
        out = np.array(right, copy=True)
        out[..., 0] = np.clip(np.rint(lum), 0, 255).astype(out.dtype)
        return out
    raise ValueError(f"unknown stereo mode {mode!r}")


#: The cube's faces in the camera's own frame (right, up, back = x, y, z):
#: (forward, up).
_FACES = (
    ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),    # front
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),     # back
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),     # right
    ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),    # left
    ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),     # up
    ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),   # down
)


def cube_states(state) -> list:
    """The six 90-degree view states of a cube map at the camera's position."""
    vs, rot, position = _camera(state)
    out = []
    for forward, up in _FACES:
        f_world = rot.T @ np.asarray(forward)
        u_world = rot.T @ np.asarray(up)
        out.append(_look(vs, position, f_world, u_world, fov=90.0))
    return out


def equirectangular(render: Callable[[list, int], np.ndarray], state, width: int) -> np.ndarray:
    """A ``width x width/2`` panorama around the camera.

    ``render(view_state, size)`` draws one square face. Each output pixel's
    direction picks the face it leaves through and the face pixel it hits
    (nearest), the camera's forward at the image centre and its up at the top.
    """
    width = max(int(width) // 2 * 2, 8)
    height = width // 2
    size = max(width // 4, 8)
    faces = [np.asarray(render(s, size)) for s in cube_states(state)]
    j, i = np.mgrid[0:height, 0:width]
    lon = (i + 0.5) / width * 2.0 * np.pi - np.pi
    lat = 0.5 * np.pi - (j + 0.5) / height * np.pi
    d = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), -np.cos(lat) * np.cos(lon)], axis=-1)
    out = np.zeros((height, width, faces[0].shape[-1]), dtype=faces[0].dtype)
    best = np.full((height, width), -np.inf)
    choice = np.zeros((height, width), dtype=np.intp)
    for k, (forward, _up) in enumerate(_FACES):
        along = d @ np.asarray(forward)
        better = along > best
        best[better] = along[better]
        choice[better] = k
    for k, (forward, up) in enumerate(_FACES):
        sel = choice == k
        if not sel.any():
            continue
        f = np.asarray(forward)
        u = np.asarray(up)
        r = np.cross(u, -f)
        dk = d[sel]
        depth = dk @ f
        x = (dk @ r) / depth
        y = (dk @ u) / depth
        col = np.clip(((x + 1.0) * 0.5 * size).astype(np.intp), 0, size - 1)
        row = np.clip(((1.0 - y) * 0.5 * size).astype(np.intp), 0, size - 1)
        out[sel] = faces[k][row, col]
    return out


__all__ = ["MODES", "STEREO_MODES", "compose", "cube_states", "equirectangular", "eye_states"]
