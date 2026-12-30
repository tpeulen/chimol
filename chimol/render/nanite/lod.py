"""The cut: projected error, ``tau``, the size gate and the controller (PRD-129 N1).

``projected_error`` is the formula the GPU cut evaluates
(``cs_phase1``/``cs_inst_phase1`` in ``gpu_cull.wgsl``); :func:`select` is its
CPU reference, used by the tests to prove the cut is seamless (one cluster on
every root-to-leaf path) and by nothing on the frame's path.

Settings (``nanite``, ``nanite_tau``, ``nanite_min_atoms``) are read here, as
the WP4 gate is read in ``gpu_cull``: environment first (``CHIMOL_NANITE``,
``CHIMOL_NANITE_TAU``, ``CHIMOL_NANITE_MIN``), then the display config, then
the defaults. Below the gate nothing is built and nothing changes: the
default picture of every scene under it is bit-identical.
"""
from __future__ import annotations

import os

import numpy as np

#: Atoms an object needs before it is given a hierarchy (PRD-129 N1: "any
#: atom object over ~200k atoms").
MIN_ATOMS = 200_000
#: The pixel-error threshold the controller starts from, per ``render_mode``
#: preset (the presets bias the target; the controller steers from there).
TAU_BY_PRESET = {"performance": 1.0, "balanced": 0.75, "quality": 0.5}
#: The range the controller may steer ``tau`` in, as multiples of the base.
TAU_RANGE = (1.0, 8.0)
#: How many times finer than in motion a still camera may draw.
REST_GAIN = 4.0


def _config() -> dict:
    try:
        from ...core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415
        return dict(_DISPLAY_CONFIG.get("nanite") or {})
    except Exception:  # noqa: BLE001 - no config: the shipped defaults
        return {}


def enabled() -> bool:
    """``nanite on|off`` (default on above the size gate)."""
    env = os.environ.get("CHIMOL_NANITE")
    if env is not None:
        return env not in ("0", "off", "false")
    return bool(_config().get("enabled", True))


def min_atoms() -> int:
    env = os.environ.get("CHIMOL_NANITE_MIN")
    if env:
        return int(env)
    return int(_config().get("min_atoms", MIN_ATOMS))


def base_tau(preset: str | None = None) -> float:
    """The pixel-error threshold before the controller steers it."""
    env = os.environ.get("CHIMOL_NANITE_TAU")
    if env:
        return float(env)
    tau = _config().get("tau")
    if tau is not None and str(tau) != "auto":
        return float(tau)
    if preset is None:
        try:
            from ..presets import current_mode  # noqa: PLC0415
            preset = current_mode()
        except Exception:  # noqa: BLE001
            preset = "performance"
    return float(TAU_BY_PRESET.get(str(preset), 1.0))


def eligible(geom, kind: str, mode: str) -> bool:
    """Whether an impostor object takes the hierarchy (and so the GPU cut)."""
    from .. import gpu_cull  # noqa: PLC0415

    if not enabled() or not gpu_cull.eligible(geom, kind, mode):
        return False
    copies = int(getattr(geom, "instance_count", 1)) if kind == "impostor_instanced" else 1
    return int(geom.vertex_count) * copies >= min_atoms()


def camera(view: np.ndarray, proj: np.ndarray, viewport_height: float):
    """``(eye, scale, ortho)``: what :func:`projected_error` needs of a camera.

    ``eye`` is the camera in draw space (``view`` maps draw space to view
    space, a rigid motion); ``scale`` is pixels per object unit at distance 1
    (perspective) or everywhere (orthographic): ``proj[1][1] * height / 2``.
    A jittered projection has the same ``[1][1]``.
    """
    view = np.asarray(view, dtype=np.float64)
    proj = np.asarray(proj, dtype=np.float64)
    eye = -view[:3, :3].T @ view[:3, 3]
    ortho = abs(proj[3, 3] - 1.0) < 1e-9 and abs(proj[3, 2]) < 1e-12
    scale = abs(proj[1, 1]) * float(viewport_height) * 0.5
    return eye, scale, ortho


#: Closer than this (object units) to a LOD sphere's surface, a cluster's
#: error projects to "infinite": the camera is inside it, so draw finer.
NEAR = 1e-4


def projected_error(spheres: np.ndarray, error: np.ndarray, eye, scale: float,
                    ortho: bool) -> np.ndarray:
    """Pixels ``error`` subtends at the nearest point of each LOD sphere."""
    spheres = np.asarray(spheres, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    out = np.empty(error.shape)
    if ortho:
        out[:] = error * scale
    else:
        d = np.linalg.norm(spheres[:, :3] - np.asarray(eye, np.float64), axis=1) - spheres[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:] = np.where(d > NEAR, error * scale / np.maximum(d, NEAR), np.inf)
    out[error <= 0.0] = 0.0
    out[error >= 1e37] = np.inf
    return out


def coarsens(hierarchy, geom, cut) -> bool:
    """Whether any coarse cluster of any copy can pass the cut this frame.

    A lower bound on every coarse cluster's projected error: the smallest
    coarse error, scaled by the copy, at the farthest any of the object's
    LOD spheres can be (the copy's centre distance plus the root's radius).
    When that bound is above ``tau`` the cut is exactly the leaves, and the
    caller draws WP4's plain path with nothing to test -- so an object above
    the size gate seen too close to coarsen pays nothing for the hierarchy
    (measured before this check: +3-5% on the 2.2M-atom assembly at 4K).
    """
    eye, scale, ortho, tau = cut
    coarse = hierarchy.level > 0
    if not coarse.any():
        return False
    min_err = float(hierarchy.lod[coarse, 8].min())
    root = hierarchy.lod[hierarchy.parent < 0][0]
    centre, radius = np.asarray(root[:3], dtype=np.float64), float(root[3])
    copies = getattr(geom, "instance_transforms", None)
    if copies is None:
        mats = np.eye(4)[None]
    else:
        mats = np.asarray(copies, dtype=np.float64).reshape(-1, 4, 4)
    s = np.linalg.norm(mats[:, :3, :3], axis=1).max(axis=1)          # column scales
    if ortho:
        return bool((min_err * s * scale <= tau).any())
    centres = mats[:, :3, :3] @ centre + mats[:, :3, 3]
    far = np.linalg.norm(centres - np.asarray(eye, np.float64), axis=1) + radius * s
    return bool((min_err * s * scale / np.maximum(far, NEAR) <= tau).any())


def select(lod: np.ndarray, eye, scale: float, ortho: bool, tau: float) -> np.ndarray:
    """The cut on the CPU: clusters with ``own <= tau < parent``."""
    own = projected_error(lod[:, 0:4], lod[:, 8], eye, scale, ortho)
    parent = projected_error(lod[:, 4:8], lod[:, 9], eye, scale, ortho)
    return (own <= tau) & (parent > tau)


class TauController:
    """Steers ``tau`` from frame time (the PRD-128 WP17 ruling, kept).

    On the average of the last few frames: coarser by 1.2x when they run over
    the budget by 15%, finer by 0.95x when they run under 70% of it, within
    :data:`TAU_RANGE` times the preset's base. A renderer nobody watches
    (``is_interactive()`` false: tests, grabs, the benchmark) does not steer
    atom objects, so their pictures are reproducible.

    **One controller for the container too**: the streamed
    container's ``detail_px`` is ``tau * 12`` (``nanite.container``), and
    while a container steers -- always, as its own controller did -- the
    factor may go below 1 (its range is ``detail_range / 12``); atom objects
    read :meth:`tau`, which never goes below the base.
    """

    def __init__(self, target_frame_ms: float = 16.0) -> None:
        self.factor = 1.0
        self.target_frame_ms = float(target_frame_ms)
        self.adaptive = True
        #: The camera stands still: the picture that is looked at. See :meth:`_applied`.
        self.at_rest = False
        self._recent: list = []
        self._last = None

    def _applied(self) -> float:
        """The factor of this frame: what motion coarsened comes back at rest.

        By :data:`REST_GAIN` at most, so that one picture of ten million atoms stays a matter
        of a tenth of a second.
        """
        if self.at_rest and self.factor > 1.0:
            return max(1.0, self.factor / REST_GAIN)
        return self.factor

    def tau(self, preset: str | None = None) -> float:
        """The atom objects' ``tau``: never finer than the preset's base."""
        return base_tau(preset) * max(self._applied(), TAU_RANGE[0])

    def raw_tau(self, preset: str | None = None) -> float:
        """``tau`` with the factor unclamped below 1 (the container's)."""
        return base_tau(preset) * self._applied()

    def note_frame(self, now: float, low: float | None = None,
                   high: float | None = None) -> None:
        """Report a frame drawn at ``now`` (seconds, ``perf_counter``).

        ``low``/``high`` override :data:`TAU_RANGE` (the container's range).
        A second report within the same frame (the atom objects and the
        container both draw) is ignored.
        """
        if self.at_rest:
            # Drawn for the eye, not for the rate: neither it nor the pause it ends is a measure.
            self._last, self._recent = None, []
            return
        last = self._last
        if last is not None and 0.0 <= now - last < 1e-4:
            return
        self._last = now
        if not self.adaptive or last is None:
            return
        seconds = now - last
        if seconds <= 0.0 or seconds > 2.0:
            return
        self._recent = (self._recent + [seconds * 1000.0])[-4:]
        if len(self._recent) < 3:
            return
        ms = float(sum(self._recent) / len(self._recent))
        low = TAU_RANGE[0] if low is None else float(low)
        high = TAU_RANGE[1] if high is None else float(high)
        if ms > self.target_frame_ms * 1.15:
            self.factor = min(high, self.factor * 1.2)
        elif ms < self.target_frame_ms * 0.7:
            self.factor = max(low, self.factor * 0.95)
