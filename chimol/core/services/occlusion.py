"""Ambient occlusion for the CPU-built representations: the switch, the memo, the expansion.

Six representations bake occlusion through :func:`_estimate_ambient_occlusion`;
gating and memoising here means the switch governs all of them and a colour
change never recomputes a geometry-only quantity.
"""
from __future__ import annotations

import hashlib

import numpy as np

from ...geometry import _estimate_ambient_occlusion as _estimate_ambient_occlusion_raw
from ..settings.config import _DISPLAY_CONFIG


# Default per-atom van-der-Waals radius (Angstrom) used for raw-coordinate
# objects that carry no radii of their own. Sized to sit just below the real
# vdW radii the structure reader assigns (~1.5-2.0 A) so the fallback's balls
# and its surface/metaball density sigmas match the structured path once the
# coordinates are scaled by ``_scale_factor``.
_DEFAULT_ATOM_RADIUS_A = 1.5

def _estimate_ambient_occlusion(*args, **kwargs):
    """Per-point ambient occlusion, honouring the global switch.

    Six representations bake occlusion through this name and only one of them
    consulted ``occlusion.enabled`` -- so turning occlusion off left sticks,
    balls, beads and both surface paths shading exactly as before. Gating here
    rather than at each call site means the switch governs all of them and a new
    representation cannot forget to ask.

    Returns
    -------
    numpy.ndarray or None
        The occlusion array, or ``None`` when occlusion is switched off. Callers
        already treat ``None`` as "no occlusion available".
    """
    if not _occlusion_enabled():
        return None
    return _occlusion_memo(*args, **kwargs)

#: The last few occlusion results, keyed by the geometry that produced them.
#: Small because entries are one float per point and the interesting case is
#: *repeating* one query, not accumulating many.
_OCCLUSION_CACHE: dict[tuple, np.ndarray] = {}

_OCCLUSION_CACHE_MAX = 4

def _occlusion_memo(points, *args, **kwargs):
    """:func:`_estimate_ambient_occlusion_raw`, memoised on its inputs.

    Occlusion is a function of **geometry alone** -- where the spheres are and
    how big a neighbourhood counts -- so a command that changes only *colour*
    has no business recomputing it. ``spectrum molecule`` on the 234,184-bead
    nuclear pore did exactly that, spending 4.7 s to arrive at the array it had
    already computed during the load.

    The key is a hash of the coordinates rather than their identity, because
    the caller rebuilds the array each time and ``id()`` would never hit.
    Hashing 5.6 MB costs a few milliseconds against the seconds it saves; on a
    miss it is noise beside the search itself.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    try:
        key = (
            hashlib.blake2b(pts.tobytes(), digest_size=16).digest(),
            pts.shape,
            args,
            tuple(sorted(kwargs.items())),
        )
    except Exception:  # noqa: BLE001 - an unhashable argument is not worth failing over
        return _estimate_ambient_occlusion_raw(points, *args, **kwargs)

    hit = _OCCLUSION_CACHE.get(key)
    if hit is None:
        out = _estimate_ambient_occlusion_raw(points, *args, **kwargs)
        if out is None:
            return None
        if len(_OCCLUSION_CACHE) >= _OCCLUSION_CACHE_MAX:
            _OCCLUSION_CACHE.pop(next(iter(_OCCLUSION_CACHE)))
        hit = np.asarray(out)
        _OCCLUSION_CACHE[key] = hit

    # A copy, for the same reason the sequence gradient hands out one: callers
    # shade this in place, and a cache that hands out its own array turns that
    # into either a corrupted later hit or an "assignment destination is
    # read-only" raised from a call site that has done nothing wrong. Marking it
    # read-only was tried and produced exactly the latter, from `spectrum`
    # during a demo load. One float per point is nothing beside the neighbour
    # search this avoids.
    return hit.copy()

def _occlusion_enabled() -> bool:
    """Whether ambient occlusion is switched on.

    One reader for one key. Every representation that bakes occlusion asks this
    rather than reaching into the config itself: the three that did not were
    applying occlusion whatever the setting said, and the one that did read it
    read it backwards, so the switch did the opposite of what it promised.

    Returns
    -------
    bool
        The ``occlusion.enabled`` flag, defaulting to ``True``.
    """
    return bool((_DISPLAY_CONFIG.get("occlusion") or {}).get("enabled", True))

def occlusion_wanted(draft: bool) -> bool:
    """Whether to bake occlusion into *this* rebuild.

    The second half of the switch, and the reason it is a function rather than
    a flag test at four call sites: baking ambient occlusion and cast shadows
    costs more than the rest of a cartoon rebuild put together (6.5 ms of a
    46 ms frame on a 464-frame trajectory), and during playback it buys a
    picture that is replaced before anyone can see it. So a *draft* rebuild --
    one of a run arriving faster than the eye -- skips it, and the settle timer
    bakes the good version the moment the frames stop.

    ``occlusion.during_playback`` overrides that for the case the trade does
    not fit: a recorded fly-through, a machine fast enough not to care, or
    simply wanting the shading in motion. Off by default, because the default
    has to be the one that keeps playback smooth.

    Parameters
    ----------
    draft : bool
        Whether this rebuild is one of a fast run (``Viewer._draft_quality``).

    Returns
    -------
    bool
        ``True`` when occlusion should be computed now.
    """
    if not _occlusion_enabled():
        return False
    if not draft:
        return True
    return bool(
        (_DISPLAY_CONFIG.get("occlusion") or {}).get("during_playback", False)
    )

def _expand_occlusion(
    values: np.ndarray, sample: np.ndarray, n: int
) -> np.ndarray:
    """Spread a per-sampled-vertex occlusion field back over every vertex.

    ``values`` holds the occlusion of the ``sample`` vertices of a larger mesh.
    Its index ``j`` corresponds to mesh vertex ``sample[j]``. The full ``n``-long
    array is reconstructed by linear interpolation over the sampled indices: a
    vertex between two samples gets the value on the straight line joining them.
    The occlusion field is smooth over a surface and the sampling is regular, so
    the interpolation error stays far below the occlusion contrast itself.
    """
    values = np.asarray(values, dtype=float)
    return np.interp(np.arange(n), sample.astype(float), values)
