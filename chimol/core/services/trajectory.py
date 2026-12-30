"""Trajectory playback helpers: rigid transforms, frame smoothing and blending, per-frame appearance.

Moved out of the viewer module: they are functions of arrays and a state, not
of the viewer, and the trajectory service will grow around them.
"""
from __future__ import annotations

import copy

import numpy as np

from ..model.object_state import _MolViewObjectState
from ..settings.config import _DISPLAY_CONFIG


def _copy_array(value):
    if value is None:
        return None
    try:
        return np.array(value, copy=True)
    except Exception:
        try:
            return copy.deepcopy(value)
        except Exception:
            return value

def _coerce_covariance_array(value):
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        return None
    if arr.ndim == 3 and arr.shape[1:] == (3, 3):
        return arr
    if arr.ndim == 2 and arr.shape[1] == 9:
        return arr.reshape(-1, 3, 3)
    if arr.ndim == 2 and arr.shape[1] == 6:
        out = np.zeros((arr.shape[0], 3, 3), dtype=float)
        out[:, 0, 0] = arr[:, 0]
        out[:, 1, 1] = arr[:, 1]
        out[:, 2, 2] = arr[:, 2]
        out[:, 0, 1] = out[:, 1, 0] = arr[:, 3]
        out[:, 0, 2] = out[:, 2, 0] = arr[:, 4]
        out[:, 1, 2] = out[:, 2, 1] = arr[:, 5]
        return out
    return None

def _coerce_rotation_translation(rotation, translation):
    rot = np.asarray(rotation, dtype=float)
    if rot.shape != (3, 3):
        raise ValueError("Rotation matrix must have shape (3, 3)")
    trans = np.asarray(translation, dtype=float).reshape(3)
    return rot, trans

def _apply_rigid_transform(data, rotation, translation):
    if data is None:
        return None

    arr = np.asarray(data)
    # A structured atom array keeps its coordinates in an `xyz` field, so
    # transform that. Skipping it -- as this used to -- left the atom array
    # holding pre-transform coordinates while the render arrays moved, and the
    # two are read by different commands: `rms` reported 69 A of displacement
    # over render coordinates while `align` read the atom array, saw nothing to
    # do, and announced an RMSD of 0.000.
    if getattr(arr.dtype, "fields", None):
        if "xyz" not in (arr.dtype.names or ()):
            return data
        moved = arr.copy()
        xyz = np.asarray(moved["xyz"], dtype=float)
        moved["xyz"] = (xyz @ rotation.T) + translation
        return moved

    arr = arr.astype(float, copy=False)

    if arr.ndim == 2 and arr.shape[1] == 3:
        return (arr @ rotation.T) + translation

    if arr.ndim >= 3 and arr.shape[-1] == 3:
        flat = arr.reshape(-1, 3)
        flat = (flat @ rotation.T) + translation
        return flat.reshape(arr.shape)

    if arr.ndim == 1 and arr.shape[0] == 3:
        return (arr @ rotation.T) + translation

    return arr

def _smooth_frame(
    frames: np.ndarray,
    index: int,
    frame: np.ndarray,
    window: int,
    cell=None,
) -> np.ndarray:
    """Average *frame* over the smoothing window centred on *index*.

    Parameters
    ----------
    frames : numpy.ndarray
        ``(T, N, 3)`` trajectory.
    index : int
        The frame being shown.
    frame : numpy.ndarray
        The coordinates that would be shown without smoothing.
    window : int
        Width in frames; 0 or 1 means no smoothing.

    Returns
    -------
    numpy.ndarray
        Averaged coordinates, or ``frame`` unchanged when the window would not
        cover more than one frame.
    """
    window = int(window or 0)
    if window <= 1:
        return frame
    n_frames = int(frames.shape[0])
    if n_frames < 2:
        return frame
    half = window // 2
    # Clipped at the ends rather than wrapped: a trajectory's last frame is not
    # next to its first, and averaging across that seam invents motion that
    # never happened.
    # Clamped, not shrunk. Taking `frames[max(0, i-half) : min(n, i+half+1)]`
    # narrows the window near either end of a trajectory, so the smoothing
    # quietly weakens exactly where it is applied least evenly -- the first and
    # last frames come out noticeably jitterier than the middle, which reads as
    # the setting not working at the ends. Repeating the end frame instead keeps
    # the window the width it was asked for. VMD clamps for the same reason.
    #
    # Clipped rather than wrapped: a trajectory's last frame is not next to its
    # first, and averaging across that seam invents motion that never happened.
    picks = np.clip(np.arange(index - half, index + half + 1), 0, n_frames - 1)
    if picks.size < 2:
        return frame

    block = np.asarray(frames, dtype=float)[picks]
    lo, index_in_block = 0, int(np.argmin(np.abs(picks - index)))
    # Minimum-imaged against the frame being shown, where there is a box. An
    # atom that crosses the wall reappears a whole cell away, and a plain mean
    # of "one side, one side, the other side" puts it in the *middle of the
    # box* -- a single frame in which part of the molecule explodes across the
    # cell. VMD images its averaging the same way and for the same reason.
    block = _minimum_image(block, index_in_block, cell)
    weights = _window_weights(picks.size, index_in_block)
    if weights is None:
        return block.mean(axis=0)
    return np.tensordot(weights, block, axes=(0, 0))

def _publish_frame_cell(state, index: int) -> None:
    """Expose this frame's periodic box as the object's unit cell.

    The viewer already draws a wireframe box -- ``cell on`` -- from
    ``state.symmetry["cell"]``, built for crystallographic CRYST1 records. A
    trajectory's periodic box is the same six numbers, so publishing it there
    means ``cell`` shows the simulation cell with no second implementation and
    no second command to learn.

    Updated **per frame** rather than once, because an NPT box breathes: drawing
    the first frame's box around frame four hundred is a wrong picture that
    looks like a right one.

    A crystallographic cell already on the object is left alone. If a file
    carried both, the CRYST1 record is the deliberate statement and the
    trajectory box is incidental.
    """
    cell = getattr(state, "cell", None)
    if cell is None:
        return
    try:
        lengths, angles = cell
        lengths = np.asarray(lengths, dtype=float).reshape(-1, 3)
        angles = np.asarray(angles, dtype=float).reshape(-1, 3)
    except Exception:  # noqa: BLE001
        return
    if lengths.shape[0] == 0:
        return

    symmetry = dict(getattr(state, "symmetry", None) or {})
    if symmetry.get("cell") is not None and not symmetry.get("_from_trajectory"):
        return
    row = min(max(int(index), 0), lengths.shape[0] - 1)
    box = lengths[row]
    if np.any(box <= 0.0):
        return
    angle = angles[row] if angles.shape[0] > row else np.full(3, 90.0)
    try:
        from ...analysis.symmetry import UnitCell  # noqa: PLC0415

        symmetry["cell"] = UnitCell(
            float(box[0]), float(box[1]), float(box[2]),
            float(angle[0]), float(angle[1]), float(angle[2]),
        )
    except Exception:  # noqa: BLE001 - a box is not worth a failed frame
        return
    symmetry["_from_trajectory"] = True
    state.symmetry = symmetry

def _minimum_image(block: np.ndarray, centre: int, cell) -> np.ndarray:
    """Shift each frame's atoms to the image nearest the reference frame.

    Parameters
    ----------
    block : numpy.ndarray
        ``(w, n, 3)`` frames in the averaging window.
    centre : int
        Index within *block* of the frame being shown -- the reference every
        other frame is imaged against.
    cell : tuple or None
        ``(lengths, angles)`` per frame. ``None``, a missing box, or a
        non-orthogonal one returns *block* unchanged.

    Returns
    -------
    numpy.ndarray

    Notes
    -----
    Triclinic as well as orthorhombic: the shift is taken in **fractional**
    coordinates, so a sheared cell images as correctly as a rectangular one.
    The orthorhombic case is not special-cased -- for a 90-degree cell the
    matrix is diagonal and the general path reduces to dividing by the box
    lengths, which is what it used to do explicitly.
    """
    if cell is None or block.ndim != 3 or block.shape[0] < 2:
        return block
    try:
        lengths, angles = cell
        lengths = np.asarray(lengths, dtype=float)
        angles = np.asarray(angles, dtype=float)
    except Exception:  # noqa: BLE001 - anything unreadable is "no box"
        return block
    if lengths.ndim != 2 or lengths.shape[1] != 3 or not np.all(np.isfinite(lengths)):
        return block
    # One box for the whole window: the reference frame's. A window is a few
    # frames and a fluctuating box changes by fractions of a percent over it.
    box = lengths[min(max(centre, 0), lengths.shape[0] - 1)]
    if np.any(box <= 0.0):
        return block

    if angles.size:
        box_angles = angles[min(max(centre, 0), angles.shape[0] - 1)]
    else:
        box_angles = np.full(3, 90.0)
    matrix = _cell_matrix(box, box_angles)
    if matrix is None:
        return block
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return block

    reference = block[centre]
    delta = block - reference[None, :, :]
    # Into the cell's own frame, round to the nearest whole cell, and back.
    # Rounding in *fractional* coordinates is what makes this work for a
    # sheared box: a whole-cell step is an integer there whatever the angles,
    # while in Cartesian space it is a different vector along each axis.
    # `matrix` holds the cell vectors as *rows*, so a Cartesian vector is
    # ``r = s @ matrix`` and therefore ``s = r @ inverse``. Transposing either
    # of these images a sheared cell along the wrong axes -- and silently, since
    # for a 90-degree box the matrix is symmetric and the error disappears.
    fractional = delta @ inverse
    return block - (np.round(fractional) @ matrix)

def _cell_matrix(lengths: np.ndarray, angles: np.ndarray):
    """The 3x3 cell matrix for *lengths* and *angles*, or ``None``.

    Rows are the cell vectors ``a``, ``b``, ``c`` in the conventional setting:
    ``a`` along x, ``b`` in the xy plane, ``c`` completing it. This is the same
    construction crystallography uses to go from six numbers to three vectors.

    Returns
    -------
    numpy.ndarray or None
        ``None`` when the six numbers do not describe a cell with volume --
        which happens for a degenerate or malformed box, and must not raise
        from inside a paint pass.
    """
    try:
        a, b, c = (float(x) for x in lengths)
        alpha, beta, gamma = (np.radians(float(x)) for x in angles)
    except Exception:  # noqa: BLE001
        return None
    if not (a > 0 and b > 0 and c > 0):
        return None

    cos_a, cos_b, cos_g = np.cos(alpha), np.cos(beta), np.cos(gamma)
    sin_g = np.sin(gamma)
    if abs(sin_g) < 1e-9:
        return None
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    squared = c * c - cx * cx - cy * cy
    if squared <= 0.0:
        return None
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * cos_g, b * sin_g, 0.0],
            [cx, cy, float(np.sqrt(squared))],
        ],
        dtype=float,
    )

#: How the averaging window is shaped. ``box`` weights every frame in the window
#: equally; ``bartlett`` is a triangle peaking on the frame being shown.
WINDOW_SHAPES = ("bartlett", "box")

def _window_shape() -> str:
    """The configured averaging window shape."""
    section = _DISPLAY_CONFIG.get("movie")
    if isinstance(section, dict):
        name = str(section.get("average_window", "bartlett")).strip().lower()
        if name in WINDOW_SHAPES:
            return name
    return "bartlett"

def _window_weights(width: int, centre: int):
    """Normalised weights for an averaging window of *width*.

    Parameters
    ----------
    width : int
        Frames actually in the window; smaller than the nominal one near the
        ends of a trajectory, where it is clipped.
    centre : int
        Index *within the window* of the frame being shown. Not ``width // 2``:
        near the start or end of a trajectory the window is clipped on one side
        and the current frame sits off-centre, so a triangle built around the
        middle would weight the wrong frame highest.

    Returns
    -------
    numpy.ndarray or None
        Weights summing to one, or ``None`` for a flat mean -- which the caller
        computes directly, being faster than multiplying by a constant.

    Notes
    -----
    A **box** window weights the frame you asked for exactly as much as one
    seven frames away, so a wide window does not so much smooth the molecule as
    show a different one -- detail disappears and motion lags. A **Bartlett**
    (triangular) window peaks on the current frame and falls linearly to zero at
    the edges, so it suppresses jitter while the picture still follows the frame
    it is labelled with. That is why it is the default.
    """
    if width <= 1:
        return None
    if _window_shape() == "box":
        return None
    # Triangular, peaking on the frame being shown and reaching zero one step
    # beyond each end -- so no frame in the window has zero weight.
    offsets = np.abs(np.arange(width, dtype=float) - float(centre))
    reach = float(max(centre, width - 1 - centre)) + 1.0
    weights = 1.0 - offsets / reach
    total = float(weights.sum())
    if total <= 0.0:
        return None
    return weights / total

def _frame_blend(position, n_frames: int) -> tuple[int, float, int]:
    """Split a possibly fractional frame position into a pair and a weight.

    Returns ``(index, blend, next_index)`` where ``blend`` is 0 on a stored
    frame and the interpolation weight toward ``next_index`` otherwise. The last
    frame never blends past the end, and a non-numeric position falls back to
    the first frame rather than raising -- callers pass whatever a spinner or a
    script gave them.
    """
    if n_frames <= 0:
        return 0, 0.0, 0
    try:
        pos = float(position)
    except (TypeError, ValueError):
        return 0, 0.0, 0
    if not np.isfinite(pos):
        return 0, 0.0, 0
    pos = min(max(pos, 0.0), float(n_frames - 1))
    index = int(np.floor(pos))
    blend = float(pos - index)
    if index >= n_frames - 1:
        return n_frames - 1, 0.0, n_frames - 1
    if blend <= 1e-9:
        return index, 0.0, index
    return index, blend, index + 1

def _rgba(colors) -> np.ndarray:
    """An ``(n, 3)`` or ``(n, 4)`` colour array as ``(n, 4)``, opaque by default.

    Parameters
    ----------
    colors : array_like
        Per-row RGB or RGBA in ``0..1``.

    Returns
    -------
    numpy.ndarray
        ``(n, 4)``.
    """
    arr = np.asarray(colors, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return np.column_stack([arr, np.ones(arr.shape[0])])
    return arr

def _apply_frame_appearance(
    state: _MolViewObjectState, idx: int, blend: float, next_idx: int
) -> None:
    """Take this frame's radii and colours, when the file gives them per frame.

    A trajectory is usually only motion, and every path here assumed that. A
    simulation is not: its particles can grow, change what they are doing, or
    not exist yet, and a reader that plays only the coordinates shows a colony
    of full-grown cells sliding into place. Radius and colour are interpolated
    between stored frames exactly as the coordinates are, so a bead that appears
    grows into view rather than popping.

    Parameters
    ----------
    state : _MolViewObjectState
        The object being stepped; updated in place.
    idx : int
        The stored frame at or below the position shown.
    blend : float
        Weight toward ``next_idx``; ``0`` on a stored frame.
    next_idx : int
        The frame after ``idx``.
    """

    def _at(series):
        if series is None:
            return None
        arr = np.asarray(series)
        if arr.ndim < 2 or idx >= arr.shape[0]:
            return None
        if blend <= 0.0 or next_idx >= arr.shape[0]:
            return arr[idx]
        return (1.0 - blend) * arr[idx] + blend * arr[next_idx]

    radii = _at(state.frame_radii)
    if radii is not None:
        state.all_atom_radii = np.asarray(radii, dtype=float)
        # A bead with no size is one the file has not created yet. Saying that
        # with a mask rather than a zero radius matters because the renderers
        # substitute a default for a non-positive radius -- which would draw
        # every unborn cell at full size, all of them, from the first frame.
        state.absent_mask = np.asarray(radii, dtype=float) <= 0.0

    colors = _at(state.frame_colors)
    if colors is not None:
        state.colors_per_atom_override = _rgba(colors)

def _align_ups_to_previous(ups, previous):
    """Give the ribbon's up-vectors the same sign they had last frame.

    A cartoon's twist is carried by one vector per residue, and its **sign** is
    arbitrary: ``u`` and ``-u`` describe the same ribbon plane. Within a frame
    that arbitrariness is already resolved -- ``_flip_for_sign_continuity``
    makes each residue agree with the one before it along the chain -- but each
    frame resolves it *independently*, from whatever seed the first residue
    happens to give.

    So playing a trajectory flipped about **half the residues' up-vectors on
    every frame**: measured at 48 % on the hgbp1 demo. The ribbon's face
    inverted, which is the flicker, and it is why turning ``Avg`` up did not
    help. Averaging works -- with a fifteen-frame window the *actual* change in
    ribbon orientation between frames is 0.9 degrees -- but a smooth orientation
    that is negated half the time still flickers.

    Parameters
    ----------
    ups : numpy.ndarray or None
        ``(n, 3)`` up-vectors for this frame.
    previous : numpy.ndarray or None
        Last frame's, or ``None`` for the first frame.

    Returns
    -------
    numpy.ndarray or None
        *ups*, with any vector opposing its predecessor negated.
    """
    if ups is None or previous is None:
        return ups
    current = np.asarray(ups, dtype=float)
    before = np.asarray(previous, dtype=float)
    if current.shape != before.shape or current.ndim != 2:
        # A different residue count: the molecule changed, so there is no
        # correspondence to preserve.
        return ups
    opposed = np.einsum("ij,ij->i", current, before) < 0.0
    if opposed.any():
        current = current.copy()
        current[opposed] = -current[opposed]
    return current
