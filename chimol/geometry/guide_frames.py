"""Per-residue coordinate frames for ribbon and cartoon representations.

To extrude continuous 3D ribbon or cartoon geometry along a macromolecular
backbone (e.g. CA or C4' trace), each guide residue requires an orthonormal
local reference frame consisting of:
- A position on the guide curve.
- A tangent vector indicating the forward direction of the backbone curve.
- An orientation (up) vector normal to the tangent, defining the ribbon face
  (e.g., peptide plane normal or secondary-structure directed vector).
- Segment vectors and lengths between consecutive residues.

This module provides the discrete vector-algebra conditioning pipeline:
1. Difference vectors, step lengths, and unit segment directions between
   consecutive residues, handling chain breaks and degenerate distances
   (:func:`differences_and_normals`).
2. Tangent vector estimation at each residue from adjacent segment directions
   (:func:`tangents_from_normals`).
3. Orientation refinement enforcing tangent orthogonality, preventing spurious
   180-degree ribbon face flipping while preserving helical radial directions,
   and smoothing high-frequency kinks (:func:`refine_normals`).
4. Beta-strand tip re-alignment, pulling strand boundary tangents along the
   strand axis to keep arrowheads aligned with sheet bodies rather than drifting
   into flexible loops (:func:`refine_sheet_tips`).
5. Assembly of the final guide frame dataclass (:func:`build_guide_frames`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "GuideFrames",
    "build_guide_frames",
    "differences_and_normals",
    "tangents_from_normals",
    "refine_normals",
    "refine_sheet_tips",
]

# Tolerance below which consecutive guide positions are treated as coincident
_DEGENERATE_STEP_TOLERANCE = 1e-4

# Agreement threshold below which opposing neighbour alignments trigger kink softening
_KINK_AGREEMENT_THRESHOLD = -0.10


@dataclass
class GuideFrames:
    """Per-residue reference frames along a cartoon or ribbon path.

    Attributes
    ----------
    positions : numpy.ndarray
        ``(n, 3)`` guide coordinates.
    normals : numpy.ndarray
        ``(n, 3)`` unit segment directions from residue ``i`` to ``i+1``;
        the final row is zero.
    tangents : numpy.ndarray
        ``(n, 3)`` unit tangent vectors at each residue.
    orientations : numpy.ndarray
        ``(n, 3)`` unit up-vectors orthogonal to the tangent at each residue.
    lengths : numpy.ndarray
        ``(n,)`` distances from residue ``i`` to ``i+1``; the final entry is zero.
    """

    positions: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    orientations: np.ndarray
    lengths: np.ndarray


def _normalize_rows(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return row-wise unit vectors, leaving zero/degenerate rows untouched."""
    out = np.array(vectors, dtype=float)
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    np.divide(out, norms, out=out, where=(norms > eps))
    return out


def _project_perpendicular(vectors: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Project vectors onto the hyperplane orthogonal to unit axis vectors.

    Computes ``v - (v . axis) * axis``.
    """
    proj = np.einsum("ij,ij->i", vectors, axis)
    return vectors - proj[:, None] * axis


def differences_and_normals(
    positions: np.ndarray, segments: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate inter-residue difference vectors, unit directions, and distances.

    For consecutive residues within the same segment, computes the displacement
    vector and Euclidean distance. Steps spanning segment boundaries (chain breaks)
    are zeroed. If consecutive coordinates in a segment are degenerate (distance
    below threshold), the direction of the preceding step in the same segment is
    propagated forward to preserve orientation continuity.

    Parameters
    ----------
    positions : numpy.ndarray
        ``(n, 3)`` guide coordinates.
    segments : numpy.ndarray
        ``(n,)`` integer or identifier array marking contiguous segments.

    Returns
    -------
    tuple of numpy.ndarray
        ``(differences, normals, lengths)`` where differences and normals are
        ``(n, 3)`` and lengths is ``(n,)``. The terminal index ``n - 1`` has
        zero displacement, normal, and length.
    """
    pts = np.asarray(positions, dtype=float)
    n = pts.shape[0]
    differences = np.zeros((n, 3), dtype=float)
    normals = np.zeros((n, 3), dtype=float)
    lengths = np.zeros(n, dtype=float)

    if n < 2:
        return differences, normals, lengths

    seg = np.asarray(segments)
    same_segment = seg[:-1] == seg[1:]
    disp = pts[1:] - pts[:-1]

    differences[:-1][same_segment] = disp[same_segment]
    dists = np.linalg.norm(disp, axis=1)
    lengths[:-1][same_segment] = dists[same_segment]

    # Assign unit normals and forward-propagate across degenerate steps. The
    # division is per row and done at once; only the (rare) degenerate steps
    # are walked, in order, since each copies the one before it.
    good = same_segment & (lengths[:-1] > _DEGENERATE_STEP_TOLERANCE)
    normals[:-1][good] = differences[:-1][good] / lengths[:-1][good][:, None]
    for i in np.nonzero(same_segment & ~good)[0].tolist():
        if i > 0 and same_segment[i - 1]:
            normals[i] = normals[i - 1]

    return differences, normals, lengths


def tangents_from_normals(
    normals: np.ndarray, segments: np.ndarray
) -> np.ndarray:
    """Compute unit tangent vectors at each residue from segment directions.

    Within a continuous chain segment, the tangent at residue ``i`` is the
    normalised sum of the incoming direction (from ``i - 1`` to ``i``) and the
    outgoing direction (from ``i`` to ``i + 1``). At segment boundaries
    (termini or breaks), the tangent takes the single available segment direction.

    Parameters
    ----------
    normals : numpy.ndarray
        ``(n, 3)`` segment directions from :func:`differences_and_normals`.
    segments : numpy.ndarray
        ``(n,)`` segment identifiers.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` unit tangent vectors.
    """
    n = normals.shape[0]
    tangents = np.zeros((n, 3), dtype=float)
    if n == 0:
        return tangents

    seg = np.asarray(segments)
    if n == 1:
        return tangents

    # Endpoints of the overall array
    tangents[0] = normals[0]
    tangents[-1] = normals[-2]

    if n > 2:
        has_prev = seg[1:-1] == seg[:-2]
        has_next = seg[1:-1] == seg[2:]

        incoming = normals[:-2]
        outgoing = normals[1:-1]

        interior_tangents = np.zeros((n - 2, 3), dtype=float)
        both = has_prev & has_next
        interior_tangents[both] = incoming[both] + outgoing[both]
        prev_only = has_prev & (~has_next)
        interior_tangents[prev_only] = incoming[prev_only]
        next_only = (~has_prev) & has_next
        interior_tangents[next_only] = outgoing[next_only]

        tangents[1:-1] = interior_tangents

    return _normalize_rows(tangents)


def refine_sheet_tips(
    tangents: np.ndarray,
    is_sheet: np.ndarray,
    segments: np.ndarray,
    weight: float = 10.0,
) -> np.ndarray:
    """Re-align tangent vectors at beta-strand boundaries along the strand axis.

    At the transition between a beta-strand and an unstructured loop, the
    tangent vector can be pulled significantly away from the strand's axis by
    the loop's path. To keep the cartoon arrowhead pointed straight along the
    sheet, the boundary tangent is biased towards its strand neighbour and
    renormalised.

    Parameters
    ----------
    tangents : numpy.ndarray
        ``(n, 3)`` initial tangent vectors.
    is_sheet : numpy.ndarray
        ``(n,)`` boolean mask indicating sheet/strand residues.
    segments : numpy.ndarray
        ``(n,)`` segment identifiers.
    weight : float, optional
        Weight for pulling the tip tangent towards the adjacent strand tangent.
        Defaults to 10.0. If 0.0, tangents are returned unchanged.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` adjusted unit tangents.
    """
    n = tangents.shape[0]
    out = np.array(tangents, dtype=float)
    if n < 3 or weight == 0.0 or not np.any(is_sheet):
        return out

    sheet = np.asarray(is_sheet, dtype=bool)
    seg = np.asarray(segments)

    for i in range(1, n - 1):
        if not sheet[i]:
            continue
        if seg[i] != seg[i - 1] or seg[i] != seg[i + 1]:
            continue

        strand_start = sheet[i + 1] and not sheet[i - 1]
        strand_end = sheet[i - 1] and not sheet[i + 1]

        if strand_start:
            out[i] = tangents[i] + weight * tangents[i + 1]
        elif strand_end:
            out[i] = tangents[i] + weight * tangents[i - 1]

    return _normalize_rows(out)


def _align_sweep(
    orientations: np.ndarray,
    candidates: np.ndarray,
    segment_directions: np.ndarray,
    interior_mask: np.ndarray,
) -> None:
    """Sequential forward sweep selecting candidates that align with preceding orientations.

    Parameters
    ----------
    orientations : numpy.ndarray
        ``(n, 3)`` array modified in place.
    candidates : numpy.ndarray
        ``(n, 2, 3)`` orientation options per residue.
    segment_directions : numpy.ndarray
        ``(n, 3)`` direction vectors between residues.
    interior_mask : numpy.ndarray
        ``(n,)`` bool indicating which residues are eligible for sweep alignment.
    """
    n = orientations.shape[0]
    if n < 3:
        return

    # Extract to python float lists for fast scalar operations in loop
    cur_orientations = orientations.tolist()
    cand_list = candidates.tolist()
    seg_list = segment_directions.tolist()
    active = interior_mask.tolist()

    for i in range(1, n - 1):
        if not active[i]:
            continue

        ax, ay, az = seg_list[i - 1]
        axis_len = math.sqrt(ax * ax + ay * ay + az * az)
        if axis_len < 1e-12:
            continue
        ax, ay, az = ax / axis_len, ay / axis_len, az / axis_len

        # Preceding orientation projected onto plane normal to axis
        px, py, pz = cur_orientations[i - 1]
        p_along = px * ax + py * ay + pz * az
        px, py, pz = px - p_along * ax, py - p_along * ay, pz - p_along * az
        p_norm = math.sqrt(px * px + py * py + pz * pz)
        if p_norm > 1e-12:
            px, py, pz = px / p_norm, py / p_norm, pz / p_norm

        best_score = -1e308
        chosen_vec = cand_list[i][0]

        for cand_vec in cand_list[i]:
            cx, cy, cz = cand_vec
            c_along = cx * ax + cy * ay + cz * az
            qx, qy, qz = cx - c_along * ax, cy - c_along * ay, cz - c_along * az
            q_norm = math.sqrt(qx * qx + qy * qy + qz * qz)
            if q_norm > 1e-12:
                qx, qy, qz = qx / q_norm, qy / q_norm, qz / q_norm

            score = qx * px + qy * py + qz * pz
            if score > best_score:
                best_score = score
                chosen_vec = cand_vec

        cur_orientations[i] = chosen_vec
        orientations[i, 0] = chosen_vec[0]
        orientations[i, 1] = chosen_vec[1]
        orientations[i, 2] = chosen_vec[2]


def _signs_with_resets(negative: np.ndarray, reset: np.ndarray) -> np.ndarray:
    """``s[i] = +1`` where *reset*, else ``s[i-1] * (-1 if negative[i] else +1)``.

    ``s[0]`` must be a reset. A running product of signs restarted at every
    reset, done as a parity count instead of a loop.
    """
    n = negative.shape[0]
    count = np.cumsum(negative & ~reset)
    last = np.maximum.accumulate(np.where(reset, np.arange(n, dtype=np.intp), 0))
    odd = (count - count[last]) & 1
    return np.where(odd == 1, -1.0, 1.0)


def _align_sweep_signed(
    orientations: np.ndarray,
    is_helix: np.ndarray,
    segment_directions: np.ndarray,
    interior_mask: np.ndarray,
) -> None:
    """:func:`_align_sweep` for candidates ``[v, -v]`` (``[v, v]`` in a helix), at once.

    The sweep looks sequential -- each residue is compared with its already
    chosen predecessor -- but with these candidates the choice is only a sign.
    Every step of the comparison is odd in each vector (projection,
    normalisation, dot product), so negating the predecessor negates the
    score exactly, bit for bit, and the second candidate scores exactly minus
    the first. Writing ``r[i]`` for the score of ``v[i]`` against the
    *unflipped* ``v[i-1]``, residue ``i`` flips iff ``s[i-1] * r[i] < 0``:
    ``s[i] = s[i-1] * sign(r[i])``, restarted at ``+1`` wherever the loop
    keeps ``v[i]`` regardless (not interior, a helix, a degenerate axis, or
    ``r[i]`` zero or NaN). The same float operations, in the same order, as
    the loop; it is a running product, computed with :func:`_signs_with_resets`.
    PRD-128, cartoon build speed: the loop was a tenth of the cartoon build.
    """
    n = orientations.shape[0]
    if n < 3:
        return
    i = np.arange(1, n - 1, dtype=np.intp)
    d = np.asarray(segment_directions, dtype=float)[i - 1]
    ax, ay, az = d[:, 0], d[:, 1], d[:, 2]
    axis_len = np.sqrt(ax * ax + ay * ay + az * az)
    with np.errstate(divide="ignore", invalid="ignore"):
        ax, ay, az = ax / axis_len, ay / axis_len, az / axis_len

        def project(rows):
            px, py, pz = rows[:, 0], rows[:, 1], rows[:, 2]
            along = px * ax + py * ay + pz * az
            px, py, pz = px - along * ax, py - along * ay, pz - along * az
            norm = np.sqrt(px * px + py * py + pz * pz)
            unit = norm > 1e-12
            return (np.where(unit, px / norm, px), np.where(unit, py / norm, py),
                    np.where(unit, pz / norm, pz))

        px, py, pz = project(orientations[i - 1])
        qx, qy, qz = project(orientations[i])
        score = qx * px + qy * py + qz * pz
    eligible = (np.asarray(interior_mask, dtype=bool)[i]
                & ~np.asarray(is_helix, dtype=bool)[i]
                & ~(axis_len < 1e-12) & ((score < 0.0) | (score > 0.0)))
    negative = np.zeros(n, dtype=bool)
    reset = np.ones(n, dtype=bool)
    negative[i] = score < 0.0
    reset[i] = ~eligible
    sign = _signs_with_resets(negative, reset)
    flip = sign < 0.0
    orientations[flip] = -orientations[flip]


def refine_normals(
    orientations: np.ndarray,
    tangents: np.ndarray,
    normals: np.ndarray,
    segments: np.ndarray,
    is_helix: np.ndarray,
) -> np.ndarray:
    """Refine ribbon up-vectors for face consistency, orthogonality, and smoothness.

    Extruding a 2D ribbon profile requires an orientation (up) vector at each
    guide point. To avoid artificial twisting and artifacts:
    1. Orientations are projected orthogonal to the tangent vector.
    2. To eliminate 180-degree face flipping across consecutive residues in
       strands and loops, both the vector and its inverse are evaluated as
       candidates. In alpha-helices, where up-vectors define radial orientation
       away from the cylinder axis, inversion is prohibited.
    3. A forward sweep aligns each residue's orientation with its predecessor
       projected perpendicular to the intervening segment direction.
    4. Sharp kinks (where a residue's orientation opposes both neighbours) are
       softened by blending towards the smoothed neighbour average.

    Parameters
    ----------
    orientations : numpy.ndarray
        ``(n, 3)`` initial orientation / up-vectors.
    tangents : numpy.ndarray
        ``(n, 3)`` tangent vectors at each residue.
    normals : numpy.ndarray
        ``(n, 3)`` segment directions.
    segments : numpy.ndarray
        ``(n,)`` segment identifiers.
    is_helix : numpy.ndarray
        ``(n,)`` boolean mask marking alpha-helical residues.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` refined unit orientation vectors.
    """
    n = orientations.shape[0]
    out = _normalize_rows(orientations)
    if n < 3:
        return out

    seg = np.asarray(segments)
    interior = np.zeros(n, dtype=bool)
    interior[1:-1] = (seg[1:-1] == seg[:-2]) & (seg[1:-1] == seg[2:])
    if not np.any(interior):
        return out

    # 1. Project interior orientations onto the plane perpendicular to the tangent
    tangents_norm = _normalize_rows(tangents)
    out[interior] = _normalize_rows(
        _project_perpendicular(out[interior], tangents_norm[interior])
    )

    # 2. Form candidate pairs: [v, -v] for non-helical residues, [v, v] for helical
    helix = np.asarray(is_helix, dtype=bool)
    candidates = np.empty((n, 2, 3), dtype=float)
    candidates[:, 0] = out
    candidates[:, 1] = np.where(helix[:, None], out, -out)

    # 3. Forward sweep aligning candidates with the preceding orientation
    #    (the candidates are `v` and `-v`, so the sweep is a running sign:
    #    `_align_sweep_signed` is `_align_sweep` for exactly that case)
    _align_sweep_signed(out, helix, normals, interior)

    # 4. Kink softening where an orientation opposes both adjacent neighbours
    middle_idx = np.nonzero(interior)[0]
    if middle_idx.size > 0:
        dot_next = np.einsum("ij,ij->i", out[middle_idx], out[middle_idx + 1])
        dot_prev = np.einsum("ij,ij->i", out[middle_idx], out[middle_idx - 1])
        agreement = dot_next * dot_prev

        kink_mask = agreement < _KINK_AGREEMENT_THRESHOLD
        if np.any(kink_mask):
            rows = middle_idx[kink_mask]
            agr = agreement[kink_mask]
            cur = out[rows]

            # Target direction from neighbours with slight self-bias to avoid cancellation
            target = out[rows + 1] + out[rows - 1] + 0.001 * cur
            target = _normalize_rows(_project_perpendicular(target, tangents_norm[rows]))

            facing = np.einsum("ij,ij->i", cur, target)
            blended = _normalize_rows(np.where(facing[:, None] < 0.0, cur - target, cur + target))

            weight = np.minimum(2.0 * (_KINK_AGREEMENT_THRESHOLD - agr), 1.0)[:, None]
            out[rows] = _normalize_rows((1.0 - weight) * cur + weight * blended)

    return out


def build_guide_frames(
    positions: np.ndarray,
    orientations: np.ndarray,
    *,
    segments: np.ndarray | None = None,
    is_helix: np.ndarray | None = None,
    is_sheet: np.ndarray | None = None,
    refine_normals_enabled: bool = True,
    refine_tips: float = 10.0,
) -> GuideFrames:
    """Construct per-residue guide frames with orientation and tip refinement.

    Parameters
    ----------
    positions : numpy.ndarray
        ``(n, 3)`` guide coordinates along the macromolecular chain.
    orientations : numpy.ndarray
        ``(n, 3)`` initial up-vectors.
    segments : numpy.ndarray, optional
        ``(n,)`` segment identifiers. Defaults to a single contiguous chain.
    is_helix : numpy.ndarray, optional
        ``(n,)`` boolean mask for helical residues. Defaults to all False.
    is_sheet : numpy.ndarray, optional
        ``(n,)`` boolean mask for sheet residues. Defaults to all False.
    refine_normals_enabled : bool, optional
        Whether to condition orientation vectors for tangent orthogonality,
        face consistency, and smoothness. Defaults to True.
    refine_tips : float, optional
        Weight for aligning beta-strand tip tangents along the strand body.
        Defaults to 10.0. Pass 0.0 to disable.

    Returns
    -------
    GuideFrames
        Computed positions, segment normals, tangents, orientations, and lengths.
    """
    pts = np.asarray(positions, dtype=float)
    n = pts.shape[0]
    ups = _normalize_rows(np.asarray(orientations, dtype=float))

    seg = (
        np.zeros(n, dtype=int)
        if segments is None
        else np.asarray(segments).reshape(-1)
    )
    helix = (
        np.zeros(n, dtype=bool)
        if is_helix is None
        else np.asarray(is_helix, dtype=bool)
    )
    sheet = (
        np.zeros(n, dtype=bool)
        if is_sheet is None
        else np.asarray(is_sheet, dtype=bool)
    )

    _, normals, lengths = differences_and_normals(pts, seg)
    tangents = tangents_from_normals(normals, seg)

    if refine_normals_enabled:
        ups = refine_normals(ups, tangents, normals, seg, helix)

    if refine_tips:
        tangents = refine_sheet_tips(tangents, sheet, seg, weight=refine_tips)

    return GuideFrames(
        positions=pts,
        normals=normals,
        tangents=tangents,
        orientations=ups,
        lengths=lengths,
    )
