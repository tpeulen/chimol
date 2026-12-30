"""PRD-128 round 6, item 3: the cartoon's per-segment stage, vectorised bit for bit.

Each fast path is checked against the loop it replaced, kept here as the
definition, on random inputs that exercise its edge cases (helices, zero and
NaN scores, degenerate steps, runs too short to move). Equality is exact.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from chimol.geometry import cartoon as cg
from chimol.geometry import guide_frames as gf


def _reference_align_sweep(orientations, candidates, segment_directions, interior_mask):
    """The sequential sweep as it was (``guide_frames._align_sweep``)."""
    gf._align_sweep(orientations, candidates, segment_directions, interior_mask)


def _random_unit(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


@pytest.mark.parametrize("seed", range(30))
def test_signed_sweep_is_the_candidate_sweep(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 120))
    out = _random_unit(rng, n)
    if seed % 3 == 0:
        out[rng.integers(0, n, 3)] = 0.0                    # degenerate rows
    helix = rng.random(n) < 0.3
    directions = rng.normal(size=(n, 3))
    if seed % 4 == 0:
        directions[rng.integers(0, n, 3)] = 0.0             # degenerate axes
    interior = np.zeros(n, dtype=bool)
    interior[1:-1] = rng.random(n - 2) < 0.9
    candidates = np.empty((n, 2, 3))
    candidates[:, 0] = out
    candidates[:, 1] = np.where(helix[:, None], out, -out)
    want = out.copy()
    _reference_align_sweep(want, candidates, directions, interior)
    got = out.copy()
    gf._align_sweep_signed(got, helix, directions, interior)
    assert np.array_equal(got, want)


def _reference_flip(vo, is_helix):
    rows = vo.tolist()
    helix = is_helix.tolist()
    for i in range(1, len(rows)):
        previous, current = rows[i - 1], rows[i]
        d = (previous[0] * current[0] + previous[1] * current[1]
             + previous[2] * current[2])
        threshold = -cg._ANTIPARALLEL_DOT if (helix[i] or helix[i - 1]) else 0.0
        if d < threshold:
            rows[i] = [-current[0], -current[1], -current[2]]
    vo[:] = rows


@pytest.mark.parametrize("seed", range(30))
def test_orientation_sign_sweep_is_the_loop(seed):
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(2, 150))
    vo = _random_unit(rng, n)
    # runs of near-(anti)parallel neighbours, where the helix threshold bites
    for i in range(1, n):
        if rng.random() < 0.5:
            vo[i] = np.sign(rng.normal()) * vo[i - 1] + 0.3 * rng.normal(size=3)
    if seed % 5 == 0:
        vo[rng.integers(0, n, 2)] = 0.0                     # zero dot products
    helix = rng.random(n) < 0.4
    want = vo.copy()
    _reference_flip(want, helix)
    got = vo.copy()
    cg.flip_signs_with_threshold(got, helix)
    assert np.array_equal(got, want)


def _reference_normals(positions, segments):
    pts = np.asarray(positions, dtype=float)
    n = pts.shape[0]
    differences = np.zeros((n, 3))
    normals = np.zeros((n, 3))
    lengths = np.zeros(n)
    seg = np.asarray(segments)
    same = seg[:-1] == seg[1:]
    disp = pts[1:] - pts[:-1]
    differences[:-1][same] = disp[same]
    lengths[:-1][same] = np.linalg.norm(disp, axis=1)[same]
    for i in range(n - 1):
        if not same[i]:
            continue
        if lengths[i] > gf._DEGENERATE_STEP_TOLERANCE:
            normals[i] = differences[i] / lengths[i]
        elif i > 0 and same[i - 1]:
            normals[i] = normals[i - 1]
    return differences, normals, lengths


@pytest.mark.parametrize("seed", range(20))
def test_differences_and_normals_are_the_loop(seed):
    rng = np.random.default_rng(200 + seed)
    n = int(rng.integers(2, 200))
    pts = np.cumsum(rng.normal(size=(n, 3)) * 3.8, axis=0)
    repeat = rng.random(n) < 0.1                            # degenerate steps
    pts[1:][repeat[1:]] = pts[:-1][repeat[1:]]
    segments = np.cumsum(rng.random(n) < 0.05)
    for a, b in zip(gf.differences_and_normals(pts, segments), _reference_normals(pts, segments)):
        assert np.array_equal(a, b)


def _reference_flatten(ca, is_sheet, cycles, ups):
    out = np.array(ca, dtype=float, copy=True)
    out_ups = np.array(ups, dtype=float, copy=True)
    for start, stop in cg._contiguous_runs(np.asarray(is_sheet, dtype=bool)):
        lo, hi = start + 1, stop - 1
        if hi - lo < 1:
            continue
        for _ in range(cycles):
            out[lo:hi] = (out[lo - 1:hi - 1] + out[lo:hi] + out[lo + 1:hi + 1]) / 3.0
            out_ups[lo:hi] = (out_ups[lo - 1:hi - 1] + out_ups[lo:hi] + out_ups[lo + 1:hi + 1]) / 3.0
            tangent = cg._unit(out[lo + 1:hi + 1] - out[lo - 1:hi - 1])
            along = np.einsum("ij,ij->i", out_ups[lo:hi], tangent)
            out_ups[lo:hi] = cg._unit(out_ups[lo:hi] - along[:, None] * tangent)
    return out, out_ups


@pytest.mark.parametrize("seed", range(20))
def test_flat_sheets_are_the_per_run_loop(seed):
    rng = np.random.default_rng(300 + seed)
    n = int(rng.integers(3, 200))
    ca = np.cumsum(rng.normal(size=(n, 3)) * 3.8, axis=0)
    ups = _random_unit(rng, n)
    sheet = np.repeat(rng.random(n // 3 + 1) < 0.5, 3)[:n] ^ (rng.random(n) < 0.1)
    got = cg._flatten_sheet_path(ca, sheet, cycles=4, ups=ups)
    want = _reference_flatten(ca, sheet, 4, ups)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])


def _reference_cylinder_radii(ca, is_helix, radial, has_radial):
    n = ca.shape[0]
    radii = np.zeros(n)
    for run_lo, run_hi in cg._contiguous_runs(is_helix):
        idx = np.arange(run_lo, run_hi)
        valid = idx[has_radial[idx]]
        if valid.size < 2:
            continue
        axis_u, _ = cg._helix_twist(radial, valid)
        if axis_u is None:
            continue
        rows = idx[(idx - 1 >= run_lo) & (idx + 1 < run_hi)]
        if rows.size:
            before = ca[rows - 1] - ca[rows]
            after = ca[rows + 1] - ca[rows]
            first = before - (before @ axis_u)[:, None] * axis_u
            third = after - (after @ axis_u)[:, None] * axis_u
            side_a = np.sqrt(np.einsum("ij,ij->i", first, first))
            side_b = np.sqrt(np.einsum("ij,ij->i", third, third))
            span = third - first
            side_c = np.sqrt(np.einsum("ij,ij->i", span, span))
            crossed = cg._batch_cross(-first, span)
            area = 0.5 * np.sqrt(np.einsum("ij,ij->i", crossed, crossed))
            usable = area > 1e-9
            if np.any(usable):
                radii[rows[usable]] = (side_a[usable] * side_b[usable] * side_c[usable]
                                       / (4.0 * area[usable]))
        measured = idx[radii[idx] > 0.0]
        if measured.size == 0:
            continue
        for i in idx:
            if radii[i] <= 0.0:
                radii[i] = radii[int(measured[np.argmin(np.abs(measured - i))])]
    return radii


def _helix_trace(rng, n):
    """Alternating ideal-ish helices and loops, with noise."""
    t = np.arange(n) * math.radians(100.0)
    ca = np.column_stack([2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * np.arange(n)])
    ca += rng.normal(size=ca.shape) * 0.2
    helix = np.repeat(rng.random(n // 6 + 1) < 0.6, 6)[:n]
    return ca, helix


@pytest.mark.parametrize("seed", range(20))
def test_helix_cylinder_radii_are_the_per_run_loop(seed):
    rng = np.random.default_rng(400 + seed)
    ca, helix = _helix_trace(rng, int(rng.integers(3, 160)))
    radial, has = cg._helix_radials_compute(ca, helix)
    got = cg._helix_cylinder_radii(ca, helix, radial, has)
    want = _reference_cylinder_radii(ca, helix, radial, has)
    # einsum adds up in the width of the processor's vectors, and the two have rows of other
    # lengths: the last bits differ on some processors
    np.testing.assert_array_max_ulp(got, want, maxulp=8)


def test_profiles_are_shared_and_read_only():
    a = cg._cached_profile("circle", 8, 0.2)
    b = cg._cached_profile("circle", 8, 0.2)
    assert a[0] is b[0]
    with pytest.raises(ValueError):
        a[0][0, 0] = 1.0
    want = cg._make_circle_shape(8, 0.2)
    assert np.array_equal(a[0], want[0]) and np.array_equal(a[1], want[1])
