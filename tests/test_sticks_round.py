"""PRD-128 WP18: sticks with round joints and ends.

A stick half used to be a cylinder closed by flat discs with nothing drawn at
the atom, so every elbow showed a wedge-shaped notch (the neighbour's cut
ellipse) and every free end was a sawn-off disc. Each half now ends in a
hemisphere at its atom (``cap_style="round_start"``), so the halves meeting at
an atom overlap in one sphere of the stick's radius -- ChimeraX's stick
model. The coverage a render draws is compared with a float64 ray cast of the
capsules that model is: every bond is the set of points within the radius of
its segment.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 640, 480
R = 0.3
BOND = 1.5


def _rays(dist, fov):
    """Per-pixel ray origins and unit directions (view space), float64."""
    from chimol.render.wgpu_backend import orthographic, perspective

    ys, xs = np.mgrid[0:H, 0:W]
    ndc_x = ((xs + 0.5) / W * 2 - 1).ravel()
    ndc_y = (1 - (ys + 0.5) / H * 2).ravel()
    if fov < 0:
        P = perspective(abs(fov), W / H, 1.0, 200.0)
        d = np.stack([ndc_x / P[0, 0], ndc_y / P[1, 1], -np.ones_like(ndc_x)], 1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = np.zeros_like(d)
    else:
        P = orthographic(abs(fov), W / H, 1.0, 200.0, dist)
        o = np.stack([(ndc_x - P[0, 3]) / P[0, 0], (ndc_y - P[1, 3]) / P[1, 1],
                      np.zeros_like(ndc_x)], 1)
        d = np.tile([0.0, 0.0, -1.0], (len(ndc_x), 1))
    return o, d


def _capsule_cover(segments, dist, fov):
    """float64 coverage of the union of capsules ``(a, b)`` of radius R."""
    o, d = _rays(dist, fov)
    hit = np.zeros(o.shape[0], bool)
    for a, b in segments:
        a = np.asarray(a, float) - [0, 0, dist]
        b = np.asarray(b, float) - [0, 0, dist]
        w = a - o
        e = b - a
        ed = d @ e
        wd = (w * d).sum(1)
        A = e @ e - ed * ed
        B = w @ e - wd * ed
        C = (w * w).sum(1) - wd * wd
        s = np.clip(np.where(A > 1e-12, -B / np.where(A > 1e-12, A, 1.0), 0.0), 0.0, 1.0)
        hit |= A * s * s + 2 * B * s + C <= R * R
    return hit.reshape(H, W)


def _stick_halves(atoms, bonds, lonely=()):
    """The sticks builder's instances: each half from its atom to the midpoint,
    the first half at each atom (and every lonely atom) with a round start."""
    rows, caps, seen = [], [], set()
    for i, j in bonds:
        mid = 0.5 * (atoms[i] + atoms[j])
        for k in (i, j):
            rows.append((atoms[k], mid))
            caps.append(0 if k in seen else 1)
            seen.add(k)
    rows += [(atoms[k], atoms[k]) for k in lonely]
    caps += [1] * len(lonely)
    pts = np.array([p for pair in rows for p in pair], np.float32)
    return pts, np.array(caps)


def _render(halves, dist, fov, cap_style="round_start"):
    pts, caps = halves
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    cols = np.ones((len(pts), 4), np.float32)
    cols[:, :3] = (0.9, 0.85, 0.8)
    obj = scene.SceneObject("sticks", scene.Geometry(
        kind="cylinders", positions=pts, colors=cols,
        meta={"radius": R, "cap_style": cap_style, "gradient": True,
              **({"cap_rows": caps} if cap_style != "flat" else {})}))
    packed = pack.pack_scene(scene.Scene(objects=[obj], center=(0, 0, 0), radius=10.0))
    try:
        renderer = WgpuMeshRenderer(W, H)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -dist, 0, 0, 0, 1.0, 200.0, fov]
    img = renderer.render(packed, state, depth_cue={"enabled": False},
                          background=(0.0, 0.0, 0.0))
    return np.asarray(img)[:, :, :3].astype(int).max(-1) > 0


def _rotation_towards(v):
    """A rotation taking +z to the unit vector *v* (Rodrigues)."""
    v = np.asarray(v, float) / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    c = float(z @ v)
    axis = np.cross(z, v)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


#: Six view directions: the chain's own normal, along a bond, and oblique.
DIRECTIONS = [(0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 1, 1), (-1, 2, 0.5), (0.3, -1, 2)]


def _chain(angle_deg, direction):
    t = np.radians(angle_deg)
    atoms = np.array([[BOND, 0.0, 0.0], [0.0, 0.0, 0.0],
                      [BOND * np.cos(t), BOND * np.sin(t), 0.0]])
    atoms -= atoms.mean(axis=0)
    rot = _rotation_towards(direction)
    return atoms @ rot.T


@pytest.mark.parametrize("angle", [60.0, 90.0, 109.5, 150.0])
def test_a_bent_chain_has_no_notch(angle):
    """The render equals the union of the two capsules, from six directions."""
    dist, fov = 12.0, -45.0
    for direction in DIRECTIONS:
        atoms = _chain(angle, direction)
        drawn = _render(_stick_halves(atoms, [(0, 1), (1, 2)]), dist, fov)
        truth = _capsule_cover([(atoms[0], atoms[1]), (atoms[1], atoms[2])], dist, fov)
        inter = (drawn & truth).sum()
        iou = inter / max((drawn | truth).sum(), 1)
        # Inside the silhouette (one pixel in from its rim): no background.
        inner = truth.copy()
        inner[1:-1, 1:-1] &= (truth[:-2, 1:-1] & truth[2:, 1:-1]
                              & truth[1:-1, :-2] & truth[1:-1, 2:])
        holes = int((inner & ~drawn).sum())
        assert truth.sum() > 1500, direction
        assert holes == 0, (angle, direction, holes)
        assert iou >= 0.999, (angle, direction, iou)


def test_a_free_end_is_a_semicircle():
    """Side on, the end of a one-bond atom is the analytic circle."""
    dist, fov = 12.0, 30.0   # orthographic (a positive field of view)
    atoms = np.array([[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
    drawn = _render(_stick_halves(atoms, [(0, 1)]), dist, fov)
    o, _d = _rays(dist, fov)
    xs = o[:, 0].reshape(H, W)[0]
    ys = o[:, 1].reshape(H, W)[:, 0]
    px = xs[1] - xs[0]
    rows = np.flatnonzero(np.abs(ys) < R * 0.95)
    assert rows.size > 10
    for r in rows:
        cols = np.flatnonzero(drawn[r])
        left = xs[cols[0]]
        want = -1.5 - np.sqrt(R * R - ys[r] ** 2)
        assert abs(left - want) <= 1.01 * px, (ys[r], left, want)


def test_a_lonely_atom_is_a_sphere():
    """A zero-length stick -- an atom with no bond to draw -- is a ball of the stick radius."""
    dist, fov = 12.0, -45.0
    atom = np.array([[0.4, -0.2, 0.0]])
    drawn = _render(_stick_halves(atom, [], lonely=[0]), dist, fov)
    truth = _capsule_cover([(atom[0], atom[0])], dist, fov)
    assert truth.sum() > 100
    iou = (drawn & truth).sum() / max((drawn | truth).sum(), 1)
    assert iou >= 0.99, iou


def test_flat_stays_available():
    """``cap_style="flat"`` is the old capped cylinder: a lonely atom draws nothing."""
    atom = np.array([[0.0, 0.0, 0.0]])
    drawn = _render(_stick_halves(atom, [], lonely=[0]), 12.0, -45.0, cap_style="flat")
    assert drawn.sum() == 0
