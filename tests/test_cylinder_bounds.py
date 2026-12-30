"""PRD-128 WP3: a stick's quad bounds its projection; orthographic sticks are orthographic.

The coverage a render draws is compared with a float64 ray cast of the same
capped cylinders. The view-space box the quad used to be clipped real
silhouette (0.9% of the bond pixels at 45 degrees, 3.4% close up at 70) and
an orthoscopic stick was drawn with perspective rays (8% of its pixels
wrong); both fail here.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 320, 240
R = 0.3


def _bonds(n=900, seed=11):
    rng = np.random.default_rng(seed)
    start = rng.normal(size=(n, 3)) * 6.0
    end = start + rng.normal(size=(n, 3)) * 1.6
    return start, end


def _render(start, end, state):
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    pts = np.empty((2 * len(start), 3), np.float32)
    pts[0::2], pts[1::2] = start, end
    cols = np.ones((len(pts), 4), np.float32)
    obj = scene.SceneObject("sticks", scene.Geometry(
        kind="cylinders", positions=pts, colors=cols, meta={"radius": R}))
    packed = pack.pack_scene(scene.Scene(objects=[obj], center=(0, 0, 0), radius=40.0))
    try:
        renderer = WgpuMeshRenderer(W, H)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    return renderer.render(packed, state, depth_cue={"enabled": False})


def _truth(start, end, dist, fov):
    """float64 coverage of the capped cylinders, one ray per pixel centre."""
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
    s = start - [0, 0, dist]
    e = end - [0, 0, dist]
    o, d = o.reshape(H, W, 3), d.reshape(H, W, 3)
    hit = np.zeros((H, W), bool)

    def to_px(p):
        clip = P @ np.array([*p, 1.0])
        return ((clip[0] / clip[3] + 1) * 0.5 * W, (1 - clip[1] / clip[3]) * 0.5 * H, clip[3])

    for a, b in zip(s, e):
        # Each bond only against the pixels of a generous box round it.
        (xa, ya, wa), (xb, yb, wb) = to_px(a), to_px(b)
        reach = 2.5 * R * max(abs(P[1, 1]) * 0.5 * H / min(wa, wb), 1.0) + 3.0
        x0, x1 = int(max(min(xa, xb) - reach, 0)), int(min(max(xa, xb) + reach + 1, W))
        y0, y1 = int(max(min(ya, yb) - reach, 0)), int(min(max(ya, yb) + reach + 1, H))
        if x0 >= x1 or y0 >= y1:
            continue
        oo, dd = o[y0:y1, x0:x1].reshape(-1, 3), d[y0:y1, x0:x1].reshape(-1, 3)
        ax = b - a
        L = float(np.linalg.norm(ax))
        u = ax / L
        oc = oo - a
        dp = dd - np.outer(dd @ u, u)
        op = oc - np.outer(oc @ u, u)
        qa, qb = (dp ** 2).sum(1), (dp * op).sum(1)
        qc = (op ** 2).sum(1) - R * R
        disc = qb * qb - qa * qc
        ok = (disc >= 0) & (qa > 1e-12)
        root = np.sqrt(np.where(ok, disc, 0.0))
        h = np.zeros(len(qa), bool)
        for sign in (-1.0, 1.0):
            t = (-qb + sign * root) / np.where(qa > 1e-12, qa, 1.0)
            along = (oc + dd * t[:, None]) @ u
            h |= ok & (t > 0) & (along >= 0) & (along <= L)
        den = dd @ u
        for c0 in (a, b):
            c = c0 - oo
            t = (c @ u) / np.where(np.abs(den) > 1e-9, den, 1.0)
            q = dd * t[:, None] - c
            h |= (np.abs(den) > 1e-9) & (t > 0) & ((q ** 2).sum(1) <= R * R)
        hit[y0:y1, x0:x1] |= h.reshape(y1 - y0, x1 - x0)
    return hit


@pytest.mark.parametrize("dist, fov", [(60.0, -45.0), (25.0, -70.0), (60.0, 45.0)],
                         ids=["perspective-45", "perspective-70-close", "orthographic"])
def test_stick_coverage_matches_a_ray_cast(dist, fov):
    start, end = _bonds()
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -dist, 0, 0, 0, 1.0, 200.0, fov]
    img = _render(start, end, state)[:, :, :3].astype(int)
    drawn = np.abs(img - img[0, 0]).max(-1) > 0
    truth = _truth(start, end, dist, fov)
    wrong = int((drawn != truth).sum())
    assert truth.sum() > 2000
    assert wrong < 0.002 * truth.sum(), (wrong, int(truth.sum()))
