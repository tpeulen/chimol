"""PRD-128 WP5: the multishadow bake (``lighting multishadow=N``).

The GPU bake is checked against a numpy transcription of the same method on a
small scene (the shadow maps are the GPU output being asserted on), for its
physics on a dense ball (buried atoms see no sky, the surface sees about
half), and on the application path, where it changes the rendered picture
only when selected.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")


def _gpu():
    from chimol.render.compute import device

    if device() is None:  # pragma: no cover
        pytest.skip("no GPU adapter")


def _reference(points, normals, centres, radii, directions, size, bias_fraction, self_radii):
    """The bake in numpy: height maps per direction, then the per-point test."""
    from chimol.render.multishadow import fibonacci_directions

    pts = np.asarray(points, float)
    lo = np.minimum(centres.min(0) - radii.max(), pts.min(0))
    hi = np.maximum(centres.max(0) + radii.max(), pts.max(0))
    centre, half = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2 + 1e-6
    texel = 2 * half / size
    bias = max(bias_fraction * 2 * half, 1.5 * texel)
    lit = np.zeros(len(pts))
    total = np.zeros(len(pts))
    for d in fibonacci_directions(directions):
        up = np.array([0, 1.0, 0]) if abs(d[1]) <= 0.9 else np.array([1.0, 0, 0])
        u = np.cross(up, d); u /= np.linalg.norm(u)
        w = np.cross(d, u)
        hmap = np.full((size, size), -np.inf)
        rel = centres - centre
        cx, cy, ch = (rel @ u + half) / texel, (rel @ w + half) / texel, rel @ d
        for x, y, h, r in zip(cx, cy, ch, radii):
            reach = min(int(np.ceil(r / texel)), 24)
            xs = np.arange(int(np.floor(x)) - reach, int(np.floor(x)) + reach + 1)
            ys = np.arange(int(np.floor(y)) - reach, int(np.floor(y)) + reach + 1)
            xs, ys = xs[(xs >= 0) & (xs < size)], ys[(ys >= 0) & (ys < size)]
            gx, gy = np.meshgrid(xs, ys)
            rest = r * r - ((gx + 0.5 - x) * texel) ** 2 - ((gy + 0.5 - y) * texel) ** 2
            top = np.where(rest >= 0, h + np.sqrt(np.maximum(rest, 0)), -np.inf)
            hmap[gy, gx] = np.maximum(hmap[gy, gx], top)
        weight = np.maximum(normals @ d, 0.0)
        p = pts + d[None] * (self_radii[:, None] if self_radii is not None else 0.0)
        rel = p - centre
        tx = np.clip(np.floor((rel @ u + half) / texel).astype(int), 0, size - 1)
        ty = np.clip(np.floor((rel @ w + half) / texel).astype(int), 0, size - 1)
        open_ = (rel @ d + bias) >= hmap[ty, tx]
        lit += weight * open_
        total += weight
    vis = np.divide(lit, total, out=np.ones(len(pts)), where=total > 1e-9)
    return 1.0 - vis


def _ball(n=400, seed=2, spread=6.0):
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n, 3)) * spread
    normals = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    return pts, normals, np.full(n, 1.6)


def test_the_gpu_bake_matches_its_numpy_transcription():
    _gpu()
    from chimol.render.multishadow import multishadow_occlusion

    pts, normals, radii = _ball()
    got = multishadow_occlusion(pts, normals, pts, radii, directions=16, map_size=96,
                                depth_bias=0.01, self_radii=radii)
    want = _reference(pts, normals, pts, radii, 16, 96, 0.01, radii)
    # float32 on the GPU against float64 here: a point exactly at a map's
    # height can fall either way, which is one direction of sixteen.
    assert np.abs(got - want).max() <= 1.0 / 16 + 1e-6
    assert np.abs(got - want).mean() < 0.01


def test_buried_atoms_see_no_sky_and_the_surface_sees_some():
    _gpu()
    from chimol.render.multishadow import multishadow_occlusion

    pts, normals, radii = _ball(n=6000, spread=10.0)
    occ = multishadow_occlusion(pts, normals, pts, radii, directions=64, map_size=256,
                                self_radii=radii)
    dist = np.linalg.norm(pts, axis=1)
    core = occ[dist < 8.0].mean()
    rim = occ[dist > 25.0].mean()
    assert core > 0.95 and rim < 0.5 and core > rim + 0.4, (core, rim)


def test_the_bake_reaches_the_picture_only_when_asked(tmp_path_factory):
    _gpu()
    import os
    from pathlib import Path

    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(tmp_path_factory.mktemp("settings")))
    from chimol.core.settings.registry import set_setting
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    try:
        app.renderer._internal_gui._persist_enabled = False
        pdb = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"
        app.cmd.do(f"load {pdb}")
        app.cmd.do("as spheres")
        app.cmd.do("bg_color white")
        plain = app.renderer.grab_image(chrome=False).astype(float)
        app.cmd.do("lighting multishadow=64")
        assert app.renderer.lighting_state()["multishadow"] == 64
        baked = app.renderer.grab_image(chrome=False).astype(float)
        app.cmd.do("lighting multishadow=0")
        again = app.renderer.grab_image(chrome=False).astype(float)
        drawn = np.abs(plain - 255).max(-1) > 0
        changed = np.abs(baked - plain).max(-1) > 4
        assert changed[drawn].mean() > 0.2          # the bake moved the picture
        assert np.abs(again - plain).max() <= 1     # and switching it off restores it
    finally:
        set_setting("multishadow", "auto")
        set_setting("ao_mode", "auto")
        app.close()
