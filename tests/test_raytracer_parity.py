"""PRD-128 WP13: the ray tracer at parity with the rasteriser -- ambient
occlusion, an orthographic camera, RGBA output, depth of field.

Asserted on traced pixels: occlusion darkens the contact between two spheres
and not their open faces; an orthoscopic view traces the rasteriser's
orthoscopic silhouette; a transparent trace has alpha 0 on the background,
opaque interiors and fractional edges; a thin lens blurs what is off the
focal plane and keeps what is on it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


def _trace(spheres, camera, **kw):
    from chimol.render.raytracer import NoComputeDevice, trace

    common = dict(light_directions=np.array([[0.3, 0.4, 0.86]]), width=160, height=120,
                  ssaa=2, background=(0, 0, 0), depth_cue=False, color_blend=False,
                  shadow=False, gamma=0.0)
    common.update(kw)
    try:
        return trace(spheres=spheres, camera=camera, **common)
    except NoComputeDevice as exc:  # pragma: no cover
        pytest.skip(str(exc))


def _camera(distance=12.0, **kw):
    from chimol.render.raytracer import RayCamera

    return RayCamera(origin=np.array([0.0, 0.0, distance]), forward=np.array([0.0, 0.0, -1.0]),
                     up=np.array([0.0, 1.0, 0.0]), fov_degrees=30.0, far_clip=40.0, **kw)


def test_ambient_occlusion_darkens_the_contact_not_the_open_face():
    from chimol.render.raytracer import Sphere

    # A small sphere resting on a big one, seen side on: the crease between
    # them sees little sky.
    spheres = [Sphere(center=np.array([0.0, -3.0, 0.0]), radius=3.0, color=np.full(3, 0.8)),
               Sphere(center=np.array([0.0, 1.0, 0.0]), radius=1.0, color=np.full(3, 0.8))]
    plain = _trace(spheres, _camera(), ao_samples=0).astype(float)
    occluded = _trace(spheres, _camera(), ao_samples=64, ao_distance=3.0).astype(float)
    darker = (plain - occluded).mean(-1)
    # The crease: just above the contact (y = 0) at the image centre column.
    # Pixel rows: y = 0 sits at the centre row for a camera at the origin's height.
    crease = darker[52:60, 74:86]
    top = darker[15:25, 74:86]          # the top of the small sphere, open sky
    assert crease.mean() > 3.0 * max(top.mean(), 1.0), (crease.mean(), top.mean())
    assert (plain[..., 0] > 0).sum() == (occluded[..., 0] > 0).sum()


def test_a_transparent_trace_has_an_alpha_channel():
    from chimol.render.raytracer import Sphere

    rgba = _trace([Sphere(center=np.zeros(3), radius=2.0, color=np.array([0.9, 0.2, 0.2]))],
                  _camera(), transparent=True, background=(255, 255, 255))
    assert rgba.shape[-1] == 4
    alpha = rgba[..., 3]
    assert alpha[0, 0] == 0 and alpha[60, 80] == 255
    edge = (alpha > 0) & (alpha < 255)
    assert edge.sum() > 20
    # The colour is the sphere's, not mixed with the white background.
    inside = alpha == 255
    assert rgba[..., 1][inside].mean() < 120


def test_a_thin_lens_blurs_what_is_off_the_focal_plane():
    from chimol.render.raytracer import Sphere

    near = Sphere(center=np.array([-1.5, 0.0, 0.0]), radius=1.0, color=np.full(3, 0.9))
    far = Sphere(center=np.array([1.5, 0.0, -8.0]), radius=1.0, color=np.full(3, 0.9))

    sharp = _trace([near, far], _camera(), ssaa=1).astype(float)
    lens = _trace([near, far], _camera(aperture=1.2, focus=12.0), ssaa=1,
                  lens_samples=16).astype(float)
    change = np.abs(lens - sharp).mean(-1)
    # The sphere on the focal plane is the pinhole's; the one 8 units behind
    # spreads into a disc of confusion.
    on_plane, behind = change[:, :80], change[:, 80:]
    assert behind.sum() > 4.0 * on_plane.sum(), (behind.sum(), on_plane.sum())
    blurred = (lens[:, 80:].max(-1) > 10).sum()
    assert blurred > 1.3 * (sharp[:, 80:].max(-1) > 10).sum()


def test_an_orthoscopic_view_traces_orthographically(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    try:
        app.renderer._internal_gui._persist_enabled = False
        for line in (f"load {PDB}", "as spheres", "orient", "set orthoscopic, on",
                     "set depth_cue, 0", "set antialias, 1"):
            app.cmd.do(line)

        def coverage(kind):
            imgs = []
            for bg in ("black", "white"):
                app.cmd.do(f"bg_color {bg}")
                path = tmp_path / f"{kind}_{bg}.png"
                app.cmd.do(f"png {path}, 320, 240, supersample=1" if kind == "raster"
                           else f"ray {path}, 320, 240")
                imgs.append(np.asarray(Image.open(path).convert("RGB"), float))
            return 1.0 - (imgs[1] - imgs[0]).mean(-1) / 255.0 > 0.5

        raster, traced = coverage("raster"), coverage("traced")
        iou = (raster & traced).sum() / max((raster | traced).sum(), 1)
        assert raster.sum() > 5000
        assert iou >= 0.99, iou
    finally:
        app.close()
