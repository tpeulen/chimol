"""Section planes, the rest (PRD-128 Tier B follow-ups): the ray tracer is cut
and capped, a streamed container's atoms are capped, and what a plane cuts
away casts no shadow.

Asserted on pixels: the traced cut against the rasteriser's (coverage read
from a black/white background pair, one sample per pixel centre, so lighting
models drop out); a container's cut cross-section with no background inside
it; a shadow-map frame whose occluder is cut away matching the frame without
that occluder.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")

PDB = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    errors = []
    app.cmd.set_error_callback(errors.append)
    app.errors = errors
    app.cmd.do(f"load {PDB}")
    yield app
    app.close()


def _coverage(app, tmp_path, kind, tag):
    from PIL import Image

    imgs = []
    for bg in ("black", "white"):
        app.cmd.do(f"bg_color {bg}")
        path = tmp_path / f"{tag}_{kind}_{bg}.png"
        if kind == "raster":
            app.cmd.do(f"png {path}, 320, 240, supersample=1")
        else:
            app.cmd.do(f"ray {path}, 320, 240")
        imgs.append(np.asarray(Image.open(path).convert("RGB"), float))
    return 1.0 - (imgs[1] - imgs[0]).mean(-1) / 255.0 > 0.5, imgs[0]


@pytest.mark.parametrize("rep, caps", [("spheres", "on"), ("spheres", "off"),
                                       ("sticks", "on"), ("surface", "on")])
def test_the_ray_tracer_is_cut_like_the_window(app, tmp_path, rep, caps):
    for line in (f"as {rep}", "transparency 0, target=all", "orient", "set depth_cue, 0",
                 "set antialias, 1", "turn y, 30"):
        app.cmd.do(line)
    whole, _ = _coverage(app, tmp_path, "traced", "whole")
    app.cmd.do("slice view")
    app.cmd.do(f"slice caps, {caps}")
    raster, _ = _coverage(app, tmp_path, "raster", "cut")
    traced, image = _coverage(app, tmp_path, "traced", "cut")
    assert not app.errors, app.errors
    iou = (raster & traced).sum() / max((raster | traced).sum(), 1)
    assert iou >= 0.99, iou
    # And the cut did something: the traced picture is not the whole one.
    assert (whole != traced).mean() > 0.02


def test_a_traced_cap_is_one_flat_face_across_overlapping_atoms():
    """Overlapping spheres cut by a plane trace as one flat face.

    The cap is lit by the plane's normal, and the front of a second atom that
    starts behind the plane but inside the first is not drawn over the first's
    cap -- which a first cut did, as crescents across the caps.
    """
    from chimol.render.raytracer import NoComputeDevice, RayCamera, Sphere, trace

    # A, cut through its centre, and C behind the plane: rays through A's cap
    # near C enter C's front *before* they leave A, so "the first hit past the
    # plane is a back face" does not find A's cap there.
    spheres = [Sphere(center=np.array(c), radius=1.0, color=np.full(3, 0.8))
               for c in ((-0.45, 0.0, 0.0), (0.45, 0.0, -0.7))]
    camera = RayCamera(origin=np.array([0.0, 0.0, 10.0]), forward=np.array([0.0, 0.0, -1.0]),
                       up=np.array([0.0, 1.0, 0.0]), fov_degrees=20.0, far_clip=30.0)
    common = dict(spheres=spheres, camera=camera, light_directions=np.array([[0.4, 0.5, 0.75]]),
                  width=160, height=120, ssaa=1, background=(0, 0, 0), depth_cue=False,
                  color_blend=False, ambient=0.3, diffuse=0.7, direct=0.0, specular=0.0,
                  direct_specular=0.0, gamma=0.0, shadow=True)
    try:
        cut = trace(clip_planes=[(0.0, 0.0, -1.0, 0.0)], **common)
        whole = trace(**common)
    except NoComputeDevice as exc:  # pragma: no cover - no adapter
        pytest.skip(str(exc))
    ys, xs = np.mgrid[0:120, 0:160]
    # Pixel centres on the plane z = 0 (10 units from the eye).
    half_h = 10.0 * np.tan(np.radians(10.0))
    px = ((xs + 0.5) / 160 - 0.5) * 2 * half_h * 160 / 120
    py = (0.5 - (ys + 0.5) / 120) * 2 * half_h
    # A's cap and C's (its plane disc has radius sqrt(1 - 0.49)).
    inside = (np.hypot(px + 0.45, py) < 0.95) | (np.hypot(px - 0.45, py) < 0.66)
    luma = cut[..., :3].astype(float).mean(-1)[inside]
    assert inside.sum() > 1000
    assert luma.std() < 3.0, luma.std()
    assert luma.min() > 0.9 * np.median(luma), (luma.min(), np.median(luma))
    # Uncut, the same pixels are two shaded spheres: far from flat.
    assert whole[..., :3].astype(float).mean(-1)[inside].std() > 10.0


def _chm(tmp_path, spacing=4.0, radius=3.0, n=9):
    from chimol.render.chm import ChmIndex, build_chm

    g = (np.arange(n) - (n - 1) / 2) * spacing
    xs, ys = np.meshgrid(g, g)
    coords = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    rgba = np.tile([[0.9, 0.6, 0.3, 1.0]], (len(coords), 1))
    path = build_chm(coords, np.full(len(coords), radius), rgba, None,
                     tmp_path / "grid.chm.pto", levels=1, chunk_atoms=4096)
    return ChmIndex.open(path)


@pytest.mark.parametrize("pooled", [False, True])
def test_a_containers_cut_atoms_are_capped(tmp_path, monkeypatch, pooled):
    """A grid of overlapping atoms cut through their centres reads solid."""
    from chimol.render import chunk_pool, pack, scene
    from chimol.render.chm import ChunkResidency, ContainerView
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    index = _chm(tmp_path)
    try:
        monkeypatch.setattr(chunk_pool, "ENABLED", pooled)
        monkeypatch.setattr(chunk_pool, "MIN_CHUNKS", 1)
        try:
            renderer = WgpuMeshRenderer(240, 240)
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"no GPU adapter: {exc}")
        view = ContainerView(index=index, residency=ChunkResidency(index, 64 << 20))
        view.adaptive = False
        view.detail_px = 0.5
        empty = pack.pack_scene(scene.Scene(objects=[], center=tuple(view.center),
                                            radius=view.radius))
        distance = 80.0
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -distance, *view.center,
                 1.0, 400.0, -45.0]
        # Keep z <= 0: the plane runs through every atom's centre, facing the camera.
        plane = (0.0, 0.0, -1.0, float(view.center[2]))

        def shot(caps):
            from chimol.core.settings.config import _DISPLAY_CONFIG
            section = _DISPLAY_CONFIG.setdefault("section", {})
            before = section.get("caps", True)
            section["caps"] = caps
            try:
                return renderer.render(empty, state, container=view, section=[plane],
                                       background=(0.0, 0.0, 0.0))[:, :, :3].astype(int)
            finally:
                section["caps"] = before

        capped, open_ = shot(True), shot(False)
        # The grid's cut covers the plane over +-16 units: the central half of
        # its projection, in pixels.
        half = 16.0 / (distance * np.tan(np.radians(22.5))) * 120.0
        lo, hi = int(120 - 0.5 * half), int(120 + 0.5 * half)
        core_capped = capped[lo:hi, lo:hi].max(-1) > 0
        core_open = open_[lo:hi, lo:hi].max(-1) > 0
        assert core_capped.all(), (~core_capped).sum()
        assert (~core_open).mean() > 0.5, (~core_open).mean()
    finally:
        index.close()


def test_what_a_plane_cuts_away_casts_no_shadow():
    """The key-light shadow map is drawn through the section planes too."""
    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render import pack, scene
    from chimol.render.lighting import resolve_light_rig
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    def packed(centres, radii):
        n = len(centres)
        geom = scene.Geometry(kind="points", positions=np.asarray(centres, np.float32),
                              colors=np.tile([[0.8, 0.8, 0.8, 1.0]], (n, 1)).astype(np.float32),
                              radii=np.asarray(radii, np.float32), meta={"world_radius": True})
        return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("s", geom)],
                                           center=(0.0, 0.0, 0.0), radius=10.0))

    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -40.0, 0.0, 0.0, 0.0, 10.0, 100.0, -45.0]
    rot = np.asarray(unpack_view_state(state).rotation, np.float64)
    light = np.asarray(resolve_light_rig().light_dir, np.float64)
    toward = rot.T @ (light / np.linalg.norm(light))
    occluder = toward * 9.0
    # Keep u . x <= 7 (u toward the light): the big sphere stays, the
    # occluder between it and the light is cut away whole.
    plane = (*(-toward), 7.0)

    def shot(scene_):
        try:
            r = WgpuMeshRenderer(320, 240)
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"no GPU adapter: {exc}")
        r.shadows_mode, r.ao_mode = "map", "baked"
        return r.render(scene_, state, depth_cue={"enabled": False}, target_radius=10.0,
                        section=[plane]).astype(float)

    with_occluder = shot(packed([[0.0, 0.0, 0.0], occluder], [6.0, 1.5]))
    without = shot(packed([[0.0, 0.0, 0.0]], [6.0]))
    differs = np.abs(with_occluder - without).max(-1) > 6
    assert differs.mean() < 0.001, differs.sum()
