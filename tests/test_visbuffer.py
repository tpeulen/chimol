"""PRD-128 WP2: the visibility buffer draws what the forward path draws.

Spheres take the visibility buffer above a size gate: ids and depth first, one
shading per pixel second, then the forward pass over it. Every test renders
the same frame both ways and compares pixels (at most 1/255 apart), across the
cases that broke while it was built: beads far from the camera (the forward
ray-sphere test cancelled two 1e8 numbers and its rims were noise), a section
plane, an orthographic camera, forward geometry in front of the spheres and a
translucent surface over them, and a GPU-culled object.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

W, H = 320, 240
NO_CUE = {"enabled": False}


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


@pytest.fixture
def gates(monkeypatch):
    from chimol.render import gpu_cull, visbuffer

    monkeypatch.setattr(visbuffer, "MIN_ATOMS", 100)
    monkeypatch.setattr(visbuffer, "CYLINDERS", "always")
    monkeypatch.setattr(gpu_cull, "ENABLED", False)
    return visbuffer, gpu_cull


def _spheres(n=3000, spread=6.0, radius=1.2, offset=(0.0, 0.0, 0.0), seed=3):
    from chimol.render import scene

    rng = np.random.default_rng(seed)
    pts = (rng.normal(size=(n, 3)) * spread + np.asarray(offset)).astype(np.float32)
    cols = rng.uniform(0.2, 1.0, size=(n, 4)).astype(np.float32)
    cols[:, 3] = 1.0
    return scene.SceneObject("spheres", scene.Geometry(
        kind="points", positions=pts, colors=cols,
        radii=np.full(n, radius, np.float32), meta={"world_radius": True}))


def _packed(*objects, radius=40.0):
    from chimol.render import pack, scene

    return pack.pack_scene(scene.Scene(objects=list(objects), center=(0.0, 0.0, 0.0),
                                       radius=radius))


def _state(distance=60.0, near=20.0, far=200.0, fov=-45.0):
    # PyMOL convention: a negative field of view is perspective, positive
    # orthoscopic.
    return [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -distance, 0.0, 0.0, 0.0, near, far, fov]


def _both(device, visbuffer, packed, state, **kw):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    visbuffer.ENABLED = False
    forward = WgpuMeshRenderer(W, H, device=device).render(packed, state, **kw)
    visbuffer.ENABLED = True
    renderer = WgpuMeshRenderer(W, H, device=device)
    vis = renderer.render(packed, state, **kw)
    assert "_vis" in renderer.__dict__, "the frame did not take the visibility buffer"
    return forward, vis


def _assert_same(forward, vis):
    assert (forward != forward[0, 0]).any(), "control: something is drawn"
    diff = np.abs(forward.astype(int) - vis.astype(int)).max(-1)
    assert diff.max() <= 1, f"{(diff > 1).sum()} pixels differ, by up to {diff.max()}"


def test_a_dense_cluster_matches_the_forward_path(device, gates):
    visbuffer, _ = gates
    forward, vis = _both(device, visbuffer, _packed(_spheres()), _state(), depth_cue=NO_CUE)
    _assert_same(forward, vis)


def test_distant_beads_match(device, gates):
    """Beads a few pixels wide, 25,000 units from the camera.

    The case the forward shader got wrong: it formed the discriminant as
    `b*b - c`, a difference of two ~6e8 numbers for a 400 it was after, and a
    distant bead's rim shading was rounding noise -- so a second render of the
    same pixel (the resolve) disagreed with it by up to 144/255 on the 186k
    virion. Both paths now take it from the ray's closest approach, and the
    resolve carries the normal in the id target, so they agree to 1/255.
    """
    visbuffer, _ = gates
    obj = _spheres(n=4000, spread=150.0, radius=20.0, seed=5)
    packed = _packed(obj, radius=3000.0)
    state = _state(distance=25000.0, near=15000.0, far=40000.0, fov=-3.0)
    forward, vis = _both(device, visbuffer, packed, state, depth_cue=NO_CUE)
    _assert_same(forward, vis)


def test_section_orthographic_and_forward_geometry_over_it(device, gates):
    from chimol.render import scene

    visbuffer, _ = gates
    # A mesh quad in front of part of the cluster, and a translucent one.
    quad = np.array([[-4, -4, 12], [10, -4, 12], [10, 10, 12], [-4, 10, 12]], np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], np.uint32)
    normals = np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32)
    solid = scene.SceneObject("wall", scene.Geometry(
        kind="mesh", positions=quad, indices=idx, normals=normals,
        colors=np.tile([[0.2, 0.3, 0.9, 1.0]], (4, 1)).astype(np.float32)))
    veil = scene.SceneObject("veil", scene.Geometry(
        kind="mesh", positions=quad - np.array([12, 12, 0], np.float32), indices=idx,
        normals=normals, colors=np.tile([[0.9, 0.9, 0.2, 1.0]], (4, 1)).astype(np.float32)),
        render_mode="transparent", material=scene.Material(opacity=0.5))
    packed = _packed(_spheres(), solid, veil)
    section = [(1.0, 0.2, 0.0, 2.0)]
    forward, vis = _both(device, visbuffer, packed, _state(), section=section)
    _assert_same(forward, vis)
    ortho = _state(fov=45.0)     # PyMOL's orthoscopic flag: a positive slot 17
    forward, vis = _both(device, visbuffer, packed, ortho, section=section)
    _assert_same(forward, vis)


def test_a_gpu_culled_object_takes_the_visibility_buffer_too(device, gates, monkeypatch):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    visbuffer, gpu_cull = gates
    monkeypatch.setattr(gpu_cull, "MIN_ATOMS", 100)
    packed = _packed(_spheres(n=5000))
    state = _state()
    gpu_cull.ENABLED, visbuffer.ENABLED = False, False
    truth = WgpuMeshRenderer(W, H, device=device).render(packed, state, depth_cue=NO_CUE)
    gpu_cull.ENABLED, visbuffer.ENABLED = True, True
    renderer = WgpuMeshRenderer(W, H, device=device)
    for _ in range(3):
        img = renderer.render(packed, state, depth_cue=NO_CUE)
    assert "_gpu_culler_state" in renderer.__dict__ and "_vis" in renderer.__dict__
    diff = np.abs(truth.astype(int) - img.astype(int)).max(-1)
    # Compaction reorders the draw: two spheres at the same depth may swap.
    assert (diff > 1).mean() < 0.001, (diff > 1).sum()


def _sticks(n=2500, spread=7.0, radius=0.25, seed=11, offset=(0.0, 0.0, 0.0)):
    """Random bonds: two ends, two colours each (the half split is visible)."""
    from chimol.render import scene

    rng = np.random.default_rng(seed)
    start = rng.normal(size=(n, 3)) * spread + np.asarray(offset)
    end = start + rng.normal(size=(n, 3)) * 1.5
    pts = np.empty((2 * n, 3), np.float32)
    pts[0::2], pts[1::2] = start, end
    cols = rng.uniform(0.2, 1.0, size=(2 * n, 4)).astype(np.float32)
    cols[:, 3] = 1.0
    return scene.SceneObject("sticks", scene.Geometry(
        kind="cylinders", positions=pts, colors=cols,
        meta={"radius": radius}))


def _took(renderer, kind):
    vb = renderer.__dict__.get("_vis")
    return vb is not None and kind in vb._built


def test_sticks_take_the_visibility_buffer_and_match(device, gates):
    """Cylinders: id + normal first, one shading per pixel, the end colour by half."""
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    visbuffer, _ = gates
    packed = _packed(_sticks(), _spheres(n=1500, radius=0.9, seed=4))
    for state, section in ((_state(), None), (_state(), [(0.3, 1.0, 0.0, 1.0)])):
        visbuffer.ENABLED = False
        forward = WgpuMeshRenderer(W, H, device=device).render(
            packed, state, depth_cue=NO_CUE, section=section)
        visbuffer.ENABLED = True
        renderer = WgpuMeshRenderer(W, H, device=device)
        vis = renderer.render(packed, state, depth_cue=NO_CUE, section=section)
        assert _took(renderer, "cylinder")
        _assert_same(forward, vis)


def test_distant_sticks_match(device, gates):
    visbuffer, _ = gates
    packed = _packed(_sticks(n=3000, spread=150.0, radius=6.0, seed=13), radius=3000.0)
    state = _state(distance=25000.0, near=15000.0, far=40000.0, fov=-3.0)
    forward, vis = _both(device, visbuffer, packed, state, depth_cue=NO_CUE)
    _assert_same(forward, vis)


def test_a_section_cuts_sticks_in_the_forward_path_too(device, gates):
    """The forward cylinder shader never tested the section planes (WP9's list)."""
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    visbuffer, _ = gates
    visbuffer.ENABLED = False
    packed = _packed(_sticks())
    renderer = WgpuMeshRenderer(W, H, device=device)
    whole = renderer.render(packed, _state(), depth_cue=NO_CUE)
    # Keep only x >= 3 (view space = world here): the left of the frame empties.
    cut = renderer.render(packed, _state(), depth_cue=NO_CUE, section=[(1.0, 0.0, 0.0, -3.0)])
    bg = whole[0, 0]
    left = slice(0, W // 3)
    drawn_whole = (np.abs(whole[:, left].astype(int) - bg).max(-1) > 0).sum()
    drawn_cut = (np.abs(cut[:, left].astype(int) - bg).max(-1) > 0).sum()
    assert drawn_whole > 500 and drawn_cut == 0, (drawn_whole, drawn_cut)
