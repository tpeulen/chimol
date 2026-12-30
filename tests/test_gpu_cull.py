"""PRD-128 WP4: GPU-driven cluster culling with two-phase HiZ.

The culled picture must be the unculled picture (IoU >= 0.999 on every frame
of a turning camera -- the second phase is what keeps a stale prediction from
popping), it must actually cull (the GPU's own instance count, read back from
the indirect buffer, drops when a wall hides a block), and a small structure
must not take the path at all.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

STATE = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -110.0, 0.0, 0.0, 0.0, 40.0, 200.0, 45.0]


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


@pytest.fixture
def small_gate(monkeypatch):
    from chimol.render import gpu_cull

    monkeypatch.setattr(gpu_cull, "MIN_ATOMS", 1000)
    monkeypatch.setattr(gpu_cull, "ENABLED", True)
    return gpu_cull


def _wall_and_block(copies=None):
    """A dense wall of white spheres in front of a block of red ones."""
    from chimol.render import pack, scene

    g = np.mgrid[-40:40:1.5, -40:40:1.5].reshape(2, -1).T
    wall = np.column_stack([g, np.full(len(g), 20.0)])
    rng = np.random.default_rng(1)
    block = rng.uniform(-15, 15, size=(20000, 3))
    block[:, 2] -= 20.0
    pts = np.concatenate([wall, block]).astype(np.float32)
    cols = np.concatenate([np.tile([[0.9, 0.9, 0.9, 1]], (len(wall), 1)),
                           np.tile([[0.9, 0.1, 0.1, 1]], (len(block), 1))]).astype(np.float32)
    instances = None
    if copies is not None:
        instances = scene.InstanceBlock(transforms=np.asarray(copies, dtype=np.float32))
    geom = scene.Geometry(kind="points", positions=pts, colors=cols,
                          radii=np.full(len(pts), 1.2, np.float32),
                          meta={"world_radius": True}, instances=instances)
    return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("a", geom)],
                                       center=(0.0, 0.0, 0.0), radius=60.0))


def _turned(state, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    rot = np.asarray(state[:9], float).reshape(3, 3) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return [*rot.ravel().tolist(), *state[9:]]


def _iou(a, b):
    bg = a[0, 0]
    x, y = (a != bg).any(-1), (b != bg).any(-1)
    return (x & y).sum() / max((x | y).sum(), 1)


def _counts(renderer, device):
    culler = renderer._gpu_culler()
    (state,) = culler._objects.values()
    read = lambda buf: int(np.frombuffer(device.queue.read_buffer(buf), np.uint32)[1])  # noqa: E731
    return read(state["args"][0]), read(state["args"][1]), state


def _sequence(device, gpu_cull, packed, steps):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    plain = WgpuMeshRenderer(320, 240, device=device)
    culled = WgpuMeshRenderer(320, 240, device=device)
    worst_iou, worst_px = 1.0, 0.0
    for angle in steps:
        state = _turned(STATE, angle)
        gpu_cull.ENABLED = False
        ref = plain.render(packed, state, depth_cue={"enabled": False})
        gpu_cull.ENABLED = True
        img = culled.render(packed, state, depth_cue={"enabled": False})
        worst_iou = min(worst_iou, _iou(ref, img))
        diff = np.abs(ref.astype(int) - img.astype(int)).max(-1) > 1
        worst_px = max(worst_px, diff.mean())
    return culled, worst_iou, worst_px


def test_hidden_block_is_culled_and_the_picture_is_unchanged(device, small_gate):
    packed = _wall_and_block()
    total = packed.objects[0].geometry.vertex_count
    culled, iou, px = _sequence(device, small_gate, packed, [0, 0, 0])
    assert iou >= 0.999 and px < 0.001
    phase1, phase2, _state = _counts(culled, device)
    # The red block (20,000 spheres) is behind the wall: last frame's pyramid
    # hides most of it and the second phase finds nothing it got wrong.
    assert phase1 + phase2 < total - 15000, (phase1, phase2, total)


def test_turning_camera_never_pops(device, small_gate):
    packed = _wall_and_block()
    # Ten frames of a 4-degree turn, then a 40-degree jump: the stale
    # pyramid predicts wrongly and phase 2 must draw what phase 1 hid.
    _culled, iou, px = _sequence(device, small_gate, packed, [4 * i for i in range(10)] + [80])
    assert iou >= 0.999, iou
    assert px < 0.001, px


def test_instanced_copies_are_culled_too(device, small_gate):
    behind = np.eye(4)
    behind[2, 3] = -60.0   # a second copy, straight behind the first
    packed = _wall_and_block(copies=[np.eye(4), behind])
    geom = packed.objects[0].geometry
    assert geom.instance_count == 2
    culled, iou, px = _sequence(device, small_gate, packed, [0, 0, 6])
    assert iou >= 0.999 and px < 0.001
    phase1, phase2, state = _counts(culled, device)
    assert state["instanced"]
    assert phase1 + phase2 < geom.vertex_count * 2 - 30000, (phase1, phase2)


def test_the_outline_pass_still_draws_after_a_culled_frame(device, small_gate):
    """The passes after the scene still see the frame's camera.

    The first version named the cull's per-object record ``state`` inside
    the draw loop, overwriting the camera the silhouette pass reads after
    it -- every outlined frame with a culled object raised. The page has
    outlines on and the desktop default does not, so only the page saw it.
    """
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = _wall_and_block()
    outline = {"enabled": True, "thickness": 2.0, "color": [0.0, 0.0, 1.0, 1.0]}
    renderer = WgpuMeshRenderer(320, 240, device=device)
    small_gate.ENABLED = False
    plain = renderer.render(packed, STATE, silhouette=outline)
    small_gate.ENABLED = True
    culled = WgpuMeshRenderer(320, 240, device=device)
    for _ in range(2):
        img = culled.render(packed, STATE, silhouette=outline)
    assert "_gpu_culler_state" in culled.__dict__
    diff = np.abs(plain.astype(int) - img.astype(int)).max(-1) > 1
    assert diff.mean() < 0.001


def test_a_small_structure_never_takes_the_path(device):
    from chimol.render import gpu_cull
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = _wall_and_block()
    assert packed.objects[0].geometry.vertex_count < gpu_cull.MIN_ATOMS
    renderer = WgpuMeshRenderer(160, 120, device=device)
    img = renderer.render(packed, STATE)
    assert "_gpu_culler_state" not in renderer.__dict__
    assert (img != img[0, 0]).any()


def test_frustum_planes_and_pyramid_levels():
    from chimol.render import gpu_cull
    from chimol.render.wgpu_backend import perspective

    planes = gpu_cull.frustum_planes(perspective(45.0, 1.5, 1.0, 100.0))
    inside = np.array([0.0, 0.0, -10.0, 1.0])
    behind = np.array([0.0, 0.0, 10.0, 1.0])
    assert (planes @ inside >= 0).all()
    assert (planes @ behind < 0).any()
    levels = gpu_cull.pyramid_levels(1919, 1081)
    assert levels[0] == (960, 541) and levels[-1] == (1, 1)
