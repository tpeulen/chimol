"""PRD-129 G2: many small objects drawn from one render bundle keep the picture.

`render/static_batch.py` replaces, for a run of plain opaque objects, the
per-object uniform building, frustum test and draw calls with one vectorised
upload into the run's own buffer and one recorded ``GPURenderBundle``. Each of
those can go wrong silently -- a block at the wrong offset draws a mesh at
another mesh's anchor, a stale bundle draws last frame's visible set, a stale
run draws an object's old colour -- so every test compares rendered pixels
with the per-object path (``static_batch.ENABLED = False``).
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

STATE = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -120.0, 0.0, 0.0, 0.0, 60.0, 200.0, 45.0]


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def _objects(grid: int = 8, colour_of=None):
    """``grid**2`` small objects of three kinds: meshes, sphere impostors, sticks."""
    from chimol.render import scene

    rng = np.random.default_rng(11)
    span = 70.0
    step = span / grid
    out = []
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    for i in range(grid):
        for j in range(grid):
            k = i * grid + j
            x0, y0 = -span / 2 + i * step, -span / 2 + j * step
            s = step * 0.8
            colour = np.append(rng.uniform(0.2, 1.0, 3), 1.0).astype(np.float32)
            if colour_of is not None:
                colour = colour_of(k, colour)
            if k % 3 == 0:
                pos = np.array([[x0, y0, 0], [x0 + s, y0, 0], [x0 + s, y0 + s, 0],
                                [x0, y0 + s, 0]], dtype=np.float32)
                geom = scene.Geometry(
                    kind="mesh", positions=pos, indices=idx,
                    normals=np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
                    colors=np.tile(colour, (4, 1)), meta={"two_sided": k % 2 == 0})
            elif k % 3 == 1:
                pos = np.array([[x0 + s * 0.3, y0 + s * 0.3, 0.0],
                                [x0 + s * 0.7, y0 + s * 0.7, 1.0]], dtype=np.float32)
                geom = scene.Geometry(
                    kind="points", positions=pos, colors=np.tile(colour, (2, 1)),
                    radii=np.full(2, s * 0.25, dtype=np.float32),
                    meta={"world_radius": True})
            else:
                pos = np.array([[x0, y0, 0.0], [x0 + s, y0 + s, 0.0]], dtype=np.float32)
                geom = scene.Geometry(
                    kind="cylinders", positions=pos, colors=np.tile(colour, (2, 1)),
                    radii=np.full(2, s * 0.12, dtype=np.float32), meta={"radius": s * 0.12})
            out.append(scene.SceneObject(f"o{k}", geom))
    return out


def _packed(objects):
    from chimol.render import pack, scene

    return pack.pack_scene(scene.Scene(objects=objects, center=(0.0, 0.0, 0.0), radius=50.0))


def _turned(state, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    rot = np.asarray(state[:9], dtype=float).reshape(3, 3) @ np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return [*rot.ravel().tolist(), *state[9:]]


def _panned(state, dx):
    out = list(state)
    out[12] += dx
    return out


def _render(device, packed, state, batched, monkeypatch, renderer=None):
    from chimol.render import static_batch
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    monkeypatch.setattr(static_batch, "ENABLED", batched)
    renderer = renderer or WgpuMeshRenderer(320, 320, device=device)
    image = renderer.render(packed, state, depth_cue={"enabled": False})
    return renderer, image


def test_a_run_draws_the_per_object_picture(device, monkeypatch):
    """64 mixed small objects through the bundle: bit-identical to one draw each."""
    packed = _packed(_objects())
    renderer, batched = _render(device, packed, STATE, True, monkeypatch)
    runs = renderer.__dict__["_static_batch_state"].runs
    assert len(runs) == 1 and next(iter(runs.values())).n == 64, "the run was not batched"
    _, plain = _render(device, packed, STATE, False, monkeypatch)
    assert (plain != plain[0, 0]).any(axis=-1).mean() > 0.1, "control: the objects draw"
    assert np.array_equal(batched, plain)


def test_the_camera_moves_without_a_new_bundle(device, monkeypatch):
    """A turn rewrites the uniforms only; the recorded bundle is replayed.

    And a pan that puts part of the grid off screen records a new bundle for
    the new visible set -- the pictures stay the per-object ones throughout.
    """
    packed = _packed(_objects())
    renderer, first = _render(device, packed, STATE, True, monkeypatch)
    run = next(iter(renderer.__dict__["_static_batch_state"].runs.values()))
    bundle = next(iter(run.bundles.values()))
    turned = _turned(STATE, 4.0)
    _, second = _render(device, packed, turned, True, monkeypatch, renderer=renderer)
    assert next(iter(run.bundles.values())) is bundle, "a turn re-recorded the bundle"
    assert not np.array_equal(first, second), "control: the turn moved the picture"
    _, plain = _render(device, packed, turned, False, monkeypatch)
    assert np.array_equal(second, plain), "replayed bundle drew stale uniforms"

    panned = _panned(STATE, 45.0)
    _, third = _render(device, packed, panned, True, monkeypatch, renderer=renderer)
    assert len(run.bundles) == 2, "a smaller visible set must record its own bundle"
    _, plain = _render(device, packed, panned, False, monkeypatch)
    assert np.array_equal(third, plain)


def test_a_changed_object_is_redrawn(device, monkeypatch):
    """A new colour (new arrays, as the scene builder makes) is drawn, not the old one."""
    packed = _packed(_objects())
    renderer, _ = _render(device, packed, STATE, True, monkeypatch)
    red = _packed(_objects(colour_of=lambda k, c: np.array([1, 0, 0, 1], np.float32)
                           if k == 9 else c))
    _, batched = _render(device, red, STATE, True, monkeypatch, renderer=renderer)
    _, plain = _render(device, red, STATE, False, monkeypatch)
    assert np.array_equal(batched, plain)


def test_more_objects_than_a_ring_chunk_keep_their_anchors(device, monkeypatch):
    """1296 compressed meshes (the ring test's grid) through one run.

    Each mesh's quantisation anchor reaches the shader only through its block
    at ``i * stride`` in the run's buffer; a wrong offset moves a quad into
    another quad's cell. Bit-identical to the per-object loop.
    """
    from chimol.render import scene

    rng = np.random.default_rng(5)
    grid, span = 36, 70.0
    step = span / grid
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    objects = []
    for i in range(grid):
        for j in range(grid):
            x0, y0, s = -span / 2 + i * step, -span / 2 + j * step, step * 0.8
            pos = np.array([[x0, y0, 0], [x0 + s, y0, 0], [x0 + s, y0 + s, 0], [x0, y0 + s, 0]],
                           dtype=np.float32)
            colour = np.append(rng.uniform(0.2, 1.0, 3), 1.0).astype(np.float32)
            objects.append(scene.SceneObject(f"q{i}_{j}", scene.Geometry(
                kind="mesh", positions=pos, indices=idx,
                normals=np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32),
                colors=np.tile(colour, (4, 1)), meta={"two_sided": True})))
    packed = _packed(objects)
    renderer, batched = _render(device, packed, STATE, True, monkeypatch)
    run = next(iter(renderer.__dict__["_static_batch_state"].runs.values()))
    assert run.n == grid * grid
    _, plain = _render(device, packed, STATE, False, monkeypatch)
    assert (plain != plain[0, 0]).any(axis=-1).mean() > 0.3
    assert np.array_equal(batched, plain)


def test_blocks_equal_the_per_object_blocks(device):
    """The vectorised blocks are byte-for-byte ``_uniforms`` per object."""
    from chimol.render import static_batch
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    packed = _packed(_objects())
    renderer = WgpuMeshRenderer(64, 64, device=device)
    renderer.render(packed, STATE)
    run = next(iter(renderer.__dict__["_static_batch_state"].runs.values()))
    mvp = view = proj = normal = np.eye(4)
    from chimol.render.lighting import resolve_light_rig

    light = resolve_light_rig(None)
    template = np.frombuffer(renderer._uniforms(
        mvp, view, proj, normal, 10.0, 0.5, (0.1, 0.2, 0.3), False, 1.0, 0.7, False,
        light), dtype=np.float32)
    run.upload(renderer, template, False)
    for i, (_arrays, obj, geom) in enumerate(run.hold):
        kind = renderer.pipeline_for(geom)
        enc = None
        if kind == "mesh":
            enc = renderer._mesh_encode.get(renderer._geometry_signature(geom, kind))
        want = np.frombuffer(renderer._uniforms(
            mvp, view, proj, normal, 10.0, 0.5, (0.1, 0.2, 0.3),
            bool(geom.meta.get("two_sided", False)), 1.0, 0.7,
            bool(geom.meta.get("world_radius", False)), light,
            unlit=bool(geom.meta.get("unlit", False)), mesh_encode=enc), dtype=np.float32)
        assert np.array_equal(run.blocks[i, :want.size].view(np.uint32), want.view(np.uint32)), i
    assert static_batch.MIN_OBJECTS <= run.n
