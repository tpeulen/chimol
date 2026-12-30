"""PRD-128 WP16: CPU/driver hygiene keeps the picture.

The uniform blocks moved from one buffer per draw (one ``write_buffer`` each)
into a ring selected by dynamic offsets; index buffers are uploaded once
instead of per frame; layouts and pipelines are the device's, shared by every
renderer on it. Each of those can go wrong silently -- a wrong offset draws a
mesh at another mesh's anchor -- so these assert on rendered pixels.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

STATE = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -120.0, 0.0, 0.0, 0.0, 60.0, 200.0, 45.0]
GRID = 36  # 36 x 36 = 1296 meshes: more than one ring chunk (1024 blocks)


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def _quads():
    """``GRID**2`` small coloured quads on a plane facing the camera."""
    rng = np.random.default_rng(5)
    span = 70.0
    step = span / GRID
    out = []
    for i in range(GRID):
        for j in range(GRID):
            x0, y0 = -span / 2 + i * step, -span / 2 + j * step
            s = step * 0.8
            pos = np.array([[x0, y0, 0], [x0 + s, y0, 0], [x0 + s, y0 + s, 0], [x0, y0 + s, 0]],
                           dtype=np.float32)
            colour = np.append(rng.uniform(0.2, 1.0, 3), 1.0).astype(np.float32)
            out.append((pos, colour))
    return out


def _scene(quads, merged: bool):
    from chimol.render import pack, scene

    def mesh(pos, idx, col):
        return scene.Geometry(
            kind="mesh", positions=pos, indices=idx,
            normals=np.tile([[0.0, 0.0, 1.0]], (len(pos), 1)).astype(np.float32),
            colors=col, meta={"two_sided": True})

    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    if merged:
        pos = np.concatenate([q[0] for q in quads])
        col = np.concatenate([np.tile(q[1], (4, 1)) for q in quads])
        ind = np.concatenate([idx + 4 * k for k in range(len(quads))]).astype(np.uint32)
        objects = [scene.SceneObject("all", mesh(pos, ind, col))]
    else:
        objects = [scene.SceneObject(f"q{k}", mesh(q[0], idx, np.tile(q[1], (4, 1))))
                   for k, q in enumerate(quads)]
    return pack.pack_scene(scene.Scene(objects=objects, center=(0.0, 0.0, 0.0), radius=50.0))


def test_more_draws_than_a_ring_chunk_each_get_their_own_block(device, monkeypatch):
    """1296 meshes, one draw each, match the same quads drawn as one mesh.

    Every mesh is compressed against its own anchor, which reaches the shader
    only through its uniform block: a draw bound at another draw's offset
    puts its quad in another quad's cell. The per-object draw loop is the
    subject here, so PRD-129 G2's static batch (which would take these 1296
    plain meshes into one render bundle and its own buffer) is turned off;
    ``tests/test_static_batch.py`` runs the same scene through the batch.
    """
    from chimol.render import static_batch
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    monkeypatch.setattr(static_batch, "ENABLED", False)

    quads = _quads()
    renderer = WgpuMeshRenderer(480, 480, device=device)
    split = renderer.render(_scene(quads, merged=False), STATE, depth_cue={"enabled": False})
    assert len(renderer._ring_chunks) >= 2, "the frame must cross a ring chunk"
    merged = WgpuMeshRenderer(480, 480, device=device).render(
        _scene(quads, merged=True), STATE, depth_cue={"enabled": False})
    background = split[0, 0]
    assert (split != background).any(axis=-1).mean() > 0.3, "control: the quads draw"
    diff = np.abs(split.astype(int) - merged.astype(int)).max(axis=-1) > 2
    # Quantisation against 1296 anchors vs one moves an edge by a pixel at
    # most, which leaves thin lines of difference. A quad drawn with another
    # draw's block leaves a whole cell: any 3x3 patch that differs entirely.
    core = diff[1:-1, 1:-1].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            core &= diff[1 + dy:diff.shape[0] - 1 + dy, 1 + dx:diff.shape[1] - 1 + dx]
    assert not core.any(), f"{int(core.sum())} pixels sit in solid patches of difference"
    assert diff.mean() < 0.01


def test_index_buffers_are_uploaded_once(device):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    quads = _quads()[:4]
    packed = _scene(quads, merged=True)
    renderer = WgpuMeshRenderer(160, 160, device=device)
    first = renderer.render(packed, STATE)
    held = dict(renderer._index_cache)
    second = renderer.render(packed, STATE)
    assert np.array_equal(first, second)
    assert (first != first[0, 0]).any()
    assert len(held) == 1
    assert all(renderer._index_cache[k][1] is held[k][1] for k in held), \
        "the second frame re-uploaded the indices"


def test_renderers_on_one_device_share_their_pipelines(device):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    a = WgpuMeshRenderer(160, 120, device=device)
    b = WgpuMeshRenderer(320, 240, device=device)
    assert a._pipelines is b._pipelines and a._bind_layout is b._bind_layout
    packed = _scene(_quads()[:9], merged=False)
    image_b = b.render(packed, STATE)
    image_c = WgpuMeshRenderer(320, 240, device=device).render(packed, STATE)
    assert np.array_equal(image_b, image_c)
    assert a.warm_pipelines().keys() >= {"silhouette", "hiz"}
