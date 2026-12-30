"""Multishadow: ambient shadowing from N directions, as a bake.

The owner's ruling keeps the baked occlusion as the performance path; this is
the better bake the PRD asks for beside it -- ``lighting multishadow=N`` (or
``render_mode quality``, N = 64). Like the estimate it replaces it is
computed once per geometry, because ambient shadowing does not depend on the
camera, and it is folded into the colours and the occlusion channel the same
way, so every representation and every backend (the ray tracer reads the same
colours) gets it at no per-frame cost.

The method is the one the PRD describes, from the molecular-graphics
literature on multi-directional ambient occlusion (QuteMol, Tarini et al.
2006): render the scene's spheres from each of N directions spread evenly
over the sphere (a spherical Fibonacci set) into a low-resolution depth map,
then ask of every point -- vertex or atom -- in how many of those maps it is
the front-most surface, weighting each direction by the cosine to its normal.
Here the depth maps are height maps built in compute (`wgsl/multishadow.wgsl`):
a 32-bit ``atomicMax`` per texel, which every WebGPU device has.

Directions go in batches so the maps fit in one buffer (``BATCH`` of
``map_size`` squared texels), and every batch is one command buffer:
clear, splat, test.
"""
from __future__ import annotations

import numpy as np

#: Directions per batch: the maps buffer holds this many.
BATCH = 8
_WG = 64


def fibonacci_directions(n: int) -> np.ndarray:
    """``(n, 3)`` unit vectors spread evenly over the sphere."""
    n = max(int(n), 1)
    k = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * k / n
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _pipelines(dev):
    from emtk.gpu import api as wgpu

    from .compute import WGSL_DIR, _module

    cache = _pipelines.__dict__.setdefault("cache", {})
    hit = cache.get(id(dev))
    if hit is not None:
        return hit
    module = _module(dev, (WGSL_DIR / "multishadow.wgsl").read_text(encoding="utf-8"))
    storage = wgpu.BufferBindingType.read_only_storage
    entries = [{"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {"type": wgpu.BufferBindingType.uniform}}]
    entries += [{"binding": b, "visibility": wgpu.ShaderStage.COMPUTE,
                 "buffer": {"type": storage}} for b in (1, 2, 3, 4)]
    entries += [{"binding": b, "visibility": wgpu.ShaderStage.COMPUTE,
                 "buffer": {"type": wgpu.BufferBindingType.storage}} for b in (5, 6)]
    layout = dev.create_bind_group_layout(entries=entries)
    pipeline_layout = dev.create_pipeline_layout(bind_group_layouts=[layout])
    built = {
        "layout": layout,
        **{name: dev.create_compute_pipeline(
            layout=pipeline_layout, compute={"module": module, "entry_point": name})
           for name in ("cs_clear", "cs_splat", "cs_test")},
    }
    cache[id(dev)] = built
    return built


def _groups(count: int) -> tuple[int, int]:
    """Workgroups ``(x, y)`` for ``count`` invocations of 64, within the 65535 limit."""
    groups = max((int(count) + _WG - 1) // _WG, 1)
    x = min(groups, 65535)
    return x, (groups + x - 1) // x


def multishadow_occlusion(points, normals, centres, radii, *, directions: int = 64,
                          map_size: int = 512, depth_bias: float = 0.01,
                          self_radii=None):
    """Ambient occlusion from ``directions`` shadow maps, or ``None`` without a GPU.

    Parameters
    ----------
    points, normals : array_like
        ``(n, 3)`` where to measure and the outward normal there.
    centres, radii : array_like
        The occluding spheres, ``(m, 3)`` and ``(m,)``.
    directions : int
        How many directions (spherical Fibonacci).
    map_size : int
        Texels per side of each direction's map (ChimeraX's ``msMapSize``).
    depth_bias : float
        As a fraction of the scene's diameter; at least 1.5 texels.
    self_radii : array_like, optional
        ``(n,)``: the points are sphere centres of these radii, and each one
        asks about its own cap toward the light (impostor atoms, beads).

    Returns
    -------
    numpy.ndarray or None
        ``(n,)`` occlusion in ``[0, 1]`` (1 = sees no sky), the convention of
        :func:`chimol.render.compute.occlusion_from_spheres`.
    """
    from emtk.gpu import api as wgpu

    from .compute import device

    dev = device()
    if dev is None:
        return None
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    nrm = np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    ctr = np.ascontiguousarray(centres, dtype=np.float64).reshape(-1, 3)
    rad = np.asarray(radii, dtype=np.float64).reshape(-1)
    n, m = pts.shape[0], ctr.shape[0]
    if n == 0 or m == 0:
        return np.zeros(n, dtype=np.float64)
    lo = np.minimum(ctr.min(axis=0) - rad.max(), pts.min(axis=0))
    hi = np.maximum(ctr.max(axis=0) + rad.max(), pts.max(axis=0))
    centre = (lo + hi) * 0.5
    half = float(np.linalg.norm(hi - lo) * 0.5) + 1e-6
    size = int(max(64, min(int(map_size), 4096)))
    texel = 2.0 * half / size
    bias = max(float(depth_bias) * 2.0 * half, 1.5 * texel)

    pt4 = np.zeros((n, 4), np.float32)
    pt4[:, :3] = pts - centre
    if self_radii is not None:
        pt4[:, 3] = np.asarray(self_radii, dtype=np.float64).reshape(-1)[:n]
    nr4 = np.zeros((n, 4), np.float32)
    length = np.linalg.norm(nrm, axis=1, keepdims=True)
    nr4[:, :3] = np.divide(nrm, np.where(length > 1e-12, length, 1.0))
    sp4 = np.zeros((m, 4), np.float32)
    sp4[:, :3] = ctr - centre
    sp4[:, 3] = rad
    dirs = fibonacci_directions(directions)

    usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
    built = _pipelines(dev)
    spheres = dev.create_buffer_with_data(data=sp4, usage=usage)
    pbuf = dev.create_buffer_with_data(data=pt4, usage=usage)
    nbuf = dev.create_buffer_with_data(data=nr4, usage=usage)
    dbuf = dev.create_buffer(size=BATCH * 16, usage=usage)
    maps = dev.create_buffer(size=BATCH * size * size * 4, usage=wgpu.BufferUsage.STORAGE)
    acc = dev.create_buffer_with_data(
        data=np.zeros((n, 2), np.float32),
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    info = dev.create_buffer(size=48, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
    group = dev.create_bind_group(layout=built["layout"], entries=[
        {"binding": 0, "resource": {"buffer": info, "offset": 0, "size": 48}},
        {"binding": 1, "resource": {"buffer": spheres, "offset": 0, "size": spheres.size}},
        {"binding": 2, "resource": {"buffer": pbuf, "offset": 0, "size": pbuf.size}},
        {"binding": 3, "resource": {"buffer": nbuf, "offset": 0, "size": nbuf.size}},
        {"binding": 4, "resource": {"buffer": dbuf, "offset": 0, "size": dbuf.size}},
        {"binding": 5, "resource": {"buffer": maps, "offset": 0, "size": maps.size}},
        {"binding": 6, "resource": {"buffer": acc, "offset": 0, "size": acc.size}},
    ])
    for start in range(0, len(dirs), BATCH):
        batch = dirs[start:start + BATCH]
        d4 = np.zeros((BATCH, 4), np.float32)
        d4[:len(batch), :3] = batch
        block = bytearray()
        block += np.array([0.0, 0.0, 0.0, half], np.float32).tobytes()
        block += np.array([m, n, size, len(batch)], np.uint32).tobytes()
        block += np.array([bias, texel, 0.0, 0.0], np.float32).tobytes()
        # Written before the submit that reads them: the queue orders the two.
        dev.queue.write_buffer(info, 0, bytes(block))
        dev.queue.write_buffer(dbuf, 0, d4)
        encoder = dev.create_command_encoder()
        cp = encoder.begin_compute_pass()
        cp.set_bind_group(0, group)
        cp.set_pipeline(built["cs_clear"])
        cp.dispatch_workgroups(*_groups(len(batch) * size * size), 1)
        cp.set_pipeline(built["cs_splat"])
        cp.dispatch_workgroups((m + _WG - 1) // _WG, len(batch), 1)
        cp.set_pipeline(built["cs_test"])
        cp.dispatch_workgroups(*_groups(n), 1)
        cp.end()
        dev.queue.submit([encoder.finish()])
    out = np.frombuffer(dev.queue.read_buffer(acc), np.float32).reshape(n, 2)
    lit, total = out[:, 0].astype(np.float64), out[:, 1].astype(np.float64)
    visible = np.divide(lit, total, out=np.ones(n), where=total > 1e-9)
    return np.clip(1.0 - visible, 0.0, 1.0)
