"""Mesh clusters cut and culled on the GPU, drawn indirectly (PRD-129 N3 / G1).

Per mesh above the gate (:mod:`chimol.render.nanite.meshes`): its cluster
records, its DAG indices (the copy source), a destination index buffer sized
for the leaves (no cut can draw more: every group halves), and a
``drawIndexedIndirect`` argument buffer. :meth:`MeshCuller.cull` writes the
frame's parameters, zeroes the index count and dispatches ``cs_mesh_cut``,
one workgroup per cluster; the scene pass then binds ``dst`` as the index
buffer and draws ``args`` -- one indirect draw for the whole mesh.

Why a compacted index buffer and not an indirection the vertex stage reads by
``vertex_index`` (G1 asked to pick by measurement): the copy keeps the mesh
pipeline -- its vertex layout, its section caps, its shading -- unchanged, and
on 3J9M's surface it costs a fraction of a millisecond (PRD-129 "Verified").
"""
from __future__ import annotations

import numpy as np

from .gpu_cull import _INDIRECT, frustum_planes
from .nanite import meshes as nanite_meshes

_PARAMS_BYTES = 6 * 16 + 3 * 16


class MeshCuller:
    """Per-renderer state of the mesh cluster cut."""

    def __init__(self, device, load_source) -> None:
        from emtk.gpu import api as wgpu

        self._wgpu = wgpu
        self.device = device
        self._load = load_source
        self._pipeline = None
        self._objects: dict = {}

    def _kernel(self):
        if self._pipeline is None:
            module = self.device.create_shader_module(code=self._load("mesh_cull.wgsl"))
            self._pipeline = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "cs_mesh_cut"})
        return self._pipeline

    def _state(self, key, dag) -> dict:
        state = self._objects.get(key)
        if state is not None and state["dag"] is dag:
            return state
        wgpu = self._wgpu
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        rec = nanite_meshes.records(dag)
        clusters = self.device.create_buffer_with_data(data=rec, usage=usage)
        src = self.device.create_buffer_with_data(
            data=np.ascontiguousarray(dag.indices, dtype=np.uint32), usage=wgpu.BufferUsage.STORAGE)
        capacity = max(nanite_meshes.leaf_indices(dag), 3)
        dst = self.device.create_buffer(
            size=capacity * 4,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.INDEX)
        args = self.device.create_buffer(
            size=32, usage=usage | wgpu.BufferUsage.COPY_SRC
            | getattr(wgpu.BufferUsage, "INDIRECT", _INDIRECT))
        params = self.device.create_buffer(
            size=_PARAMS_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)

        def whole(buf):
            return {"buffer": buf, "offset": 0, "size": buf.size}

        group = self.device.create_bind_group(
            layout=self._kernel().get_bind_group_layout(0), entries=[
                {"binding": 0, "resource": whole(params)},
                {"binding": 1, "resource": whole(clusters)},
                {"binding": 2, "resource": whole(src)},
                {"binding": 3, "resource": whole(dst)},
                {"binding": 4, "resource": whole(args)},
            ])
        state = {"dag": dag, "clusters": clusters, "src": src, "dst": dst, "args": args,
                 "params": params, "group": group, "k": int(dag.clusters)}
        self._objects[key] = state
        while len(self._objects) > 8:
            self._objects.pop(next(iter(self._objects)))
        return state

    def cull(self, encoder, key, dag, mvp, cut) -> dict:
        """Dispatch the cut and cull of ``dag`` for this frame; returns its state.

        ``cut`` is ``(eye, pixels per unit, orthographic, tau)`` or ``None``
        (frustum only: every leaf on screen).
        """
        state = self._state(key, dag)
        queue = self.device.queue
        b = bytearray()
        b += np.asarray(frustum_planes(mvp), np.float32).tobytes()
        if cut is None:
            b += np.zeros(8, np.float32).tobytes()
        else:
            eye, scale, ortho, tau = cut
            b += np.array([*np.asarray(eye, np.float64)[:3], tau], np.float32).tobytes()
            b += np.array([scale, 1.0 if ortho else 0.0, 1e-4, 1.0], np.float32).tobytes()
        b += np.array([state["k"], 0, 0, 0], np.uint32).tobytes()
        assert len(b) == _PARAMS_BYTES
        queue.write_buffer(state["params"], 0, bytes(b))
        queue.write_buffer(state["args"], 0, np.array([0, 1, 0, 0, 0, 0, 0, 0], np.uint32))
        cp = encoder.begin_compute_pass()
        cp.set_pipeline(self._kernel())
        cp.set_bind_group(0, state["group"])
        k = state["k"]
        x = min(k, 65535)
        cp.dispatch_workgroups(x, (k + x - 1) // x, 1)
        cp.end()
        return state

    def forget(self) -> None:
        self._objects.clear()
