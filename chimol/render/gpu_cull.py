"""GPU-driven cluster culling with two-phase HiZ and indirect draws.

What the renderer gets
----------------------
For an opaque impostor object with a cluster table (`render/cluster.py`: Morton
runs of at most 256 atoms, each with a bounding sphere), the frame becomes:

1. :meth:`GpuCuller.phase1` -- a compute pass, before the scene pass: every
   cluster is tested against this frame's frustum and against *last* frame's
   depth pyramid (with last frame's camera). Survivors' rows are copied into a
   compacted vertex buffer and their atom count accumulates in an indirect
   draw's ``instance_count``; the occluded are listed for phase 2.
2. the scene pass draws the compacted rows with **one** ``draw_indirect``;
3. :meth:`GpuCuller.build_pyramid` -- the depth so far, reduced to a
   farthest-depth mip chain (``hiz_pyramid.wgsl``);
4. :meth:`GpuCuller.phase2` -- the deferred clusters, re-tested against this
   frame's pyramid; the wrongly hidden ones go into a second compacted buffer
   and a second ``draw_indirect`` in a continuation pass.

No CPU readback: the counts never leave the GPU. ``first_instance`` is always
0, so the optional ``indirect-first-instance`` feature is not needed.

Gated by :func:`eligible`: below :data:`MIN_ATOMS` atoms the compute passes
and the pyramid cost more than they save (the VTK HZB measurement the PRD
cites was a net loss at 10M triangles), so a small structure keeps the plain
draw and pays nothing. ``CHIMOL_GPU_CULL=0`` turns the path off entirely.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

#: Below this many atoms an object is drawn plainly (one ordinary draw).
MIN_ATOMS = int(os.environ.get("CHIMOL_GPU_CULL_MIN", "50000"))
#: Kill switch: ``CHIMOL_GPU_CULL=0``.
ENABLED = os.environ.get("CHIMOL_GPU_CULL", "1") != "0"

_PARAMS_BYTES = 272   # + lodp, lodq (PRD-129 N1)
_LEVEL_BYTES = 32

# WebGPU spec values emtk's enum table does not name.
_INDIRECT = 0x100


def eligible(geom, kind: str, mode: str) -> bool:
    """Whether ``geom`` drawn by ``kind`` in ``mode`` takes the GPU-culled path."""
    if not ENABLED or kind not in ("impostor", "impostor_instanced") or mode != "opaque":
        return False
    if geom.cluster is None:
        return False
    if not bool(geom.meta.get("world_radius", False)):
        return False   # pixel-sized glyphs: the table's radii are not theirs
    copies = getattr(geom, "instance_count", 1) if kind == "impostor_instanced" else 1
    if kind == "impostor" and getattr(geom, "instance_transforms", None) is not None:
        return False
    return int(geom.vertex_count) * int(copies) >= MIN_ATOMS


def frustum_planes(mvp: np.ndarray) -> np.ndarray:
    """Six normalised planes ``(n, d)`` of ``mvp``'s frustum, inside if ``n.x + d >= 0``.

    WebGPU clip space: ``-w <= x, y <= w`` and ``0 <= z <= w``. Both depth
    planes are taken, so the result holds for Reversed-Z as well.
    """
    m = np.asarray(mvp, dtype=np.float64)
    r0, r1, r2, r3 = m[0], m[1], m[2], m[3]
    planes = np.stack([r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2])
    norms = np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    return (planes / np.maximum(norms, 1e-12)).astype(np.float32)


def pyramid_levels(width: int, height: int) -> list[tuple[int, int]]:
    """Level dimensions: half the target (rounded up), halving down to 1x1."""
    w, h = max((width + 1) // 2, 1), max((height + 1) // 2, 1)
    dims = [(w, h)]
    while w > 1 or h > 1:
        w, h = max((w + 1) // 2, 1), max((h + 1) // 2, 1)
        dims.append((w, h))
    return dims


#: Rows per GPU cull cluster. The pack-time runs (`render/cluster.py`) hold
#: up to 256 and suit a CPU test; for an occlusion test they are too loose --
#: on the 186k-bead virion their median bounding radius was 9 bead radii, the
#: screen rectangles reached the silhouette, and phase 1 hid 3k of 186k beads.
#: Cutting the same Morton order into runs of 64 keeps them contiguous in the
#: cached buffer and halves their size.
CLUSTER_ROWS = int(os.environ.get("CHIMOL_GPU_CULL_ROWS", "64"))


def cull_clusters(geom, rows: int = CLUSTER_ROWS) -> np.ndarray:
    """``(k, 8)`` float32 cluster records for ``geom``'s cached row order.

    Each record is ``(cx, cy, cz, r)`` -- a sphere bounding every drawn sphere
    of the run -- then ``first, count`` as uint32 bits. The rows are the
    cached vertex buffer's order, i.e. ``positions[perm]`` with ``perm`` the
    pack-time Morton permutation, cut every ``rows`` rows.
    """
    perm = np.asarray(geom.cluster[0], dtype=np.intp)
    pts = np.asarray(geom.positions, dtype=np.float64)[perm]
    n = int(pts.shape[0])
    radii = getattr(geom, "radii", None)
    rad = (np.asarray(radii, dtype=np.float64).reshape(-1)[perm]
           if radii is not None else np.zeros(n))
    starts = np.arange(0, n, max(int(rows), 1), dtype=np.intp)
    counts = np.diff(np.append(starts, n))
    centres = np.add.reduceat(pts, starts, axis=0) / counts[:, None]
    owner = np.repeat(np.arange(len(starts), dtype=np.intp), counts)
    reach = np.linalg.norm(pts - centres[owner], axis=1) + rad
    radius = np.maximum.reduceat(reach, starts)
    packed = np.zeros((len(starts), 8), dtype=np.float32)
    packed[:, 0:3] = centres
    packed[:, 3] = radius
    bits = packed.view(np.uint32)
    bits[:, 4] = starts.astype(np.uint32)
    bits[:, 5] = counts.astype(np.uint32)
    return packed


def _mat(m) -> bytes:
    # WGSL matrices are column-major; numpy is row-major.
    return np.ascontiguousarray(np.asarray(m, np.float32).T).tobytes()


class GpuCuller:
    """Per-renderer state of the GPU culling path."""

    def __init__(self, device, load_source) -> None:
        from emtk.gpu import api as wgpu

        self._wgpu = wgpu
        self.device = device
        self._load = load_source
        self._cull = None        # (phase1 pipeline, phase2 pipeline)
        self._reduce = None      # (from-depth pipeline, down pipeline)
        #: Two pyramids, ping-ponged: phase 1 reads last frame's while this
        #: frame's is being built for phase 2 (and for the next frame).
        self._pyramids: list = []
        self._pyramid_key = None
        self._current = 0
        #: What the last *built* pyramid was rendered with: (mvp, viewport, size).
        self._last: Optional[tuple] = None
        self._objects: dict = {}
        self.reversed_z = True

    # -- pipelines -------------------------------------------------------
    def _pipelines(self):
        if self._cull is None:
            module = self.device.create_shader_module(code=self._load("gpu_cull.wgsl"))
            self._cull = {
                entry: self.device.create_compute_pipeline(
                    layout="auto", compute={"module": module, "entry_point": entry})
                for entry in ("cs_phase1", "cs_phase2", "cs_inst_phase1", "cs_inst_phase2")}
            module = self.device.create_shader_module(code=self._load("hiz_pyramid.wgsl"))
            self._reduce = tuple(
                self.device.create_compute_pipeline(
                    layout="auto", compute={"module": module, "entry_point": entry})
                for entry in ("cs_from_depth", "cs_down"))
        return self._cull, self._reduce

    # -- the pyramid -----------------------------------------------------
    def _ensure_capacity(self, capacity) -> None:
        """Two pyramid buffers big enough for a frame of ``capacity`` pixels.

        Sized for the surface, not for the frame: under dynamic resolution
        the frame's size changes with the controller, and a
        pyramid reallocated on every change also threw away the prediction
        phase 1 culls with -- measured as +4-7 ms per frame on the 186k scene
        when the scale alternated.
        """
        key = (int(capacity[0]), int(capacity[1]))
        if self._pyramid_key == key:
            return
        wgpu = self._wgpu
        total = sum(w * h for w, h in pyramid_levels(*key))
        self._pyramids = [
            self.device.create_buffer(
                size=max(total * 4, 16),
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
            for _ in range(2)]
        #: What each buffer holds: (level dims, frame size), or None.
        self._built = [None, None]
        self._pyramid_key = key
        self._last = None
        for state in self._objects.values():
            state["groups"] = {}

    def _levels_for(self, size):
        """The per-level uniforms of a pyramid of a ``size`` frame (cached)."""
        cache = self.__dict__.setdefault("_level_cache", {})
        key = (int(size[0]), int(size[1]))
        hit = cache.get(key)
        if hit is not None:
            return hit
        wgpu = self._wgpu
        dims = pyramid_levels(*key)
        levels = []
        offset, src, src_off = 0, key, 0
        for w, h in dims:
            block = np.zeros(8, dtype=np.uint32)
            block[0:2] = src
            block[2:4] = (w, h)
            block[4] = src_off
            block[5] = offset
            block[6] = 1 if self.reversed_z else 0
            levels.append((self.device.create_buffer_with_data(
                data=block, usage=wgpu.BufferUsage.UNIFORM), (w, h)))
            src, src_off = (w, h), offset
            offset += w * h
        if len(cache) >= 8:
            cache.pop(next(iter(cache)))
        cache[key] = (levels, dims)
        return cache[key]

    def build_pyramid(self, encoder, depth_texture, size) -> None:
        """Reduce the top-left ``size`` of ``depth_texture`` into this frame's pyramid."""
        _cull, (from_depth, down) = self._pipelines()
        levels, dims = self._levels_for(size)
        target = self._pyramids[self._current]
        depth_view = depth_texture.create_view()
        cp = encoder.begin_compute_pass()
        for index, (buf, (w, h)) in enumerate(levels):
            pipeline = from_depth if index == 0 else down
            entries = [{"binding": 0, "resource": {"buffer": buf, "offset": 0, "size": _LEVEL_BYTES}}]
            if index == 0:
                entries.append({"binding": 1, "resource": depth_view})
            entries.append({"binding": 2, "resource": {"buffer": target, "offset": 0,
                                                       "size": target.size}})
            group = self.device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0), entries=entries)
            cp.set_pipeline(pipeline)
            cp.set_bind_group(0, group)
            cp.dispatch_workgroups((w + 7) // 8, (h + 7) // 8, 1)
        cp.end()
        self._built[self._current] = (dims, (int(size[0]), int(size[1])))

    # -- per object ------------------------------------------------------
    def _state(self, key, geom, source, row_bytes: int, *, copies: int = 0,
               hierarchy=None) -> dict:
        """Buffers for one culled object, kept while its geometry is the same.

        ``source`` is the cached vertex buffer (rows are copied out of it) or,
        for an instanced object (``copies > 0``), the placements buffer (ids
        are written instead of rows). ``hierarchy`` (PRD-129 N1,
        ``nanite.atoms.AtomHierarchy``) replaces the leaf-only cluster table
        with every level's clusters and their LOD records; ``geom`` is then
        its extended geometry, whose rows hold every level.
        """
        state = self._objects.get(key)
        if state is not None and state["geom"] is geom and state["src"] is source:
            return state
        wgpu = self._wgpu
        if hierarchy is not None:
            packed = hierarchy.clusters
            lod = hierarchy.lod
        else:
            packed = cull_clusters(geom)
            lod = np.zeros((1, 12), dtype=np.float32)   # bound, never read
        k = int(packed.shape[0])
        n_rows = int(geom.vertex_count)
        instanced = copies > 0
        usage_out = wgpu.BufferUsage.STORAGE | (0 if instanced else wgpu.BufferUsage.VERTEX)
        out_bytes = (copies * n_rows * 4) if instanced else (n_rows * row_bytes)
        args_usage = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
                      | wgpu.BufferUsage.COPY_SRC
                      | getattr(wgpu.BufferUsage, "INDIRECT", _INDIRECT))
        state = {
            "geom": geom, "src": source, "k": k, "instanced": instanced,
            "copies": max(int(copies), 1), "atoms": n_rows,
            "words": row_bytes // 4,
            "clusters": self.device.create_buffer_with_data(
                data=packed, usage=wgpu.BufferUsage.STORAGE),
            "lod": self.device.create_buffer_with_data(
                data=np.ascontiguousarray(lod, dtype=np.float32), usage=wgpu.BufferUsage.STORAGE),
            "nanite": hierarchy is not None,
            "out": [self.device.create_buffer(size=max(out_bytes, 16), usage=usage_out)
                    for _ in range(2)],
            "args": [self.device.create_buffer(size=16, usage=args_usage) for _ in range(2)],
            "deferred": self.device.create_buffer(
                size=16 + 4 * max(k * max(int(copies), 1), 1),
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
                | wgpu.BufferUsage.COPY_SRC),
            "params": [self.device.create_buffer(
                size=_PARAMS_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
                for _ in range(2)],
            "groups": {},
        }
        if instanced:
            state["perm"] = self.device.create_buffer_with_data(
                data=np.ascontiguousarray(geom.cluster[0], dtype=np.uint32),
                usage=wgpu.BufferUsage.STORAGE)
        self._objects[key] = state
        while len(self._objects) > 16:
            self._objects.pop(next(iter(self._objects)))
        return state

    def _params(self, state, mvp_pyr, planes, viewport, size, valid: bool, phase,
                levels, cut=None) -> bytes:
        dims = levels[0] if levels else (1, 1)
        b = bytearray()
        b += _mat(mvp_pyr)
        b += np.asarray(planes, np.float32).tobytes()
        b += np.asarray(viewport, np.float32).tobytes()
        b += np.array([size[0], size[1], 0, 0], np.float32).tobytes()
        b += np.array([dims[0], dims[1], len(levels), 1 if valid else 0],
                      np.uint32).tobytes()
        b += np.array([state["k"], state["words"], 1 if self.reversed_z else 0, phase],
                      np.uint32).tobytes()
        b += np.array([state["copies"] if state["instanced"] else 0, state["atoms"], 0, 0],
                      np.uint32).tobytes()
        # PRD-129 N1: ``cut`` = (eye, pixels per unit, orthographic, tau).
        if cut is not None and state.get("nanite"):
            eye, scale, ortho, tau = cut
            b += np.array([*np.asarray(eye, np.float64)[:3], tau], np.float32).tobytes()
            b += np.array([scale, 1.0 if ortho else 0.0, 1e-4, 1.0], np.float32).tobytes()
        else:
            b += np.zeros(8, np.float32).tobytes()
        assert len(b) == _PARAMS_BYTES
        return bytes(b)

    def _pipeline_for(self, state, phase: int):
        cull, _ = self._pipelines()
        prefix = "cs_inst_phase" if state["instanced"] else "cs_phase"
        return cull[f"{prefix}{phase}"]

    def _group(self, state, phase: int, pyramid_index: int):
        key = (phase, pyramid_index)
        group = state["groups"].get(key)
        if group is None:
            pipeline = self._pipeline_for(state, phase)
            pyramid = self._pyramids[pyramid_index]

            def whole(buf):
                return {"buffer": buf, "offset": 0, "size": buf.size}

            entries = [
                {"binding": 0, "resource": whole(state["params"][phase - 1])},
                {"binding": 1, "resource": whole(state["clusters"])},
                {"binding": 3, "resource": whole(state["out"][phase - 1])},
                {"binding": 4, "resource": whole(state["args"][phase - 1])},
                {"binding": 5, "resource": whole(state["deferred"])},
                {"binding": 6, "resource": whole(pyramid)},
            ]
            if state["instanced"]:
                entries += [{"binding": 7, "resource": whole(state["perm"])},
                            {"binding": 8, "resource": whole(state["src"])}]
            else:
                entries.append({"binding": 2, "resource": whole(state["src"])})
            if phase == 1:
                entries.append({"binding": 13, "resource": whole(state["lod"])})
            group = self.device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0), entries=entries)
            state["groups"][key] = group
        return group

    @staticmethod
    def _dispatch(cp, k: int) -> None:
        x = min(k, 65535)
        y = (k + x - 1) // x
        cp.dispatch_workgroups(max(x, 1), max(y, 1), 1)

    def begin_frame(self, size, capacity=None) -> None:
        """Make room for this frame's pyramid (``capacity``: the surface size)."""
        self._pipelines()
        self._ensure_capacity(capacity if capacity is not None else size)

    def phase1(self, encoder, key, geom, source_buffer, row_bytes, mvp, viewport, size,
               vertices_per_instance: int = 6, *, copies: int = 0,
               hierarchy=None, cut=None) -> dict:
        """Cull against the frustum and last frame's pyramid; returns the state.

        ``copies > 0`` culls an instanced object: ``source_buffer`` is then its
        placements buffer and the output is ``copy * atoms + atom`` ids.
        ``hierarchy`` and ``cut`` (PRD-129 N1): the object's cluster
        hierarchy, and ``(eye, pixels per unit, orthographic, tau)`` -- each
        cluster is first tested against the Nanite cut, then as before.
        """
        state = self._state(key, geom, source_buffer, row_bytes, copies=copies,
                            hierarchy=hierarchy)
        queue = self.device.queue
        for args in state["args"]:
            queue.write_buffer(args, 0, np.array([vertices_per_instance, 0, 0, 0], np.uint32))
        queue.write_buffer(state["deferred"], 0, np.zeros(4, np.uint32))
        planes = frustum_planes(mvp)
        # Phase 1 tests against last frame's pyramid in last frame's terms:
        # its camera, its viewport, its size -- which may differ from this
        # frame's under dynamic resolution, and that is fine.
        last = self._last
        built = self._built[1 - self._current] if self._built else None
        valid = last is not None and built is not None
        if valid:
            mvp_pyr, view_pyr = last[0], last[1]
            levels_pyr, size_pyr = built
        else:
            mvp_pyr, view_pyr, levels_pyr, size_pyr = mvp, viewport, pyramid_levels(*size), size
        queue.write_buffer(state["params"][0], 0, self._params(
            state, mvp_pyr, planes, view_pyr, size_pyr, valid, 1, levels_pyr, cut))
        queue.write_buffer(state["params"][1], 0, self._params(
            state, mvp, planes, viewport, size, True, 2, pyramid_levels(*size)))
        cp = encoder.begin_compute_pass()
        cp.set_pipeline(self._pipeline_for(state, 1))
        cp.set_bind_group(0, self._group(state, 1, 1 - self._current))
        self._dispatch(cp, state["k"] * state["copies"])
        cp.end()
        return state

    def phase2(self, encoder, state) -> None:
        """Re-test the deferred clusters against this frame's pyramid."""
        cp = encoder.begin_compute_pass()
        cp.set_pipeline(self._pipeline_for(state, 2))
        cp.set_bind_group(0, self._group(state, 2, self._current))
        self._dispatch(cp, state["k"] * state["copies"])
        cp.end()

    def end_frame(self, mvp, viewport, size) -> None:
        """Keep this frame's pyramid and camera as the next frame's prediction."""
        self._last = (np.asarray(mvp, np.float32).copy(), tuple(float(v) for v in viewport),
                      (int(size[0]), int(size[1])))
        self._current = 1 - self._current

    def forget(self) -> None:
        """Drop the prediction (a jump cut, a scene change)."""
        self._last = None

    def clear(self) -> None:
        """Drop the buffers of every object, and the prediction."""
        self._objects.clear()
        self.forget()
