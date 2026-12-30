"""Static batches: many small objects drawn from one render bundle (PRD-129 G2).

The problem
-----------
A frame of 500 small objects (500 copies of a ligand, a crowded scene of
fragments) cost ~30 ms of Python against ~1.3 ms of GPU work: per object the
uniform block was built field by field (``_uniforms``, ~20 ``np.array`` calls),
its bounding box projected on its own (``_cull_clip``), and four or five
native calls issued (``set_pipeline``, ``set_bind_group``,
``set_vertex_buffer``, ``draw``). In the page every one of those is a
Python-to-JavaScript crossing as well.

What this does
--------------
A *run* is a stretch of consecutive opaque, plain draws in the frame's draw
order (no GPU cull, no visibility buffer, no per-copy transform, no material
of its own, no plane of its own) at least :data:`MIN_OBJECTS` long. For a run:

- **Uniforms, vectorised.** One block is built for the frame with the run's
  shared values (camera, light, fog, global section planes); the few fields
  that differ per object -- ``two_sided``, ``world_radius``, ``unlit`` and the
  mesh compression anchor -- are written into a ``(n, stride)`` array in one
  go, which goes up with **one** ``write_buffer`` into the run's own uniform
  buffer. The blocks are bit-identical to what ``_uniforms`` builds per
  object (asserted by ``tests/test_static_batch.py``).
- **Frustum cull, vectorised.** The run's inflated boxes are cached as one
  ``(n, 8, 4)`` array and projected with one matmul; the rule is the
  per-object one (``_cull_clip``): culled only when wholly to one side of the
  viewport with no corner at or behind the eye.
- **One render bundle.** The draws of the visible objects are recorded once
  into a ``GPURenderBundle`` (each binding its block by a dynamic offset into
  the run's buffer) and replayed with ``execute_bundles`` while the run and
  its visible set are unchanged -- the camera moving only rewrites the
  uniform buffer. A different visible set, or any object whose arrays changed
  (the scene builder replaces arrays, it never writes in place: see
  ``_geometry_signature``), records a new bundle.

The picture is unchanged by construction: the same pipelines, buffers, blocks
and draw order. ``CHIMOL_BUNDLE=0`` turns the path off; below
:data:`MIN_OBJECTS` it is never taken, so small scenes pay nothing.
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np

#: A run shorter than this is drawn object by object (no buffer, no bundle).
MIN_OBJECTS = int(os.environ.get("CHIMOL_BUNDLE_MIN", "16"))
#: Kill switch: ``CHIMOL_BUNDLE=0``.
ENABLED = os.environ.get("CHIMOL_BUNDLE", "1") != "0"

#: Float offsets of the per-object fields in a uniform block (see
#: ``WgpuMeshRenderer._uniforms``): four matrices (64 floats), light, fill,
#: fog, rig, shininess, then ``[two_sided, opacity, point_scale,
#: world_radius]``, the Gaussian vec4 whose ``w`` is ``unlit``, and the mesh
#: anchor/scale.
_TWO_SIDED, _WORLD_RADIUS, _UNLIT, _MESH_ENCODE = 84, 87, 91, 92

#: Runs remembered per renderer (a scene usually has one or two).
_CACHE_RUNS = 8


def _arrays(geom):
    """The arrays whose identity says a geometry's buffers are unchanged."""
    return (geom.positions, geom.colors, geom.radii, geom.normals, geom.indices,
            geom.occlusion if hasattr(geom, "occlusion") else None)


def entry_key(obj, kind: str, pipe_kind: str) -> tuple:
    """What must be unchanged for a recorded draw of ``obj`` to be reused.

    Array *identities*: the scene builder replaces arrays rather than
    mutating them (the vertex cache's own rule). The run keeps the arrays
    alive, so an identity cannot be recycled while the key is held.
    """
    geom = obj.geometry
    meta = geom.meta
    return (id(obj), id(geom), kind, pipe_kind,
            *(id(a) for a in _arrays(geom)),
            meta.get("size"), bool(meta.get("world_radius", False)),
            bool(meta.get("two_sided", False)), bool(meta.get("unlit", False)))


class _Run:
    """One cached run: its uniform buffer, boxes, per-object fields and bundles."""

    def __init__(self, renderer, entries, keys) -> None:
        wgpu = renderer._wgpu
        device = renderer.device
        self.keys = keys
        self.n = len(entries)
        # Hold the geometries' arrays: the key is their identities.
        self.hold = [(_arrays(obj.geometry), obj, obj.geometry) for obj, *_ in entries]
        self.stride = renderer.UNIFORM_STRIDE
        self.buffer = device.create_buffer(
            size=self.n * self.stride,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.group = device.create_bind_group(
            layout=renderer._bind_layout,
            entries=[{"binding": 0, "resource": {
                "buffer": self.buffer, "offset": 0,
                "size": renderer.UNIFORM_FLOATS * 4}}])
        floats = self.stride // 4
        self.blocks = np.zeros((self.n, floats), dtype=np.float32)
        # Per-object fields: the object's own flags (OR-ed with the frame's
        # two-sided flag each frame) and its mesh anchor.
        self.two_sided = np.zeros(self.n, dtype=bool)
        self.fields = np.zeros((self.n, 6), dtype=np.float32)   # wr, unlit, anchor xyz, scale
        corners = np.ones((self.n, 8, 4), dtype=np.float32)
        self.draws = []   # (pipeline, vbo, ibo, kind, count, instances, vertices)
        from .pipelines import PIPELINES  # noqa: PLC0415

        for i, (obj, kind, pipe_kind, mode) in enumerate(entries):
            geom = obj.geometry
            meta = geom.meta
            self.two_sided[i] = bool(meta.get("two_sided", False))
            self.fields[i, 0] = 1.0 if meta.get("world_radius", False) else 0.0
            self.fields[i, 1] = 1.0 if meta.get("unlit", False) else 0.0
            if kind in ("mesh", "mesh_instanced"):
                renderer._vertex_buffer(geom, kind)   # fills `_mesh_encode`
                enc = renderer._mesh_encode.get(renderer._geometry_signature(geom, kind))
                if enc is not None and enc[0] is not None:
                    self.fields[i, 2:5] = np.asarray(enc[0], dtype=np.float32)[:3]
                    self.fields[i, 5] = float(enc[1])
            lo, hi, grow = renderer._geometry_bounds(geom)
            lo = np.asarray(lo, dtype=np.float32) - grow
            hi = np.asarray(hi, dtype=np.float32) + grow
            for c in range(8):
                corners[i, c, 0] = hi[0] if c & 1 else lo[0]
                corners[i, c, 1] = hi[1] if c & 2 else lo[1]
                corners[i, c, 2] = hi[2] if c & 4 else lo[2]
            spec = PIPELINES.get(kind)
            rule = spec.draw
            vbo = renderer._vertex_buffer(geom, kind) if spec.attributes else renderer._dummy_buffer()
            pipeline = renderer._pipeline(pipe_kind, mode)
            if rule.mode == "instanced":
                self.draws.append((pipeline, vbo, None, kind,
                                   rule.vertices_per_instance, rule.instance_count(geom)))
            elif rule.mode == "vertex_list":
                self.draws.append((pipeline, vbo, None, kind, rule.vertex_count(geom), 1))
            else:
                self.draws.append((pipeline, vbo, renderer._index_buffer(geom), kind,
                                   int(geom.indices.size), 1))
        self.corners = corners.reshape(self.n * 8, 4)
        self.bundles: OrderedDict = OrderedDict()

    def visible(self, mvp: np.ndarray) -> np.ndarray:
        """Which objects are not provably off-frustum (``_cull_clip``'s rule)."""
        if os.environ.get("CHIMOL_CULL", "1") == "0":
            return np.ones(self.n, dtype=bool)
        clip = (self.corners @ np.asarray(mvp, dtype=np.float32).T).reshape(self.n, 8, 4)
        ws = clip[:, :, 3]
        behind = (ws <= 1e-6).any(axis=1)
        safe = np.where(ws <= 1e-6, 1.0, ws)
        ndc = clip[:, :, :2] / safe[:, :, None]
        off = ((ndc[:, :, 0].min(axis=1) > 1.0) | (ndc[:, :, 0].max(axis=1) < -1.0)
               | (ndc[:, :, 1].min(axis=1) > 1.0) | (ndc[:, :, 1].max(axis=1) < -1.0))
        return behind | ~off

    def bundle(self, renderer, mask: np.ndarray):
        """The recorded draws of the visible objects, recorded on first use."""
        key = mask.tobytes()
        hit = self.bundles.get(key)
        if hit is not None:
            self.bundles.move_to_end(key)
            return hit
        wgpu = renderer._wgpu
        enc = renderer.device.create_render_bundle_encoder(
            color_formats=[renderer.format],
            depth_stencil_format=wgpu.TextureFormat.depth24plus)
        current = None
        for i in np.flatnonzero(mask):
            pipeline, vbo, ibo, _kind, count, instances = self.draws[int(i)]
            if pipeline is not current:
                enc.set_pipeline(pipeline)
                current = pipeline
            enc.set_bind_group(0, self.group, [int(i) * self.stride])
            enc.set_vertex_buffer(0, vbo)
            if ibo is not None:
                enc.set_index_buffer(ibo, wgpu.IndexFormat.uint32)
                enc.draw_indexed(count, 1, 0, 0, 0)
            else:
                enc.draw(count, instances, 0, 0)
        bundle = enc.finish()
        self.bundles[key] = bundle
        while len(self.bundles) > 4:
            self.bundles.popitem(last=False)
        return bundle

    def upload(self, renderer, template: np.ndarray, two_sided: bool) -> None:
        """Write every object's block: the frame's template plus its own fields."""
        blocks = self.blocks
        width = template.shape[0]
        blocks[:, :width] = template[None, :]
        blocks[:, _TWO_SIDED] = (self.two_sided | bool(two_sided)).astype(np.float32)
        blocks[:, _WORLD_RADIUS] = self.fields[:, 0]
        blocks[:, _UNLIT] = self.fields[:, 1]
        blocks[:, _MESH_ENCODE:_MESH_ENCODE + 4] = self.fields[:, 2:6]
        renderer.device.queue.write_buffer(self.buffer, 0, blocks)


class StaticBatches:
    """The runs a renderer has drawn recently, keyed on their entries."""

    def __init__(self) -> None:
        self.runs: OrderedDict = OrderedDict()

    def clear(self) -> None:
        self.runs.clear()

    def run(self, renderer, entries) -> _Run:
        """The cached run for ``entries`` (``(obj, kind, pipe_kind, mode)``)."""
        keys = tuple(entry_key(obj, kind, pipe_kind) for obj, kind, pipe_kind, _m in entries)
        hit = self.runs.get(keys)
        if hit is not None:
            self.runs.move_to_end(keys)
            return hit
        run = _Run(renderer, entries, keys)
        self.runs[keys] = run
        while len(self.runs) > _CACHE_RUNS:
            self.runs.popitem(last=False)
        return run

    def draw(self, renderer, rp, entries, *, mvp, template: np.ndarray,
             two_sided: bool) -> int:
        """Draw a run into ``rp``; returns how many objects were drawn.

        ``template`` is the frame's uniform block for this run's shared values
        (``_uniforms`` with the per-object fields at their defaults).
        Executing a bundle resets the pass's pipeline and bindings, so the
        caller re-sets them for whatever it draws next.
        """
        run = self.run(renderer, entries)
        mask = run.visible(mvp)
        run.upload(renderer, template, two_sided)
        drawn = int(mask.sum())
        if drawn:
            rp.execute_bundles([run.bundle(renderer, mask)])
        stats = renderer.stats
        for i in np.flatnonzero(mask):
            _p, _v, _i, kind, count, instances = run.draws[int(i)]
            if _i is not None:
                stats.draw(kind, 1, count)
            else:
                stats.draw(kind, instances, count)
        stats.count("bundled_objects", drawn)
        return drawn


def eligible(renderer, obj, kind: str, pipe_kind: str, mode: str, copy_m,
             *, culled, vis_binds, clip_for_obj) -> bool:
    """Whether one draw entry may join a static run.

    Opaque, plain, one draw per object: no GPU cull or visibility buffer (they
    draw indirectly), no per-copy transform, no material lighting of its own
    (its block would differ in more than the per-object fields), no section
    plane of its own, and none of the special draw paths (wide lines, the
    instanced impostor and mesh paths, the streaming and per-run CPU culls).
    """
    if copy_m is not None or mode != "opaque":
        return False
    if id(obj) in culled or id(obj) in vis_binds:
        return False
    if kind in ("line_wide", "impostor_instanced", "mesh_instanced"):
        return False
    if getattr(getattr(obj, "material", None), "lighting", None):
        return False
    if clip_for_obj:
        return False
    from .pipelines import PIPELINES  # noqa: PLC0415

    spec = PIPELINES.get(kind)
    if spec is None or spec.draw.mode == "instanced_indexed":
        return False
    geom = obj.geometry
    if spec.draw.mode == "instanced" and geom.cluster is not None and (
            os.environ.get("CHIMOL_STREAM", "0").startswith("2")
            or os.environ.get("CHIMOL_CULL", "1").startswith("2")):
        return False
    if spec.draw.mode not in ("instanced", "vertex_list") and getattr(geom, "indices", None) is None:
        return False
    return True
