"""Visibility buffer for impostor spheres.

A dense space-fill overdraws: at 4K the spheres of a 186k-atom virion cover
each pixel several times, and because an impostor writes its own depth the
GPU cannot reject a hidden fragment before running it -- so every overdrawn
fragment ran the whole of ``shade()``. Measured on the virion at 4K with the
shading replaced by a constant: the scene pass fell from 12.3 to 5.5 ms, and
from 21.2 to 12.2 ms close up. Shading was half of the frame.

The split (Burns & Hunt, JCGT 2013, after their description):

1. **visibility pass** -- the spheres drawn with ``fs_vis``: the same ray-sphere
   hit, section test and depth as the forward shader, writing an ``rg32uint``
   id instead of a colour;
2. **resolve** -- one full-screen draw per sphere object, under that object's
   own uniform block: each pixel whose id names the object reconstructs the
   pixel's ray from the projection's rows, intersects the sphere fetched by
   id from the object's vertex buffer (bound as storage), and shades it with
   the very functions the forward shader uses;
3. the **forward scene pass** then loads that colour and depth and draws the
   rest of the frame over it (meshes, cylinders, transparency), depth-tested.

Ids: ``(object + 1) << 24 | phase << 23 | row``. ``phase`` selects which
buffer the row lives in when the GPU cull compacted the object (WP4). A zero
id is background. At most 127 sphere objects and 8M rows each take the path;
anything else, and everything below :data:`MIN_ATOMS`, stays forward.
"""
from __future__ import annotations

import os

import numpy as np

#: Below this many spheres an object is drawn forward: the extra pass and the
#: id target cost more than a small model's overdraw.
MIN_ATOMS = int(os.environ.get("CHIMOL_VISBUFFER_MIN", "20000"))
#: Kill switch: ``CHIMOL_VISBUFFER=0``.
ENABLED = os.environ.get("CHIMOL_VISBUFFER", "1") != "0"
#: 127, not 255: the id base rides in a float uniform slot as raw bits, and
#: 0x80000000 and up would be negative floats or NaN patterns on the way.
MAX_OBJECTS = 127
MAX_ROWS = 1 << 23


#: Pipeline kinds the visibility buffer draws, and how many rows (instances)
#: a geometry of each is. A cylinder row is a bond: two positions.
KINDS = {
    "impostor": lambda geom: int(geom.vertex_count),
    "cylinder": lambda geom: int(geom.vertex_count) // 2,
}


#: When cylinders join the visibility buffer: ``"never"`` (the default),
#: ``"always"``, or ``"with_spheres"`` -- only in a frame whose spheres already
#: opened the pass (``CHIMOL_VISBUFFER_CYL``). **Never by default, by
#: measurement**: a stick is thin and overdraws little, so on
#: the 6QZP ribosome's 42,822 bonds the visibility pass plus the resolve cost
#: 0.5-1.5 ms more GPU time than the forward shading they replace, at every
#: size and distance measured. The path is exact (within 1/255, tested) and
#: kept for the scenes where it pays.
CYLINDERS = os.environ.get("CHIMOL_VISBUFFER_CYL", "never")


def eligible(geom, kind: str, mode: str, copy_m, *, spheres: bool = True) -> bool:
    """Whether this draw goes through the visibility buffer.

    ``spheres``: whether the frame has spheres in the buffer already (the
    ``with_spheres`` policy for cylinders).
    """
    rows = KINDS.get(kind)
    if not ENABLED or rows is None or mode != "opaque" or copy_m is not None:
        return False
    if kind == "cylinder" and (CYLINDERS == "never"
                               or (CYLINDERS == "with_spheres" and not spheres)):
        return False
    n = rows(geom)
    return MIN_ATOMS <= n < MAX_ROWS


def vis_base(index: int) -> int:
    """The id bits of the ``index``-th sphere object (0-based)."""
    return (int(index) + 1) << 24


class VisBuffer:
    """The id target, the two pipelines and the per-frame resolve uniform."""

    def __init__(self, renderer) -> None:
        self.renderer = renderer
        self.device = renderer.device
        self._built: dict = {}
        self._resolve_layout = None
        self._ids = None
        self._ids_size = None
        self._frame = None

    # -- resources -----------------------------------------------------------
    def pipelines(self, kind: str = "impostor"):
        """``(visibility, resolve)`` pipelines of one primitive kind."""
        hit = self._built.get(kind)
        if hit is not None:
            return hit
        r = self.renderer
        wgpu = r._wgpu
        from .pipelines import PIPELINES
        from .wgpu_backend import CHIMOL_REVERSED_Z, load_wgsl

        spec = PIPELINES.get(kind)
        module = r._shader_modules.get(spec.shader)
        if module is None:
            module = self.device.create_shader_module(code=load_wgsl(spec.shader))
            r._shader_modules[spec.shader] = module
        attributes, offset = [], 0
        for location, (fmt, _count) in enumerate(spec.attributes):
            attributes.append({"format": fmt, "offset": offset, "shader_location": location})
            offset += r._format_bytes(fmt)
        vis = self.device.create_render_pipeline(
            layout=r._pipeline_layout,
            vertex={"module": module, "entry_point": "vs_main",
                    "buffers": [{"array_stride": offset, "step_mode": spec.step_mode,
                                 "attributes": attributes}]},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": True,
                "depth_compare": (wgpu.CompareFunction.greater if CHIMOL_REVERSED_Z
                                  else wgpu.CompareFunction.less),
            },
            fragment={"module": module, "entry_point": "fs_vis",
                      "targets": [{"format": "rg32uint"}]},
            primitive={"topology": spec.topology, "cull_mode": wgpu.CullMode.none},
        )
        resolve = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[r._bind_layout, self.resolve_layout()]),
            vertex={"module": module, "entry_point": "vs_resolve", "buffers": []},
            fragment={"module": module, "entry_point": "fs_resolve",
                      "targets": [{"format": r.format}]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._built[kind] = (vis, resolve)
        return vis, resolve

    def resolve_layout(self):
        """Group 1 of every resolve: ids, two row buffers, the frame."""
        if self._resolve_layout is None:
            wgpu = self.renderer._wgpu
            frag = wgpu.ShaderStage.FRAGMENT
            storage = {"type": wgpu.BufferBindingType.read_only_storage}
            self._resolve_layout = self.device.create_bind_group_layout(entries=[
                {"binding": 0, "visibility": frag, "texture": {"sample_type": "uint"}},
                {"binding": 1, "visibility": frag, "buffer": storage},
                {"binding": 2, "visibility": frag, "buffer": storage},
                {"binding": 3, "visibility": frag,
                 "buffer": {"type": wgpu.BufferBindingType.uniform}},
            ])
        return self._resolve_layout

    def ids_view(self):
        """The ``rg32uint`` id (and octahedral normal) target, at the surface's size (WP7b: sub-rects)."""
        r = self.renderer
        size = (r.width, r.height)
        if self._ids_size != size:
            wgpu = r._wgpu
            self._ids = self.device.create_texture(
                size=(size[0], size[1], 1), format="rg32uint",
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
                | wgpu.TextureUsage.COPY_SRC)
            self._ids_view = self._ids.create_view()
            self._ids_size = size
        return self._ids_view

    def frame_uniform(self, viewport):
        """Write this frame's scene viewport; returns the buffer."""
        wgpu = self.renderer._wgpu
        if self._frame is None:
            self._frame = self.device.create_buffer(
                size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.device.queue.write_buffer(self._frame, 0, np.asarray(viewport, dtype=np.float32))
        return self._frame

    def resolve_group(self, rows_a, rows_b):
        """Group 1 of a resolve draw: ids, the two row buffers, the frame."""
        def whole(buf):
            return {"buffer": buf, "offset": 0, "size": buf.size}

        return self.device.create_bind_group(
            layout=self._resolve_layout,
            entries=[
                {"binding": 0, "resource": self.ids_view()},
                {"binding": 1, "resource": whole(rows_a)},
                {"binding": 2, "resource": whole(rows_b)},
                {"binding": 3, "resource": whole(self._frame)},
            ])
