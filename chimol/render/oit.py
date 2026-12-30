"""Weighted blended order-independent transparency.

``transparency_mode 2`` ("every layer") used to blend translucent objects in
the order they were drawn, unsorted -- so two overlapping translucent
surfaces came out differently depending on which object was listed first, and
a single surface's own layers depended on its triangle order. This replaces it
with McGuire & Bavoil's weighted blended OIT (JCGT 2013): translucent meshes,
spheres and sticks are drawn after the opaque frame into an ``rgba16float``
accumulation target (premultiplied colour and alpha, weighted by depth,
summed) and an ``r16float`` revealage target (the product of ``1 - alpha``),
depth-tested against the opaque frame without writing it, and one full-screen
composite (``fs_oit_composite`` in ``wgsl/postlight.wgsl``) lays the weighted
average over the frame. Sums and products commute: the picture no longer
depends on draw order.

``transparency_mode 1`` (each surface's nearest layer, through a depth
pre-pass) is unchanged and remains the default. Kinds without an ``fs_oit``
(lines, markers, the instanced and Gaussian paths) keep the old blend.

After the composite the translucent meshes' front layer is written into the
depth buffer, as mode 1's pre-pass always did, so the outline (and anything
else reading depth after the scene) sees translucent surfaces.
"""
from __future__ import annotations

#: Pipeline kinds that have an ``fs_oit`` entry point.
OIT_KINDS = ("mesh", "impostor", "cylinder")


class WeightedOIT:
    """Targets and pipelines of one renderer's order-independent pass."""

    def __init__(self, renderer) -> None:
        self.renderer = renderer
        self.device = renderer.device
        self._pipelines: dict = {}
        self._composite = None
        self._size = None

    def targets(self):
        """``(accum view, reveal view)`` at the surface's size."""
        r = self.renderer
        size = (r.width, r.height)
        if self._size != size:
            wgpu = r._wgpu
            usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
            self._accum = self.device.create_texture(
                size=(size[0], size[1], 1), format="rgba16float", usage=usage)
            self._reveal = self.device.create_texture(
                size=(size[0], size[1], 1), format="r16float", usage=usage)
            self._views = (self._accum.create_view(), self._reveal.create_view())
            self._size = size
        return self._views

    def pipeline(self, kind: str):
        hit = self._pipelines.get(kind)
        if hit is not None:
            return hit
        r = self.renderer
        wgpu = r._wgpu
        from .pipelines import PIPELINES  # noqa: PLC0415
        from .wgpu_backend import CHIMOL_REVERSED_Z, load_wgsl  # noqa: PLC0415

        spec = PIPELINES.get(kind)
        module = r._shader_modules.get(spec.shader)
        if module is None:
            module = self.device.create_shader_module(code=load_wgsl(spec.shader))
            r._shader_modules[spec.shader] = module
        attributes, offset = [], 0
        for location, (fmt, _count) in enumerate(spec.attributes):
            attributes.append({"format": fmt, "offset": offset, "shader_location": location})
            offset += r._format_bytes(fmt)
        add = wgpu.BlendOperation.add
        pipeline = self.device.create_render_pipeline(
            layout=r._pipeline_layout,
            vertex={"module": module, "entry_point": spec.vertex_entry, "buffers": [
                {"array_stride": offset, "step_mode": spec.step_mode, "attributes": attributes},
            ]},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": False,
                "depth_compare": (wgpu.CompareFunction.greater if CHIMOL_REVERSED_Z
                                  else wgpu.CompareFunction.less),
            },
            fragment={"module": module, "entry_point": "fs_oit", "targets": [
                {"format": "rgba16float", "blend": {
                    "color": {"src_factor": "one", "dst_factor": "one", "operation": add},
                    "alpha": {"src_factor": "one", "dst_factor": "one", "operation": add}}},
                {"format": "r16float", "blend": {
                    "color": {"src_factor": "zero", "dst_factor": "one-minus-src",
                              "operation": add},
                    "alpha": {"src_factor": "zero", "dst_factor": "one-minus-src",
                              "operation": add}}},
            ]},
            primitive={"topology": spec.topology, "cull_mode": wgpu.CullMode.none},
        )
        self._pipelines[kind] = pipeline
        return pipeline

    def composite(self, encoder, colour_view, viewport) -> None:
        """Lay the accumulated layers over ``colour_view``'s scene viewport."""
        r = self.renderer
        wgpu = r._wgpu
        if self._composite is None:
            from .wgpu_backend import WGSL_DIR  # noqa: PLC0415

            module = self.device.create_shader_module(
                code=(WGSL_DIR / "postlight.wgsl").read_text(encoding="utf-8"))
            self._composite = self.device.create_render_pipeline(
                layout="auto",
                vertex={"module": module, "entry_point": "vs_full", "buffers": []},
                fragment={"module": module, "entry_point": "fs_oit_composite", "targets": [{
                    "format": r.format,
                    "blend": {
                        "color": {"src_factor": wgpu.BlendFactor.src_alpha,
                                  "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                  "operation": wgpu.BlendOperation.add},
                        "alpha": {"src_factor": wgpu.BlendFactor.one,
                                  "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                  "operation": wgpu.BlendOperation.add},
                    }}]},
                primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            )
        accum, reveal = self.targets()
        group = self.device.create_bind_group(
            layout=self._composite.get_bind_group_layout(0),
            entries=[{"binding": 4, "resource": accum}, {"binding": 5, "resource": reveal}])
        rp = encoder.begin_render_pass(color_attachments=[{
            "view": colour_view, "load_op": "load", "store_op": "store"}])
        rp.set_viewport(*viewport, 0.0, 1.0)
        rp.set_pipeline(self._composite)
        rp.set_bind_group(0, group)
        rp.draw(3, 1, 0, 0)
        rp.end()
