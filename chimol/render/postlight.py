"""The quality lighting path: cached key-light shadow map, contact shadows, SSAO.

The owner's ruling: the baked per-vertex shadow and occlusion stay the
**performance** path. This module is the other one, selected per effect --
``shadow_mode baked|map|map+contact|off`` and ``ao_mode baked|baked+gtao_low|
baked+gtao_high`` -- or by ``render_mode`` (balanced: map + low SSAO, quality:
map + contact + high SSAO). Under the performance preset nothing here is
built, allocated or run.

- The **shadow map** is drawn from the key light, which in chimol is fixed to
  the camera: its direction is a view-space vector, so the map is laid out in
  view space and always agrees with the shading (the baked shadow is fixed in
  *model* space and disagrees with the light after a turn). It is re-drawn
  only when the scene, the camera's rotation, the light or the map size
  changes; a still frame reuses it. Size from ``lighting
  quality_of_shadows=coarse|normal|fine|finer|<int>`` (1k/2k/4k/8k).
- **Contact shadows** need no map: one full-screen pass over the scene depth
  (``wgsl/postlight.wgsl``) multiplies the frame by the result.
- **Ambient occlusion** is GTAO at half resolution (``fs_gtao``), accumulated
  in a half-resolution history while the view is still and brought to full
  resolution by a depth-aware upsample in the same multiply pass.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

SHADOW_SIZES = {"coarse": 1024, "normal": 2048, "fine": 4096, "finer": 8192}

_POST_BYTES = 4 * 16 * 3 + 4 * 4 * 7

#: GTAO per level: (steps per side, slices). Low is the balanced preset's,
#: high the quality one's; temporal accumulation does the rest.
GTAO_LEVELS = {8: (4, 1), 16: (6, 2)}
#: Frames of history the half-resolution occlusion averages, at most.
GTAO_HISTORY = 32


def shadow_size(value) -> int:
    """``quality_of_shadows`` as a map size in texels."""
    text = str(value or "normal").strip().lower()
    if text in SHADOW_SIZES:
        return SHADOW_SIZES[text]
    try:
        return max(256, min(int(float(text)), 16384))
    except ValueError:
        return SHADOW_SIZES["normal"]


def wants(shadows: str, ao: str) -> tuple[bool, bool, int]:
    """``(map, contact, ao_samples)`` for the two effect settings."""
    shadows = str(shadows or "baked")
    ao = str(ao or "baked")
    use_map = shadows.startswith("map")
    contact = "contact" in shadows
    samples = 16 if "gtao_high" in ao else (8 if "gtao" in ao else 0)
    return use_map, contact, samples


def light_frame(light_dir_view, centre_view, radius: float):
    """The shadow map's camera: ``(light_view, light_proj)`` for a view-space light.

    An orthographic light, looking along ``-light_dir`` at the scene's centre,
    with the scene's bounding sphere inside its box.
    """
    from .wgpu_backend import orthographic

    z = np.asarray(light_dir_view, dtype=np.float64)
    z = z / max(np.linalg.norm(z), 1e-12)
    up = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = max(float(radius), 1e-6)
    view = np.eye(4)
    view[:3, :3] = np.stack([x, y, z])
    view[:3, 3] = -view[:3, :3] @ np.asarray(centre_view, dtype=np.float64)
    view[2, 3] -= 1.5 * r
    proj = orthographic(90.0, 1.0, 0.25 * r, 2.75 * r, 1.05 * r).astype(np.float64)
    return view, proj


def _mat(m) -> bytes:
    return np.ascontiguousarray(np.asarray(m, np.float32).T).tobytes()


class PostLighting:
    """The shadow map and the post pass of one renderer."""

    def __init__(self, renderer) -> None:
        self.renderer = renderer
        self.device = renderer.device
        self._map = None
        self._map_view = None
        self._map_size = 0
        self._map_key = None
        self._shadow_pipelines: dict = {}
        self._post = None
        self._gtao = None
        self._uniform = None
        self.light_clip = None
        self._ao = []            # two half-resolution rgba16float targets
        self._ao_size = None
        self._ao_current = 0
        self._ao_key = None
        self._ao_frames = 0

    # -- the shadow map ------------------------------------------------------
    def map_view(self, size: int):
        if self._map_size != size:
            wgpu = self.renderer._wgpu
            self._map = self.device.create_texture(
                size=(size, size, 1), format="depth32float",
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
            self._map_view = self._map.create_view()
            self._map_size = size
            self._map_key = None
        return self._map_view

    def needs_map(self, key) -> bool:
        """Whether the cached map is stale for ``key`` (scene, rotation, light, size)."""
        return key != self._map_key

    def mark_map(self, key) -> None:
        self._map_key = key

    def shadow_pipeline(self, kind: str):
        """A depth-only variant of the registry pipeline ``kind``, into the map."""
        hit = self._shadow_pipelines.get(kind)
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
        layout = r._layout_for(spec.bind_groups) if spec.bind_groups else r._pipeline_layout
        attributes, offset = [], 0
        for location, (fmt, _count) in enumerate(spec.attributes):
            attributes.append({"format": fmt, "offset": offset, "shader_location": location})
            offset += r._format_bytes(fmt)
        pipeline = self.device.create_render_pipeline(
            layout=layout,
            vertex={"module": module, "entry_point": getattr(spec, "vertex_entry", "vs_main"),
                    "buffers": [{"array_stride": offset, "step_mode": spec.step_mode,
                                 "attributes": attributes}] if attributes else []},
            depth_stencil={
                "format": "depth32float",
                "depth_write_enabled": True,
                "depth_compare": (wgpu.CompareFunction.greater if CHIMOL_REVERSED_Z
                                  else wgpu.CompareFunction.less),
            },
            # No colour target: the fragment stage runs for its depth (an
            # impostor's is per pixel) and its colour goes nowhere.
            fragment={"module": module, "entry_point": spec.fragment_entry, "targets": []},
            primitive={"topology": spec.topology, "cull_mode": wgpu.CullMode.none},
        )
        self._shadow_pipelines[kind] = pipeline
        return pipeline

    # -- the post pass ---------------------------------------------------------
    def _post_pipeline(self):
        if self._post is not None:
            return self._post
        r = self.renderer
        wgpu = r._wgpu
        from .wgpu_backend import WGSL_DIR

        module = self.device.create_shader_module(code=(WGSL_DIR / "postlight.wgsl").read_text(encoding="utf-8"))
        self._post = self.device.create_render_pipeline(
            layout="auto",
            vertex={"module": module, "entry_point": "vs_full", "buffers": []},
            fragment={"module": module, "entry_point": "fs_post", "targets": [{
                "format": r.format,
                # Multiply the frame by the factor: colour = src * dst, alpha kept.
                "blend": {
                    "color": {"src_factor": wgpu.BlendFactor.dst if hasattr(wgpu.BlendFactor, "dst") else "dst",
                              "dst_factor": "zero", "operation": wgpu.BlendOperation.add},
                    "alpha": {"src_factor": "zero", "dst_factor": "one",
                              "operation": wgpu.BlendOperation.add},
                },
            }]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._gtao = self.device.create_render_pipeline(
            layout="auto",
            vertex={"module": module, "entry_point": "vs_full", "buffers": []},
            fragment={"module": module, "entry_point": "fs_gtao",
                      "targets": [{"format": "rgba16float"}]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._uniform = self.device.create_buffer(
            size=_POST_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        # A 1x1 map for frames that use the pass without one (SSAO only).
        self._blank = self.device.create_texture(
            size=(1, 1, 1), format="depth32float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
        return self._post

    def _ao_targets(self):
        """The two half-resolution occlusion targets, at half the surface's size."""
        r = self.renderer
        size = (max((r.width + 1) // 2, 1), max((r.height + 1) // 2, 1))
        if self._ao_size != size:
            wgpu = r._wgpu
            self._ao = [self.device.create_texture(
                size=(size[0], size[1], 1), format="rgba16float",
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
                for _ in range(2)]
            self._ao_views = [t.create_view() for t in self._ao]
            self._ao_size = size
            self._ao_key = None
        return self._ao_views

    def _blank_ao(self):
        """A 1x1 occlusion texture for frames without GTAO (the binding must exist)."""
        blank = self.__dict__.get("_blank_ao_view")
        if blank is None:
            wgpu = self.renderer._wgpu
            texture = self.device.create_texture(
                size=(1, 1, 1), format="rgba16float",
                usage=wgpu.TextureUsage.TEXTURE_BINDING)
            blank = self.__dict__["_blank_ao_view"] = texture.create_view()
        return blank

    def post(self, encoder, colour_view, depth_texture, *, proj, viewport, light_dir,
             radius: float, use_map: bool, contact: bool, ao_samples: int,
             shadow_strength: float, frame_index: int, reversed_z: bool,
             bias: float, still_key=None) -> None:
        """Multiply ``colour_view``'s scene viewport by shadow and occlusion.

        ``still_key`` says what the half-resolution occlusion history was made
        of (view, scene); while it does not change, frames accumulate.
        """
        pipeline = self._post_pipeline()
        # A benchmark's GpuTimer stamps the two passes (PRD-129 G3's numbers).
        timer = self.renderer.__dict__.get("gpu_timer")

        def stamps(name):
            writes = timer.named_writes(name) if timer is not None else None
            return {"timestamp_writes": writes} if writes else {}

        steps, slices = GTAO_LEVELS.get(int(ao_samples), (0, 0)) if ao_samples else (0, 0)
        if ao_samples and not steps:
            steps, slices = GTAO_LEVELS[16 if ao_samples >= 16 else 8]
        history_weight = 1.0
        if slices:
            key = (still_key, tuple(float(v) for v in viewport), int(steps), int(slices))
            if key == self._ao_key and still_key is not None:
                self._ao_frames = min(self._ao_frames + 1, GTAO_HISTORY)
                history_weight = 1.0 / (self._ao_frames + 1)
            else:
                self._ao_key = key
                self._ao_frames = 0
        light_clip = self.light_clip if (use_map and self.light_clip is not None) else np.eye(4)
        data = bytearray()
        data += _mat(proj)
        data += _mat(np.linalg.inv(np.asarray(proj, np.float64)))
        data += _mat(light_clip)
        data += np.asarray(viewport, np.float32).tobytes()
        data += np.array([*np.asarray(light_dir, np.float32)[:3], 0.03 * radius], np.float32).tobytes()
        ao_strength = 0.7 if ao_samples >= 16 else 0.5
        data += np.array([shadow_strength, bias, ao_strength if ao_samples else 0.0,
                          0.06 * radius], np.float32).tobytes()
        data += np.array([1.0 if use_map else 0.0, 12.0 if contact else 0.0,
                          float(ao_samples), float(frame_index % 64)], np.float32).tobytes()
        data += np.array([float(self._map_size or 1), 1.0 if reversed_z else 0.0, 0.0, 0.0],
                         np.float32).tobytes()
        data += np.array([float(steps), float(slices), history_weight,
                          float(frame_index % 4)], np.float32).tobytes()
        data += np.array([1.0 if slices else 0.0, 0.0, 0.0, 0.0], np.float32).tobytes()
        assert len(data) == _POST_BYTES
        self.device.queue.write_buffer(self._uniform, 0, bytes(data))
        uniform = {"buffer": self._uniform, "offset": 0, "size": _POST_BYTES}
        depth_view = depth_texture.create_view()
        shadow_view = (self._map_view if use_map and self._map_view is not None
                       else self._blank.create_view())
        if slices:
            views = self._ao_targets()
            previous, current = views[self._ao_current], views[1 - self._ao_current]
            self._ao_current = 1 - self._ao_current
            gtao_group = self.device.create_bind_group(
                layout=self._gtao.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": uniform},
                    {"binding": 1, "resource": depth_view},
                    {"binding": 3, "resource": previous},
                ])
            ap = encoder.begin_render_pass(color_attachments=[{
                "view": current, "clear_value": (0.0, 0.0, 0.0, 0.0),
                "load_op": "clear", "store_op": "store"}], **stamps("gtao"))
            vx, vy, vw, vh = viewport
            ap.set_viewport(0.0, 0.0, max((vw + 1) // 2, 1.0), max((vh + 1) // 2, 1.0), 0.0, 1.0)
            ap.set_pipeline(self._gtao)
            ap.set_bind_group(0, gtao_group)
            ap.draw(3, 1, 0, 0)
            ap.end()
            ao_view = current
        else:
            ao_view = self._blank_ao()
        group = self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": uniform},
                {"binding": 1, "resource": depth_view},
                {"binding": 2, "resource": shadow_view},
                {"binding": 3, "resource": ao_view},
            ])
        rp = encoder.begin_render_pass(color_attachments=[{
            "view": colour_view, "load_op": "load", "store_op": "store"}],
            **stamps("postlight"))
        vx, vy, vw, vh = viewport
        rp.set_viewport(vx, vy, vw, vh, 0.0, 1.0)
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, group)
        rp.draw(3, 1, 0, 0)
        rp.end()
