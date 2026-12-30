"""Live stereo in the viewport: ``camera sbs|tb|anaglyph``.

WP14 made stereo pairs for pictures only: the window kept drawing one view,
because the frame's single-camera state -- the TAA history, the GPU cull's
pyramids, the shadow map's cache -- would each need a second instance. They
get one here, by the simplest means: **each eye is a renderer of its own**
(a :class:`~chimol.render.wgpu_backend.WgpuMeshRenderer` on the same device,
so the pipelines are shared, WP16) drawing into a texture of its own size.
The window's renderer then draws its frame with no scene, lays the two eyes
into the scene column with one full-screen pass (``stereo.wgsl``), and puts
the outline-free overlays and the chrome over them as usual.

Sizes: ``sbs`` gives each eye half the column's width (each eye keeps the
column's height and is squeezed by nothing -- its projection is built for its
own aspect), ``tb`` half its height, ``anaglyph`` the whole column twice.
Separation and convergence follow the ``camera`` command's settings, as the
picture path does: 0 separation is a thirtieth of the convergence distance,
0 convergence the centre of rotation.

The eyes are what a host passes through ``frame_arguments()['stereo']``, so
the desktop window and the page draw stereo the one way.
"""
from __future__ import annotations

import numpy as np

from .wgpu_backend import WGSL_DIR

MODES = {"sbs": 0.0, "tb": 1.0, "anaglyph": 2.0}

#: What the eye renderers copy from the window's renderer each frame.
_EFFECTS = ("antialias", "accumulate_samples", "shadows_mode", "ao_mode", "shadow_quality")


def eye_size(mode: str, width: float, height: float) -> tuple[int, int]:
    """The texture size of one eye for a scene column of ``width x height``."""
    w, h = max(int(round(width)), 1), max(int(round(height)), 1)
    if mode == "sbs":
        return max(w // 2, 1), h
    if mode == "tb":
        return w, max(h // 2, 1)
    return w, h


class LiveStereo:
    """Two eye renderers and the pass that lays them into the frame."""

    def __init__(self, device, fmt) -> None:
        self.device = device
        self.format = fmt
        self.eyes: list = []
        self.textures: list = []
        self.size = None
        self._pipeline = None

    def _ensure(self, size) -> None:
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        from .wgpu_backend import WgpuMeshRenderer  # noqa: PLC0415

        if self.size == size and self.eyes:
            return
        w, h = size
        if not self.eyes:
            self.eyes = [WgpuMeshRenderer(w, h, device=self.device, format=self.format)
                         for _ in range(2)]
        else:
            for eye in self.eyes:
                eye.resize(w, h)
        self.textures = [self.device.create_texture(
            size=(w, h, 1), format=self.format,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        ) for _ in range(2)]
        self.size = size

    def draw_eyes(self, mode, scene, view_state, viewport, *, separation=0.0,
                  convergence=0.0, source=None, **arguments) -> list:
        """Render both eyes; returns their texture views (left, right)."""
        from ..core.camera.view_state import unpack_view_state  # noqa: PLC0415
        from .stereo import eye_states  # noqa: PLC0415

        _x, _y, vw, vh = viewport
        self._ensure(eye_size(mode, vw, vh))
        vs = unpack_view_state(view_state)
        conv = float(convergence) if convergence and convergence > 0 else float(vs.distance)
        sep = float(separation) if separation and separation > 0 else conv / 30.0
        left, right = eye_states(view_state, sep, conv)
        views = []
        for eye, texture, state in zip(self.eyes, self.textures, (left, right)):
            if source is not None:
                for name in _EFFECTS:
                    if hasattr(source, name):
                        setattr(eye, name, getattr(source, name))
            view = texture.create_view()
            eye.render_into(view, scene, state, **arguments)
            views.append(view)
        return views

    def accumulating(self) -> bool:
        return any(getattr(eye, "accumulating", lambda: False)() for eye in self.eyes)

    def _build(self):
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        if self._pipeline is not None:
            return self._pipeline
        module = self.device.create_shader_module(code=(WGSL_DIR / "stereo.wgsl").read_text(encoding="utf-8"))
        layout = self.device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": wgpu.SamplerBindingType.filtering}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float, "view_dimension": "2d"}},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float, "view_dimension": "2d"}},
            {"binding": 3, "visibility": wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": wgpu.BufferBindingType.uniform}},
        ])
        pipeline = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(bind_group_layouts=[layout]),
            vertex={"module": module, "entry_point": "vs_main", "buffers": []},
            fragment={"module": module, "entry_point": "fs_main",
                      "targets": [{"format": self.format}]},
            primitive={"topology": "triangle-list"},
        )
        sampler = self.device.create_sampler(mag_filter="linear", min_filter="linear")
        self._pipeline = (pipeline, layout, sampler)
        return self._pipeline

    def composite(self, render_pass, mode, views, viewport) -> list:
        """Lay the eyes into ``viewport`` of the pass's target; returns what to keep alive."""
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        pipeline, layout, sampler = self._build()
        info = np.array([*(float(v) for v in viewport), MODES[mode], 0.0, 0.0, 0.0],
                        dtype=np.float32)
        ubo = self.device.create_buffer_with_data(data=info, usage=wgpu.BufferUsage.UNIFORM)
        bind = self.device.create_bind_group(layout=layout, entries=[
            {"binding": 0, "resource": sampler},
            {"binding": 1, "resource": views[0]},
            {"binding": 2, "resource": views[1]},
            {"binding": 3, "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}},
        ])
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, bind)
        render_pass.draw(3, 1, 0, 0)
        return [ubo, bind]


__all__ = ["LiveStereo", "MODES", "eye_size"]
