"""Progressive ray tracing in the viewport (PRD-128 WP13/WP6, quality preset).

While the camera and the scene are still, each frame traces **one** sample
per pixel, offset inside the pixel by a Halton(2, 3) sequence (the WP6
jitter), and the running mean is shown over the scene column in place of
the rasterised picture: an anti-aliased traced image that sharpens while the
user looks at it. Anything that changes the picture -- the camera, the
scene, the size, the background -- resets it, and an interaction clears it
(the canvas drops its traced frame on every press and wheel), so the live
raster is what one moves.

**The mean lives on the GPU** (round 5): the trace writes into a resident
buffer, ``ray_accumulate.wgsl`` finishes each sample exactly as
:func:`~chimol.render.raytracer.trace` finishes it on the host (the hit mask,
the background, the colour blend) and adds it to a running sum, and the
renderer lays the rounded mean into the scene column
(``render_into(..., progressive=)``). Nothing is read back, so it runs in a
browser page as on the desktop -- a page can only wait for a readback on a
JSPI stack, and the animation frame is not one. :attr:`ProgressiveRay.image`
still reads the mean back, for a caller that wants the pixels (a test, an
export); a page's frame never asks.

On by default only in ``render_mode quality`` (the PRD's preset row "Ray
tracer in the viewport: progressive, while idle"); ``set viewport_ray,
on|off|auto`` overrides. A canvas nobody can see does not run it from its
frame loop (as it keeps TAA off); :meth:`ProgressiveRay.step` can still be
driven by hand.

The trace settings are the ``ray`` command's, read from the same display
configuration: PyMOL's lighting terms, shadows, the depth cue, the colour
blend. Each sample is a whole trace at the scene column's size with
``ssaa=1``; the geometry is extracted once per still view and only the
trace kernel runs per sample.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .compute import workgroups

logger = logging.getLogger(__name__)

#: How many samples the mean converges over before the tracing stops.
DEFAULT_SAMPLES = 32


def halton(index: int, base: int) -> float:
    """The ``index``-th element (from 1) of the van der Corput sequence in ``base``."""
    f, r, i = 1.0, 0.0, int(index)
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def trace_settings(config: Optional[dict] = None) -> dict:
    """The ``ray`` command's shading parameters, from the display config."""
    if config is None:
        from ..core.settings.config import _DISPLAY_CONFIG as config  # noqa: PLC0415
    ray = config.get("ray", {}) or {}
    cue = config.get("depth_cue", {}) or {}
    lights = np.asarray(ray.get("light_directions", [[0.0, 0.0, 1.0]]), dtype=float)
    return dict(
        light_directions=lights.reshape(-1, 3),
        ambient=float(ray.get("ambient", 0.14)),
        diffuse=float(ray.get("diffuse", 0.45)),
        specular=float(ray.get("specular", 0.25)),
        shininess=float(ray.get("shininess", 40.0)),
        direct_specular=float(ray.get("direct_specular", 0.30)),
        direct_specular_power=float(ray.get("direct_specular_power", 55.0)),
        reflect_power=float(ray.get("reflect_power", 1.0)),
        direct=float(ray.get("direct", 0.45)),
        direct_power=float(ray.get("power", 1.0)),
        legacy_lighting=float(ray.get("legacy_lighting", 0.0)),
        gamma=float(ray.get("gamma", 2.2)),
        shadow=bool(ray.get("shadow", True)),
        shadow_fudge=float(ray.get("shadow_fudge", 0.001)),
        shadow_decay_factor=float(ray.get("shadow_decay_factor", 0.2)),
        shadow_decay_range=float(ray.get("shadow_decay_range", 1.8)),
        depth_cue=bool(cue.get("enabled", True)),
        fog_start=float(cue.get("start", 0.45)),
        fog_intensity=float(cue.get("intensity", 1.0)),
        color_blend=bool(ray.get("color_blend", True)),
        color_blend_red=float(ray.get("color_blend_red", 0.17)),
        color_blend_green=float(ray.get("color_blend_green", 0.25)),
        color_blend_blue=float(ray.get("color_blend_blue", 0.14)),
    )


def wanted(config: Optional[dict] = None) -> bool:
    """Whether the viewport traces progressively (``viewport_ray`` / the preset)."""
    from .presets import effective  # noqa: PLC0415

    value = effective("ray_viewport", config)
    return str(value).lower() in ("1", "on", "true", "yes")


class GpuAccumulator:
    """The running sum of one still view's samples, resident on a device.

    ``buffer`` is what the trace writes (``raytrace.wgsl``'s ``pixels``:
    linear RGB and a hit mask per pixel, float32x4) and ``accum`` the running
    sum of the finished samples; :meth:`draw` lays ``round(sum / count)`` into
    a render pass. Nothing is read back unless :meth:`read` is asked.
    """

    def __init__(self, device, width: int, height: int) -> None:
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        self.device = device
        self.size = (int(width), int(height))
        self.count = 0
        n = max(self.size[0] * self.size[1], 1)
        self.buffer = device.create_buffer(size=n * 16, usage=wgpu.BufferUsage.STORAGE)
        self.accum = device.create_buffer(
            size=n * 16, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)

    def _cached(self, key, build):
        """What *build* returns for *key* (the shader module, a pipeline), once per device."""
        from .wgpu_backend import per_device_state  # noqa: PLC0415

        state = per_device_state(self.device, "progressive_ray")
        hit = state.get(key)
        if hit is None:
            hit = state[key] = tuple(build())
        return hit

    def _module(self):
        from .wgpu_backend import WGSL_DIR  # noqa: PLC0415

        return self._cached("module", lambda: (
            self.device.create_shader_module(
                code=(WGSL_DIR / "ray_accumulate.wgsl").read_text(encoding="utf-8")),))[0]

    def _compute(self):
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        def build():
            layout = self.device.create_bind_group_layout(entries=[
                {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE,
                 "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
                {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE,
                 "buffer": {"type": wgpu.BufferBindingType.storage}},
                {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE,
                 "buffer": {"type": wgpu.BufferBindingType.uniform}},
            ])
            pipeline = self.device.create_compute_pipeline(
                layout=self.device.create_pipeline_layout(bind_group_layouts=[layout]),
                compute={"module": self._module(), "entry_point": "accumulate"},
            )
            return pipeline, layout

        return self._cached("accumulate", build)

    def _blit(self, fmt):
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        def build():
            layout = self.device.create_bind_group_layout(entries=[
                {"binding": 4, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
                {"binding": 5, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "buffer": {"type": wgpu.BufferBindingType.uniform}},
            ])
            module = self._module()
            pipeline = self.device.create_render_pipeline(
                layout=self.device.create_pipeline_layout(bind_group_layouts=[layout]),
                vertex={"module": module, "entry_point": "vs_blit", "buffers": []},
                fragment={"module": module, "entry_point": "fs_blit",
                          "targets": [{"format": fmt}]},
                primitive={"topology": "triangle-list"},
            )
            return pipeline, layout

        return self._cached(("blit", str(fmt)), build)

    def accumulate(self, count: int, background, blend) -> None:
        """Fold the sample in ``buffer`` into the sum; ``count`` includes it."""
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        pipeline, layout = self._compute()
        info = np.zeros(12, dtype=np.uint32)
        info[0], info[1] = self.size
        info[2] = int(count)
        info[3] = 1 if blend is not None else 0
        as_float = info.view(np.float32)
        as_float[4:7] = np.asarray(background, dtype=np.float32)[:3]
        if blend is not None:
            as_float[8:11] = np.asarray(blend, dtype=np.float32)[:3]
        ubo = self.device.create_buffer_with_data(data=info, usage=wgpu.BufferUsage.UNIFORM)
        bind = self.device.create_bind_group(layout=layout, entries=[
            {"binding": 0, "resource": {"buffer": self.buffer, "offset": 0,
                                        "size": self.buffer.size}},
            {"binding": 1, "resource": {"buffer": self.accum, "offset": 0,
                                        "size": self.accum.size}},
            {"binding": 2, "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}},
        ])
        encoder = self.device.create_command_encoder()
        compute_pass = encoder.begin_compute_pass()
        compute_pass.set_pipeline(pipeline)
        compute_pass.set_bind_group(0, bind)
        compute_pass.dispatch_workgroups(*workgroups(self.size[0] * self.size[1]))
        compute_pass.end()
        self.device.queue.submit([encoder.finish()])
        self.count = int(count)

    def draw(self, render_pass, viewport, fmt) -> list:
        """Lay the mean into ``viewport`` (target pixels) of ``render_pass``.

        Returns what the caller keeps alive until the pass is submitted.
        """
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        pipeline, layout = self._blit(fmt)
        info = np.zeros(8, dtype=np.float32)
        info[:4] = [float(v) for v in viewport]
        info.view(np.uint32)[4:7] = [self.size[0], self.size[1], max(self.count, 1)]
        ubo = self.device.create_buffer_with_data(data=info, usage=wgpu.BufferUsage.UNIFORM)
        bind = self.device.create_bind_group(layout=layout, entries=[
            {"binding": 4, "resource": {"buffer": self.accum, "offset": 0,
                                        "size": self.accum.size}},
            {"binding": 5, "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}},
        ])
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, bind)
        render_pass.draw(3, 1, 0, 0)
        return [ubo, bind]

    def read(self) -> np.ndarray:
        """The mean as ``(h, w, 3)`` uint8 -- a readback; never on a page's frame.

        ``round(sum / count)`` in float32, half to even, as ``fs_blit`` takes it.
        """
        w, h = self.size
        raw = self.device.queue.read_buffer(self.accum)
        total = np.frombuffer(raw, np.float32).reshape(-1, 4)[: w * h, :3].reshape(h, w, 3)
        mean = np.rint(total / np.float32(max(self.count, 1)))
        return np.clip(mean, 0, 255).astype(np.uint8)


class ProgressiveRay:
    """The running mean of jittered one-sample traces of a still view, on the GPU."""

    def __init__(self, samples: int = DEFAULT_SAMPLES) -> None:
        self.samples = int(samples)
        self.key = None
        self.count = 0
        self._call: Optional[dict] = None
        self.accumulator: Optional[GpuAccumulator] = None
        self._image = None
        self._failed = False

    def reset(self) -> None:
        self.key = None
        self.count = 0
        self._call = None
        self._image = None
        self._failed = False

    @property
    def converged(self) -> bool:
        return self.count >= self.samples

    @property
    def showing(self) -> bool:
        """Whether there is a mean to show (a sample traced, no failure)."""
        return self.count > 0 and self.accumulator is not None and not self._failed

    def frame(self) -> Optional[GpuAccumulator]:
        """What ``render_into(progressive=)`` draws: the accumulator, or ``None``."""
        return self.accumulator if self.showing else None

    @property
    def image(self) -> Optional[np.ndarray]:
        """The mean so far as ``(h, w, 3)`` uint8 (a readback); ``None`` before a sample."""
        if not self.showing:
            return None
        if self._image is None or self._image[0] != self.count:
            self._image = (self.count, self.accumulator.read())
        return self._image[1]

    def step(self, scene, view_state, width: int, height: int, *,
             background=(0, 0, 0), section=None, key_extra=(), device=None) -> bool:
        """Trace one more sample of ``scene`` from ``view_state`` into the mean.

        Returns ``True`` when the mean changed. A key that differs from the
        last call's (a moved camera, another scene, size or background)
        starts over; nothing is traced on the frame that changed it, so a
        drag never pays for a trace. ``device`` is the renderer's: the mean
        is drawn by it, and a buffer of one device cannot be bound on
        another (``None``: the compute device, for a caller that only reads
        the mean back).
        """
        from .raytracer import (  # noqa: PLC0415
            _camera_from_view_state, render_scene, trace, trace_background,
        )

        if scene is None or width < 1 or height < 1:
            self.reset()
            return False
        key = (id(scene), tuple(float(v) for v in view_state), int(width), int(height),
               tuple(float(c) for c in background), tuple(key_extra))
        if key != self.key:
            self.reset()
            self.key = key
            return False
        if self.converged:
            return False
        n = self.count + 1
        jitter = (halton(n, 2), halton(n, 3))
        camera = _camera_from_view_state(list(view_state))
        bg = tuple(int(round(float(c) * 255.0)) if float(c) <= 1.0 else int(c)
                   for c in background)
        clip = [tuple(float(v) for v in plane[:4]) for plane in (section or [])]
        try:
            if self._call is None:
                # The geometry, once per still view: every sample traces the
                # same scene from the same camera.
                self._call = render_scene(scene, camera, width=int(width),
                                          height=int(height), background=bg, ssaa=1,
                                          clip_planes=clip, prepare=True,
                                          **trace_settings())
            if device is None:
                from .compute import device as compute_device  # noqa: PLC0415

                device = compute_device()
            acc = self.accumulator
            if acc is None or acc.device is not device or acc.size != (int(width), int(height)):
                acc = self.accumulator = GpuAccumulator(device, int(width), int(height))
            call = self._call
            traced = trace(**{**call, "jitter": jitter, "seed": n, "resident": acc})
            if traced is not None:
                # Nothing to trace (an empty scene): the raster is the picture.
                self.count = self.samples
                self._failed = True
                return False
            blend = None
            if call.get("color_blend", True):
                blend = (call.get("color_blend_red", 0.17), call.get("color_blend_green", 0.25),
                         call.get("color_blend_blue", 0.14))
            acc.accumulate(n, trace_background(call.get("background", bg),
                                               call.get("gamma", 2.2)), blend)
        except Exception:  # noqa: BLE001 - the raster stays on screen
            logger.debug("progressive trace failed", exc_info=True)
            self.count = self.samples
            self._failed = True
            return False
        self.count = n
        return True


__all__ = ["DEFAULT_SAMPLES", "GpuAccumulator", "ProgressiveRay", "halton",
           "trace_settings", "wanted"]
