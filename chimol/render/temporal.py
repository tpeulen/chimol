"""Temporal anti-aliasing / upscaling and the FXAA fallback.

:class:`TemporalAA` owns the state a jittered, accumulated frame needs between
frames: the Halton(2,3) jitter, the two history targets (ping-pong,
``rgba16float`` at output resolution), last frame's camera, the running sample
count and the scene fingerprint that resets it. The renderer asks it for the
jitter before projecting, draws the scene into an offscreen colour target,
and hands that to :meth:`resolve`, which blends it into the history and writes
the frame (``wgsl/temporal.wgsl``).

Accumulation: while the camera and the scene are still, sample ``n`` is
blended with weight ``1/(n+1)`` -- an exact running mean of ``n`` jittered
frames, i.e. supersampling -- until ``samples`` (``accumulate_samples``,
default 16). Then the frame is :attr:`converged` and the renderer presents
the history without drawing the scene at all, and :meth:`accumulating` tells
the host to stop asking for frames. Any change -- the camera, the geometry,
colours, lighting, the section, the target size -- restarts the count; a
camera change reprojects the history instead of discarding it.

The first sample of a still sequence is never jittered, so the first frame
after any change is the same picture the renderer drew before this existed.

Sharpening (PRD-129 G4): a TAAU frame drawn at a reduced scale, and any
frame whose history was reprojected, is softer than a native one -- the
bilinear upscale and the history's bilinear resampling both low-pass it. An
RCAS-style contrast-adaptive pass (``fs_sharpen``) then reads the resolved
history and writes the frame, with the strength of ``renderer.sharpen``
(the ``render_mode`` preset: performance 0.5, balanced 0.3, quality 0). It
runs **only while the camera moves or the frame is upscaled**: a still frame
at full resolution is an exact running mean of jittered samples -- a box
filter over the pixel, which is anti-aliasing, not blur -- and sharpening it
would put back aliasing the accumulation took out; it also keeps every still
picture, grab and converged frame what it was. The history is never
sharpened, so the lobe cannot compound frame over frame. Strength 0 builds
and runs nothing.

Modes (``renderer.antialias``, or the ``render_mode`` preset when ``auto``):
``taa`` (the above), ``fxaa`` (one post pass, no history), ``off`` (nothing:
no target, no pass, no allocation).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

MODES = ("off", "fxaa", "taa")

#: The current frame's weight while the camera moves. 0.1 is the classic
#: value: ten frames of effective history, short enough not to smear.
MOTION_WEIGHT = 0.1

_PARAMS_BYTES = 4 * 16 * 2 + 4 * 4 * 6


def halton(index: int, base: int) -> float:
    """The ``index``-th element (1-based) of the van der Corput sequence in ``base``."""
    f, r, i = 1.0, 0.0, int(index)
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def jitter(sample: int) -> tuple[float, float]:
    """Sub-pixel offset in pixels for accumulated sample ``sample`` (0 = none)."""
    if sample <= 0:
        return 0.0, 0.0
    # Halton(2,3) from index 1, centred on the pixel: in (-0.5, 0.5).
    return halton(sample, 2) - 0.5, halton(sample, 3) - 0.5


def jittered(proj: np.ndarray, offset_px: tuple[float, float], size: tuple[float, float]) -> np.ndarray:
    """``proj`` shifted by a sub-pixel offset of a ``size`` target.

    A shift of ``d`` in NDC is ``clip.xy += d * clip.w``, i.e. adding ``d``
    times the projection's w row to its x and y rows -- right for perspective
    and orthographic alike.
    """
    dx = 2.0 * float(offset_px[0]) / max(float(size[0]), 1.0)
    dy = -2.0 * float(offset_px[1]) / max(float(size[1]), 1.0)
    out = np.array(proj, dtype=np.float64, copy=True)
    out[0] += dx * out[3]
    out[1] += dy * out[3]
    return out


def _mat(m) -> bytes:
    return np.ascontiguousarray(np.asarray(m, np.float32).T).tobytes()


class TemporalAA:
    """The between-frames state of TAA(U) and the FXAA pass."""

    def __init__(self, device, fmt: str, load_source) -> None:
        from emtk.gpu import api as wgpu

        self._wgpu = wgpu
        self.device = device
        self.format = fmt
        self._load = load_source
        self.mode = "off"
        self.samples = 16
        #: The sharpening strength in [0, 1] (PRD-129 G4); 0 runs nothing.
        self.sharpen = 0.0
        #: Whether the last :meth:`resolve` sharpened its frame.
        self.sharpened = False
        #: A :class:`~chimol.render.gpu_timer.GpuTimer` stamping the sharpen
        #: pass (benchmarks), or ``None``.
        self.timer = None
        self._pipelines: dict = {}
        self._history: list = []
        self._history_size = None
        self._read = 0
        self._sampler = None
        self._params = None
        #: Running count of accumulated still samples; 0 = no usable history.
        self.n = 0
        self._has_history = False
        self._last_view = None
        self._last_fingerprint = None
        self._prev_vp = None
        self._prev_viewport = None
        self._motion_index = 0
        self.moving = False
        #: The scene can change without its fingerprint changing (streaming).
        self.volatile = False

    # -- per frame -----------------------------------------------------------
    def configure(self, mode: str, samples: int, sharpen: float = 0.0) -> None:
        try:
            self.sharpen = min(max(float(sharpen), 0.0), 1.0)
        except (TypeError, ValueError):
            self.sharpen = 0.0
        mode = mode if mode in MODES else "off"
        if mode != self.mode:
            self.reset()
            if mode == "off":
                self.release()
        self.mode = mode
        self.samples = max(int(samples), 1)

    def reset(self) -> None:
        """Forget the history (a new scene, a resize, a mode change)."""
        self.n = 0
        self._has_history = False
        self._prev_vp = None

    def release(self) -> None:
        """Free every target (``antialias off`` costs nothing)."""
        self._history = []
        self._history_size = None

    def begin(self, view_key, fingerprint, size) -> tuple[float, float]:
        """Classify this frame and return its jitter in render pixels.

        ``view_key`` is the camera (anything comparable), ``fingerprint`` what
        the scene draws, ``size`` the output size. Returns the jitter offset.
        """
        if self.mode != "taa":
            return 0.0, 0.0
        if self._history_size != tuple(size):
            self.reset()
        if fingerprint != self._last_fingerprint:
            self.reset()
        moving = self._last_view is not None and view_key != self._last_view
        self._last_view = view_key
        self._last_fingerprint = fingerprint
        self.moving = moving
        if moving:
            # Restart the still count; jitter on a cycle so TAAU still
            # gathers sub-pixel samples while the camera moves.
            self.n = 0
            self._motion_index = self._motion_index % 8 + 1
            return jitter(self._motion_index)
        return jitter(self.n)

    @property
    def converged(self) -> bool:
        """Still, unchanged, and every sample taken: present the history."""
        return (self.mode == "taa" and self._has_history and not self.moving
                and self.n >= self.samples)

    def accumulating(self) -> bool:
        """Whether another (still) frame would still improve the picture."""
        return self.mode == "taa" and not self.converged and self._last_view is not None

    # -- resources -----------------------------------------------------------
    def warm(self) -> None:
        """Compile the three passes now (the first TAA frame took 246 ms and
        the first converged one 85 ms on an M1 Pro, compiling them)."""
        self._pipeline("fs_taa", True)
        self._pipeline("fs_present", False)
        self._pipeline("fs_fxaa", False)
        self._pipeline("fs_upscale", False)
        if self.sharpen > 0.0:
            self._pipeline("fs_taa_history", None)
            self._pipeline("fs_sharpen", False)

    def _pipeline(self, entry: str, two_targets):
        """``two_targets``: True the frame and the history, False the frame,
        ``None`` the history alone."""
        hit = self._pipelines.get(entry)
        if hit is not None:
            return hit
        wgpu = self._wgpu
        module = self._pipelines.get("_module")
        if module is None:
            module = self.device.create_shader_module(code=self._load("temporal.wgsl"))
            self._pipelines["_module"] = module
        targets = [] if two_targets is None else [{"format": self.format}]
        if two_targets or two_targets is None:
            targets.append({"format": "rgba16float"})
        pipeline = self.device.create_render_pipeline(
            layout="auto",
            vertex={"module": module, "entry_point": "vs_full", "buffers": []},
            fragment={"module": module, "entry_point": entry, "targets": targets},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._pipelines[entry] = pipeline
        return pipeline

    def _ensure(self, size) -> None:
        wgpu = self._wgpu
        if self._sampler is None:
            self._sampler = self.device.create_sampler(
                mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear)
            self._params = self.device.create_buffer(
                size=_PARAMS_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        if self.mode == "taa" and self._history_size != tuple(size):
            self._history = [
                self.device.create_texture(
                    size=(int(size[0]), int(size[1]), 1), format="rgba16float",
                    usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
                for _ in range(2)]
            self._history_size = tuple(size)
            self.reset()

    def _write_params(self, vp, viewport, size, src_size, weight, has_history, reversed_z,
                      clamp: bool = True, tex_size=None) -> None:
        prev_vp = self._prev_vp if self._prev_vp is not None else vp
        prev_viewport = self._prev_viewport if self._prev_viewport is not None else viewport
        b = bytearray()
        b += _mat(np.linalg.inv(np.asarray(vp, np.float64)))
        b += _mat(prev_vp)
        b += np.asarray(viewport, np.float32).tobytes()
        b += np.asarray(prev_viewport, np.float32).tobytes()
        b += np.array([size[0], size[1], src_size[0], src_size[1]], np.float32).tobytes()
        b += np.array([weight, 1.0 if has_history else 0.0, 1.0 if reversed_z else 0.0,
                       1.0 if clamp else 0.0],
                      np.float32).tobytes()
        # The source texture may be larger than the frame drawn into it
        # (PRD-128 WP7b: fixed-size targets, a sub-rectangle per scale).
        tex = tex_size if tex_size is not None else src_size
        b += np.array([src_size[0] / max(tex[0], 1), src_size[1] / max(tex[1], 1),
                       tex[0], tex[1]], np.float32).tobytes()
        b += np.array([self.sharpen, 0.0, 0.0, 0.0], np.float32).tobytes()
        self.device.queue.write_buffer(self._params, 0, bytes(b))

    def _group(self, pipeline, entries):
        return self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0), entries=entries)

    # -- passes --------------------------------------------------------------
    def resolve(self, encoder, target_view, colour_view, depth_view, *, vp, viewport,
                size, src_size, reversed_z: bool, tex_size=None) -> None:
        """Blend this frame into the history and write ``target_view``.

        ``vp`` is this frame's *unjittered* view-projection, ``viewport`` the
        scene rectangle in output pixels, ``src_size`` the current frame's
        size (smaller than ``size`` under dynamic resolution).
        """
        self._ensure(size)
        if self.mode == "fxaa":
            self._write_params(vp, viewport, size, src_size, 1.0, False, reversed_z,
                               tex_size=tex_size)
            pipeline = self._pipeline("fs_fxaa", False)
            group = self._group(pipeline, [
                {"binding": 0, "resource": {"buffer": self._params, "offset": 0, "size": _PARAMS_BYTES}},
                {"binding": 1, "resource": colour_view},
                {"binding": 4, "resource": self._sampler},
            ])
            rp = encoder.begin_render_pass(color_attachments=[{
                "view": target_view, "load_op": "clear", "store_op": "store",
                "clear_value": (0.0, 0.0, 0.0, 1.0)}])
            rp.set_pipeline(pipeline)
            rp.set_bind_group(0, group)
            rp.draw(3, 1, 0, 0)
            rp.end()
            return
        has_history = self._has_history
        weight = MOTION_WEIGHT if self.moving else 1.0 / (self.n + 1.0)
        if not has_history:
            weight = 1.0
        # Clamp while the camera moves, and always when the scene can change
        # under an unchanged fingerprint (a streamed container, a volume).
        clamp = self.moving or self.volatile
        self._write_params(vp, viewport, size, src_size, weight, has_history, reversed_z,
                           clamp, tex_size=tex_size)
        read, write = self._history[self._read], self._history[1 - self._read]
        # PRD-129 G4: sharpen a moving or upscaled frame (see the module
        # docstring for why a still full-resolution one is left alone).
        sharpen = (self.sharpen > 0.0 and has_history
                   and (self.moving or tuple(src_size) != tuple(size)))
        self.sharpened = sharpen
        pipeline = self._pipeline("fs_taa_history" if sharpen else "fs_taa",
                                  None if sharpen else True)
        group = self._group(pipeline, [
            {"binding": 0, "resource": {"buffer": self._params, "offset": 0, "size": _PARAMS_BYTES}},
            {"binding": 1, "resource": colour_view},
            {"binding": 2, "resource": read.create_view()},
            {"binding": 3, "resource": depth_view},
            {"binding": 4, "resource": self._sampler},
        ])
        write_view = write.create_view()
        attachments = [
            {"view": write_view, "load_op": "clear", "store_op": "store",
             "clear_value": (0.0, 0.0, 0.0, 0.0)}]
        if not sharpen:
            attachments.insert(0, {"view": target_view, "load_op": "clear",
                                   "store_op": "store", "clear_value": (0.0, 0.0, 0.0, 1.0)})
        stamps = self.timer.named_writes("taa") if self.timer is not None else None
        rp = encoder.begin_render_pass(color_attachments=attachments,
                                       **({"timestamp_writes": stamps} if stamps else {}))
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, group)
        rp.draw(3, 1, 0, 0)
        rp.end()
        if sharpen:
            self._sharpen(encoder, target_view, write_view)
        self._read = 1 - self._read
        self._has_history = True
        self._prev_vp = np.asarray(vp, np.float64).copy()
        self._prev_viewport = tuple(float(v) for v in viewport)
        if not self.moving:
            self.n = min(self.n + 1, self.samples)

    def _sharpen(self, encoder, target_view, resolved_view) -> None:
        """The contrast-adaptive sharpen (``fs_sharpen``): ``resolved_view``
        (the history just written, output size) into ``target_view``."""
        pipeline = self._pipeline("fs_sharpen", False)
        group = self._group(pipeline, [
            {"binding": 0, "resource": {"buffer": self._params, "offset": 0, "size": _PARAMS_BYTES}},
            {"binding": 2, "resource": resolved_view},
        ])
        descriptor = {"color_attachments": [{
            "view": target_view, "load_op": "clear", "store_op": "store",
            "clear_value": (0.0, 0.0, 0.0, 1.0)}]}
        stamps = self.timer.named_writes("sharpen") if self.timer is not None else None
        if stamps is not None:
            descriptor["timestamp_writes"] = stamps
        rp = encoder.begin_render_pass(**descriptor)
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, group)
        rp.draw(3, 1, 0, 0)
        rp.end()

    def upscale(self, encoder, target_view, colour_view, *, size, src_size) -> None:
        """Bilinear upscale of a reduced-scale frame drawn into ``colour_view``'s
        top-left ``src_size`` (no history; works in any mode)."""
        self._ensure(size)
        pipeline = self._pipeline("fs_upscale", False)
        self._write_params(np.eye(4), (0, 0, 1, 1), size, src_size, 1.0, False, True,
                           tex_size=size)
        group = self._group(pipeline, [
            {"binding": 0, "resource": {"buffer": self._params, "offset": 0, "size": _PARAMS_BYTES}},
            {"binding": 1, "resource": colour_view},
            {"binding": 4, "resource": self._sampler},
        ])
        rp = encoder.begin_render_pass(color_attachments=[{
            "view": target_view, "load_op": "clear", "store_op": "store",
            "clear_value": (0.0, 0.0, 0.0, 1.0)}])
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, group)
        rp.draw(3, 1, 0, 0)
        rp.end()

    def present(self, encoder, target_view, size) -> None:
        """Write the converged history to ``target_view`` (no scene drawn)."""
        pipeline = self._pipeline("fs_present", False)
        self._write_params(np.eye(4), (0, 0, 1, 1), size, size, 0.0, True, True)
        group = self._group(pipeline, [
            {"binding": 0, "resource": {"buffer": self._params, "offset": 0, "size": _PARAMS_BYTES}},
            {"binding": 2, "resource": self._history[self._read].create_view()},
            {"binding": 4, "resource": self._sampler},
        ])
        rp = encoder.begin_render_pass(color_attachments=[{
            "view": target_view, "load_op": "clear", "store_op": "store",
            "clear_value": (0.0, 0.0, 0.0, 1.0)}])
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, group)
        rp.draw(3, 1, 0, 0)
        rp.end()


def resolve_mode(antialias: Optional[str], render_mode: Optional[str]) -> str:
    """The effective mode: an explicit ``antialias`` wins, ``auto`` follows the preset."""
    from .presets import preset_value  # noqa: PLC0415

    value = str(antialias or "auto").lower()
    if value in MODES:
        return value
    return str(preset_value(render_mode, "antialias"))
