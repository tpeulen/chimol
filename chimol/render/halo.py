"""The selection halo: an outline that hugs what is selected.

PyMOL marks a selection with square markers at each atom; ChimeraX draws an
outline around the selected geometry. This is the second, as a setting
(``selection_indicator markers|halo|both``, default ``markers``), with the
markers kept.

How
---
1. **Which rows are selected.** The scene already carries the selected atoms'
   positions -- the marker object (``meta["glyph"] == "selection"``) is built
   from them -- so a row of a sphere, stick or atom-sphere mesh is selected
   when its atom's position is one of those (keys on a 1e-3 grid; a stick
   when either end is -- sticks are drawn as half-bonds, atom to midpoint). No new plumbing through the scene builders,
   and every representation that draws atoms at their positions is covered.
2. **The mask.** After the scene pass the flagged objects are drawn again
   with a ``vs_mask``/``fs_mask`` pair (`impostor.wgsl`, `cylinder.wgsl`,
   `mesh.wgsl`): a second vertex buffer holds one flag per row, unselected
   rows are thrown away in the vertex stage, and the rest are depth-tested
   against the frame's own depth (nudged towards the eye by a relative 1e-4)
   into an ``r8unorm`` mask -- 1 exactly where a selected primitive is the
   visible surface.
3. **The halo.** After the temporal resolve, at output resolution (the
   outline's rule), ``fs_halo`` (`silhouette.wgsl`) paints every pixel
   outside the mask within ``selection_halo_width`` pixels of it (bilinear
   samples at texel corners, each answering for a 2x2 block of the 0/1 mask).

Why not from the visibility buffer's ids, as the PRD first had it: the id
target only holds the objects that take the visibility buffer -- impostor
spheres above 20k atoms. A small structure draws its spheres as a mesh, and
sticks and cartoons stay forward (measured: the visibility buffer is slower
for them), so an id-only halo would miss the common case of selecting part
of an ordinary protein.

Cartoons and surfaces carry no per-atom rows; a selection shows on them
through the atoms drawn with them, as the markers do.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

#: The kinds a mask can be drawn for: (vertex step mode, flag location).
MASK_KINDS = {
    "impostor": ("instance", 3),
    "cylinder": ("instance", 5),
    "mesh": ("vertex", 4),
}

#: The grid selected positions and row positions are compared on.
KEY_GRID = 1e-3

#: Relative nudge of the mask's depth towards the eye (see `fs_mask`).
DEPTH_NUDGE = 1e-4


def settings() -> tuple[str, float, tuple]:
    """``(indicator, width_px, colour)`` from the live ``selection`` section."""
    from ..core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415

    section = _DISPLAY_CONFIG.get("selection")
    section = section if isinstance(section, dict) else {}
    indicator = str(section.get("indicator", "markers") or "markers").lower()
    if indicator not in ("markers", "halo", "both"):
        indicator = "markers"
    width = float(section.get("halo_width", 3.0) or 3.0)
    colour = tuple(float(c) for c in (section.get("color") or (1.0, 0.2, 0.6, 1.0)))
    if len(colour) == 3:
        colour = (*colour, 1.0)
    return indicator, max(0.5, min(width, 8.0)), colour[:4]


def is_marker(obj) -> bool:
    return obj.geometry.meta.get("glyph") == "selection"


def selected_positions(scene) -> Optional[np.ndarray]:
    """The selected atoms' positions, from the scene's marker objects."""
    parts = [np.asarray(o.geometry.positions, dtype=np.float64).reshape(-1, 3)
             for o in scene.objects if is_marker(o)]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else None


def _keys(points) -> np.ndarray:
    """Positions as hashable rows on the comparison grid (a void view)."""
    grid = np.round(np.asarray(points, dtype=np.float64) / KEY_GRID).astype(np.int64)
    grid = np.ascontiguousarray(grid.reshape(-1, 3))
    return grid.view(np.dtype((np.void, 24))).reshape(-1)


def row_flags(geom, kind: str, selected_keys: np.ndarray, members) -> Optional[np.ndarray]:
    """``uint32`` per row of ``geom``'s vertex buffer (1 = selected), or None.

    ``members`` is the pack-time row permutation of a points geometry (the
    vertex buffer is in that order), or None.
    """
    if kind == "impostor":
        pos = np.asarray(geom.positions)
        if members is not None:
            pos = pos[members]
        flags = np.isin(_keys(pos), selected_keys)
    elif kind == "cylinder":
        ends = np.asarray(geom.positions).reshape(-1, 3)
        n = ends.shape[0] // 2
        hit = np.isin(_keys(ends[: 2 * n]), selected_keys).reshape(n, 2)
        # Either end: the builder draws a bond as two half-sticks, atom to
        # midpoint, so a half belongs to the selected atom it starts at.
        flags = hit[:, 0] | hit[:, 1]
    elif kind == "mesh":
        spheres = geom.meta.get("spheres")
        if not isinstance(spheres, dict) or "centers" not in spheres:
            return None
        centres = np.asarray(spheres["centers"]).reshape(-1, 3)
        count = int(geom.vertex_count)
        if not len(centres) or count % len(centres):
            return None
        flags = np.repeat(np.isin(_keys(centres), selected_keys), count // len(centres))
    else:
        return None
    if not flags.any():
        return None
    return flags.astype(np.uint32)


class SelectionHalo:
    """Per-renderer state: mask target, mask pipelines, flag buffers, halo pass."""

    def __init__(self, renderer) -> None:
        self.renderer = renderer
        self.device = renderer.device
        self._pipelines: dict = {}
        self._mask = None
        self._mask_size = None
        self._flags: dict = {}
        self._halo = None
        self.live = False        # whether the mask holds a selection this frame

    # -- resources -------------------------------------------------------
    def mask_view(self):
        r = self.renderer
        size = (r.width, r.height)
        if self._mask_size != size:
            wgpu = r._wgpu
            self._mask = self.device.create_texture(
                size=(size[0], size[1], 1), format="r8unorm",
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
                | wgpu.TextureUsage.COPY_SRC)
            self._mask_view = self._mask.create_view()
            self._mask_size = size
        return self._mask_view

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
        step, flag_location = MASK_KINDS[kind]
        pipeline = self.device.create_render_pipeline(
            layout=r._pipeline_layout,
            vertex={"module": module, "entry_point": "vs_mask", "buffers": [
                {"array_stride": offset, "step_mode": spec.step_mode, "attributes": attributes},
                {"array_stride": 4, "step_mode": step, "attributes": [
                    {"format": "uint32", "offset": 0, "shader_location": flag_location}]},
            ]},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": False,
                "depth_compare": (wgpu.CompareFunction.greater_equal if CHIMOL_REVERSED_Z
                                  else wgpu.CompareFunction.less_equal),
            },
            fragment={"module": module, "entry_point": "fs_mask",
                      "targets": [{"format": "r8unorm"}]},
            primitive={"topology": spec.topology, "cull_mode": wgpu.CullMode.none},
        )
        self._pipelines[kind] = pipeline
        return pipeline

    def flag_buffer(self, geom, kind: str, selected: np.ndarray):
        """The flag vertex buffer of ``geom`` for this selection (cached), or None."""
        key = (id(geom), kind)
        sig = (selected.shape[0], hash(selected.tobytes()))
        hit = self._flags.get(key)
        if hit is not None and hit[0] is geom and hit[1] == sig:
            return hit[2]
        from .wgpu_backend import WgpuMeshRenderer  # noqa: PLC0415

        members = WgpuMeshRenderer._members(geom) if kind == "impostor" else None
        flags = row_flags(geom, kind, _keys(selected), members)
        buffer = None
        if flags is not None:
            buffer = self.device.create_buffer_with_data(
                data=flags, usage=self.renderer._wgpu.BufferUsage.VERTEX)
        self._flags[key] = (geom, sig, buffer)
        while len(self._flags) > 64:
            self._flags.pop(next(iter(self._flags)))
        return buffer

    # -- the halo pass ---------------------------------------------------
    def _halo_pipeline(self):
        if self._halo is not None:
            return self._halo
        r = self.renderer
        wgpu = r._wgpu
        from .wgpu_backend import load_wgsl  # noqa: PLC0415

        r._build_silhouette_pipeline()        # the uniform layout it shares
        self._texture_layout = self.device.create_bind_group_layout(entries=[
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float}},
            {"binding": 3, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": wgpu.SamplerBindingType.filtering}}])
        self._sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear)
        module = self.device.create_shader_module(code=load_wgsl("silhouette.wgsl"))
        self._halo = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[r._silhouette_uniform_layout, self._texture_layout]),
            vertex={"module": module, "entry_point": "vs_outline", "buffers": []},
            fragment={"module": module, "entry_point": "fs_halo", "targets": [{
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
        return self._halo

    def draw_halo(self, render_pass, size, width_px: float, colour) -> list:
        """The halo over the presented frame; returns resources to keep alive."""
        r = self.renderer
        wgpu = r._wgpu
        pipeline = self._halo_pipeline()
        tw, th = r.width, r.height
        dw, dh = size
        data = np.array([0.0, 0.0, float(width_px), 0.0, *colour,
                         1.0 / max(tw, 1), 1.0 / max(th, 1), dw / max(tw, 1), dh / max(th, 1)],
                        dtype=np.float32)
        ubo = self.device.create_buffer_with_data(data=data, usage=wgpu.BufferUsage.UNIFORM)
        uniforms = self.device.create_bind_group(
            layout=r._silhouette_uniform_layout,
            entries=[{"binding": 0, "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}}])
        texture = self.device.create_bind_group(
            layout=self._texture_layout,
            entries=[{"binding": 2, "resource": self.mask_view()},
                     {"binding": 3, "resource": self._sampler}])
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, uniforms)
        render_pass.set_bind_group(1, texture)
        render_pass.draw(6, 1, 0, 0)
        return [ubo, uniforms, texture]
