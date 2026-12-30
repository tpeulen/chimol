"""``PipelineRegistry``: which render pipeline draws which geometry, as data.

The WebGPU backend had one table (``_PIPELINES``: shader, vertex layout,
topology, step mode) and three ladders that had to agree with it -- which
pipeline a ``Geometry.kind`` maps to (``pipeline_for``), how each kind is
interleaved into its vertex layout, and how each kind is drawn (instanced
quads, a line list, an indexed mesh). This module is those four things as
one :class:`PipelineSpec` per kind, in a registry a plugin can add to: a new
shader is ``add_pipeline(spec)`` and a builder that emits its
``geometry_kind``.

Kinds the *scene* speaks (``Geometry.kind``): ``mesh``, ``points``,
``cylinders``, ``line``, ``gauss``, ``text``. Kinds the *backend* speaks
(pipeline names): ``mesh``, ``impostor``, ``marker``, ``cylinder``, ``line``.
The registry maps the first to the second; ``gauss`` (a two-pass screen-space
surface of its own) and ``text`` (drawn as chrome) stay outside it.

The shader is a file name in the shared ``wgsl`` directory or an absolute
path; either way it is read through the backend's ``load_wgsl`` so it gets
the same prelude, and so the browser build ships it unmodified.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass(frozen=True)
class DrawRule:
    """How a pipeline issues its draw call.

    ``mode`` is ``"indexed"`` (an index buffer, one instance),
    ``"instanced"`` (``vertices_per_instance`` vertices derived from the
    vertex index, ``instances(geometry)`` instances), ``"vertex_list"``
    (``count(geometry)`` vertices, one instance) or ``"instanced_indexed"``
    (an index buffer drawn ``geometry.instance_count`` times).
    """

    mode: str = "indexed"
    vertices_per_instance: int = 6
    instances: Optional[Callable[[object], int]] = None
    count: Optional[Callable[[object], int]] = None

    def instance_count(self, geometry) -> int:
        if self.instances is not None:
            return int(self.instances(geometry))
        if self.mode == "instanced_indexed":
            return int(getattr(geometry, "instance_count", 1))
        return int(geometry.vertex_count)

    def vertex_count(self, geometry) -> int:
        if self.count is not None:
            return int(self.count(geometry))
        return int(geometry.vertex_count)


@dataclass(frozen=True)
class PipelineSpec:
    """One render pipeline: what it draws, how the data is laid out, how it is issued."""

    kind: str                                   # the pipeline name (backend vocabulary)
    geometry_kind: str                          # the Geometry.kind it draws
    shader: str                                 # file in WGSL_DIR, or an absolute path
    attributes: tuple[tuple[str, int], ...]     # (wgpu vertex format, float count) per location
    topology: str                               # "triangle-list" | "line-list" | ...
    step_mode: str                              # "vertex" | "instance"
    interleave: Callable[[object], np.ndarray]  # geometry -> (n, floats) float32 array
    draw: DrawRule = DrawRule()
    #: Beyond the kind match, may this pipeline take this geometry? (``None`` = yes.)
    accepts: Optional[Callable[[object], bool]] = None
    #: Higher wins when several pipelines accept the same geometry kind.
    priority: int = 0
    #: A closed shell: translucent draws get the depth pre-pass (single-layer transparency).
    closed: bool = False
    #: Which fragment entry point to build. Two pipelines can then share one
    #: shader file -- the analytic-depth sphere and the early-Z one differ by
    #: eight lines, and a second copy of the file is a second thing to keep in
    #: step.
    fragment_entry: str = "fs_main"
    #: Which vertex entry point to build (PRD-128 WP4's culled instanced
    #: impostor reads its instance through a compacted id list).
    vertex_entry: str = "vs_main"
    #: Extra bind groups the shader declares, in group order after the uniforms
    #: (group 0). ``"instances"`` = a read-only storage buffer of per-instance
    #: ``mat4x4 + vec4`` at group 1, filled from ``PackedGeometry.instance_*``.
    bind_groups: tuple[str, ...] = ()


class PipelineRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, PipelineSpec] = {}
        self._owners: dict[str, list[str]] = {}

    def register(self, spec: PipelineSpec, *, owner: str = "core") -> bool:
        if spec.kind in self._specs:
            return False
        self._specs[spec.kind] = spec
        self._owners.setdefault(owner, []).append(spec.kind)
        return True

    def unregister_owner(self, owner: str) -> None:
        for kind in self._owners.pop(owner, []):
            self._specs.pop(kind, None)

    def _ensure_builtin(self) -> None:
        # The built-ins are registered by the backend module (it owns the
        # interleave code); asking the registry before any backend was imported
        # pulls it in, so `pipeline_for` answers the same everywhere. A plugin's
        # pipeline can be here first: the registry is not empty then, but still
        # without the built-ins.
        if "mesh" not in self._specs:
            import importlib  # noqa: PLC0415

            importlib.import_module("chimol.render.wgpu_backend")

    def get(self, kind: str) -> Optional[PipelineSpec]:
        self._ensure_builtin()
        return self._specs.get(kind)

    def kinds(self) -> list[str]:
        return list(self._specs)

    def specs(self) -> list[PipelineSpec]:
        return list(self._specs.values())

    def pipeline_for(self, geometry) -> Optional[str]:
        """The pipeline kind that draws *geometry*, or ``None`` if none does."""
        self._ensure_builtin()
        best: Optional[PipelineSpec] = None
        for spec in self._specs.values():
            if spec.geometry_kind != geometry.kind:
                continue
            if spec.accepts is not None and not spec.accepts(geometry):
                continue
            if best is None or spec.priority > best.priority:
                best = spec
        return None if best is None else best.kind


PIPELINES = PipelineRegistry()


# --------------------------------------------------------------------------- #
# The built-in pipelines: the table the backend always had, plus its rules.
# --------------------------------------------------------------------------- #
def _has_indices(g) -> bool:
    return g.indices is not None and int(np.asarray(g.indices).size) > 0


def _is_instanced(g) -> bool:
    return getattr(g, "instance_transforms", None) is not None


def _line_count(g) -> int:
    return int(np.asarray(g.indices).size) if g.indices is not None else int(g.vertex_count)


def register_builtin(interleave_mesh, interleave_impostors, interleave_cylinders, interleave_lines) -> None:
    """Register the built-in kinds with the backend's interleave functions.

    Called once by the backend module, which owns the packing code (it is
    numpy over the geometry arrays and stays beside the shaders it feeds).
    """
    if PIPELINES.get("mesh") is not None:
        return
    P = PipelineSpec
    for spec in (
        # position(3, sint16x4 delta, spare w) normal(3, sint16x4, spare w)
        # colour(4, unorm8x4) occlusion(1)
        P("mesh", "mesh", "mesh.wgsl",
          (("sint16x4", 4), ("sint16x4", 4), ("unorm8x4", 4), ("float32", 1)),
          "triangle-list", "vertex", interleave_mesh, DrawRule("indexed"),
          accepts=lambda g: _has_indices(g) and not _is_instanced(g), closed=True),
        # PRD-128 WP9: the same mesh with its section cut capped (back faces
        # seen through the cut drawn as the cap, at the plane's depth). Never
        # routed to by a geometry; the backend asks for it under a section.
        P("mesh_capped", "mesh", "mesh.wgsl",
          (("sint16x4", 4), ("sint16x4", 4), ("unorm8x4", 4), ("float32", 1)),
          "triangle-list", "vertex", interleave_mesh, DrawRule("indexed"),
          accepts=lambda g: False, closed=True, fragment_entry="fs_capped"),
        # The same mesh, drawn N times from a storage buffer of transforms.
        P("mesh_instanced", "mesh", "mesh_instanced.wgsl",
          (("sint16x4", 4), ("sint16x4", 4), ("unorm8x4", 4), ("float32", 1)),
          "triangle-list", "vertex", interleave_mesh, DrawRule("instanced_indexed"),
          accepts=lambda g: _has_indices(g) and _is_instanced(g), closed=True, priority=1,
          bind_groups=("instances",)),
        # sphere(4: xyz centre + radius) colour(4, unorm8x4) occlusion(1), one per instance.
        # The colour is packed to 4 bytes at the upload boundary
        # (`WgpuMeshRenderer.pack_impostor_rows`); the unorm8x4 vertex format
        # feeds the shader's `vec4<f32>` already normalised to 0..1.
        P("impostor", "points", "impostor.wgsl",
          (("float32x4", 4), ("unorm8x4", 4), ("float32", 1)),
          "triangle-list", "instance", interleave_impostors, DrawRule("instanced", 6),
          accepts=lambda g: bool(g.vertex_count) and not _is_instanced(g) and g.meta.get("glyph") != "selection"),
        # The same sphere impostors, drawn N times in ONE GPU draw call from storage buffers.
        P("impostor_instanced", "points", "impostor_instanced.wgsl",
          (), "triangle-list", "instance", None,
          DrawRule("instanced", 6, instances=lambda g: getattr(g, "instance_count", 1) * g.vertex_count),
          accepts=lambda g: bool(g.vertex_count) and _is_instanced(g) and g.meta.get("glyph") != "selection",
          priority=2, bind_groups=("instances_points",)),
        # PRD-128 WP4: the instanced impostors the GPU cull kept, one indirect
        # draw; `instance_index` indexes the compacted `copy * M + atom` list.
        # Never routed to by a geometry -- the backend asks for it by name.
        P("impostor_instanced_culled", "points", "impostor_instanced.wgsl",
          (), "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, bind_groups=("instances_points_culled",),
          vertex_entry="vs_culled"),
        # The `.chm.pto` streaming row: 16 bytes per atom, read straight from
        # the mapped container. There is no interleave step at all -- the
        # payload *is* the vertex buffer, which is the whole claim of the
        # format. `geometry_kind` is "chunk", a kind no Scene emits, so
        # `pipeline_for` never routes an object here; the container draw asks
        # for this pipeline by name.
        P("chunk_impostor", "chunk", "chunk_impostor.wgsl",
          (("sint16x4", 4), ("unorm8x4", 4)),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False),
        # The same rows and the same vertex stage, without the per-pixel depth:
        # what a chunk whose spheres are a few pixels across is drawn with, so
        # the GPU can reject hidden fragments before shading them.
        P("chunk_impostor_fast", "chunk", "chunk_impostor.wgsl",
          (("sint16x4", 4), ("unorm8x4", 4)),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, fragment_entry="fs_flat"),
        # The same rows again, fading: drawn blended while a chunk hands over
        # to its children (or takes over from them), at the weight the
        # traversal gave it.
        P("chunk_impostor_fade", "chunk", "chunk_impostor.wgsl",
          (("sint16x4", 4), ("unorm8x4", 4)),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, fragment_entry="fs_fade"),
        # A parent level of a container: one anisotropic Gaussian per eight
        # children, splatted. Blended rather than opaque -- a Gaussian has no
        # silhouette to depth-test against -- so the container draws these
        # after its atoms, back to front.
        P("chunk_gauss", "chunk", "chunk_gauss.wgsl",
          (("sint16x4", 4), ("unorm8x4", 4), ("unorm16x4", 4), ("snorm8x4", 4)),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False),
        # The same ellipsoids, fading, for a level mid-handover.
        P("chunk_gauss_fade", "chunk", "chunk_gauss.wgsl",
          (("sint16x4", 4), ("unorm8x4", 4), ("unorm16x4", 4), ("snorm8x4", 4)),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, fragment_entry="fs_fade"),
        # PRD-128 WP4: the same five, drawn from the container's chunk pool --
        # rows from one storage buffer, per-chunk values from a table, the
        # instance's cluster from the GPU cull's id list (`render/chunk_pool.py`).
        P("chunk_impostor_pool", "chunk", "chunk_impostor.wgsl", (),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, vertex_entry="vs_pool", bind_groups=("chunk_pool",)),
        P("chunk_impostor_fast_pool", "chunk", "chunk_impostor.wgsl", (),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, vertex_entry="vs_pool", bind_groups=("chunk_pool",),
          fragment_entry="fs_flat"),
        P("chunk_impostor_fade_pool", "chunk", "chunk_impostor.wgsl", (),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, vertex_entry="vs_pool", bind_groups=("chunk_pool",),
          fragment_entry="fs_fade"),
        P("chunk_gauss_pool", "chunk", "chunk_gauss.wgsl", (),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, vertex_entry="vs_pool", bind_groups=("chunk_pool",)),
        P("chunk_gauss_fade_pool", "chunk", "chunk_gauss.wgsl", (),
          "triangle-list", "instance", None, DrawRule("instanced", 6),
          accepts=lambda g: False, vertex_entry="vs_pool", bind_groups=("chunk_pool",),
          fragment_entry="fs_fade"),
        # PRD-130 L3: the container rows the compute rasteriser drew
        # (`chunk_raster_cs.wgsl`), shaded from the visibility buffer it left
        # -- one full-screen triangle, a fragment per covered pixel, its own
        # depth written. Asked for by name from the pooled container draw.
        P("chunk_raster_resolve", "chunk", "chunk_raster.wgsl", (),
          "triangle-list", "vertex", None, DrawRule("vertex_list", 3),
          accepts=lambda g: False, vertex_entry="vs_resolve",
          fragment_entry="fs_resolve", bind_groups=("chunk_raster",)),
        # Same instance layout as the impostor, a flat unlit stamp: the selection glyph.
        P("marker", "points", "marker.wgsl",
          (("float32x4", 4), ("unorm8x4", 4), ("float32", 1)),
          "triangle-list", "instance", interleave_impostors, DrawRule("instanced", 6),
          accepts=lambda g: bool(g.vertex_count) and g.meta.get("glyph") == "selection",
          priority=1),
        # start+radius(4) end+style(4) colour_start(4, unorm8x4) colour_end(4, unorm8x4)
        # occlusion at start and end(2, unorm16x2), one per bond
        P("cylinder", "cylinders", "cylinder.wgsl",
          (("float32x4", 4), ("float32x4", 4), ("unorm8x4", 4), ("unorm8x4", 4), ("unorm16x2", 2)),
          "triangle-list", "instance", interleave_cylinders,
          DrawRule("instanced", 6, instances=lambda g: max(g.vertex_count // 2, 0)),
          accepts=lambda g: g.vertex_count >= 2),
        # PRD-128 WP11: a line wider than a pixel, as a screen-space quad per
        # segment. The instance is two consecutive packed line rows (start,
        # end), so the vertex buffer is the line pipeline's own.
        P("line_wide", "line", "line.wgsl",
          (("float32x3", 3), ("unorm8x4", 4), ("float32x3", 3), ("unorm8x4", 4)),
          "triangle-strip", "instance", interleave_lines,
          DrawRule("instanced", 4, instances=lambda g: _line_count(g) // 2),
          accepts=lambda g: _line_count(g) >= 2
          and float(g.meta.get("width", 1.0) or 1.0) > 1.0,
          priority=1, vertex_entry="vs_wide"),
        # The same quads pulled from the line buffer by an indexed triangle
        # list over a shared index buffer (PRD-128: cheaper than the
        # instanced strip on 6QZP). Never chosen by `pipeline_for`; the forward pass draws a
        # `line_wide` geometry through it (`_draw_wide_lines`).
        P("line_wide_pull", "line", "line.wgsl", (), "triangle-list", "vertex",
          interleave_lines, DrawRule("vertex_list", count=lambda g: 3 * _line_count(g)),
          accepts=lambda g: False, vertex_entry="vs_wide_pull", fragment_entry="fs_wide",
          bind_groups=("line_rows",)),
        P("line_wide_pull_clip", "line", "line.wgsl", (), "triangle-list", "vertex",
          interleave_lines, DrawRule("vertex_list", count=lambda g: 3 * _line_count(g)),
          accepts=lambda g: False, vertex_entry="vs_wide_pull_clip",
          bind_groups=("line_rows",)),
        # position(3) colour(4, unorm8x4)
        P("line", "line", "line.wgsl",
          (("float32x3", 3), ("unorm8x4", 4)),
          "line-list", "vertex", interleave_lines, DrawRule("vertex_list", count=_line_count),
          accepts=lambda g: g.vertex_count >= 2),
    ):
        PIPELINES.register(spec, owner="core")


__all__ = ["PIPELINES", "DrawRule", "PipelineRegistry", "PipelineSpec", "register_builtin"]
