from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Material:
    """Backend-agnostic material properties for a SceneObject.

    All fields are plain Python types so they can be used by any rendering
    backend.  The renderer maps these to shader uniforms.
    """

    ambient: float = 0.55
    diffuse: float = 0.6
    specular: float = 0.3
    shininess: float = 60.0
    opacity: float = 1.0
    metallic: float = 0.0
    roughness: float = 0.5
    rim_strength: float = 0.18
    rim_power: float = 2.4
    blending: str = "normal"  # "normal" | "additive"
    #: PRD-128 WP7: a per-object ``material`` in ChimeraX's names
    #: (``reflectivity``, ``specular_reflectivity``, ``exponent``,
    #: ``ambient_reflectivity``); ``None`` draws with the global one. The
    #: fields above other than ``opacity`` predate it and stay inert, so the
    #: default picture does not move.
    lighting: Optional[dict] = None


@dataclass
class InstanceBlock:
    """Draw one geometry N times: a transform (and optionally a colour) per copy.

    The gigastructure seam. A prototype's mesh is uploaded once and drawn with
    ``draw_indexed(count, N)``; the backend binds ``transforms`` as a storage
    buffer the vertex stage indexes by ``instance_index``. ``colors``, when
    given, replaces the vertex colour per copy (``None`` keeps it); ``ids``
    name the copies for picking and hierarchy (carried, not interpreted yet).
    """

    transforms: np.ndarray                    # (N, 4, 4) float32, row-major, applied to positions
    colors: Optional[np.ndarray] = None       # (N, 4) float32 or None
    ids: Optional[np.ndarray] = None          # (N,) any, or None

    @property
    def count(self) -> int:
        return int(np.asarray(self.transforms).shape[0])


@dataclass
class Geometry:
    """Backend-agnostic geometric data for a single draw call.

    All arrays are NumPy arrays in a standard layout so they can be uploaded
    to any rendering backend (WebGPU, WebGL, etc.) without tying chimol to a
    specific library.
    """

    kind: str  # "mesh" | "line" | "points" | "cylinders" | "text"
    positions: np.ndarray
    indices: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None
    radii: Optional[np.ndarray] = None
    occlusion: Optional[np.ndarray] = None
    """Per-vertex ambient occlusion in ``[0, 1]``, 0 being fully exposed.

    Already multiplied into ``colors``; it is carried separately so a backend can
    also damp the light that does *not* come from the surface colour — ambient,
    rim, environment reflection. Without that, those terms fill the crevices back
    in and the occlusion reads as an overall dimming rather than as shape.
    """
    meta: Dict[str, Any] = field(default_factory=dict)
    # meta["labels"] -> list[str] for kind == "text"
    #: Draw this geometry once per instance (see :class:`InstanceBlock`); ``None`` = once.
    instances: Optional[InstanceBlock] = None


@dataclass
class SceneObject:
    """A logical object in the scene (cartoon, atoms, surface, overlays)."""

    id: str
    geometry: Geometry
    render_mode: str = "opaque"  # "opaque" | "transparent" | "overlay"
    material: Optional[Material] = None


@dataclass
class Scene:
    """Complete scene description for the protein viewer.

    The scene is constructed from the geometry helpers and can be
    consumed by any rendering backend. Camera parameters are stored here so
    that CPU-side picking and different GL backends see a consistent view.
    """

    objects: List[SceneObject] = field(default_factory=list)
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    radius: float = 1.0


def expand_instances(geometry: "Geometry") -> "Geometry":
    """The instanced *geometry* as one plain geometry with every copy laid out.

    For consumers that have no instancing of their own -- the ray tracer, an
    exporter, a bounds computation. The rasteriser never calls this: it draws
    the prototype once per transform.
    """
    block = geometry.instances
    if block is None:
        return geometry
    tf = np.asarray(block.transforms, dtype=np.float32)
    n = tf.shape[0]
    pos = np.asarray(geometry.positions, dtype=np.float32)
    v = pos.shape[0]
    hom = np.concatenate([pos, np.ones((v, 1), dtype=np.float32)], axis=1)      # (v, 4)
    # (n, v, 4) = hom @ M^T per instance
    world = np.einsum("vj,nij->nvi", hom, tf)[:, :, :3].reshape(n * v, 3)
    normals = None
    if geometry.normals is not None:
        nr = np.asarray(geometry.normals, dtype=np.float32)
        normals = np.einsum("vj,nij->nvi", nr, tf[:, :3, :3]).reshape(n * v, 3)
    colors = None
    if block.colors is not None:
        ic = np.asarray(block.colors, dtype=np.float32)
        colors = np.repeat(ic, v, axis=0)
    elif geometry.colors is not None:
        colors = np.tile(np.asarray(geometry.colors, dtype=np.float32), (n, 1))
    indices = None
    if geometry.indices is not None:
        idx = np.asarray(geometry.indices)
        flat = idx.reshape(-1)
        indices = (flat[None, :] + (np.arange(n, dtype=flat.dtype) * v)[:, None]).reshape(n, *idx.shape).reshape(-1, *idx.shape[1:]) if idx.ndim > 1 else (flat[None, :] + (np.arange(n, dtype=flat.dtype) * v)[:, None]).reshape(-1)
    radii = None if geometry.radii is None else np.tile(np.asarray(geometry.radii, dtype=np.float32), (n,) + (1,) * (np.asarray(geometry.radii).ndim - 1))
    occ = None if geometry.occlusion is None else np.tile(np.asarray(geometry.occlusion, dtype=np.float32), (n,) + (1,) * (np.asarray(geometry.occlusion).ndim - 1))
    return Geometry(kind=geometry.kind, positions=world, indices=indices, normals=normals,
                    colors=colors, radii=radii, occlusion=occ, meta=dict(geometry.meta), instances=None)
