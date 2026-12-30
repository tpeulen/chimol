"""``InstanceSet``: many copies of one object, as transforms -- the gigastructure seam.

An assembly's operators, a symmetry expansion, thirty copies of a nuclear
pore: the same atoms placed N times. Copying the atoms N times is what
``symexp`` still does (each copy is then a selectable object), and it is what
does not scale. An :class:`InstanceSet` on an object's state says "draw this
object's meshes once per transform" instead: the scene builder attaches an
:class:`~chimol.render.scene.InstanceBlock` to every mesh geometry the object
produces, the backend draws the prototype ``N`` times from one upload, and
the ray tracer expands the copies when it needs them.

What is instanced today: every geometry kind but text. Meshes (cartoon,
surface, tessellated balls) go through ``mesh_instanced`` -- one draw call
for all copies; impostor points, cylinders and lines are drawn once per copy
with the copy's transform folded into the view (N draw calls, one upload).
Selection and picking address the prototype's atoms; per-instance
addressing (``Mask.instances``, ``HierarchyNode.instance_range``) is a seam
left open on purpose.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass
class InstanceSet:
    """``(N, 4, 4)`` transforms, optional ``(N, 4)`` colours and ``(N,)`` ids."""

    transforms: np.ndarray
    colors: Optional[np.ndarray] = None
    ids: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        tf = np.ascontiguousarray(np.asarray(self.transforms, dtype=np.float32))
        if tf.ndim != 3 or tf.shape[1:] != (4, 4):
            raise ValueError(f"InstanceSet.transforms: expected (N, 4, 4), got {tf.shape}")
        self.transforms = tf
        if self.colors is not None:
            c = np.ascontiguousarray(np.asarray(self.colors, dtype=np.float32))
            if c.shape != (tf.shape[0], 4):
                raise ValueError(f"InstanceSet.colors: expected ({tf.shape[0]}, 4), got {c.shape}")
            self.colors = c

    @property
    def count(self) -> int:
        return int(self.transforms.shape[0])

    @classmethod
    def from_translations(cls, offsets: Sequence[Sequence[float]], colors=None) -> "InstanceSet":
        off = np.asarray(offsets, dtype=np.float32).reshape(-1, 3)
        tf = np.tile(np.eye(4, dtype=np.float32), (off.shape[0], 1, 1))
        tf[:, :3, 3] = off
        return cls(tf, colors=colors)

    @classmethod
    def grid(cls, nx: int, ny: int, nz: int, spacing: float) -> "InstanceSet":
        """``nx * ny * nz`` copies on a lattice, centred on the origin."""
        ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        offs = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1).astype(np.float32)
        offs -= offs.mean(axis=0)
        return cls.from_translations(offs * float(spacing))

    @classmethod
    def cyclic(cls, count: int, pivot=(0.0, 0.0, 0.0)) -> "InstanceSet":
        """Copies related by ``count``-fold rotation around a z-axis.

        ``pivot`` is expressed in scene coordinates.  Including the
        translation ``p - R p`` matters whenever the viewer's shared origin is
        not the symmetry origin: a plain rotation would orbit the prototype
        around the scene centre instead of rebuilding its deposited assembly.
        """
        n = max(1, int(count))
        p = np.asarray(pivot, dtype=np.float64).reshape(3)
        transforms = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
        angles = np.arange(n, dtype=np.float64) * (2.0 * np.pi / n)
        cosine, sine = np.cos(angles), np.sin(angles)
        transforms[:, 0, 0] = cosine
        transforms[:, 0, 1] = -sine
        transforms[:, 1, 0] = sine
        transforms[:, 1, 1] = cosine
        transforms[:, :3, 3] = p - np.einsum("nij,j->ni", transforms[:, :3, :3], p)
        return cls(transforms)

    def block(self):
        """The render-side :class:`~chimol.render.scene.InstanceBlock`."""
        from ...render.scene import InstanceBlock  # noqa: PLC0415

        return InstanceBlock(transforms=self.transforms, colors=self.colors, ids=self.ids)

    def bounds_radius(self, radius: float) -> float:
        """The radius of a sphere holding every copy of a prototype of *radius*."""
        centres = self.transforms[:, :3, 3]
        if centres.shape[0] == 0:
            return float(radius)
        return float(np.linalg.norm(centres, axis=1).max() + radius)


__all__ = ["InstanceSet"]
