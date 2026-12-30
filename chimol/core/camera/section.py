"""Section planes: the value type, and how to blend two of them.

Why this is its own module
--------------------------
The renderer wants four ``(nx, ny, nz, d)`` tuples and nothing else, and that
is all the viewer used to keep. It is not enough to *animate* from, and
animation is what a section tool grows into: sweeping a cut through a cell is
the shot everyone wants, and `mview` will need to key it.

Three things a keyframe needs that a bare tuple cannot give:

* **Identity.** A keyframe refers to "that plane", and a list index stops
  meaning that the moment another plane is added or removed. Each plane carries
  an ``id`` that outlives reordering.
* **A blend that is correct.** Interpolating two unit normals component-wise
  shortens them -- halfway between ``+x`` and ``+y`` has length 0.71, so the
  plane's offset silently changes meaning mid-sweep. :func:`blend` rotates one
  normal into the other along the arc between them.
* **A form that survives a round trip.** Plain floats and strings, so a
  keyframe, a session file and a `.cml` script can all hold one.

Kept free of the viewer so it can be tested, and animated, without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import count
from typing import Iterable, Sequence

import numpy as np

_ids = count(1)


@dataclass(frozen=True)
class SectionPlane:
    """One cutting plane: keep the half-space ``n . x + offset >= 0``."""

    normal: tuple = (0.0, 0.0, 1.0)
    offset: float = 0.0
    #: Stable across reordering; what a keyframe names.
    id: int = field(default_factory=lambda: next(_ids))
    #: Free-text, for a panel row and for `slice list`.
    name: str = ""
    enabled: bool = True
    #: PRD-128 WP9: the id of the one object this plane cuts; "" cuts all.
    object: str = ""

    def __post_init__(self) -> None:
        vector = np.asarray(self.normal, dtype=float)
        if vector.shape != (3,):
            raise ValueError("a section normal is three numbers")
        length = float(np.linalg.norm(vector))
        if length < 1e-12:
            raise ValueError("a section plane needs a non-zero normal")
        object.__setattr__(self, "normal", tuple(vector / length))
        object.__setattr__(self, "offset", float(self.offset))

    @property
    def vector(self) -> tuple:
        """``(nx, ny, nz, d)``."""
        return (*self.normal, self.offset)

    @property
    def row(self) -> tuple:
        """What the renderer takes: :attr:`vector`, plus the object id when it cuts one."""
        return (*self.vector, self.object) if self.object else self.vector

    def moved_to(self, position: float) -> "SectionPlane":
        """The same plane, cutting at ``position`` along its own normal."""
        return replace(self, offset=-float(position))

    @property
    def position(self) -> float:
        """Where the plane sits along its normal (the inverse of `moved_to`)."""
        return -self.offset

    def flipped(self) -> "SectionPlane":
        """The same cut, keeping the other side."""
        return replace(self, normal=tuple(-v for v in self.normal),
                       offset=-self.offset)

    def as_dict(self) -> dict:
        """A plain-data form for a keyframe, a session or a script."""
        out = {"id": int(self.id), "name": str(self.name),
               "normal": [float(v) for v in self.normal],
               "offset": float(self.offset), "enabled": bool(self.enabled)}
        if self.object:
            out["object"] = str(self.object)
        return out

    @classmethod
    def from_dict(cls, data) -> "SectionPlane":
        return cls(normal=tuple(data.get("normal", (0.0, 0.0, 1.0))),
                   offset=float(data.get("offset", 0.0)),
                   id=int(data.get("id", next(_ids))),
                   name=str(data.get("name", "")),
                   enabled=bool(data.get("enabled", True)),
                   object=str(data.get("object", "") or ""))


def coerce(plane) -> SectionPlane:
    """A :class:`SectionPlane` from a plane, a 4-tuple or a dict."""
    if isinstance(plane, SectionPlane):
        return plane
    if isinstance(plane, dict):
        return SectionPlane.from_dict(plane)
    values = [float(v) for v in plane]
    if len(values) != 4:
        raise ValueError("a section plane is (nx, ny, nz, d)")
    return SectionPlane(normal=tuple(values[:3]), offset=values[3])


def blend(start: SectionPlane, end: SectionPlane, t: float) -> SectionPlane:
    """A plane ``t`` of the way from ``start`` to ``end``.

    The normal is rotated along the arc between the two (a slerp), not mixed
    component-wise: a straight mix of two unit vectors is not a unit vector, so
    a component-wise blend quietly rescales the plane and the offset stops
    meaning the distance it meant at either end. The offset itself is linear,
    which is what "sweep the cut from here to there" means.

    Antipodal normals have no shortest arc -- every rotation is as short as
    every other -- so the near-opposite case falls back to the start normal and
    lets the offset carry the motion, rather than picking an arbitrary plane of
    rotation and spinning through it.
    """
    t = float(np.clip(t, 0.0, 1.0))
    a = np.asarray(start.normal, dtype=float)
    b = np.asarray(end.normal, dtype=float)
    dot = float(np.clip(a @ b, -1.0, 1.0))
    if dot < -0.9995:
        normal = a
    elif dot > 0.9995:
        normal = a + (b - a) * t          # all but parallel: a mix is exact enough
    else:
        angle = np.arccos(dot)
        sin = np.sin(angle)
        normal = (np.sin((1.0 - t) * angle) / sin) * a + (np.sin(t * angle) / sin) * b
    return SectionPlane(
        normal=tuple(normal),
        offset=start.offset + (end.offset - start.offset) * t,
        id=start.id, name=start.name,
        enabled=start.enabled if t < 1.0 else end.enabled,
        object=start.object,
    )


def blend_all(start: Sequence, end: Sequence, t: float) -> list:
    """Blend two whole section sets, matched by ``id``.

    A plane present at one end and not the other fades by *enabling*: it is
    absent until ``t`` passes the halfway point, which is the only honest thing
    a hard-edged cut can do. Matching by id rather than position is why the ids
    exist -- otherwise inserting a plane in the middle of a sweep would make
    every later plane animate towards the wrong target.
    """
    left = {p.id: p for p in (coerce(p) for p in start)}
    right = {p.id: p for p in (coerce(p) for p in end)}
    out = []
    for key, plane in left.items():
        other = right.get(key)
        out.append(blend(plane, other, t) if other is not None
                   else (plane if t < 0.5 else None))
    for key, plane in right.items():
        if key not in left:
            out.append(plane if t >= 0.5 else None)
    return [p for p in out if p is not None]


def capture(planes: Iterable) -> list:
    """Plain data for every plane -- what a keyframe stores."""
    return [coerce(p).as_dict() for p in planes]


def restore(state: Iterable) -> list:
    """The inverse of :func:`capture`."""
    return [SectionPlane.from_dict(row) for row in state]


__all__ = ["SectionPlane", "blend", "blend_all", "capture", "coerce", "restore"]
