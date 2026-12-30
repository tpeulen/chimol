"""IMOD model files (``.mod``): tomography annotations read as geometry.

An IMOD model is what a tomographer draws over a tomogram -- contours on
slices, meshes from contour reconstruction, scattered points with sizes --
and it is the annotation format of the reference tomography stack (IMOD,
`bio3d.colorado.edu/imod`). Reading it lets a model be shown *inside* its
data, which is the whole point of opening tomograms here.

The binary layout is taken from the format's own sources rather than guessed:
the chunk vocabulary and struct fields are IMOD's ``include/imodel.h``
(``Mod_Object``, ``Mod_Contour``, ``Mod_Mesh``, the ``IMOD_OBJFLAG_*`` bits),
and the on-disk field order from the reference viewer's parser
(``src/bundles/imod/src/imod_spec.py``), which distilled it from
``libimod/imodmodel.c``. Values are **big-endian**; a known chunk is a 4-byte
id followed by its fields back to back (the counts inside the fields size it),
an unknown chunk is an id, an int32 byte count and that many bytes to skip,
and ``IEOF`` ends the file.

What this returns is deliberately plain -- objects with names, colours,
points, lines and meshes in model (pixel) coordinates plus the pixel size and
unit IMOD recorded -- so the caller decides what a contour *becomes*. A
scattered-points object (``IMOD_OBJFLAG_SCAT``) is points with per-point
sizes; a connected object's contours are polylines, closed unless
``IMOD_OBJFLAG_OPEN``; a mesh chunk is vertices and indices, which IMOD draws
as the surface of the contoured object.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Object flags that decide what the points *are* (include/iobj.h).
OBJFLAG_OFF = 1 << 0
OBJFLAG_OPEN = 1 << 3
OBJFLAG_SCAT = 1 << 9
OBJFLAG_MESH = 1 << 10
OBJFLAG_NOLINE = 1 << 11

#: The model header's ``units`` code -> (name, factor to Angstrom).
#: 0 (pixels) has no physical size of its own; the pixel size carries it.
_UNITS = {
    0: ("pixels", None),
    3: ("km", 1.0e13),
    1: ("m", 1.0e10),
    -2: ("cm", 1.0e8),
    -3: ("mm", 1.0e7),
    -6: ("microns", 1.0e4),
    -9: ("nm", 10.0),
    -10: ("Angstroms", 1.0),
    -12: ("pm", 1.0e-2),
}


@dataclass
class ImodContour:
    """One contour: ``(n, 3)`` model points, and what they describe."""

    points: np.ndarray            # (n, 3) float32, model (pixel) coordinates
    flags: int = 0
    time: int = 0
    surface: int = 0
    sizes: np.ndarray | None = None   # per-point sizes (a SIZE chunk followed)


@dataclass
class ImodMesh:
    """One mesh: vertices and IMOD's index stream."""

    vertices: np.ndarray          # (v, 3) float32
    indices: np.ndarray           # int32; IMOD's drawing stream
    time: int = 0
    surface: int = 0
    flags: int = 0


@dataclass
class ImodObject:
    """One IMOD object: a named, coloured set of contours and meshes."""

    name: str
    rgba: tuple[float, float, float, float]
    flags: int
    contours: list[ImodContour] = field(default_factory=list)
    meshes: list[ImodMesh] = field(default_factory=list)

    @property
    def is_scattered(self) -> bool:
        return bool(self.flags & OBJFLAG_SCAT)

    @property
    def is_open(self) -> bool:
        return bool(self.flags & OBJFLAG_OPEN)

    @property
    def visible(self) -> bool:
        return not bool(self.flags & OBJFLAG_OFF)

    @property
    def points(self) -> np.ndarray:
        """Every point of every contour, stacked -- the scattered-point set."""
        return np.concatenate([c.points for c in self.contours]) \
            if self.contours else np.zeros((0, 3), dtype=np.float32)

    @property
    def point_sizes(self) -> np.ndarray:
        """Per-point sizes, falling back to the object's draw size."""
        sizes = [c.sizes for c in self.contours if c.sizes is not None]
        return np.concatenate(sizes) if sizes else None


@dataclass
class ImodModel:
    """A parsed ``.mod``: objects in model coordinates, and how to place them."""

    objects: list[ImodObject]
    pixel_size: float             # in the unit below
    unit: str                     # "nm", "Angstroms", "pixels", ...
    unit_factor: float | None     # multiply by pixel_size to reach Angstroms
    name: str = ""
    #: The header's x/y/z offset and scale (kept since PRD-126 WP6: the
    #: model's own placement, applied per point as ``p * scale + offset``
    #: before any unit conversion).
    offsets: tuple = (0.0, 0.0, 0.0)
    scales: tuple = (1.0, 1.0, 1.0)

    @property
    def angstroms_per_pixel(self) -> float | None:
        if self.unit_factor is None:
            return None
        return self.pixel_size * self.unit_factor

    def to_world(self, points: np.ndarray) -> np.ndarray:
        """Model coordinates -> Angstroms (unchanged when the unit is pixels).

        A pixel-unit model has no physical size until it is placed against a
        grid, which is the caller's knowledge, not the file's. The header's
        own offset/scale applies first, whichever unit follows.
        """
        points = np.asarray(points, dtype=np.float64)
        points = points * np.asarray(self.scales, dtype=np.float64) \
            + np.asarray(self.offsets, dtype=np.float64)
        if self.unit_factor is None:
            return points
        return points * (self.unit_factor * self.pixel_size)


def _be16(value: int) -> bytes:
    return struct.pack(">h", value)


class _Reader:
    """A sequential big-endian reader over one open ``.mod`` file."""

    def __init__(self, handle):
        self.f = handle

    def _take(self, dtype, count: int) -> np.ndarray:
        raw = self.f.read(dtype.itemsize * count)
        if len(raw) < dtype.itemsize * count:
            raise ValueError("IMOD model file ended mid-chunk")
        return np.frombuffer(raw, dtype=dtype)

    def i32(self) -> int:
        return int(self._take(np.dtype(">i4"), 1)[0])

    def u32(self) -> int:
        return int(self._take(np.dtype(">u4"), 1)[0])

    def f32(self, count: int = 1) -> np.ndarray:
        return self._take(np.dtype(">f4"), count)

    def u8(self, count: int = 1) -> np.ndarray:
        return self._take(np.dtype(">u1"), count)

    def chars(self, count: int) -> bytes:
        return bytes(self.u8(count))

    def skip(self, nbytes: int) -> None:
        self.f.seek(nbytes, 1)


def _string(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("ascii", "replace")


def read_imod_model(path) -> ImodModel:
    """Parse an IMOD binary model file.

    Unknown chunk ids are skipped by their int32 byte count, the same way the
    reference parser does, so a file written by a newer IMOD still reads --
    the chunks that carry geometry (``OBJT``/``CONT``/``MESH``/``SIZE``) have
    been stable since model file version 1.2.
    """
    path = Path(path)
    with open(path, "rb") as handle:
        head = handle.read(4)
        if head != b"IMOD":
            raise ValueError(
                f"{path.name} is not an IMOD model file "
                f"(first 4 bytes are {head!r})"
            )
        handle.seek(0)
        model = _read_chunks(_Reader(handle), path)
    return model


def _read_chunks(r: _Reader, path: Path) -> ImodModel:
    objects: list[ImodObject] = []
    pixel_size, units, model_name = 1.0, 0, ""
    obj: ImodObject | None = None
    contour: ImodContour | None = None

    while True:
        cid = r.chars(4)
        if len(cid) < 4:
            break                                    # a file without IEOF
        if cid == b"IEOF":
            break
        if cid == b"IMOD":
            r.chars(4)                # version string, e.g. "V1.2"
            model_name = _string(r.chars(128))
            r.skip(3 * 4)             # xmax, ymax, zmax
            objsize = r.i32()
            r.skip(4 * 4)             # flags, drawmode, mousemode, blacklevel
            r.skip(4)                 # whitelevel
            offsets = r.f32(3)        # x/y/z offset (kept: placement, WP6)
            scales = r.f32(3)         # x/y/z scale (kept: placement, WP6)
            r.skip(3 * 4)             # object, contour, point
            r.skip(2 * 4)             # res, thresh
            pixel_size = float(r.f32(1)[0])
            units = r.i32()
            r.skip(4)                 # csum
            r.f32(3)                  # alpha, beta, gamma
            continue
        if cid == b"OBJT":
            name = _string(r.chars(64))
            r.skip(16 * 4)            # extra[]
            contsize = r.i32()
            flags = r.u32()
            r.skip(2 * 4)             # axis, drawmode
            red, green, blue = (float(v) for v in r.f32(3))
            pdrawsize = r.i32()
            r.u8(7)                   # symbol, symsize, linewidth2, linewidth,
            #                         # linesty, symflags, sympad
            trans = int(r.u8(1)[0])
            meshsize = r.i32()
            surfsize = r.i32()
            obj = ImodObject(
                name=name or f"object {len(objects) + 1}",
                rgba=(red, green, blue, 1.0 - trans / 100.0),
                flags=flags,
            )
            objects.append(obj)
            contour = None
            continue
        if cid == b"CONT":
            if obj is None:
                raise ValueError(f"{path.name}: a CONT chunk before any OBJT")
            psize = r.i32()
            cflags = r.u32()
            ctype = r.i32()
            csurf = r.i32()
            pts = r.f32(max(psize, 0) * 3).reshape(-1, 3).astype(np.float32)
            contour = ImodContour(
                points=pts, flags=cflags, time=ctype, surface=csurf)
            obj.contours.append(contour)
            continue
        if cid == b"MESH":
            if obj is None:
                raise ValueError(f"{path.name}: a MESH chunk before any OBJT")
            vsize = r.i32()
            lsize = r.i32()
            mflags = r.u32()
            mtype = int(r._take(np.dtype(">i2"), 1)[0])
            mpad = int(r._take(np.dtype(">i2"), 1)[0])
            verts = r.f32(max(vsize, 0) * 3).reshape(-1, 3).astype(np.float32)
            index = r._take(np.dtype(">i4"), max(lsize, 0))
            obj.meshes.append(ImodMesh(
                vertices=verts, indices=index.astype(np.int64),
                time=mtype, surface=mpad, flags=mflags))
            continue
        if cid == b"SIZE":
            # Per-point sizes for the contour that just preceded it.
            chunksize = r.i32()
            if contour is not None and chunksize > 0:
                contour.sizes = r.f32(chunksize // 4)
            else:
                r.skip(chunksize)
            continue
        if cid in (b"MINX", b"IMAT", b"CLIP", b"MCLP"):
            chunksize = r.i32()
            r.skip(chunksize)
            continue
        # Anything else: int32 byte count, then that many bytes.
        chunksize = r.i32()
        r.skip(chunksize)

    unit_name, factor = _UNITS.get(units, ("unknown", None))
    return ImodModel(
        objects=objects, pixel_size=pixel_size, unit=unit_name,
        unit_factor=factor, name=model_name or path.stem,
        offsets=tuple(float(v) for v in offsets),
        scales=tuple(float(v) for v in scales),
    )


__all__ = [
    "ImodContour",
    "ImodMesh",
    "ImodModel",
    "ImodObject",
    "OBJFLAG_MESH",
    "OBJFLAG_NOLINE",
    "OBJFLAG_OFF",
    "OBJFLAG_OPEN",
    "OBJFLAG_SCAT",
    "read_imod_model",
]
