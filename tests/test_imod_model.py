"""The IMOD model reader: chunk framing, field order, flags, placement.

The parser's arithmetic (which bytes are which field, big-endian, chunks
sized by the counts inside them) is checked by writing a file chunk for
chunk with the same field order the C structs define, then reading it back.
The spec itself is IMOD's ``include/imodel.h`` + ``include/iobj.h``; the
reference distillation is the ChimeraX ``imod_spec.py`` table.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from chimol.io.imod import (
    OBJFLAG_MESH,
    OBJFLAG_OPEN,
    OBJFLAG_SCAT,
    read_imod_model,
)


def _chunks_model(name: bytes = b"test model", pixsize: float = 1.35,
                  units: int = -9) -> bytes:
    out = bytearray()
    out += b"IMOD" + b"V1.2"
    out += name.ljust(128, b"\0")
    out += struct.pack(">3i", 100, 100, 60)        # xmax, ymax, zmax
    out += struct.pack(">i", 1)                    # objsize
    out += struct.pack(">I", 0)                    # flags
    out += struct.pack(">4i", 1, 1, 0, 255)        # drawmode..whitelevel
    out += struct.pack(">3f", 0.0, 0.0, 0.0)       # offsets
    out += struct.pack(">3f", 1.0, 1.0, 1.0)       # scales
    out += struct.pack(">3i", 0, 0, 0)             # object, contour, point
    out += struct.pack(">2i", 2, 128)              # res, thresh
    out += struct.pack(">f", pixsize)
    out += struct.pack(">i", units)
    out += struct.pack(">i", 0)                    # csum
    out += struct.pack(">3f", 0.0, 0.0, 0.0)       # alpha, beta, gamma
    return bytes(out)


def _chunks_object(name: bytes, flags: int, rgb, contsize: int = 1) -> bytes:
    out = bytearray()
    out += b"OBJT"
    out += name.ljust(64, b"\0")
    out += struct.pack(">16I", *([0] * 16))        # extra
    out += struct.pack(">i", contsize)
    out += struct.pack(">I", flags)
    out += struct.pack(">2i", 0, 1)                # axis, drawmode
    out += struct.pack(">3f", *rgb)
    out += struct.pack(">i", 3)                    # pdrawsize
    out += bytes([1, 3, 1, 1, 0, 0, 0])            # symbol..sympad (7 u8)
    out += bytes([20])                             # trans
    out += struct.pack(">2i", 0, 1)                # meshsize, surfsize
    return bytes(out)


def _chunks_contour(points: np.ndarray, *, flags: int = 0, time: int = 0,
                    surface: int = 0, sizes=None) -> bytes:
    out = bytearray()
    out += b"CONT"
    out += struct.pack(">i", len(points))
    out += struct.pack(">I", flags)
    out += struct.pack(">2i", time, surface)
    out += np.ascontiguousarray(points, dtype=">f4").tobytes()
    if sizes is not None:
        out += b"SIZE"
        out += struct.pack(">i", len(sizes) * 4)
        out += np.ascontiguousarray(sizes, dtype=">f4").tobytes()
    return bytes(out)


def _chunks_mesh(verts: np.ndarray, index: np.ndarray) -> bytes:
    out = bytearray()
    out += b"MESH"
    out += struct.pack(">2i", len(verts), len(index))
    out += struct.pack(">I", 0)                    # flags
    out += struct.pack(">2h", 0, 0)                # type, pad
    out += np.ascontiguousarray(verts, dtype=">f4").tobytes()
    out += np.ascontiguousarray(index, dtype=">i4").tobytes()
    return bytes(out)


def _write(path: Path, payload: bytes) -> None:
    path.write_bytes(payload + b"IEOF")


def test_contour_object_round_trips(tmp_path):
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    blob = (_chunks_model()
            + _chunks_object(b"membrane", 0, (0.2, 0.8, 0.4))
            + _chunks_contour(points)
            + _chunks_contour(points * 2))
    path = tmp_path / "m.mod"
    _write(path, blob)
    model = read_imod_model(path)
    assert model.name == "test model"
    assert model.pixel_size == pytest.approx(1.35, rel=1e-6)
    assert model.unit == "nm"
    assert model.angstroms_per_pixel == pytest.approx(13.5, rel=1e-6)
    (obj,) = model.objects
    assert obj.name == "membrane"
    assert not obj.is_scattered and not obj.is_open
    assert len(obj.contours) == 2
    assert np.allclose(obj.contours[0].points, points)
    assert np.allclose(obj.contours[1].points, points * 2)
    assert np.allclose(model.to_world(points), points * 13.5, rtol=1e-5)


def test_scattered_object_with_sizes(tmp_path):
    points = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=np.float32)
    blob = (_chunks_model()
            + _chunks_object(b"ribosomes", OBJFLAG_SCAT, (1.0, 0.1, 0.1))
            + _chunks_contour(points, sizes=np.array([5.0, 7.0])))
    path = tmp_path / "s.mod"
    _write(path, blob)
    obj = read_imod_model(path).objects[0]
    assert obj.is_scattered
    assert np.allclose(obj.points, points)
    assert np.allclose(obj.point_sizes, [5.0, 7.0])


def test_mesh_object_round_trips(tmp_path):
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    index = np.array([0, 1, 2, -1], dtype=np.int32)
    blob = (_chunks_model()
            + _chunks_object(b"vesicle", OBJFLAG_MESH, (0.3, 0.3, 0.9))
            + _chunks_contour(verts[:2])
            + _chunks_mesh(verts, index))
    path = tmp_path / "mesh.mod"
    _write(path, blob)
    obj = read_imod_model(path).objects[0]
    mesh = obj.meshes[0]
    assert np.allclose(mesh.vertices, verts)
    assert np.array_equal(mesh.indices, index)


def test_unknown_chunks_are_skipped(tmp_path):
    points = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    mystery = b"VIEW" + struct.pack(">i", 6) + b"\0" * 6
    newer = b"MOST" + struct.pack(">i", 8) + b"\xff" * 8
    blob = (_chunks_model()
            + _chunks_object(b"o", OBJFLAG_OPEN, (1, 1, 1))
            + mystery
            + _chunks_contour(points)
            + newer)
    path = tmp_path / "u.mod"
    _write(path, blob)
    model = read_imod_model(path)
    obj = model.objects[0]
    assert obj.is_open
    assert np.allclose(obj.contours[0].points, points)


def test_pixel_units_have_no_scale(tmp_path):
    points = np.array([[2.0, 4.0, 6.0]], dtype=np.float32)
    blob = (_chunks_model(units=0)
            + _chunks_object(b"o", 0, (1, 1, 1))
            + _chunks_contour(points))
    path = tmp_path / "p.mod"
    _write(path, blob)
    model = read_imod_model(path)
    assert model.unit == "pixels"
    assert model.angstroms_per_pixel is None
    # unscaled: the caller places it against a grid it belongs to
    assert np.allclose(model.to_world(points), points)


def test_not_an_imod_file_is_refused(tmp_path):
    path = tmp_path / "x.mod"
    path.write_bytes(b"NOPE" + b"\0" * 64)
    try:
        read_imod_model(path)
    except ValueError as error:
        assert "not an IMOD model file" in str(error)
    else:
        raise AssertionError("expected a ValueError")
