"""A minimal MAT5 reader for localization tables, in numpy and the stdlib.

SMAP (and LocMoFit's tutorial data) carry localization tables as MATLAB
``.mat`` files. Those from SMAP 3.x are **MAT5** -- a 128-byte header, then
tagged data elements -- not the HDF5 of MAT7.3, and MAT5 is small enough
(four element kinds and a handful of classes cover everything a table holds)
that reading it needs no dependency: scipy reads it too, but scipy is not a
chimol dependency and the browser build cannot carry it.

Supported, which is everything an SMLM table uses:

* ``miCOMPRESSED`` (15) -- one zlib-inflated element, which MATLAB writes
  whole-file since v7;
* ``miMATRIX`` (14) with the numeric classes (double, single, the ints and
  uints), ``mxCHAR_CLASS`` (strings), and ``mxSTRUCT_CLASS`` (struct arrays,
  read recursively into ``{name: value}`` dicts).

Everything else is skipped by its byte count, the way IMOD skips its unknown
chunks: a file from a newer MATLAB still reads, in the parts that carry data.

Byte order: bytes 126-127 of the header say it ("IM" = written in the
reader's order, i.e. little-endian on every machine MATLAB runs on today).
Elements are padded to 8 bytes on both sides; the **small element form**
packs a short payload into the tag itself, with the byte count in the high
half of the first word -- legal inside matrices too, and SMAP uses it for
struct field names.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

#: Data element types (the MAT5 "mi" codes).
MI_INT8, MI_UINT8, MI_INT16, MI_UINT16 = 1, 2, 3, 4
MI_INT32, MI_UINT32, MI_SINGLE, MI_DOUBLE = 5, 6, 7, 9
MI_INT64, MI_UINT64, MI_MATRIX, MI_COMPRESSED, MI_UTF8 = 12, 13, 14, 15, 16

_MI_DTYPES = {
    MI_INT8: "i1", MI_UINT8: "u1", MI_INT16: "i2", MI_UINT16: "u2",
    MI_INT32: "i4", MI_UINT32: "u4", MI_SINGLE: "f4", MI_DOUBLE: "f8",
    MI_INT64: "i8", MI_UINT64: "u8",
}

#: Array classes (the "mx" codes) this reader handles.
MX_CELL, MX_STRUCT, MX_CHAR = 1, 2, 4


def _pad8(offset: int) -> int:
    return (offset + 7) // 8 * 8


class _Reader:
    """A sequential reader of MAT5 data elements over one buffer."""

    def __init__(self, data, offset: int, end: int, little: bool):
        self.data = data
        self.at = int(offset)
        self.end = int(end)
        #: "little"/"big" for `int.from_bytes`, "<"/">" for numpy dtypes.
        self.byteorder = "little" if little else "big"
        self.order = "<" if little else ">"

    def done(self) -> bool:
        return self.end - self.at < 8

    def next(self):
        """``(kind, payload, next_offset)`` for one element.

        Handles both element forms: the 8-byte tag (kind, nbytes, payload,
        padded), and the small form (kind and byte count packed into the
        first word, payload in the second).
        """
        if self.done():
            raise ValueError("MAT5 element ran past its container")
        head = self.data[self.at:self.at + 8]
        word = int.from_bytes(head[0:4], self.byteorder)
        count = word >> 16
        if count:
            # Small form: kind in the low half-word, count in the high one,
            # up to four payload bytes inside the tag itself.
            kind = word & 0xFFFF
            payload = head[4:4 + count]
            return kind, payload, self.at + 8
        kind = word & 0xFFFF
        nbytes = int.from_bytes(head[4:8], self.byteorder)
        payload = self.data[self.at + 8:self.at + 8 + nbytes]
        if len(payload) < nbytes:
            raise ValueError("MAT5 file ended inside an element")
        # The end is *unpadded*: top-level elements follow each other without
        # alignment (scipy's reader seeks exactly past the byte count), while
        # subelements inside a matrix are padded -- the callers that walk a
        # matrix apply `_pad8` themselves.
        return kind, payload, self.at + 8 + nbytes


def _read_matrix(reader: _Reader, payload) -> tuple:
    """One ``miMATRIX`` payload -> ``(name, value)`` for the table classes."""
    inner = _Reader(payload, 0, len(payload), reader.byteorder == "little")

    kind, flags, after = inner.next()
    if kind != MI_UINT32 or len(flags) < 8:
        raise ValueError("MAT5 matrix without array flags")
    klass = int.from_bytes(flags[0:4], reader.byteorder) & 0xFF
    inner.at = _pad8(after)

    kind, dims_buf, after = inner.next()
    dims = np.frombuffer(dims_buf, dtype=f"{reader.order}i4")
    inner.at = _pad8(after)

    kind, name_buf, after = inner.next()
    name = bytes(name_buf).decode("ascii", "replace")
    inner.at = _pad8(after)

    if klass == MX_CELL:
        # One miMATRIX per element, positionally -- the same walk a struct
        # takes without the field names.
        n_items = int(np.prod(dims)) if dims.size else 1
        values = []
        for _item in range(n_items):
            kind, sub, after2 = inner.next()
            if kind != MI_MATRIX:
                raise ValueError("MAT5 cell element is not a matrix")
            _sub_name, value = _read_matrix(reader, sub)
            values.append(value)
            inner.at = _pad8(after2)
        return name, values

    if klass == MX_STRUCT:
        # Field-name length (a small int32), then the fixed-width names,
        # then one matrix per field per element of the struct array.
        kind, fnlen_buf, after = inner.next()
        fnlen = int(np.frombuffer(fnlen_buf, dtype=f"{reader.order}i4")[0])
        inner.at = _pad8(after)
        kind, names_buf, after = inner.next()
        raw = bytes(names_buf)
        names = [raw[i * fnlen:(i + 1) * fnlen].split(b"\0", 1)[0]
                 .decode("ascii", "replace")
                 for i in range(len(raw) // max(fnlen, 1))]
        inner.at = _pad8(after)
        n_items = int(np.prod(dims)) if dims.size else 1
        fields: dict[str, list] = {n: [] for n in names}
        for _item in range(n_items):
            for field in names:
                kind, sub, after2 = inner.next()
                if kind != MI_MATRIX:
                    raise ValueError(
                        f"MAT5 struct field {field!r} is not a matrix")
                _sub_name, value = _read_matrix(reader, sub)
                fields[field].append(value)
                inner.at = _pad8(after2)
        # A 1x1 struct -- which is what a table is -- flattens to
        # ``{field: value}``; larger struct arrays keep their per-element
        # lists, stacking the numeric columns that all share a shape.
        if n_items == 1:
            return name, {n: v[0] for n, v in fields.items()}
        packed: dict = {}
        for n, values in fields.items():
            try:
                packed[n] = np.stack([np.asarray(v) for v in values])
            except Exception:
                packed[n] = values
        return name, packed

    if klass == MX_CHAR:
        kind, data, _after = inner.next()
        # MATLAB writes chars as miUTF8 (bytes) or miUINT16 (UCS-2); the
        # UTF-8 form is what v7 compressed files carry.
        if kind in (MI_UTF8, MI_UINT8, MI_INT8):
            return name, bytes(data).decode("utf-8", "replace")
        dtype = _MI_DTYPES.get(kind, "u2")
        chars = np.frombuffer(data, dtype=f"{reader.order}{dtype}")
        return name, "".join(chr(int(c)) for c in chars if c)

    kind, data, _after = inner.next()
    dtype = _MI_DTYPES.get(kind)
    if dtype is None:
        return name, None
    values = np.frombuffer(data, dtype=f"{reader.order}{dtype}")
    shape = tuple(int(d) for d in dims)
    if shape and int(np.prod(shape)) == values.size:
        values = values.reshape(shape)
    return name, values


def read_mat5(path) -> dict:
    """Read a MAT5 file into ``{variable: value}``.

    Struct arrays become ``{field: [per-element values]}``; numeric matrices
    become numpy arrays; strings become ``str``. A MAT7.3 (HDF5) file is
    refused with a pointer to h5py rather than mis-parsed.
    """
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"{path.name} is too short to be a MAT file")
    if raw[:8] == b"\x89HDF\r\n\x1a\n":
        raise ValueError(
            f"{path.name} is a MAT v7.3 (HDF5) file; read it with h5py")
    little = raw[126:128] == b"IM"

    variables: dict = {}
    reader = _Reader(raw, 128, len(raw), little)
    while not reader.done():
        kind, payload, after = reader.next()
        if kind == MI_COMPRESSED:
            inflated = zlib.decompress(bytes(payload))
            inner = _Reader(inflated, 0, len(inflated), little)
            while not inner.done():
                ikind, ipayload, iafter = inner.next()
                if ikind == MI_MATRIX:
                    name, value = _read_matrix(inner, ipayload)
                    if name:
                        variables[name] = value
                inner.at = iafter
        elif kind == MI_MATRIX:
            name, value = _read_matrix(reader, payload)
            if name:
                variables[name] = value
        reader.at = after
    return variables


__all__ = ["read_mat5"]
