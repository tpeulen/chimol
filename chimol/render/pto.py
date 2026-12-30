# Vendored from https://github.com/tpeulen/ptolib python/ptolib/pto.py -- eafbc4b (eafbc4be444fc8f090569b49804bb9a9f17950bb).
# Do not edit here: fix upstream and re-run scripts/vendor_py.sh.
# SPDX-License-Identifier: MIT
"""PTO, Portable Tagged Objects: the reference implementation in Python.

One file, standard library only, meant to be vendored: copy it, keep the
provenance line ``scripts/vendor_py.sh`` writes beside it, never edit the copy.
It reads everything the C++ header (``ptolib.h``) writes -- two-index commits,
tags, annotations, cues, the banner, executable bundles, coded payloads -- and
writes containers the C++ header opens for editing. Speed is the C++ header's
job; this is the one that has to be *obviously right*, small enough to read in
an afternoon, and runnable anywhere Python runs, the browser included.

The format, in one paragraph: an EBML document (RFC 8794, Matroska's framing)
with ``DocType "pto"``. Every element is an ID, a size and a payload; unknown
IDs are skipped by size. A ``Segment`` holds two ``SeekHead`` indexes (the
live one is the newest whose CRC-32 verifies), an ``Info``, a ``PtoBanner``,
any number of ``Attachments`` each holding ``AttachedFile`` objects, ``Tags``,
``PtoAnnotations`` and ``Cues``. An object is a ``FileUID``, a ``PtoKind``
(what it is for), a ``PtoEncoding`` (how its bytes are coded), a name, and a
``FileData`` payload laid down on an 8-byte boundary. The normative text is
``docs/pto.rst`` in https://github.com/tpeulen/ptolib.

Reading::

    with PtoReader("run.pto") as r:            # mmap, zero copy
        for o in r.objects(): ...
        payload = r.read("bursts")             # decoded if the encoding names a codec
        raw = r.data("bursts")                 # a memoryview of the mapping, as stored

    r = PtoReader.open_stream(fetch, size)     # fetch(offset, n) -> bytes: HTTP Range

Writing::

    with PtoWriter("run.pto", title="a measurement") as w:
        w.add("notes.txt", "attachment", b"...", encoding="raw")
        w.add_coded("table.json", "table", payload, "zstd", inner_encoding="json")
        w.add_tag(PtoTag("derived_from", TAG_UID, target=2, value=1))
"""
from __future__ import annotations

import mmap
import os
import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Union

__version__ = "0.5.0"

# --------------------------------------------------------------------------- #
# Element IDs. Matroska's where the meaning matches, PTO's own in 0x1E54xxxx.
# --------------------------------------------------------------------------- #
ID_EBML_HEADER = 0x1A45DFA3
ID_EBML_VERSION = 0x4286
ID_EBML_READ_VERSION = 0x42F7
ID_EBML_MAX_ID_LENGTH = 0x42F2
ID_EBML_MAX_SIZE_LENGTH = 0x42F3
ID_DOCTYPE = 0x4282
ID_DOCTYPE_VERSION = 0x4287
ID_DOCTYPE_READ_VERSION = 0x4285
ID_SEGMENT = 0x18538067
ID_SEEK_HEAD = 0x114D9B74
ID_SEEK = 0x4DBB
ID_SEEK_ID = 0x53AB
ID_SEEK_POSITION = 0x53AC
ID_INFO = 0x1549A966
ID_SEGMENT_UUID = 0x73A4
ID_TITLE = 0x7BA9
ID_MUXING_APP = 0x4D80
ID_WRITING_APP = 0x5741
ID_DATE_UTC = 0x4461
ID_ATTACHMENTS = 0x1941A469
ID_ATTACHED_FILE = 0x61A7
ID_FILE_UID = 0x46AE
ID_FILE_NAME = 0x466E
ID_FILE_DESCRIPTION = 0x467E
ID_FILE_MEDIA_TYPE = 0x4660
ID_FILE_DATA = 0x465C
ID_TAGS = 0x1254C367
ID_TAG = 0x7373
ID_TARGETS = 0x63C0
ID_TAG_ATTACHMENT_UID = 0x63C6
ID_TARGET_TYPE_VALUE = 0x68CA
ID_SIMPLE_TAG = 0x67C8
ID_TAG_NAME = 0x45A3
ID_TAG_STRING = 0x4487
ID_TAG_BINARY = 0x4485
ID_TAG_LANGUAGE = 0x447A
ID_CUES = 0x1C53BB6B
ID_CUE_POINT = 0xBB
ID_VOID = 0xEC
ID_CRC32 = 0xBF
ID_PTO_KIND = 0x1E54F001
ID_PTO_ENCODING = 0x1E54F002
ID_PTO_ROW_COUNT = 0x1E54F003
ID_PTO_RAW_SIZE = 0x1E54F004
ID_PTO_GENERATION = 0x1E54F010
ID_PTO_SEEK_UID = 0x1E54F011
ID_PTO_TAG_INDEX = 0x1E54F020
ID_PTO_TAG_SOURCE_TYPE = 0x1E54F021
ID_PTO_TAG_UINT = 0x1E54F022
ID_PTO_TAG_INT = 0x1E54F023
ID_PTO_TAG_FLOAT = 0x1E54F024
ID_PTO_TAG_DATE = 0x1E54F025
ID_PTO_TAG_UID = 0x1E54F026
ID_PTO_TAG_UIDS = 0x1E54F027
ID_PTO_TAG_FLOATS = 0x1E54F028
ID_PTO_TAG_INTS = 0x1E54F029
ID_PTO_CUE_UID = 0x1E54F030
ID_PTO_CUE_EVENT = 0x1E54F031
ID_PTO_CUE_OFFSET = 0x1E54F032
ID_PTO_CUE_TIME = 0x1E54F033
ID_PTO_BANNER = 0x1E54F040
ID_PTO_ANNOTATIONS = 0x1E54F100
ID_PTO_ANNOTATION = 0x1E54F101
ID_PTO_ANNOTATION_TARGET = 0x1E54F102
ID_PTO_ANNOTATION_FIRST_ROW = 0x1E54F103
ID_PTO_ANNOTATION_LAST_ROW = 0x1E54F104
ID_PTO_ANNOTATION_TEXT = 0x1E54F105
ID_PTO_ANNOTATION_AUTHOR = 0x1E54F106
ID_PTO_ANNOTATION_DATE = 0x1E54F107

ELEMENT_NAMES = {
    ID_EBML_HEADER: "EBML", ID_EBML_VERSION: "EBMLVersion", ID_EBML_READ_VERSION: "EBMLReadVersion",
    ID_EBML_MAX_ID_LENGTH: "EBMLMaxIDLength", ID_EBML_MAX_SIZE_LENGTH: "EBMLMaxSizeLength",
    ID_DOCTYPE: "DocType", ID_DOCTYPE_VERSION: "DocTypeVersion", ID_DOCTYPE_READ_VERSION: "DocTypeReadVersion",
    ID_SEGMENT: "Segment", ID_SEEK_HEAD: "SeekHead", ID_SEEK: "Seek", ID_SEEK_ID: "SeekID",
    ID_SEEK_POSITION: "SeekPosition", ID_INFO: "Info", ID_SEGMENT_UUID: "SegmentUUID", ID_TITLE: "Title",
    ID_MUXING_APP: "MuxingApp", ID_WRITING_APP: "WritingApp", ID_DATE_UTC: "DateUTC",
    ID_ATTACHMENTS: "Attachments", ID_ATTACHED_FILE: "AttachedFile", ID_FILE_UID: "FileUID",
    ID_FILE_NAME: "FileName", ID_FILE_DESCRIPTION: "FileDescription", ID_FILE_MEDIA_TYPE: "FileMediaType",
    ID_FILE_DATA: "FileData", ID_TAGS: "Tags", ID_TAG: "Tag", ID_TARGETS: "Targets",
    ID_TAG_ATTACHMENT_UID: "TagAttachmentUID", ID_TARGET_TYPE_VALUE: "TargetTypeValue",
    ID_SIMPLE_TAG: "SimpleTag", ID_TAG_NAME: "TagName", ID_TAG_STRING: "TagString", ID_TAG_BINARY: "TagBinary",
    ID_TAG_LANGUAGE: "TagLanguage", ID_CUES: "Cues", ID_CUE_POINT: "CuePoint", ID_VOID: "Void", ID_CRC32: "CRC-32",
    ID_PTO_KIND: "PtoKind", ID_PTO_ENCODING: "PtoEncoding", ID_PTO_ROW_COUNT: "PtoRowCount",
    ID_PTO_RAW_SIZE: "PtoRawSize", ID_PTO_GENERATION: "PtoGeneration", ID_PTO_SEEK_UID: "PtoSeekUID",
    ID_PTO_TAG_INDEX: "PtoTagIndex", ID_PTO_TAG_SOURCE_TYPE: "PtoTagSourceType", ID_PTO_TAG_UINT: "PtoTagUInt",
    ID_PTO_TAG_INT: "PtoTagInt", ID_PTO_TAG_FLOAT: "PtoTagFloat", ID_PTO_TAG_DATE: "PtoTagDate",
    ID_PTO_TAG_UID: "PtoTagUID", ID_PTO_TAG_UIDS: "PtoTagUIDs", ID_PTO_TAG_FLOATS: "PtoTagFloats",
    ID_PTO_TAG_INTS: "PtoTagInts", ID_PTO_CUE_UID: "PtoCueUID", ID_PTO_CUE_EVENT: "PtoCueEvent",
    ID_PTO_CUE_OFFSET: "PtoCueOffset", ID_PTO_CUE_TIME: "PtoCueTime", ID_PTO_BANNER: "PtoBanner",
    ID_PTO_ANNOTATIONS: "PtoAnnotations", ID_PTO_ANNOTATION: "PtoAnnotation",
    ID_PTO_ANNOTATION_TARGET: "PtoAnnotationTarget", ID_PTO_ANNOTATION_FIRST_ROW: "PtoAnnotationFirstRow",
    ID_PTO_ANNOTATION_LAST_ROW: "PtoAnnotationLastRow", ID_PTO_ANNOTATION_TEXT: "PtoAnnotationText",
    ID_PTO_ANNOTATION_AUTHOR: "PtoAnnotationAuthor", ID_PTO_ANNOTATION_DATE: "PtoAnnotationDate",
}
MASTER_IDS = frozenset({
    ID_EBML_HEADER, ID_SEGMENT, ID_SEEK_HEAD, ID_SEEK, ID_INFO, ID_ATTACHMENTS, ID_ATTACHED_FILE,
    ID_TAGS, ID_TAG, ID_TARGETS, ID_SIMPLE_TAG, ID_CUES, ID_CUE_POINT, ID_PTO_ANNOTATIONS, ID_PTO_ANNOTATION,
})

DOCTYPE = "pto"
DOCTYPE_VERSION = 2
DOCTYPE_READ_VERSION = 1
#: Payload alignment: a mapped slice of a column is usable in place.
ALIGNMENT = 8
#: Data Size width wherever a size may later be rewritten in place.
FIXED_SIZE_WIDTH = 8
#: FileUID is always written in eight octets (the spec's one hard width).
UID_OCTETS = 8
#: How much of a file is scanned for the EBML magic behind an executable stub.
STUB_SCAN_BYTES = 8 << 20
#: Nanoseconds between the Unix epoch and the EBML epoch (2001-01-01 UTC).
EBML_EPOCH_NS = 978_307_200 * 1_000_000_000

DEFAULT_BANNER = (
    "pto\n"
    "This is a .pto container -- PTO, Portable Tagged Objects: an EBML document, DocType \"pto\".\n"
    "Reader and specification: https://github.com/tpeulen/ptolib\n"
    "\n"
    "=== HOW TO DECODE THIS BINARY ===\n"
    "1. Framing: EBML Document (DocType \"pto\"). Header Magic: 0x1A45DFA3. Segment Magic: 0x18538067.\n"
    "2. VINT Integer Decoding (1-8 bytes): First byte's leading zero count N determines VINT byte width (N+1).\n"
    "   Mask highest 1-bit for sizes; preserve all bits for Element IDs.\n"
    "3. Target Payload Elements:\n"
    "   - AttachedFile (0x61A7): Container of one object.\n"
    "   - FileUID (0x46AE): 64-bit uint object handle.\n"
    "   - FileName (0x466E), PtoKind (0x1E54F001), PtoEncoding (0x1E54F002): ASCII strings.\n"
    "   - FileData (0x465C): Binary payload (8-byte aligned on disk).\n"
)


# --------------------------------------------------------------------------- #
# EBML primitives
# --------------------------------------------------------------------------- #
def id_bytes(element_id: int) -> bytes:
    """An element ID as written: the number, big-endian, marker bits included."""
    width = max(1, (element_id.bit_length() + 7) // 8)
    return element_id.to_bytes(width, "big")


def size_bytes(value: int, width: Optional[int] = None) -> bytes:
    """A Data Size VINT of ``width`` octets, or the narrowest that fits."""
    if value < 0:
        raise ValueError("a Data Size cannot be negative")
    if width is None:
        width = 1
        while width <= 8 and value > (1 << (7 * width)) - 2:
            width += 1
    if not 1 <= width <= 8 or value > (1 << (7 * width)) - 2:
        raise ValueError(f"{value} does not fit a {width}-octet Data Size")
    return ((1 << (7 * width)) | value).to_bytes(width, "big")


def read_id(buf, at: int) -> tuple[int, int]:
    """``(id, octets)`` of the element ID at ``at``."""
    first = buf[at]
    width = 1
    while width <= 4 and not (first & (0x80 >> (width - 1))):
        width += 1
    if width > 4:
        raise ValueError(f"no valid element ID at {at}")
    return int.from_bytes(bytes(buf[at:at + width]), "big"), width


def read_size(buf, at: int) -> tuple[int, int]:
    """``(value, octets)`` of the Data Size at ``at``; an unknown size is refused."""
    first = buf[at]
    width = 1
    while width <= 8 and not (first & (0x80 >> (width - 1))):
        width += 1
    if width > 8:
        raise ValueError(f"no valid Data Size at {at}")
    raw = int.from_bytes(bytes(buf[at:at + width]), "big")
    value = raw & ((1 << (7 * width)) - 1)
    if value == (1 << (7 * width)) - 1:
        raise ValueError(f"the element at {at} has an unknown size")
    return value, width


def element(element_id: int, payload: bytes, width: Optional[int] = None) -> bytes:
    return id_bytes(element_id) + size_bytes(len(payload), width) + payload


def uint_element(element_id: int, value: int, octets: Optional[int] = None) -> bytes:
    value = int(value)
    if octets is None:
        octets = max(1, (value.bit_length() + 7) // 8)
    return element(element_id, value.to_bytes(octets, "big"))


def int_element(element_id: int, value: int) -> bytes:
    value = int(value)
    octets = 1
    while octets < 8 and not -(1 << (8 * octets - 1)) <= value < (1 << (8 * octets - 1)):
        octets += 1
    return element(element_id, value.to_bytes(octets, "big", signed=True))


def float_element(element_id: int, value: float) -> bytes:
    return element(element_id, struct.pack(">d", float(value)))


def string_element(element_id: int, text: str) -> bytes:
    return element(element_id, str(text).encode("utf-8"))


def void_bytes(total: int) -> bytes:
    """A Void element of exactly ``total`` octets: 0, or at least 2."""
    if total == 0:
        return b""
    if total < 2:
        raise ValueError("a Void element needs at least two octets")
    for width in range(1, 9):
        payload = total - 1 - width
        if 0 <= payload <= (1 << (7 * width)) - 2:
            return id_bytes(ID_VOID) + size_bytes(payload, width) + b"\0" * payload
    raise ValueError(f"cannot write a {total}-octet Void")


def crc32_ebml(data) -> int:
    """The CRC-32 EBML uses (IEEE 802.3, as zlib computes it)."""
    return zlib.crc32(bytes(data)) & 0xFFFFFFFF


def _read_element(buf, at: int) -> tuple[int, int, int]:
    """``(id, size, data_at)`` of the element starting at ``at``."""
    try:
        element_id, id_width = read_id(buf, at)
        size, size_width = read_size(buf, at + id_width)
    except IndexError:
        raise ValueError(f"the element at {at} is cut off") from None
    return element_id, size, at + id_width + size_width


def _children(buf, start: int, stop: int) -> Iterator[tuple[int, int, int, int]]:
    """``(id, size, data_at, element_at)`` for each element in ``[start, stop)``."""
    at = start
    while at < stop:
        element_id, size, data_at = _read_element(buf, at)
        if data_at + size > stop:
            raise ValueError(f"the element at {at} runs past its parent")
        yield element_id, size, data_at, at
        at = data_at + size


def _uint(buf, at: int, size: int) -> int:
    return int.from_bytes(bytes(buf[at:at + size]), "big") if size else 0


def _sint(buf, at: int, size: int) -> int:
    return int.from_bytes(bytes(buf[at:at + size]), "big", signed=True) if size else 0


def _float(buf, at: int, size: int) -> float:
    raw = bytes(buf[at:at + size])
    if size == 4:
        return struct.unpack(">f", raw)[0]
    if size == 8:
        return struct.unpack(">d", raw)[0]
    return 0.0


def _text(buf, at: int, size: int) -> str:
    return bytes(buf[at:at + size]).decode("utf-8", "replace").rstrip("\0")


# --------------------------------------------------------------------------- #
# Encodings and codecs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Encoding:
    """An object encoding split at its codec: ``"row16+zstd+delta"`` is
    ``inner="row16"``, ``codec="zstd"``, ``extra="delta"``. The container
    knows the codec; ``extra`` is the application's own transform."""
    inner: str
    codec: str = ""
    extra: str = ""


def split_encoding(encoding: str) -> Encoding:
    plus = encoding.find("+")
    if plus < 0 or plus + 1 >= len(encoding):
        return Encoding(encoding)
    inner, rest = encoding[:plus], encoding[plus + 1:]
    codec, _, extra = rest.partition("+")
    return Encoding(inner, codec, extra)


#: name -> (compress(data, level) -> bytes, decompress(data, raw_size) -> bytes)
_CODECS: dict[str, tuple[Callable, Callable]] = {}
_BUILTINS_TRIED = False


def register_codec(name: str, compress: Callable[[bytes, Optional[int]], bytes],
                   decompress: Callable[[bytes, int], bytes]) -> None:
    """Make a codec available under its name. ``compress(data, level)`` with
    ``level=None`` for the codec's default; ``decompress(data, raw_size)``
    with ``raw_size=0`` when the writer recorded none."""
    _CODECS[name] = (compress, decompress)


def unregister_codec(name: str) -> None:
    _CODECS.pop(name, None)


def _try_builtin_codecs() -> None:
    """Deflate from the standard library; optional zstd, brotli and lz4."""
    global _BUILTINS_TRIED
    if _BUILTINS_TRIED:
        return
    _BUILTINS_TRIED = True

    def dc(data, level):
        return zlib.compress(bytes(data), level=-1 if level is None else int(level))

    def dd(data, raw_size):
        return zlib.decompress(bytes(data))
    _CODECS.setdefault("deflate", (dc, dd))
    try:
        import zstandard

        def zc(data, level):
            return zstandard.ZstdCompressor(level=3 if level is None else int(level)).compress(bytes(data))

        def zd(data, raw_size):
            return zstandard.ZstdDecompressor().decompress(bytes(data), max_output_size=raw_size or 0)
        _CODECS.setdefault("zstd", (zc, zd))
    except ImportError:
        pass
    try:
        import brotli

        def bc(data, level):
            return brotli.compress(bytes(data), quality=5 if level is None else int(level))

        def bd(data, raw_size):
            return brotli.decompress(bytes(data))
        _CODECS.setdefault("brotli", (bc, bd))
    except ImportError:
        pass
    try:
        import lz4.frame

        def lc(data, level):
            return lz4.frame.compress(bytes(data), compression_level=0 if level is None else int(level),
                                      content_checksum=True, store_size=True)

        def ld(data, raw_size):
            return lz4.frame.decompress(bytes(data))
        _CODECS.setdefault("lz4", (lc, ld))
    except ImportError:
        pass


def has_codec(name: str) -> bool:
    _try_builtin_codecs()
    return name in _CODECS


def codecs() -> list[str]:
    _try_builtin_codecs()
    return sorted(_CODECS)


def compress_bytes(codec: str, data, level: Optional[int] = None) -> bytes:
    _try_builtin_codecs()
    if codec not in _CODECS:
        raise KeyError(f"no {codec} codec is registered")
    return _CODECS[codec][0](data, level)


def decompress_bytes(codec: str, data, raw_size: int = 0) -> bytes:
    _try_builtin_codecs()
    if codec not in _CODECS:
        raise KeyError(f"no {codec} codec is registered")
    out = _CODECS[codec][1](data, int(raw_size))
    if raw_size and len(out) != raw_size:
        raise ValueError(f"{codec} stream decoded to {len(out)} bytes, not {raw_size}")
    return out


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PtoObject:
    """One object: identity, what it is, and where its bytes sit in the file.

    ``offset``/``size`` address the stored payload (``FileData``'s content),
    absolute in the file, so a mapped container slices it directly and an HTTP
    ``Range`` header is the same two numbers. ``raw_size`` is the decoded
    size of a coded payload when the writer recorded it, else 0.
    """
    uid: int
    name: str
    kind: str
    encoding: str
    offset: int
    size: int
    media_type: str = ""
    description: str = ""
    rows: int = 0
    raw_size: int = 0

    @property
    def codec(self) -> str:
        return split_encoding(self.encoding).codec

    @property
    def inner_encoding(self) -> str:
        return split_encoding(self.encoding).inner


TAG_EMPTY, TAG_UINT, TAG_INT, TAG_FLOAT, TAG_DATE, TAG_TEXT, TAG_BYTES = "empty", "uint", "int", "float", "date", "text", "bytes"
TAG_UID, TAG_UIDS, TAG_FLOATS, TAG_INTS = "uid", "uids", "floats", "ints"


@dataclass
class PtoTag:
    """Typed metadata about an object (``target``), or the file (``target=0``).
    ``type`` is one of the ``TAG_*`` names; ``value`` is typed accordingly
    (a ``date`` is nanoseconds since 2001-01-01 UTC)."""
    name: str
    type: str = TAG_EMPTY
    value: object = None
    target: int = 0
    index: int = -1
    source_type: int = 0


@dataclass
class PtoAnnotation:
    text: str
    target: int = 0
    first_row: int = 0
    last_row: int = 0
    author: str = ""
    when: int = 0


@dataclass(frozen=True)
class PtoCue:
    event: int
    offset: int
    time: int = 0


@dataclass(frozen=True)
class Element:
    id: int
    name: str
    offset: int
    data_offset: int
    size: int
    depth: int


# --------------------------------------------------------------------------- #
# A buffer served by byte-range fetches (streaming over HTTP, a pipe, ...)
# --------------------------------------------------------------------------- #
class RangeView:
    """Read-only bytes served by ``fetch(offset, n) -> bytes`` with a block
    cache, so a field-by-field walk of a header is not a request per field.
    Anything bigger than a block is one request."""

    __slots__ = ("_fetch", "_size", "_block", "_cache", "_order", "_keep", "bytes_read", "requests")

    def __init__(self, fetch, size: int, block: int = 1 << 16, keep: int = 64):
        self._fetch = fetch
        self._size = int(size)
        self._block = int(block)
        self._keep = int(keep)
        self._cache: dict[int, bytes] = {}
        self._order: list[int] = []
        self.bytes_read = 0
        self.requests = 0

    def __len__(self) -> int:
        return self._size

    def _block_at(self, index: int) -> bytes:
        got = self._cache.get(index)
        if got is None:
            start = index * self._block
            got = bytes(self._fetch(start, min(self._block, self._size - start)))
            self.bytes_read += len(got)
            self.requests += 1
            self._cache[index] = got
            self._order.append(index)
            while len(self._order) > self._keep:
                self._cache.pop(self._order.pop(0), None)
        else:
            self._order.remove(index)
            self._order.append(index)
        return got

    def __getitem__(self, key):
        if not isinstance(key, slice):
            return self[key:key + 1][0]
        start, stop, _ = key.indices(self._size)
        if stop <= start:
            return b""
        span = stop - start
        if span > self._block:
            self.bytes_read += span
            self.requests += 1
            return bytes(self._fetch(start, span))
        first, last = start // self._block, (stop - 1) // self._block
        if first == last:
            offset = start - first * self._block
            return self._block_at(first)[offset:offset + span]
        joined = b"".join(self._block_at(i) for i in range(first, last + 1))
        offset = start - first * self._block
        return joined[offset:offset + span]


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
class PtoReader:
    """A container, read-only: names in, payload slices out.

    Opening reads the header, locates the ``Segment`` (behind an executable
    stub if there is one), picks the live index, and reads the small
    top-level elements. Payload bytes are never read by the reader itself:
    :meth:`data` is a slice of the mapping, :meth:`read` decodes one.
    """

    @classmethod
    def open_stream(cls, fetch, size: int, name: str = "<stream>") -> "PtoReader":
        """The same reader over ``fetch(offset, n) -> bytes`` instead of a
        mapping: an HTTP Range request, an object store, anything that can
        hand back a byte range."""
        reader = cls.__new__(cls)
        reader.path = Path(name)
        reader._file = None
        reader._map = None
        reader.view = RangeView(fetch, int(size))
        reader._init_state()
        reader._parse()
        return reader

    @classmethod
    def from_bytes(cls, data, name: str = "<bytes>") -> "PtoReader":
        reader = cls.__new__(cls)
        reader.path = Path(name)
        reader._file = None
        reader._map = None
        reader.view = memoryview(data)
        reader._init_state()
        reader._parse()
        return reader

    def __init__(self, path):
        self.path = Path(path)
        self._file = open(self.path, "rb")
        try:
            self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError:
            self._file.close()
            raise ValueError(f"{self.path.name} is empty")
        self.view = memoryview(self._map)
        self._init_state()
        try:
            self._parse()
        except Exception:
            self.close()
            raise

    def _init_state(self) -> None:
        self.doctype = ""
        self.doctype_version = 0
        self.doctype_read_version = 0
        self.ebml_offset = 0
        self.segment_data = 0
        self.segment_end = 0
        self.generation = 0
        self.title = ""
        self.muxing_app = ""
        self.writing_app = ""
        self.uuid = b""
        self.date_utc = 0
        self.banner = ""
        self._objects: list[PtoObject] = []
        self._by_uid: dict[int, PtoObject] = {}
        self._tags: list[PtoTag] = []
        self._annotations: list[PtoAnnotation] = []
        self._cues: dict[int, list[PtoCue]] = {}
        self._index_positions: list[tuple[int, int]] = []   # (uid, element position) from the live index
        self._live_uids: Optional[set[int]] = None
        self._index_top: list[tuple[int, int]] = []   # (minus the element id, position) of the metadata
        self._children: list[tuple[int, int, int, int]] = []

    # -- opening ---------------------------------------------------------- #
    def _find_ebml(self) -> int:
        """Where the EBML header begins: 0, or behind an executable stub."""
        view = self.view
        magic = id_bytes(ID_EBML_HEADER)
        if bytes(view[0:4]) == magic:
            return 0
        head = bytes(view[0:min(len(view), STUB_SCAN_BYTES)])
        at = head.find(magic, 1)
        while at >= 0:
            try:
                _, size, data_at = _read_element(head, at)
                if data_at - at + size <= 4096:
                    return at
            except (ValueError, IndexError):
                pass
            at = head.find(magic, at + 1)
        raise ValueError(f"{self.path.name} has no EBML header")

    def _parse(self) -> None:
        view = self.view
        self.ebml_offset = self._find_ebml()
        element_id, size, data_at = _read_element(view, self.ebml_offset)
        for cid, csize, cdata, _ in _children(view, data_at, data_at + size):
            if cid == ID_DOCTYPE:
                self.doctype = _text(view, cdata, csize)
            elif cid == ID_DOCTYPE_VERSION:
                self.doctype_version = _uint(view, cdata, csize)
            elif cid == ID_DOCTYPE_READ_VERSION:
                self.doctype_read_version = _uint(view, cdata, csize)
        if self.doctype != DOCTYPE:
            raise ValueError(f"DocType is {self.doctype!r}, not {DOCTYPE!r}")
        if self.doctype_read_version > DOCTYPE_VERSION:
            raise ValueError(f"DocTypeReadVersion {self.doctype_read_version} is newer than this reader")

        element_id, size, segment_at = _read_element(view, data_at + size)
        if element_id != ID_SEGMENT:
            raise ValueError("no Segment after the EBML header")
        self.segment_data = segment_at
        self.segment_end = segment_at + size
        self._children = list(_children(view, segment_at, self.segment_end))

        # The live index: the SeekHead with the greatest generation whose CRC
        # verifies. Its per-object entries say which objects are committed.
        best_gen, best_uids, have_live = -1, None, False
        seen, malformed_index = 0, False
        for cid, csize, cdata, _ in self._children:
            if cid != ID_SEEK_HEAD or seen >= 2:
                continue
            seen += 1
            # Fetch before handling parse failures: transport exceptions must
            # propagate even when they use ValueError or IndexError.
            index_data = bytes(view[cdata:cdata + csize])
            try:
                gen, uids, positions, top, crc_ok = self._read_seek_head(index_data)
            except (ValueError, IndexError):
                malformed_index = True
                continue
            if crc_ok and gen > best_gen:
                best_gen, best_uids, have_live = gen, uids, True
                self._index_positions, self._index_top = positions, top
        if have_live:
            self.generation = best_gen
            self._live_uids = set(best_uids)
        elif malformed_index:
            raise ValueError("no valid committed index after malformed SeekHead")

        # A session that died between writing and committing, or between
        # committing and freeing, leaves an element twice. The one at the place
        # the index gives counts, if there is one. Several places for one uid
        # are several objects: early files hold such.
        starts = {cat for _, _, _, cat in self._children}
        places: dict[int, set[int]] = {}
        for key, position in [*self._index_positions, *self._index_top]:
            places.setdefault(key, set()).add(position + self.segment_data)

        def superseded(key: int, at: int) -> bool:
            named = places.get(key, set())
            return at not in named and bool(named & starts)

        # Info, Tags, notes or cues that the index does not name were never
        # committed. An index that names objects and none of these is not ours.
        names_top = have_live and (bool(self._index_top) or not best_uids)
        all_places = set().union(*places.values()) if places else set()

        for cid, csize, cdata, cat in self._children:
            if cid in (ID_INFO, ID_TAGS, ID_PTO_ANNOTATIONS, ID_CUES) and (
                    superseded(-cid, cat) or (names_top and -cid not in places)):
                continue
            if cid == ID_INFO:
                self._read_info(cdata, cdata + csize)
            elif cid == ID_PTO_BANNER:
                self.banner = _text(view, cdata, csize)
            elif cid == ID_ATTACHMENTS:
                try:
                    files = [self._read_attached_file(aat)
                             for aid, _, _, aat in _children(view, cdata, cdata + csize)
                             if aid == ID_ATTACHED_FILE]
                except (ValueError, IndexError):
                    # Cut off by a session that died (writers up to 0.4.0),
                    # if the index does not name it.
                    if have_live and cat not in all_places:
                        continue
                    raise
                for obj in files:
                    if obj is None or obj.uid == 0:
                        continue
                    if self._live_uids is not None and obj.uid not in self._live_uids:
                        continue
                    if superseded(obj.uid, cat):
                        continue
                    self._objects.append(obj)
                    self._by_uid[obj.uid] = obj
            elif cid == ID_TAGS:
                self._read_tags(cdata, cdata + csize)
            elif cid == ID_PTO_ANNOTATIONS:
                self._read_annotations(cdata, cdata + csize)
            elif cid == ID_CUES:
                self._read_cues(cdata, cdata + csize)

        # The walk goes by position, but an object may lie in space that an
        # earlier one gave up. The index lists the objects in write order.
        if have_live:
            rank = {uid: i for i, uid in reversed(list(enumerate(best_uids)))}
            self._objects.sort(key=lambda o: rank[o.uid])

    def _read_seek_head(self, view: bytes):
        start, stop = 0, len(view)
        gen, uids, positions, top = 0, [], [], []
        stored_crc, after_crc, has_crc = 0, start, False
        for cid, csize, cdata, cat in _children(view, start, stop):
            if cid == ID_CRC32 and csize == 4:
                stored_crc = int.from_bytes(bytes(view[cdata:cdata + 4]), "little")
                has_crc, after_crc = True, cdata + 4
            elif cid == ID_PTO_GENERATION:
                gen = _uint(view, cdata, csize)
            elif cid == ID_SEEK:
                target, position, uid = 0, -1, 0
                for sid, ssize, sdata, _ in _children(view, cdata, cdata + csize):
                    if sid == ID_SEEK_ID:
                        target = _uint(view, sdata, ssize)
                    elif sid == ID_SEEK_POSITION:
                        position = _uint(view, sdata, ssize)
                    elif sid == ID_PTO_SEEK_UID:
                        uid = _uint(view, sdata, ssize)
                if uid:
                    uids.append(uid)
                    if target == ID_ATTACHED_FILE and position >= 0:
                        positions.append((uid, position))
                elif position >= 0:
                    top.append((-target, position))
        crc_ok = has_crc and crc32_ebml(view[after_crc:stop]) == stored_crc
        return gen, uids, positions, top, crc_ok

    def _read_info(self, start: int, stop: int) -> None:
        view = self.view
        for cid, csize, cdata, _ in _children(view, start, stop):
            if cid == ID_TITLE:
                self.title = _text(view, cdata, csize)
            elif cid == ID_MUXING_APP:
                self.muxing_app = _text(view, cdata, csize)
            elif cid == ID_WRITING_APP:
                self.writing_app = _text(view, cdata, csize)
            elif cid == ID_SEGMENT_UUID:
                self.uuid = bytes(view[cdata:cdata + csize])
            elif cid == ID_DATE_UTC:
                self.date_utc = _sint(view, cdata, csize)

    def _read_attached_file(self, at: int) -> Optional[PtoObject]:
        view = self.view
        element_id, size, data_at = _read_element(view, at)
        if element_id != ID_ATTACHED_FILE:
            return None
        fields = dict(uid=0, name="", kind="", encoding="", offset=0, size=0,
                      media_type="", description="", rows=0, raw_size=0)
        for cid, csize, cdata, _ in _children(view, data_at, data_at + size):
            if cid == ID_FILE_UID:
                fields["uid"] = _uint(view, cdata, csize)
            elif cid == ID_FILE_NAME:
                fields["name"] = _text(view, cdata, csize)
            elif cid == ID_PTO_KIND:
                fields["kind"] = _text(view, cdata, csize)
            elif cid == ID_PTO_ENCODING:
                fields["encoding"] = _text(view, cdata, csize)
            elif cid == ID_FILE_MEDIA_TYPE:
                fields["media_type"] = _text(view, cdata, csize)
            elif cid == ID_FILE_DESCRIPTION:
                fields["description"] = _text(view, cdata, csize)
            elif cid == ID_PTO_ROW_COUNT:
                fields["rows"] = _uint(view, cdata, csize)
            elif cid == ID_PTO_RAW_SIZE:
                fields["raw_size"] = _uint(view, cdata, csize)
            elif cid == ID_FILE_DATA:
                fields["offset"], fields["size"] = cdata, csize
        return PtoObject(**fields)

    def _read_tags(self, start: int, stop: int) -> None:
        view = self.view
        for cid, csize, cdata, _ in _children(view, start, stop):
            if cid != ID_TAG:
                continue
            target = 0
            simple: list[tuple[int, int]] = []
            for tid, tsize, tdata, _ in _children(view, cdata, cdata + csize):
                if tid == ID_TARGETS:
                    for uid_id, usize, udata, _ in _children(view, tdata, tdata + tsize):
                        if uid_id == ID_TAG_ATTACHMENT_UID:
                            target = _uint(view, udata, usize)
                elif tid == ID_SIMPLE_TAG:
                    simple.append((tdata, tdata + tsize))
            for s_start, s_stop in simple:
                tag = PtoTag(name="", target=target)
                for sid, ssize, sdata, _ in _children(view, s_start, s_stop):
                    if sid == ID_TAG_NAME:
                        tag.name = _text(view, sdata, ssize)
                    elif sid == ID_PTO_TAG_INDEX:
                        tag.index = _sint(view, sdata, ssize)
                    elif sid == ID_PTO_TAG_SOURCE_TYPE:
                        tag.source_type = _uint(view, sdata, ssize)
                    elif sid == ID_TAG_STRING:
                        tag.type, tag.value = TAG_TEXT, _text(view, sdata, ssize)
                    elif sid == ID_TAG_BINARY:
                        tag.type, tag.value = TAG_BYTES, bytes(view[sdata:sdata + ssize])
                    elif sid == ID_PTO_TAG_UINT:
                        tag.type, tag.value = TAG_UINT, _uint(view, sdata, ssize)
                    elif sid == ID_PTO_TAG_INT:
                        tag.type, tag.value = TAG_INT, _sint(view, sdata, ssize)
                    elif sid == ID_PTO_TAG_FLOAT:
                        tag.type, tag.value = TAG_FLOAT, _float(view, sdata, ssize)
                    elif sid == ID_PTO_TAG_DATE:
                        tag.type, tag.value = TAG_DATE, _sint(view, sdata, ssize)
                    elif sid == ID_PTO_TAG_UID:
                        tag.type, tag.value = TAG_UID, _uint(view, sdata, ssize)
                    elif sid == ID_PTO_TAG_UIDS:
                        raw = bytes(view[sdata:sdata + ssize])
                        tag.type, tag.value = TAG_UIDS, [int.from_bytes(raw[i:i + 8], "big") for i in range(0, len(raw) - 7, 8)]
                    elif sid == ID_PTO_TAG_FLOATS:
                        raw = bytes(view[sdata:sdata + ssize])
                        tag.type, tag.value = TAG_FLOATS, list(struct.unpack(f">{len(raw) // 8}d", raw[:len(raw) // 8 * 8]))
                    elif sid == ID_PTO_TAG_INTS:
                        raw = bytes(view[sdata:sdata + ssize])
                        tag.type, tag.value = TAG_INTS, list(struct.unpack(f">{len(raw) // 8}q", raw[:len(raw) // 8 * 8]))
                self._tags.append(tag)

    def _read_annotations(self, start: int, stop: int) -> None:
        view = self.view
        for cid, csize, cdata, _ in _children(view, start, stop):
            if cid != ID_PTO_ANNOTATION:
                continue
            note = PtoAnnotation(text="")
            for aid, asize, adata, _ in _children(view, cdata, cdata + csize):
                if aid == ID_PTO_ANNOTATION_TARGET:
                    note.target = _uint(view, adata, asize)
                elif aid == ID_PTO_ANNOTATION_FIRST_ROW:
                    note.first_row = _uint(view, adata, asize)
                elif aid == ID_PTO_ANNOTATION_LAST_ROW:
                    note.last_row = _uint(view, adata, asize)
                elif aid == ID_PTO_ANNOTATION_TEXT:
                    note.text = _text(view, adata, asize)
                elif aid == ID_PTO_ANNOTATION_AUTHOR:
                    note.author = _text(view, adata, asize)
                elif aid == ID_PTO_ANNOTATION_DATE:
                    note.when = _sint(view, adata, asize)
            self._annotations.append(note)

    def _read_cues(self, start: int, stop: int) -> None:
        view = self.view
        for cid, csize, cdata, _ in _children(view, start, stop):
            if cid != ID_CUE_POINT:
                continue
            uid, event, offset, time = 0, 0, 0, 0
            for pid, psize, pdata, _ in _children(view, cdata, cdata + csize):
                if pid == ID_PTO_CUE_UID:
                    uid = _uint(view, pdata, psize)
                elif pid == ID_PTO_CUE_EVENT:
                    event = _uint(view, pdata, psize)
                elif pid == ID_PTO_CUE_OFFSET:
                    offset = _uint(view, pdata, psize)
                elif pid == ID_PTO_CUE_TIME:
                    time = _uint(view, pdata, psize)
            self._cues.setdefault(uid, []).append(PtoCue(event, offset, time))

    # -- asking ----------------------------------------------------------- #
    def objects(self) -> list[PtoObject]:
        """Every live object, in the order they were written."""
        return list(self._objects)

    def object(self, uid: int) -> PtoObject:
        try:
            return self._by_uid[int(uid)]
        except KeyError:
            raise KeyError(f"no object with uid {uid}") from None

    def has(self, uid: int) -> bool:
        return int(uid) in self._by_uid

    def find(self, name: str) -> Optional[PtoObject]:
        """The most recently written object with this name, or None."""
        for obj in reversed(self._objects):
            if obj.name == name:
                return obj
        return None

    # -- file links ----------------------------------------------------------

    def _base_dir(self) -> Path:
        base = getattr(self, "_link_base", None)
        return base if base is not None else Path(os.path.abspath(self.path)).parent

    def is_link(self, obj) -> bool:
        """Whether ``obj`` is a link (``pto.link.path``): a payload outside the container."""
        uid = self._resolve(obj).uid
        return any(t.target == uid and t.name == LINK_PATH for t in self._tags)

    def is_packed(self, obj) -> bool:
        """Whether ``obj`` is a packed link, whose record :func:`unpack` restores."""
        uid = self._resolve(obj).uid
        return any(t.target == uid and t.name == PACKED_PATH for t in self._tags)

    def link(self, obj) -> "LinkInfo":
        """What a link records. Raises KeyError when ``obj`` is not a link."""
        o = self._resolve(obj)
        info = _read_record(self.tags_for(o.uid), packed=False)
        if info is None:
            raise KeyError(f"object {o.uid} is not a link")
        info.uid = o.uid
        return info

    def _locate(self, info: "LinkInfo") -> tuple[str, str, int]:
        status, path, size, _why = self._locate_why(info)
        return status, path, size

    def _locate_why(self, info: "LinkInfo") -> tuple[str, str, int, str]:
        """Where a link's target is: a URI through its resolver; a file at the
        recorded path, then by name beside the container, then through the
        record's fallback URI. The fourth item is a remote target's reason."""
        def take(t: Path):
            if t.is_file():
                size = t.stat().st_size
                return (LINK_OK if size == info.size else LINK_SIZE_CHANGED), str(t), size, ""
            return None

        if is_link_uri(info.path):
            local, why = _fetch_uri(info, info.path)
            if local is None:
                return LINK_MISSING, "", 0, why
            return take(Path(local)) or (LINK_MISSING, "", 0,
                                         f"{info.path} resolved to {local}, which is not a file")
        recorded = Path(info.path)
        base = self._base_dir()
        tries = [recorded if recorded.is_absolute() else base / recorded]
        beside = base / recorded.name
        if beside != tries[0]:
            tries.append(beside)
        for t in tries:
            hit = take(t)
            if hit:
                return hit
        if info.uri:
            local, why = _fetch_uri(info, info.uri)
            if local is not None:
                hit = take(Path(local))
                if hit:
                    return hit
                why = f"{info.uri} resolved to {local}, which is not a file"
            return LINK_MISSING, "", 0, why
        return LINK_MISSING, "", 0, ""

    def resolve_link(self, obj) -> str:
        """The file a link reads: the recorded path (from the container's
        directory), then the same name beside the container, which must have
        the recorded size -- never a silently different file. Raises
        :class:`LinkError` saying which, otherwise."""
        info = self.link(obj)
        status, path, size, why = self._locate_why(info)
        if status == LINK_OK:
            return path
        if status == LINK_MISSING and is_link_uri(info.path):
            raise LinkError(f"linked object unavailable: {why}")
        if status == LINK_MISSING:
            raise LinkError(f"linked file missing: {info.path} (not at the recorded path, "
                            f"not beside {self.path})" + (f"; {why}" if why else ""))
        raise LinkError(f"linked file changed: {path} is {size} bytes, {info.size} were linked")

    def _map_link(self, o: PtoObject) -> memoryview:
        path = self.resolve_link(o)
        maps = self.__dict__.setdefault("_link_maps", [])
        handle = open(path, "rb")
        if os.path.getsize(path) == 0:
            handle.close()
            return memoryview(b"")
        mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        maps.append((handle, mapped))
        return memoryview(mapped)

    def verify_links(self, hash: bool = True) -> list["LinkCheck"]:
        """Every link checked: ok, missing, size changed, hash changed
        (``hash=False`` checks presence and size only)."""
        out = []
        for o in self._objects:
            info = _read_record(self.tags_for(o.uid), packed=False)
            if info is None:
                continue
            status, path, _, why = self._locate_why(info)
            if status == LINK_OK and hash and info.sha256 and sha256_file(path) != info.sha256:
                status = LINK_HASH_CHANGED
            out.append(LinkCheck(o.uid, status, info.path, path, why))
        return out

    def find_link_candidates(self, obj, root) -> list["LinkCandidate"]:
        """Files under ``root`` named like the link's target, those with the
        recorded size first. Nothing is hashed: :func:`relink` confirms."""
        info = self.link(obj)
        want = _target_name(info)
        found = []
        for folder, _dirs, files in os.walk(root, onerror=lambda e: None):
            for f in files:
                if f != want:
                    continue
                path = os.path.join(folder, f)
                try:
                    size = os.path.getsize(path)
                except OSError:
                    continue
                found.append(LinkCandidate(path, size, size == info.size))
        found.sort(key=lambda c: (not c.size_matches, c.path))
        return found

    def find_all(self, name: str) -> list[PtoObject]:
        return [o for o in self._objects if o.name == name]

    def _resolve(self, obj) -> PtoObject:
        if isinstance(obj, PtoObject):
            return obj
        if isinstance(obj, int):
            return self.object(obj)
        found = self.find(obj)
        if found is None:
            raise KeyError(obj)
        return found

    def data(self, obj) -> memoryview:
        """The payload as stored, as a slice of the mapping: no copy, no decode.
        A link's payload is its target file, mapped (see :meth:`resolve_link`)."""
        o = self._resolve(obj)
        if o.size == 0 and self.is_link(o):
            return self._map_link(o)
        got = self.view[o.offset:o.offset + o.size]
        return got if isinstance(got, memoryview) else memoryview(got)

    def read(self, obj) -> bytes:
        """The payload decoded: a coded object (``json+zstd``) comes back as
        the bytes it was added with. Raises KeyError naming the codec when it
        is not registered."""
        o = self._resolve(obj)
        stored = bytes(self.data(o))
        enc = split_encoding(o.encoding)
        if not enc.codec or not stored:
            return stored
        if not has_codec(enc.codec):
            raise KeyError(f"object {o.uid} is encoded {o.encoding!r} and no {enc.codec} codec is registered")
        return decompress_bytes(enc.codec, stored, o.raw_size)

    def tags(self) -> list[PtoTag]:
        return list(self._tags)

    def tags_for(self, uid: int) -> list[PtoTag]:
        return [t for t in self._tags if t.target == int(uid)]

    def annotations(self) -> list[PtoAnnotation]:
        return list(self._annotations)

    def cues(self, uid: int) -> list[PtoCue]:
        return sorted(self._cues.get(int(uid), []), key=lambda c: c.event)

    def elements(self) -> list[Element]:
        """Every element of the file with its depth: what a tree command shows."""
        out: list[Element] = []

        def walk(start: int, stop: int, depth: int) -> None:
            for cid, csize, cdata, cat in _children(self.view, start, stop):
                out.append(Element(cid, ELEMENT_NAMES.get(cid, ""), cat, cdata, csize, depth))
                if cid in MASTER_IDS:
                    walk(cdata, cdata + csize, depth + 1)
        _, size, data_at = _read_element(self.view, self.ebml_offset)
        out.append(Element(ID_EBML_HEADER, "EBML", self.ebml_offset, data_at, size, 0))
        walk(data_at, data_at + size, 1)
        seg_id, seg_size, seg_data = _read_element(self.view, data_at + size)
        out.append(Element(seg_id, "Segment", data_at + size, seg_data, seg_size, 0))
        walk(seg_data, seg_data + seg_size, 1)
        return out

    def verify(self) -> list[str]:
        """Problems with the framing; empty means clean."""
        problems: list[str] = []
        try:
            if self.segment_end != len(self.view):
                problems.append(f"the Segment ends at {self.segment_end}, the file at {len(self.view)}")
            for e in self.elements():
                if e.data_offset + e.size > len(self.view):
                    problems.append(f"{e.name or hex(e.id)} at {e.offset} runs past the end of the file")
        except ValueError as exc:
            problems.append(str(exc))
        for o in self._objects:
            if o.offset % ALIGNMENT:
                problems.append(f"warning: payload of {o.uid} at {o.offset} is not {ALIGNMENT}-byte aligned")
        return problems

    def close(self) -> None:
        for handle, mapped in getattr(self, "_link_maps", []):
            try:
                mapped.close()
            except BufferError:
                pass
            handle.close()
        self._link_maps = []
        view = getattr(self, "view", None)
        if isinstance(view, memoryview):
            try:
                view.release()
            except BufferError:
                pass
        self.view = None
        if getattr(self, "_map", None) is not None:
            try:
                self._map.close()
            except BufferError:
                pass
            self._map = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None
        # A reader over a member of another container (open_address) keeps
        # that container open; its own view is released above, first.
        outer = getattr(self, "_outer", None)
        if outer is not None:
            self._outer = None
            outer.close()

    def __enter__(self) -> "PtoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def _as_chunks(data, nbytes: Optional[int]) -> tuple[Iterable, int]:
    if isinstance(data, (bytes, bytearray, memoryview)):
        return (data,), len(memoryview(data).cast("B"))
    chunks = list(data)
    total = sum(len(memoryview(c).cast("B")) for c in chunks)
    if nbytes is not None and nbytes != total:
        raise ValueError(f"declared {nbytes} bytes, got {total}")
    return chunks, total


def _object_seek(uid: int, position: int) -> bytes:
    return element(ID_SEEK, element(ID_SEEK_ID, id_bytes(ID_ATTACHED_FILE))
                   + uint_element(ID_PTO_SEEK_UID, uid, octets=8)
                   + uint_element(ID_SEEK_POSITION, position, octets=8))


def _top_seek(element_id: int, position: int) -> bytes:
    return element(ID_SEEK, element(ID_SEEK_ID, id_bytes(element_id))
                   + uint_element(ID_SEEK_POSITION, position, octets=8))


#: Every index entry is fixed-width by construction, so the reserve is exact.
_OBJECT_SEEK_BYTES = len(_object_seek(1, 0))
_TOP_SEEK_BYTES = len(_top_seek(ID_INFO, 0))
#: CRC element, generation element, four top-level entries, the smallest Void.
_SEEK_HEAD_FIXED = (1 + 1 + 4) + len(uint_element(ID_PTO_GENERATION, 1, octets=8)) + 4 * _TOP_SEEK_BYTES + 2


class PtoWriter:
    """Streams a container: header, indexes reserved, then objects, then the
    metadata, then both indexes patched in place and the file closed.

    Nothing is buffered but each object's own header; a payload larger than
    memory is an iterable of byte chunks.

    The index comes in two shapes, chosen at close. Up to ``max_objects``
    objects, both reserved indexes are written in full: a generation, a
    CRC-32 and one entry per object, which is what lets the C++ header open
    the file for editing and a reader over byte ranges reach any object from
    the head of the file. Past that -- a container of sixty thousand chunks,
    where a full index would be megabytes a streaming reader must fetch
    before its first byte of data -- the first index lists only the objects
    added with ``seek=True`` (the directory objects), carries no CRC, and the
    file reads as an append-only container: every object is live, a reader
    walks ``Attachments`` for what the index does not name, and the C++
    header opens it read-only and compacts it to a file it can edit.
    """

    def __init__(self, path, *, title: str = "", writing_app: str = "",
                 banner: Optional[str] = DEFAULT_BANNER, max_objects: int = 256,
                 doctype_version: int = DOCTYPE_VERSION, align: int = ALIGNMENT,
                 max_seeks: Optional[int] = None):
        if max_seeks is not None and max_seeks > max_objects:
            max_objects = max_seeks
        self.path = Path(path)
        self._align = int(align)
        self._max_objects = int(max_objects)
        self._objects: list[PtoObject] = []
        self._element_at: list[int] = []
        self._seek_flag: list[bool] = []
        self._used_uids: set[int] = set()
        self._next_uid = 1
        self._tags: list[PtoTag] = []
        self._annotations: list[PtoAnnotation] = []
        self._cues: dict[int, list[PtoCue]] = {}
        self.title = title
        self.writing_app = writing_app
        #: 16 bytes identifying the file; None draws a fresh one. A rewrite of an
        #: existing container (relink, pack, unpack) keeps the original's.
        self.uuid: Optional[bytes] = None
        self._closed = False
        self._file = open(self.path, "wb+")

        self._file.write(element(ID_EBML_HEADER, (
            uint_element(ID_EBML_VERSION, 1)
            + uint_element(ID_EBML_READ_VERSION, 1)
            + uint_element(ID_EBML_MAX_ID_LENGTH, 4)
            + uint_element(ID_EBML_MAX_SIZE_LENGTH, 8)
            + string_element(ID_DOCTYPE, DOCTYPE)
            + uint_element(ID_DOCTYPE_VERSION, doctype_version)
            + uint_element(ID_DOCTYPE_READ_VERSION, DOCTYPE_READ_VERSION)
        )))
        self._file.write(id_bytes(ID_SEGMENT))
        self._segment_size_at = self._file.tell()
        self._file.write(size_bytes(0, FIXED_SIZE_WIDTH))
        self._segment_data_at = self._file.tell()

        # Two indexes, reserved as Void at the head of the Segment: the commit
        # protocol rewrites one where it lies.
        self._index_reserve = _SEEK_HEAD_FIXED + self._max_objects * _OBJECT_SEEK_BYTES
        self._index_at: list[int] = []
        for _ in range(2):
            self._index_at.append(self._file.tell())
            self._file.write(id_bytes(ID_SEEK_HEAD) + size_bytes(self._index_reserve, FIXED_SIZE_WIDTH))
            self._file.write(void_bytes(self._index_reserve))
        if banner:
            self._file.write(string_element(ID_PTO_BANNER, banner))
        self._info_at = 0
        self._tags_at = 0
        self._notes_at = 0
        self._cues_at = 0

    # -- writing ---------------------------------------------------------- #
    def add(self, name: str, kind: str, data, *, uid: Optional[int] = None,
            encoding: str = "raw", seek: bool = False, nbytes: Optional[int] = None,
            media_type: str = "", description: str = "", rows: int = 0,
            raw_size: int = 0) -> PtoObject:
        """Attach one payload. ``data`` is bytes or an iterable of byte chunks.
        ``seek`` marks a directory object: one the index must name even when
        the container outgrows a full index (see the class note)."""
        chunks, total = _as_chunks(data, nbytes)
        # An automatic uid is the smallest positive integer not yet used,
        # including by uids the caller chose. A uid the caller chooses is the
        # caller's: the specification wants it unique in the file, and a
        # profile that numbers its objects from its own index is trusted to
        # keep it so.
        if uid is None:
            uid = self._next_uid
            while uid in self._used_uids:
                uid += 1
            self._next_uid = uid + 1
        else:
            uid = int(uid)
            if uid == 0:
                raise ValueError("uid 0 is reserved for the file itself")
        self._used_uids.add(uid)
        _check_name(name)
        head = uint_element(ID_FILE_UID, uid, octets=UID_OCTETS)
        head += string_element(ID_PTO_KIND, kind)
        head += string_element(ID_PTO_ENCODING, encoding)
        if name:
            head += string_element(ID_FILE_NAME, name)
        if media_type:
            head += string_element(ID_FILE_MEDIA_TYPE, media_type)
        if description:
            head += string_element(ID_FILE_DESCRIPTION, description)
        if raw_size:
            head += uint_element(ID_PTO_RAW_SIZE, raw_size, octets=8)
        if rows:
            head += uint_element(ID_PTO_ROW_COUNT, rows, octets=8)
        data_head = id_bytes(ID_FILE_DATA) + size_bytes(total, FIXED_SIZE_WIDTH)
        attached = (id_bytes(ID_ATTACHED_FILE)
                    + size_bytes(len(head) + len(data_head) + total, FIXED_SIZE_WIDTH)
                    + head + data_head)
        full = (id_bytes(ID_ATTACHMENTS)
                + size_bytes(len(attached) + total, FIXED_SIZE_WIDTH)
                + attached)

        at = self._file.tell()
        pad = self._padding_for(at + len(full))
        if pad:
            self._file.write(void_bytes(pad))
            at += pad
        self._file.write(full)
        payload_at = self._file.tell()
        for chunk in chunks:
            self._file.write(chunk)
        obj = PtoObject(uid=uid, name=name, kind=kind, encoding=encoding, offset=payload_at,
                        size=total, media_type=media_type, description=description,
                        rows=rows, raw_size=raw_size)
        self._objects.append(obj)
        self._element_at.append(at)
        self._seek_flag.append(bool(seek))
        return obj

    def add_link(self, path, name: Optional[str] = None, kind: str = "attachment", *,
                 encoding: str = "raw", media_type: str = "", uid: Optional[int] = None,
                 source_uri: str = "") -> PtoObject:
        """Add an object whose payload stays in ``path``: recorded relative to
        this container's directory (absolute on another volume), with its
        size, SHA-256 and modification time. Readers read the target as if it
        were inside (:meth:`PtoReader.resolve_link`)."""
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"cannot link {path}: not a file")
        info = LinkInfo(0, _recorded_path(target, Path(os.path.abspath(self.path)).parent),
                        target.stat().st_size, sha256_file(target), int(target.stat().st_mtime),
                        source_uri)
        obj = self.add(name or target.name, kind, b"", uid=uid, encoding=encoding, media_type=media_type)
        for tag in _record_tags(obj.uid, info, packed=False):
            self.add_tag(tag)
        return obj

    def add_uri_link(self, uri: str, size: int, sha256: str, name: Optional[str] = None,
                     kind: str = "attachment", *, encoding: str = "raw", media_type: str = "",
                     uid: Optional[int] = None) -> PtoObject:
        """Add a link whose target is a URI (``scheme://...``). ptolib cannot
        hash a remote object, so the caller gives its size and SHA-256; reads go
        through the scheme's resolver (:func:`register_link_resolver`) and are
        checked against them."""
        if not is_link_uri(uri):
            raise ValueError(f"not a URI link target: {uri}")
        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise ValueError("a URI link needs the target's SHA-256 as 64 lowercase hex digits")
        info = LinkInfo(0, uri, int(size), sha256)
        obj = self.add(name or _target_name(info) or uri, kind, b"", uid=uid, encoding=encoding,
                       media_type=media_type)
        for tag in _record_tags(obj.uid, info, packed=False):
            self.add_tag(tag)
        return obj

    def add_coded(self, name: str, kind: str, data, codec: str, *,
                  inner_encoding: str = "raw", level: Optional[int] = None,
                  **kwargs) -> PtoObject:
        """Attach a payload compressed with a registered codec: the encoding
        becomes ``inner+codec`` and the decoded size is recorded."""
        raw = bytes(data) if isinstance(data, (bytes, bytearray, memoryview)) else b"".join(bytes(c) for c in data)
        packed = compress_bytes(codec, raw, level)
        return self.add(name, kind, packed, encoding=f"{inner_encoding}+{codec}",
                        raw_size=len(raw), **kwargs)

    def add_tag(self, tag: PtoTag) -> None:
        self._tags.append(tag)

    def add_annotation(self, note: PtoAnnotation) -> None:
        self._annotations.append(note)

    def set_cues(self, uid: int, cues: Iterable[PtoCue]) -> None:
        self._cues[int(uid)] = list(cues)

    def _padding_for(self, payload_at: int) -> int:
        if self._align <= 1:
            return 0
        short = (-payload_at) % self._align
        return short + self._align if short == 1 else short

    def rewrite(self, obj: PtoObject, data) -> None:
        """Overwrite a payload in place, same size. For a directory object
        whose contents depend on where everything else landed."""
        payload = bytes(data)
        if len(payload) != obj.size:
            raise ValueError(f"rewrite of {obj.name!r} is {len(payload)} B, not {obj.size}")
        here = self._file.tell()
        self._file.seek(obj.offset)
        self._file.write(payload)
        self._file.seek(here)

    def read(self, obj: PtoObject) -> bytes:
        """Read back a payload this writer already wrote, as stored.

        Seek, read, seek back: `os.pread` would leave the position alone but
        does not exist on Windows. The flush is not optional -- the bytes may
        still be in Python's write buffer, and a read that misses them comes
        back short without saying so."""
        self._file.flush()
        here = self._file.tell()
        try:
            self._file.seek(obj.offset)
            got = self._file.read(obj.size)
        finally:
            self._file.seek(here)
        return got

    @property
    def objects(self) -> list[PtoObject]:
        return list(self._objects)

    # -- closing ---------------------------------------------------------- #
    def _write_top(self, element_id: int, payload: bytes) -> int:
        at = self._file.tell()
        self._file.write(element(element_id, payload))
        return at

    def _build_info(self) -> bytes:
        body = element(ID_SEGMENT_UUID, self.uuid or os.urandom(16))
        if self.title:
            body += string_element(ID_TITLE, self.title)
        body += string_element(ID_MUXING_APP, f"ptolib.py {__version__}")
        if self.writing_app:
            body += string_element(ID_WRITING_APP, self.writing_app)
        import time
        body += element(ID_DATE_UTC, (time.time_ns() - EBML_EPOCH_NS).to_bytes(8, "big", signed=True))
        return body

    def _build_tags(self) -> bytes:
        body = b""
        for t in self._tags:
            targets = element(ID_TARGETS, uint_element(ID_TAG_ATTACHMENT_UID, t.target, octets=8) if t.target else b"")
            simple = string_element(ID_TAG_NAME, t.name)
            if t.index != -1:
                simple += int_element(ID_PTO_TAG_INDEX, t.index)
            if t.source_type:
                simple += uint_element(ID_PTO_TAG_SOURCE_TYPE, t.source_type)
            simple += _tag_value_element(t)
            body += element(ID_TAG, targets + element(ID_SIMPLE_TAG, simple))
        return body

    def _build_annotations(self) -> bytes:
        body = b""
        for n in self._annotations:
            note = b""
            if n.target:
                note += uint_element(ID_PTO_ANNOTATION_TARGET, n.target, octets=8)
            if n.first_row or n.last_row:
                note += uint_element(ID_PTO_ANNOTATION_FIRST_ROW, n.first_row)
                note += uint_element(ID_PTO_ANNOTATION_LAST_ROW, n.last_row)
            note += string_element(ID_PTO_ANNOTATION_TEXT, n.text)
            if n.author:
                note += string_element(ID_PTO_ANNOTATION_AUTHOR, n.author)
            if n.when:
                note += element(ID_PTO_ANNOTATION_DATE, int(n.when).to_bytes(8, "big", signed=True))
            body += element(ID_PTO_ANNOTATION, note)
        return body

    def _build_cues(self) -> bytes:
        body = b""
        for uid, cues in self._cues.items():
            for c in sorted(cues, key=lambda c: c.event):
                point = uint_element(ID_PTO_CUE_UID, uid, octets=8)
                point += uint_element(ID_PTO_CUE_EVENT, c.event)
                point += uint_element(ID_PTO_CUE_OFFSET, c.offset)
                if c.time:
                    point += uint_element(ID_PTO_CUE_TIME, c.time)
                body += element(ID_CUE_POINT, point)
        return body

    def _write_index(self, which: int, generation: int, full: bool) -> None:
        seg = self._segment_data_at
        seeks = b""
        for eid, at in ((ID_INFO, self._info_at), (ID_TAGS, self._tags_at),
                        (ID_PTO_ANNOTATIONS, self._notes_at), (ID_CUES, self._cues_at)):
            if at:
                seeks += _top_seek(eid, at - seg)
        for obj, at, flagged in zip(self._objects, self._element_at, self._seek_flag):
            if full or flagged:
                seeks += _object_seek(obj.uid, at - seg)
        if full:
            body = uint_element(ID_PTO_GENERATION, generation, octets=8) + seeks
            crc_bytes = 1 + 1 + 4
        else:
            # A hint index: no generation and no CRC, so a reader treats every
            # object as live and uses the entries only to find these quickly.
            body = seeks
            crc_bytes = 0
        pad = self._index_reserve - crc_bytes - len(body)
        if pad < 0 or pad == 1:
            raise ValueError("the index outgrew its reserve; more objects were added with "
                             "seek=True than max_objects allows")
        body += void_bytes(pad)
        crc = element(ID_CRC32, crc32_ebml(body).to_bytes(4, "little")) if full else b""
        here = self._file.tell()
        self._file.seek(self._index_at[which])
        self._file.write(id_bytes(ID_SEEK_HEAD) + size_bytes(self._index_reserve, FIXED_SIZE_WIDTH) + crc + body)
        self._file.seek(here)

    @property
    def index_is_full(self) -> bool:
        """Whether close() will write full, committed indexes (see the class note)."""
        return len(self._objects) <= self._max_objects

    def close(self) -> None:
        if self._closed:
            return
        self._info_at = self._write_top(ID_INFO, self._build_info())
        if self._tags:
            self._tags_at = self._write_top(ID_TAGS, self._build_tags())
        if self._annotations:
            self._notes_at = self._write_top(ID_PTO_ANNOTATIONS, self._build_annotations())
        if self._cues:
            self._cues_at = self._write_top(ID_CUES, self._build_cues())
        end = self._file.tell()
        self._file.seek(self._segment_size_at)
        self._file.write(size_bytes(end - self._segment_data_at, FIXED_SIZE_WIDTH))
        self._file.seek(end)
        # Index A is generation 1 and live; B stays a Void the next commit fills.
        self._write_index(0, 1, self.index_is_full)
        self._file.flush()
        self._file.close()
        self._closed = True

    def __enter__(self) -> "PtoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _tag_value_element(t: PtoTag) -> bytes:
    v = t.value
    if t.type == TAG_EMPTY or v is None:
        return b""
    if t.type == TAG_TEXT:
        return string_element(ID_TAG_STRING, str(v))
    if t.type == TAG_BYTES:
        return element(ID_TAG_BINARY, bytes(v))
    if t.type == TAG_UINT:
        return uint_element(ID_PTO_TAG_UINT, int(v))
    if t.type == TAG_INT:
        return int_element(ID_PTO_TAG_INT, int(v))
    if t.type == TAG_FLOAT:
        return float_element(ID_PTO_TAG_FLOAT, float(v))
    if t.type == TAG_DATE:
        return element(ID_PTO_TAG_DATE, int(v).to_bytes(8, "big", signed=True))
    if t.type == TAG_UID:
        return uint_element(ID_PTO_TAG_UID, int(v), octets=8)
    if t.type == TAG_UIDS:
        return element(ID_PTO_TAG_UIDS, b"".join(int(u).to_bytes(8, "big") for u in v))
    if t.type == TAG_FLOATS:
        return element(ID_PTO_TAG_FLOATS, struct.pack(f">{len(v)}d", *[float(x) for x in v]))
    if t.type == TAG_INTS:
        return element(ID_PTO_TAG_INTS, struct.pack(f">{len(v)}q", *[int(x) for x in v]))
    raise ValueError(f"unknown tag type {t.type!r}")


def _check_name(name: str) -> None:
    """A name is a relative path to unpack to, and must stay under the target."""
    if not name:
        return
    if name.startswith(("/", "\\")) or (len(name) > 1 and name[1] == ":"):
        raise ValueError(f"object name {name!r} is not a relative path")
    parts = name.replace("\\", "/").split("/")
    depth = 0
    for part in parts:
        if part == "..":
            depth -= 1
            if depth < 0:
                raise ValueError(f"object name {name!r} escapes the directory it unpacks into")
        elif part and part != ".":
            depth += 1


_ADDRESS_SEPS = ("/", "\\") if os.name == "nt" else ("/",)


def _clean_member(text: str) -> str:
    """The member path, ``/``-joined: separators normalised, empty segments dropped."""
    for sep in _ADDRESS_SEPS[1:]:
        text = text.replace(sep, "/")
    return "/".join(part for part in text.split("/") if part)


def split_address(address) -> Optional[tuple[str, str]]:
    """Split a container address into ``(container, member)``, or None.

    Data inside a container is addressed as a path, ``<path>[/<member>...]``:
    the container is the **shortest leading prefix that is an existing regular
    file** (a directory never is), the rest is the member path (``""`` for the
    whole container). ``|`` is an ordinary character, not a separator. None
    when no prefix is an existing file. The C++ ``pto::split_address`` is the
    same rule; ``tests/data/address_cases.json`` is the shared table.
    """
    text = os.fspath(address)
    for i in range(1, len(text) + 1):
        if i < len(text) and text[i] not in _ADDRESS_SEPS:
            continue
        prefix = text[:i]
        if os.path.isfile(prefix):
            return prefix, _clean_member(text[i + 1:]) if i < len(text) else ""
    return None


def resolve_member(reader: "PtoReader", member: str) -> tuple[Optional[PtoObject], str]:
    """The object a member path names in ``reader``, and what is left below it.

    An object named by the whole path wins (the newest, as :meth:`PtoReader.find`);
    otherwise the shortest leading ``/``-prefix that names an object, with the
    rest returned for the container stored in it. ``(None, "")`` is the whole
    container. Raises KeyError when no prefix names an object.
    """
    path = _clean_member(member)
    if not path:
        return None, ""
    obj = reader.find(path)
    if obj is not None:
        return obj, ""
    parts = path.split("/")
    for k in range(1, len(parts)):
        obj = reader.find("/".join(parts[:k]))
        if obj is not None:
            return obj, "/".join(parts[k:])
    raise KeyError(f"no object named {path!r} in {reader.path}")


def open_address(address) -> tuple["PtoReader", Optional[PtoObject]]:
    """Open what an address names: ``(reader, object)``, object None for a whole container.

    Follows containers stored as members (``proj.cs.pto/m000.pto/burstwise/bursts``):
    the returned reader is the innermost container's, opened over the outer
    payload without copying it. The caller closes the outermost reader by
    closing the one returned (inner readers hold no file of their own).
    Raises FileNotFoundError when no prefix is an existing file, KeyError when
    a member names no object.
    """
    split = split_address(address)
    if split is None:
        raise FileNotFoundError(f"no part of {os.fspath(address)!r} is an existing file")
    container, member = split
    outer = PtoReader(container)
    reader, rest = outer, member
    try:
        while True:
            obj, rest = resolve_member(reader, rest)
            if not rest:
                if reader is not outer:
                    reader._outer = outer   # keep the mapping alive behind the inner view
                return reader, obj
            if reader.is_link(obj):
                # Below a link the address goes on inside the linked file.
                target = reader.resolve_link(obj)
                if reader is not outer:
                    reader.close()
                outer.close()
                outer = reader = PtoReader(target)
                continue
            inner = PtoReader.from_bytes(reader.data(obj), name=f"{reader.path}/{obj.name}")
            inner._link_base = reader._base_dir()
            reader = inner
    except Exception:
        outer.close()
        raise


# -- file links ----------------------------------------------------------------

LINK_PATH, LINK_SIZE, LINK_SHA256, LINK_MTIME, LINK_URI = (
    "pto.link.path", "pto.link.size", "pto.link.sha256", "pto.link.mtime", "pto.link.uri")
PACKED_PATH, PACKED_SIZE, PACKED_SHA256, PACKED_MTIME, PACKED_URI = (
    "pto.packed.path", "pto.packed.size", "pto.packed.sha256", "pto.packed.mtime", "pto.packed.uri")
LINK_OK, LINK_MISSING, LINK_SIZE_CHANGED, LINK_HASH_CHANGED = (
    "ok", "missing", "size changed", "hash changed")


class LinkError(OSError):
    """A link whose target is missing or no longer the file that was linked."""


@dataclass
class LinkInfo:
    """What a link records: the target relative to the container's directory
    (or absolute), its size, its SHA-256 and its modification time."""
    uid: int
    path: str
    size: int = 0
    sha256: str = ""
    mtime: int = 0
    uri: str = ""       # where the file came from; the fallback when the file is gone


@dataclass
class LinkCheck:
    uid: int
    status: str
    path: str
    resolved: str = ""
    why: str = ""       # a remote target's reason, when it could not be fetched


@dataclass
class LinkCandidate:
    path: str
    size: int
    size_matches: bool


# -- remote link targets ---------------------------------------------------------

_URI_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]+://")
_RESOLVERS: dict = {}


def is_link_uri(s) -> bool:
    """Whether ``s`` is a URI link target (``scheme://...``, a scheme of two or
    more characters, so a Windows drive ``C:/`` is a path)."""
    return isinstance(s, str) and _URI_RE.match(s) is not None


def link_uri_scheme(s) -> str:
    """The lowercased scheme of a URI link target, or ``""``."""
    return s.split("://", 1)[0].lower() if is_link_uri(s) else ""


def register_link_resolver(scheme: str, resolver) -> None:
    """Register (or replace) ``resolver(info, uri) -> local path`` for
    ``scheme``. The resolver fetches the object into its own cache and returns
    the local file (or ``None``/``""`` when it cannot; it may raise, and the
    message becomes the link's reason). ptolib checks the size (and the
    SHA-256 when verifying). Credentials belong to the resolver."""
    _RESOLVERS[scheme.lower()] = resolver


def unregister_link_resolver(scheme: str) -> bool:
    return _RESOLVERS.pop(scheme.lower(), None) is not None


def link_resolver_schemes() -> list:
    return sorted(_RESOLVERS)


def _fetch_uri(info: "LinkInfo", uri: str):
    """``(local path, "")`` or ``(None, reason)``."""
    scheme = link_uri_scheme(uri)
    fn = _RESOLVERS.get(scheme)
    if fn is None:
        return None, f"no resolver registered for '{scheme}://' links ({uri})"
    try:
        local = fn(info, uri)
    except Exception as exc:  # the resolver's reason is the link's reason
        return None, f"could not fetch {uri}: {exc}"
    if not local:
        return None, f"could not fetch {uri}"
    return str(local), ""


def _target_name(info: "LinkInfo") -> str:
    """The target's file name: the path's, or the last segment of a URI's path."""
    if not is_link_uri(info.path):
        return Path(info.path).name
    rest = re.split(r"[?#]", info.path.split("://", 1)[1], maxsplit=1)[0].rstrip("/")
    return rest.rsplit("/", 1)[-1]


def sha256_file(path) -> str:
    """The SHA-256 of a file, lowercase hex, read in blocks."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _recorded_path(target: Path, base: Path) -> str:
    """``target`` as a link records it: relative to ``base``, absolute across volumes."""
    target_abs = Path(os.path.abspath(target))
    try:
        if os.stat(target_abs).st_dev != os.stat(base).st_dev:
            return target_abs.as_posix()
        return Path(os.path.relpath(target_abs, base)).as_posix()
    except (OSError, ValueError):   # ValueError: another drive on Windows
        return target_abs.as_posix()


def _read_record(tags: list[PtoTag], packed: bool) -> Optional[LinkInfo]:
    names = (PACKED_PATH, PACKED_SIZE, PACKED_SHA256, PACKED_MTIME, PACKED_URI) if packed else \
        (LINK_PATH, LINK_SIZE, LINK_SHA256, LINK_MTIME, LINK_URI)
    by = {t.name: t.value for t in tags}
    if names[0] not in by:
        return None
    return LinkInfo(0, str(by[names[0]]), int(by.get(names[1]) or 0), str(by.get(names[2]) or ""),
                    int(by.get(names[3]) or 0), str(by.get(names[4]) or ""))


def _record_tags(uid: int, info: LinkInfo, packed: bool) -> list[PtoTag]:
    names = (PACKED_PATH, PACKED_SIZE, PACKED_SHA256, PACKED_MTIME, PACKED_URI) if packed else \
        (LINK_PATH, LINK_SIZE, LINK_SHA256, LINK_MTIME, LINK_URI)
    tags = [PtoTag(names[0], TAG_TEXT, info.path, uid), PtoTag(names[1], TAG_UINT, int(info.size), uid),
            PtoTag(names[2], TAG_TEXT, info.sha256, uid)]
    if info.mtime:
        tags.append(PtoTag(names[3], TAG_INT, int(info.mtime), uid))
    if info.uri:
        tags.append(PtoTag(names[4], TAG_TEXT, info.uri, uid))
    return tags


_RECORD_NAMES = {LINK_PATH, LINK_SIZE, LINK_SHA256, LINK_MTIME, LINK_URI,
                 PACKED_PATH, PACKED_SIZE, PACKED_SHA256, PACKED_MTIME, PACKED_URI}


def _rewrite(container, payloads: dict, records: dict) -> None:
    """Copy ``container`` to itself with some payloads and link records replaced.

    ``payloads`` maps a uid to new payload bytes (or a ``(chunks, nbytes)``
    pair, streamed); ``records`` maps a uid to ``(LinkInfo, packed)``. The
    rest -- objects, tags, annotations, cues, title, banner, UUID -- comes
    across unchanged. Written beside the original and moved over it.
    """
    container = Path(container)
    tmp = container.with_name(f".{container.name}.{os.getpid()}.tmp")
    with PtoReader(container) as r:
        objects = r.objects()
        w = PtoWriter(tmp, title=r.title, writing_app=r.writing_app, banner=r.banner or None,
                      max_objects=max(256, 2 * len(objects)))
        w.uuid = r.uuid or None
        try:
            for o in objects:
                new = payloads.get(o.uid)
                if new is None:
                    w.add(o.name, o.kind, r.view[o.offset:o.offset + o.size], uid=o.uid, encoding=o.encoding,
                          media_type=o.media_type, description=o.description, rows=o.rows, raw_size=o.raw_size)
                else:
                    data, nbytes = new if isinstance(new, tuple) else (new, None)
                    w.add(o.name, o.kind, data, uid=o.uid, encoding=o.encoding, nbytes=nbytes,
                          media_type=o.media_type, description=o.description, rows=o.rows, raw_size=o.raw_size)
                cues = r.cues(o.uid)
                if cues:
                    w.set_cues(o.uid, cues)
            for t in r.tags():
                if t.target in records and t.name in _RECORD_NAMES:
                    continue
                w.add_tag(t)
            for uid, (info, packed) in records.items():
                for t in _record_tags(uid, info, packed):
                    w.add_tag(t)
            for note in r.annotations():
                w.add_annotation(note)
        except Exception:
            w.close()
            tmp.unlink(missing_ok=True)
            raise
        w.close()
    os.replace(tmp, container)


def _uid_of(reader: "PtoReader", obj) -> int:
    return reader._resolve(obj).uid


def relink(container, obj, path, force: bool = False) -> LinkInfo:
    """Point a link at a new target -- a moved or renamed original, or a URI
    (fetched through its scheme's resolver). The target must have the recorded
    size and SHA-256 unless ``force``, which records the new one's instead.
    A file that replaces a URI target keeps the URI as its fallback. Returns
    the new record."""
    with PtoReader(container) as r:
        uid = _uid_of(r, obj)
        old = r.link(uid)
        base = r._base_dir()
    to_uri = is_link_uri(str(path))
    if to_uri:
        local, why = _fetch_uri(old, str(path))
        if local is None:
            raise LinkError(why)
        target = Path(local)
    else:
        target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"{target} is not a file")
    size = target.stat().st_size
    sha = sha256_file(target)
    if (size != old.size or sha != old.sha256) and not force:
        raise LinkError(f"{path} is not the linked file ({size} bytes, {old.size} linked)"
                        if size != old.size else f"{path} is not the linked file (a different SHA-256)")
    if to_uri:
        info = LinkInfo(uid, str(path), size, sha)
    else:
        info = LinkInfo(uid, _recorded_path(target, base), size, sha, int(target.stat().st_mtime),
                        old.path if is_link_uri(old.path) else old.uri)
    _rewrite(container, {}, {uid: (info, False)})
    return info


def _chunks(path, block: int = 1 << 20):
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            yield chunk


def pack(container, obj=None) -> list[int]:
    """Replace links by their targets' bytes (one link, or every one). Each
    target must resolve and match its recorded SHA-256; the uid stays and the
    record moves to ``pto.packed.*``. Returns the uids packed."""
    with PtoReader(container) as r:
        uids = [_uid_of(r, obj)] if obj is not None else [o.uid for o in r.objects() if r.is_link(o)]
        jobs = {}
        for uid in uids:
            info = r.link(uid)
            path = r.resolve_link(uid)
            if info.sha256 and sha256_file(path) != info.sha256:
                raise LinkError(f"linked file changed: {path} has a different SHA-256 than was linked")
            info.uid = uid
            jobs[uid] = (info, path)
    payloads = {uid: (_chunks(path), info.size) for uid, (info, path) in jobs.items()}
    _rewrite(container, payloads, {uid: (info, True) for uid, (info, _) in jobs.items()})
    return list(jobs)


def unpack(container, obj, to=None) -> str:
    """Write a packed object's bytes back out and make it a link again.
    ``to`` defaults to the recorded path; an existing file there must be the
    same bytes and is kept. Returns the path written (or kept)."""
    with PtoReader(container) as r:
        uid = _uid_of(r, obj)
        info = _read_record(r.tags_for(uid), packed=True)
        if info is None:
            raise KeyError(f"object {uid} is not a packed link")
        base = r._base_dir()
        if not to and is_link_uri(info.path):
            raise LinkError(f"object {uid} was packed from {info.path}; unpack it to an explicit destination")
        recorded = Path(info.path)
        dest = Path(to) if to else (recorded if recorded.is_absolute() else base / recorded)
        if dest.exists():
            if dest.stat().st_size != info.size or sha256_file(dest) != info.sha256:
                raise LinkError(f"{dest} exists and is not the packed file; unpack elsewhere")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            obj_ = r.object(uid)
            with open(dest, "wb") as out:
                out.write(r.view[obj_.offset:obj_.offset + obj_.size])
    info.uid = uid
    if is_link_uri(info.path):
        info.uri = info.path
    info.path = _recorded_path(dest, base)
    info.mtime = int(dest.stat().st_mtime)
    _rewrite(container, {uid: b""}, {uid: (info, False)})
    return str(dest)


def is_pto_file(path) -> bool:
    """Whether the file is a PTO container. Quiet on any input."""
    try:
        with open(path, "rb") as f:
            head = f.read(min(STUB_SCAN_BYTES, os.path.getsize(path)))
    except OSError:
        return False
    magic = id_bytes(ID_EBML_HEADER)
    at = head.find(magic)
    while at >= 0:
        try:
            _, size, data_at = _read_element(head, at)
            for cid, csize, cdata, _ in _children(head, data_at, data_at + size):
                if cid == ID_DOCTYPE:
                    return _text(head, cdata, csize) == DOCTYPE
        except (ValueError, IndexError):
            pass
        at = head.find(magic, at + 1)
    return False


__all__ = [
    "ALIGNMENT", "DEFAULT_BANNER", "DOCTYPE", "DOCTYPE_READ_VERSION", "DOCTYPE_VERSION",
    "Element", "Encoding", "PtoAnnotation", "PtoCue", "PtoObject", "PtoReader", "PtoTag", "PtoWriter",
    "RangeView", "TAG_BYTES", "TAG_DATE", "TAG_EMPTY", "TAG_FLOAT", "TAG_FLOATS", "TAG_INT", "TAG_INTS",
    "TAG_TEXT", "TAG_UID", "TAG_UIDS", "TAG_UINT", "codecs", "compress_bytes", "crc32_ebml",
    "decompress_bytes", "has_codec", "id_bytes", "is_pto_file", "open_address", "read_id", "read_size",
    "register_codec", "resolve_member", "split_address",
    "LINK_HASH_CHANGED", "LINK_MISSING", "LINK_OK", "LINK_SIZE_CHANGED", "LinkCandidate", "LinkCheck",
    "LinkError", "LinkInfo", "pack", "relink", "sha256_file", "unpack",
    "is_link_uri", "link_uri_scheme", "register_link_resolver", "unregister_link_resolver",
    "link_resolver_schemes",
    "size_bytes", "split_encoding", "unregister_codec", "void_bytes", "__version__",
]
