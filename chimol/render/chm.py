"""The `.chm.pto` chunked hierarchical container: build, index, residency.

Why this exists
---------------
Snapshot v3 made a gigastructure *open* fast (mmap + a per-object bounds
table). The container this module implements makes one *navigate* fast at
1000x-100000x that size, where the structure no longer fits in memory and the
disk is the only thing that holds it all:

* **Chunks**: the atoms are Morton-ordered and cut into runs of <= 64k, each
  attached as raw **16-byte GPU rows** -- the exact bytes
  `chunk_impostor.wgsl` consumes. Residency is bytes -> GPU: mmap slice on the
  desktop, Range fetch on the page. No numpy on that path.
* **Index**: the `chm.index` object is the only eager read -- one row per chunk
  with bounds, level, parent, per-chunk quantisation scalars (float64 anchor,
  pos scale, radius range). Culling, LOD selection and residency are answered
  from it without reading any geometry.
* **Levels**: each parent level decimates its children 8:1 into the *same*
  16-byte row, so a parent "atom" is a bead standing for its children (the
  PetWorld pet-atom idea, recursively). Distant chunks draw from a coarse
  level; the row layout never changes (PRD-103 Task 5's polymorphic rule).

The envelope is **PTO** (``render/pto.py``): one EBML file, `DocType "pto"`,
payloads 8-byte aligned so the mapping slices without copying, one URL for the
browser's `Range` fetches. Structures are the `.chm` profile of that one
grammar (`<name>.chm.pto`); photons are `.mmfbd.pto`. chimol invents no element
IDs -- a content pattern is a `PtoKind` string:

===================  ===============  =========  ==================================
object name          kind             encoding   payload
===================  ===============  =========  ==================================
``chm.meta``         ``chm.meta``     ``json``   version, atom count, world bounds
``chm.index``        ``chm.index``    ``npy``    the chunk table, one row per chunk
``chm.L<l>.<uid>``   ``chm.chunk``    ``row16``  16-byte GPU rows, Morton-ordered
``chm.side.<uid>``   ``chm.sidecar``  ``npy``    identity, mapped only on a pick
===================  ===============  =========  ==================================

"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from .cluster import _MORTON_BITS, _morton_keys
from .pto import PtoObject, PtoReader, PtoWriter

#: Container format version. Bump on any layout change to the chunk row, the
#: index columns, or the meta schema -- readers refuse mismatches rather than
#: mis-render.
#: Bumped to 6 for the 12-byte chunk row (`local_id` and `occlusion` dropped;
#: see `CHUNK_ROW`). Bumped to 5 for the instanced coarse levels. A v4 container is not merely
#: larger: its parent levels were fitted per copy and its prototypes stood in
#: the world as ghost copies, which left whole sub-trees hanging off no root at
#: all -- the traversal reached 4,654 atoms of a 99M-atom model. Refusing them
#: is what makes a cached one rebuild instead of drawing almost nothing.
#: Bumped to 7 for **surfel coarse levels**: a parent level's
#: stand-ins are grouped by position *and colour* (k-means seeded from the
#: octree cells), keep their thin axis -- the stored normal -- instead of
#: being inflated into pills, and so draw as surface splats. The row layout
#: is unchanged; what the rows *mean* is not, so a v6 container rebuilds.
CHM_VERSION = 7

#: Older versions a reader still accepts **when the container has no coarse
#: level**: v7 changed only how parent levels are fitted, so a leaves-only v6
#: container (the shipped `npc.smlm.pto`) holds exactly the bytes v7 writes.
CHM_LEAF_COMPATIBLE = (6,)

#: The profile suffix. `.pto` is the container; `.chm` says which profile is
#: inside, the way `.mmfbd.pto` does for photon streams.
CHM_SUFFIX = ".chm.pto"

#: The SMLM profile: the same grammar with **Gaussian leaves** -- one
#: anisotropic Gaussian per localization, its sigma the localization
#: precision, its opacity the photon-informed brightness. Rendered additively
#: (`chunk_splat.wgsl`'s data mode), which is the reference renderer's
#: (picasso) semantics for a localization cloud.
SMLM_SUFFIX = ".smlm.pto"

#: Atoms per L0 chunk -- **the cull granularity**, and that is what sets it.
#:
#: A chunk is the smallest thing the frustum test can drop, so a camera close
#: to the structure draws whole chunks of which a few atoms are in frame. At
#: 65,536 (where this started, chosen for page-friendly 1 MB payloads) an
#: atomic-scale view drew 327,680 atoms to show perhaps a hundred; at 8,192 the
#: same tour stage draws 57,344, and the measured difference is **30 fps to 61,
#: with the worst frame falling from 122 ms to 49**. The extra index rows are
#: nothing next to that: 3,859 chunks instead of 485 for 27.6M atoms.
#:
#: Still bounded above by the row's `uint16` local id (65,535).
CHUNK_ATOMS = 8_192

#: The **12-byte** chunk row, as a numpy dtype the *builder* packs through.
#: The file holds exactly these bytes; the shader reads them as attributes.
#:
#: It was 16, and a quarter of that was provably dead. Measured over four
#: containers, coarse-grained and all-atom:
#:
#: * ``local_id`` was ``np.arange(n)`` -- **by construction**, at the one line
#:   that wrote it. 16 bits per atom to store the row's own index, which
#:   `@builtin(instance_index)` already is (and which includes `firstInstance`,
#:   so it stays chunk-local under sub-chunk draws).
#: * ``occlusion`` had **zero entropy** in every one: `_pack_rows` defaults it
#:   to 1.0 and no shipped path passes anything else, so it was 16 bits of the
#:   constant 32767. Baked ambient occlusion is still a thing worth having --
#:   as an optional sidecar, not as a field every atom pays for.
#:
#: The radius takes over ``dpos.w``, which occlusion had. That keeps both
#: attributes standard WebGPU vertex formats (`sint16x4`, `unorm8x4`) and the
#: stride a multiple of four -- there is no `sint16x3`, so a bare xyz would
#: have had to be padded straight back to eight bytes.
CHUNK_ROW = np.dtype([
    ("dpos", "<i2", (4,)),   # xyz delta, w = radius across [r_min, r_max]
    ("rgba", "<u1", (4,)),   # unorm8x4
])
assert CHUNK_ROW.itemsize == 12

#: One index row: everything the frame loop asks of a chunk it has not read.
#: ``offset``/``nbytes`` address the payload absolutely in the file, so
#: residency is a slice of the mapping (or two numbers in a `Range` header).
def _map_index(payload) -> np.ndarray:
    """The index table as a zero-copy view of the mapped file.

    Why not `np.load`
    -----------------
    ``np.load(io.BytesIO(bytes(payload)))`` makes **two** full copies of the
    index -- one for `bytes`, one for the array it parses into -- and leaves
    the result resident for the life of the view. At 191 bytes a chunk that is
    0.7 MB on the shipped container and **737 MB** on one a thousand times
    larger, paid before a single frame is drawn, on a machine that may not
    have it to spare.

    A `.npy` payload is a short header followed by the raw array, and the
    payload is already a slice of the mmap. So parse the header (a couple of
    hundred bytes) and point numpy at the rest: the table then costs *address
    space* rather than memory, the traversal faults in only the pages it
    walks, and the operating system can evict the rest under pressure.

    Falls back to the copying path if the payload is not a plain array -- an
    unreadable header is a reason to be slower, not to fail.
    """
    try:
        head = io.BytesIO(bytes(payload[:512]))
        version = np.lib.format.read_magic(head)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(head)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(head)
        else:                                   # pragma: no cover - future .npy
            raise ValueError(f"unsupported .npy version {version}")
        if fortran or dtype.hasobject or len(shape) != 1:
            raise ValueError("index is not a plain 1-D array")
        start = head.tell()
        # `payload` is a slice of the mapping when the file is local and plain
        # `bytes` when it arrived over a range fetch. Both are buffers, so both
        # take `frombuffer`; only the first is zero-copy, and only the first
        # can be.
        table = np.frombuffer(payload, dtype=dtype, count=int(shape[0]), offset=start)
    except Exception:  # noqa: BLE001 - any header we cannot read, we copy
        return np.load(io.BytesIO(bytes(payload)), allow_pickle=False)
    return table


INDEX_ROW = np.dtype([
    ("id", "<i4"),
    ("level", "<i1"),
    ("first", "<i8"),        # index of the chunk's first atom in Morton order
    ("count", "<i4"),
    ("bounds", "<f8", (6,)),  # lo xyz, hi xyz -- radius-inflated
    ("center", "<f8", (3,)),
    ("radius", "<f8"),
    ("uid", "<u8"),          # the PTO object's FileUID
    ("offset", "<i8"),       # payload, absolute in the file
    ("nbytes", "<i8"),
    ("parent", "<i4"),       # -1 at the root level
    ("avg_rgba", "<f4", (4,)),
    ("anchor", "<f8", (3,)),  # float64: Phase A subtracts the camera in double
    ("pos_scale", "<f8"),     # delta -> world: anchor + f64(dpos) * pos_scale
    ("r_min", "<f4"),
    ("r_max", "<f4"),
    ("bead", "<f4"),         # median row radius (sigma_max for a Gaussian level):
                             #   the level ladder's error term
    ("kind", "<u1"),         # 0 = atom rows (16 B), 1 = Gaussian rows (24 B)
    ("annotated", "<u1"),     # an overlay names rows in this chunk
    ("sidecar", "<i4"),       # object uid of the identity sidecar, -1 if none
    # **The placement's rotation**, row-major 3x3, applied to the decoded delta
    # before the anchor: `world = anchor + rot * (dpos * pos_scale)`.
    #
    # This is what lets several index rows share **one** payload. A PetWorld
    # all-atom model is 3.68M unique atoms repeated 516,962 times; writing the
    # repeats out is 43 GB against a 128 MB source, so the container could not
    # hold at cell scale what the source format holds comfortably. With a
    # rotation on the row, a placement costs an index row (227 B) instead of
    # its atoms -- ~180 MB for the same model, near the source's own size.
    #
    # Identity for a chunk that is not a placement of anything, which is every
    # chunk a non-instanced build writes.
    ("rot", "<f4", (9,)),
])

#: The parent-level row: a **Gaussian**, not a sphere. 24 bytes.
#:
#: A group of eight Morton-adjacent atoms is rarely a ball -- measured on the
#: demo structure, its principal axes differ by 5.2x at the median and 12.7x at
#: p90, and 3% of groups are Morton *jumps* whose covering sphere reached 412 A
#: among 1.6 A atoms. A sphere standing in for that shape has to swallow it
#: whole (over-covering by 21x the volume at p99, which is what the bead-radius
#: cap was patching); an ellipsoid is the shape, and its covariance is what the
#: group already is.
#:
#: The other half of the reason is filtering. A hard sphere below a pixel
#: aliases, and a structure of them crawls when the camera moves. A Gaussian is
#: a reconstruction filter: low-passed by the atoms' own size at build time and
#: by half a pixel at draw time, a coarse level stops shimmering.
CHUNK_GAUSS_ROW = np.dtype([
    ("dpos", "<i2", (4,)),   # xyz delta, w = occlusion (x 32767) -- as the atoms
    ("rgba", "<u1", (4,)),   # unorm8x4
    ("scale", "<u2", (4,)),  # sigma xyz in the chunk's [s_min, s_max], w = opacity
    ("rot", "i1", (4,)),     # orientation quaternion xyzw, snorm8
])
assert CHUNK_GAUSS_ROW.itemsize == 24

#: Children per parent chunk (the 8:1 decimation factor).
PARENT_FANOUT = 8


#: Object names and kinds. Names are what a reader asks for; kinds are what the
#: envelope says a payload *is*, and are the extension point PTO already has.
NAME_META = "chm.meta"
NAME_INDEX = "chm.index"
KIND_META = "chm.meta"
KIND_INDEX = "chm.index"
KIND_CHUNK = "chm.chunk"
KIND_GAUSS = "chm.gauss"
KIND_SIDECAR = "chm.sidecar"
#: The 16-byte row, named so a reader refuses a payload it cannot decode.
#: **Per-chunk** codecs. The suffix goes on the payload's `encoding`, so a
#: compressed container is the same grammar with a different word in one field
#: -- readers that do not know a codec refuse that payload rather than
#: mis-render it, and a container can mix them.
#:
#: Compression is applied *per chunk*, never across the file. That is the whole
#: constraint: a chunk is what a `Range` request asks for and what residency
#: decides to keep, so it has to decompress on its own. A solid stream would
#: compress better and be useless -- pulling one chunk would mean pulling every
#: chunk before it.
#:
#: Which codec, measured on real level-0 chunks of the mushroom container
#: (field-major, positions delta-coded along the Morton walk):
#:
#: =========  =====  ==========  ==========
#: codec      ratio  enc MB/s    dec MB/s
#: =========  =====  ==========  ==========
#: none       1.00   --          --
#: lz4        1.82   37          2994
#: zstd (3)   2.07   253         872
#: zstd (19)  2.20   7           840
#: brotli     2.80   1           166
#: =========  =====  ==========  ==========
#:
#: So: **brotli for a container that ships over a link**, where the ratio is
#: the whole cost and 166 MB/s is still a hundred times the wire; **zstd for
#: one that is read off a disk**, where decode is on the residency path. The
#: build pays for the choice once.
CODEC_NONE = ""
CODEC_LZ4 = "lz4"
CODEC_ZSTD = "zstd"
CODEC_BROTLI = "brotli"
CODECS = (CODEC_NONE, CODEC_LZ4, CODEC_ZSTD, CODEC_BROTLI,
          "lz4+delta", "zstd+delta", "brotli+delta")

#: The ``+delta`` variants store rows **field-major with positions
#: delta-coded** along the Morton walk; the plain ones store the rows as the
#: GPU wants them. The transform buys ratio and costs decode, so it is part of
#: the same decision the codec is -- see :func:`codec_for`.
CODEC_LZ4_DELTA = "lz4+delta"
CODEC_ZSTD_DELTA = "zstd+delta"
CODEC_BROTLI_DELTA = "brotli+delta"

#: ``codec -> (ratio, rows MB/s decoded, MB/s encoded)``, measured on real
#: level-0 chunks of the mushroom container.
#:
#: **The decode rate is end to end** -- decompress *and* rebuild the interleaved
#: rows the GPU consumes -- because that is what residency actually delivers,
#: and it is not the codec's own number: lz4 decompresses at 3,084 MB/s and
#: hands back 805 once the field-major planes are woven back together. Quoting
#: the codec alone made the fastest option look 4x better than it is.
#:
#: **The encode rate is here because somebody waits for it.** A container is
#: built once and read for as long as it exists, which is the argument for
#: spending build time -- but not without limit: brotli encodes at 0.3 MB/s, so
#: the demo's 90 MB payload takes **283 seconds**, and a first run that sits
#: there for five minutes with nothing on screen is indistinguishable from a
#: hang. It was reported as one.
CODEC_PROFILE = {
    CODEC_NONE: (1.00, float("inf"), float("inf")),
    CODEC_LZ4: (1.44, 2213.0, 432.9),
    CODEC_LZ4_DELTA: (1.50, 805.0, 848.6),
    CODEC_ZSTD: (1.82, 917.0, 175.0),
    CODEC_ZSTD_DELTA: (2.06, 506.0, 231.2),
    CODEC_BROTLI: (2.39, 193.0, 0.3),
    CODEC_BROTLI_DELTA: (2.80, 142.0, 0.6),
}

#: How long a build may spend compressing before the choice is overruled, when
#: the caller does not say. Twenty seconds is roughly "a progress bar", not "is
#: it broken".
BUILD_SECONDS = 20.0


def _split_codec(codec: str) -> tuple[str, bool]:
    """``"zstd+delta"`` -> ``("zstd", True)``."""
    base, _, suffix = str(codec).partition("+")
    return base, suffix == "delta"


#: Codecs a *reader* is guaranteed to have, and therefore the only ones a
#: container may be written with by default. A container is a file other
#: machines open: choosing a codec because it happened to be installed on the
#: machine that wrote it makes the file unreadable elsewhere, which is exactly
#: what happened -- built with lz4 here, opened in an environment without it,
#: and every chunk of every frame raised inside the draw.
#:
#: They are declared dependencies in `pyproject.toml`. Anything outside this
#: set has to be asked for by name, by someone who knows where the file is
#: going.
CODEC_PORTABLE = (CODEC_NONE, CODEC_LZ4, CODEC_ZSTD, CODEC_BROTLI,
                  "lz4+delta", "zstd+delta", "brotli+delta")


def codec_for(bandwidth_mbps: float, *, payload_mb: float | None = None,
              build_seconds: float | None = None,
              uncompressed: bool = False) -> str:
    """The codec that delivers the most decoded rows per second at this source.

    Rows arrive at ``min(bandwidth * ratio, decode)``, so the right codec is a
    property of **where the bytes come from**, not of whether it is a disk:

    ====================  ====  ====  =====  =====  ======  ======
    source                lz4   lz4d  zstd   zstdd  brotli  brotlid
    ====================  ====  ====  =====  =====  ======  ======
    internal SSD, 3011    2213  805   917    506    193     142
    SD card, 50           72    75    91     103    119     140
    10 Mbit wire, 1.25    1.8   1.9   2.3    2.6    3.0     3.5
    ====================  ====  ====  =====  =====  ======  ======

    The **layout** falls out of the same arithmetic. Storing rows field-major
    with delta-coded positions buys ratio (1.44 -> 1.50 for lz4, 2.39 -> 2.80
    for brotli) and costs decode, because the planes have to be woven back into
    the interleaved rows the GPU reads. On a fast source that trade is a loss --
    lz4 delivers 2,213 MB/s interleaved and 805 transformed -- and on a slow one
    it is a win, since 142 MB/s is still a hundred times the wire.

    So: **lz4 interleaved for an NVMe**, where the decode is the only limit
    left; **brotli field-major for anything slow**, where the ratio is the whole
    cost. And a slow local device is a slow *link*: the SD card this was
    measured on reads at 50 MB/s and wants brotli -- not the answer anyone
    expects from a codec that writes at 1 MB/s, which is why this is a function
    rather than a rule of thumb.
    """
    # **No codec is not a candidate.** Uncompressed rows are mapped rather than
    # read, so their "rate" is the device's own -- 3,011 MB/s here, ahead of
    # lz4's 2,213 -- and a selector maximising throughput alone would always
    # choose the largest possible file. Space is the binding constraint (it is
    # why these caches are on an SD card at all), and the throughput given up
    # is smaller than the space bought: 1.36x against 1.44x. Pass
    # ``uncompressed=True`` to include it.
    budget = BUILD_SECONDS if build_seconds is None else float(build_seconds)
    best, best_rate = CODEC_NONE, 0.0
    for codec, (ratio, decode, encode) in CODEC_PROFILE.items():
        if not codec and not uncompressed:
            continue
        if codec and not _codec_available(codec):
            continue
        if payload_mb is not None and float(payload_mb) / encode > budget:
            continue                     # nobody waits five minutes for 1.2x
        rate = min(float(bandwidth_mbps) * ratio, decode)
        if rate > best_rate:
            best, best_rate = codec, rate
    return best


def _codec_available(codec: str) -> bool:
    import importlib.util  # noqa: PLC0415

    module = {CODEC_LZ4: "lz4", CODEC_ZSTD: "zstandard",
              CODEC_BROTLI: "brotli"}.get(_split_codec(codec)[0])
    return module is None or importlib.util.find_spec(module) is not None


def _no_cache(fd: int) -> None:
    """Ask the OS to keep this descriptor's pages out of the buffer cache."""
    try:
        import fcntl  # noqa: PLC0415

        fcntl.fcntl(fd, 48, 1)              # F_NOCACHE (macOS)
    except Exception:                       # pragma: no cover - platform
        pass


def probe_read_mbps(near, sample_bytes: int = 8 << 20) -> Optional[float]:
    """Sequential read speed of the device holding ``near``, cache bypassed.

    A container is built once and read for as long as it exists, and the device
    it lands on decides its codec by a factor of four. Worth 8 MB and a fraction
    of a second at build time to ask rather than assume -- especially when
    "local disk" spans a 3,011 MB/s NVMe and a 50 MB/s SD card, as it does here.

    Returns ``None`` if it cannot measure -- **not** a fast number. Failing
    open to "assume an NVMe" picks lz4, which is the worst of the three on the
    slow device a probe is most likely to fail on.
    """
    import os  # noqa: PLC0415
    import time  # noqa: PLC0415

    probe = Path(near).parent / f".chm-probe-{os.getpid()}"
    try:
        probe.parent.mkdir(parents=True, exist_ok=True)
        # Random bytes, and **the cache bypassed on the way in as well**. A
        # first attempt wrote the probe normally and set `F_NOCACHE` only for
        # the read; the pages were already in the cache from the write, so it
        # measured RAM and reported 4,414 MB/s for a card that does 50.
        block = os.urandom(1 << 20)
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            _no_cache(fd)
            for _ in range(max(sample_bytes >> 20, 1)):
                os.write(fd, block)
            os.fsync(fd)
        finally:
            os.close(fd)
        fd = os.open(probe, os.O_RDONLY)
        try:
            _no_cache(fd)
            start, read = time.perf_counter(), 0
            while True:
                piece = os.read(fd, 1 << 22)
                if not piece:
                    break
                read += len(piece)
            elapsed = time.perf_counter() - start
        finally:
            os.close(fd)
        return read / 1e6 / elapsed if elapsed > 0 else None
    except Exception:                       # pragma: no cover - unwritable dir
        return None
    finally:
        try:
            probe.unlink(missing_ok=True)
        except Exception:                   # pragma: no cover
            pass


def default_codec(near=None, payload_mb: float | None = None,
                  build_seconds: float | None = None) -> str:
    """The codec to build with, chosen from the device the container lands on.

    Measures it rather than assuming (:func:`probe_read_mbps`) and asks
    :func:`codec_for` -- "local disk" is not one thing, and the two on this
    machine are 60x apart.
    """
    measured = None if near is None else probe_read_mbps(near)
    if measured is None:
        # Unmeasured: zstd, the one that is never far wrong. It is within 1.2x
        # of brotli on a slow source and gives up 4x to lz4 only on an NVMe,
        # where everything is fast anyway.
        return CODEC_ZSTD if _codec_available(CODEC_ZSTD) else CODEC_NONE
    return codec_for(measured, payload_mb=payload_mb,
                     build_seconds=build_seconds)


def _shuffle(rows: np.ndarray, dtype: np.dtype) -> bytes:
    """Rows -> field-major planes, with positions delta-coded.

    Worth its own step: the codecs see 1.64x on the interleaved rows and 1.82x
    to 2.80x on this, because a 16-byte row interleaves four fields whose bytes
    have nothing to do with each other, while a column of one field is a column
    of nearly the same number. The positions are the biggest field and the most
    predictable -- consecutive rows are Morton neighbours -- so they are stored
    as differences.
    """
    out = []
    for name in dtype.names:
        column = np.ascontiguousarray(rows[name])
        if name == "dpos":
            wide = column.astype(np.int32)
            column = np.diff(wide, axis=0,
                             prepend=np.zeros((1,) + wide.shape[1:], np.int32)
                             ).astype(np.int16)
        out.append(column.tobytes())
    return b"".join(out)


def _unshuffle(data, dtype: np.dtype) -> np.ndarray:
    """The inverse of :func:`_shuffle`, in **one** pass over the bytes.

    This is on the residency path and it was the whole cost of it: the first
    version sliced each plane with `.tobytes()`, ran the delta through an
    `int32` `cumsum` into a temporary, and handed back another `.tobytes()` --
    three full copies and a widening, which put decoded rows at **433 MB/s**
    where lz4 alone decompresses at 3,491. Each plane is read in place with
    `frombuffer(offset=)` and written straight into the destination field, and
    the running sum accumulates in `int16` so it neither widens nor allocates.
    """
    count = len(data) // dtype.itemsize
    rows = np.empty(count, dtype=dtype)
    cursor = 0
    for name in dtype.names:
        field_dtype = dtype.fields[name][0]
        base, shape = field_dtype.base, field_dtype.shape
        span = int(np.prod(shape)) if shape else 1
        plane = np.frombuffer(data, dtype=base, count=count * span, offset=cursor)
        if shape:
            plane = plane.reshape((count,) + shape)
        if name == "dpos":
            # `cumsum` with `out=` on the destination field: the prefix sum
            # lands where it belongs, in the row's own dtype, with nothing in
            # between. Wrapping is exact -- the encoder differenced the same
            # width -- so the int16 arithmetic is not an approximation.
            np.cumsum(plane, axis=0, dtype=base, out=rows[name])
        else:
            rows[name] = plane
        cursor += plane.nbytes
    return rows


def _pack_payload(rows: np.ndarray, dtype: np.dtype, codec: str) -> bytes:
    """The bytes a chunk object holds, under ``codec``."""
    if not codec:
        return rows.tobytes()
    codec, delta = _split_codec(codec)
    raw = _shuffle(rows, dtype) if delta else rows.tobytes()
    if codec == CODEC_LZ4:
        import lz4.block  # noqa: PLC0415

        # `mode="fast"` rather than high-compression: lz4 is chosen when the
        # decode is the only limit left, and hc9 buys 1.81x at 2,560 MB/s where
        # fast gives 1.53x at 3,491 -- which is the faster of the two on any
        # source above 1.4 GB/s, and the only ones lz4 is chosen for are above
        # 561. It also encodes at 718 MB/s instead of 40, so builds stay quick.
        return lz4.block.compress(raw, mode="fast")
    if codec == CODEC_ZSTD:
        import zstandard
        return zstandard.ZstdCompressor(level=3).compress(raw)
    if codec == CODEC_BROTLI:
        import brotli
        return brotli.compress(raw, quality=11)
    raise ValueError(f"unknown chunk codec {codec!r}")


def _unpack_payload(data, dtype: np.dtype, codec: str):
    """Chunk bytes back to rows. Zero-copy and untouched when uncompressed."""
    if not codec:
        return data
    codec, delta = _split_codec(codec)
    if codec == CODEC_LZ4:
        import lz4.block  # noqa: PLC0415

        raw = lz4.block.decompress(bytes(data))
    elif codec == CODEC_ZSTD:
        import zstandard
        raw = zstandard.ZstdDecompressor().decompress(
            bytes(data), max_output_size=1 << 28)
    elif codec == CODEC_BROTLI:
        import brotli
        raw = brotli.decompress(bytes(data))
    else:
        raise ValueError(f"unknown chunk codec {codec!r}")
    if not delta:
        # Already the interleaved rows the GPU reads -- no transform at all,
        # which is the whole reason a fast source picks this layout.
        return memoryview(raw)
    # `.cast("B")` rather than `.tobytes()`: the caller wants bytes to hand the
    # GPU, and the array already is those bytes.
    return memoryview(_unshuffle(raw, dtype)).cast("B")


def _encoding(base: str, codec: str) -> str:
    """``"row16"`` or ``"row16+zstd"`` -- the payload says how to read it."""
    return f"{base}+{codec}" if codec else base


ENCODING_ROW = "row16"
#: The 24-byte Gaussian row of a parent level.
ENCODING_GAUSS = "gauss24"

#: What a chunk's rows are, in the index's ``kind`` column.
ROW_ATOMS, ROW_GAUSS = 0, 1


def container_path(destination) -> Path:
    """``destination`` with a profile suffix, if it has none at all.

    A name that already ends in any ``.pto`` is taken as it stands: the
    profile (``.chm``, ``.smlm``) is the caller's choice, and appending a
    second suffix to ``demo.smlm.pto`` produced
    ``demo.smlm.pto.chm.pto`` -- a file that opened as nothing.
    """
    path = Path(destination)
    if path.name.endswith(CHM_SUFFIX) or path.name.endswith(SMLM_SUFFIX) \
            or path.name.endswith(".pto"):
        return path
    return path.with_name(path.name + CHM_SUFFIX)


def _npy_bytes(array: np.ndarray) -> bytes:
    """A `.npy` payload: self-describing, and `np.load` reads it back."""
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.ascontiguousarray(array), allow_pickle=False)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #
def _apply_placement(record, xyz: np.ndarray, cov: np.ndarray):
    """Carry decoded positions and covariances through the record's rotation.

    The decode is ``anchor + rot * (dpos * pos_scale)``, and `record.anchor` is
    already the placed anchor -- so only the delta rotates. A sphere's
    covariance is isotropic and unchanged by a rotation, but a Gaussian's is
    not, so both take ``R C R^T`` rather than the sphere case being special.
    """
    rot = np.asarray(getattr(record, "rot", np.eye(3)), dtype=np.float64).reshape(3, 3)
    if np.allclose(rot, np.eye(3)):
        return xyz, cov
    local = xyz - np.asarray(record.anchor, dtype=np.float64)
    placed = local @ rot.T + np.asarray(record.anchor, dtype=np.float64)
    return placed, np.einsum("ij,gjk,lk->gil", rot, cov, rot)


def _decode_chunk(writer, record: "_ChunkRecord",
                  codec: str = CODEC_NONE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one written chunk back as ``(centres, covariances, rgba)``.

    Both row kinds answer in the same currency -- a position and a 3x3 -- so a
    level can be fitted from the level below without caring whether that one
    holds atoms (a sphere, ``r^2 I``) or Gaussians.

    The record's **placement rotation** is applied here, not just at draw time.
    An instanced container has many records sharing one payload at different
    orientations, and a parent fitted from the unrotated rows would stand for
    geometry that is not where it says it is -- every copy's stand-in would sit
    at the prototype's orientation. Covariances rotate as `R C R^T`.
    """
    payload = writer.read(PtoObject(uid=record.uid, name="", kind="", encoding="",
                                    offset=record.offset, size=record.nbytes))
    payload = _unpack_payload(
        payload, CHUNK_GAUSS_ROW if record.kind == ROW_GAUSS else CHUNK_ROW, codec)
    if record.kind == ROW_GAUSS:
        rows = np.frombuffer(payload, dtype=CHUNK_GAUSS_ROW)
        xyz = record.anchor + rows["dpos"][:, :3].astype(np.float64) * record.pos_scale
        span = record.r_max - record.r_min
        sigma = record.r_min + rows["scale"][:, :3].astype(np.float64) / 65535.0 * span
        quat = rows["rot"].astype(np.float64) / 127.0
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
        basis = _rotations(quat)
        cov = np.einsum("gij,gj,gkj->gik", basis, sigma ** 2, basis)
        xyz, cov = _apply_placement(record, xyz, cov)
        # The ink this row puts down: its peak opacity times its area. That is
        # what the level above has to reproduce (see `_fit_cells`).
        alpha = rows["scale"][:, 3].astype(np.float64) / 65535.0
        footprint = alpha * 2.0 * sigma[:, 1] * sigma[:, 2]
        return xyz, cov, rows["rgba"].astype(np.float64) / 255.0, footprint

    rows = np.frombuffer(payload, dtype=CHUNK_ROW)
    xyz = record.anchor + rows["dpos"][:, :3].astype(np.float64) * record.pos_scale
    span = record.r_max - record.r_min
    radii = record.r_min + rows["dpos"][:, 3].astype(np.float64) / 32767.0 * span
    cov = (radii ** 2)[:, None, None] * np.eye(3)
    xyz, cov = _apply_placement(record, xyz, cov)
    return xyz, cov, rows["rgba"].astype(np.float64) / 255.0, radii ** 2


def _rotations(quat: np.ndarray) -> np.ndarray:
    """``(g, 3, 3)`` rotation matrices from ``(g, 4)`` xyzw quaternions."""
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)


def _cell_size(bounds, shift: int) -> float:
    """The edge length of an octree cell at ``shift``, in world units."""
    lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    span = float(np.max(hi - lo))
    levels = int(shift) // 3
    return span / float(1 << max(_MORTON_BITS - levels, 0))


def _octree_shift(points: np.ndarray, target: int, bounds) -> int:
    """The octree level whose cells hold about ``target`` of ``points``.

    Chosen **once per hierarchy level, for the whole container**, and stepped by
    three bits (one octree level) for each level above. Choosing it per chunk
    instead -- from whatever that chunk's own density happened to be -- gives
    neighbouring chunks cells of different sizes, and a coarse level then draws
    as rectangular blocks of coarse blobs against finer ones. That is what the
    grey patches lying over the structure were.
    """
    keys = _morton_keys(points, bounds)
    keys.sort()
    total = keys.shape[0]
    best_shift, best_score = 0, None
    for candidate in range(0, 64, 3):
        cells = keys >> np.uint64(candidate)
        count = int(np.count_nonzero(cells[1:] != cells[:-1])) + 1
        occupancy = total / max(count, 1)
        score = abs(np.log(occupancy / max(target, 1)))
        if best_score is None or score < best_score:
            best_shift, best_score = candidate, score
        if occupancy > target * 4:
            break
    return best_shift


def _level_shift(sample: list, floor: int, budget: int, bounds) -> int:
    """One cell size for a whole level, coarse enough that a chunk fits.

    **Why a level has to be bounded rather than just stepped.** The ladder
    assumes a level above holds an eighth of the one below, because an octree
    cell holds eight of the cells beneath it. That is true of a *solid*. A
    cell-scale model is mostly membrane -- a surface -- and a surface has four
    of its cells in a cell, not eight, so stepping the shift by one octree
    level per hierarchy level decimates 4:1 where the ladder was told 8:1.
    Measured on the mushroom postsynapse: level 3 stood for 9.7M Gaussians and
    level 4 for 5.3M, a ratio of **1.8:1**, and those two levels were 361 MB of
    a 538 MB container -- the coarsest data, which almost nothing ever looks
    at closely, taking two thirds of the file.

    So the shift is *raised* until a chunk's cell count fits ``budget``. That
    is a deliberate loss, and the right one to take: it is spent at the top of
    the tree, on the stand-ins for whole regions, and it buys a level that is
    genuinely a level smaller. Detail is never affected -- level 0 holds the
    atoms exactly as it always did.

    **The smallest cell that meets the target, not the first one that does.**
    The search used to start at a base shift chosen once for the whole
    container and only ever climb, so a base that was already too coarse was
    never corrected -- and it was: the demo's ladder came out at **35:1 per
    level**, with beads jumping from 7.00 A to 64.11 A in a single step. There
    is nothing to draw in between, so a camera at medium range cannot use the
    coarse level anywhere it would show, refuses it, and draws six million atoms
    instead. Popping, "some parts too fine and some too coarse", and a slow
    middle distance are all that one gap.

    Searching upward from the level below's cell size instead gives ~8:1 and
    therefore *more* levels -- which is the point: the levels are what a camera
    has to choose between.

    Chosen from a sample and applied to the whole level, never per chunk: cells
    of different sizes in neighbouring chunks is what tiled the coarse levels
    with rectangular patches (see `_octree_shift`).
    """
    # **The Morton keys do not depend on the shift.** Only `>> shift` does, so
    # they are computed once per sample and the candidates are counted against
    # them -- the search used to re-key and re-sort every sample at every
    # candidate, up to twenty-one times a level, and that alone put a minute
    # onto the demo's first build.
    keyed = [np.sort(_morton_keys(points, bounds)) for points in sample]
    targets = [max(len(points) // PARENT_FANOUT, 1) for points in sample]
    if not keyed:
        return int(floor)
    # **Closest to 8:1, not "at most 8:1".** An octree shift steps by a whole
    # level, so the cell count moves by a factor of eight and the ideal ratio is
    # usually not on the menu: measured on the demo, one shift gave 4.3:1 and
    # the next 34.7:1 with 8:1 between them. Demanding "at most" took the
    # coarse one every time -- which is how the ladder came out at 35:1 a level,
    # 7.00 A beads to 64.11 A in a single step, with nothing for a
    # middle-distance camera to draw. 4.3:1 is three times closer to the target
    # in log terms, and it is the one to take.
    #
    # The only hard limit is the payload: a parent chunk stays within a few
    # times the chunk budget so it is still one `Range` request.
    ceiling = 4 * budget
    best, best_score = None, None
    for shift in range(int(floor), 63, 3):
        worst_ratio, over = 0.0, False
        for keys, target in zip(keyed, targets):
            cells = keys >> np.uint64(shift)
            occupied = int(np.count_nonzero(cells[1:] != cells[:-1])) + 1
            if occupied > ceiling:
                over = True
                break
            worst_ratio = max(worst_ratio, occupied / target)
        if over:
            continue
        score = abs(np.log(max(worst_ratio, 1e-9)))
        if best_score is None or score < best_score:
            best, best_score = shift, score
        if worst_ratio < 1.0 / PARENT_FANOUT:
            break                 # already past the target; coarser is worse
    return int(floor) if best is None else best


def _octree_cells(points: np.ndarray, shift: int,
                  bounds=None) -> tuple[np.ndarray, np.ndarray]:
    """Group ``points`` into octree cells of roughly ``target`` members.

    Returns ``(order, starts)``: a permutation that brings each cell together,
    and where each cell begins in it.

    ``bounds`` is the container's own extent, so every chunk cuts cells from
    the *same* lattice. Left to each group's local extent, the cell size steps
    at every chunk boundary and the coarse levels come out tiled with
    rectangular patches -- which is what they did.

    **Not runs of eight along the curve.** A Morton curve is spatially coherent
    almost everywhere and jumps at every octree boundary, so one run in eight
    or so is not a neighbourhood at all but two distant groups -- and a
    Gaussian fitted to *that* is a needle stretched across the model. Rendered,
    they are the streaks that made a coarse level look like a scratched
    negative. Cells of a common Morton *prefix* are octree cells by
    construction: whatever the curve does between them, everything inside one
    is inside one box.
    """
    keys = _morton_keys(points, bounds)
    order = np.argsort(keys, kind="stable")
    ordered = keys[order] >> np.uint64(shift)
    starts = np.flatnonzero(
        np.concatenate([[True], ordered[1:] != ordered[:-1]])
    ).astype(np.int64)
    return order, starts


#: Colour quantisation of the surfel grouping, in levels per channel. Two
#: atoms whose colours differ by more than a step are never one stand-in.
SURFEL_COLOUR_LEVELS = 16
#: A colour class gets a stand-in of its own in a cell only when it holds at
#: least this share of the cell's members; a smaller one joins the cell's
#: dominant class (and takes its colour -- a stand-in is never a mixture).
SURFEL_SPLIT_SHARE = 0.10
#: ... and at least this many members, so a level still decimates: cells of
#: a few atoms coloured atom by atom (a random-colour test slab, a model
#: coloured by element) would otherwise split into one stand-in per atom --
#: measured, a "level" of 118,979 rows over 120,000 children.
SURFEL_SPLIT_MIN = 3
#: The most rows a parent chunk may hold: the GPU pool addresses a chunk's
#: rows as 1024 clusters of 64 (`chunk_pool.MAX_CHUNK_ROWS`).
MAX_PARENT_ROWS = 1 << 16
#: Lloyd iterations refining the cell seeds (k-means on position).
SURFEL_LLOYD = 2


def _colour_keys(colour: np.ndarray) -> np.ndarray:
    """A small integer per quantised rgb: the class a stand-in may not mix."""
    q = np.clip(np.rint(np.asarray(colour)[:, :3] * (SURFEL_COLOUR_LEVELS - 1)),
                0, SURFEL_COLOUR_LEVELS - 1).astype(np.int64)
    return (q[:, 0] * SURFEL_COLOUR_LEVELS + q[:, 1]) * SURFEL_COLOUR_LEVELS + q[:, 2]


def _nearest_seed(points: np.ndarray, pkey: np.ndarray, seeds: np.ndarray,
                  skey: np.ndarray, cell: float) -> np.ndarray:
    """For each point, the nearest seed **of the same class** within a cell.

    A hash grid of edge ``cell`` over the seeds and the 27 neighbouring cells
    of each point: plain numpy, because the package must not import scipy
    (`tests/test_no_scipy.py`). A point with no seed of its class in reach
    keeps ``-1``.
    """
    inv = 1.0 / max(float(cell), 1e-12)
    sc = np.floor(seeds * inv).astype(np.int64)
    pc = np.floor(points * inv).astype(np.int64)
    lo = np.minimum(sc.min(axis=0), pc.min(axis=0)) - 1
    span = np.maximum(sc.max(axis=0), pc.max(axis=0)) - lo + 2

    def hashed(c):
        c = c - lo
        return (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]

    sh = hashed(sc)
    order = np.argsort(sh, kind="stable")
    sh_sorted = sh[order]
    # A dense table of the cells when the box is small enough -- it always is
    # for one parent's worth of points -- because a `searchsorted` of
    # unsorted queries was 60% of a container build.
    total = int(np.prod(span))
    dense = total <= (8 << 20)
    if dense:
        counts = np.bincount(sh, minlength=total)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    base = hashed(pc)
    best = np.full(points.shape[0], -1, dtype=np.intp)
    best_d = np.full(points.shape[0], np.inf)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                h = base + (dx * span[1] + dy) * span[2] + dz
                if dense:
                    first = starts[h]
                    width = counts[h]
                else:
                    first = np.searchsorted(sh_sorted, h, side="left")
                    width = np.searchsorted(sh_sorted, h, side="right") - first
                live = np.flatnonzero(width > 0)
                j = 0
                while live.size:
                    cand = order[first[live] + j]
                    same = skey[cand] == pkey[live]
                    pts, cnd = live[same], cand[same]
                    delta = points[pts] - seeds[cnd]
                    d = np.einsum("ij,ij->i", delta, delta)
                    better = d < best_d[pts]
                    best[pts[better]] = cnd[better]
                    best_d[pts[better]] = d[better]
                    j += 1
                    live = live[width[live] > j]
    return best


def _surfel_groups(points: np.ndarray, colour: np.ndarray, shift: int,
                   bounds=None, spacing: float = 0.0,
                   iterations: int = SURFEL_LLOYD,
                   split_min: int = SURFEL_SPLIT_MIN) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group ``points`` into stand-ins by position **and colour**.

    Returns ``(order, starts)`` like :func:`_octree_cells`.

    Why not the octree cells alone
    ------------------------------
    The cells are the right *size* -- one level's spacing -- and the wrong
    two other things. They mix colours: a cell holding a protein and the
    membrane under it fitted one stand-in, so the protein came out as a
    grey-or-coloured pill the size of the cell, or vanished into the grey. And
    they are a **lattice**: every stand-in sits on a cube of one grid, so a
    coarse level over a membrane is a regular quilt -- the pattern the owner
    saw and the lattice detector measures.

    So a cell is split by colour class -- a class holding at least
    :data:`SURFEL_SPLIT_SHARE` of it gets a stand-in of its own, a smaller one
    joins the dominant class (a structure coloured atom by atom must still
    decimate) -- and a couple of Lloyd iterations (k-means on position, the
    class a hard constraint) move each seed off the grid onto the centre of
    what it stands for.
    """
    keys = _morton_keys(points, bounds) >> np.uint64(shift)
    ckey = _colour_keys(colour)
    _cells, cell = np.unique(keys, return_inverse=True)
    cell = np.asarray(cell, dtype=np.intp).ravel()
    pair = cell.astype(np.int64) * (SURFEL_COLOUR_LEVELS ** 3) + ckey
    _pairs, cls = np.unique(pair, return_inverse=True)
    cls = np.asarray(cls, dtype=np.intp).ravel()
    cls_count = np.bincount(cls)
    cls_cell = np.zeros(cls_count.shape[0], dtype=np.intp)
    cls_cell[cls] = cell
    cell_count = np.bincount(cell)
    # The dominant class of each cell: the one with the most members.
    rank = np.lexsort((-cls_count, cls_cell))
    dominant = np.full(cell_count.shape[0], -1, dtype=np.intp)
    first_of_cell = np.concatenate([[True], cls_cell[rank][1:] != cls_cell[rank][:-1]])
    dominant[cls_cell[rank][first_of_cell]] = rank[first_of_cell]
    own = ((cls_count >= SURFEL_SPLIT_SHARE * cell_count[cls_cell])
           & (cls_count >= split_min))
    own[dominant] = True              # a cell's main class is always its own
    target = np.where(own, np.arange(cls_count.shape[0]), dominant[cls_cell])
    label = target[cls]
    # A class too small in its cell may still be a protein cut by the cell
    # walls: gathered over the enclosing cell one octree level up, it gets a
    # stand-in of its own when that holds enough of it, and only otherwise
    # joins the dominant class of its own cell.
    minor = ~own[cls]
    if minor.any():
        up = (keys[minor] >> np.uint64(3)).astype(np.int64)
        pair_up = up * (SURFEL_COLOUR_LEVELS ** 3) + ckey[minor]
        _u, joint = np.unique(pair_up, return_inverse=True)
        joint = np.asarray(joint, dtype=np.intp).ravel()
        big = np.bincount(joint)[joint] >= split_min
        fresh = int(cls_count.shape[0]) + joint
        label[np.flatnonzero(minor)[big]] = fresh[big]
    # The class each group is *of* -- its dominant member colour -- which is
    # what Lloyd keeps and what the fit colours it with.
    _remap, label = np.unique(label, return_inverse=True)
    label = np.asarray(label, dtype=np.intp).ravel()
    group_key = np.zeros(int(label.max()) + 1, dtype=np.int64)
    # Every group's class: that of its members of the group's own colour --
    # the dominant one's for a cell's main group, the protein's for a
    # gathered one. Written dominant-last so the dominant class wins.
    group_key[label[minor]] = ckey[minor]
    group_key[label[~minor]] = ckey[~minor]
    pkey = group_key[label]

    if iterations > 0 and spacing > 0.0:
        for _ in range(int(iterations)):
            n_groups = int(label.max()) + 1
            counts = np.bincount(label, minlength=n_groups).astype(np.float64)
            alive = np.flatnonzero(counts > 0)
            seeds = np.stack([np.bincount(label, weights=points[:, k], minlength=n_groups)
                              for k in range(3)], axis=1)[alive] / counts[alive, None]
            near = _nearest_seed(points, pkey, seeds, group_key[alive], spacing)
            moved = near >= 0
            label = np.where(moved, alive[np.maximum(near, 0)], label)
    order = np.argsort(label, kind="stable")
    ordered = label[order]
    starts = np.flatnonzero(
        np.concatenate([[True], ordered[1:] != ordered[:-1]])
    ).astype(np.int64)
    return order, starts, pkey


def _fit_cells(points: np.ndarray, cov: np.ndarray, colour: np.ndarray,
               footprint: np.ndarray, order: np.ndarray, starts: np.ndarray,
               spacing: float = 0.0, surfel: bool = False, group_key=None):
    """Moment-match one Gaussian per cell of ``(order, starts)``.

    The rule is the mixture's own: the cell's mean, and the mean of its
    members' covariances **plus** the covariance of their centres. It is exact,
    and it is what lets a level be built from the level below rather than from
    the atoms -- an L3 Gaussian stands over L2 Gaussians over L1 ones, each
    keeping the spread the one below it had. Fitting to bare centres instead
    thins the structure with every level, which is a model that shrinks as you
    step back from it.
    """
    p = np.ascontiguousarray(points[order])
    c = np.ascontiguousarray(cov[order]).reshape(-1, 9)
    col = np.ascontiguousarray(colour[order])
    counts = np.diff(np.append(starts, p.shape[0])).astype(np.float64)[:, None]

    centre = np.add.reduceat(p, starts, axis=0) / counts
    second = np.add.reduceat(
        np.einsum("ni,nj->nij", p, p).reshape(-1, 9), starts, axis=0
    ) / counts
    spread = second.reshape(-1, 3, 3) - np.einsum("gi,gj->gij", centre, centre)
    inner = (np.add.reduceat(c, starts, axis=0) / counts).reshape(-1, 3, 3)
    values, vectors = np.linalg.eigh(inner + spread)
    sigma = np.sqrt(np.maximum(values, 1e-12))

    # **What is conserved is ink, not area.** A splat standing for k children
    # has to put as much *alpha* on the screen as they did -- not cover as much
    # of it. The two are different whenever a cell is mostly empty, which at
    # atomic scale is nearly always: conserving area instead paints every gap
    # between the atoms solid, and a structure that reads as lace from its
    # leaves comes out as fog (measured: 1.9x the covered pixels, IoU 0.53).
    #
    # For an opaque sphere the ink is its disc, pi r^2; for a Gaussian of peak
    # opacity a it is a * 2 pi sigma_a sigma_b. Matching them gives the
    # opacity, and a sparse cell gets a faint blob -- which is what a sparse
    # cell looks like.
    ink = np.add.reduceat(np.asarray(footprint)[order], starts)
    area = np.maximum(2.0 * sigma[:, 1] * sigma[:, 2], 1e-12)
    demand = ink / area

    # **Size follows the spacing; opacity carries the rest.** This is the point
    # cloud LOD rule (Schutz et al., IEEE VR 2019, "Real-Time Continuous Level
    # of Detail Rendering of Point Clouds"): a stand-in is drawn at the size of
    # the gap it has to cover, and density becomes opacity rather than size.
    #
    # Both halves are load-bearing, and each was learnt by breaking it:
    #   * without the size floor, a **dense** cell fits a Gaussian much smaller
    #     than its cell (sigma ~ h/3 for a filled cube) and the level draws as a
    #     regular grid of blobs with gaps between them -- the rectangular
    #     woven patches that lay over the structure at every coarse level;
    #   * without the ceiling, the excess ink of overlapping opaque children
    #     grows the splat instead, and the model is fog (measured 2.4x the
    #     covered pixels, IoU 0.42 against 0.86 with this).
    # The **spread** is what the level ladder descends on, and it is taken
    # before any of the growth below. How wrong a stand-in is depends on how
    # far its children sit from it, and that does not change because the splat
    # is drawn fatter to cover for them. Feeding the grown size to the ladder
    # makes it read every level as too coarse and descend to the leaves at any
    # distance -- measured, a mid-range view drew 2.86M atoms whatever
    # `detail_px` said, at 52 fps. (This is the second time; it went in with
    # the ink model after being fixed once.)
    spread = sigma[:, 2].copy()
    if spacing > 0.0:
        reach = 0.30 * float(spacing)
        headroom = np.maximum(reach / np.maximum(sigma[:, 2], 1e-9), 1.0)
        growth = np.minimum(np.sqrt(np.maximum(demand, 1.0)), headroom)[:, None]
        if surfel:
            # **The thin axis is the normal, and it stays thin**.
            # Growing all three axes turned a membrane patch -- a disc -- into
            # a pill, and a level of pills is the lattice of blobs.
            #
            # **A blob does not grow at all.** Growth is for covering the
            # gaps of a sheet; a stand-in that is not flat (its thin axis at
            # least half its long one) is a compact thing -- a protein of one
            # colour, since the groups are colour classes -- and its moment
            # match already *is* its size. Grown, the proteins of the mid view
            # covered 1.7x the pixels their atoms do.
            flat = sigma[:, 0] < 0.5 * sigma[:, 2]
            scale = np.repeat(growth, 3, axis=1)
            scale[flat, 0] = 1.0
            scale[~flat] = 1.0
            sigma = sigma * scale
        else:
            sigma = sigma * growth
        area = np.maximum(2.0 * sigma[:, 1] * sigma[:, 2], 1e-12)
    opacity = np.clip(ink / area, 1.0 / 255.0, 1.0)
    carried = opacity * area


    # **A representative colour, not the mean.** Averaging eight atoms of
    # carbon, nitrogen and oxygen gives grey, and a structure of grey is what
    # the coarse levels looked like against leaves that are red, white and
    # blue. The mean is the right answer for a filter and the wrong one for a
    # molecule: what a reader is looking for at distance is *which* parts are
    # which, and a real member's colour keeps that. The one nearest the cell's
    # centre is the least arbitrary choice and is stable as the cell fills.
    segment = np.repeat(np.arange(starts.shape[0]), counts[:, 0].astype(np.int64))
    if surfel:
        # The group's own class's colour (`_surfel_groups`): the ink-weighted
        # mean over the members **of that class** -- what the eye averages --
        # and never over the minor classes that joined it, so no stand-in is
        # a mixture of a protein and the membrane under it.
        ink_w = np.maximum(np.asarray(footprint, dtype=np.float64)[order], 1e-12)
        if group_key is not None:
            gk = np.asarray(group_key)[order]
            ink_w = np.where(_colour_keys(col) == gk, ink_w, 0.0)
            ink_w = np.where(np.add.reduceat(ink_w, starts)[segment] > 0.0, ink_w,
                             np.maximum(np.asarray(footprint, dtype=np.float64)[order], 1e-12))
        mean = np.add.reduceat(col * ink_w[:, None], starts, axis=0) / \
            np.add.reduceat(ink_w, starts)[:, None]
        return (centre, sigma, _quaternions(vectors), mean,
                opacity, carried, spread)
    offset = p - centre[segment]
    nearest = np.lexsort((np.einsum("ij,ij->i", offset, offset), segment))
    first = np.concatenate([[0], np.cumsum(counts[:, 0].astype(np.int64))[:-1]])
    return (centre, sigma, _quaternions(vectors), col[nearest[first]],
            opacity, carried, spread)


def _group(points: np.ndarray, cov: np.ndarray, colour: np.ndarray,
           factor: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reshape a run of children into groups of ``factor``, padding the tail."""
    n = points.shape[0]
    groups = max(int(np.ceil(n / factor)), 1)
    pad = groups * factor - n
    if pad:
        points = np.concatenate([points, np.repeat(points[-1:], pad, axis=0)])
        cov = np.concatenate([cov, np.repeat(cov[-1:], pad, axis=0)])
        colour = np.concatenate([colour, np.repeat(colour[-1:], pad, axis=0)])
    return (points.reshape(groups, factor, 3),
            cov.reshape(groups, factor, 3, 3),
            colour.reshape(groups, factor, -1))


def _fit_gaussians(points: np.ndarray, cov: np.ndarray,
                   colour: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Moment-match one Gaussian per group of children.

    The rule is the mixture's own: the group's mean, and the mean of the
    children's covariances **plus** the covariance of their centres. It is
    exact, and it is what lets a level be built from the level below rather
    than from the atoms -- an L3 Gaussian stands over L2 Gaussians over L1
    ones, and each step keeps the spread the one below it had. Fitting each
    level to bare centres instead would thin the structure with every level,
    which is a model that shrinks as you step back from it.
    """
    centre = points.mean(axis=1)
    delta = points - centre[:, None, :]
    spread = np.einsum("gij,gik->gjk", delta, delta) / points.shape[1]
    values, vectors = np.linalg.eigh(cov.mean(axis=1) + spread)
    sigma = np.sqrt(np.maximum(values, 1e-12))
    return centre, sigma, _quaternions(vectors), colour.mean(axis=1)


def _quaternions(basis: np.ndarray) -> np.ndarray:
    """``(g, 4)`` xyzw quaternions from ``(g, 3, 3)`` orthonormal bases.

    Sign-fixed (w >= 0) so the snorm8 the row stores round-trips to the same
    rotation, and right-handed, because ``eigh`` is free to hand back a mirror.
    """
    basis = np.array(basis, dtype=np.float64)
    flip = np.linalg.det(basis) < 0
    basis[flip, :, 0] *= -1.0
    # `eigh` returns the axes as *columns*, and cov = V diag(s^2) V^T, so V is
    # the rotation itself -- not its transpose, which is a mirror of it and
    # reconstructs a different ellipsoid entirely.
    m = basis
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.zeros((basis.shape[0], 4))
    big = trace > 0.0
    t = np.sqrt(np.maximum(trace[big], 0.0) + 1.0) * 2.0
    q[big, 3] = 0.25 * t
    q[big, 0] = (m[big, 2, 1] - m[big, 1, 2]) / t
    q[big, 1] = (m[big, 0, 2] - m[big, 2, 0]) / t
    q[big, 2] = (m[big, 1, 0] - m[big, 0, 1]) / t
    for g in np.flatnonzero(~big):
        a = m[g]
        i = int(np.argmax([a[0, 0], a[1, 1], a[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        t = np.sqrt(max(a[i, i] - a[j, j] - a[k, k], 0.0) + 1.0) * 2.0
        q[g, i] = 0.25 * t
        q[g, j] = (a[j, i] + a[i, j]) / t
        q[g, k] = (a[k, i] + a[i, k]) / t
        q[g, 3] = (a[k, j] - a[j, k]) / t
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q[q[:, 3] < 0.0] *= -1.0
    return q


def _pack_gauss_rows(xyz, sigma, quat, rgba, occlusion, anchor, pos_scale,
                     s_min, s_max, opacity=None) -> np.ndarray:
    """Quantise one parent chunk's Gaussians into 24-byte rows."""
    rows = np.zeros(xyz.shape[0], dtype=CHUNK_GAUSS_ROW)
    d = np.clip(np.rint((xyz - anchor) / max(pos_scale, 1e-12)), 0, 32767)
    rows["dpos"][:, :3] = d.astype(np.int16)
    occ = np.ones(xyz.shape[0]) if occlusion is None else np.asarray(occlusion)
    rows["dpos"][:, 3] = np.clip(np.rint(occ * 32767.0), -32768, 32767).astype(np.int16)
    rows["rgba"] = np.clip(np.rint(np.asarray(rgba)[:, :4] * 255.0), 0, 255).astype(np.uint8)
    span = max(s_max - s_min, 1e-12)
    rows["scale"][:, :3] = np.clip(
        np.rint((np.asarray(sigma) - s_min) / span * 65535.0), 0, 65535
    ).astype(np.uint16)
    # Peak opacity, so the splat puts down the ink its children did (see
    # `_fit_cells`). Solid where the cell was solid, faint where it was mostly
    # empty space -- which at atomic scale is most of it.
    alpha = np.ones(xyz.shape[0]) if opacity is None else np.asarray(opacity)
    rows["scale"][:, 3] = np.clip(np.rint(alpha * 65535.0), 0, 65535).astype(np.uint16)
    rows["rot"] = np.clip(np.rint(np.asarray(quat) * 127.0), -127, 127).astype(np.int8)
    return rows


def _decimate(xyz: np.ndarray, radii: np.ndarray, rgba: np.ndarray,
              factor: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge each run of ``factor`` Morton-adjacent atoms into one bead.

    The bead's radius is what makes it a *stand-in* rather than a sample: it
    grows to cover the atoms it replaces, so a level does not draw a silhouette
    smaller than the one below it. Its colour is their mean.

    **Capped**, though, and that cap is load-bearing. A Morton curve jumps
    across the octree at every boundary, so a few runs of eight are not a
    spatial cluster at all but two distant groups -- and a bead that covers
    *those* is a 670 A sphere in a structure of 1.6 A atoms. It wrecks both the
    picture and the level ladder (the chunk's radius range is then meaningless,
    so every level says "too coarse, descend" and the hierarchy is never used).
    Runs that are not clusters get a bead of the chunk's own scale instead, and
    the handful of atoms poking out of it are a far better error than the
    alternative.
    """
    n = xyz.shape[0]
    groups = max(int(np.ceil(n / factor)), 1)
    pad = groups * factor - n
    if pad:
        xyz = np.concatenate([xyz, np.repeat(xyz[-1:], pad, axis=0)])
        radii = np.concatenate([radii, np.repeat(radii[-1:], pad)])
        rgba = np.concatenate([rgba, np.repeat(rgba[-1:], pad, axis=0)])
    xyz = xyz.reshape(groups, factor, 3)
    radii = radii.reshape(groups, factor)
    rgba = rgba.reshape(groups, factor, -1)
    centre = xyz.mean(axis=1)
    reach = (np.linalg.norm(xyz - centre[:, None, :], axis=2) + radii).max(axis=1)
    typical = float(np.median(reach))
    if typical > 0.0:
        reach = np.minimum(reach, 3.0 * typical)
    return centre, reach, rgba.mean(axis=1)


def _placements(copies) -> list[np.ndarray]:
    """Normalise ``copies`` to a list of 4x4 placements (identity when absent)."""
    if copies is None:
        return [np.eye(4)]
    arr = np.asarray(copies, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 3:
        out = []
        for t in arr:
            m = np.eye(4)
            m[:3, 3] = t
            out.append(m)
        return out
    if arr.ndim == 3 and arr.shape[1:] == (4, 4):
        return [np.array(m) for m in arr]
    raise ValueError("copies must be (K, 3) translations or (K, 4, 4) transforms")


def _pack_rows(
    xyz: np.ndarray,
    radii: np.ndarray,
    rgba: np.ndarray,
    occlusion: np.ndarray | None,
    anchor: np.ndarray,
    pos_scale: float,
    r_min: float,
    r_max: float,
) -> np.ndarray:
    """Quantise one chunk's atoms into 12-byte rows.

    Parameters are already world-scaled floats; the result decodes in the
    shader against ``anchor``/``pos_scale`` (positions) and ``r_min``/``r_max``
    (radii), which the caller records in the index row.
    """
    rows = np.zeros(xyz.shape[0], dtype=CHUNK_ROW)
    d = np.clip(np.rint((xyz - anchor) / max(pos_scale, 1e-12)), 0, 32767)
    rows["dpos"][:, :3] = d.astype(np.int16)
    rows["rgba"] = np.clip(np.rint(np.asarray(rgba)[:, :4] * 255.0), 0, 255).astype(np.uint8)
    # The radius rides in `dpos.w`, over 15 bits rather than 16: measured
    # entropy of the radius column is 1.6-2.3 bits across every container
    # tested (8 distinct values on the demo), so the bit is not missed.
    r_span = max(r_max - r_min, 1e-12)
    rows["dpos"][:, 3] = np.clip(
        np.rint((np.asarray(radii) - r_min) / r_span * 32767.0), 0, 32767
    ).astype(np.int16)
    return rows


@dataclass
class _ChunkRecord:
    level: int
    first: int
    count: int
    lo: np.ndarray
    hi: np.ndarray
    center: np.ndarray
    radius: float
    anchor: np.ndarray
    pos_scale: float
    r_min: float
    r_max: float
    bead: float
    avg_rgba: np.ndarray
    uid: int = 0
    offset: int = 0
    nbytes: int = 0
    parent: int = -1
    sidecar: int = -1
    kind: int = 0
    #: The placement's rotation, row-major 3x3. Identity for a chunk that is
    #: not a placement of a shared prototype.
    rot: np.ndarray = field(default_factory=lambda: np.eye(3).ravel())


def _repack_coarse_first(scratch, path, table: np.ndarray, meta: dict) -> None:
    """Rewrite the container with the coarse levels at the front.

    Why the build cannot simply emit them in that order
    ---------------------------------------------------
    A parent level is fitted from its children's *rows*, and those rows are
    read back out of the file being written rather than kept in memory -- which
    is what makes building a level cost one chunk of memory instead of a level
    of it. Level 0 therefore has to exist before level 1 can be computed, and
    the natural write order is finest-first.

    Which is exactly backwards for streaming. Measured on the demo container
    before this: level 0 occupied bytes 0-442 MB, the coarse levels a first
    frame actually needs sat at 442-503, and the directory at 502.75 -- so a
    reader that can only go forward had to pull **99.9% of the file** before it
    could draw anything. A range-capable client seeks and does not care; a
    progressive download, a pipe, or a cold sequential read very much does.

    So the payloads are copied once, coarsest level first, and the index's
    offsets are rewritten to match. One extra sequential pass at build time,
    and no reader changes at all: offsets are absolute, so an old container and
    a new one open identically.
    """
    reader = PtoReader(scratch)
    try:
        order = np.argsort(-np.asarray(table["level"]), kind="stable")
        # Sidecars ride with the chunk they name, so an identity lookup is a
        # seek to where the reader already is.
        sidecars = {int(o.uid): o for o in reader.objects()
                    if o.kind == KIND_SIDECAR}
        moved = table.copy()
        with PtoWriter(path) as writer:
            # **The directory goes first**, with the offsets it will have once
            # everything has moved -- which are not known yet. The index's
            # *size* does not depend on them, only its contents, so it is
            # written now and corrected at the end (`PtoWriter.rewrite`). That
            # is what lets a reader stream strictly forward: head, directory,
            # then coarse levels, then detail.
            writer.add(NAME_META, KIND_META,
                       json.dumps(meta).encode("ascii"), encoding="json", seek=True)
            index_obj = writer.add(NAME_INDEX, KIND_INDEX, _npy_bytes(moved),
                                   encoding="npy", seek=True)
            # **One payload per distinct source payload, not per row.** An
            # instanced container has many index rows naming the same bytes at
            # different placements; copying per row wrote a fresh payload for
            # each and silently undid the instancing -- measured at 15,493 rows
            # over 15,493 payloads where 421 were expected, and a 2.6 GB file.
            seen: dict[int, tuple[int, int]] = {}
            for position in order:
                row = table[int(position)]
                source = int(row["offset"])
                landed = seen.get(source)
                if landed is None:
                    payload = reader.view[source:source + int(row["nbytes"])]
                    gauss = int(row["kind"]) == ROW_GAUSS
                    kind = KIND_GAUSS if gauss else KIND_CHUNK
                    encoding = _encoding(
                        ENCODING_GAUSS if gauss else ENCODING_ROW,
                        meta.get("codec", CODEC_NONE))
                    obj = writer.add(
                        f"chm.L{int(row['level'])}.{int(row['id'])}", kind,
                        bytes(payload), uid=int(row["uid"]), encoding=encoding,
                    )
                    landed = seen[source] = (obj.offset, obj.size)
                moved["offset"][int(position)] = landed[0]
                moved["nbytes"][int(position)] = landed[1]
                side = sidecars.get(int(row["sidecar"])) if int(row["sidecar"]) >= 0 else None
                if side is not None:
                    writer.add(side.name, KIND_SIDECAR,
                               bytes(reader.data(side)), uid=side.uid,
                               encoding=side.encoding)
            writer.rewrite(index_obj, _npy_bytes(moved))
    finally:
        reader.close()


def build_chm(
    coords: np.ndarray,
    radii: np.ndarray,
    rgba: np.ndarray,
    occlusion: np.ndarray | None,
    destination,
    *,
    levels: int = 3,
    chunk_atoms: int = CHUNK_ATOMS,
    identity: np.ndarray | None = None,
    source: str = "",
    copies: np.ndarray | None = None,
    objects: list | None = None,
    parent_kind: str = "gauss",
    codec: str = CODEC_NONE,
    leaf_sigma: np.ndarray | None = None,
    leaf_opacity: np.ndarray | None = None,
    profile: str = "",
    units: str = "",
) -> Path:
    """Write a `<name>.chm.pto` container from world-scaled arrays.

    Streaming-write: the atoms are walked chunk by chunk and each chunk's rows
    are handed to the envelope as they are packed -- nothing but the working
    chunk and the growing index is held. Parent levels are built bottom-up from
    the child records (a few thousand rows at any sane depth).

    Parameters
    ----------
    identity:
        Optional per-atom structured array (names, chains, b-factors...). It is
        split per chunk into `chm.side.<uid>` objects, mapped only when a pick
        asks *who is this atom* -- never on the render path.
    copies:
        Optional ``(K, 3)`` translations or ``(K, 4, 4)`` transforms. The arrays
        then describe a **prototype** placed ``K`` times, and the container holds
        ``K * n`` atoms without any of them ever existing in memory at once: each
        chunk is generated from the prototype slice plus its copy's placement, so
        a structure far larger than RAM is written from one that fits. This is
        also what the source data *is* -- a PetWorld model is one prototype and a
        list of placements -- and what makes a 345M-atom container buildable from
        a 3.45M-atom file.

        Ordering: copies are visited in Morton order of their placement and the
        prototype's own Morton order runs inside each, so a chunk never spans two
        copies and file order stays a spatial walk at both scales.
    objects:
        Optional ``[(first, count, placements), ...]``: **many** prototypes,
        each with its own placement list. ``copies`` is the one-prototype case
        of the same idea, and a PetWorld all-atom model is the general one --
        150 objects sharing 3.68 M unique atoms and repeating them 516,962
        times between them. Loading such a file without this draws one copy of
        each object, which is a scattering of filaments where the model is a
        dense spine.

        The prototype's atoms are Morton-sorted *within* each run rather than
        globally, so the runs stay contiguous, and the (object, placement)
        pairs are then visited in Morton order of where each lands -- so a
        chunk still never spans two placements and file order is still a
        spatial walk at both scales.
    parent_kind:
        What a level above the leaves is made of: ``"gauss"`` (the default) fits
        one anisotropic Gaussian per eight children; ``"bead"`` keeps the
        covering sphere the format used first. Kept because it is the honest
        way to compare them.
    leaf_sigma:
        ``(n, 3)`` per-axis Gaussian widths for the **leaves** -- the SMLM
        shape. Each leaf becomes one 24-byte Gaussian row (position, colour,
        sigma, opacity, orientation) instead of a 12-byte sphere row: the leaf
        *is* data with a precision, not an atom with a radius. The ladder
        above is fitted from these exactly as from atoms (``_decode_chunk``
        answers both row kinds in the same currency), so LOD and streaming
        need nothing new. ``radii`` is still used for chunk bounds.
    leaf_opacity:
        Per-leaf peak opacity (photons -> brightness), 0..1.
    profile:
        Recorded in the meta; ``"smlm"`` is what the renderer keys its
        additive data mode on.
    units:
        The coordinates' physical unit (``"A"``), recorded for overlays.

    Returns
    -------
    pathlib.Path
        The container file.
    """
    path = container_path(destination)
    n = int(coords.shape[0])
    if n == 0:
        raise ValueError("a container needs at least one atom")

    object_runs: list[tuple[int, int]] = []
    if objects:
        # Morton-sorted *within* each object, and the runs are renumbered to
        # where they land in the reordered array. Keeping the caller's original
        # offsets was wrong the moment the objects stop covering every atom:
        # the reordered array is then shorter than the file's, and a run that
        # still points at the file's indices reads off the end.
        pieces, cursor = [], 0
        for first, count, _places in objects:
            first, count = int(first), int(count)
            if count <= 0:
                continue
            pieces.append(first + np.argsort(
                _morton_keys(coords[first:first + count]), kind="stable"))
            object_runs.append((cursor, count))
            cursor += count
        order = (np.concatenate(pieces) if pieces
                 else np.zeros(0, dtype=np.int64))
        objects = [o for o in objects if int(o[1]) > 0]
    else:
        order = np.argsort(_morton_keys(coords), kind="stable")
    xyz = np.ascontiguousarray(coords[order], dtype=np.float64)
    rad = np.ascontiguousarray(np.asarray(radii, dtype=np.float64)[order])
    col = np.ascontiguousarray(np.asarray(rgba, dtype=np.float64)[order][:, :4])
    occ = None if occlusion is None else np.asarray(occlusion)[order]
    ident = None if identity is None else np.asarray(identity)[order]
    sig = None if leaf_sigma is None else np.ascontiguousarray(
        np.asarray(leaf_sigma, dtype=np.float64)[order])
    alp = None if leaf_opacity is None else np.clip(
        np.asarray(leaf_opacity, dtype=np.float64)[order], 0.0, 1.0)

    # Every (object, placement) pair, in Morton order of where it lands.
    pairs: list[tuple[int, np.ndarray]] = []
    if objects:
        runs = object_runs
        centres = []
        for index, (_first, _count, places) in enumerate(objects):
            local = xyz[runs[index][0]:runs[index][0] + runs[index][1]].mean(axis=0)
            for placement in _placements(places):
                pairs.append((index, placement))
                centres.append(local @ placement[:3, :3].T + placement[:3, 3])
        if centres:
            pairs = [pairs[i] for i in np.argsort(_morton_keys(np.asarray(centres)),
                                                  kind="stable")]

    placements = _placements(copies)
    if len(placements) > 1:
        # Morton order over the placements, so the copy-major file order is a
        # spatial walk at the outer scale too.
        centres = np.array([xyz.mean(axis=0) @ np.asarray(m)[:3, :3].T + np.asarray(m)[:3, 3]
                            for m in placements])
        placements = [placements[i] for i in np.argsort(_morton_keys(centres), kind="stable")]

    records: list[_ChunkRecord] = []

    # Built into a scratch container and then repacked; see `_repack_coarse_first`.
    scratch = path.with_name(path.name + ".building")
    with PtoWriter(scratch) as writer:
        def _write_chunk(level: int, idx0: int, c_xyz, c_rad, c_col, c_occ,
                         c_ident=None) -> _ChunkRecord:
            center = c_xyz.mean(axis=0)
            radius = float(np.sqrt(((c_xyz - center) ** 2).sum(axis=1).max())) + float(c_rad.max())
            lo = c_xyz.min(axis=0) - c_rad.max()
            hi = c_xyz.max(axis=0) + c_rad.max()
            # One scale for all three axes: the shader decodes with a scalar,
            # and an anisotropic chunk would need three uniforms to save bits
            # it does not need.
            pos_scale = float(max((hi - lo).max(), 1e-9)) / 32767.0
            r_min = float(c_rad.min())
            r_max = float(c_rad.max())
            bead = float(np.median(c_rad))
            rows = _pack_rows(c_xyz, c_rad, c_col, c_occ, lo, pos_scale, r_min, r_max)
            payload = _pack_payload(rows, CHUNK_ROW, codec)
            record = _ChunkRecord(
                level=level, first=idx0, count=int(c_xyz.shape[0]),
                lo=lo, hi=hi, center=center, radius=radius,
                anchor=lo, pos_scale=pos_scale, r_min=r_min, r_max=r_max,
                bead=bead, avg_rgba=c_col.mean(axis=0),
            )
            chunk_id = len(records)
            obj = writer.add(
                f"chm.L{level}.{chunk_id}", KIND_CHUNK, payload,
                encoding=_encoding(ENCODING_ROW, codec),
            )
            record.uid, record.offset, record.nbytes = obj.uid, obj.offset, obj.size
            if c_ident is not None:
                side = writer.add(
                    f"chm.side.{chunk_id}", KIND_SIDECAR, _npy_bytes(c_ident),
                    encoding="npy",
                )
                record.sidecar = int(side.uid)
            return record

        def _write_gauss_chunk(level: int, idx0: int, centre, sigma, quat,
                               colour, opacity, spread) -> _ChunkRecord:
            reach = 2.0 * sigma.max(axis=1)          # the 2-sigma extent
            group_centre = centre.mean(axis=0)
            radius = float(np.sqrt(((centre - group_centre) ** 2).sum(axis=1).max())
                           + reach.max())
            lo = (centre - reach[:, None]).min(axis=0)
            hi = (centre + reach[:, None]).max(axis=0)
            pos_scale = float(max((hi - lo).max(), 1e-9)) / 32767.0
            s_min, s_max = float(sigma.min()), float(sigma.max())
            rows = _pack_gauss_rows(centre, sigma, quat, colour, None, lo,
                                    pos_scale, s_min, s_max, opacity)
            payload = _pack_payload(rows, CHUNK_GAUSS_ROW, codec)
            record = _ChunkRecord(
                level=level, first=idx0, count=int(centre.shape[0]),
                lo=lo, hi=hi, center=group_centre, radius=radius,
                anchor=lo, pos_scale=pos_scale, r_min=s_min, r_max=s_max,
                # The ladder's error term: how far this level's children sit
                # from the stand-in, which is the *fitted* spread and not the
                # size it ends up drawn at (see `_fit_cells`).
                bead=float(np.median(2.0 * spread)),
                avg_rgba=colour.mean(axis=0), kind=ROW_GAUSS,
            )
            chunk_id = len(records)
            obj = writer.add(
                f"chm.L{level}.{chunk_id}", KIND_GAUSS, payload,
                encoding=_encoding(ENCODING_GAUSS, codec),
            )
            record.uid, record.offset, record.nbytes = obj.uid, obj.offset, obj.size
            return record

        def _write_leaf_gauss_chunk(level: int, idx0: int, c_xyz, c_sigma,
                                    c_col, c_alpha) -> _ChunkRecord:
            """L0 as **Gaussian rows**: a localization cloud, not atoms.

            The row is the same 24-byte one a parent level uses, written with
            the data's own sigma and opacity rather than a stand-in's -- and
            at identity orientation, because a localization's precision
            ellipse is the data's frame already.
            """
            reach = 2.0 * c_sigma.max(axis=1)          # the 2-sigma extent
            group_centre = c_xyz.mean(axis=0)
            radius = float(np.sqrt(((c_xyz - group_centre) ** 2).sum(axis=1).max())
                           + reach.max())
            lo = (c_xyz - reach[:, None]).min(axis=0)
            hi = (c_xyz + reach[:, None]).max(axis=0)
            pos_scale = float(max((hi - lo).max(), 1e-9)) / 32767.0
            s_min, s_max = float(c_sigma.min()), float(c_sigma.max())
            quat = np.tile((0.0, 0.0, 0.0, 1.0), (c_xyz.shape[0], 1))
            rows = _pack_gauss_rows(c_xyz, c_sigma, quat, c_col, None, lo,
                                    pos_scale, s_min, s_max, c_alpha)
            payload = _pack_payload(rows, CHUNK_GAUSS_ROW, codec)
            record = _ChunkRecord(
                level=level, first=idx0, count=int(c_xyz.shape[0]),
                lo=lo, hi=hi, center=group_centre, radius=radius,
                anchor=lo, pos_scale=pos_scale, r_min=s_min, r_max=s_max,
                # The ladder's error term for a data Gaussian is its own
                # width: how far the thing it stands for may sit from it.
                bead=float(np.median(reach)),
                avg_rgba=c_col.mean(axis=0), kind=ROW_GAUSS,
            )
            chunk_id = len(records)
            obj = writer.add(
                f"chm.L{level}.{chunk_id}", KIND_GAUSS, payload,
                encoding=_encoding(ENCODING_GAUSS, codec),
            )
            record.uid, record.offset, record.nbytes = obj.uid, obj.offset, obj.size
            return record

        # L0: the atoms themselves, in Morton order, so neighbouring chunks are
        # also neighbours in file order and a fly-through pages sequentially.
        # With copies, the prototype's chunks are re-generated per placement --
        # the only arrays that ever exist are the prototype's and one chunk's.
        def _place(record: _ChunkRecord, placement) -> _ChunkRecord:
            """The same payload, described at a new position and orientation.

            Everything the traversal reads -- bounds, centre, radius, anchor --
            is the *placed* value, so culling and the level ladder work on
            where the copy actually is. Only `offset`/`nbytes` are shared, and
            `pos_scale` stays the prototype's because the rows are its rows.
            """
            rotation = np.asarray(placement, dtype=np.float64)[:3, :3]
            translation = np.asarray(placement, dtype=np.float64)[:3, 3]
            # The decode is `anchor + rot * (dpos * pos_scale)`, and the
            # prototype's anchor is its own `lo`, so the placed anchor is that
            # point carried through the transform.
            anchor = rotation @ np.asarray(record.anchor, dtype=np.float64) + translation
            corners = np.array([
                [x, y, z]
                for x in (record.lo[0], record.hi[0])
                for y in (record.lo[1], record.hi[1])
                for z in (record.lo[2], record.hi[2])
            ], dtype=np.float64) @ rotation.T + translation
            centre = rotation @ np.asarray(record.center, dtype=np.float64) + translation
            return replace(
                record, lo=corners.min(axis=0), hi=corners.max(axis=0),
                center=centre, anchor=anchor, rot=rotation.ravel().copy(),
                parent=-1,
            )

        def _emit(placement, lo: int, hi: int, index0: int) -> int:
            """Write one placement of the rows ``[lo, hi)``; returns the next index."""
            rotation, translation = placement[:3, :3], placement[:3, 3]
            is_identity = np.array_equal(placement, np.eye(4))
            for start in range(lo, hi, chunk_atoms):
                stop = min(start + chunk_atoms, hi)
                c_xyz = xyz[start:stop]
                if not is_identity:
                    c_xyz = c_xyz @ rotation.T + translation
                if leaf_sigma is not None:
                    # A leaf Gaussian's placement rotates its position and its
                    # extent; the row's orientation stays identity because the
                    # data's frame is the world frame here.
                    records.append(_write_leaf_gauss_chunk(
                        0, index0 + (start - lo), c_xyz, sig[start:stop],
                        col[start:stop], alp[start:stop]))
                    continue
                records.append(_write_chunk(
                    0, index0 + (start - lo), c_xyz, rad[start:stop], col[start:stop],
                    None if occ is None else occ[start:stop],
                    None if ident is None else ident[start:stop],
                ))
            return index0 + (hi - lo)

        if pairs:
            # **Write each prototype once, then place it.** Expanding every
            # placement's atoms is what put a PetWorld all-atom model at 43 GB
            # against a 128 MB source; a placement is an index row here, not a
            # copy of the rows. `_place` re-describes the same payload at a new
            # anchor and rotation.
            prototypes: dict[int, list[int]] = {}
            placed: list[tuple[int, np.ndarray, dict[int, int]]] = []
            claimed: set[int] = set()
            written = 0
            for object_index in sorted({index for index, _m in pairs}):
                lo, count = runs[object_index]
                first = len(records)
                written = _emit(np.eye(4), lo, lo + count, written)
                prototypes[object_index] = list(range(first, len(records)))

            # **The prototype is a payload, not a copy.** It used to be left
            # standing as itself and only the *other* placements appended, on
            # the assumption that one placement is always the identity. When
            # none is -- the ordinary case, since a PetWorld object is placed
            # wherever it belongs and nowhere in its own frame -- the container
            # gained a ghost copy of every object at the prototype's frame:
            # 85,000 atoms indexed where 73,000 were asked for, in a tree that
            # hung off no root. So the first placement *overwrites* the
            # prototype's record and the rest are appended, and every placement
            # is described the same way. `pristine` keeps the untransformed
            # record to place from, since records[source] is about to become a
            # placed one and transforms must not compose.
            pristine = {i: replace(records[i])
                        for ids in prototypes.values() for i in ids}
            for object_index, placement in pairs:
                mapping = {}
                for source in prototypes[object_index]:
                    target = source if source not in claimed else len(records)
                    put = _place(pristine[source], placement)
                    if target == source:
                        records[source] = put
                        claimed.add(source)
                    else:
                        records.append(put)
                    mapping[source] = target
                placed.append((object_index, placement, mapping))
        else:
            for copy_index, placement in enumerate(placements):
                _emit(placement, 0, n, copy_index * n)

        # The lattice every parent level cuts its cells from: the container's
        # own extent, fixed once the leaves are written.
        world = (np.min([r.lo for r in records], axis=0),
                 np.max([r.hi for r in records], axis=0))
        # One cell size per level for the whole container, stepped by an octree
        # level each time up. An octree level holds eight times the volume of
        # the one below, which is the decimation factor, so the two agree by
        # construction.
        base_shift = _octree_shift(xyz, PARENT_FANOUT, world)

        # Parent levels: **8:1 decimation into Gaussians**. A parent row is one
        # anisotropic Gaussian standing for eight children -- their mean, and
        # their covariance moment-matched (see `_fit_gaussians`), which is a
        # low-pass of the level below rather than a different object drawn in
        # its place. The sphere beads this replaced had to swallow each group
        # whole: over-covering by 21x the volume at p99, and 3% of groups were
        # Morton *jumps* whose covering sphere reached 412 A among 1.6 A atoms.
        #
        # The child rows are read back from the file rather than kept, so
        # building a level costs one chunk of memory, not a level of it.
        def _raise(seed: list[int], start_level: int, top: int) -> list[int]:
            """Decimate ``seed`` 8:1 into parent levels; returns the new tops.

            Pulled out of a loop over *all* records at a level so it can be run
            on one prototype's leaves as easily as on the whole container --
            which is what lets the coarse levels be instanced.
            """
            current = list(seed)
            level = start_level
            # **The floor climbs with the ladder, it is not read off a base.**
            # A single container-wide base shift stepped by three per level was
            # a guess about density made once, and when it guessed coarse the
            # whole ladder inherited it: 35:1 a level on the demo, 7.00 A beads
            # to 64.11 A in one step, and nothing for a middle-distance camera
            # to draw. Each level now searches upward from the level below's own
            # cell size for the *smallest* cell meeting 8:1.
            floor = 0
            while level < top and len(current) > 1:
                made: list[int] = []
                groups = [current[i:i + PARENT_FANOUT]
                          for i in range(0, len(current), PARENT_FANOUT)]
                shift = max(floor, base_shift + 3 * (level - 1)) if \
                    parent_kind == "bead" else floor
                if parent_kind != "bead":
                    # A few groups say what this level's cells have to be; see
                    # `_level_shift` for why a step alone is not enough.
                    sample = []
                    for members in groups[:4]:
                        sample.append(np.concatenate([
                            _decode_chunk(writer, records[i], codec)[0]
                            for i in members]))
                    shift = _level_shift(sample, shift, chunk_atoms, world)
                    floor = shift + 3
                    del sample
                for group, members in enumerate(groups):
                    pieces = [_decode_chunk(writer, records[i], codec) for i in members]
                    points = np.concatenate([piece[0] for piece in pieces])
                    cov = np.concatenate([piece[1] for piece in pieces])
                    colour = np.concatenate([piece[2] for piece in pieces])
                    footprint = np.concatenate([piece[3] for piece in pieces])
                    parent_id = len(records)
                    if parent_kind == "bead":
                        radii = np.sqrt(np.maximum(
                            np.trace(cov, axis1=1, axis2=2) / 3.0, 1e-12)) * np.sqrt(3.0)
                        records.append(_write_chunk(
                            level, group,
                            *_decimate(points, radii, colour, PARENT_FANOUT), None))
                    else:
                        spacing = _cell_size(world, shift)
                        # The member floor counts *rows*: leaves at level 1,
                        # stand-ins of a dozen atoms above it, where one row
                        # can be a whole protein.
                        order_, starts_, group_key = _surfel_groups(
                            points, colour, shift, world, spacing=spacing,
                            split_min=SURFEL_SPLIT_MIN if level == 1 else 2)
                        # **A parent stays one pooled chunk.** The colour
                        # split adds rows the level's shift did not count,
                        # and a chunk past `MAX_PARENT_ROWS` cannot enter the
                        # GPU pool -- the presynapse's root came out at
                        # 65,914 rows, which sent every frame of its far view
                        # down the per-chunk path. Such a parent is regrouped
                        # with the split off (its cells' main colours only).
                        if starts_.shape[0] > MAX_PARENT_ROWS:
                            order_, starts_, group_key = _surfel_groups(
                                points, colour, shift, world, spacing=spacing,
                                split_min=1 << 30)
                        centre, sigma, quat, rgba_out, alpha, _ink, spread = _fit_cells(
                            points, cov, colour, footprint, order_, starts_,
                            spacing=spacing, surfel=True, group_key=group_key)
                        records.append(_write_gauss_chunk(
                            level, group, centre, sigma, quat,
                            rgba_out, alpha, spread))
                    for i in members:
                        records[i].parent = parent_id
                    made.append(parent_id)
                current = made
                level += 1
            return current

        if pairs:
            # **The coarse levels are instanced too.** Fitting the pyramid over
            # the *placed* leaves rebuilt every copy's parents from scratch:
            # 1,937 distinct L1 payloads for 140 objects, 801 MB of a 1,073 MB
            # file, while the leaves underneath were already sharing 30 rows
            # per payload. A prototype's parents are the same rows wherever it
            # stands, so they are fitted once -- on the prototype, in its own
            # frame -- and placed with `_place` exactly like the leaves.
            #
            # Only the cap *above* the copies has to be fitted for real, and
            # there is one of it: a few hundred chunks over thousands of
            # placements, not one pyramid per placement.
            proto_levels: dict[int, list[int]] = {}
            proto_tops: dict[int, list[int]] = {}
            cap_level = 1
            for object_index, leaves in prototypes.items():
                first = len(records)
                tops = _raise(leaves, 1, levels)
                proto_levels[object_index] = list(range(first, len(records)))
                proto_tops[object_index] = tops or list(leaves)
                for i in tops:
                    cap_level = max(cap_level, records[i].level + 1)

            copy_roots: list[int] = []
            pristine.update({i: replace(records[i])
                             for ids in proto_levels.values() for i in ids})
            # The prototype's parent links, read *after* its pyramid is fitted.
            # `pristine` cannot answer this for the leaves: they were snapshotted
            # before `_raise` ran, so their `parent` there is still -1, and using
            # it left every placed leaf parentless -- 75 roots in a 96-chunk
            # container that should have had a handful.
            proto_parent = {i: records[i].parent
                            for ids in (*prototypes.values(), *proto_levels.values())
                            for i in ids}
            for object_index, placement, mapping in placed:
                for source in proto_levels[object_index]:
                    target = source if source not in claimed else len(records)
                    put = _place(pristine[source], placement)
                    if target == source:
                        records[source] = put
                        claimed.add(source)
                    else:
                        records.append(put)
                    mapping[source] = target
                # Parent links are the prototype's, read off `pristine` and
                # remapped into this copy: `_place` clears them because a
                # placed record's parent is its copy's, never the prototype's.
                for source, target in mapping.items():
                    records[target].parent = mapping.get(proto_parent[source], -1)
                copy_roots.extend(mapping[i] for i in proto_tops[object_index])
            _raise(copy_roots, cap_level, levels)
        else:
            _raise([i for i, r in enumerate(records) if r.level == 0], 1, levels)

        table = np.zeros(len(records), dtype=INDEX_ROW)
        for i, r in enumerate(records):
            row = table[i]
            row["id"] = i
            row["level"] = r.level
            row["first"] = r.first
            row["count"] = r.count
            row["bounds"] = np.concatenate([r.lo, r.hi])
            row["center"] = r.center
            row["radius"] = r.radius
            row["uid"] = r.uid
            row["offset"] = r.offset
            row["nbytes"] = r.nbytes
            row["parent"] = r.parent
            row["avg_rgba"] = r.avg_rgba
            row["anchor"] = r.anchor
            row["pos_scale"] = r.pos_scale
            row["r_min"] = r.r_min
            row["r_max"] = r.r_max
            row["bead"] = r.bead
            row["kind"] = r.kind
            row["sidecar"] = r.sidecar
            row["rot"] = np.asarray(r.rot, dtype=np.float32).ravel()

        # **Levels contiguous and ascending.** The builder used to emit one
        # whole level before starting the next, and `_level_span` (and `roots`
        # through it) relies on that to answer with a binary search instead of
        # a scan of the index -- four kilobytes touched instead of the whole
        # mapped table, per open. Prototype pyramids are emitted per object, so
        # the natural record order interleaves levels; sorting here restores
        # the property the readers check for. Row position *is* the chunk id,
        # so the parent column is remapped with the rows.
        order_rows = np.argsort(np.asarray(table["level"]), kind="stable")
        remap = np.empty(len(table), dtype=np.int64)
        remap[order_rows] = np.arange(len(table), dtype=np.int64)
        table = table[order_rows]
        parents = np.asarray(table["parent"], dtype=np.int64)
        known = parents >= 0
        parents[known] = remap[parents[known]]
        table["parent"] = parents
        table["id"] = np.arange(len(table), dtype=table["id"].dtype)

        world_lo = np.min([r.lo for r in records if r.level == 0], axis=0)
        world_hi = np.max([r.hi for r in records if r.level == 0], axis=0)
        meta = {
            "version": CHM_VERSION,
            "n_atoms": (sum(runs[i][1] for i, _m in pairs) if pairs
                        else n * len(placements)),
            "n_prototype_atoms": n,
            "copies": len(pairs) if pairs else len(placements),
            "objects": len(runs) if pairs else 1,
            "chunk_atoms": int(chunk_atoms),
            "levels": int(max(r.level for r in records)) + 1,
            "row_bytes": CHUNK_ROW.itemsize,
            "codec": codec,
            "n_chunks": len(records),
            "world_bounds": [world_lo.tolist(), world_hi.tolist()],
            # **The roots, written down.** `ChmIndex.roots` inferred them from
            # the top level and a max() over its parents, which is right only
            # when nothing below the top is parentless -- and with per-object
            # pyramids of unequal depth, plenty is. Recording them costs a few
            # bytes in an object that is read eagerly anyway, and turns a
            # heuristic into a fact. Omitted (and inferred, as before) if the
            # cap left an implausible number of them.
            **({"roots": [int(x) for x in np.flatnonzero(
                np.asarray(table["parent"]) < 0)]}
               if int((np.asarray(table["parent"]) < 0).sum()) <= 65536 else {}),
            "source": source,
            **({"profile": profile} if profile else {}),
            **({"units": units} if units else {}),
        }
        # Both directory objects go in the seek table: opening the container is
        # then two seeks, whatever it weighs.
        writer.add(NAME_META, KIND_META,
                   json.dumps(meta).encode("ascii"), encoding="json", seek=True)
        writer.add(NAME_INDEX, KIND_INDEX, _npy_bytes(table),
                   encoding="npy", seek=True)

    _repack_coarse_first(scratch, path, table, meta)
    scratch.unlink(missing_ok=True)
    return path


#: Units the container standardises on: Angstroms, the scene's own unit, so
#: an SMLM cloud overlays a model fitted to it without anyone rescaling
#: anything at draw time. (1 nm = 10 A.)
WORLD_UNITS = "A"

#: Unit name -> factor to Angstroms. Unknown units are refused rather than
#: guessed: a cloud 10x off reads as a wrong model, not as a units bug.
_UNIT_TO_A = {"A": 1.0, "angstrom": 1.0, "angstroms": 1.0,
              "nm": 10.0, "nanometer": 10.0, "nanometers": 10.0,
              "um": 1.0e4, "micron": 1.0e4, "microns": 1.0e4,
              "pm": 1.0e-2}


def build_smlm(
    coords: np.ndarray,
    sigma_xy: np.ndarray,
    rgba: np.ndarray,
    destination,
    *,
    sigma_z: np.ndarray | None = None,
    opacity: np.ndarray | None = None,
    identity: np.ndarray | None = None,
    source: str = "",
    units: str = "nm",
    min_sigma: float = 0.0,
    levels: int | None = None,
    chunk_atoms: int = CHUNK_ATOMS,
    codec: str = CODEC_NONE,
) -> Path:
    """Write a ``<name>.smlm.pto`` container from localizations.

    The reference renderer's (picasso) semantics, kept on purpose:

    * **sigma is the localization precision**, one width per axis in xy and
      (for 3-D data) one in z -- astigmatic data simply passes different xy
      precisions per axis;
    * **a minimum blur floors every sigma** (picasso's "min blur", in the
      same units as the coordinates), because a lattice of sub-pixel splats
      aliases however honestly it was localized;
    * **opacity is the brightness** a caller has already scaled from photon
      counts -- the container carries display values, not raw physics.

    ``units`` names what the coordinates are in ("nm" for SMAP/picasso
    tables) and everything is written in Angstroms, the scene's unit, so the
    cloud overlays a model built on it with no scaling at draw time.

    ``levels``: the LOD ladder depth. ``None`` (the default) picks by size:
    **one level -- the leaves only -- up to a million localizations**, and a
    ladder past that. The ladder's parent gaussians are moment-matched
    *stand-ins*: fitted over eight children and grown to cover their
    spacing, they conserve total flux but not the crisp per-localization
    dots -- drawn at the demo's default framing a 37k table came out as a
    handful of huge soft blobs (the user's "the npc demo is shit"). A table
    that size renders leaves-only at well over the frame floor; a
    ten-million-row cell is what actually needs parents.
    """
    factor = _UNIT_TO_A.get(str(units).lower())
    if factor is None:
        raise ValueError(
            f"unknown units {units!r}; known: {sorted(_UNIT_TO_A)}")
    xyz = np.asarray(coords, dtype=np.float64) * factor
    xy = np.asarray(sigma_xy, dtype=np.float64) * factor
    z = None if sigma_z is None else np.asarray(sigma_z, dtype=np.float64) * factor
    sigma = np.column_stack([xy[:, 0], xy[:, 1],
                             xy[:, 0] if z is None else z])
    floor = float(min_sigma) * factor
    sigma = np.maximum(sigma, max(floor, 1e-6))
    alpha = (np.full(len(xyz), 0.65) if opacity is None
             else np.clip(np.asarray(opacity, dtype=np.float64), 0.0, 1.0))
    # Chunk bounds want a radius; a Gaussian's honest extent is ~2 sigma.
    radii = 2.0 * sigma.max(axis=1)
    if levels is None:
        levels = 1 if len(xyz) <= 1_000_000 else 4
    destination = Path(destination)
    if not destination.name.endswith(SMLM_SUFFIX) \
            and not destination.name.endswith(".pto"):
        destination = destination.with_name(destination.name + SMLM_SUFFIX)
    return build_chm(
        xyz, radii, np.asarray(rgba, dtype=np.float64), None, destination,
        levels=levels, chunk_atoms=chunk_atoms, identity=identity,
        source=source, codec=codec,
        leaf_sigma=sigma, leaf_opacity=alpha,
        profile="smlm", units=WORLD_UNITS,
    )


# --------------------------------------------------------------------------- #
# Reading / residency
# --------------------------------------------------------------------------- #
@dataclass
class ChmIndex:
    """The eager-read chunk table -- everything but the atoms.

    Opening reads two objects (`chm.meta`, `chm.index`) and maps the rest. The
    cost does not grow with atom count: at 3.45B atoms the table is ~61k rows,
    a few MB, and the 55 GB of geometry is never touched until a frame asks.
    """

    meta: dict
    table: np.ndarray
    reader: PtoReader

    @classmethod
    def open_stream(cls, fetch, size: int, name: str = "<stream>") -> "ChmIndex":
        """Open a container over byte ranges; see `pto.PtoReader.open_stream`.

        The whole container never needs to be local, or to exist all at once:
        a head read finds the directory, the index gives every chunk an
        absolute ``(offset, nbytes)``, and residency pulls those ranges as the
        camera asks for them.
        """
        reader = PtoReader.open_stream(fetch, size, name)
        return cls._from_reader(reader)

    @classmethod
    def open(cls, path) -> "ChmIndex":
        reader = PtoReader(container_path(path))
        return cls._from_reader(reader)

    @classmethod
    def _from_reader(cls, reader) -> "ChmIndex":
        # See `_map_index`: the table is a *view* of the mapping, not a copy.
        try:
            meta = json.loads(bytes(reader.data(NAME_META)).decode("ascii"))
            codec = str(meta.get("codec") or "")
            if codec and not _codec_available(codec):
                # **Refuse at open, not once per chunk per frame.** A missing
                # codec used to surface as a `ModuleNotFoundError` inside
                # residency, which is called from the draw: every chunk of
                # every frame raised, the frame died half-drawn, and the window
                # showed the clear colour -- reported as "the screen turns
                # magenta", six hundred times over. A container names the codec
                # it was written with; if this reader cannot speak it, that is
                # a fact about the file, knowable before a pixel is drawn.
                base = _split_codec(codec)[0]
                module = {CODEC_LZ4: "lz4", CODEC_ZSTD: "zstandard",
                          CODEC_BROTLI: "brotli"}.get(base, base)
                raise ValueError(
                    f"this container is compressed with {codec!r} and "
                    f"{module!r} is not installed here; `pip install {module}` "
                    f"or rebuild the container with another codec"
                )
            version = int(meta.get("version", -1))
            if version != CHM_VERSION and not (
                    version in CHM_LEAF_COMPATIBLE and int(meta.get("levels", 0)) == 1):
                raise ValueError(
                    f".chm version {meta.get('version')} != {CHM_VERSION}; rebuild the container"
                )
            table = _map_index(reader.data(NAME_INDEX))
        except Exception:
            reader.close()
            raise
        return cls(meta=meta, table=table, reader=reader)

    @property
    def path(self) -> Path:
        return self.reader.path

    @property
    def n_chunks(self) -> int:
        return int(self.table.shape[0])

    @property
    def n_levels(self) -> int:
        return int(self.meta["levels"])

    def _level_span(self, which: int):
        """``(start, stop)`` of level ``which``, or ``None`` if not contiguous.

        The builder emits levels in order, so a level is a *range* and can be
        found by binary search -- about twenty row reads instead of a scan of
        the whole index. That distinction is the difference between touching
        four kilobytes and touching 737 megabytes on a large container, and the
        table is a mapped file now, so untouched pages are pages that never
        have to exist.

        The ordering is a property of the builder rather than of the format, so
        it is *checked* rather than trusted: the rows either side of the span
        must fall outside it. A container that ever violates it falls back to
        the scan instead of being quietly mis-read.
        """
        table = self.table
        n = len(table)
        if n == 0:
            return (0, 0)

        def first_at_least(value: int) -> int:
            lo, hi = 0, n
            while lo < hi:
                mid = (lo + hi) // 2
                if int(table["level"][mid]) < value:
                    lo = mid + 1
                else:
                    hi = mid
            return lo

        start, stop = first_at_least(which), first_at_least(which + 1)
        if start > 0 and int(table["level"][start - 1]) >= which:
            return None
        if stop < n and int(table["level"][stop]) <= which:
            return None
        if stop > start and (int(table["level"][start]) != which
                             or int(table["level"][stop - 1]) != which):
            return None
        return (start, stop)

    def level(self, which: int) -> np.ndarray:
        """The ids of the chunks at level ``which``."""
        span = self._level_span(int(which))
        if span is None:
            return np.flatnonzero(self.table["level"] == which)
        return np.arange(span[0], span[1], dtype=np.int64)

    def children(self, chunk_id: int) -> np.ndarray:
        offsets, ids = self.tree
        return ids[offsets[int(chunk_id)]:offsets[int(chunk_id) + 1]]

    @property
    def roots(self) -> np.ndarray:
        """The top-level chunk ids, found once.

        The traversal starts here every frame, and it used to find them with
        ``flatnonzero(table["parent"] == -1)`` -- a scan of the whole index,
        per frame, for an answer that cannot change. Invisible at four thousand
        rows and the single largest per-frame cost at four million, which is
        the shape of every scaling fault in this file: correct, cheap, and
        proportional to the wrong thing.
        """
        cached = getattr(self, "_roots", None)
        if cached is None:
            written = self.meta.get("roots")
            if written is not None:
                self._roots = cached = np.asarray(written, dtype=np.int64)
                return cached
            top = int(self.table["level"][-1]) if len(self.table) else 0
            span = self._level_span(top)
            cached = None
            if span is not None:
                ids = np.arange(span[0], span[1], dtype=np.int64)
                # The top level is the root level only if none of it has a
                # parent. Cheap to confirm on a range that small.
                if ids.size and int(np.asarray(self.table["parent"][ids]).max()) < 0:
                    cached = ids
            if cached is None:
                cached = np.flatnonzero(np.asarray(self.table["parent"]) < 0)
            self._roots = cached
        return cached

    @property
    def tree(self) -> tuple[np.ndarray, np.ndarray]:
        """The level tree as CSR ``(offsets, ids)``, built once per open.

        A per-frame traversal asks for a chunk's children thousands of times;
        answering each with a scan over the table is quadratic in the number of
        chunks, and at 61k chunks that is the frame. Built here instead: one
        counting sort over the parent column.
        """
        cached = getattr(self, "_tree", None)
        if cached is not None:
            return cached
        parent = np.asarray(self.table["parent"], dtype=np.int64)
        n = parent.shape[0]
        counts = np.zeros(n + 1, dtype=np.int64)
        has_parent = parent >= 0
        np.add.at(counts, parent[has_parent] + 1, 1)
        offsets = np.cumsum(counts)
        # A counting sort, done as a sort. The loop this replaces ran once per
        # chunk in Python: fine at four thousand, four seconds at four million,
        # and the index has to open before the first frame can be drawn.
        children = np.flatnonzero(has_parent)
        ids = children[np.argsort(parent[children], kind="stable")]
        self._tree = (offsets, ids)
        return self._tree

    def close(self) -> None:
        self.reader.close()


class ChunkResidency:
    """LRU byte-budget residency over the mapped container.

    The frame loop asks :meth:`rows` for chunk ids; this class decides what
    stays, what goes, and hands back the raw bytes. Nothing here is numpy: the
    container is memory-mapped once, a chunk is a slice of that mapping, and
    the bytes are exactly what the GPU consumes. The browser swaps the slice
    for a `Range` fetch of the same two numbers and changes nothing else.
    """

    def __init__(self, index: ChmIndex, budget_bytes: int):
        self.index = index
        self.budget = int(budget_bytes)
        self._resident: dict[int, tuple[int, int]] = {}
        self._lru: list[int] = []
        self._bytes = 0
        self.stats = {"hits": 0, "loads": 0, "evictions": 0}

    @property
    def resident_bytes(self) -> int:
        return self._bytes

    def rows(self, chunk_id: int) -> memoryview:
        """The chunk's raw 16-byte rows, resident within the budget."""
        # **Keyed by payload offset, not chunk id.** An instanced container
        # has many index rows naming the same bytes at different placements;
        # caching per chunk would hold one copy per placement and undo the
        # saving exactly where it is largest.
        row = self.index.table[int(chunk_id)]
        span = (int(row["offset"]), int(row["nbytes"]))
        kind = int(row["kind"])
        chunk_id = span[0]
        held = self._resident.get(chunk_id)
        if held is not None:
            self.stats["hits"] += 1
            self._lru.remove(chunk_id)
            self._lru.append(chunk_id)
            return held[1]

        payload = self._slice(span, kind)
        # The budget counts what is *held*, which after a decode is the rows
        # rather than the compressed bytes -- charging the smaller number would
        # let the cache quietly grow past its ceiling by the codec's ratio.
        self._resident[chunk_id] = ((span[0], len(payload)), payload)
        self._lru.append(chunk_id)
        self._bytes += len(payload)
        self.stats["loads"] += 1
        while self._bytes > self.budget and len(self._lru) > 1:
            evicted = self._lru.pop(0)
            self._bytes -= self._resident.pop(evicted)[0][1]
            self.stats["evictions"] += 1
        return payload

    def _slice(self, span: tuple[int, int], kind: int = 0):
        """The chunk's bytes, **kept** rather than re-derived.

        This used to store the span and re-slice the mapping on every hit,
        which is free against an mmap and catastrophic against anything else:
        over a byte-range transport it re-fetched the payload once per frame
        per chunk, and a zoom that should have pulled ~90 MB pulled 427 of a
        503 MB container. The cache has a byte budget, so it should hold
        bytes.

        Still zero-copy on the mapped path -- a memoryview slice of the
        mapping is what gets held.
        """
        offset, nbytes = span
        raw = self.index.reader.view[offset:offset + nbytes]
        # **Decompressed once, on the way in.** Residency is the right place
        # for it: a chunk is decoded when it becomes resident and reused from
        # the cache for every frame it stays, so the codec is paid per chunk-in
        # and never per frame. Doing it in the frame loop instead would put
        # ~870 MB/s in the path of bytes that were already sitting in memory.
        codec = self.index.meta.get("codec", CODEC_NONE)
        if not codec:
            return raw
        return _unpack_payload(
            raw, CHUNK_GAUSS_ROW if kind == ROW_GAUSS else CHUNK_ROW, codec)

    def anchor_uniform(self, chunk_id: int, camera_target_f64) -> tuple[np.ndarray, float]:
        """The chunk's (anchor, pos_scale) with the camera target subtracted.

        The subtraction happens in float64 here -- the Phase A rule: precision
        depends on distance from the camera, never on where the structure sits
        in the world.
        """
        row = self.index.table[int(chunk_id)]
        anchor = np.asarray(row["anchor"], dtype=np.float64) - np.asarray(
            camera_target_f64, dtype=np.float64
        )
        return anchor, float(row["pos_scale"])

    def radius_range(self, chunk_id: int) -> tuple[float, float]:
        row = self.index.table[int(chunk_id)]
        return float(row["r_min"]), float(row["r_max"])

    def sidecar(self, chunk_id: int) -> Optional[np.ndarray]:
        """The chunk's identity rows -- read only when a pick asks."""
        uid = int(self.index.table[int(chunk_id)]["sidecar"])
        if uid < 0:
            return None
        obj = self.index.reader.find(f"chm.side.{int(chunk_id)}")
        if obj is None:
            return None
        return np.load(io.BytesIO(bytes(self.index.reader.data(obj))), allow_pickle=False)

    def close(self) -> None:
        self._resident.clear()
        self._lru.clear()
        self._bytes = 0


_SCENE_VECTOR_FIELDS = frozenset(("bounds", "center", "anchor"))
_SCENE_SCALE_FIELDS = frozenset(
    ("radius", "pos_scale", "r_min", "r_max", "bead")
)


def _scene_field(values, name: str, origin: np.ndarray, scale: float):
    """Transform one index field from file-world into viewer coordinates."""
    array = np.asarray(values)
    if name == "bounds":
        both = np.concatenate([origin, origin])
        return (array.astype(np.float64, copy=False) - both) * scale
    if name in ("center", "anchor"):
        return (array.astype(np.float64, copy=False) - origin) * scale
    if name in _SCENE_SCALE_FIELDS:
        return array.astype(np.float64, copy=False) * scale
    return values


class _SceneIndexField:
    """One lazily transformed spatial column of a mapped chunk index."""

    def __init__(self, raw, name: str, origin: np.ndarray, scale: float):
        self._raw = raw
        self._name = name
        self._origin = origin
        self._scale = scale

    def __len__(self):
        return len(self._raw)

    @property
    def shape(self):
        return self._raw.shape

    def __getitem__(self, key):
        return _scene_field(
            self._raw[key], self._name, self._origin, self._scale
        )

    def __array__(self, dtype=None, copy=None):
        transformed = _scene_field(
            self._raw, self._name, self._origin, self._scale
        )
        return np.asarray(transformed, dtype=dtype)


class _SceneIndexTable:
    """Structured-index facade that transforms only requested spatial rows."""

    def __init__(self, raw: np.ndarray, origin: np.ndarray, scale: float):
        self._raw = raw
        self._origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self._scale = float(scale)

    def __len__(self):
        return len(self._raw)

    @property
    def shape(self):
        return self._raw.shape

    @property
    def dtype(self):
        return self._raw.dtype

    def __getitem__(self, key):
        if isinstance(key, str):
            raw_field = self._raw[key]
            if key in _SCENE_VECTOR_FIELDS or key in _SCENE_SCALE_FIELDS:
                return _SceneIndexField(
                    raw_field, key, self._origin, self._scale
                )
            return raw_field

        rows = self._raw[key].copy()
        names = rows.dtype.names or ()
        for name in _SCENE_VECTOR_FIELDS | _SCENE_SCALE_FIELDS:
            if name in names:
                rows[name] = _scene_field(
                    rows[name], name, self._origin, self._scale
                )
        return rows


@dataclass
class ContainerView:
    """A container placed in a scene: the index, its residency, the LOD rule.

    This is the object a renderer draws. It answers one question per frame --
    *which chunks, at which level* -- from the index alone, and then hands out
    the bytes for each of them. Nothing here reads geometry to decide what
    geometry to read, so the per-frame cost tracks what is **on screen**, not
    what is in the file.
    """

    index: ChmIndex
    residency: ChunkResidency
    #: Bead size, in pixels, at which a chunk hands over to its children --
    #: the *quality* knob, and the one the frame time is steered with. Small is
    #: fine detail: a level changes when its beads are this big, so at 4 the
    #: change is a few pixels of a few spheres and nobody sees it (measured:
    #: 1.05x an ordinary frame's pixel change at 8, 1.64x at 24).
    #:
    #: It **starts at the ceiling** and is walked down by :meth:`note_frame`.
    #: Starting where it settles would be nicer for one frame and awful for the
    #: first one: opening the demo container at 4 asked for 7M atoms before
    #: anything had been measured, and that frame took 1.3 seconds.
    detail_px: float = 12.0
    #: What one frame should cost. :meth:`note_frame` walks ``detail_px``
    #: towards it -- coarser when frames run long, finer when they do not --
    #: because there is no static setting that is right in two places:
    #: measured on the demo container, an unbounded cut is 30 ms looking at the
    #: whole model and 200 ms from inside it.
    #: 16 ms is 60 fps, and the steering aims there rather than at a rate that
    #: merely looks smooth in a still.
    target_frame_ms: float = 16.0
    #: Steer at all? Off pins ``detail_px`` where it was set, which is what a
    #: measurement wants.
    adaptive: bool = True
    #: The range the steering may use.
    #: The range the steering may use. The ceiling is 16 and not higher for a
    #: measured reason: past it a stand-in is large enough that the frame is
    #: bound by the pixels it covers, so coarsening *costs* time. See
    #: `stream.chunk_selection`'s ``max_bead_px``.
    #: The range the steering may use, and the ceiling is the interesting end.
    #:
    #: Frame cost against detail is **U-shaped**, not monotonic: too fine is
    #: many primitives, too coarse is few enormous ones with the overdraw that
    #: implies. Measured on a spine head at 480x340 -- 29 ms at 2 px, 26 at 4,
    #: **13 at 8**, 15 at 16 with a worst frame of 168 ms. A controller that
    #: only knows "slow, so coarsen" walks up the far side of that curve and
    #: stays there; this ceiling is what stops it, and it sits near the floor of
    #: the U rather than at the largest stand-in the traversal would allow.
    #: **Ceiling raised from 12 to 24**, and the old value was measured on a
    #: frame that no longer exists. It was set when coarsening *cost* time --
    #: a stand-in was fewer primitives but more pixels, and the frame was
    #: bound by pixels, so the U-shape bottomed out near 8-13. Occlusion
    #: culling and sub-chunk slicing then made the frame bound by *primitives*,
    #: and a stand-in is one primitive standing for eight, so the trade
    #: inverted. Measured at 1000 A: threshold 12 draws 3.79 M atoms in 68 ms,
    #: threshold 24 draws 0.43 M in **15 ms**, and the two frames are
    #: pixel-identical (mean channel difference 0.00, not one pixel differing
    #: by more than 16, against a threshold-6 reference). Nine times the
    #: geometry for no pixels.
    #:
    #: 48 is still identical at 1000 A but costs 15% of pixels at 300, and 96
    #: costs 83%, so the ceiling sits at 24 rather than higher.
    detail_range: tuple = (1.5, 40.0)
    #: The largest a stand-in may be drawn, in pixels -- and the setting that
    #: actually decides how deep the traversal goes. ``detail_px`` cannot
    #: coarsen past it, which is why sweeping ``detail_px`` from 12 to 32
    #: changes the atom count by exactly nothing. See `stream.chunk_selection`.
    #: The traversal threshold is ``min(detail_px, max_bead_px)``, so this is a
    #: second ceiling on the same decision -- and while the two disagreed, the
    #: lower one silently won. Sweeping either alone therefore changed the atom
    #: count by exactly nothing, twice, which is worth remembering before
    #: reading any sweep of one of them.
    max_bead_px: float = 24.0
    #: How wide the cross-fade between a chunk and its children is, as a
    #: **multiple** of the threshold: a chunk fades out over bead sizes from
    #: ``detail_px`` to ``fade_band * detail_px`` while its children fade in,
    #: with complementary weights applied to opacity, so a level change is a
    #: dissolve rather than a switch.
    #:
    #: This had no value here at all, so `chunk_selection`'s default of 1.0
    #: applied -- and 1.0 is a band of zero width. Every transition was a hard
    #: switch, which is what the flat plateaus where a coarse chunk meets a fine
    #: one are, and what pops when the camera moves.
    #:
    #: **Off by default (1.0 is a band of zero width), because neither way of
    #: spending it is correct yet.**
    #:
    #: Weighting *alpha* and blending is right for one translucent surface and
    #: wrong for a hundred thousand opaque spheres: every layer blends again,
    #: the model washes out, and the result depends on submission order, so it
    #: smears as the camera turns.
    #:
    #: Spending it as *stochastic coverage* -- keep or discard the fragment on
    #: a screen-space hash -- fixes all of that and introduces something worse.
    #: The interval arithmetic partitions [0, 1) between a chunk and its
    #: children, which is exact only if the two cover the same pixels. They do
    #: not: a 31 A Gaussian and the 7 A atoms it stands for have different
    #: silhouettes, so where the parent is discarded and no child covers that
    #: pixel, the background shows. On the mushroom membrane that took the
    #: fraction of near-white pixels from **76.3% to 60.6%** -- the coloured
    #: interior visible straight through a lipid bilayer, and different pixels
    #: dropping as the camera turns, which reads as things popping in and out.
    #:
    #: What actually fixed the popping was the **ladder**: 35:1 a level down to
    #: ~8:1 (see `_level_shift`). A dissolve on top of that needs the two
    #: levels to agree on coverage first -- a depth-aware or object-space
    #: dither, or drawing the parent only where no child does.
    fade_band: float = 1.0
    #: What one frame's cut may name, in bytes: a **memory** guard, not a
    #: frame-time one. Using it as the latter was a mistake worth recording --
    #: it makes the traversal stop descending, and an undescended chunk close
    #: to the camera is a hundred beads sixty pixels wide, which measured
    #: *three times slower* than the level below it at the same atom count.
    #: Coarser is not cheaper up close; only fewer pixels are.
    budget_bytes: int = 192 << 20
    #: Filled by :meth:`select`: visited/culled/bytes/atoms/levels/fading.
    stats: dict = field(default_factory=dict)
    #: Filled by :meth:`select`, ``(N, 2)`` in the same order as the chunks:
    #: the fraction of the pixels each chunk claims, and where its slice of the
    #: dither range starts.
    #:
    #: **Coverage, not opacity.** A chunk mid-handover used to be drawn at
    #: ``alpha = weight`` and alpha-blended, which is right for one translucent
    #: surface and wrong for a hundred thousand opaque spheres: every layer of
    #: the cloud blends again, the result depends on the order they were
    #: submitted in, and the model turns into coloured mush that smears and
    #: shimmers as it rotates. A stochastic dither instead -- keep or discard
    #: the whole fragment on a screen-space hash -- leaves every sphere opaque,
    #: lets the depth test do the compositing, and does not care about order.
    #: The interval is what makes it exact rather than approximate: parent and
    #: children partition ``[0, 1)`` between them, so no pixel is claimed twice
    #: and none is left to the background.
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    #: Per-chunk slice boxes, built on first use; see :meth:`subchunks`.
    #: Keyed by chunk id and never invalidated -- a chunk's rows are immutable
    #: bytes in a mapped file, so the boxes computed from them cannot go stale.
    _subchunk_cache: dict = field(default_factory=dict)
    #: Raw-world origin shared with ordinary viewer objects.  Container files
    #: stay in their physical units; this view is where they enter the same
    #: centred/scaled coordinate frame as a loaded structure.
    scene_origin: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64), repr=False
    )
    #: Scene units per container world unit (Angstrom for shipped containers).
    scene_scale: float = 1.0
    _scene_table: object | None = field(default=None, init=False, repr=False)

    @classmethod
    def open(cls, path, *, budget_bytes: Optional[int] = None,
             detail_px: Optional[float] = None,
             resident_bytes: Optional[int] = None) -> "ContainerView":
        index = ChmIndex.open(path)
        # **Residency has to be at least what the traversal may select**, and
        # it defaulted to 16 MB while `budget_bytes` let a frame name 192 --
        # so the cut did not fit in the cache it was read through, and every
        # frame evicted chunks the next frame asked for again. Measured on a
        # fly-through from 5000 A to 60 and back: 14,688 loads against 1,684
        # hits, a 10% hit rate, 14,578 evictions, and half the frames over
        # 33 ms with a worst of 283. Not a tuning choice -- two budgets that
        # had to agree and did not.
        residency = ChunkResidency(
            index,
            int(budget_bytes if budget_bytes is not None else cls.budget_bytes)
            if resident_bytes is None else int(resident_bytes),
        )
        return cls(
            index=index, residency=residency,
            **({} if budget_bytes is None else {"budget_bytes": int(budget_bytes)}),
            # Asking for a detail level *pins* it: a caller who names a number
            # wants that number, not one the controller drifts away from. (One
            # default, on the field -- a second one here silently outranked it,
            # and every container opened this way was drawn from beads six
            # times coarser than the class said it used.)
            **({} if detail_px is None
               else {"detail_px": float(detail_px), "adaptive": False}),
        )

    def set_scene_transform(self, origin, scale: float) -> None:
        """Place raw container coordinates in the viewer's object frame.

        Ordinary structures are stored as ``(world - raw_center) * scale``.
        A streamed container has to use that exact transform as well: keeping
        its index in raw Angstrom while a model is centred and scaled makes a
        correctly registered pair draw at different positions and sizes.

        The file-backed index remains immutable.  Only its small eager table is
        transformed, lazily, and payload rows keep their zero-copy layout.
        """
        centre = np.asarray(origin, dtype=np.float64).reshape(3)
        factor = float(scale)
        if not np.isfinite(centre).all():
            raise ValueError("container scene origin must be finite")
        if not np.isfinite(factor) or factor <= 0.0:
            raise ValueError("container scene scale must be positive and finite")
        if np.array_equal(centre, self.scene_origin) and factor == self.scene_scale:
            return
        self.scene_origin = centre.copy()
        self.scene_scale = factor
        self._scene_table = None
        self._subchunk_cache.clear()

    @property
    def scene_table(self):
        """The chunk index in centred, scaled viewer coordinates.

        This is a lazy view, not a copy.  Production indexes can be hundreds
        of megabytes and are deliberately mmap-backed; committing a second
        full table merely to adjust its spatial columns would defeat the
        container's bounded-memory contract.  Spatial fields are transformed
        only for the rows a traversal or draw actually asks for.
        """
        cached = self._scene_table
        if cached is not None:
            return cached
        raw = self.index.table
        origin = np.asarray(self.scene_origin, dtype=np.float64).reshape(3)
        scale = float(self.scene_scale)
        if scale == 1.0 and not np.any(origin):
            self._scene_table = raw
            return raw
        table = _SceneIndexTable(raw, origin, scale)
        self._scene_table = table
        return table

    def select(self, mvp, view, proj_scale: float, anchor=None,
               occlusion=None) -> np.ndarray:
        """The chunk ids to draw, coarsest level that still looks right.

        ``anchor`` is the scene anchor the camera matrices were built around
        (the renderer passes its own); the traversal moves the index's bounds
        into that frame in float64, exactly as :meth:`chunk_uniform` does for
        the draw.
        """
        from .stream import chunk_selection  # noqa: PLC0415 -- keeps import cycles out

        offsets, ids = self.index.tree
        chosen, self.weight, self.stats = chunk_selection(
            self.scene_table, offsets, ids, mvp, view,
            proj_scale=proj_scale, detail_px=self.detail_px,
            budget_bytes=self.budget_bytes, anchor=anchor,
            max_bead_px=self.max_bead_px, fade_band=self.fade_band,
            occlusion=occlusion,
            roots=self.index.roots,
        )
        return chosen

    def plan_cut(self, mvp, view, proj_scale: float, anchor=None, occlusion=None):
        """What the GPU cut chooses among this frame.

        :func:`chimol.render.nanite.container.plan`: the walk :meth:`select`
        makes, planning every chunk it passes through, with the cut it implies
        for this camera (``Plan.drawn``) -- the chunks :meth:`select` returns.
        """
        from .nanite import container as nanite_container  # noqa: PLC0415

        offsets, ids = self.index.tree
        planned = nanite_container.plan(
            self.scene_table, offsets, ids, mvp, view, proj_scale=proj_scale,
            threshold=min(float(self.detail_px), float(self.max_bead_px)),
            budget_bytes=self.budget_bytes, anchor=anchor, occlusion=occlusion,
            roots=self.index.roots)
        self.stats = planned.stats
        self.weight = np.ones((int(planned.drawn.sum()), 2))
        self.weight[:, 1] = 0.0
        return planned

    def note_frame(self, seconds: float) -> None:
        """Report what the last frame cost; steer ``detail_px`` towards target.

        **A hill climb, not a ramp.** Frame cost against detail is U-shaped --
        too fine is a great many primitives, too coarse is a few enormous ones
        and the overdraw that implies (measured on a spine head: 29 ms at 2 px,
        26 at 4, 13 at 8, 15 at 16). A controller that answers a slow frame by
        coarsening walks up the far side of that curve and stays there, which
        is how a fly-in came to draw level 2 at atomic range at 12 fps. So when
        a move fails to help, the next one goes the other way.

        Bounded at both ends, and the ceiling sits near the floor of the U
        rather than at the largest stand-in the traversal would allow.
        """
        if not self.adaptive or seconds <= 0.0 or seconds > 2.0:
            return
        # On the average of the last few frames, not the last one: a single
        # frame of a rotation is wildly uneven -- an unlucky angle costs four
        # times a lucky one -- and steering on it makes the controller chase
        # noise instead of the trend.
        history = (getattr(self, "_recent", []) + [seconds * 1000.0])[-4:]
        self._recent = history
        if len(history) < 3:
            return
        milliseconds = float(sum(history) / len(history))
        target = float(self.target_frame_ms)
        low, high = self.detail_range
        direction = 1.0

        # Monotonic, because the traversal's cap on stand-in size makes it so.
        # Cost against detail is U-shaped when a coarse level may draw
        # sixteen-pixel blobs -- coarsening then *adds* fragments, and a
        # controller that only knows "slow, so coarsen" climbs the wrong side
        # and stays. With stand-ins held to a few pixels the far side of that
        # curve is out of reach, cost tracks the number of primitives, and
        # coarsening is cheaper again.
        if milliseconds > target * 1.15:
            self.detail_px = min(float(high), self.detail_px * 1.2)
        elif milliseconds < target * 0.7:
            self.detail_px = max(float(low), self.detail_px * 0.95)
        self._steer = direction
        self._last_frame_ms = milliseconds

    def rows(self, chunk_id: int) -> memoryview:
        return self.residency.rows(chunk_id)

    #: How many contiguous slices a chunk is cut into for near-field culling.
    #: The rows inside a chunk are in Morton order, so a run of them is a
    #: compact box rather than a scatter -- which is the whole reason a slice
    #: can be culled at all. 16 is a compromise: finer culling against more
    #: draw calls, and the calls are what the CPU pays.
    SUBCHUNKS = 64
    #: Fewest atoms a run may hold. The bound is draw calls, not memory: a run
    #: is one more `draw`, and past a few thousand a frame the CPU costs more
    #: than the fragments the culling saves.
    SUBCHUNK_MIN = 64

    def subchunks(self, chunk_id: int, scene_anchor) -> tuple[np.ndarray, np.ndarray]:
        """Boxes and instance ranges for one chunk's slices.

        Why a chunk is not small enough
        -------------------------------
        A chunk is 8192 atoms in something like a 40 A box. Seen from inside a
        cell that box is *wider than the window*, and the frame draws all 8192
        of its atoms at a hundred pixels each to show the thirty of them that
        face the camera. Neither the frustum test nor the occlusion test can
        help, because both are asked about the box, and the box is on screen
        and in front.

        Cutting the chunk into runs and asking about each run separately is the
        cheapest possible answer: the rows are already Morton-ordered, so run
        *i* is a compact region of space, and an instanced draw can start at
        any offset -- so a run costs one more ``draw`` and no upload, no
        re-packing and no change to the file format.

        Returns
        -------
        tuple
            ``(bounds, ranges)``: ``(n, 6)`` world-space min/max relative to
            ``scene_anchor``, and ``(n, 2)`` ``(first, count)`` instance runs.
            :meth:`subchunk_boxes` additionally returns the coarse tier.
        """
        bounds, ranges = self.subchunk_boxes(chunk_id)[:2]
        offset = np.asarray(scene_anchor, dtype=np.float64)
        return bounds - np.concatenate([offset, offset]), ranges

    def subchunk_boxes(self, chunk_id: int) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`subchunks` without the anchor subtraction, straight from cache.

        The caller that batches many chunks together subtracts once for the
        whole batch instead of once per chunk, which is the difference between
        a few hundred small array allocations a frame and none.
        """
        chunk_id = int(chunk_id)
        cached = self._subchunk_cache.get(chunk_id)
        if cached is None:
            row = self.scene_table[chunk_id]
            rows = np.frombuffer(self.rows(chunk_id), dtype=CHUNK_ROW)
            count = int(row["count"])
            rows = rows[:count]
            # **A power of eight**, because the rows are in Morton order and
            # that is where a Morton curve splits into *cubes*. Any other
            # count cuts it into slabs -- 32 runs of an 8192-atom chunk are
            # eight octants each sliced four ways along one axis, so each box
            # is four times longer than it is wide and bounds four times the
            # empty space it needs to. The test is only as good as the box.
            parts = 1
            while (parts * 8 <= self.SUBCHUNKS
                   and count // (parts * 8) >= self.SUBCHUNK_MIN):
                parts *= 8
            edges = np.linspace(0, count, parts + 1).astype(np.int64)
            dpos = rows["dpos"][:, :3].astype(np.float64)
            # The radius has to be in the box: a slice's atoms stick out of the
            # hull of their centres by up to r_max, and a box that clips them
            # culls a sphere whose visible cap is on screen.
            reach = float(row["r_max"])
            scale = float(row["pos_scale"])
            lo = np.stack([dpos[a:b].min(axis=0) for a, b in zip(edges[:-1], edges[1:])])
            hi = np.stack([dpos[a:b].max(axis=0) for a, b in zip(edges[:-1], edges[1:])])
            anchor = np.asarray(row["anchor"], dtype=np.float64)
            lo = lo * scale + anchor - reach
            hi = hi * scale + anchor + reach
            ranges = np.stack([edges[:-1], edges[1:] - edges[:-1]], axis=1)
            boxes = np.concatenate([lo, hi], axis=1)
            # A second, coarser tier: groups of eight consecutive runs, which
            # on a Morton curve is the octant one level up. The cull tests
            # these first and only opens the ones that survive, so a buried
            # octant costs one box instead of eight. Without it the frame
            # tested every run of every chunk flat -- seven thousand boxes,
            # and the single largest CPU cost left in the frame.
            group = 8 if parts >= 8 else parts
            folded = boxes.reshape(-1, group, 6)
            coarse = np.concatenate(
                [folded[:, :, :3].min(axis=1), folded[:, :, 3:].max(axis=1)], axis=1
            )
            cached = (boxes, ranges.astype(np.int64), coarse, group)
            self._subchunk_cache[chunk_id] = cached
        return cached

    def chunk_uniform(self, chunk_id: int, scene_anchor) -> tuple[np.ndarray, float, float, float]:
        """``(anchor, pos_scale, r_min, r_span)`` for one chunk's draw.

        The anchor is subtracted from the scene's own anchor **in float64**
        before it is cast for the uniform -- PRD-103 Phase A, the rule that
        makes an atom 6x10^5 A from the origin as precise as one at it.
        """
        row = self.scene_table[int(chunk_id)]
        anchor = np.asarray(row["anchor"], dtype=np.float64) - np.asarray(
            scene_anchor, dtype=np.float64
        )
        return (anchor.astype(np.float32), float(row["pos_scale"]),
                float(row["r_min"]), float(row["r_max"]) - float(row["r_min"]))

    @property
    def center(self) -> np.ndarray:
        lo, hi = np.asarray(self.index.meta["world_bounds"], dtype=np.float64)
        return ((lo + hi) * 0.5 - self.scene_origin) * self.scene_scale

    @property
    def radius(self) -> float:
        lo, hi = np.asarray(self.index.meta["world_bounds"], dtype=np.float64)
        return float(np.linalg.norm(hi - lo) * 0.5 * self.scene_scale)

    def close(self) -> None:
        self.residency.close()
        self.index.close()


def decode_rows(rows: np.ndarray, row_index: np.ndarray) -> dict:
    """Decode packed rows back to world floats -- the shader's arithmetic.

    The render path never calls this (the GPU decodes); it is what a test, a
    pick or a CPU-side tool uses to ask what a chunk actually holds.
    """
    anchor = np.asarray(row_index["anchor"], dtype=np.float64)
    scale = float(row_index["pos_scale"])
    r_min = float(row_index["r_min"])
    r_max = float(row_index["r_max"])
    xyz = anchor + rows["dpos"][:, :3].astype(np.float64) * scale
    radii = r_min + rows["dpos"][:, 3].astype(np.float64) / 32767.0 * (r_max - r_min)
    return {
        "xyz": xyz,
        "radii": radii,
        "rgba": rows["rgba"].astype(np.float64) / 255.0,
        # Both derived rather than stored, and both exactly what the field
        # always held: occlusion was the constant 1.0, `local_id` the index.
        "occlusion": np.ones(len(rows), dtype=np.float64),
        "local_id": np.arange(len(rows), dtype=np.int64),
    }


__all__ = [
    "CHM_VERSION",
    "CHM_SUFFIX",
    "SMLM_SUFFIX",
    "default_codec",
    "codec_for",
    "probe_read_mbps",
    "CHUNK_ATOMS",
    "CHUNK_ROW",
    "INDEX_ROW",
    "PARENT_FANOUT",
    "build_chm",
    "build_smlm",
    "container_path",
    "decode_rows",
    "ChmIndex",
    "ChunkResidency",
    "ContainerView",
]
