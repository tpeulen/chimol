"""The `.tomo.pto` volume container: tiles, mip levels, windowed residency.

Why this exists
---------------
:class:`~chimol.core.model.volume.VolumeGrid` holds a map in memory, which is
right up to a few hundred megavoxels and wrong for a cryo-ET reconstruction:
those run to tens of gigabytes, and the only thing that can hold one is the
disk it is already on. This module is the volume counterpart of the
`.chm.pto` atom container (`render/chm.py`) on the **same envelope**
(``render/pto.py``): one file, payloads 8-byte aligned so a mapping slices
them without copying, every tile addressed by an absolute ``(offset, nbytes)``
so the browser's ``Range`` fetch is the same two numbers.

The profile in one table:

===================  ==============  =========  ================================
object name          kind            encoding   payload
===================  ==============  =========  ================================
``vol.meta``         ``vol.meta``    ``json``   shape, placement, stats, levels
``vol.index``        ``vol.index``   ``npy``    the tile table, one row per tile
``vol.L<l>.<uid>``   ``vol.tile``    ``f32``    float32 tiles, Morton-ordered
===================  ==============  =========  ================================

Design decisions, each measured or inherited:

* **Tiles of 64³ float32 (256 KB).** Small enough that a slice through the
  volume touches a bounded number of payloads and that one tile is one `Range`
  request; large enough that the index stays small -- a 4096³ tomogram is a
  million tiles at 16³ and 4k tiles at 64³, and the million-row index cost
  more to walk than the tiles cost to read.
* **A mip ladder built at convert time, not on the fly.** Binning at load
  time rescans the file (ChimeraX's strided reads) or caps interactivity to
  one resolution; a level is a contiguous run of tiles the camera can ask
  for directly.
* **The levels are honest box filters**: level *l* averages 2x2x2 of level
  *l-1*, so a level is the same field low-passed, which is what a transfer
  function and a contour both want.
* **Stats travel in ``vol.meta``** (a strided sample's range and histogram),
  so the panel and the default levels cost nothing at open, whatever the
  file weighs.

What this module does *not* do: draw. The GPU side (3-D texture bricks,
slice planes, raymarch) lives in ``render/wgpu_backend.py`` and
``render/wgsl/``, and speaks to this through :class:`VolView`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .cluster import _morton_keys
from .pto import PtoObject, PtoReader, PtoWriter

#: Container format version. Bump on any layout change to the index columns
#: or the meta schema -- readers refuse *newer* files they cannot know, and
#: translate older ones (v1 = a single implicit channel and timepoint).
VOL_VERSION = 2

#: The profile suffix. `.pto` is the container; `.tomo` says which profile is
#: inside, the way `.chm.pto` does for structures.
VOL_SUFFIX = ".tomo.pto"

#: Voxels along a tile edge. 64³ float32 = 256 KB.
TILE = 64

NAME_META = "vol.meta"
NAME_INDEX = "vol.index"
KIND_META = "vol.meta"
KIND_INDEX = "vol.index"
KIND_TILE = "vol.tile"
ENCODING_TILE = "f16"

#: One index row per tile: everything residency and the draw ask of a tile
#: they have not read. `channel`/`time` are the v2 axes: a
#: multi-channel or time-series container is one file whose tiles address
#: ``(c, t, level, ijk)`` -- a channel's tiles are contiguous in the repack
#: order, so switching is a seek, not a re-read.
VOL_INDEX_ROW = np.dtype([
    ("level", "<i2"),
    ("ijk", "<i2", (3,)),     # tile coordinates at its level
    ("channel", "<u2"),       # v2: which channel (0 when the file has one)
    ("time", "<u2"),          # v2: which timepoint (0 when the file has one)
    ("origin", "<i8", (3,)),  # first voxel of the tile, at its level
    ("shape", "<i2", (3,)),   # tile extent (partial at the edges)
    ("uid", "<u8"),           # the PTO object's FileUID
    ("offset", "<i8"),        # payload, absolute in the file
    ("nbytes", "<i8"),
])

#: The v1 row, without the channel/time axes; readers translate it.
VOL_INDEX_ROW_V1 = np.dtype([
    ("level", "<i2"),
    ("ijk", "<i2", (3,)),
    ("origin", "<i8", (3,)),
    ("shape", "<i2", (3,)),
    ("uid", "<u8"),
    ("offset", "<i8"),
    ("nbytes", "<i8"),
])


def volume_path(destination) -> Path:
    """``destination`` with the profile suffix, if it is not already there."""
    path = Path(destination)
    return path if path.name.endswith(VOL_SUFFIX) else \
        path.with_name(path.name + VOL_SUFFIX)


def _npy_bytes(array: np.ndarray) -> bytes:
    """A `.npy` payload: self-describing, and `np.load` reads it back."""
    import io

    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.ascontiguousarray(array),
                              allow_pickle=False)
    return buffer.getvalue()


def tile_grid(level_shape_) -> tuple:
    """Tiles along each axis for a level of ``level_shape_`` voxels."""
    return tuple(-(-int(n) // TILE) for n in level_shape_)


def level_count(shape) -> int:
    """How many levels the ladder holds: down to 1³, capped at 16."""
    top = max(int(n) for n in shape)
    levels = 1
    while top > 1 and levels < 16:
        top = (top + 1) // 2
        levels += 1
    return levels


def level_shape(shape, level: int) -> tuple:
    """Voxel counts of ``level`` (each axis halved per level, rounded up)."""
    shape = tuple(int(n) for n in shape)
    for _ in range(int(level)):
        shape = tuple((n + 1) // 2 for n in shape)
    return shape


def _box_mean(window: np.ndarray) -> np.ndarray:
    """The 2x2x2 block mean of a window (odd edges padded by the caller)."""
    nx, ny, nz = window.shape
    sx, sy, sz = nx // 2, ny // 2, nz // 2
    core = window[: 2 * sx, : 2 * sy, : 2 * sz]
    return core.reshape(sx, 2, sy, 2, sz, 2).mean(axis=(1, 3, 5))


def _morton_order(ijks: np.ndarray) -> np.ndarray:
    """Indices that put tile coordinates in Morton (Z) order."""
    if ijks.shape[0] <= 1:
        return np.arange(ijks.shape[0], dtype=np.int64)
    return np.argsort(_morton_keys(ijks.astype(np.float64)), kind="stable")


def build_volume(grid, destination, *, levels: Optional[int] = None,
                 source: str = "", units: str = "") -> Path:
    """Write a single-channel, single-time `<name>.tomo.pto` container.

    The one-everything case of :func:`build_volume_multi`; kept because
    every converter, test and demo calls it.
    """
    return build_volume_multi({"0:0": grid}, ["0"], destination,
                              levels=levels, source=source, units=units)


def build_volume_multi(grids, channel_names, destination, *,
                       levels: Optional[int] = None,
                       source: str = "", units: str = "") -> Path:
    """Write a `<name>.tomo.pto` container from named grids.

    Parameters
    ----------
    grids : dict
        ``"<channel>:<time>" -> Grid`` (int keys welcome; the string form is
        what a 5-D converter spells naturally). One Grid per (channel,
        timepoint); every one must agree on shape, origin and step -- a
        container is one world-space object, not a stack of different ones.
    channel_names : sequence of str
        The channels, in order; index ``c``'s grids are keyed ``c:t``.

    Streams tile by tile: the source is asked for one tile's window at a
    time, so a tomogram larger than memory converts at the cost of one tile.
    Level 0 reads the grid directly; each level above averages 2x2x2 of the
    level below, read back from the file being written (the chm builder's
    trick), so the ladder costs one region of memory whatever the depth.

    Per-channel stats are aggregated across the channel's timepoints and
    **frozen here** (a histogram merged over time, a range covering every
    timepoint): opening reads two objects by design, and re-scanning a
    time series for stats at open would unmake that.

    The finished file is repacked **coarsest first** with the directory at
    the head, exactly like a `.chm.pto`: a forward-only reader (a page on a
    cold cache) meets the meta, the index and the level a first frame draws
    before it meets the 90% that is level 0.
    """
    path = volume_path(destination)
    keyed = {tuple(int(v) for v in str(k).split(":")): g
             for k, g in grids.items()}
    n_channels = len(channel_names)
    n_t = 1 + max((t for (_c, t) in keyed), default=0)
    first = next(iter(keyed.values()))
    shape = tuple(int(n) for n in first.shape)
    for key, grid in keyed.items():
        if tuple(int(n) for n in grid.shape) != shape:
            raise ValueError(
                f"channel/time {key} shape {grid.shape} != {shape}; a "
                "container is one placement")
    if levels is None:
        levels = level_count(shape)
    levels = max(int(levels), 1)

    # Per-channel stats, aggregated across the channel's timepoints.
    channels_stats: dict[int, dict] = {}
    for c in range(n_channels):
        lows, highs, hists = [], [], []
        for t in range(n_t):
            grid = keyed.get((c, t))
            if grid is None:
                continue
            try:
                low, high, histogram = grid.sample_stats()
                hists.append(np.asarray(histogram, dtype=np.int64))
                lows.append(float(low))
                highs.append(float(high))
            except Exception:                   # pragma: no cover
                pass
        if hists:
            merged = np.sum(hists, axis=0)
            channels_stats[c] = {
                "value_range": [min(lows), max(highs)],
                "histogram": [int(v) for v in merged],
            }
        else:                                   # pragma: no cover
            channels_stats[c] = {"value_range": [0.0, 0.0],
                                 "histogram": [0] * 256}

    # (channel, time, level, i, j, k) -> the record needed to read it back.
    payloads: dict[tuple, dict] = {}
    scratch = path.with_name(path.name + ".building")
    try:
        with PtoWriter(scratch) as writer:

            def _emit(key: tuple, tile: np.ndarray) -> None:
                # Tiles store **half floats**: the GPU brick is half-float
                # anyway and a tomogram's 11-bit mantissa is far below f16's
                # precision, so this halves the file and the wire for free.
                c, t, level = key[0], key[1], key[2]
                obj = writer.add(f"vol.C{c}.T{t}.L{level}.{len(payloads)}",
                                 KIND_TILE,
                                 np.ascontiguousarray(tile, "<f2").tobytes(),
                                 encoding=ENCODING_TILE)
                payloads[(c, t, level, *key[3:])] = {
                    "shape": tuple(int(n) for n in tile.shape), "obj": obj}

            # Level 0, in Morton order so the file is a spatial walk.
            grid0 = tile_grid(shape)
            ijks = np.array([(i, j, k) for i in range(grid0[0])
                             for j in range(grid0[1])
                             for k in range(grid0[2])], dtype=np.int64)
            order = _morton_order(ijks)
            for c in range(n_channels):
                for t in range(n_t):
                    grid = keyed.get((c, t))
                    if grid is None:
                        continue
                    for o in order:
                        ijk = tuple(int(v) for v in ijks[o])
                        origin = tuple(ijk[a] * TILE for a in range(3))
                        extent = tuple(
                            min(TILE, shape[a] - origin[a]) for a in range(3))
                        _emit((c, t, 0, *ijk),
                              grid.read_region(origin, extent, (1, 1, 1)))

            # The ladder: each level from the payloads of the one below.
            live = {(c, t) for (c, t, _level, *_ijk) in payloads}
            for level in range(1, levels):
                lshape = level_shape(shape, level)
                pshape = level_shape(shape, level - 1)
                gshape = tile_grid(lshape)
                ijks = np.array([(i, j, k) for i in range(gshape[0])
                                 for j in range(gshape[1])
                                 for k in range(gshape[2])], dtype=np.int64)
                for c in range(n_channels):
                    for t in range(n_t):
                        if (c, t) not in live:
                            continue
                        for o in _morton_order(ijks):
                            ijk = tuple(int(v) for v in ijks[o])
                            lo = tuple(ijk[a] * TILE for a in range(3))
                            hi = tuple(min(lo[a] + TILE, lshape[a])
                                       for a in range(3))
                            # The voxels of the level below this tile covers.
                            plo = tuple(2 * lo[a] for a in range(3))
                            phi = tuple(min(2 * hi[a], pshape[a])
                                        for a in range(3))
                            region = np.empty(
                                tuple(phi[a] - plo[a] for a in range(3)),
                                dtype="<f4")
                            pt = tile_grid(pshape)
                            for pi in range(plo[0] // TILE,
                                            -(-(phi[0]) // TILE)):
                                for pj in range(plo[1] // TILE,
                                                -(-(phi[1]) // TILE)):
                                    for pk in range(plo[2] // TILE,
                                                    -(-(phi[2]) // TILE)):
                                        if (pi >= pt[0] or pj >= pt[1]
                                                or pk >= pt[2]):
                                            continue
                                        record = payloads.get(
                                            (c, t, level - 1, pi, pj, pk))
                                        if record is None:
                                            continue
                                        tile = _read_back(
                                            writer, record["obj"],
                                            record["shape"])
                                        ts = record["shape"]
                                        tlo = tuple(p * TILE
                                                    for p in (pi, pj, pk))
                                        a0 = tuple(max(plo[a], tlo[a])
                                                   for a in range(3))
                                        a1 = tuple(
                                            min(phi[a], tlo[a] + ts[a])
                                            for a in range(3))
                                        if any(a1[a] <= a0[a]
                                               for a in range(3)):
                                            continue
                                        src = tuple(
                                            slice(a0[a] - tlo[a],
                                                  a1[a] - tlo[a])
                                            for a in range(3))
                                        dst = tuple(
                                            slice(a0[a] - plo[a],
                                                  a1[a] - plo[a])
                                            for a in range(3))
                                        region[dst] = tile[src]
                            # Odd edges: pad by edge replication.
                            pads = tuple((0, region.shape[a] % 2)
                                         for a in range(3))
                            if any(pads[a][1] for a in range(3)):
                                region = np.pad(region, pads, mode="edge")
                            _emit((c, t, level, *ijk),
                                  _box_mean(region))

        path = _repack_coarse_first(
            scratch, path, shape, levels, payloads, first,
            channel_names, channels_stats, source, units)
    finally:
        scratch.unlink(missing_ok=True)
    return path


def _read_back(writer: PtoWriter, obj: PtoObject, shape) -> np.ndarray:
    """One written tile's samples, read back as float32 of ``shape``."""
    raw = writer.read(obj)
    return np.frombuffer(raw, dtype="<f2").astype(
        np.float32).reshape(tuple(int(n) for n in shape))


def _repack_coarse_first(scratch: Path, path: Path, shape, levels: int,
                         payloads: dict, grid, channel_names,
                         channels_stats, source: str, units: str) -> Path:
    """Write the final file: meta and index at the head, coarse levels next.

    The index is written first as a same-size placeholder and patched at
    close (``PtoWriter.rewrite``), the chm trick: its *size* does not depend
    on where the payloads landed, only its contents do.

    The repack order is ``(coarsest first, time, channel, Morton)``: a cold
    forward-only reader meets the coarse levels of the *first* timepoint and
    every channel of it before the finer data, and a channel switch or a
    time step is a seek within one file, never a re-read.
    """
    origin = np.asarray(grid.origin, dtype=float).reshape(3)
    step = np.asarray(grid.step, dtype=float).reshape(3)
    world_lo = origin.copy()
    world_hi = origin + np.asarray(shape, dtype=float) * step

    rows = []
    for (c, t, level, i, j, k) in payloads:
        record = payloads[(c, t, level, i, j, k)]
        lshape = level_shape(shape, level)
        tlo = (i * TILE, j * TILE, k * TILE)
        extent = tuple(min(TILE, lshape[a] - tlo[a]) for a in range(3))
        rows.append((c, t, level, (i, j, k), tlo, extent, record))
    n_tiles = len(rows)
    table = np.zeros(n_tiles, dtype=VOL_INDEX_ROW)

    primary = channels_stats.get(0, {})
    n_t = 1 + max((r[1] for r in rows), default=0)
    meta = {
        "version": VOL_VERSION,
        "shape": [int(n) for n in shape],
        "origin": [float(v) for v in origin],
        "step": [float(v) for v in step],
        "units": units,
        "tile": TILE,
        "levels": int(levels),
        "dtype": "f16",
        "channels": [str(name) for name in channel_names],
        "n_t": int(n_t),
        # Per-channel stats, merged across the channel's timepoints and
        # frozen here (see `build_volume_multi`). The flat fields stay as
        # channel 0's, so a v1-era reader of the meta still reads sense.
        "channel_stats": {
            int(c): {**stats} for c, stats in channels_stats.items()},
        "value_range": list(primary.get("value_range", [0.0, 0.0])),
        "histogram": list(primary.get("histogram", [0] * 256)),
        "n_tiles": int(n_tiles),
        "world_bounds": [world_lo.tolist(), world_hi.tolist()],
        "source": source,
    }

    reader = PtoReader(scratch)
    try:
        # Coarsest level first, then timepoint, then channel, Morton within:
        # the order a cold forward-only reader wants to meet the bytes in.
        order = sorted(
            range(n_tiles),
            key=lambda r: (-rows[r][2], rows[r][1], rows[r][0],
                           _tile_key(rows[r][3])))
        with PtoWriter(path) as writer:
            writer.add(NAME_META, KIND_META,
                       json.dumps(meta).encode("ascii"), encoding="json",
                       seek=True)
            index_obj = writer.add(NAME_INDEX, KIND_INDEX, _npy_bytes(table),
                                   encoding="npy", seek=True)
            for r in order:
                c, t, level, ijk, tlo, extent, record = rows[r]
                payload = bytes(reader.view[record["obj"].offset:
                                            record["obj"].offset
                                            + record["obj"].size])
                obj = writer.add(f"vol.C{c}.T{t}.L{level}.{r}", KIND_TILE,
                                 payload, encoding=ENCODING_TILE)
                row = table[r]
                row["level"] = level
                row["ijk"] = ijk
                row["channel"] = c
                row["time"] = t
                row["origin"] = tlo
                row["shape"] = extent
                row["uid"] = obj.uid
                row["offset"] = obj.offset
                row["nbytes"] = obj.size
            writer.rewrite(index_obj, _npy_bytes(table))
    finally:
        reader.close()
    return path


def _tile_key(ijk) -> tuple:
    return (int(ijk[0]), int(ijk[1]), int(ijk[2]))


# --------------------------------------------------------------------------- #
# Reading / residency
# --------------------------------------------------------------------------- #
@dataclass
class VolIndex:
    """The eager-read tile table -- everything but the samples.

    Opening reads two objects (`vol.meta`, `vol.index`) and maps the rest;
    the cost does not grow with the volume's size, which is the whole point
    of the container.
    """

    meta: dict
    table: np.ndarray
    reader: PtoReader

    @classmethod
    def open(cls, path) -> "VolIndex":
        reader = PtoReader(volume_path(path))
        return cls._from_reader(reader)

    @classmethod
    def open_stream(cls, fetch, size: int, name: str = "<stream>") -> "VolIndex":
        """Open over byte ranges; see `pto.PtoReader.open_stream`."""
        reader = PtoReader.open_stream(fetch, size, name)
        return cls._from_reader(reader)

    @classmethod
    def _from_reader(cls, reader) -> "VolIndex":
        from .chm import _map_index  # noqa: PLC0415 -- same package, late bind

        try:
            meta = json.loads(bytes(reader.data(NAME_META)).decode("ascii"))
            version = int(meta.get("version", -1))
            if version > VOL_VERSION:
                raise ValueError(
                    f".tomo version {version} > {VOL_VERSION}; the "
                    "container is newer than this reader -- update chimol")
            # A copy: an array into the mapped file would keep it open after `close`,
            # and Windows deletes or replaces no open file.
            table = np.array(_map_index(reader.data(NAME_INDEX)))
            if table.dtype == VOL_INDEX_ROW_V1:
                # v1: one implicit channel and timepoint. Translated here
                # rather than special-cased at every caller -- the draw
                # code addresses (c, t) uniformly and a v1 file is simply
                # the (0, 0) case of it.
                upgraded = np.zeros(len(table), dtype=VOL_INDEX_ROW)
                for name in ("level", "ijk", "origin", "shape", "uid",
                             "offset", "nbytes"):
                    upgraded[name] = table[name]
                table = upgraded
            elif table.dtype != VOL_INDEX_ROW:
                raise ValueError(
                    f".tomo index dtype {table.dtype} is neither v1 nor "
                    f"v2; rebuild the container")
        except Exception:
            reader.close()
            raise
        index = cls(meta=meta, table=table, reader=reader)
        index._build_lookup()
        return index

    def _build_lookup(self) -> None:
        self._lookup = {
            (int(row["level"]), int(row["channel"]), int(row["time"]),
             *(int(v) for v in row["ijk"])): position
            for position, row in enumerate(self.table)}

    @property
    def path(self) -> Path:
        return self.reader.path

    @property
    def shape(self) -> tuple:
        return tuple(int(n) for n in self.meta["shape"])

    @property
    def levels(self) -> int:
        return int(self.meta["levels"])

    @property
    def step(self) -> np.ndarray:
        return np.asarray(self.meta["step"], dtype=float)

    @property
    def origin(self) -> np.ndarray:
        return np.asarray(self.meta["origin"], dtype=float)

    def level_shape(self, level: int) -> tuple:
        return level_shape(self.shape, int(level))

    def voxel_size(self, level: int) -> np.ndarray:
        """World size of one voxel at ``level`` (the step, doubled per level)."""
        return self.step * float(1 << int(level))

    def find(self, level: int, ijk, channel: int = 0, time: int = 0
             ) -> Optional[int]:
        """Table position of tile ``ijk`` at ``(level, channel, time)``."""
        return self._lookup.get(
            (int(level), int(channel), int(time),
             *(int(v) for v in ijk)))

    @property
    def channels(self) -> list:
        """The channel names, in index order (a v1 file has one)."""
        named = self.meta.get("channels")
        if named:
            return [str(name) for name in named]
        return ["0"]

    @property
    def n_t(self) -> int:
        """How many timepoints the file holds (a v1 file has one)."""
        return max(1, int(self.meta.get("n_t", 1)))

    def channel_stats(self, channel: int) -> tuple:
        """``(low, high, histogram)`` for one channel, frozen at convert."""
        stats = (self.meta.get("channel_stats") or {}).get(int(channel))
        if stats is None:
            # JSON round-trips dict *int* keys to strings; a file on disk
            # speaks strings whichever way it was built.
            stats = (self.meta.get("channel_stats") or {}).get(str(channel))
        if stats is None:
            if int(channel) == 0:
                rng = self.meta.get("value_range", [0.0, 0.0])
                return (float(rng[0]), float(rng[1]),
                        np.asarray(self.meta.get("histogram", [0] * 256),
                                   dtype=np.int64))
            return (0.0, 0.0, np.zeros(256, dtype=np.int64))
        rng = stats.get("value_range", [0.0, 0.0])
        return (float(rng[0]), float(rng[1]),
                np.asarray(stats.get("histogram", [0] * 256), dtype=np.int64))

    def level_rows(self, level: int, channel: int = 0, time: int = 0
                   ) -> np.ndarray:
        """Table positions of every tile at ``(level, channel, time)``."""
        rows = np.flatnonzero(self.table["level"] == int(level))
        rows = rows[self.table["channel"][rows] == int(channel)]
        return rows[self.table["time"][rows] == int(time)]

    def tile_bounds(self, position: int) -> tuple:
        """World-space ``(lo, hi)`` corners of one tile, anchor-relative.

        Anchor-relative so the caller subtracts the scene anchor once, in
        float64, the way every large thing here is placed.
        """
        row = self.table[int(position)]
        level = int(row["level"])
        voxel = self.voxel_size(level)
        lo = self.origin + np.asarray(row["origin"], dtype=np.float64) * voxel
        hi = lo + np.asarray(row["shape"], dtype=np.float64) * voxel
        return lo, hi

    @property
    def center(self) -> np.ndarray:
        lo, hi = np.asarray(self.meta["world_bounds"], dtype=np.float64)
        return (lo + hi) * 0.5

    @property
    def radius(self) -> float:
        lo, hi = np.asarray(self.meta["world_bounds"], dtype=np.float64)
        return float(np.linalg.norm(hi - lo) * 0.5)

    def close(self) -> None:
        self.reader.close()


class TileResidency:
    """LRU byte-budget residency over the mapped container.

    The frame loop asks for tiles by table position; this decides what stays
    and hands back float32 arrays. The GPU side keeps its own VRAM residency
    (as the chm path does with ``_chunk_vbo``); this one serves the CPU
    reads -- a contour on a coarse level, a panel's histogram numbers.
    """

    def __init__(self, index: VolIndex, budget_bytes: int):
        self.index = index
        self.budget = int(budget_bytes)
        self._resident: dict[int, tuple[int, np.ndarray]] = {}
        self._order: list[int] = []
        self._bytes = 0
        self.stats = {"hits": 0, "loads": 0, "evictions": 0}

    @property
    def resident_bytes(self) -> int:
        return self._bytes

    def tile(self, position: int) -> np.ndarray:
        """The tile's float32 samples, resident within the budget."""
        row = self.index.table[int(position)]
        key = int(row["offset"])
        held = self._resident.get(key)
        if held is not None:
            self.stats["hits"] += 1
            self._order.remove(key)
            self._order.append(key)
            return held[1]
        payload = self.index.reader.view[key:key + int(row["nbytes"])]
        samples = np.frombuffer(payload, dtype="<f2").astype(
            np.float32).reshape(tuple(int(n) for n in row["shape"]))
        self._resident[key] = (samples.nbytes, samples)
        self._order.append(key)
        self._bytes += samples.nbytes
        self.stats["loads"] += 1
        while self._bytes > self.budget and len(self._order) > 1:
            evicted = self._order.pop(0)
            self._bytes -= self._resident.pop(evicted)[0]
            self.stats["evictions"] += 1
        return samples

    def close(self) -> None:
        self._resident.clear()
        self._order.clear()
        self._bytes = 0


def _frustum_planes(mvp: np.ndarray) -> np.ndarray:
    """The six clip planes of an MVP, as ``(a, b, c, d)`` with ``n.x + d >= 0``.

    Rows of the matrix combined as in any frustum extraction; the sign is
    normalised so the *inside* of the volume satisfies every row.
    """
    m = np.asarray(mvp, dtype=np.float64)
    rows = (
        m[3] + m[0], m[3] - m[0],
        m[3] + m[1], m[3] - m[1],
        m[3] + m[2], m[3] - m[2],
    )
    planes = []
    for row in rows:
        norm = float(np.linalg.norm(row[:3]))
        if norm <= 1e-15:
            continue
        planes.append(row / norm)
    return np.asarray(planes)


def _boxes_visible(boxes: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """Which ``(n, 6)`` min/max boxes survive every frustum plane."""
    if not len(boxes) or not len(planes):
        return np.ones(len(boxes), dtype=bool)
    centre = (boxes[:, :3] + boxes[:, 3:]) * 0.5
    half = (boxes[:, 3:] - boxes[:, :3]) * 0.5
    visible = np.ones(len(boxes), dtype=bool)
    for plane in planes:
        reach = half @ np.abs(plane[:3])
        visible &= (centre @ plane[:3] + plane[3] + reach) >= 0.0
    return visible


@dataclass
class VolView:
    """A volume container placed in a scene: the index, residency, the level rule.

    The renderer-facing object. One question per frame -- *which tiles, at
    which level* -- answered from the index alone, then the bytes for each of
    them. The level is chosen so a voxel projects to about ``detail_voxel_px``
    pixels: the quality knob, steerable by :meth:`note_frame` exactly as the
    atom container steers ``detail_px``, so a 60 fps floor is a property of
    the view rather than a hope about the hardware.
    """

    index: VolIndex
    residency: TileResidency
    #: Voxel size, in pixels, at which the level is changed. Bigger = coarser.
    detail_voxel_px: float = 1.5
    #: What one frame should cost; ``note_frame`` steers ``detail_voxel_px``
    #: towards it (coarser when frames run long, finer when they do not).
    target_frame_ms: float = 16.0
    adaptive: bool = True
    detail_range: tuple = (0.75, 6.0)
    #: What one frame's cut may name, in bytes -- a memory guard.
    budget_bytes: int = 192 << 20
    #: How many tiles one frame may draw; beyond it the nearest are kept.
    max_tiles: int = 512
    #: Filled by :meth:`select`.
    stats: dict = field(default_factory=dict)

    @classmethod
    def open(cls, path, *, budget_bytes: Optional[int] = None,
             resident_bytes: Optional[int] = None) -> "VolView":
        index = VolIndex.open(path)
        residency = TileResidency(
            index, int(resident_bytes if resident_bytes is not None
                       else (budget_bytes if budget_bytes is not None
                             else cls.budget_bytes)))
        return cls(index=index, residency=residency)

    # -- the frame question ------------------------------------------------ #
    def level_for(self, view: np.ndarray, proj_scale: float,
                  anchor=None) -> int:
        """The level whose voxels project to about ``detail_voxel_px``.

        Measured at the volume's centre, which is the honest distance for a
        structure the camera is looking at; a view *inside* the volume then
        picks a finer level than this estimate, and the tile cap is what
        keeps the frame bounded while it does.
        """
        centre = self.index.center
        if anchor is not None:
            centre = centre - np.asarray(anchor, dtype=np.float64)
        eye = centre @ np.asarray(view, dtype=np.float64)[:3, :3].T \
            + np.asarray(view, dtype=np.float64)[:3, 3]
        distance = max(float(-eye[2]), 1e-9)
        base = float(np.max(self.index.step)) * max(float(proj_scale), 1e-9) \
            / distance
        if base <= 0.0:
            return self.index.levels - 1
        want = int(np.floor(np.log2(
            max(self.detail_voxel_px, 1e-6) / base)))
        return int(min(max(want, 0), self.index.levels - 1))

    def select(self, mvp, view, proj_scale: float,
               anchor=None, channel: Optional[int] = None) -> tuple:
        """``(level, table positions)`` -- the visible tiles of one level.

        One level per frame, not a cut through a tree: a volume is dense, its
        tiles are uniform, and the choice that matters is *which* resolution,
        not which subtrees -- the coarse levels are exactly that. Frustum
        culling is per tile, and beyond ``max_tiles`` the nearest tiles are
        kept (a fog of distant voxels is not worth a dropped frame).

        ``channel`` overrides the view's active channel (the renderer asks
        once per visible channel); ``time`` is always the view's.
        """
        if channel is None:
            channel = self.channel
        level = self.level_for(view, proj_scale, anchor)
        rows = self.index.level_rows(level, channel, self.time)
        if not len(rows):
            self.stats = {"level": level, "tiles": 0}
            return level, rows

        offset = (np.asarray(anchor, dtype=np.float64)
                  if anchor is not None else np.zeros(3))
        boxes = np.empty((len(rows), 6))
        for position, row in enumerate(rows):
            lo, hi = self.index.tile_bounds(int(row))
            boxes[position, :3] = lo - offset
            boxes[position, 3:] = hi - offset
        visible = _boxes_visible(boxes, _frustum_planes(mvp))
        rows = rows[visible]
        boxes = boxes[visible]
        if len(rows) > self.max_tiles:
            centre = (boxes[:, :3] + boxes[:, 3:]) * 0.5
            depth = centre @ np.asarray(view, dtype=np.float64)[:3, :3].T
            keep = np.argsort(depth[:, 2])[: self.max_tiles]
            rows = rows[np.sort(keep)]
        self.stats = {"level": int(level), "tiles": int(len(rows))}
        return level, rows

    def note_frame(self, seconds: float) -> None:
        """Report what the last frame cost; steer towards the target.

        A hill climb like the atom container's: frame cost against level is
        monotonic in each direction (finer is more tiles, coarser is fewer),
        so a simple bounded walk is enough -- the U-shape the *atom* steering
        has to avoid comes from stand-ins growing to cover the screen, which
        a voxel never does.
        """
        if not self.adaptive or seconds <= 0.0 or seconds > 2.0:
            return
        history = (getattr(self, "_recent", []) + [seconds * 1000.0])[-4:]
        self._recent = history
        if len(history) < 3:
            return
        milliseconds = float(sum(history) / len(history))
        low, high = self.detail_range
        if milliseconds > self.target_frame_ms * 1.15:
            self.detail_voxel_px = min(high, self.detail_voxel_px * 1.3)
        elif milliseconds < self.target_frame_ms * 0.7:
            self.detail_voxel_px = max(low, self.detail_voxel_px * 0.9)
        self._last_frame_ms = milliseconds

    def tile_bytes(self, position: int) -> memoryview:
        """The tile's raw payload bytes, resident within the budget."""
        row = self.index.table[int(position)]
        return self.residency.tile(position), row

    def sample_at(self, points, level: int = 0) -> np.ndarray:
        """Voxel values at world points (nearest voxel, residency-cached).

        The voxel readout under the cursor: one tile lookup
        and one cached read per point -- the LRU serves the repeated hovers
        a readout is, and a miss costs one 64³ tile, not the volume.
        Points outside the volume answer ``nan``.
        """
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.full(len(pts), np.nan, dtype=np.float32)
        voxel = self.index.voxel_size(int(level))
        for i, point in enumerate(pts):
            ijk = np.floor((point - self.index.origin) / voxel).astype(int)
            shape = np.asarray(self.index.level_shape(int(level)))
            if np.any(ijk < 0) or np.any(ijk >= shape):
                continue
            tile_ijk = ijk // TILE
            position = self.index.find(int(level), tile_ijk)
            if position is None:
                continue
            tile = self.residency.tile(int(position))
            if tile is None:
                continue
            local = ijk - tile_ijk * TILE
            local = np.minimum(local, np.asarray(tile.shape) - 1)
            out[i] = tile[local[0], local[1], local[2]]
        return out

    def read_level_box(self, level: int, ijk_box, stride: int = 1) -> np.ndarray:
        """A voxel region of ``level``, assembled from resident tiles.

        The CPU read surface: an iso-surface on a coarse level, a slice for
        a panel, the numbers behind a transfer function.
        """
        lshape = self.index.level_shape(level)
        i0 = tuple(max(int(ijk_box[a][0]), 0) for a in range(3))
        i1 = tuple(min(int(ijk_box[a][1]), lshape[a]) for a in range(3))
        if any(i1[a] <= i0[a] for a in range(3)):
            return np.zeros((0, 0, 0), dtype=np.float32)
        out = np.empty(tuple(i1[a] - i0[a] for a in range(3)), dtype=np.float32)
        t0 = tuple(i0[a] // TILE for a in range(3))
        t1 = tuple(-(-i1[a] // TILE) for a in range(3))
        for ti in range(t0[0], t1[0]):
            for tj in range(t0[1], t1[1]):
                for tk in range(t0[2], t1[2]):
                    position = self.index.find(level, (ti, tj, tk))
                    if position is None:
                        continue
                    row = self.index.table[position]
                    tlo = tuple(int(v) for v in row["origin"])
                    ts = tuple(int(v) for v in row["shape"])
                    a0 = tuple(max(i0[a], tlo[a]) for a in range(3))
                    a1 = tuple(min(i1[a], tlo[a] + ts[a]) for a in range(3))
                    if any(a1[a] <= a0[a] for a in range(3)):
                        continue
                    tile = self.residency.tile(position)
                    src = tuple(slice(a0[a] - tlo[a], a1[a] - tlo[a])
                                for a in range(3))
                    dst = tuple(slice(a0[a] - i0[a], a1[a] - i0[a])
                                for a in range(3))
                    out[dst] = tile[src]
        if stride > 1:
            out = out[::stride, ::stride, ::stride]
        return out

    def sample_stats(self):
        """The **active channel's** stored ``(low, high, histogram)``."""
        return self.index.channel_stats(self.channel)

    # -- the map-panel surface -------------------------------------------- #
    #
    # The Density panel edits a *map* through `value_range`/`histogram`/
    # `default_levels`; a tomogram answers the same questions from its
    # stored stats -- no scan of anything -- so the panel shows the
    # tomogram's histogram and its markers shape the transfer function
    # instead of contouring.

    def value_range(self) -> tuple:
        low, high = self.index.channel_stats(self.channel)[:2]
        return float(low), float(high)

    def histogram(self, bins: int = 256):
        """The stored 256-bin histogram, rebinned to ``bins`` over [lo, hi]."""
        low, high, counts = self.sample_stats()
        counts = np.asarray(counts, dtype=np.float64)
        if bins == 256 or counts.size == 0:
            return counts.astype(np.int64), np.linspace(low, high, 257)
        edges = np.linspace(low, high, bins + 1)
        # accumulate the 256 stored bins into `bins` output bins
        source = np.linspace(0.0, 1.0, counts.size + 1)
        which = np.clip(np.searchsorted(source, np.linspace(0.0, 1.0, bins + 1)[1:-1]) - 1, 0, counts.size - 1)
        rebinned = np.add.reduceat(counts, np.unique(which)) \
            if counts.size else np.zeros(bins)
        if rebinned.size < bins:                    # rare: coarser than asked
            rebinned = np.interp(np.linspace(0, 1, bins),
                                 np.linspace(0, 1, rebinned.size), rebinned)
        return rebinned.astype(np.int64), edges

    def stride_for_limit(self, voxel_limit_m: float = 0.0) -> int:
        """Always 1: the panel's stride note is about contouring a map."""
        return 1

    def default_levels(self) -> list:
        """Transfer-function stops, as map-level dicts the panel can draw.

        Three stops by value quantile of the stored histogram: transparent
        at the bulk of the ice, half at the densest one per cent, opaque at
        the maximum -- the same shape a map's default contour takes.
        """
        low, high, counts = self.sample_stats()
        span = max(high - low, 1e-12)
        cumulative = np.cumsum(counts).astype(np.float64)
        total = cumulative[-1] if cumulative.size else 1.0
        # A tomogram reads as a tomogram when the ice is *slightly*
        # visible and the lattice rises continuously -- threshold stops
        # (only the >+2 sigma tail) render it as speckle on black, which
        # is what "how is this a tomogram?" was about. Four stops: faint
        # from the median up, half at +1 sigma of the bulk, full at the
        # densest half per mille.
        positions = np.clip(
            np.searchsorted(cumulative, total * np.array(
                [0.84, 0.97, 0.999, 0.9999])),
            0, 255) / 255.0
        colour = (0.55, 0.75, 1.0, 1.0)
        return [
            {"level": float(low + positions[0] * span),
             "color": (*colour[:3], 0.0)},
            {"level": float(low + positions[1] * span),
             "color": (*colour[:3], 0.35)},
            {"level": float(low + positions[2] * span),
             "color": (*colour[:3], 0.75)},
            {"level": float(low + positions[3] * span),
             "color": (*colour[:3], 1.0)},
        ]

    def default_level(self) -> float:
        levels = self.default_levels()
        return levels[-1]["level"] if levels else self.value_range()[1]

    def isosurface(self, level=None, *, voxel_limit_m=16.0):
        """Always ``None``: a `.toto.pto` volume has no contour to compute.

        The Density panel's background worker calls this on whichever grid
        it is editing; returning ``None`` (the "nothing to draw" answer)
        is correct for a volume that renders through the streaming path.
        """
        return None

    def gaussian_filtered(self, sdev: float):
        """A smoothed copy — reads every level-0 tile, filters, returns a grid."""
        from chimol.core.model.volume import VolumeGrid, gaussian_filtered

        data = self.read_level_box(0, ((0, self.index.shape[0]),
                                        (0, self.index.shape[1]),
                                        (0, self.index.shape[2])))
        # The in-memory map's own filter (NumPy FFT): ``sdev`` is in placement
        # units there, so an anisotropic step smooths by one physical width.
        grid = VolumeGrid.from_array(data, origin=self.index.origin,
                                     step=self.index.step, name=self.name)
        return gaussian_filtered(grid, sdev)

    def is_binary(self) -> bool:
        return False

    def is_polar(self) -> bool:
        return False

    #: The panel's transfer-function stops, when the user has moved them.
    lut_levels: Optional[list] = None
    #: PRD-128 WP12: shade the composite raymarch by the data's gradient
    #: (``set volume_lit, on``) -- the fog reads as surfaces with a light on
    #: them. Off draws emission only, as before.
    lit: bool = False
    #: Slice positions in world space (x, y, z), or ``None`` for centre.
    slice_positions: Optional[np.ndarray] = None
    #: Global rendering opacity for the slices and the raymarch.
    slice_alpha: float = 1.0
    #: MIP-slab on the slice quads: each slice draws the max projection
    #: through its tile instead of the sample at the plane (the
    #: `vol_slice.wgsl` chunkRange.w+3 lane). Off by default — the plain
    #: sample is what slice navigation shows; the slab is a display mode.
    slice_mip: bool = False
    #: The orthoplane crosshair (Vaa3D's slice marker, PRD-126 WP6): thin
    #: high-contrast lines where the other two slice planes cross each
    #: slice. Drawn in `vol_slice.wgsl` from the uniforms the slices
    #: already carry, so it moves with the planes without a rebuild.
    crosshair: bool = False
    #: The reslice tilt: the slice planes shear by these
    #: angles (radians) in-plane -- Vaa3D's arbitrary-axis reslice. Zero
    #: is the axis-aligned quad; a tilt of ``pi / 4`` shows the oblique
    #: cross-section 45 degrees around the plane's first in-plane axis
    #: (``reslice_pitch``) and second (``reslice_yaw``).
    reslice_pitch: float = 0.0
    reslice_yaw: float = 0.0
    #: The rendering mode. One of:
    #: ``"slices"``    three orthoplanes (x, y, z) at the slice positions
    #: ``"mip"``       maximum intensity projection through the volume
    #: ``"composite"`` front-to-back alpha blend through the volume
    #: ``"slices+mip"`` orthoplanes + MIP together
    render_mode: str = "mip"
    #: The colour map name for the transfer function (gray,
    #: hot-iron, fire, ice, jet, ...). See
    #: :mod:`chimol.render.colormaps`.
    colormap: str = "gray"
    #: v2 axes: which channel and timepoint the view draws.
    #: A single-channel file sits at (0, 0) forever; a multi-channel file
    #: switches channel (the panel's channel table, `set volume_channel`)
    #: and a time series steps `time` (playback, WP5).
    channel: int = 0
    time: int = 0
    #: Which channels draw at all (Vaa3D's channel table eyes), by index.
    channels_visible: Optional[list] = None
    #: Per-channel colormap, by index -- a merge colours its channels
    #: differently the way Vaa3D's ChannelTable does.
    channel_colormaps: Optional[dict] = None
    #: Per-channel transfer-function stops, by index (the panel edits one
    #: channel at a time; ``lut_levels`` is the active channel's).
    channel_levels: Optional[dict] = None
    #: Gamma for the rendered output (what Vaa3D calls brightness): 1.0 = linear, <1 brightens
    #: mid-tones, >1 darkens them. Exponent is `gamma` directly.
    gamma: float = 1.0
    #: How many evenly spaced z-slices to show when the demo opens (a mini
    #: stack instead of a single plane -- what "see the tomogram" means).
    slice_count: int = 5

    def set_lut_levels(self, entries) -> None:
        """Take the panel's transfer-function stops and repaint the bricks.

        The stops are the map-level dicts the Density panel drags:
        ``{"level": value, "color": (r, g, b, a)}`` in the container's own
        value units. A version counter is what the renderer's LRU keys on,
        so the next frame rebuilds the 1-D LUT texture and nothing else.
        The stops land on the **active channel** (multi-channel containers
        keep one transfer function per channel, Vaa3D's ChannelTable).
        """
        self.lut_levels = [dict(entry) for entry in entries]
        if self.channel_levels is None:
            self.channel_levels = {}
        self.channel_levels[self.channel] = self.lut_levels
        self._lut_version = getattr(self, "_lut_version", 0) + 1

    @property
    def lut_stamp(self) -> tuple:
        """What the renderer's LUT cache keys on: path + version."""
        return (str(self.index.path), getattr(self, "_lut_version", 0))

    @property
    def shape(self) -> tuple:
        """Voxel counts, for the Density panel's summary line."""
        return self.index.shape

    @property
    def step(self) -> np.ndarray:
        """Voxel size, for the panel's summary line."""
        return self.index.step

    @property
    def name(self) -> str:
        """The container's name (its file stem)."""
        return self.index.path.stem

    @property
    def center(self) -> np.ndarray:
        return self.index.center

    @property
    def radius(self) -> float:
        return self.index.radius

    def close(self) -> None:
        self.residency.close()
        self.index.close()


def is_vol_view(obj) -> bool:
    """True when ``obj`` is a `.tomo.pto` :class:`VolView`, not a map grid.

    ``state.volume`` carries either kind (PRD-122: the VolView deliberately
    reuses the map field so every Density panel control works 1:1); this is
    the one canonical place that tells them apart. Everything that branches
    on "is this object a streaming volume" asks here — the alternative is
    one more family of dead readers (the former ``state.volume_view``).
    """
    return isinstance(obj, VolView)


__all__ = [
    "VOL_SUFFIX",
    "VOL_VERSION",
    "TILE",
    "VOL_INDEX_ROW",
    "build_volume",
    "volume_path",
    "level_count",
    "level_shape",
    "tile_grid",
    "VolIndex",
    "TileResidency",
    "VolView",
    "is_vol_view",
]
