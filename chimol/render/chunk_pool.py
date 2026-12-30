"""The streamed container on the GPU-culling path.

What it replaces
----------------
The per-chunk draw (`WgpuMeshRenderer._draw_container`): a vertex buffer per
resident chunk, a uniform block per chunk, and -- for chunks whose atoms are
large on screen -- a CPU test of every 128-row slice against last frame's
depth read back to Python, then one ``draw`` per surviving run. On the
mushroom spine's near field that was ~470 draws and ~13 ms of Python a frame,
5.6 ms of it the slice test.

What it does instead
--------------------
* **One pool buffer per row format** (12-byte atoms, 24-byte ellipsoids):
  every resident chunk's payload in a run of 1024-row units, evicted
  least-recently-used, grown by doubling up to the device's storage-binding
  limit. A chunk's 64-row clusters get a bounding sphere at
  upload, in the payload's own units, so a payload shared by several
  placements is uploaded and measured once.
* **A chunk table**: the per-chunk values the uniform block carried (anchor,
  position scale, radius range, handover share and dither start, placement
  rotation), one 96-byte record per planned chunk, which the vertex stage reads
  by instance (`ChunkEntry` in `shading.wgsl`).
* **A compute cull** (`gpu_cull.wgsl` ``cs_chunk_phase1/2``): every cluster
  of every planned chunk against the frustum and the two-phase depth pyramid
  of :class:`~chimol.render.gpu_cull.GpuCuller` -- its own instance, so an
  object culled in the same frame keeps its own prediction. Survivors are
  compacted per draw group into an id list and counted into an indirect draw.
* **One draw per group**: the plan's sequence is runs of one pipeline (the
  early-Z spheres near to far, the analytic ones, the dithering ones, the
  solid ellipsoids, the blended ellipsoids far to near); each run is a group
  and each group one ``draw_indirect`` (plus one more for phase 2).

Groups whose order is the picture -- the blended ellipsoids -- and the
ellipsoids generally (their reach is a function of sigma and a pixel floor,
not of a radius the cull could bound) are not culled: their ids are written
in the plan's order, so the draw keeps it exactly.

**The cut is the GPU's.** The plan names every chunk the CPU walk
passed through -- the cut and its ancestors, all made resident here -- with a
LOD record each (:mod:`chimol.render.nanite.container`), and ``cs_chunk_cut``
decides per record which of them draw before phase 1 culls their clusters;
the no-cull groups are compacted over the kept chunks in plan order. A plan
without LOD records (the opt-in fade) draws every record, as before.

When the pool cannot hold a frame (a chunk over :data:`MAX_CHUNK_ROWS`, more
chunks than the device allows, more than :data:`GROUPS` runs), :meth:`ChunkPool.prepare`
returns ``None`` and the renderer draws that frame per chunk, as before.
``CHIMOL_CHM_POOL=0`` turns the path off.
"""
from __future__ import annotations

import os
from itertools import groupby
from collections import OrderedDict
from typing import Optional

import numpy as np

from .gpu_cull import GpuCuller, _INDIRECT, _mat, frustum_planes, pyramid_levels
from .nanite import container as nanite_container

#: Kill switch: ``CHIMOL_CHM_POOL=0`` draws every container per chunk.
ENABLED = os.environ.get("CHIMOL_CHM_POOL", "1") != "0"
#: Fewest planned **atom** chunks a frame must have to take the pooled path.
#: A far view draws a few dozen ellipsoid chunks and no atoms: nothing there
#: is culled, and the pass split, the pyramid and the compute pass cost more
#: than the draw calls they save (measured +1 ms on the mushroom's whole-cell
#: view, 21 ellipsoid chunks). The two paths draw the same picture, so
#: crossing the gate is invisible.
MIN_CHUNKS = int(os.environ.get("CHIMOL_CHM_POOL_MIN", "16"))


#: PRD-130 L3: the compute rasteriser for sub-pixel rows (``CHIMOL_CHM_RASTER=0``
#: turns it off; such chunks are then drawn as quads like any other).
RASTER = os.environ.get("CHIMOL_CHM_RASTER", "1") != "0"
#: A Gaussian row's footprint radius, in sigmas of its two long axes (the
#: rasteriser's disc; `chunk_gauss.wgsl` reaches 1.9 for the ellipsoid).
RASTER_GAUSS_REACH = 1.9
#: The largest footprint radius the rasteriser draws, in pixels: a plan made
#: for one camera and cut for a nearer one can hand it a row a little larger
#: than the plan's threshold, and it is drawn clamped rather than skipped.
RASTER_MAX_PX = 3.0
#: The raster kinds, and the quad pipeline each falls back to on the per-chunk path.
RASTER_KINDS = {"chunk_point": "chunk_impostor_fast", "chunk_gauss_point": "chunk_gauss"}


def wants(plan) -> bool:
    """Whether a container frame's plan takes the pooled path."""
    if not ENABLED or plan is None:
        return False
    drawn = plan.get("drawn")
    if drawn is None:
        drawn = [True] * len(plan["kinds"])
    # Counted over the chunks the cut draws, not the ancestors planned for it.
    culled = sum(1 for kind, d in zip(plan["kinds"], drawn) if d and kind in CULLED)
    # The rasterised rows exist only on this path: a frame with any takes it.
    rastered = any(d and kind in RASTER_KINDS for kind, d in zip(plan["kinds"], drawn))
    return culled >= MIN_CHUNKS or rastered

#: Rows per pool unit (the shaders' ``POOL_UNIT_ROWS``). A chunk takes a run
#: of consecutive units: leaves hold at most `chm.CHUNK_ATOMS` = 8192 rows,
#: but a parent level is not bounded by it (the mushroom's reach 16,848).
UNIT_ROWS = 1024
#: Rows per culled cluster; the shaders' ``POOL_CLUSTER_ROWS``. 64 = the
#: objects' GPU cull clusters (`gpu_cull.CLUSTER_ROWS`), measured there.
CLUSTER_ROWS = 64
CLUSTERS_PER_UNIT = UNIT_ROWS // CLUSTER_ROWS
#: The most rows a pooled chunk may hold: a cluster id is ``entry << 10 |
#: cluster``. A larger chunk sends its frame down the per-chunk path.
MAX_CHUNK_ROWS = 1024 * CLUSTER_ROWS
#: Draw groups a frame may have (`gpu_cull.wgsl` ``CHUNK_GROUPS``).
GROUPS = 8
#: Bytes of one chunk record (`ChunkEntry`).
RECORD_BYTES = 96
_PARAMS_BYTES = 272   # gpu_cull.wgsl's Params (PRD-129 N1 added lodp, lodq)
#: `chunk_raster_cs.wgsl`'s RasterParams: two mat4, three vec4.
_RASTER_PARAMS_BYTES = 176

#: Pipelines that draw a group, by the per-chunk kind the plan names.
POOL_KIND = {
    "chunk_impostor": "chunk_impostor_pool",
    "chunk_impostor_fast": "chunk_impostor_fast_pool",
    "chunk_impostor_fade": "chunk_impostor_fade_pool",
    "chunk_gauss": "chunk_gauss_pool",
    "chunk_gauss_fade": "chunk_gauss_fade_pool",
    # PRD-130 L3: never drawn as quads on this path (`ChunkPool.raster`).
    "chunk_point": None,
    "chunk_gauss_point": None,
}
#: Kinds whose clusters are tested (bounded spheres, opaque).
CULLED = ("chunk_impostor", "chunk_impostor_fast", "chunk_impostor_fade")


def cluster_spheres(dpos: np.ndarray) -> np.ndarray:
    """``(ceil(n/64), 4)`` float32 spheres bounding each 64-row run of ``dpos``.

    In the payload's own integer units (before the position scale and the
    placement): ``xyz`` the centre, ``w`` the largest distance of a row's centre
    from it. The atom radius is added by the cull from the chunk's range.
    """
    pts = np.asarray(dpos, dtype=np.float64)[:, :3]
    n = int(pts.shape[0])
    out = np.zeros((max((n + CLUSTER_ROWS - 1) // CLUSTER_ROWS, 0), 4), dtype=np.float32)
    if n == 0:
        return out
    starts = np.arange(0, n, CLUSTER_ROWS, dtype=np.intp)
    counts = np.diff(np.append(starts, n))
    centres = np.add.reduceat(pts, starts, axis=0) / counts[:, None]
    owner = np.repeat(np.arange(len(starts), dtype=np.intp), counts)
    reach = np.linalg.norm(pts - centres[owner], axis=1)
    out[:, :3] = centres
    # A hair over, so float32 rounding of the decode never leaves a centre out.
    out[:, 3] = np.maximum.reduceat(reach, starts) * 1.0001 + 1.0
    return out


class _Store:
    """One pool buffer for one row format, handed out in runs of units.

    First fit over a unit bitmap; least-recently-used payloads are evicted
    (never one this frame has asked for) until a run is free, and the buffer
    doubles, copied on the GPU, up to the device's storage-binding limit.
    """

    def __init__(self, device, wgpu, row_bytes: int, budget: int, spheres: bool) -> None:
        self.device = device
        self._wgpu = wgpu
        self.row_bytes = int(row_bytes)
        self.unit_bytes = UNIT_ROWS * self.row_bytes
        limits = getattr(device, "limits", {}) or {}
        cap = min(int(limits.get("max-storage-buffer-binding-size", 128 << 20)),
                  int(limits.get("max-buffer-size", 256 << 20)), int(budget))
        self.max_units = max(cap // self.unit_bytes, 1)
        self.capacity = 0
        self.taken = np.zeros(0, dtype=bool)
        self.buffer = None
        self.spheres = None
        self.with_spheres = spheres
        #: payload key -> (first unit, units), least recently used first.
        self.spans: "OrderedDict[object, tuple]" = OrderedDict()
        self.used_in: dict = {}                    # payload key -> frame
        self.uploads = 0
        self.uploaded_bytes = 0
        self.evictions = 0
        self.generation = 0          # bumps when the buffers are replaced

    def _grow(self, want: int) -> bool:
        """Room for ``want`` units (doubling, copied on the GPU); False past the limit."""
        if want <= self.capacity:
            return True
        if want > self.max_units:
            return False
        wgpu = self._wgpu
        new_cap = min(max(want, self.capacity * 2, 64), self.max_units)
        usage = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
                 | wgpu.BufferUsage.COPY_SRC)
        buffer = self.device.create_buffer(size=new_cap * self.unit_bytes, usage=usage)
        spheres = (self.device.create_buffer(size=new_cap * CLUSTERS_PER_UNIT * 16, usage=usage)
                   if self.with_spheres else None)
        if self.buffer is not None:
            # Its own submit: the queue orders it after every upload already
            # written into the old buffer and before any into the new one.
            enc = self.device.create_command_encoder()
            enc.copy_buffer_to_buffer(self.buffer, 0, buffer, 0, self.capacity * self.unit_bytes)
            if spheres is not None:
                enc.copy_buffer_to_buffer(self.spheres, 0, spheres, 0,
                                          self.capacity * CLUSTERS_PER_UNIT * 16)
            self.device.queue.submit([enc.finish()])
        self.taken = np.concatenate([self.taken, np.zeros(new_cap - self.capacity, dtype=bool)])
        self.capacity = new_cap
        self.buffer, self.spheres = buffer, spheres
        self.generation += 1
        return True

    def _find(self, units: int) -> Optional[int]:
        """The first run of ``units`` free units, or None."""
        free = np.concatenate([[False], ~self.taken, [False]])
        edges = np.diff(free.astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        lengths = np.flatnonzero(edges == -1) - starts
        fits = np.flatnonzero(lengths >= units)
        return int(starts[fits[0]]) if fits.size else None

    def _allocate(self, units: int, frame: int) -> Optional[int]:
        at = self._find(units)
        if at is None and self._grow(self.capacity + units):
            at = self._find(units)
        while at is None:
            victim = next((key for key in self.spans if self.used_in.get(key) != frame), None)
            if victim is None:
                return None
            first, n = self.spans.pop(victim)
            self.used_in.pop(victim, None)
            self.taken[first:first + n] = False
            self.evictions += 1
            at = self._find(units)
        self.taken[at:at + units] = True
        return at

    def unit_for(self, key, count: int, rows, frame: int) -> Optional[int]:
        """The first unit holding payload ``key`` (``count`` rows), uploading on a miss."""
        hit = self.spans.get(key)
        if hit is not None:
            self.spans.move_to_end(key)
            self.used_in[key] = frame
            return hit[0]
        if count > MAX_CHUNK_ROWS:
            return None
        units = max((count + UNIT_ROWS - 1) // UNIT_ROWS, 1)
        data = rows() if callable(rows) else rows
        raw = np.frombuffer(data, dtype=np.uint8)[: count * self.row_bytes]
        if raw.size % 4 or raw.size < count * self.row_bytes:
            return None
        at = self._allocate(units, frame)
        if at is None:
            return None
        self.device.queue.write_buffer(self.buffer, at * self.unit_bytes, raw)
        if self.with_spheres:
            dpos = raw.view(np.int16).reshape(count, self.row_bytes // 2)[:, :4]
            self.device.queue.write_buffer(
                self.spheres, at * CLUSTERS_PER_UNIT * 16, cluster_spheres(dpos))
        self.spans[key] = (at, units)
        self.used_in[key] = frame
        self.uploads += 1
        self.uploaded_bytes += int(raw.size)
        return at


class ChunkPool:
    """Per-renderer state of the pooled container draw."""

    def __init__(self, device, load_source) -> None:
        from emtk.gpu import api as wgpu

        self._wgpu = wgpu
        self.device = device
        budget = int(os.environ.get("CHIMOL_CHM_VRAM", "") or (512 << 20))
        # The atoms take most of it: a near field is all atoms; ellipsoids
        # are the far levels, few at a time.
        self.atoms = _Store(device, wgpu, 12, budget * 3 // 4, spheres=True)
        self.gauss = _Store(device, wgpu, 24, budget // 4, spheres=False)
        #: The pyramid and its prediction -- a culler of the container's own.
        self.culler = GpuCuller(device, load_source)
        self._load = load_source
        self._kernels = None
        self._frame = 0
        self._records = None
        self._ids = [None, None]
        self._cargs = [None, None]
        self._deferred = None
        self._params = [None, None]
        self._capacity_clusters = 0
        self._capacity_records = 0
        self._groups: dict = {}
        self._slot_version: tuple | None = None
        self._slot_of = np.zeros(0, dtype=np.int64)
        # PRD-130 L3: the compute rasteriser's per-pixel buffers and kernels.
        self._raster_kernels = None
        self._raster_size = None
        self._raster_depth = None
        self._raster_hits = None
        self._raster_nearer = None
        self._raster_params = None
        self._raster_frame = None

    # -- buffers ---------------------------------------------------------
    def _kernel(self, entry: str):
        if self._kernels is None:
            module = self.device.create_shader_module(code=self._load("gpu_cull.wgsl"))
            self._kernels = {
                name: self.device.create_compute_pipeline(
                    layout="auto", compute={"module": module, "entry_point": name})
                for name in ("cs_chunk_cut", "cs_chunk_phase1", "cs_chunk_phase2")}
        return self._kernels[entry]

    def _ensure(self, records: int, clusters: int) -> None:
        wgpu = self._wgpu
        if records > self._capacity_records:
            cap = max(records, self._capacity_records * 2, 256)
            self._records = self.device.create_buffer(
                size=cap * RECORD_BYTES,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
            # PRD-129: the cut's LOD records and its per-record verdicts.
            self._lod = self.device.create_buffer(
                size=cap * nanite_container.RECORD_BYTES,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
            self._cut = self.device.create_buffer(
                size=cap * 16,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
            self._capacity_records = cap
            self._groups.clear()
        if clusters > self._capacity_clusters or self._deferred is None:
            cap = max(clusters, self._capacity_clusters * 2, 4096)
            usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
            self._ids = [self.device.create_buffer(size=cap * 4, usage=usage) for _ in range(2)]
            self._deferred = self.device.create_buffer(size=16 + cap * 4, usage=usage)
            args_usage = (usage | wgpu.BufferUsage.COPY_SRC
                          | getattr(wgpu.BufferUsage, "INDIRECT", _INDIRECT))
            # Per group: the draw (4 words); then each group's first id and
            # first record.
            self._cargs = [self.device.create_buffer(size=GROUPS * 16 + GROUPS * 8,
                                                     usage=args_usage) for _ in range(2)]
            self._params = [self.device.create_buffer(
                size=_PARAMS_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
                for _ in range(2)]
            self._capacity_clusters = cap
            self._groups.clear()

    def _group(self, phase: int, pyramid_index: int):
        key = ("cs", phase, pyramid_index, self.atoms.generation, self.culler._pyramid_key)
        group = self._groups.get(key)
        if group is None:
            pipeline = self._kernel("cs_chunk_cut" if phase == 0 else f"cs_chunk_phase{phase}")

            def whole(buf):
                return {"buffer": buf, "offset": 0, "size": buf.size}

            if phase == 0:
                # The cut (one workgroup, ahead of phase 1).
                group = self.device.create_bind_group(
                    layout=pipeline.get_bind_group_layout(0), entries=[
                        {"binding": 0, "resource": whole(self._params[0])},
                        {"binding": 9, "resource": whole(self._records)},
                        {"binding": 12, "resource": whole(self._cargs[0])},
                        {"binding": 14, "resource": whole(self._cut)},
                        {"binding": 15, "resource": whole(self._lod)},
                    ])
                self._groups[key] = group
                return group
            entries = [
                {"binding": 0, "resource": whole(self._params[phase - 1])},
                {"binding": 5, "resource": whole(self._deferred)},
                {"binding": 6, "resource": whole(self.culler._pyramids[pyramid_index])},
                {"binding": 9, "resource": whole(self._records)},
                {"binding": 11, "resource": whole(self._ids[phase - 1])},
                {"binding": 12, "resource": whole(self._cargs[phase - 1])},
            ]
            if phase == 1:
                entries.append({"binding": 14, "resource": whole(self._cut)})
            if self.atoms.spheres is not None:
                entries.append({"binding": 10, "resource": whole(self.atoms.spheres)})
            else:
                # Only gauss chunks this frame: the binding still has to exist.
                entries.append({"binding": 10, "resource": whole(self._records)})
            group = self.device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0), entries=entries)
            self._groups[key] = group
        return group

    def draw_group(self, renderer, store: str, phase: int):
        """Group 1 of a pooled pipeline: the pool, the records, the phase's ids."""
        pool = self.atoms if store == "atoms" else self.gauss
        key = ("draw", store, phase, pool.generation)
        group = self._groups.get(key)
        if group is None:
            renderer._layout_for(("chunk_pool",))
            _layout, layouts = renderer.__dict__["_extra_layouts"][("chunk_pool",)]

            def whole(buf):
                return {"buffer": buf, "offset": 0, "size": buf.size}

            group = self.device.create_bind_group(layout=layouts[0], entries=[
                {"binding": 0, "resource": whole(pool.buffer)},
                {"binding": 1, "resource": whole(self._records)},
                {"binding": 2, "resource": whole(self._ids[phase])},
            ])
            self._groups[key] = group
        return group

    # -- the frame -------------------------------------------------------
    def prepare(self, encoder, container, plan, *, mvp, viewport, size, capacity,
                reversed_z: bool, scene_anchor, prepass: bool = False,
                view=None, proj=None) -> Optional[dict]:
        """Make the planned chunks resident, upload the table, run phase 1.

        Returns the frame's draw list, or ``None`` when the pool cannot take
        this frame (the caller then draws it per chunk).
        """
        table, chosen = plan["table"], plan["chosen"]
        kinds, modes = plan["kinds"], plan["modes"]
        n = len(chosen)
        if n == 0 or n >= (1 << 25):
            return None
        self._frame += 1
        frame = self._frame
        key0 = plan["key0"]
        counts = np.asarray(table["count"][chosen], dtype=np.int64)
        offsets = np.asarray(table["offset"][chosen], dtype=np.int64)
        keep = counts > 0
        # Where each chunk sits, by its number. Good until something is moved out of the pool;
        # a chunk that is not there yet sends the frame through the loop, which marks all as used.
        version = (key0, len(table), self.atoms.evictions, self.gauss.evictions)
        if self._slot_version != version:
            self._slot_version, self._slot_of = version, np.full(len(table), -1, dtype=np.int64)
        known = self._slot_of[chosen]
        missing = bool((known[keep] < 0).any())
        slots = np.where(keep, known, 0).astype(np.uint32)
        for position in range(n) if missing else ():
            if not keep[position]:
                continue
            store = self.gauss if kinds[position].startswith("chunk_gauss") else self.atoms
            chunk_id = int(chosen[position])
            slot = store.unit_for((key0, int(offsets[position])), int(counts[position]),
                                  lambda cid=chunk_id: container.rows(cid), frame)
            if slot is None:
                return None
            slots[position] = slot
        if missing and version[2:] == (self.atoms.evictions, self.gauss.evictions):
            self._slot_of[chosen[keep]] = slots[keep]
        if self.atoms.buffer is None:
            self.atoms._grow(1)
        if self.gauss.buffer is None:
            self.gauss._grow(1)

        # Groups: maximal runs of one (kind, mode) in the plan's order.
        groups: list[dict] = []
        group_of = np.zeros(n, dtype=np.uint32)
        position = 0
        for (k, m), run in groupby(zip(kinds, modes)):
            if len(groups) == GROUPS:
                return None
            groups.append({"kind": k, "mode": m, "first": position,
                           "culled": k in CULLED and m == "opaque"})
            length = sum(1 for _ in run)
            group_of[position:position + length] = len(groups) - 1
            position += length
        clusters = np.where(keep, (counts + CLUSTER_ROWS - 1) // CLUSTER_ROWS, 0)
        prefix = np.concatenate([[0], np.cumsum(clusters)]).astype(np.int64)
        total = int(prefix[-1])
        if total == 0:
            return None
        # Threads per chunk in phase 1: a power of two covering its clusters.
        shift = max(int(np.ceil(np.log2(max(int(clusters.max()), 1)))), 0)
        for g in groups:
            g["base"] = int(prefix[g["first"]])
        for index, g in enumerate(groups):
            end = groups[index + 1]["first"] if index + 1 < len(groups) else n
            g["clusters"] = int(prefix[end] - prefix[g["first"]])

        # The table, as the uniform block's per-chunk values.
        rows_ = table[chosen]
        rec = np.zeros((n, RECORD_BYTES // 4), dtype=np.float32)
        bits = rec.view(np.uint32)
        anchor = (np.asarray(rows_["anchor"], dtype=np.float64)
                  - np.asarray(scene_anchor, dtype=np.float64))
        rec[:, 0:3] = anchor
        rec[:, 3] = np.asarray(rows_["pos_scale"], dtype=np.float32)
        r_min = np.asarray(rows_["r_min"], dtype=np.float32)
        rec[:, 4] = r_min
        rec[:, 5] = np.asarray(rows_["r_max"], dtype=np.float32) - r_min
        rec[:, 6] = np.asarray(plan["strength"], dtype=np.float32)
        rec[:, 7] = np.asarray(plan["dither"], dtype=np.float32)
        if "rot" in (table.dtype.names or ()):
            rot = np.asarray(rows_["rot"], dtype=np.float32).reshape(n, 3, 3)
        else:
            rot = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3))
        for r in range(3):
            rec[:, 8 + 4 * r:11 + 4 * r] = rot[:, r]
        bits[:, 20] = slots
        bits[:, 21] = np.where(keep, counts, 0).astype(np.uint32)
        bits[:, 22] = prefix[:-1].astype(np.uint32)
        nocull = np.array([not g["culled"] for g in groups], dtype=np.uint32)[group_of]
        bits[:, 23] = group_of | (nocull << 8)

        self._ensure(n, total)
        queue = self.device.queue
        queue.write_buffer(self._records, 0, rec)
        # PRD-129: the cut's LOD records, in this record order. Without them
        # (the opt-in fade) the cut is off and every record draws.
        lod = plan.get("lod")
        cut_params = plan.get("cut_params")
        if lod is None or cut_params is None:
            lod = np.zeros((n, nanite_container.RECORD_BYTES // 4), dtype=np.float32)
            cut_params = np.zeros(8, dtype=np.float32)
        queue.write_buffer(self._lod, 0, np.ascontiguousarray(lod, dtype=np.float32))
        for phase in (0, 1):
            # The no-cull groups' instance counts are the cut's to write.
            args = np.zeros(GROUPS * 4 + 2 * GROUPS, dtype=np.uint32)
            for index, g in enumerate(groups):
                args[index * 4] = 6
                args[GROUPS * 4 + index] = g["base"]
                args[GROUPS * 5 + index] = g["first"]
            queue.write_buffer(self._cargs[phase], 0, args)
        queue.write_buffer(self._deferred, 0, np.zeros(4, np.uint32))

        culler = self.culler
        culler.begin_frame(size, capacity)
        culler.reversed_z = bool(reversed_z)
        planes = frustum_planes(mvp)
        last = culler._last
        built = culler._built[1 - culler._current] if culler._built else None
        valid = last is not None and built is not None
        if valid:
            mvp_pyr, view_pyr = last[0], last[1]
            levels_pyr, size_pyr = built
        else:
            mvp_pyr, view_pyr, levels_pyr, size_pyr = mvp, viewport, pyramid_levels(*size), size
        queue.write_buffer(self._params[0], 0, self._param_bytes(
            mvp_pyr, planes, view_pyr, size_pyr, valid, 1, levels_pyr, n, reversed_z, shift,
            cut_params))
        queue.write_buffer(self._params[1], 0, self._param_bytes(
            mvp, planes, viewport, size, True, 2, pyramid_levels(*size), n, reversed_z, shift))
        cp = encoder.begin_compute_pass()
        cp.set_pipeline(self._kernel("cs_chunk_cut"))
        cp.set_bind_group(0, self._group(0, 0))
        cp.dispatch_workgroups(1, 1, 1)
        cp.set_pipeline(self._kernel("cs_chunk_phase1"))
        cp.set_bind_group(0, self._group(1, 1 - culler._current))
        GpuCuller._dispatch(cp, (n * (1 << shift) + 63) // 64)
        cp.end()
        frame_out = {"shift": shift, "groups": groups, "records": n, "clusters": total,
                     "mvp": mvp, "viewport": viewport, "size": size,
                     "prepass": bool(prepass), "raster": None}
        rastered = [i for i, g in enumerate(groups) if g["kind"] in RASTER_KINDS]
        if rastered and view is not None and proj is not None:
            rows = int(sum(g["clusters"] for i, g in enumerate(groups) if i in rastered)) * CLUSTER_ROWS
            frame_out["raster"] = self.raster(
                encoder, groups, rastered, rows, view=view, proj=proj,
                viewport=viewport, size=size)
        return frame_out

    # -- PRD-130 L3: the compute rasteriser ---------------------------------
    def _raster_kernel(self, entry: str):
        if self._raster_kernels is None:
            module = self.device.create_shader_module(code=self._load("chunk_raster_cs.wgsl"))
            self._raster_kernels = {
                name: self.device.create_compute_pipeline(
                    layout="auto", compute={"module": module, "entry_point": name})
                for name in ("cs_raster_depth", "cs_raster_ids")}
        return self._raster_kernels[entry]

    def _raster_buffers(self, size, workgroups: int) -> None:
        wgpu = self._wgpu
        size = (int(size[0]), int(size[1]))
        if self._raster_params is None:
            self._raster_params = self.device.create_buffer(
                size=_RASTER_PARAMS_BYTES,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
            self._raster_frame = self.device.create_buffer(
                size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        if self._raster_nearer is None or self._raster_nearer.size < workgroups * 4:
            self._raster_nearer = self.device.create_buffer(
                size=max(workgroups + workgroups // 4, 256) * 4,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
        if self._raster_size != size:
            pixels = max(size[0] * size[1], 1)
            usage = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
                     | wgpu.BufferUsage.COPY_SRC)
            self._raster_depth = self.device.create_buffer(size=pixels * 4, usage=usage)
            self._raster_hits = self.device.create_buffer(size=pixels * 8, usage=usage)
            self._raster_size = size
            self._groups = {k: v for k, v in self._groups.items()
                            if k[0] not in ("raster", "raster_draw")}

    def raster(self, encoder, groups, rastered, rows: int, *, view, proj, viewport, size):
        """Rasterise the point groups' rows into the per-pixel depth keys and hits.

        Runs after the cut has written this frame's instance counts (the same
        encoder, so in order). Returns what the resolve needs.
        """
        workgroups = max((rows + 63) // 64, 1)
        self._raster_buffers(size, workgroups)
        mask = gauss = 0
        for index in rastered:
            mask |= 1 << index
            if groups[index]["kind"] == "chunk_gauss_point":
                gauss |= 1 << index
        b = bytearray()
        b += np.asarray(view, np.float32).T.tobytes()
        b += np.asarray(proj, np.float32).T.tobytes()
        b += np.asarray(viewport, np.float32).tobytes()
        b += np.array([size[0], size[1], mask, gauss], np.uint32).tobytes()
        b += np.array([RASTER_MAX_PX, RASTER_GAUSS_REACH, 0.0, 0.0], np.float32).tobytes()
        assert len(b) == _RASTER_PARAMS_BYTES
        queue = self.device.queue
        queue.write_buffer(self._raster_params, 0, bytes(b))
        queue.write_buffer(self._raster_frame, 0, np.array(
            [*viewport, size[0], size[1], RASTER_GAUSS_REACH, 0.0], np.float32))
        encoder.clear_buffer(self._raster_depth, 0, self._raster_depth.size)
        encoder.clear_buffer(self._raster_nearer, 0, self._raster_nearer.size)
        cp = encoder.begin_compute_pass()
        for entry in ("cs_raster_depth", "cs_raster_ids"):
            pipeline = self._raster_kernel(entry)
            cp.set_pipeline(pipeline)
            cp.set_bind_group(0, self._raster_bind(entry, pipeline))
            GpuCuller._dispatch(cp, workgroups)
        cp.end()
        return {"mask": mask, "rows": rows}

    def _raster_bind(self, entry: str, pipeline):
        key = ("raster", entry, self.atoms.generation, self.gauss.generation,
               id(self._records), id(self._ids[0]), id(self._cargs[0]), id(self._raster_nearer))
        group = self._groups.get(key)
        if group is None:
            def whole(buf):
                return {"buffer": buf, "offset": 0, "size": buf.size}

            group = self.device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0), entries=[
                    {"binding": 0, "resource": whole(self.atoms.buffer)},
                    {"binding": 1, "resource": whole(self.gauss.buffer)},
                    {"binding": 2, "resource": whole(self._records)},
                    {"binding": 3, "resource": whole(self._ids[0])},
                    {"binding": 4, "resource": whole(self._cargs[0])},
                    {"binding": 5, "resource": whole(self._raster_depth)},
                    {"binding": 6, "resource": whole(self._raster_hits)},
                    {"binding": 7, "resource": whole(self._raster_params)},
                    {"binding": 8, "resource": whole(self._raster_nearer)},
                ])
            self._groups[key] = group
        return group

    def raster_group(self, renderer):
        """Group 1 of the resolve (`chunk_raster.wgsl`)."""
        key = ("raster_draw", self.atoms.generation, self.gauss.generation,
               id(self._records))
        group = self._groups.get(key)
        if group is None:
            renderer._layout_for(("chunk_raster",))
            _layout, layouts = renderer.__dict__["_extra_layouts"][("chunk_raster",)]

            def whole(buf):
                return {"buffer": buf, "offset": 0, "size": buf.size}

            group = self.device.create_bind_group(layout=layouts[0], entries=[
                {"binding": 0, "resource": whole(self.atoms.buffer)},
                {"binding": 1, "resource": whole(self.gauss.buffer)},
                {"binding": 2, "resource": whole(self._records)},
                {"binding": 3, "resource": whole(self._raster_depth)},
                {"binding": 4, "resource": whole(self._raster_hits)},
                {"binding": 5, "resource": whole(self._raster_frame)},
            ])
            self._groups[key] = group
        return group

    @staticmethod
    def _param_bytes(vp, planes, viewport, size, valid, phase, levels, records,
                     reversed_z, shift, cut_params=None) -> bytes:
        dims = levels[0] if levels else (1, 1)
        b = bytearray()
        b += _mat(vp)
        b += np.asarray(planes, np.float32).tobytes()
        b += np.asarray(viewport, np.float32).tobytes()
        b += np.array([size[0], size[1], 0, 0], np.float32).tobytes()
        b += np.array([dims[0], dims[1], len(levels), 1 if valid else 0], np.uint32).tobytes()
        b += np.array([shift, records, 1 if reversed_z else 0, phase], np.uint32).tobytes()
        b += np.zeros(4, np.uint32).tobytes()
        # lodp, lodq: the container cut (`nanite.container.gpu_params`), or none.
        b += (np.zeros(8, np.float32) if cut_params is None
              else np.asarray(cut_params, np.float32)).tobytes()
        assert len(b) == _PARAMS_BYTES
        return bytes(b)

    def phase2(self, encoder, depth_texture, frame: dict) -> None:
        """This frame's pyramid, then the deferred clusters re-tested against it."""
        culler = self.culler
        culler.build_pyramid(encoder, depth_texture, frame["size"])
        cp = encoder.begin_compute_pass()
        cp.set_pipeline(self._kernel("cs_chunk_phase2"))
        cp.set_bind_group(0, self._group(2, culler._current))
        GpuCuller._dispatch(cp, (frame["clusters"] + 63) // 64)
        cp.end()
        culler.end_frame(frame["mvp"], frame["viewport"], frame["size"])

    def stats(self) -> dict:
        return {
            "chunks": len(self.atoms.spans) + len(self.gauss.spans),
            "uploads": self.atoms.uploads + self.gauss.uploads,
            "uploaded_bytes": self.atoms.uploaded_bytes + self.gauss.uploaded_bytes,
            "evictions": self.atoms.evictions + self.gauss.evictions,
        }
