"""The container's structural invariants, on a synthetic instanced build.

These exist because three defects lived in `build_chm` at once and none of
them was visible from a rendered frame:

* the **prototype stood in the world as a ghost copy**. The placement loop
  left the prototype's own records indexed and only appended the *other*
  placements, which is right only if some placement is the identity. A
  PetWorld object is placed where it belongs and nowhere in its own frame, so
  the container gained an extra copy of every object -- 85,000 atoms indexed
  where 73,000 were asked for -- hanging off no root at all.
* the **coarse levels were fitted per copy**. The pyramid was built over the
  placed leaves, so every copy got its own parents: 1,937 distinct L1 payloads
  for 140 objects, 801 MB of a 1,073 MB file, while the leaves under them were
  already sharing 30 rows per payload.
* **`roots` inferred what it could have read.** It took the top level and
  checked that none of *it* had a parent, which says nothing about parentless
  rows further down -- and per-object pyramids of unequal depth leave plenty.

Each shows up here as a counted invariant rather than as a wrong picture.
"""
from __future__ import annotations


import numpy as np
import pytest

from chimol.render.chm import (
    ChmIndex, _ChunkRecord, _decode_chunk, build_chm,
)


def _model():
    """Three prototypes, each placed several times, none in its own frame."""
    rng = np.random.default_rng(7)
    coords, radii, objects, first = [], [], [], 0
    for k, n_at in enumerate((5000, 9000, 3000)):
        coords.append(rng.normal(0, 6.0, (n_at, 3)) + k * 30.0)
        radii.append(np.full(n_at, 1.6))
        placements = []
        for j in range((5, 3, 7)[k]):
            angle = 0.7 * j + k + 1.0        # never zero: no identity placement
            rot = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                            [np.sin(angle), np.cos(angle), 0.0],
                            [0.0, 0.0, 1.0]])
            matrix = np.eye(4)
            matrix[:3, :3] = rot
            matrix[:3, 3] = (j * 90.0, k * 70.0, j * 11.0)
            placements.append(matrix)
        objects.append((first, n_at, np.asarray(placements)))
        first += n_at
    coords = np.concatenate(coords)
    return coords, np.concatenate(radii), objects


@pytest.fixture(scope="module")
def container(tmp_path_factory):
    coords, radii, objects = _model()
    rgba = np.tile([[0.6, 0.7, 0.8, 1.0]], (len(coords), 1))
    path = tmp_path_factory.mktemp("chm") / "check.chm.pto"
    build_chm(coords, radii, rgba, None, path, levels=4, chunk_atoms=1024,
              objects=objects)
    index = ChmIndex.open(path)
    yield index, objects
    index.close()


def test_levels_are_contiguous_and_ascending(container):
    """`_level_span`'s binary search -- and `roots` through it -- needs this."""
    index, _objects = container
    level = np.asarray(index.table["level"])
    assert np.all(np.diff(level) >= 0)
    assert np.array_equal(np.asarray(index.table["id"]), np.arange(len(level)))


def test_every_chunk_hangs_off_a_root(container):
    index, _objects = container
    parent = np.asarray(index.table["parent"])
    level = np.asarray(index.table["level"])
    kids = parent >= 0
    assert np.all(parent[kids] < len(parent))
    assert np.all(level[parent[kids]] > level[kids]), "a parent is a level up"

    seen, stack = set(), [int(x) for x in index.roots]
    while stack:
        chunk = stack.pop()
        if chunk in seen:
            continue
        seen.add(chunk)
        stack.extend(int(c) for c in index.children(chunk))
    assert len(seen) == len(index.table)


def test_roots_are_recorded_not_inferred(container):
    index, _objects = container
    parent = np.asarray(index.table["parent"])
    assert np.array_equal(np.sort(index.roots), np.flatnonzero(parent < 0))


def test_the_prototype_is_not_an_extra_copy(container):
    """Atoms indexed == atoms placed, with no placement in the prototype frame."""
    index, objects = container
    level0 = np.asarray(index.table["level"]) == 0
    placed = sum(count * len(matrices) for _first, count, matrices in objects)
    assert int(index.table["count"][level0].sum()) == placed


@pytest.mark.parametrize("level", [0, 1])
def test_payloads_are_shared_between_copies(container, level):
    """Leaves *and* parents: a copy is an index row, not a copy of the rows."""
    index, _objects = container
    rows = np.asarray(index.table["level"]) == level
    payloads = {(int(o), int(n))
                for o, n in zip(index.table["offset"][rows],
                                index.table["nbytes"][rows])}
    assert len(payloads) < int(rows.sum())


def test_a_shared_payload_decodes_to_two_places(container):
    """Same bytes, two positions, one shape -- the point of the whole scheme."""
    index, _objects = container
    table = index.table
    level0 = np.flatnonzero(np.asarray(table["level"]) == 0)
    by_payload: dict[int, list[int]] = {}
    for position in level0:
        by_payload.setdefault(int(table["offset"][position]), []).append(int(position))
    shared = next(v for v in by_payload.values() if len(v) > 1)

    class _Bytes:                    # `_decode_chunk` asks a writer for bytes
        def read(self, _obj):
            return self.payload

    reader = _Bytes()

    def points(position):
        reader.payload = index.reader.view[
            int(table["offset"][position]):
            int(table["offset"][position]) + int(table["nbytes"][position])]
        record = _ChunkRecord(
            level=0, first=0, count=int(table["count"][position]),
            lo=table["bounds"][position][:3], hi=table["bounds"][position][3:],
            center=table["center"][position], radius=float(table["radius"][position]),
            anchor=table["anchor"][position],
            pos_scale=float(table["pos_scale"][position]),
            r_min=float(table["r_min"][position]), r_max=float(table["r_max"][position]),
            bead=float(table["bead"][position]), avg_rgba=table["avg_rgba"][position],
            kind=int(table["kind"][position]), uid=int(table["uid"][position]),
            offset=int(table["offset"][position]), nbytes=int(table["nbytes"][position]),
            rot=np.asarray(table["rot"][position], dtype=float))
        return _decode_chunk(reader, record)[0]

    first, second = points(shared[0]), points(shared[1])
    assert not np.allclose(first, second, atol=1e-3)
    assert np.allclose(
        np.sort(np.linalg.norm(first - first.mean(axis=0), axis=1)),
        np.sort(np.linalg.norm(second - second.mean(axis=0), axis=1)), atol=0.2)
    # And the index's bounds tell the truth about where they landed.
    box = table["bounds"][shared[0]]
    assert np.all(first >= box[:3] - 2.0) and np.all(first <= box[3:] + 2.0)


def test_placements_do_not_compose(container):
    """Each copy carries one transform, not the ones before it.

    The first placement *overwrites* the prototype's record, so placing the
    next one from that record would chain both transforms and fling copies
    away geometrically. The builder places from a pristine snapshot; this is
    what says so: every copy's chunk centres are the prototype's centres under
    exactly one placement, and the copies land where the placements say.
    """
    index, objects = container
    table = index.table
    level0 = np.flatnonzero(np.asarray(table["level"]) == 0)
    centres = np.asarray([table["center"][p] for p in level0])

    wanted = []
    for _first, count, matrices in objects:
        # The prototype's own chunk centres are unknown here, but a copy's
        # centroid is the prototype centroid under its placement, so the set of
        # per-object copy centroids is a rigid image of the placement list.
        for matrix in matrices:
            wanted.append(matrix[:3, 3])
    wanted = np.asarray(wanted)

    # Every placement has chunks near it; nothing is flung to a composed
    # position, which would sit far outside the placements' own extent.
    reach = float(np.linalg.norm(wanted.max(axis=0) - wanted.min(axis=0)))
    spread = float(np.linalg.norm(centres.max(axis=0) - centres.min(axis=0)))
    assert spread < reach + 200.0, (spread, reach)
    for target in wanted:
        assert np.min(np.linalg.norm(centres - target, axis=1)) < 120.0


@pytest.mark.parametrize("codec", ["lz4", "zstd", "brotli",
                                  "lz4+delta", "zstd+delta", "brotli+delta"])
def test_codec_round_trips_and_shrinks(tmp_path, codec):
    """A compressed container decodes to the same rows, chunk by chunk.

    Per chunk, not per file: residency and a `Range` request both address one
    chunk, so each has to stand on its own. The test asserts that too -- every
    payload is decoded independently, in whatever order.
    """
    pytest.importorskip({"lz4": "lz4", "zstd": "zstandard",
                         "brotli": "brotli"}[codec.split("+")[0]])
    coords, radii, objects = _model()
    rgba = np.tile([[0.6, 0.7, 0.8, 1.0]], (len(coords), 1))

    plain = build_chm(coords, radii, rgba, None, tmp_path / "plain.chm.pto",
                      levels=3, chunk_atoms=1024, objects=objects)
    packed = build_chm(coords, radii, rgba, None, tmp_path / "packed.chm.pto",
                       levels=3, chunk_atoms=1024, objects=objects, codec=codec)
    assert packed.stat().st_size < plain.stat().st_size

    from chimol.render.chm import ChunkResidency

    a, b = ChmIndex.open(plain), ChmIndex.open(packed)
    try:
        assert a.meta["n_atoms"] == b.meta["n_atoms"]
        assert len(a.table) == len(b.table)
        left = ChunkResidency(a, 1 << 30)
        right = ChunkResidency(b, 1 << 30)
        # Reverse order: a chunk that only decodes after its neighbours have
        # would pass a forward walk and fail a real traversal.
        for chunk in reversed(range(len(a.table))):
            assert bytes(left.rows(chunk)) == bytes(right.rows(chunk)), chunk
    finally:
        a.close()
        b.close()


def test_codec_is_named_in_the_payload_encoding(tmp_path):
    """A reader that does not know the codec must be able to see that."""
    pytest.importorskip("zstandard")
    coords, radii, objects = _model()
    rgba = np.tile([[0.6, 0.7, 0.8, 1.0]], (len(coords), 1))
    path = build_chm(coords, radii, rgba, None, tmp_path / "z.chm.pto",
                     levels=3, chunk_atoms=1024, objects=objects, codec="zstd")
    index = ChmIndex.open(path)
    try:
        assert index.meta["codec"] == "zstd"
        encodings = {o.encoding for o in index.reader.objects()
                     if o.kind in ("chm.chunk", "chm.gauss")}
        assert encodings <= {"row16+zstd", "gauss24+zstd"}
        # The layout is in there too, so a reader can tell one from the other.
        assert all(e.endswith("+zstd") for e in encodings)
    finally:
        index.close()


def test_a_coarse_level_is_actually_a_level_smaller(tmp_path):
    """Each level up holds at most a chunk's worth per chunk, and shrinks.

    The ladder assumes 8:1 because an octree cell holds eight of the cells
    below it -- true of a solid, false of a surface, and a cell-scale model is
    mostly membrane. Stepping the cell size alone gave 1.8:1 between the two
    coarsest levels of the mushroom container, which is how 361 MB of a 538 MB
    file ended up in the two levels almost nothing looks at.
    """
    rng = np.random.default_rng(11)
    # A *shell*: the geometry that breaks the 8:1 assumption.
    direction = rng.normal(size=(60_000, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    coords = direction * (100.0 + rng.normal(0, 1.5, (60_000, 1)))
    radii = np.full(len(coords), 1.6)
    rgba = np.tile([[0.5, 0.6, 0.7, 1.0]], (len(coords), 1))

    budget = 2048
    path = build_chm(coords, radii, rgba, None, tmp_path / "shell.chm.pto",
                     levels=5, chunk_atoms=budget)
    index = ChmIndex.open(path)
    try:
        level = np.asarray(index.table["level"])
        count = np.asarray(index.table["count"])
        held = []
        for which in range(int(level.max()) + 1):
            rows = level == which
            assert int(count[rows].max()) <= budget, (which, int(count[rows].max()))
            held.append(int(count[rows].sum()))
        # Every level up is a real reduction, not a rename of the one below.
        for below, above in zip(held, held[1:]):
            assert above * 2 <= below, (below, above)
    finally:
        index.close()


def test_codec_is_chosen_by_where_the_bytes_come_from():
    """`min(bandwidth * ratio, decode)` -- not "disk" versus "network".

    The machine this was written on has a 3,011 MB/s internal disk and a 50
    MB/s SD card mounted as local storage, and they want opposite codecs. A
    rule of thumb picks one of them wrong by a factor of four.
    """
    from chimol.render.chm import CODEC_PROFILE, codec_for

    assert codec_for(3011.0) == "lz4", "an NVMe is decode-bound"
    assert codec_for(1.25) == "brotli+delta", "a 10 Mbit wire is ratio-bound"
    assert codec_for(50.0) == "brotli+delta", "so is a slow card"

    # The layout follows the same arithmetic: field-major with delta-coded
    # positions buys ratio and costs the weave back into interleaved rows, so
    # a fast source takes the plain layout and a slow one takes the transform.
    assert not codec_for(3011.0).endswith("+delta")
    assert codec_for(1.25).endswith("+delta")

    # Every choice really is the best of the profile at that bandwidth.
    for mbps in (1.25, 50.0, 300.0, 3011.0):
        chosen = codec_for(mbps)
        rate = min(mbps * CODEC_PROFILE[chosen][0], CODEC_PROFILE[chosen][1])
        for other, (ratio, decode, _encode) in CODEC_PROFILE.items():
            if other:
                assert rate >= min(mbps * ratio, decode) - 1e-9, (mbps, other)

    # **A codec nobody can wait for is not a candidate either.** The selector
    # saw only read speed, measured the demo cache onto an SD card, and picked
    # brotli -- which reads fastest there and encodes at 0.3 MB/s, so the demo's
    # 90 MB of rows took 283 seconds to build and the first run looked hung.
    assert codec_for(93.0) == "brotli", "with no payload named, ratio wins"
    slow = codec_for(93.0, payload_mb=90.0)
    assert not slow.startswith("brotli"), slow
    encode = CODEC_PROFILE[slow][2]
    assert 90.0 / encode <= 30.0, (slow, encode)
    # A small payload can still afford the slow codec.
    assert codec_for(93.0, payload_mb=2.0) == "brotli"
    # An explicit budget overrules either way.
    assert codec_for(93.0, payload_mb=90.0, build_seconds=10_000) == "brotli"

    # And "no codec" is never chosen by default: uncompressed rows are mapped
    # rather than read, so they would win on throughput at every fast source
    # and lose 1.44x of the space that is the actual constraint.
    assert codec_for(3011.0, uncompressed=True) == ""
    assert codec_for(3011.0) != ""


def test_probe_measures_the_device_not_the_cache(tmp_path):
    """It must not read back its own just-written pages.

    A first version set `F_NOCACHE` only on the read; the write had already
    filled the cache, and it reported 4,414 MB/s for a card that does 50.
    """
    from chimol.render.chm import probe_read_mbps

    speed = probe_read_mbps(tmp_path / "anything", 8 << 20)
    assert speed is not None and speed > 0
    assert speed < 100_000, "measuring memcpy, not a device"

    # And an unmeasurable place must not read as "fast": failing open to an
    # NVMe picks lz4, the worst of the three on a slow device.
    from chimol.render.chm import default_codec

    (tmp_path / "file").write_text("no folder")
    nowhere = tmp_path / "file" / "deep" / "x"
    assert probe_read_mbps(nowhere) is None
    assert default_codec(nowhere) in ("zstd", "")


def test_a_coarser_level_has_bigger_stand_ins(tmp_path):
    """A level up must stand for its region, not sample it.

    `_level_shift` used to raise the cell size only until a chunk *fit* its
    budget, and fitting is not coarsening: at the cap of an instanced container
    it stopped with cells still small enough to resolve individual objects, so
    level 3 covered a 24,682 A region with 8,057 Gaussians of 3.4 A -- beads
    *smaller* than level 2's 8.54 -- scattered 1,231 A apart. The file and the
    frame both paid for it (116 MB and 497 ms against 54 and 174), and the
    give-away is this: the bead of a level was below the bead of its children.
    """
    rng = np.random.default_rng(19)
    # Compact objects scattered far apart: the shape that exposed it, since a
    # cap group then spans much more than any one object.
    coords, radii, objects, first = [], [], [], 0
    for k in range(12):
        blob = rng.normal(0, 4.0, (2000, 3))
        coords.append(blob)
        radii.append(np.full(2000, 1.6))
        matrix = np.eye(4)
        matrix[:3, 3] = rng.uniform(-4000, 4000, 3)
        objects.append((first, 2000, np.asarray([matrix])))
        first += 2000
    coords = np.concatenate(coords)
    rgba = np.tile([[0.5, 0.6, 0.7, 1.0]], (len(coords), 1))

    path = build_chm(coords, np.concatenate(radii), rgba, None,
                     tmp_path / "far.chm.pto", levels=5, chunk_atoms=512,
                     objects=objects)
    index = ChmIndex.open(path)
    try:
        level = np.asarray(index.table["level"])
        bead = np.asarray(index.table["bead"], dtype=float)
        count = np.asarray(index.table["count"], dtype=float)
        sizes, rows = [], []
        for which in range(int(level.max()) + 1):
            here = level == which
            if not here.any():
                continue
            sizes.append(float(np.median(bead[here])))
            rows.append(float(np.median(count[here])))
        for below, above in zip(sizes, sizes[1:]):
            assert above > below, (sizes, "a level up shrank its stand-ins")
        for below, above in zip(rows, rows[1:]):
            assert above <= below, (rows, "a level up did not decimate")
    finally:
        index.close()


def test_the_streaming_demo_path_renders(tmp_path):
    """Build a container, open it, draw it -- the demo's whole path.

    Everything else here checks the container's *structure*; this checks that
    the thing a user opens produces pixels. It exists because the streaming
    demo broke twice in one day for reasons no structural test could see: a
    format bump left the cached container unreadable, and the rebuild then
    chose a codec that encodes at 0.3 MB/s, so the demo sat for 283 seconds
    looking hung. Neither showed up as a wrong picture -- only as no picture.
    """
    pytest.importorskip("wgpu")
    try:
        from chimol.render import pack, scene
        from chimol.render.chm import ChunkResidency, ContainerView
        from chimol.render.wgpu_backend import WgpuMeshRenderer
    except Exception as exc:                     # pragma: no cover - no GPU here
        pytest.skip(f"no renderer: {exc}")

    rng = np.random.default_rng(23)
    coords = rng.normal(0, 30.0, (40_000, 3))
    radii = np.full(len(coords), 1.6)
    rgba = np.tile([[0.6, 0.7, 0.8, 1.0]], (len(coords), 1))
    path = build_chm(coords, radii, rgba, None, tmp_path / "demo.chm.pto",
                     levels=4, chunk_atoms=2048)

    index = ChmIndex.open(path)
    try:
        view = ContainerView(index=index,
                             residency=ChunkResidency(index, 64 << 20))
        try:
            renderer = WgpuMeshRenderer(320, 240)
        except Exception as exc:                 # pragma: no cover - no adapter
            pytest.skip(f"no GPU adapter: {exc}")
        empty = pack.pack_scene(scene.Scene(objects=[], center=tuple(view.center),
                                            radius=view.radius))
        from chimol.core.camera.view_state import unpack_view_state
        from chimol.render.wgpu_backend import perspective, view_matrix

        drawn = []
        for multiple in (3.0, 1.0, 0.3):
            distance = view.radius * multiple
            state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -float(distance),
                     *view.center, 0.1, float(view.radius * 20.0), 45.0]
            camera = unpack_view_state(state)
            anchor = np.asarray(view.center, dtype=np.float64)
            look = view_matrix(camera.rotation,
                               np.asarray(camera.target, np.float64) - anchor,
                               camera.distance, camera.shift)
            projection = perspective(camera.fov, 320 / 240,
                                     max(camera.near, 1e-3), camera.far)
            view.select(projection @ look, look,
                        proj_scale=renderer.point_scale(camera.fov), anchor=anchor)
            image = renderer.render(empty, state, container=view)
            drawn.append(int((image.sum(axis=2) > 10).sum()))
        assert all(lit > 100 for lit in drawn), drawn
    finally:
        index.close()


def test_the_ladder_steps_by_about_eight(tmp_path):
    """A level holds roughly an eighth of the one below -- not a thirty-fifth.

    An octree shift moves the cell count by a whole factor of eight, so the
    ideal ratio is usually not on the menu: on the demo one shift gave 4.3:1
    and the next 34.7:1. The rule was "at most 8:1", which took the coarse one
    every time and built a ladder at **35:1 a level**, beads jumping 7.00 A to
    64.11 A in a single step. With nothing in between, a mid-range camera
    cannot use the coarse level anywhere it would show, so it refuses it and
    draws every atom: measured at 3.57M atoms where the fixed ladder needs
    881k. Popping, "some parts too fine and some too coarse", and a slow middle
    distance were all that one gap.
    """
    rng = np.random.default_rng(31)
    coords = rng.normal(0, 90.0, (400_000, 3))
    radii = np.full(len(coords), 1.6)
    rgba = np.tile([[0.5, 0.6, 0.7, 1.0]], (len(coords), 1))
    path = build_chm(coords, radii, rgba, None, tmp_path / "ladder.chm.pto",
                     levels=7, chunk_atoms=4096)
    index = ChmIndex.open(path)
    try:
        level = np.asarray(index.table["level"])
        held, beads = [], []
        for which in range(int(level.max()) + 1):
            here = level == which
            if not here.any():
                continue
            held.append(int(index.table["count"][here].sum()))
            beads.append(float(np.median(np.asarray(index.table["bead"][here],
                                                    dtype=float))))
        assert len(held) >= 3, held
        for below, above in zip(held, held[1:]):
            ratio = below / max(above, 1)
            assert 2.0 <= ratio <= 16.0, (held, ratio)
        # And the stand-ins grow smoothly with it -- a step a fade can hide.
        for below, above in zip(beads, beads[1:]):
            assert 1.2 <= above / below <= 6.0, (beads, above / below)
    finally:
        index.close()


def test_off_screen_geometry_cannot_change_the_picture(tmp_path):
    """Culling what is off screen must not alter what is on it.

    This is the invariant that a whole day's artefacts violated. A sphere at or
    beside the eye had its impostor quad scaled by ``axis * axis``, where
    ``axis = |c| / -c.z`` -- about 1.2 inside a 45 degree frustum and **seven
    hundred** for a sphere nearly perpendicular to the view. The quad then
    reached millions of angstroms, the ray test's discriminant lost precision
    and came out NaN, and `disc < 0.0` does not catch NaN -- so the fragment
    was shaded at a NaN position. Those were the coloured streaks.

    It showed up as *sub-chunk culling being wrong*, because slicing changed
    whether that garbage was submitted: on the demo, the worst of 54 camera
    angles differed from the unsliced render in 13.15% of its pixels. Nothing
    about the slicing was wrong. This test states the invariant directly, so
    the next quad-bounding mistake is caught here rather than by eye.
    """
    pytest.importorskip("wgpu")
    try:
        from chimol.render import pack, scene
        from chimol.render.chm import ChunkResidency, ContainerView
        from chimol.render.wgpu_backend import WgpuMeshRenderer
        from chimol.core.camera.view_state import unpack_view_state
        from chimol.render.wgpu_backend import perspective, view_matrix
    except Exception as exc:                     # pragma: no cover - no GPU
        pytest.skip(f"no renderer: {exc}")

    rng = np.random.default_rng(41)
    # A shell, viewed from inside: the case that puts geometry beside and
    # behind the eye at once.
    direction = rng.normal(size=(120_000, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    coords = direction * (200.0 + rng.normal(0, 6.0, (120_000, 1)))
    rgba = np.tile([[0.6, 0.7, 0.8, 1.0]], (len(coords), 1))
    path = build_chm(coords, np.full(len(coords), 2.0), rgba, None,
                     tmp_path / "shell.chm.pto", levels=5, chunk_atoms=4096)

    index = ChmIndex.open(path)
    try:
        try:
            renderer = WgpuMeshRenderer(320, 256)
        except Exception as exc:                 # pragma: no cover - no adapter
            pytest.skip(f"no GPU adapter: {exc}")

        def frame(subdivide_px):
            view = ContainerView(index=index,
                                 residency=ChunkResidency(index, 64 << 20))
            view.adaptive = False
            view.detail_px = 9.0
            was = WgpuMeshRenderer.CHUNK_SUBDIVIDE_PX
            WgpuMeshRenderer.CHUNK_SUBDIVIDE_PX = subdivide_px
            try:
                empty = pack.pack_scene(scene.Scene(
                    objects=[], center=tuple(view.center), radius=view.radius))
                shots = []
                for yaw_step in range(4):
                    yaw = yaw_step * (np.pi / 2)
                    cos, sin = float(np.cos(yaw)), float(np.sin(yaw))
                    state = [cos, 0.0, sin, 0.0, 1.0, 0.0, -sin, 0.0, cos,
                             0.0, 0.0, -float(view.radius * 0.15),
                             *view.center, 0.1, float(view.radius * 20.0), 45.0]
                    camera = unpack_view_state(state)
                    anchor = np.asarray(view.center, dtype=np.float64)
                    look = view_matrix(
                        camera.rotation,
                        np.asarray(camera.target, np.float64) - anchor,
                        camera.distance, camera.shift)
                    projection = perspective(camera.fov, 320 / 256,
                                             max(camera.near, 1e-3), camera.far)
                    view.select(projection @ look, look,
                                proj_scale=renderer.point_scale(camera.fov),
                                anchor=anchor)
                    shots.append(renderer.render(
                        empty, state, container=view)[:, :, :3].astype(np.int16))
                return shots
            finally:
                WgpuMeshRenderer.CHUNK_SUBDIVIDE_PX = was

        sliced, whole = frame(3.0), frame(0.0)
        for i, (a, b) in enumerate(zip(sliced, whole)):
            changed = float((np.abs(a - b).max(axis=2) > 16).mean())
            assert changed < 0.005, (i, changed)
    finally:
        index.close()


def test_a_container_refuses_to_open_without_its_codec(tmp_path):
    """A missing codec is a fact about the file, knowable before drawing.

    It used to surface as `ModuleNotFoundError` from inside `ChunkResidency`,
    which the *draw* calls: every chunk of every frame raised, each frame died
    half-finished, and the window showed the clear colour. Reported as "the
    screen turns magenta", six hundred draw errors deep, with the real cause --
    a container written with lz4 on a machine that had it, opened on one that
    did not -- nowhere in sight until the traceback was read.
    """
    pytest.importorskip("zstandard")
    import chimol.render.chm as chm

    coords, radii, objects = _model()
    rgba = np.tile([[0.6, 0.7, 0.8, 1.0]], (len(coords), 1))
    path = build_chm(coords, radii, rgba, None, tmp_path / "z.chm.pto",
                     levels=3, chunk_atoms=1024, objects=objects, codec="zstd")

    real = chm._codec_available
    chm._codec_available = lambda codec: False if "zstd" in codec else real(codec)
    try:
        with pytest.raises(ValueError) as caught:
            ChmIndex.open(path)
        message = str(caught.value)
        assert "zstd" in message, message
        assert "zstandard" in message, "it must name the module to install"
    finally:
        chm._codec_available = real

    index = ChmIndex.open(path)          # and opens when the codec is there
    try:
        assert index.meta["codec"] == "zstd"
    finally:
        index.close()


def test_the_default_codec_is_one_every_reader_has():
    """`codec_for` may only choose codecs the format guarantees.

    A container is a file other machines open. Choosing by what happened to be
    installed where it was *written* is how one came to be written with lz4 and
    handed to an environment without it.
    """
    from chimol.render.chm import CODEC_PORTABLE, codec_for

    for bandwidth in (1.25, 50.0, 300.0, 3011.0):
        for payload in (None, 2.0, 90.0):
            assert codec_for(bandwidth, payload_mb=payload) in CODEC_PORTABLE
