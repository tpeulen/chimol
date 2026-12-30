"""The `.tomo.pto` volume container: tiles, mips, windows, and the level rule.

A container built from any :class:`~chimol.core.model.volume.Grid` must read
back the same field -- at level 0 exactly, at coarser levels as a 2x2x2 box
filter -- through the windowed API, whether it was opened by mapping the file
or over byte ranges. These are the invariants the GPU side and the converter
stand on.
"""
from __future__ import annotations

import io
import json

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.render.vol import (
    TILE,
    VolIndex,
    VolView,
    build_volume,
    level_count,
    level_shape,
)


def _demo_grid(shape=(70, 66, 130), step=(1.0, 1.0, 2.0), seed=3):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=shape).astype(np.float32)
    values[10:30, 10:30, 40:80] += 6.0            # a bright blob, to find
    return VolumeGrid.from_array(values, origin=(5.0, 6.0, 7.0), step=step,
                                 name="demo")


def _proj_scale(view, fov_deg=45.0, height=480):
    return float(height / (2.0 * np.tan(np.radians(fov_deg) / 2.0)))


def test_level_shapes_and_count():
    assert level_shape((70, 66, 130), 1) == (35, 33, 65)
    assert level_shape((70, 66, 130), 3) == (9, 9, 17)
    assert level_count((70, 66, 130)) == level_count((130, 66, 70))
    assert level_shape((8, 8, 8), 3) == (1, 1, 1)
    assert level_count((1, 1, 1)) == 1


def test_build_and_read_level_zero(tmp_path):
    grid = _demo_grid()
    path = build_volume(grid, tmp_path / "demo")
    assert path.name == "demo.tomo.pto"
    view = VolView.open(path)
    try:
        assert view.index.shape == grid.shape
        assert np.allclose(view.index.step, (1.0, 1.0, 2.0))
        assert np.allclose(view.index.origin, (5.0, 6.0, 7.0))
        # a windowed read through the container equals the source's window
        got = view.read_level_box(0, ((10, 40), (10, 40), (20, 60)))
        want = grid.values[10:40, 10:40, 20:60]
        assert got.shape == want.shape
        assert np.allclose(got, want, atol=5e-3)  # tiles store f16
        # whole-volume read equals the whole source
        whole = view.read_level_box(0, ((0, 70), (0, 66), (0, 130)))
        assert np.allclose(whole, grid.values, atol=5e-3)
        # stats travel in the meta
        low, high, counts = view.sample_stats()
        assert low <= -1.0 and high >= 6.0
        assert counts.sum() > 0
    finally:
        view.close()


def test_mip_levels_are_box_filters(tmp_path):
    grid = _demo_grid(shape=(64, 64, 64))
    path = build_volume(grid, tmp_path / "mip")
    view = VolView.open(path)
    try:
        # every level of the ladder exists and is the 2x2x2 mean of the last
        previous = grid.values
        for level in range(1, view.index.levels):
            got = view.read_level_box(level, ((0, 64), (0, 64), (0, 64)))
            want = previous.reshape(got.shape[0], 2, got.shape[1], 2,
                                    got.shape[2], 2).mean(axis=(1, 3, 5))
            assert got.shape == want.shape
            assert np.allclose(got, want, atol=5e-3)
            previous = want
    finally:
        view.close()


def test_edge_tiles_are_partial(tmp_path):
    # 70 is not a multiple of TILE: the last tile of each axis is partial.
    grid = _demo_grid()
    path = build_volume(grid, tmp_path / "edge")
    view = VolView.open(path)
    try:
        rows = view.index.level_rows(0)
        shapes = {tuple(int(v) for v in view.index.table[r]["shape"])
                  for r in rows}
        assert (TILE, TILE, TILE) in shapes            # the interior tile
        assert any(s[0] == 70 - TILE for s in shapes)  # the x edge
        assert any(s[2] == 130 - 2 * TILE for s in shapes)
        whole = view.read_level_box(0, ((0, 70), (0, 66), (0, 130)))
        assert whole.shape == (70, 66, 130)
    finally:
        view.close()


def test_open_stream_reads_the_same_field(tmp_path):
    """The Range path (what a page uses) and the mapped path agree."""
    grid = _demo_grid(shape=(64, 64, 64))
    path = build_volume(grid, tmp_path / "stream")
    raw = path.read_bytes()

    def fetch(offset, nbytes):
        return raw[offset:offset + nbytes]

    index = VolIndex.open_stream(fetch, len(raw), str(path))
    view = VolView.open.__func__.__wrapped__ if False else None  # noqa: F841
    try:
        table = index.table
        assert len(table) == index.meta["n_tiles"]
        # read one tile through the range view
        row = table[0]
        payload = index.reader.view[int(row["offset"]):
                                    int(row["offset"]) + int(row["nbytes"])]
        tile = np.frombuffer(payload, dtype="<f2").astype(
            np.float32).reshape(tuple(int(v) for v in row["shape"]))
        origin = tuple(int(v) for v in row["origin"])
        want = grid.values[origin[0]:origin[0] + int(row["shape"][0]),
                           origin[1]:origin[1] + int(row["shape"][1]),
                           origin[2]:origin[2] + int(row["shape"][2])]
        assert np.allclose(tile, want, atol=5e-3)
    finally:
        index.close()


def test_version_mismatch_is_refused(tmp_path):
    grid = _demo_grid(shape=(8, 8, 8))
    path = build_volume(grid, tmp_path / "old")
    # corrupt the version in the meta object by rebuilding the index text:
    # simplest is to patch the file's meta payload through the reader
    index = VolIndex.open(path)
    meta = dict(index.meta)
    meta["version"] = 999
    index.close()
    # rewrite the meta in place -- same length is not guaranteed, so rebuild
    # via the public API instead: assert refusal by building a fake reader
    from chimol.render.pto import PtoReader, PtoWriter
    src = PtoReader(path)
    try:
        with PtoWriter(tmp_path / "bad.tomo.pto") as w:
            for obj in src.objects():
                data = bytes(src.data(obj))
                if obj.kind == "vol.meta":
                    meta2 = json.loads(data)
                    meta2["version"] = 999
                    data = json.dumps(meta2).encode("ascii")
                w.add(obj.name, obj.kind, data, uid=obj.uid,
                      encoding=obj.encoding, seek=obj.name == "vol.index")
        with pytest.raises(ValueError):
            VolIndex.open(tmp_path / "bad.tomo.pto")
    finally:
        src.close()


def test_select_picks_a_level_and_culls(tmp_path):
    grid = _demo_grid()
    path = build_volume(grid, tmp_path / "sel")
    view = VolView.open(path)
    try:
        # A camera looking at the whole volume from afar: coarse.
        distance = 3.0 * view.radius
        eye = np.array([0.0, 0.0, -distance])
        target = view.center
        z = target - eye
        z /= np.linalg.norm(z)
        up = np.array([0.0, 1.0, 0.0])
        x = np.cross(up, z) / np.linalg.norm(np.cross(up, z))
        y = np.cross(z, x)
        camera = np.eye(4)
        camera[:3, 0], camera[:3, 1], camera[:3, 2] = x, y, -z
        camera[:3, 3] = -(camera[:3, :3] @ eye)
        view_m = camera
        from chimol.render.wgpu_backend import perspective
        proj = perspective(45.0, 1.0, 1.0, distance * 10.0)
        mvp = proj @ view_m
        # World-space matrices throughout: no anchor subtraction.
        level, rows = view.select(mvp, view_m, _proj_scale(view_m), None)
        assert 0 <= level < view.index.levels
        assert view.stats["tiles"] == len(rows)
        assert len(rows) <= view.max_tiles
        # every reported row is at that level and has payload bytes
        for r in rows:
            row = view.index.table[int(r)]
            assert int(row["level"]) == level
            assert int(row["nbytes"]) == 2 * int(np.prod(
                [int(v) for v in row["shape"]]))   # tiles store half floats
        # a camera aimed away sees nothing
        # a camera beyond the volume, looking away from it, sees nothing
        away = np.eye(4)
        zc = -z                              # forward is +z: back to the eye
        xc = np.cross(up, zc) / np.linalg.norm(np.cross(up, zc))
        yc = np.cross(zc, xc)
        away[:3, 0], away[:3, 1], away[:3, 2] = xc, yc, zc
        eye2 = target + z * 3.0 * view.radius
        away[:3, 3] = -(away[:3, :3] @ eye2)
        _, none_rows = view.select(proj @ away, away, _proj_scale(away), None)
        assert len(none_rows) == 0
    finally:
        view.close()


def test_residency_is_budgeted(tmp_path):
    grid = _demo_grid()
    path = build_volume(grid, tmp_path / "res")
    view = VolView.open(path, resident_bytes=2 * 1024 * 1024)
    try:
        rows = view.index.level_rows(0)
        for r in rows[:16]:
            view.residency.tile(int(r))
        assert view.residency.resident_bytes <= 2 * 1024 * 1024 + TILE ** 3 * 4
        assert view.residency.stats["evictions"] > 0
    finally:
        view.close()
