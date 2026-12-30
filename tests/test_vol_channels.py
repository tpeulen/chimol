"""Container v2: channels and timepoints in one file.

The v2 axes are the user's ruling -- C and T both in-file -- so a channel
switch is a table lookup and a time step is a seek, never a re-read. These
pin: the on-disk schema (index columns, per-channel stats frozen at
convert), v1 files still opening (translated, not special-cased), the
per-channel draw (each channel its own LUT; Vaa3D's ChannelTable), and the
converter looping a TIFF's own C/T axes.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from chimol.core.model.volume import VolumeGrid
from chimol.render.pto import PtoReader, PtoWriter
from chimol.render.vol import (KIND_META, NAME_META, VOL_INDEX_ROW,
                               VOL_INDEX_ROW_V1, VOL_VERSION, VolIndex,
                               VolView, build_volume, build_volume_multi)

wgpu = pytest.importorskip("wgpu")


class _RecordingSink:
    """A renderer stand-in that records the volume slots and no-ops the rest."""

    def __init__(self):
        self.volumes = []

    def set_volumes(self, views):
        self.volumes.append(list(views))

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            return None
        return _noop


@pytest.fixture()
def viewer():
    from chimol.core.viewer.viewer import Viewer

    sink = _RecordingSink()
    v = Viewer(parent=None, renderer_factory=lambda *a, **k: sink)
    v._test_sink = sink
    return v


def _grid(seed, n=64, amp=1.0, offset=0.0):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n,) * 3).astype(np.float32) * 0.05
    values[n // 3: 2 * n // 3, n // 3: 2 * n // 3, n // 3: 2 * n // 3] += amp
    return VolumeGrid.from_array(values + offset, origin=(0.0, 0.0, 0.0),
                                 step=(1.0, 1.0, 1.0), name="v")


def _multi(tmp_path, n_channels=2, n_t=3, n=64):
    grids = {}
    for c in range(n_channels):
        for t in range(n_t):
            grids[f"{c}:{t}"] = _grid(10 * c + t, n=n,
                                      amp=1.0 + 0.5 * c, offset=0.1 * t)
    return build_volume_multi(grids, [str(c) for c in range(n_channels)],
                              tmp_path / "multi", levels=2)


def test_v2_meta_and_index_carry_the_axes(tmp_path):
    path = _multi(tmp_path)
    index = VolIndex.open(path)
    try:
        assert index.meta["version"] == VOL_VERSION == 2
        assert index.channels == ["0", "1"]
        assert index.n_t == 3
        assert index.table.dtype == VOL_INDEX_ROW
        assert set(index.table["channel"]) == {0, 1}
        assert set(index.table["time"]) == {0, 1, 2}
        # every (c, t) has its own full stack of tiles, at every level
        for c in (0, 1):
            for t in (0, 1, 2):
                for level in (0, 1):
                    rows = index.level_rows(level, c, t)
                    assert len(rows) > 0
        counts = {len(index.level_rows(0, c, t))
                  for c in (0, 1) for t in (0, 1, 2)}
        assert len(counts) == 1                 # uniform across (c, t)
        assert index.meta["n_tiles"] == len(index.table)
    finally:
        index.close()


def test_per_channel_stats_are_separate_and_frozen(tmp_path):
    path = _multi(tmp_path)
    index = VolIndex.open(path)
    try:
        low0, high0, _ = index.channel_stats(0)
        low1, high1, _ = index.channel_stats(1)
        # channel 1's blobs are brighter (amp 1.5 vs 1.0): its range reaches
        # higher; both start at the same noise floor + their time offsets
        assert high1 > high0
        assert low1 == pytest.approx(low0, abs=0.2)
        hist0 = np.asarray(index.channel_stats(0)[2])
        hist1 = np.asarray(index.channel_stats(1)[2])
        assert hist0.sum() > 0 and hist1.sum() > 0
        # merged across timepoints: 3 timepoints of voxels each
        assert hist0.sum() == pytest.approx(3 * 64 ** 3, rel=0.01)
    finally:
        index.close()


def test_a_v1_file_still_opens_as_the_0_0_case(tmp_path):
    """A genuine v1 file (old index dtype, version 1) opens and renders.

    Built by downgrading a v2 container through the same placeholder-index
    trick the builder uses -- what any file written before WP4 holds.
    """
    import io

    def _npy(array):
        buffer = io.BytesIO()
        np.lib.format.write_array(buffer, np.ascontiguousarray(array),
                                  allow_pickle=False)
        return buffer.getvalue()

    path = build_volume(_grid(3), tmp_path / "old", levels=2)
    v2 = VolIndex.open(path)
    meta = json.loads(json.dumps(v2.meta))
    table = v2.table.copy()
    v2.reader.close()

    downgrade = np.zeros(len(table), dtype=VOL_INDEX_ROW_V1)
    for name in ("level", "ijk", "origin", "shape", "uid", "offset",
                 "nbytes"):
        downgrade[name] = table[name]
    meta["version"] = 1                         # what a v1 file said
    meta.pop("channels", None)
    meta.pop("n_t", None)
    meta.pop("channel_stats", None)

    legacy = tmp_path / "legacy.tomo.pto"
    reader = PtoReader(path)
    try:
        # Coarsest first, the v1 order.
        order = sorted(range(len(downgrade)),
                       key=lambda r: (-int(downgrade[r]["level"]),
                                      tuple(int(v) for v in
                                            downgrade[r]["ijk"])))
        with PtoWriter(legacy) as writer:
            writer.add(NAME_META, KIND_META,
                       json.dumps(meta).encode("ascii"), encoding="json",
                       seek=True)
            index_obj = writer.add("vol.index", "vol.index",
                                   _npy(downgrade), encoding="npy",
                                   seek=True)
            fresh = np.zeros(len(downgrade), dtype=VOL_INDEX_ROW_V1)
            for r in order:
                row = downgrade[r]
                payload = bytes(reader.view[int(row["offset"]):
                                            int(row["offset"])
                                            + int(row["nbytes"])])
                obj = writer.add(f"vol.L{int(row['level'])}.{r}",
                                 "vol.tile", payload, encoding="f16")
                fresh[r] = row
                fresh[r]["uid"] = obj.uid
                fresh[r]["offset"] = obj.offset
                fresh[r]["nbytes"] = obj.size
            writer.rewrite(index_obj, _npy(fresh))
    finally:
        reader.close()

    index = VolIndex.open(legacy)
    try:
        assert index.channels == ["0"]          # the implicit v1 channel
        assert index.n_t == 1
        assert index.table.dtype == VOL_INDEX_ROW   # translated in place
        assert len(index.level_rows(0)) > 0
    finally:
        index.close()


def test_view_switches_channel_and_time(tmp_path):
    path = _multi(tmp_path)
    view = VolView.open(path)
    try:
        assert view.index.channels == ["0", "1"]
        view.channel = 1
        low1, high1, _ = view.sample_stats()
        view.channel = 0
        low0, high0, _ = view.sample_stats()
        assert high1 > high0
        # select() addresses the active channel's tiles
        _level, rows0 = view.select(np.eye(4), np.eye(4), 100.0,
                                    anchor=np.zeros(3))
        view.channel = 1
        _level, rows1 = view.select(np.eye(4), np.eye(4), 100.0,
                                    anchor=np.zeros(3))
        assert len(rows0) == len(rows1)
        assert set(rows0).isdisjoint(set(rows1))
        # time: the same channel's tiles at another timepoint
        view.channel = 0
        view.time = 2
        _level, rows_t2 = view.select(np.eye(4), np.eye(4), 100.0,
                                      anchor=np.zeros(3))
        assert set(rows_t2).isdisjoint(set(rows0))
    finally:
        view.close()


def test_channels_draw_their_own_colours(tmp_path):
    """The ChannelTable picture: two channels, red and blue, both visible."""
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    try:
        renderer = WgpuMeshRenderer(160, 120)
    except Exception as exc:                 # pragma: no cover - no adapter
        pytest.skip(f"no GPU adapter: {exc}")

    grids = {}
    rng = np.random.default_rng(9)
    noise = rng.normal(size=(48,) * 3).astype(np.float32) * 0.05
    left = noise.copy()
    left[16:32, 6:20, 16:32] += 1.4            # channel 0's blob, -x side
    right = noise.copy()
    right[16:32, 28:42, 16:32] += 1.4          # channel 1's blob, +x side
    grids["0:0"] = VolumeGrid.from_array(left, step=(1.0, 1.0, 1.0),
                                         name="left")
    grids["1:0"] = VolumeGrid.from_array(right, step=(1.0, 1.0, 1.0),
                                         name="right")
    path = build_volume_multi(grids, ["red", "blue"], tmp_path / "merge",
                              levels=2)
    view = VolView.open(path)
    try:
        view.render_mode = "mip"
        view.channel_colormaps = {0: "red-hot", 1: "blue-hot"}
        renderer.set_volume(view)
        centre = tuple(float(c) for c in view.center)
        empty = pack.pack_scene(scene.Scene(objects=[], center=centre,
                                            radius=view.radius))
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0,
                 -float(view.radius * 2.5), *centre,
                 0.1, float(view.radius * 20.0), 45.0]
        both = renderer.render(empty, state)[..., :3].astype(int)
        red_dominant = ((both[..., 0] - both[..., 2]) > 40).sum()
        blue_dominant = ((both[..., 2] - both[..., 0]) > 40).sum()
        assert red_dominant > 30 and blue_dominant > 30

        # channel 1's eye off: only red remains
        view.channels_visible = [True, False]
        only_red = renderer.render(empty, state)[..., :3].astype(int)
        assert ((only_red[..., 2] - only_red[..., 0]) > 40).sum() == 0
        assert ((only_red[..., 0] - only_red[..., 2]) > 40).sum() > 30
    finally:
        renderer.set_volume(None)
        view.close()


def test_converter_loops_a_tiffs_own_axes(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    from chimol.commands.builtin.convert import convert_volume
    from chimol.io.ome import tiff_series_layout

    # (T=2, C=2, Z=4, Y=8, X=8) -- a 4-D-per-frame lightsheet-ish series
    values = np.arange(2 * 2 * 4 * 8 * 8, dtype=np.uint16).reshape(
        2, 2, 4, 8, 8)
    source = tmp_path / "series.ome.tif"
    tifffile.imwrite(source, values, metadata={"axes": "TCZYX"})
    axes, shape = tiff_series_layout(source)
    assert "C" in axes and "T" in axes

    out = convert_volume(source, tmp_path / "series")
    index = VolIndex.open(out)
    try:
        assert index.channels == ["0", "1"]
        assert index.n_t == 2
        assert index.meta["n_tiles"] == len(index.table)
    finally:
        index.close()


def test_playback_steps_a_time_series(viewer, tmp_path):
    """PRD-126 WP5: the trajectory clock drives a 4-D container.

    The timeline grows from the volume's own ``n_t`` and
    ``set_frame_position`` steps ``view.time`` -- the same play/pause/scrub
    a trajectory uses, because the clock only ever asked for the count.
    """
    grids = {f"0:{t}": _grid(40 + t, n=48, offset=0.1 * t) for t in range(4)}
    path = build_volume_multi(grids, ["0"], tmp_path / "series", levels=1)
    viewer.open_volume(path, fit_camera=False)
    view = viewer.volume
    assert view.index.n_t == 4
    # the timeline grew from the volume alone
    assert viewer.get_total_frames() >= 4
    for t in (1, 2, 3, 0):
        viewer.set_frame_position(float(t))
        assert view.time == t
    # the frames publish on the bus like any trajectory frame
    seen = []
    viewer.bus.subscribe("frame.changed", seen.append)
    viewer.set_frame_position(2.0)
    assert seen and abs(float(seen[-1]) - 2.0) < 1e-9
    viewer.close_volume()
