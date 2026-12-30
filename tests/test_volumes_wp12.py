"""PRD-128 WP12: empty-space skipping, gradient lighting, surfaces coloured by
geometry and by a map, and maps shown near atoms.

Asserted on rendered pixels (and the GPU's own frame time for the skipping):
the skipped raymarch draws the unskipped picture bit for bit while costing a
fraction of it on a sparse volume; a lit volume differs from an unlit one;
a surface coloured by height runs from one end of the palette to the other
across the screen; colouring by a map that *is* the height draws the same
picture; ``volume_zone`` keeps only the contour near the atoms.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wgpu")

ROOT = Path(__file__).resolve().parents[1]
PDB = ROOT / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture(autouse=True)
def _restore_display_config():
    import copy

    from chimol.core.settings.config import _DISPLAY_CONFIG

    before = copy.deepcopy(dict(_DISPLAY_CONFIG))
    yield
    _DISPLAY_CONFIG.clear()
    _DISPLAY_CONFIG.update(before)


def test_macrocells_bound_every_sample():
    from chimol.render.vol_skip import macrocells, opaque_range

    rng = np.random.default_rng(3)
    v = rng.uniform(0.0, 1.0, (20, 17, 9)).astype(np.float32)
    cells = macrocells(v, cell=8)
    assert cells.shape == (3, 3, 2, 2)
    # Every voxel -- and every trilinear sample, which mixes its neighbours --
    # lies inside the cell bound of the cell holding it.
    for x in range(20):
        for y in range(17):
            for z in range(9):
                lo, hi = cells[x // 8, y // 8, z // 8]
                block = v[max(x - 1, 0):x + 2, max(y - 1, 0):y + 2, max(z - 1, 0):z + 2]
                assert lo <= block.min() and block.max() <= hi
    alpha = np.zeros(256)
    alpha[100:200] = 128
    v_on, v_off = opaque_range(alpha)
    assert v_on == pytest.approx(99 / 255) and v_off == pytest.approx(200 / 255)


def _sparse(tmp_path, n=192):
    from chimol.core.model.volume import VolumeGrid
    from chimol.render.vol import build_volume

    rng = np.random.default_rng(1)
    values = rng.uniform(0.0, 0.08, (n, n, n)).astype(np.float32)
    for _ in range(5):
        c = rng.integers(20, n - 20, 3)
        values[c[0] - 10:c[0] + 10, c[1] - 10:c[1] + 10, c[2] - 10:c[2] + 10] += \
            rng.uniform(0.2, 1.0, (20, 20, 20))
    grid = VolumeGrid.from_array(values, origin=(0, 0, 0), step=(1, 1, 1), name="sparse")
    return build_volume(grid, tmp_path / "sparse")


def _view(path, mode):
    from chimol.render.vol import VolView

    view = VolView.open(path)
    view.render_mode = mode
    view.adaptive = False
    view.detail_voxel_px = 0.75
    lo, hi, _c = view.index.channel_stats(0)
    # A transfer function that leaves the background noise transparent.
    view.lut_levels = [{"level": lo + 0.15 * (hi - lo), "color": (0.0, 0.0, 0.0, 0.0)},
                       {"level": lo + 0.2 * (hi - lo), "color": (1.0, 0.8, 0.5, 0.1)},
                       {"level": hi, "color": (1.0, 1.0, 1.0, 0.6)}]
    return view


def _frames(path, mode, *, skip, lit=False, timed=True):
    from emtk.gpu import api as wgpu

    from chimol.render import pack, scene, vol_skip
    from chimol.render.gpu_timer import GpuTimer
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    features = [f for f in ("timestamp-query",) if f in set(adapter.features)]
    device = adapter.request_device_sync(required_features=features)
    old = vol_skip.ENABLED
    vol_skip.ENABLED = skip
    view = _view(path, mode)
    view.lit = lit
    try:
        r = WgpuMeshRenderer(640, 360, device=device)
        timer = GpuTimer(device)
        r.gpu_timer = timer
        r.set_volume(view)
        empty = pack.pack_scene(scene.Scene(objects=[], center=tuple(view.center),
                                            radius=view.radius))
        d = view.radius * 2.2
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -d, *view.center, 0.1,
                 view.radius * 20, -45.0]
        image = r.render(empty, state).astype(int)
        times = []
        if timed:
            target = device.create_texture(size=(640, 360, 1), format=r.format,
                                           usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
            tv = target.create_view()
            for i in range(20):
                r.render_into(tv, empty, state)
                if timer._submitted_at is None:
                    timer.submitted()
                gpu_pass, idle = timer.read()
                # The GPU's own pass time where the adapter stamps it: submit ->
                # idle also carries the CPU and driver, which a long suite
                # inflates by the same amount on both sides and so squeezes
                # the ratio this test is about (0.69 in-suite, < 0.6 alone).
                sample = gpu_pass if gpu_pass else idle
                if i >= 4 and sample is not None:
                    times.append(sample)
        return image, (float(np.min(times)) if times else None)
    finally:
        vol_skip.ENABLED = old
        view.close()


def test_skipping_draws_the_same_picture_for_less(tmp_path):
    path = _sparse(tmp_path)
    for mode in ("composite", "mip"):
        on, t_on = _frames(path, mode, skip=True, timed=(mode == "composite"))
        off, t_off = _frames(path, mode, skip=False, timed=(mode == "composite"))
        assert (on.max(-1) > 5).sum() > 500, mode
        assert np.abs(on - off).max() <= 1, mode
    # Composite through a transfer function that clears the background:
    # whole empty tiles are not drawn and empty cells are stepped over.
    on, t_on = _frames(path, "composite", skip=True)
    off, t_off = _frames(path, "composite", skip=False)
    assert t_on is not None and t_off is not None
    from chimol.render.compute import shared_device

    if str(shared_device().adapter.info.get("adapter_type", "")).upper() != "CPU":
        assert t_on < 0.62 * t_off, (t_on, t_off)


def test_a_lit_volume_is_shaded(tmp_path):
    path = _sparse(tmp_path, n=128)
    plain, _ = _frames(path, "composite", skip=True, timed=False)
    lit, _ = _frames(path, "composite", skip=True, lit=True, timed=False)
    drawn = plain.max(-1) > 5
    assert drawn.sum() > 300
    changed = (np.abs(plain - lit).max(-1) > 8) & drawn
    assert changed.sum() > 0.5 * drawn.sum(), (changed.sum(), drawn.sum())


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    errors = []
    app.cmd.set_error_callback(errors.append)
    app.errors = errors
    app.cmd.do(f"load {PDB}")
    app.cmd.do("hide everything")
    app.cmd.do("transparency 0, target=all")
    app.cmd.do("show surface")
    app.cmd.do("orient")
    state = list(app.renderer.get_view_state())
    state[:9] = [1, 0, 0, 0, 1, 0, 0, 0, 1]          # look down -z, world y up
    app.renderer.set_view_state(state)
    yield app
    app.close()


def _img(app):
    return app.renderer.grab_image(chrome=False)[:, :, :3].astype(int)


def test_a_surface_coloured_by_height_runs_through_the_palette(app):
    app.cmd.do("surface_color height, all, palette=blue_red, axis=y")
    img = _img(app)
    assert not app.errors, app.errors
    drawn = img.max(-1) > 20
    rows = np.flatnonzero(drawn.any(axis=1))
    top, bottom = rows[: len(rows) // 5], rows[-len(rows) // 5:]

    def redness(sel_rows):
        sub = img[sel_rows][drawn[sel_rows]]
        return float((sub[:, 0] - sub[:, 2]).mean())

    # World y is screen up: the top is the red end, the bottom the blue.
    assert redness(top) > 30 and redness(bottom) < -30, (redness(top), redness(bottom))
    app.cmd.do("surface_color off")
    plain = _img(app)
    assert (np.abs(plain - img).max(-1) > 30).mean() > 0.05


def test_colouring_by_a_map_of_the_height_is_colouring_by_height(app):
    from chimol.core.model.volume import VolumeGrid

    viewer = app.viewer
    atoms = None
    for entry in viewer.objects.values():
        if getattr(entry.state, "atoms", None) is not None:
            atoms = entry.state.atoms
    lo = np.asarray(atoms["xyz"]).min(axis=0) - 10.0
    n = 60
    step = (np.asarray(atoms["xyz"]).max(axis=0) + 10.0 - lo) / (n - 1)
    ys = lo[1] + np.arange(n) * step[1]
    values = np.broadcast_to(ys[None, :, None], (n, n, n)).astype(np.float32).copy()
    viewer.add_volume(VolumeGrid.from_array(values, origin=tuple(lo), step=tuple(step),
                                            name="yramp"),
                      name="yramp", levels=[{"level": 1e9, "color": (1, 1, 1, 1)}])
    app.cmd.do("color_by_map 148l, yramp, palette=blue_red, range=-30:60")
    by_map = _img(app)
    app.cmd.do("surface_color height, 148l, palette=blue_red, axis=y, center=0:0:0, range=-30:60")
    by_height = _img(app)
    assert not app.errors, app.errors
    drawn = by_map.max(-1) > 20
    differs = (np.abs(by_map - by_height).max(-1) > 6) & drawn
    assert drawn.sum() > 2000
    assert differs.sum() < 0.01 * drawn.sum(), differs.sum()


def test_a_zone_keeps_the_contour_near_the_atoms(app):
    from chimol.core.model.volume import VolumeGrid

    viewer = app.viewer
    app.cmd.do("hide surface")
    atoms = None
    for entry in viewer.objects.values():
        if getattr(entry.state, "atoms", None) is not None:
            atoms = entry.state.atoms
    lo = np.asarray(atoms["xyz"]).min(axis=0) - 5.0
    hi = np.asarray(atoms["xyz"]).max(axis=0) + 5.0
    n = 48
    x, y, z = np.meshgrid(*(np.linspace(0, 1, n),) * 3, indexing="ij")
    values = (np.sin(9 * x) * np.sin(9 * y) * np.sin(9 * z)).astype(np.float32)
    viewer.add_volume(VolumeGrid.from_array(values, origin=tuple(lo), step=tuple((hi - lo) / (n - 1)),
                                            name="wavy"),
                      name="wavy", levels=[{"level": 0.5, "color": (0.3, 0.8, 0.3, 1.0)}])
    whole = (_img(app).max(-1) > 20).sum()
    app.cmd.do("volume_zone wavy, resi 24-30, 4")
    zoned = (_img(app).max(-1) > 20).sum()
    assert not app.errors, app.errors
    assert 0 < zoned < 0.5 * whole, (zoned, whole)
    app.cmd.do("volume_zone wavy, off")
    assert (_img(app).max(-1) > 20).sum() == whole
