"""The `.smlm.pto` container: Gaussian leaves, additive rendering, picasso rules.

Structural: the leaves are 24-byte Gaussian rows whose sigma is the
localization precision and whose opacity is the brightness, the ladder above
them is fitted Gaussians, and everything decodes back to what went in.
Rendered: a cloud of localizations lights the frame, denser where the data is.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.chm import (
    CHUNK_GAUSS_ROW,
    ChmIndex,
    ChunkResidency,
    ContainerView,
    ROW_GAUSS,
    build_smlm,
)

wgpu = pytest.importorskip("wgpu", reason="not needed for the structural half")


def _cloud(n=20_000, seed=9):
    rng = np.random.default_rng(seed)
    ring = np.column_stack([
        rng.uniform(-60, 60, n), rng.uniform(-60, 60, n), rng.uniform(-2, 2, n)])
    return ring, rng


def test_leaves_are_gaussian_rows_with_their_own_sigma(tmp_path):
    xyz, rng = _cloud()
    sigma_xy = rng.uniform(2.0, 4.0, (len(xyz), 2))
    opacity = rng.uniform(0.2, 1.0, len(xyz))
    rgba = np.tile([[0.9, 0.2, 0.2, 1.0]], (len(xyz), 1))
    path = build_smlm(xyz, sigma_xy, rgba, tmp_path / "npc",
                      sigma_z=rng.uniform(5.0, 9.0, len(xyz)),
                      opacity=opacity, units="nm", chunk_atoms=4096,
                      levels=2)
    assert path.name == "npc.smlm.pto"

    index = ChmIndex.open(path)
    try:
        assert index.meta["profile"] == "smlm"
        assert index.meta["units"] == "A"
        table = index.table
        level0 = table["level"] == 0
        assert (table["kind"][level0] == ROW_GAUSS).all()
        # the ladder above is Gaussian rows too
        assert (table["kind"][~level0] == ROW_GAUSS).all()
        assert index.n_levels >= 2

        # one leaf chunk decodes back to its inputs (nm were written as A)
        residency = ChunkResidency(index, 32 << 20)
        position = int(np.flatnonzero(level0)[0])
        row = table[position]
        rows = np.frombuffer(residency.rows(position), dtype=CHUNK_GAUSS_ROW)
        anchor = np.asarray(row["anchor"], dtype=np.float64)
        scale = float(row["pos_scale"])
        got_xyz = anchor + rows["dpos"][:, :3].astype(np.float64) * scale
        span = float(row["r_max"]) - float(row["r_min"])
        got_sigma = (float(row["r_min"])
                     + rows["scale"][:, :3].astype(np.float64) / 65535.0 * span)
        got_alpha = rows["scale"][:, 3].astype(np.float64) / 65535.0
        first = int(row["first"])
        count = int(row["count"])
        # The container stores its rows in Morton order of the *converted*
        # (Angstrom) coordinates -- the same walk the builder used.
        from chimol.render.cluster import _morton_keys

        world = xyz * 10.0
        order = np.argsort(_morton_keys(world), kind="stable")
        want_xyz = world[order][first:first + count]
        assert np.abs(got_xyz - want_xyz).max() < 1.0     # within a voxel
        want_sig = np.column_stack([
            sigma_xy[order][first:first + count, 0] * 10.0,
            sigma_xy[order][first:first + count, 1] * 10.0,
            got_sigma[:, 2]])
        assert np.abs(got_sigma[:, :2] - want_sig[:, :2]).max() < 0.6
        assert np.abs(got_alpha - opacity[order][first:first + count]).max() < 0.01
    finally:
        index.close()


def test_min_blur_floors_the_sigma(tmp_path):
    xyz, _ = _cloud(n=500)
    sigma_xy = np.full((len(xyz), 2), 0.05)     # absurdly sharp, in nm
    rgba = np.tile([[1.0, 1.0, 1.0, 1.0]], (len(xyz), 1))
    path = build_smlm(xyz, sigma_xy, rgba, tmp_path / "sharp",
                      units="nm", min_sigma=10.0, chunk_atoms=512)
    index = ChmIndex.open(path)
    try:
        row = index.table[0]
        assert float(row["r_min"]) == pytest.approx(100.0, rel=0.01)  # 10 nm
    finally:
        index.close()


def test_unknown_units_are_refused(tmp_path):
    xyz, _ = _cloud(n=64)
    sigma = np.full((len(xyz), 2), 2.0)
    rgba = np.tile([[1.0, 1.0, 1.0, 1.0]], (len(xyz), 1))
    with pytest.raises(ValueError):
        build_smlm(xyz, sigma, rgba, tmp_path / "u", units="furlongs")


def test_a_cloud_renders_and_gets_brighter_where_dense(tmp_path):
    try:
        from chimol.render.wgpu_backend import WgpuMeshRenderer
    except Exception as exc:                     # pragma: no cover
        pytest.skip(f"no renderer: {exc}")
    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render import pack, scene
    from chimol.render.wgpu_backend import perspective, view_matrix

    # two densities: a tight cluster and a sparse haze beside it
    rng = np.random.default_rng(4)
    tight = rng.normal(0.0, 3.0, (12_000, 3)) + np.array([0.0, 0.0, 0.0])
    haze = rng.normal(0.0, 3.0, (3_000, 3)) + np.array([80.0, 0.0, 0.0])
    xyz = np.concatenate([tight, haze])
    sigma = np.full((len(xyz), 2), 2.0)          # nm
    rgba = np.tile([[1.0, 0.9, 0.2, 1.0]], (len(xyz), 1))
    # Dim per-point brightness keeps the tonemap in its linear range, so the
    # pixel brightness IS the local density and the halves compare honestly.
    opacity = np.full(len(xyz), 0.05)
    path = build_smlm(xyz, sigma, rgba, tmp_path / "densities",
                      units="nm", opacity=opacity, chunk_atoms=8192, levels=2)

    index = ChmIndex.open(path)
    view = ContainerView(index=index,
                         residency=ChunkResidency(index, 64 << 20))
    try:
        renderer = WgpuMeshRenderer(320, 240)
    except Exception as exc:                     # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")
    # A low contrast against a small fraction of the field's own
    # maximum keeps the tonemap linear, so pixel brightness is the local
    # density and the two sides compare honestly. (`SPLAT_GAUSS` = falloff,
    # saturation fraction, opacity, contrast.)
    renderer.SPLAT_GAUSS = (0.25, 2.0, 1.0, 0.5)
    try:
        empty = pack.pack_scene(scene.Scene(objects=[],
                                            center=tuple(view.center),
                                            radius=view.radius))
        distance = view.radius * 2.2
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
        lit = image.sum(axis=2) > 10
        assert lit.sum() > 300, int(lit.sum())
        # brighter on the tight side: ~4x the ink, read at whatever fraction
        # of it the frame's thirds catch (halos spill across the edges)
        h, w = lit.shape
        left = image[:, : w // 3].sum()
        right = image[:, -w // 3:].sum()
        assert left > 2.5 * right, (int(left), int(right))
    finally:
        index.close()
