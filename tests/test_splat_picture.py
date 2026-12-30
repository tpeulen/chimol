"""The splat picture regressions: prepass entries, splat profile, exposure.

Two shipped-demo failures are locked here by *rendering* (never model
state): the gigastream black rims came from a rewrite that replaced the
prepass's depth-writing fragments with the colour ones, and the SMLM splat
read as a flat disc with a cliff after the tonemap was pointed at the
splats' own peak with an exponential curve.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from chimol.render.chm import (
    ChmIndex,
    ChunkResidency,
    ContainerView,
    build_smlm,
)

wgpu = pytest.importorskip("wgpu")


@pytest.fixture()
def renderer():
    try:
        from chimol.render.wgpu_backend import WgpuMeshRenderer

        return WgpuMeshRenderer(320, 240)
    except Exception as exc:                     # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


def test_prepass_pipelines_use_the_depth_entries(renderer):
    """The front-depth prepass must run the `*_depth` entry points.

    The colour fragments are write-masked off in a prepass, so running
    them there wrote no depth at all -- the accumulation's slab test then
    ran against a cleared buffer and the picture lost its rim pixels.
    """
    for gauss in (False, True):
        renderer._chunk_splat_pipeline(gauss, prepass=True)
        vs, fs = renderer.__dict__["_chunk_splat_entries"][(gauss, True, False, False)]
        assert vs == ("vs_gauss_depth" if gauss else "vs_depth")
        assert fs == ("fs_gauss_depth_frag" if gauss else "fs_depth")
    # the accumulation itself keeps the colour entries
    renderer._chunk_splat_pipeline(True, prepass=False)
    vs, fs = renderer.__dict__["_chunk_splat_entries"][(True, False, False, False)]
    assert (vs, fs) == ("vs_gauss", "fs_gauss_field")


def test_single_splat_profile_is_a_dome_not_a_disc(renderer):
    """An isolated localization renders as a smooth gaussian, no cliff.

    The tonemap's saturation scale is the field's own peak -- for a lone
    emitter that is the splat itself, and an exponential curve against it
    drew a flat disc with a cliff (max px-to-px step 0.74). The gamma
    response must keep the dome: width within ~30% of the true sigma, and
    no adjacent-pixel step steeper than the gaussian's own.
    """
    # Generic container-surface tuning must not leak into SMLM.  In product
    # that made the always-present class tuple shadow the SMLM branch and force
    # opacity 1.0, turning the NPC integrative demo into an opaque yellow sheet.
    # Zero opacity here would make this render disappear if that regression
    # returns.
    renderer.SPLAT_GAUSS = (9.0, 0.99, 0.0)

    xyz = np.array([[0.0, 0.0, 0.0]])
    sigma = np.full((1, 2), 100.0)
    rgba = np.tile([[1.0, 1.0, 1.0, 1.0]], (1, 1))
    d = Path(tempfile.mkdtemp())
    path = build_smlm(xyz, sigma, rgba, d / "one", units="angstrom",
                      sigma_z=np.full(1, 100.0), opacity=np.full(1, 0.5),
                      min_sigma=0.0, levels=1, chunk_atoms=8)
    index = ChmIndex.open(path)
    view = ContainerView(index=index, residency=ChunkResidency(index, 16 << 20))
    view.adaptive = False
    view.detail_px = 1.5
    try:
        centre = np.asarray(view.center)
        empty = __import__("chimol.render.pack", fromlist=["pack"]) \
            .pack_scene(
                __import__("chimol.render.scene", fromlist=["scene"])
                .Scene(objects=[], center=tuple(centre), radius=view.radius))
        distance = 2400.0                      # sigma -> ~10 px on screen
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -distance, *centre,
                 0.1, float(view.radius * 20.0), 45.0]
        cam = __import__("chimol.core.camera.view_state",
                         fromlist=["unpack_view_state"]).unpack_view_state(state)
        from chimol.render.wgpu_backend import perspective, view_matrix

        look = view_matrix(cam.rotation, np.asarray(cam.target, np.float64),
                           cam.distance, cam.shift)
        proj = perspective(cam.fov, 320 / 240, max(cam.near, 1e-3), cam.far)
        view.select(proj @ look, look,
                    proj_scale=renderer.point_scale(cam.fov), anchor=centre)
        image = renderer.render(empty, state, container=view).astype(np.float32)
        lum = image.mean(axis=2)
        py, px = np.unravel_index(np.argmax(lum), lum.shape)
        row = lum[py, :]
        peak = row.max()
        assert peak > 8, "the splat did not render"
        half = np.where(row > peak / 2)[0]
        sigma_px = (half[-1] - half[0] + 1) / 2.355
        assert 6.0 <= sigma_px <= 14.0, f"sigma {sigma_px:.1f}px, expected ~10"
        profile = row[px - 16: px + 17] / peak
        step = float(np.abs(np.diff(profile)).max())
        # the analytic gaussian's own steepest step at 10 px sigma is ~0.16
        assert step < 0.35, f"cliff: max px-to-px step {step:.2f}"
    finally:
        index.close()
