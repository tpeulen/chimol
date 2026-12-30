"""PRD-130's metric (`tools/lod_fidelity.py`): what it rewards and what it flags.

The metric guards the gigastructure LOD work against regressions, so it has
to be right about the two things the owner complained of: a *regular lattice
of blobs* has to spike the lattice detector where an irregular speckle of the
same energy does not, and sub-pixel noise must not count as error once both
images are blurred.
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("lod_fidelity", ROOT / "tools" / "lod_fidelity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canvas(h=256, w=320):
    img = np.zeros((h, w, 3), dtype=np.float64)
    img[40:220, 40:280] = 180.0          # a flat grey "membrane"
    return img


def _blobs(img, centres, radius=3.0, value=255.0):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    out = img.copy()
    for cy, cx in centres:
        out[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius] = value
    return out


def test_a_regular_lattice_spikes_the_detector_and_scattered_blobs_do_not():
    tool = _tool()
    ref = _canvas()
    lattice = [(y, x) for y in range(46, 216, 12) for x in range(46, 276, 12)]
    rng = np.random.default_rng(3)
    scattered = list(zip(rng.uniform(46, 214, len(lattice)), rng.uniform(46, 274, len(lattice))))
    on_grid = tool.score(_blobs(ref, lattice).astype(np.uint8), ref.astype(np.uint8))
    off_grid = tool.score(_blobs(ref, scattered).astype(np.uint8), ref.astype(np.uint8))
    assert on_grid["lattice"] > 3.0 * off_grid["lattice"], (on_grid, off_grid)


def test_sub_pixel_noise_is_blurred_away_and_a_shape_error_is_not():
    tool = _tool()
    ref = _canvas()
    # Zero-mean, pixel-scale, inside the membrane: what sub-pixel aliasing
    # does to a flat region.
    sign = np.where((np.add.outer(np.arange(256), np.arange(320)) % 2) == 0, 20.0, -20.0)
    checker = ref + np.where(ref[..., :1] > 0, sign[..., None], 0.0)
    noisy = tool.score(np.clip(checker, 0, 255).astype(np.uint8), ref.astype(np.uint8))
    shifted = np.roll(ref, 6, axis=1)
    moved = tool.score(shifted.astype(np.uint8), ref.astype(np.uint8))
    assert moved["luma"] > 1.5 * noisy["luma"]
    tinted = ref.copy()
    tinted[..., 0] += 40.0
    assert tool.score(np.clip(tinted, 0, 255).astype(np.uint8),
                      ref.astype(np.uint8))["chroma"] > 5.0


def test_the_reference_is_box_filtered_down():
    tool = _tool()
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[0, 0] = 255
    out = tool.downsample(img, 2)
    assert out.shape == (2, 2, 3)
    assert int(out[0, 0, 0]) == 64
