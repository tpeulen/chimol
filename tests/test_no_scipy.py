"""chimol runs on NumPy alone: the package never imports SciPy.

The browser build ships NumPy but not SciPy, and a SciPy import inside a
``try`` turns into a silently different (slower, or absent) feature rather
than an error. Tests may still use SciPy as an independent oracle.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np
import pytest

_PACKAGE = pathlib.Path(__file__).resolve().parent.parent / "chimol"
_IMPORT = re.compile(r"^\s*(import scipy|from scipy)\b", re.MULTILINE)


def test_the_package_never_imports_scipy():
    offenders = [
        str(p.relative_to(_PACKAGE.parent))
        for p in _PACKAGE.rglob("*.py")
        if _IMPORT.search(p.read_text(encoding="utf-8", errors="replace"))
    ]
    assert not offenders, "chimol must not import SciPy: " + ", ".join(sorted(offenders))


def _brute_any_within(a, b, cutoff):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return bool(np.any(d2 <= cutoff * cutoff))


def test_cell_index_answers_like_brute_force():
    from chimol.analysis.symmetry import _CellIndex, _within

    rng = np.random.default_rng(7)
    for _ in range(400):
        b = rng.uniform(-20, 20, (int(rng.integers(1, 120)), 3))
        a = rng.uniform(-30, 30, (int(rng.integers(1, 120)), 3))
        cutoff = float(rng.uniform(0.5, 8.0))
        want = _brute_any_within(a, b, cutoff)
        assert _CellIndex(b, cutoff).any_within(a) is want
        assert _within(a, b, cutoff) is want
    assert _CellIndex(np.zeros((0, 3)), 3.0).any_within(a) is False
    assert _CellIndex(b, 3.0).any_within(np.zeros((0, 3))) is False


def test_streamed_gaussian_matches_the_in_memory_filter():
    from chimol.core.model.volume import VolumeGrid, gaussian_filtered

    pytest.importorskip("wgpu")
    from chimol.render import vol as vol_module

    rng = np.random.default_rng(3)
    values = rng.normal(size=(12, 10, 8)).astype(np.float32)
    origin, step = (1.0, -2.0, 0.5), (1.5, 1.0, 2.0)

    class _Index:
        shape = values.shape

    class _Stub(vol_module.VolView):
        name = "stub"  # a property on VolView; fixed here

        def __init__(self):
            self.index = _Index()
            self.index.origin, self.index.step = origin, step

        def read_level_box(self, level, box):
            return values

    stub = _Stub()
    got = vol_module.VolView.gaussian_filtered(stub, 1.7)
    want = gaussian_filtered(VolumeGrid.from_array(values, origin=origin, step=step, name="stub"), 1.7)
    np.testing.assert_allclose(np.asarray(got.values), np.asarray(want.values), rtol=0, atol=0)
