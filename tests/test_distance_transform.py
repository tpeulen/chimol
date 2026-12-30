"""The distance transform of the graphics card is scipy's, on every system's driver.

Surfaces are made from it. Windows Server 2022's software renderer once got 44 % of it wrong.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render import compute


@pytest.mark.parametrize("filled", [0.2, 0.999])
@pytest.mark.parametrize("shape", [(72, 70, 68), (40, 90, 80)])
def test_distances_are_those_of_scipy(shape, filled):
    ndimage = pytest.importorskip("scipy.ndimage")
    if compute.device() is None:
        pytest.skip("no graphics device")
    mask = (np.random.default_rng(9).random(shape) < filled).astype(np.uint8)
    got = compute.distance_transform_edt(mask)
    assert got is not None
    off = np.abs(got - ndimage.distance_transform_edt(mask))
    assert off.max() < 1e-4, f"{int((off > 1e-4).sum())} of {off.size} distances are wrong"
