"""Every format pushes to the registry: map reads route through FORMATS.

A plugin that claims a suffix with ``read`` takes the file before any
built-in reader -- the mechanism `chimol/plugins/neurons` used for a
structure, proven here for maps (``read_map_grid``, PRD-126's end-state
"all should be a plugin").
"""
from __future__ import annotations

from pathlib import Path

import pytest

wgpu = pytest.importorskip("wgpu")

from chimol.core.model.volume import VolumeGrid
from chimol.io.registry import FORMATS, FormatSpec, read_map_grid
import numpy as np


def test_the_map_family_registers_its_readers():
    """nrrd/v3draw/tiff claim their suffixes with a callable reader."""
    for name, suffix in (("nrrd", ".nrrd"), ("v3draw", ".v3draw"),
                         ("tiff", ".ome.tiff")):
        claimed = FORMATS.match(Path(f"x{suffix}"))
        assert claimed is not None and claimed.name == name
        assert claimed.read is not None, f"{name} pushes no reader"
    # The MRC family is the kind default: claimed by name, read=None
    # (the built-in reader stays behind the kind, not the registry).
    mrc = FORMATS.match(Path("x.mrc"))
    assert mrc is not None and mrc.name == "map"


def test_a_plugin_claim_takes_the_file_before_the_builtins(tmp_path):
    """A registered claim wins; core never needs the reader by name."""
    sentinel = np.zeros((4, 4, 4), dtype=np.float32)
    calls = []

    def read(path):
        calls.append(path)
        return sentinel

    spec = FormatSpec("zzz", (".zzz.map",), "map", read=read,
                      priority=10, doc="a plugin's map")
    FORMATS.register(spec, owner="test-claim")
    try:
        assert read_map_grid(Path("anything.zzz.map")) is sentinel
        assert calls == [Path("anything.zzz.map")]
    finally:
        FORMATS.unregister_owner("test-claim")
    # Unloaded, the built-in chain answers again -- longest-suffix first
    # means the bare ".map" entry was always there beneath the claim.
    assert FORMATS.match(Path("anything.zzz.map")).name == "map"


def test_read_map_grid_reads_a_real_mrc(tmp_path):
    """The fallback still reads what it always read."""
    from chimol.io.mrc import load_mrc_grid

    from test_density_gui_path import _write_mrc

    path = tmp_path / "m.mrc"
    values = np.arange(4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
    _write_mrc(path, values)
    grid = read_map_grid(path)
    assert grid is not None
    assert tuple(grid.shape) == (4, 4, 4)
