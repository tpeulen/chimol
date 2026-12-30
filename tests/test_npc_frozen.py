"""The NPC demo's frozen material: shipped, small, faithful, and used only when needed.

``npc_integrative`` computes six NPC maps and the 7R5J scaffold with IMP.bff
from sources on www.embl.de and RCSB. A page has neither IMP.bff nor a route
to www.embl.de, so the demo failed there. ``chimol/data/demos`` now carries a
frozen copy (``plugins/smlm/frozen.py``) that ``resolve_structure`` thaws when
a builder says the material cannot be computed here.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

from chimol.plugins.demos import catalog
from chimol.plugins.smlm import frozen

#: The owner's size gate for shipping the frozen copy.
SIZE_GATE = 5_000_000


@pytest.fixture
def page_like(tmp_path, monkeypatch):
    """No IMP, an empty demo cache, and every download refused -- a page."""
    for name in ("IMP", "IMP.bff"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(tmp_path / "cache"))

    def refuse(*args, **kwargs):
        raise AssertionError(f"a download was attempted: {args!r}")

    import urllib.request

    from chimol.io import net

    monkeypatch.setattr(net, "download", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    return tmp_path / "cache"


def _live_dir() -> pathlib.Path | None:
    """The computed material, where this machine has it."""
    from chimol.plugins.demos.material import cache_dir

    for directory in (cache_dir(), pathlib.Path.home() / ".chimol" / "chimol_demos"):
        if all((directory / name).is_file() for name in frozen.MEMBERS):
            return directory
    return None


def test_the_frozen_copy_ships_under_the_size_gate():
    path = frozen.frozen_path()
    assert path is not None, f"{frozen.FROZEN_NAME} is not in chimol/data/demos"
    assert path.stat().st_size <= SIZE_GATE
    with np.load(path) as archive:
        assert {f"map/{n}" for n in frozen.MAP_NAMES} <= set(archive.files)


def test_without_imp_every_member_resolves_to_a_thawed_file(page_like):
    from chimol.io.ihm_snapshot import read_ihm_snapshot
    from chimol.io.mrc import load_mrc_grid

    for name in frozen.MAP_NAMES:
        path = pathlib.Path(catalog.resolve_structure(name))
        assert path.is_relative_to(page_like) and path.parent.name.startswith("frozen-"), path
        grid = load_mrc_grid(path)
        data, origin, step = frozen.read_map(frozen.frozen_path(), name)
        assert np.array_equal(np.asarray(grid.values, dtype=np.float32), data)
        assert np.allclose(grid.origin, origin) and np.allclose(grid.step, step)
    path = pathlib.Path(catalog.resolve_structure(frozen.SCAFFOLD_NAME))
    assert path.parent.name.startswith("frozen-")
    payload = read_ihm_snapshot(path)
    assert len(payload.coords) == 624_240
    # The thawed file is not where computed material is cached, so a host that
    # gains IMP.bff later computes the real thing.
    assert not (page_like / frozen.SCAFFOLD_NAME).exists()


def test_smlm_npc_runs_without_imp_or_network(page_like):
    """The page's failing command, replayed with IMP blocked and no downloads."""
    from chimol.commands.command import Cmd
    from chimol.core.viewer import Viewer
    from chimol.hosts.base import ViewerHost
    from chimol.viewport.headless import SceneSink

    viewer = Viewer(renderer_factory=SceneSink)
    host = ViewerHost(viewer)
    cmd = Cmd(None)
    host.cmd = cmd
    cmd.set_window(host)
    errors: list[str] = []
    cmd.set_error_callback(errors.append)
    cmd.do("smlm_npc")
    assert errors == [], errors
    names = {getattr(entry, "name", "") for entry in viewer.objects.values()}
    assert {"NPC_Nup96", "NPC_Elys", "NPC_Nup133", "NPC_Nup62", "NPC_Nup153", "NPC_WGA",
            "human_NPC"} <= names, names


def test_with_the_computed_material_the_desktop_path_is_unchanged():
    """Where IMP.bff and the computed cache exist, nothing is thawed."""
    pytest.importorskip("IMP.bff")
    live = _live_dir()
    if live is None:
        pytest.skip("the computed NPC material is not on this machine")
    from chimol.plugins.demos.material import cache_dir

    if live != cache_dir():
        pytest.skip("the computed material is not in this run's demo cache")
    for name in frozen.MEMBERS:
        assert pathlib.Path(catalog.resolve_structure(name)) == live / name


def test_the_frozen_copy_is_faithful_to_the_computed_material():
    live = _live_dir()
    if live is None:
        pytest.skip("the computed NPC material is not on this machine")
    report = frozen.fidelity(frozen.frozen_path(), live)
    for name, entry in report["maps"].items():
        assert entry["same_grid"], name
        # uint8 over the map's range: at most half a quantum
        assert entry["max_error_over_range"] <= 0.5 / 255 + 1e-6, (name, entry)
        assert entry["mean_error_over_range"] <= 1.5e-3, (name, entry)
    assert report["scaffold"]["beads"] == 624_240
    assert report["scaffold"]["max_bead_error_A"] <= 1e-3
    assert report["scaffold"]["other_columns_equal"]
    assert report["scaffold"]["metadata_equal"]


def test_thawed_scaffold_reads_as_the_computed_one(tmp_path):
    live = _live_dir()
    if live is None:
        pytest.skip("the computed NPC material is not on this machine")
    from chimol.io.ihm_snapshot import read_ihm_snapshot

    thawed = frozen.thaw(frozen.SCAFFOLD_NAME, out_dir=tmp_path)
    a, b = read_ihm_snapshot(thawed), read_ihm_snapshot(live / frozen.SCAFFOLD_NAME)
    assert np.abs(np.asarray(a.coords, float) - np.asarray(b.coords, float)).max() <= 1e-3
    fields = [f for f in a.atoms.dtype.names if f != "xyz"]
    assert a.atoms.dtype == b.atoms.dtype
    for field in fields:
        assert np.array_equal(a.atoms[field], b.atoms[field]), field
    assert np.array_equal(a.atom_radii, b.atom_radii)
