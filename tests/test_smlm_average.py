"""Native averaging adapter plus the actual density-viewer interaction path."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[1] / "chimol/data/demos"


def test_smlm_plugin_registers_without_native_backend():
    # Fresh interpreter: even on a native developer install, no cached imports
    # may hide an eager backend dependency during plugin registration. It is given
    # the emtk of this run, which an isolated interpreter does not find by itself.
    import emtk

    result = subprocess.run(
        [sys.executable, "-I", "-c", """
import sys
from types import SimpleNamespace
sys.path[:0] = sys.argv[1:]
class NoIMP:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "IMP" or fullname.startswith("IMP."):
            raise ModuleNotFoundError("IMP is unavailable", name=fullname)
sys.meta_path.insert(0, NoIMP())
from chimol.plugins.smlm import plugin
from chimol.plugins.smlm.average import compute_average
from chimol.plugins.smlm.commands import SmlmCommands
groups = []
plugin.register(SimpleNamespace(add_group=groups.append))
assert groups == [SmlmCommands]
assert callable(compute_average)
assert not any(name == "IMP" or name.startswith("IMP.") for name in sys.modules)
""", str(DATA.parents[2]), str(Path(emtk.__file__).parents[1])],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_average_adapter_rejects_2d_measurements(tmp_path, monkeypatch):
    from chimol.plugins.smlm.average import compute_average

    monkeypatch.setitem(sys.modules, "IMP", None)
    path = tmp_path / "flat.smlm.npz"
    np.savez(path, coords=[[1, 2, 0]], sigmas=[[1, 1, 1]], weights=[1], particle_ids=[1],
             __meta__=json.dumps({"units": "angstrom", "dimensions": 2}))
    with pytest.raises(ValueError, match="measured xyz"):
        compute_average(path, tmp_path / "invalid.mrc")


def test_average_requires_native_backend_only_for_valid_computation(tmp_path, monkeypatch):
    from chimol.plugins.smlm.average import compute_average

    monkeypatch.setitem(sys.modules, "IMP", None)
    path = tmp_path / "measured.smlm.npz"
    np.savez(path, coords=[[1, 2, 3]], sigmas=[[1, 1, 1]], weights=[1], particle_ids=[1],
             __meta__=json.dumps({"units": "angstrom", "dimensions": 3}))
    destination = tmp_path / "average.mrc"
    with pytest.raises(RuntimeError, match=r"requires IMP\.bff") as error:
        compute_average(path, destination)
    assert isinstance(error.value.__cause__, ImportError)
    assert not destination.exists()
    assert not destination.with_suffix(".json").exists()


def test_reference_average_is_measured_and_has_disjoint_particle_halves():
    metadata = json.loads((DATA / "npc_average.json").read_text())
    assert metadata["selected_localizations"] == 12676
    assert len(metadata["selected_particle_ids"]) == 94
    first, second = set(metadata["half1_particle_ids"]), set(metadata["half2_particle_ids"])
    assert not first & second
    assert first | second == set(metadata["selected_particle_ids"])
    assert metadata["registration"]["angular_samples"] == 24
    assert metadata["registration"]["angular_period_degrees"] == 45
    assert "reference-assisted" in metadata["registration"]["limitations"] or "reference" in metadata["registration"]["limitations"]
    transforms = np.asarray(metadata["source_to_reference_transforms"])
    np.testing.assert_allclose(np.linalg.det(transforms[:, :, :3]), 1, atol=1e-6)
    initial, final = (np.asarray(metadata["registration"][key])
                      for key in ("initial_mean_nll", "final_mean_nll"))
    assert np.all(final <= initial + 1e-8)
    assert (initial-final).mean() > 1


def test_histogram_drag_changes_actual_rendered_npc_density(tmp_path, monkeypatch):
    pytest.importorskip("wgpu")
    from emtk.events import LEFT_BUTTON

    from chimol.core.settings.config import _DISPLAY_CONFIG
    from chimol.hosts.native.app import ChimolApp
    from chimol.plugins.demos.material import cache_dir
    from chimol.ui.panels.registry import live_panel
    map_path = DATA / "npc_average.mrc"
    if not map_path.is_file():
        map_path = cache_dir() / "npc_average.mrc"
    if not map_path.is_file():
        pytest.skip("Run the NPC demo to generate its reference map; tests do not download")
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    monkeypatch.setitem(_DISPLAY_CONFIG["layout"], "show_menubar", True)
    app = ChimolApp(size=(1000, 700), backend="offscreen")
    try:
        app.renderer._internal_gui._persist_enabled = False
        app.cmd.do(f"load_map {map_path}, NPC_average")
        app.cmd.do("density_panel on")
        before = np.asarray(app.draw_frame()).copy()
        panel = live_panel(app.viewer, "density")
        assert panel is not None
        plot = panel._plot
        assert plot is not None
        low, high = panel.model.value_range()
        level = float(panel.model.levels[0]["level"])
        x = plot.x + (level-low)/(high-low)*plot.w
        y = plot.y+plot.h/2
        app.renderer.on_pointer_press(x, y, LEFT_BUTTON)
        assert panel._held == 0
        target = plot.x+0.65*plot.w
        app.renderer.on_pointer_move(target, y)
        app.renderer.on_pointer_release(target, y, LEFT_BUTTON)
        # The existing viewer deliberately contours on a background worker;
        # replay subsequent render polls until the completed mesh lands.
        deadline = time.monotonic()+5.0
        while True:
            after = np.asarray(app.draw_frame()).copy()
            changed_pixels = np.count_nonzero(before[300:600, 350:750] != after[300:600, 350:750])
            if changed_pixels > 100 or time.monotonic() >= deadline:
                break
        changed_level = float(panel.model.levels[0]["level"])
        assert abs(changed_level-(low+0.65*(high-low))) < 0.05*(high-low)
        # Include the actual 3D map area, rather than merely changed controls.
        assert changed_pixels > 100
    finally:
        app.close()
