"""The full NPC scene uses independent colored, reference-registered targets."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest


def test_every_paper_partner_has_a_distinct_color_and_verified_source_mapping():
    from chimol.plugins.smlm.material import npc_component_specs

    specs = npc_component_specs()
    assert {item["component"] for item in specs} == {"Elys", "Nup133", "Nup62", "Nup153", "WGA"}
    assert len({tuple(item["color"][:3]) for item in specs}) == 5
    for item in specs:
        assert item["reference_layer"] != item["target_layer"]
        assert len(item["sha256"]) == 64 and item["bytes"] > 0
        assert item["url"].startswith("https://ftp.ebi.ac.uk/biostudies/")
        assert item["mapping_basis"]
    nup62 = next(item for item in specs if item["component"] == "Nup62")
    assert "cell3" not in nup62["csv_file"]  # duplicate reference-only export


def test_paired_average_does_not_accept_the_same_layer_as_reference_and_target(tmp_path):
    from chimol.plugins.smlm.paired import compute_paired_average

    with pytest.raises(ValueError, match="different verified source layers"):
        compute_paired_average(tmp_path/"missing.csv", tmp_path/"out.mrc",
                               reference=tmp_path/"missing.npz", reference_layer=1,
                               target_layer=1, component="example")


def _write_pair(path: Path, model, target_z):
    rng = np.random.default_rng(907)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["xnm", "ynm", "znm", "locprecnm", "locprecznm", "layer", "sitenumbers"])
        for particle in range(1, 4):
            angle = particle*0.1
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            origin = np.array([particle*3000, 10000, -400])
            source = np.repeat(model, 3, axis=0)+rng.normal(0, 2, (len(model)*3, 3))
            target = rng.normal(0, 8, (30, 3))+[0, 0, target_z]
            for layer, cloud in ((1, source), (2, target)):
                for point in (cloud@rotation.T+origin)/10:
                    writer.writerow([*point, 0.8, 1.2, layer, particle])


def test_native_paired_adapter_preserves_target_axial_offset_without_target_fitting(tmp_path):
    bff = pytest.importorskip("IMP.bff")
    if not hasattr(bff, "transfer_smlm_registration"):
        pytest.skip("Paired native backend not installed")
    mrcfile = pytest.importorskip("mrcfile")
    from chimol.plugins.smlm.paired import compute_paired_average

    angle = np.arange(8)*np.pi/4
    points = np.concatenate([
        np.column_stack((100*np.cos(angle), 100*np.sin(angle), np.full(8, z)))
        for z in (-30, 30)])
    reference = tmp_path/"emitters.npz"
    np.savez(reference, model_points=points, __meta__=json.dumps({"units": "angstrom"}))
    reports, axial_centres = [], []
    for target_z in (80, -80):
        source = tmp_path/f"pair_{target_z}.csv"
        _write_pair(source, points, target_z)
        destination, report = compute_paired_average(
            source, tmp_path/f"target_{target_z}.mrc", reference=reference,
            reference_layer=1, target_layer=2, component="supplied target",
            angular_period_degrees=45, intrinsic_sigma_nm=0,
            grid_shape=(41, 41, 41), origin_nm=(-20, -20, -20), voxel_nm=1)
        assert report["selected_target_localizations"] == 90
        assert set(report["selected_particle_ids"]) == {1, 2, 3}
        assert not set(report["half1_particle_ids"]) & set(report["half2_particle_ids"])
        with mrcfile.open(destination) as archive:
            density = np.asarray(archive.data)
            z_axis = float(archive.header.origin.z)+np.arange(density.shape[0])*float(archive.voxel_size.z)
            axial_centres.append(float((density*z_axis[:, None, None]).sum()/density.sum()))
        reports.append(report)
    assert axial_centres[0] > 60 and axial_centres[1] < -60
    np.testing.assert_allclose(reports[0]["source_to_reference_transforms"],
                               reports[1]["source_to_reference_transforms"], atol=1e-12)
    np.testing.assert_array_equal(reports[0]["reference_final_mean_nll"],
                                  reports[1]["reference_final_mean_nll"])


def test_nup62_first_use_plan_is_bounded_and_does_not_mix_grouped_and_raw_sources():
    from chimol.plugins.smlm import raw_nup62

    path = Path(raw_nup62.__file__).parent/"reproduce_nup96_nup62_raw.py.txt"
    result = subprocess.run([sys.executable, str(path), "--plan"],
                            capture_output=True, text=True, check=True, timeout=10)
    plan = json.loads(result.stdout)
    assert plan["estimated_network_bytes"] <= plan["network_limit_bytes"] <= 600_000_000
    assert plan["whole_mat_download_required"] is False
    assert plan["grouped_csv_required"] is False


def test_six_density_controls_change_only_the_chosen_map_and_rendered_pixels(tmp_path, monkeypatch):
    pytest.importorskip("wgpu")
    from emtk.events import LEFT_BUTTON

    from chimol.hosts.native.app import ChimolApp
    from chimol.plugins.demos.material import cache_dir
    from chimol.ui.panels.registry import live_panel

    cache = cache_dir()
    files = ["npc_average.mrc", "npc_human_scaffold.ihm.npz"]+[
        f"npc_{component}_average.mrc" for component in ("elys", "nup133", "nup62", "nup153", "wga")]
    if any(not (cache/name).is_file() for name in files):
        pytest.skip("Computed reference maps absent; this test performs no downloads")
    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(cache))
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    app = ChimolApp(size=(1280, 960), backend="offscreen")
    try:
        app.viewer.gui._persist_enabled = False
        app.cmd.do("demo npc_integrative")
        end = time.monotonic()+2
        while time.monotonic() < end:
            before = np.asarray(app.draw_frame()).copy()
        maps = {oid: item.name for oid, item in app.viewer.objects.items()
                if app.viewer.get_volume(oid) is not None}
        assert set(maps.values()) == {"NPC_Nup96", "NPC_Elys", "NPC_Nup133", "NPC_Nup62", "NPC_Nup153", "NPC_WGA"}
        assert any(item.name == "human_NPC" and item.visible for item in app.viewer.objects.values())
        panel = live_panel(app.viewer, "density")
        assert len(panel._plot_boxes) == 6
        assert app.viewer.gui.window("density").h >= 408
        selected = next(oid for oid, name in maps.items() if name == "NPC_Nup133")
        alpha_before = {oid: panel.model.levels_for(oid)[0]["color"][3] for oid in maps}
        box, _slider = panel._row_alpha[selected]
        y = box.y+box.h/2
        app.renderer.on_pointer_press(box.x+box.w*0.6, y, LEFT_BUTTON)
        app.renderer.on_pointer_move(box.x+box.w*0.05, y)
        app.renderer.on_pointer_release(box.x+box.w*0.05, y, LEFT_BUTTON)
        after = np.asarray(app.draw_frame()).copy()
        assert panel.model.levels_for(selected)[0]["color"][3] < alpha_before[selected]-0.2
        for oid in maps:
            if oid != selected:
                assert panel.model.levels_for(oid)[0]["color"][3] == alpha_before[oid]
        assert np.count_nonzero(before[200:900, 340:1040] != after[200:900, 340:1040]) > 100
    finally:
        app.close()
