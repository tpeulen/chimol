"""The labelling plan editor: the document rules, the commands, and the window.

What ChiSurf's FPS JSON editor card did, done in chimol's labelling window:
a positions table (Show, multi-select delete, Delete AV(s), Add Row named from
chain and residue, rename into the distances), per-position structures (a file
or a fetched PDB ID), the residue stepper, attachment pickers from the
structure, dye presets and models, the typed position fields, Compute AVs and
the automatic recompute, MRC export, the distances table with types, R0, d,
errors, scoring groups and pRDA distributions, FlexFit, Clear (asking first)
and the guided tour. Every button is a command, so most of this is asserted
through the command a script would type.
"""
from __future__ import annotations

import json
import pathlib
import shutil

import numpy as np
import pytest

import chimol
from chimol.plugins.labelling import editor as editor_module
from chimol.plugins.labelling.editor import (
    POSITION_FIELDS,
    FpsEditor,
    available_fields,
    default_label_name,
    unique_label_name,
)
from chimol.plugins.labelling.fps import FpsModel

PDB = pathlib.Path(chimol.__file__).resolve().parent / "data" / "demos" / "148l.pdb"


def _plan(path: str = str(PDB)) -> FpsModel:
    model = FpsModel()
    for name, res in (("A132", 132), ("D36", 36), ("D60", 60)):
        model.add_position(name, {"pdb_path": path, "chain_identifier": "E",
                                  "residue_seq_number": res, "atom_name": "CB",
                                  "simulation_type": "AV1", "linker_length": 20.0,
                                  "linker_width": 4.5, "radius1": 3.5})
    model.add_distance("36_132", {"position1_name": "D36", "position2_name": "A132",
                                  "Forster_radius": 52.0, "distance": 37.6,
                                  "distance_type": "RDAMean", "error_neg": 5.8, "error_pos": 5.8})
    model.add_distance("60_132", {"position1_name": "D60", "position2_name": "A132",
                                  "Forster_radius": 52.0, "distance": 49.2,
                                  "distance_type": "RDAMean", "error_neg": 5.3, "error_pos": 5.3})
    model.add_score_set("all", ["36_132", "60_132"])
    return model


def _editor(model=None) -> FpsEditor:
    ed = FpsEditor()
    ed.task_mode = "inline"
    ed.auto_av = False
    ed.adopt(model if model is not None else _plan())
    return ed


# --------------------------------------------------------------------------- #
# The document rules
# --------------------------------------------------------------------------- #
def test_names_come_from_chain_and_residue_and_stay_unique():
    assert default_label_name("A", 132) == "A132"
    assert default_label_name("", 7) == "7"
    assert unique_label_name("A132", ["A132", "A132_2"]) == "A132_3"


def test_a_new_row_on_a_structure_is_named_from_its_chain_and_residue():
    ed = _editor()
    rid = ed.add_position_row()
    assert not ed.is_draft(rid), "a row on a structure has a chain and residue, so a name"
    params = ed.position(rid)
    assert rid == f"{params['chain_identifier']}{params['residue_seq_number']}"
    assert params["atom_name"] in ("CB", "CA")


def test_add_position_names_it_and_picks_cb():
    ed = _editor()
    name = ed.add_position("", "E", 44, "")
    assert name == "E44"
    assert ed.position("E44")["atom_name"] == "CB"


def test_renaming_a_position_renames_it_in_its_distances():
    ed = _editor()
    assert ed.rename_position("A132", "T132")
    assert "A132" not in ed.doc.positions and "T132" in ed.doc.positions
    assert ed.doc.distances["36_132"]["position2_name"] == "T132"
    assert ed.doc.distances["60_132"]["position2_name"] == "T132"


def test_a_name_that_is_taken_is_refused():
    ed = _editor()
    assert not ed.rename_position("A132", "D36")
    assert ed.status_error


def test_deleting_positions_takes_their_distances_and_score_set_entries():
    ed = _editor()
    assert ed.delete_positions(["A132", "D36"]) == 2
    assert list(ed.doc.positions) == ["D60"]
    assert ed.doc.distances == {}
    assert ed.doc.score_sets["all"]["distances"] == []


def test_the_allowed_sphere_shows_half_the_linker_width_until_declared():
    ed = _editor()
    assert ed.position_field("A132", "allowed_sphere_radius") == pytest.approx(2.25)
    ed.set_position("A132", "linker_width", 6.0)
    assert ed.position_field("A132", "allowed_sphere_radius") == pytest.approx(3.0)
    assert "allowed_sphere_radius" not in ed.position("A132"), "showing it is not declaring it"
    ed.set_position("A132", "allowed_sphere_radius", 1.0)
    assert ed.position_field("A132", "allowed_sphere_radius") == pytest.approx(1.0)


def test_field_rows_are_typed_ranged_and_described():
    for row in POSITION_FIELDS:
        assert row["kind"] in ("float", "int", "str", "toggle")
        assert row["label"] and row["description"]
        if row["kind"] in ("float", "int"):
            assert row["minimum"] < row["maximum"]
    keys = {row["key"] for row in POSITION_FIELDS}
    assert {"linker_length", "linker_width", "radius1", "radius2", "radius3",
            "simulation_grid_resolution", "allowed_sphere_radius", "body_id", "anchor_atoms",
            "strip_mask", "chain_weighting", "contact_volume_thickness",
            "contact_volume_trapped_fraction", "min_sphere_volume_fraction"} <= keys


def test_a_field_waiting_for_imp_bff_appears_when_imp_bff_has_it(monkeypatch):
    """`radius_scale` is one row; it is shown exactly when IMP.bff declares its default."""
    class WithScale:
        AV_DEFAULT_RADIUS_SCALE = 0.84

    monkeypatch.setattr(editor_module, "_imp_bff", lambda: WithScale)
    row = next(r for r in available_fields() if r["key"] == "radius_scale")
    assert row["default"] == pytest.approx(0.84)
    monkeypatch.setattr(editor_module, "_imp_bff", lambda: None)
    assert all(r["key"] != "radius_scale" for r in available_fields())


def test_typed_fields_are_parsed_and_bad_numbers_refused():
    ed = _editor()
    assert ed.set_position("A132", "linker_length", "22.5")
    assert ed.position("A132")["linker_length"] == 22.5
    assert ed.set_position("A132", "body_id", "3")
    assert ed.position("A132")["body_id"] == 3
    assert not ed.set_position("A132", "linker_length", "long")
    assert not ed.set_position("A132", "residue_seq_number", "x")


def test_a_dye_preset_sets_the_dimensions_and_the_model():
    from chimol.plugins.labelling.dyes import get_dye, preset_names

    ed = _editor()
    name = preset_names()[0]
    ed.set_position("A132", "dye_preset", name)
    dye = get_dye(name)
    assert ed.position("A132")["linker_length"] == dye.linker_length
    assert ed.position("A132")["simulation_type"] == dye.simulation_type


def test_av0_is_a_point_dye():
    ed = _editor()
    ed.set_position("A132", "simulation_type", "AV0")
    _path, fields = ed._av_params("A132")
    assert fields["simulation_type"] == "AV1" and fields["radius1"] == 0.0


def test_the_attachment_lists_come_from_the_structure():
    ed = _editor()
    path = ed.structure_path("A132")
    assert "E" in ed.chains(path)
    assert 132 in ed.residues(path, "E")
    assert {"CA", "CB"} <= set(ed.atoms(path, "E", 132))


def test_the_stepper_walks_the_residue_along_the_chain():
    ed = _editor()
    assert ed.step_residue("A132", 1)
    assert ed.position("A132")["residue_seq_number"] == 133
    assert ed.step_residue("A132", -2)
    assert ed.position("A132")["residue_seq_number"] == 131


def test_a_pdb_id_is_fetched_through_chimols_fetch(tmp_path, monkeypatch):
    target = tmp_path / "chimol_pdb_1abc.pdb"
    shutil.copy(PDB, target)
    monkeypatch.setattr(editor_module, "fetched_pdb_path", lambda pdb_id: target)
    ed = _editor()
    assert ed.set_structure("A132", "1ABC")
    assert ed.position("A132")["pdb_path"] == str(target)
    assert not ed.set_structure("A132", "not-an-id.pdb")


def test_distances_types_sets_and_the_filter():
    ed = _editor()
    rows = ed.distance_rows()
    assert [r["type"] for r in rows] == ["dRDA", "dRDA"]
    assert rows[0]["R0"] == "52" and rows[0]["d"] == "37.6" and rows[0]["err_neg"] == "5.8"
    assert ed.set_distance("36_132", "type", "dRDAE")
    assert ed.doc.distances["36_132"]["distance_type"] == "RDAMeanE"
    assert ed.add_score_set("close")
    assert ed.set_distance("36_132", "score_set", "close")
    assert ed.distance_set("36_132") == "close"
    ed.set_score_filter("close")
    assert [r["row"] for r in ed.distance_rows()] == ["36_132"]
    assert ed.remove_score_set("close")
    assert len(ed.distance_rows()) == 2


def test_a_distance_row_becomes_a_distance_named_after_its_positions():
    ed = _editor()
    rid = ed.add_distance_row()
    ed.set_distance(rid, "position1_name", "D36")
    ed.set_distance(ed.selected_dist, "position2_name", "D60")
    assert "D36_D60" in ed.doc.distances
    assert ed.add_distance("D36", "D36") not in ed.doc.distances, "a distance joins two"


def test_a_prda_distance_takes_a_two_column_distribution(tmp_path):
    ed = _editor()
    data = tmp_path / "p.csv"
    data.write_text("rda,p\n30,0.1\n40,0.5\n50,0.4\n")
    assert ed.load_distribution("36_132", str(data))
    fields = ed.doc.distances["36_132"]
    assert fields["rda"] == [30.0, 40.0, 50.0] and fields["prda"] == [0.1, 0.5, 0.4]
    assert ed.distance_rows()[0]["type"] == "pRDA"


def test_flexfit_sets_residues_and_bonds():
    ed = _editor()
    assert ed.add_flexfit_set("loop")
    assert ed.add_flexfit_residue("E", 60)
    assert ed.add_flexfit_bond(("E", 59, "C"), ("E", 60, "N"))
    residues, bonds = ed.flexfit_rows()
    assert residues[0]["residue"] == "60" and bonds[0]["atom2"] == "N"
    assert ed.edit_flexfit_bond(0, "atom1", "CA")
    assert ed.doc.extra_sections["FlexFit"]["loop"]["Bonds"][0][0]["atom_name"] == "CA"
    assert ed.remove_flexfit_residue(0) and ed.remove_flexfit_bond(0)
    assert ed.remove_flexfit_set("loop")
    assert ed.doc.extra_sections["FlexFit"] == {}


def test_invalid_json_changes_nothing_and_valid_json_replaces_the_document():
    ed = _editor()
    assert not ed.apply_json_text("{ not json")
    assert len(ed.doc.positions) == 3
    payload = json.loads(ed.json_text)
    payload["Positions"]["A132"]["residue_seq_number"] = 131
    assert ed.apply_json_text(json.dumps(payload))
    assert ed.doc.positions["A132"]["residue_seq_number"] == 131


def test_save_writes_distances_score_sets_and_flexfit(tmp_path):
    ed = _editor()
    ed.add_flexfit_set("loop")
    assert ed.save(str(tmp_path / "plan"))
    written = json.loads((tmp_path / "plan.fps.json").read_text())
    assert set(written["Positions"]) == {"A132", "D36", "D60"}
    assert set(written["Distances"]) == {"36_132", "60_132"}
    assert written["χ²"]["all"]["distances"] == ["36_132", "60_132"]
    assert "loop" in written["FlexFit"]


def test_clear_forgets_the_document():
    ed = _editor()
    ed.clear()
    assert not ed.doc.positions and not ed.doc.distances and not ed.follow_scene


# --------------------------------------------------------------------------- #
# The scene half, through the commands
# --------------------------------------------------------------------------- #
@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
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
    original = cmd._emit_error
    cmd._emit_error = lambda text, *a, **k: (errors.append(str(text)), original(text, *a, **k))
    shutil.copy(PDB, tmp_path / "t4l.pdb")
    plan = _plan(str(tmp_path / "t4l.pdb"))
    plan_path = tmp_path / "t4l.fps.json"
    plan.save_file(plan_path)
    cmd.do(f'load "{tmp_path / "t4l.pdb"}"')
    cmd.do(f'fps_load "{plan_path}"')
    return viewer, cmd, errors, tmp_path


def _ed(cmd):
    from chimol.plugins.labelling.editor import editor_for

    ed = editor_for(cmd)
    ed.task_mode = "inline"
    return ed


def test_fps_load_hands_the_plan_to_the_editor_with_its_clouds(session):
    viewer, cmd, errors, _tmp = session
    ed = _ed(cmd)
    assert set(ed.doc.positions) == {"A132", "D36", "D60"}
    assert ed.doc.score_sets["all"]["distances"] == ["36_132", "60_132"]
    for name in ed.doc.positions:
        assert ed.av_object(name) is not None
        assert ed.volume_of(name) > 0.0
    assert all(row["volume"] not in ("", "...") for row in ed.position_rows())
    assert not errors, errors


def test_loading_a_plan_keeps_the_clouds_it_defines_the_same_way(session):
    """`fps_circle plan.fps.json` after `fps_load plan.fps.json` (the T4L demo) kept no cloud.

    Loading a document dropped the clouds of every position the editor held, so opening
    the network on the plan just computed deleted its volumes and means. Now a cloud
    stays when the new document defines its position the same way; a position that is
    gone, or defined differently, still loses its cloud.
    """
    viewer, cmd, errors, tmp = session
    ed = _ed(cmd)
    ids = {name: ed.av_object(name) for name in ("A132", "D36", "D60")}
    assert all(ids.values())
    assert ed.load(str(tmp / "t4l.fps.json"), compute=False)
    assert {name: ed.av_object(name) for name in ids} == ids, "the same plan again kept nothing"
    assert "36_132" in viewer.measurements and "60_132" in viewer.measurements

    changed = json.loads((tmp / "t4l.fps.json").read_text())
    del changed["Positions"]["A132"]
    changed["Positions"]["D60"]["linker_length"] = 12.0
    (tmp / "changed.fps.json").write_text(json.dumps(changed))
    assert ed.load(str(tmp / "changed.fps.json"), compute=False)
    assert ed.av_object("D36") == ids["D36"]
    assert ed.av_object("A132") is None, "a position the new plan does not have keeps no cloud"
    assert ed.av_object("D60") is None, "a cloud computed for another definition is not kept"
    assert not errors, errors


def test_the_show_box_is_the_clouds_visibility(session):
    viewer, cmd, _errors, _tmp = session
    ed = _ed(cmd)
    ed.set_position("A132", "visible", False)
    assert viewer.objects[ed.av_object("A132")].visible is False
    assert "36_132" not in viewer.measurements, "a line to a hidden cloud is hidden with it"
    ed.set_position("A132", "visible", True)
    assert viewer.objects[ed.av_object("A132")].visible is True
    assert "36_132" in viewer.measurements


def test_fps_position_computes_a_cloud_and_fps_delete_av_only_drops_it(session):
    viewer, cmd, errors, _tmp = session
    ed = _ed(cmd)
    cmd.do("fps_position , E, 44, CB")
    assert "E44" in ed.doc.positions and ed.av_object("E44") is not None
    cmd.do("fps_delete E44, av")
    assert "E44" in ed.doc.positions and ed.av_object("E44") is None
    assert not errors, errors


def test_fps_delete_removes_positions_their_distances_lines_and_clouds(session):
    viewer, cmd, _errors, _tmp = session
    ed = _ed(cmd)
    assert "36_132" in viewer.measurements
    cmd.do("fps_delete A132 D36")
    assert set(ed.doc.positions) == {"D60"}
    assert not ed.doc.distances
    assert ed.av_object("A132") is None and ed.av_object("D36") is None
    assert "36_132" not in viewer.measurements and "60_132" not in viewer.measurements


def test_a_changed_input_recomputes_the_cloud(session):
    viewer, cmd, _errors, _tmp = session
    ed = _ed(cmd)
    before = ed.scene_av("A132")
    cmd.do("fps_set A132, linker_length, 12")
    ed.wait()
    after = ed.scene_av("A132")
    assert after is not before
    assert after.params["linker_length"] == 12.0
    assert ed.volume_of("A132") < ed.volume_of("D36") * 2.0


def test_fps_step_moves_the_position_and_its_cloud(session):
    viewer, cmd, _errors, _tmp = session
    ed = _ed(cmd)
    old_mean = np.asarray(ed.scene_av("D36").mean_position).copy()
    cmd.do("fps_step D36, 1")
    ed.wait()
    assert ed.doc.positions["D36"]["residue_seq_number"] == 37
    assert not np.allclose(ed.scene_av("D36").mean_position, old_mean)


def test_fps_rename_reaches_the_distances_and_the_scene(session):
    viewer, cmd, _errors, _tmp = session
    ed = _ed(cmd)
    cmd.do("fps_rename A132, T132")
    assert ed.av_object("T132") is not None and ed.av_object("A132") is None
    assert viewer.measurements["36_132"]["positions_named"] == ("D36", "T132")


def test_fps_mrc_writes_maps_that_read_back(session):
    from chimol.io.mrc import load_mrc_grid

    viewer, cmd, errors, tmp = session
    ed = _ed(cmd)
    cmd.do(f'fps_mrc "{tmp / "A132.mrc"}", A132')
    grid = load_mrc_grid(tmp / "A132.mrc")
    av = ed.scene_av("A132")
    assert grid.shape == tuple(av.density.shape)
    assert np.allclose(grid.origin, av.grid_origin)
    cmd.do(f'fps_mrc "{tmp / "maps"}"')
    assert sorted(p.name for p in (tmp / "maps").iterdir()) == ["A132.mrc", "D36.mrc", "D60.mrc"]
    assert not errors, errors


def test_distance_commands_score_sets_distribution_and_flexfit(session):
    viewer, cmd, errors, tmp = session
    ed = _ed(cmd)
    cmd.do("fps_distance D36, D60, dRMP, 50, 40, 2, 3, all")
    fields = ed.doc.distances["D36_D60"]
    assert fields["distance_type"] == "Rmp" and fields["error_pos"] == 3.0
    assert "D36_D60" in ed.doc.score_sets["all"]["distances"]
    assert "D36_D60" in viewer.measurements
    data = tmp / "p.txt"
    data.write_text("# R p\n30 0.2\n40 0.8\n")
    cmd.do(f'fps_distribution D36_D60, "{data}"')
    assert ed.doc.distances["D36_D60"]["prda"] == [0.2, 0.8]
    cmd.do("fps_score_set close")
    cmd.do("fps_score_set close, remove")
    assert "close" not in ed.doc.score_sets
    cmd.do("fps_flexfit loop")
    cmd.do("fps_flexfit loop, residue, E 60")
    cmd.do("fps_flexfit loop, bond, E 59 C, E 60 N")
    entry = ed.doc.extra_sections["FlexFit"]["loop"]
    assert entry["Flexible residues"] == [{"chain_identifier": "E", "residue_seq_number": 60}]
    assert entry["Bonds"][0][1]["atom_name"] == "N"
    cmd.do("fps_delete D36_D60, distance")
    assert "D36_D60" not in ed.doc.distances and "D36_D60" not in viewer.measurements
    assert not errors, errors


def test_fps_save_writes_the_editors_document(session):
    viewer, cmd, _errors, tmp = session
    cmd.do("fps_flexfit loop")
    cmd.do(f'fps_save "{tmp / "out.fps.json"}"')
    written = json.loads((tmp / "out.fps.json").read_text())
    assert set(written["Distances"]) == {"36_132", "60_132"}
    assert "loop" in written["FlexFit"]


def test_a_dye_attached_by_command_joins_an_edited_plan(session):
    viewer, cmd, _errors, _tmp = session
    ed = _ed(cmd)
    cmd.do("add_dye resi 44 and name CB, AV1 20 4.5 3.5, E44x")
    ed.refresh()
    assert "E44x" in ed.doc.positions


def test_fps_clear_takes_the_plan_out_of_the_scene(session):
    viewer, cmd, _errors, _tmp = session
    ed = _ed(cmd)
    cmd.do("fps_clear")
    assert not ed.doc.positions
    assert not any(getattr(e.state, "av", None) is not None for e in viewer.objects.values())
    assert "36_132" not in viewer.measurements


# --------------------------------------------------------------------------- #
# The window
# --------------------------------------------------------------------------- #
class _Rect:
    x = 0.0
    y = 0.0
    w = 640.0
    h = 600.0


def _panel(cmd):
    from emtk.testing import RecordingPainter

    cmd.do("fps_circle , , Positions")
    viewer = cmd.window.viewer
    panel = viewer.gui.panels["fps_circle"]
    painter = RecordingPainter()
    for _ in range(3):
        panel.draw(painter, _Rect())
    return panel, painter


def _click(panel, name, double=False):
    from emtk.testing import RecordingPainter

    box = panel.control_rect(name)
    assert box is not None, f"{name} was not drawn"
    x, y = box[0] + box[2] / 2, box[1] + min(box[3] / 2, 8.0)
    panel.press(x, y, _Rect(), double=double)
    panel.release()
    for _ in range(2):
        panel.draw(RecordingPainter(), _Rect())


def test_the_window_has_five_tabs_and_a_header():
    from chimol.plugins.labelling.circle_window import HEADER, TABS

    assert TABS == ("Network", "Positions", "Distances", "FlexFit", "JSON")
    assert [h[0] for h in HEADER] == ["load", "save", "save_as", "clear", "guide", "help"]


def test_every_control_of_every_tab_is_drawn(session):
    viewer, cmd, _errors, _tmp = session
    panel, _p = _panel(cmd)
    wanted = {
        "Positions": ["add_row", "delete_rows", "delete_avs", "attach_sele", "browse_pdb", "res_prev",
                      "res_next", "compute", "save_mrc", "fetch_id", "fetch_pdb", "pos_rows"],
        "Distances": ["add_dist", "delete_dists", "remove_set", "load_distribution",
                      "score_filter", "new_set", "add_set", "dist_rows"],
        "FlexFit": ["flex_set", "new_flex", "add_flex_set", "remove_flex_set", "add_residue",
                    "remove_residue", "add_bond", "remove_bond", "res_rows", "bond_rows"],
    }
    for tab, names in wanted.items():
        cmd.do(f"fps_circle , , {tab}")
        from emtk.testing import RecordingPainter

        for _ in range(2):
            panel.draw(RecordingPainter(), _Rect())
        for name in names + ["load", "save", "save_as", "clear", "guide", "help"]:
            assert panel.control_rect(name) is not None, (tab, name)


def test_selecting_a_row_shows_its_form_with_the_attachment_pickers(session):
    from emtk.testing import RecordingPainter

    viewer, cmd, _errors, _tmp = session
    panel, _p = _panel(cmd)
    panel.editor.selected_pos = "A132"
    for _ in range(3):
        panel.draw(RecordingPainter(), _Rect())
    for name in ("p_pdb", "p_chain", "p_res", "p_atom", "p_preset", "p_model", "p_color",
                 "Simulation.fold", "Advanced.fold"):
        assert panel.control_rect(name) is not None, name
    view = panel._pages["Positions"].view
    assert "E" in view.chain_options() and "132" in view.residue_options()
    assert "CB" in view.atom_options()


def test_the_compute_button_runs_the_command(session):
    viewer, cmd, _errors, _tmp = session
    panel, _p = _panel(cmd)
    seen = []
    original = cmd.do
    cmd.do = lambda line, *a, **k: (seen.append(line), original(line, *a, **k))[1]
    _click(panel, "compute")
    assert "fps_compute" in seen
    panel.editor.wait()


def test_a_tab_press_runs_fps_circle_so_a_tour_sees_it(session):
    viewer, cmd, _errors, _tmp = session
    panel, _p = _panel(cmd)
    seen = []
    original = cmd.do
    cmd.do = lambda line, *a, **k: (seen.append(line), original(line, *a, **k))[1]
    _click(panel, "tab_Distances")
    assert panel._current_tab() == "Distances"
    assert "fps_circle , , Distances" in seen


def test_delete_rows_asks_once_for_the_whole_selection(session):
    viewer, cmd, _errors, _tmp = session
    panel, _p = _panel(cmd)
    view = panel._pages["Positions"].view
    view.picked_rows = [{"row": "A132"}, {"row": "D36"}]
    view.delete_rows()
    assert panel.pending is not None and "A132, D36" in panel.pending[0]
    assert "2 distance" in panel.pending[0]
    panel.answer(False)
    assert set(panel.editor.doc.positions) == {"A132", "D36", "D60"}, "Keep keeps"
    view.delete_rows()
    panel.answer(True)
    assert set(panel.editor.doc.positions) == {"D60"}


def test_clear_asks_first(session):
    viewer, cmd, _errors, _tmp = session
    panel, _p = _panel(cmd)
    _click(panel, "clear")
    assert panel.pending is not None and panel.editor.doc.positions
    _click(panel, "answer_yes")
    assert not panel.editor.doc.positions


def test_editing_a_name_in_the_table_renames(session):
    viewer, cmd, _errors, _tmp = session
    panel, _p = _panel(cmd)
    view = panel._pages["Positions"].view
    view.edit_row({"row": "D60"}, "name", "D61")
    assert "D61" in panel.editor.doc.positions
    assert panel.editor.doc.distances["60_132"]["position1_name"] == "D61"


def test_the_help_page_replaces_the_tabs(session):
    viewer, cmd, _errors, _tmp = session
    panel, _p = _panel(cmd)
    _click(panel, "help")
    assert panel.show_help and panel._pages.get("Help") is not None
    _click(panel, "help")
    assert not panel.show_help


def test_the_tour_points_at_real_controls_and_waits_for_their_commands(session):
    from chimol.ui.tours import load_tour

    viewer, cmd, _errors, _tmp = session
    tour = load_tour("fps_editor")
    panel, _p = _panel(cmd)
    gui = viewer.gui
    win = gui.window("fps_circle")
    for step in tour.steps:
        target = step.target or {}
        if target.get("control"):
            if target["control"] == "add_dist":
                cmd.do("fps_circle , , Distances")
            from emtk.testing import RecordingPainter

            for _ in range(2):
                panel.draw(RecordingPainter(), _Rect())
            assert panel.control_rect(target["control"]) is not None, target
            assert win.visible
        if target.get("control") and step.expect:
            assert step.expect.split()[0].startswith(("fps_", "load")), step.expect


#: What a user types (or presses) to walk the editor tour; what ChiSurf's
#: tour walkthrough test (`WALKTHROUGH["fps_editor"]`) runs too.
FPS_EDITOR_WALKTHROUGH = [
    "fps_load labelling_example.fps.json",
    "fps_circle , , Positions",
    "fps_position",
    "fps_step , 1",
    "fps_compute",
    "fps_circle , , Distances",
    "fps_distance",
    "fps_circle , , JSON",
]


def test_the_tour_walks_to_the_end_through_its_commands(tmp_path, monkeypatch):
    from chimol.commands.command import Cmd
    from chimol.core.viewer import Viewer
    from chimol.hosts.base import ViewerHost
    from chimol.ui.tours import load_tour
    from chimol.viewport.headless import SceneSink

    monkeypatch.setenv("HOME", str(tmp_path))
    viewer = Viewer(renderer_factory=SceneSink)
    host = ViewerHost(viewer)
    cmd = Cmd(None)
    host.cmd = cmd
    cmd.set_window(host)
    errors: list[str] = []
    original = cmd._emit_error
    cmd._emit_error = lambda text, *a, **k: (errors.append(str(text)), original(text, *a, **k))
    tour = load_tour("fps_editor")
    tour.advance()
    for line in FPS_EDITOR_WALKTHROUGH:
        cmd.do(line)
        _ed(cmd).wait()
        assert tour.observe(line), (tour.index, line)
    assert tour.current is None or not tour.current.waits
    assert not errors, errors
    ed = _ed(cmd)
    # The example's three positions, then the one the tour added; every one has its cloud.
    assert {"19D", "119A", "132A"} <= set(ed.doc.positions)
    assert len(ed.doc.positions) == 4
    assert all(ed.av_object(name) for name in ed.doc.positions)


def test_a_form_taller_than_the_window_scrolls_with_the_wheel(session):
    """At 800x600 the selected position's Simulation fields lie below the window's foot."""
    from emtk.testing import RecordingPainter

    class Small:
        x = 0.0
        y = 0.0
        w = 520.0
        h = 380.0

    viewer, cmd, _errors, _tmp = session
    cmd.do("fps_circle , , Positions")
    panel = viewer.gui.panels["fps_circle"]
    panel.editor.selected_pos = "A132"
    for _ in range(3):
        panel.draw(RecordingPainter(), Small())
    page = panel._pages["Positions"]
    before = page.rects["p_pdb"][1]
    bx, by, bw, bh = page.box
    for _ in range(3):
        panel.wheel(bx + 6, by + bh - 40, -3, Small())
        panel.draw(RecordingPainter(), Small())
    assert page.rects["p_pdb"][1] < before, "the wheel did not scroll the form"


def test_a_position_is_placed_by_pointing_at_an_atom(session):
    """The card's click-an-atom: select it in the viewer, then Attach to selection."""
    viewer, cmd, errors, _tmp = session
    ed = _ed(cmd)
    cmd.do("select sele, resi 44 and name CA")
    cmd.do("fps_attach D60")
    ed.wait()
    assert ed.doc.positions["D60"]["residue_seq_number"] == 44
    assert ed.doc.positions["D60"]["atom_name"] == "CA"
    cmd.do("select sele, resi 109 and name CB")
    cmd.do("fps_attach")
    assert "E109" in ed.doc.positions and ed.av_object("E109") is not None
    assert not errors, errors


T4L_3GUN = PDB.with_name("t4l_3gun.pdb")


def _two_structure_plan(folder: pathlib.Path) -> pathlib.Path:
    """A plan whose sites sit on two structures, named relative to the document.

    The shape of ChiSurf's HIV-RT example (protein sites on one file, DNA
    sites on another): computed on one structure, half the sites do not exist.
    """
    (folder / "structures").mkdir()
    shutil.copy(PDB, folder / "structures" / "lyso_e.pdb")
    shutil.copy(T4L_3GUN, folder / "structures" / "lyso_a.pdb")
    model = FpsModel()
    model.add_position("E132", {"pdb_path": "structures/lyso_e.pdb", "chain_identifier": "E",
                                "residue_seq_number": 132, "atom_name": "CB"})
    model.add_position("A36", {"pdb_path": "structures/lyso_a.pdb", "chain_identifier": "A",
                               "residue_seq_number": 36, "atom_name": "CB"})
    model.add_distance("36_132", {"position1_name": "A36", "position2_name": "E132",
                                  "Forster_radius": 52.0, "distance": 40.0,
                                  "distance_type": "RDAMean"})
    plan = folder / "two.fps.json"
    model.save_file(plan)
    return plan


@pytest.mark.parametrize("verb", ["fps_load", "load"])
def test_a_plan_on_two_structures_loads_whole_with_both_structures(tmp_path, monkeypatch, verb):
    from chimol.commands.command import Cmd
    from chimol.core.viewer import Viewer
    from chimol.hosts.base import ViewerHost
    from chimol.viewport.headless import SceneSink

    monkeypatch.setenv("HOME", str(tmp_path))
    plan = _two_structure_plan(tmp_path)
    viewer = Viewer(renderer_factory=SceneSink)
    host = ViewerHost(viewer)
    cmd = Cmd(None)
    host.cmd = cmd
    cmd.set_window(host)
    errors: list[str] = []
    original = cmd._emit_error
    cmd._emit_error = lambda text, *a, **k: (errors.append(str(text)), original(text, *a, **k))
    cmd.do(f'{verb} "{plan}"')
    assert not errors, errors
    ed = _ed(cmd)
    assert ed.av_object("E132") is not None and ed.av_object("A36") is not None
    sources = sorted(pathlib.Path(e.source_path).name for e in viewer.objects.values()
                     if getattr(e, "source_path", None))
    assert sources == ["lyso_a.pdb", "lyso_e.pdb"], "each named structure loaded, once"
    assert "36_132" in viewer.measurements
    cmd.do(f'fps_load "{plan}"')
    sources = [e.source_path for e in viewer.objects.values() if getattr(e, "source_path", None)]
    assert len(sources) == 2, "loading the plan again does not load its structures again"


def test_a_structure_given_to_fps_load_is_used_for_every_position(session):
    viewer, cmd, errors, tmp = session
    plan = tmp / "t4l.fps.json"
    cmd.do(f'fps_load "{plan}", "{tmp / "t4l.pdb"}"')
    ed = _ed(cmd)
    assert ed.structure_override.endswith("t4l.pdb")
    assert all(ed.av_object(n) is not None for n in ed.doc.positions)
    assert not errors, errors


# --------------------------------------------------------------------------- #
# A saved session keeps the plan around the dye clouds
# --------------------------------------------------------------------------- #
def test_a_session_round_trips_scoring_groups_and_flexfit_sets(session):
    """Before: the session came back with its clouds and none of the scoring groups or FlexFit sets."""
    viewer, cmd, errors, tmp = session
    ed = _ed(cmd)
    assert ed.add_score_set("close")
    assert ed.set_distance("36_132", "score_set", "close")
    assert ed.add_flexfit_set("loop")
    assert ed.add_flexfit_residue("E", 60)
    assert ed.add_flexfit_bond(("E", 59, "C"), ("E", 60, "N"))
    ed.set_score_filter("close")
    before = json.loads(json.dumps(ed.doc.payload))
    assert before["χ²"]["close"]["distances"] == ["36_132"]

    target = tmp / "plan.chimol"
    cmd.do(f'session_save {target}')
    ed.clear()                       # the plan is gone, as in a fresh process
    assert not ed.doc.score_sets and not ed.flexfit
    cmd.do(f'session_load {target}')

    ed = _ed(cmd)
    assert ed.doc.score_sets["close"]["distances"] == ["36_132"]
    assert ed.doc.score_sets == before["χ²"]
    assert ed.flexfit_names == ["loop"]
    assert ed.doc.payload["FlexFit"] == before["FlexFit"]
    assert ed.score_filter == "close" and ed.flexfit_set == "loop"
    assert set(ed.doc.positions) == {"A132", "D36", "D60"}
    assert not errors, errors


def test_loading_a_session_without_a_plan_forgets_the_previous_plan(session):
    viewer, cmd, errors, tmp = session
    ed = _ed(cmd)
    assert ed.add_flexfit_set("loop")
    empty = tmp / "empty.chimol"
    # a session written before any plan existed
    from chimol.core.services.session import save_session

    save_session(viewer, empty)      # no owner: no plan section
    cmd.do(f'session_load {empty}')
    assert not _ed(cmd).flexfit and not _ed(cmd).doc.score_sets
    assert not errors, errors
