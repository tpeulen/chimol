"""The fps.json plan without a window: the model, the payload checks, the CLI, the example.

These were ChiSurf's ``fps_json_editor`` tests; the editor and its document now
live here only (``chimol.plugins.labelling``), so the tests moved with them and
exercise :class:`FpsModel` itself rather than copies of its logic.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from chimol.plugins.labelling.editor import (
    default_label_name,
    normalize_rgba,
    unique_label_name,
)
from chimol.plugins.labelling.fps import (
    FpsModel,
    normalize_payload,
    summarize_payload,
    validate_payload,
)
from chimol.plugins.labelling.fps_cli import main as fps_cli
from chimol.plugins.labelling.fps_cli import normalize_pdb_id

DEMOS = Path(__file__).resolve().parents[1] / "chimol" / "data" / "demos"


@pytest.fixture
def plan() -> dict:
    """Three positions, three distances, two score sets and a FlexFit section."""
    distance = {"error_neg": 1.0, "error_pos": 1.0, "Forster_radius": 52.0,
                "distance_type": "RDAMean"}
    return {
        "Distances": {
            "d1": {**distance, "distance": 10.0, "position1_name": "p1", "position2_name": "p2"},
            "d2": {**distance, "distance": 20.0, "position1_name": "p1", "position2_name": "p3"},
            "d3": {**distance, "distance": 30.0, "position1_name": "p2", "position2_name": "p3"},
        },
        "Positions": {f"p{i}": {"chain_identifier": "A", "residue_seq_number": i}
                      for i in (1, 2, 3)},
        "χ²": {
            "group_a": {"distances": ["d1", "d2"], "maximum_NaNs_allowed": 0, "penalty_NaN": 0},
            "group_b": {"distances": ["d2", "d3"]},
        },
        "FlexFit": {"FexResSet1": {
            "Flexible residues": [{"chain_identifier": "A", "residue_seq_number": 10}],
            "Bonds": [[{"chain_identifier": "A", "residue_seq_number": 10, "atom_name": "CA"},
                       {"chain_identifier": "A", "residue_seq_number": 20, "atom_name": "CB"}]],
        }},
    }


# -- the model ---------------------------------------------------------------
def test_a_plan_round_trips_through_the_model_unchanged(plan):
    model = FpsModel()
    model.payload = plan
    out = model.payload
    for key in ("Distances", "Positions", "χ²", "FlexFit"):
        assert out[key] == plan[key]
    assert out["χ²"]["group_a"]["penalty_NaN"] == 0


def test_unknown_top_level_keys_and_an_empty_plan_survive():
    model = FpsModel()
    model.payload = {"Distances": {}, "Positions": {}, "CustomField": {"nested": [1, 2]}}
    assert model.payload["CustomField"] == {"nested": [1, 2]}
    model.payload = {}
    assert (model.positions, model.distances, model.score_sets, model.extra_sections) == ({}, {}, {}, {})


def test_removing_a_distance_takes_it_out_of_every_score_set(plan):
    model = FpsModel()
    model.payload = plan
    model.remove_distance("d2")
    assert "d2" not in model.distances
    assert model.score_sets["group_a"]["distances"] == ["d1"]
    assert model.score_sets["group_b"]["distances"] == ["d3"]


def test_removing_a_position_removes_its_distances_everywhere(plan):
    model = FpsModel()
    model.payload = plan
    assert model.distances_referencing("p1") == ["d1", "d2"]
    model.remove_position("p1")
    assert "p1" not in model.positions and set(model.distances) == {"d3"}
    assert model.score_sets["group_a"]["distances"] == []
    assert model.score_sets["group_b"]["distances"] == ["d3"]
    model.remove_score_set("group_a")
    assert set(model.score_sets) == {"group_b"}


def test_av_colours_survive_and_8_bit_channels_normalise():
    model = FpsModel()
    model.payload = {"Positions": {"D1": {"av_color": [0.2, 0.4, 0.8, 0.55]}}, "Distances": {}}
    assert model.payload["Positions"]["D1"]["av_color"] == [0.2, 0.4, 0.8, 0.55]
    assert normalize_rgba([51, 102, 204, 128]) == (0.2, 0.4, 0.8, 128 / 255.0)
    assert normalize_rgba([0.2, 0.4, 0.8])[3] == pytest.approx(0.35)


def test_positions_get_compact_unique_names():
    assert default_label_name("E", 5) == "E5"
    assert default_label_name(" A ", "132") == "A132"
    assert unique_label_name("A132", {"A132", "A132_2"}) == "A132_3"
    assert unique_label_name("E5", {"A132"}) == "E5"


def test_a_gzipped_plan_loads_and_a_relative_structure_resolves(tmp_path, plan):
    (tmp_path / "s.pdb").write_text("END\n")
    plan["Positions"]["p1"]["pdb_path"] = "s.pdb"
    plan["Positions"]["p2"]["pdb_path"] = "1abc"  # a PDB ID stays as written
    path = tmp_path / "plan.fps.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fp:
        json.dump(plan, fp)
    model = FpsModel()
    model.load_file(path)
    assert model.positions["p1"]["pdb_path"] == str(tmp_path / "s.pdb")
    assert model.positions["p2"]["pdb_path"] == "1abc"


# -- the payload checks ------------------------------------------------------
def test_the_summary_reports_used_unused_and_missing_references():
    payload = {
        "Positions": {"A1": {}, "A2": {}},
        "Distances": {
            "ok": {"position1_name": "A1", "position2_name": "A2"},
            "bad": {"position1_name": "A1", "position2_name": "missing"},
        },
        "χ²": {"set1": {"distances": ["ok", "ghost"]}},
    }
    summary = summarize_payload(payload)
    assert summary["n_positions"] == 2
    assert summary["used_positions"] == ["A1", "A2"]
    assert summary["dangling_distances"] == [{"distance": "bad", "missing_positions": ["missing"]}]
    assert summary["missing_score_set_distances"] == [
        {"score_set": "set1", "missing_distances": ["ghost"]}]


def test_validation_flags_bad_references_and_normalising_adds_the_sections():
    result = validate_payload({"Positions": {"A1": {}},
                               "Distances": {"bad": {"position1_name": "A1",
                                                     "position2_name": "A2"}}})
    assert not result["valid"] and "missing position" in result["errors"][0]
    assert validate_payload([1, 2])["errors"] == ["payload must be a JSON object"]
    normalized = normalize_payload({"Positions": {"A1": {}}})
    assert normalized["Positions"] == {"A1": {}} and normalized["Distances"] == {}


def test_unused_positions_are_a_warning_not_an_error(plan):
    plan["Positions"]["p4"] = {}
    result = validate_payload(plan)
    assert result["valid"] and result["warnings"] == ["Unused position(s): p4"]


# -- the example the tour loads ----------------------------------------------
def test_the_shipped_example_is_a_valid_subset_of_the_t4l_network():
    example = json.loads((DEMOS / "labelling_example.fps.json").read_text(encoding="utf-8"))
    network = json.loads((DEMOS / "t4l_network.fps.json").read_text(encoding="utf-8"))
    assert validate_payload(example)["valid"]
    assert set(example["Positions"]) == {"19D", "119A", "132A"}
    for name, position in example["Positions"].items():
        assert position == network["Positions"][name]
        assert (DEMOS / position["pdb_path"]).is_file()
    for name, distance in example["Distances"].items():
        assert distance == network["Distances"][name]


# -- the CLI -----------------------------------------------------------------
def test_the_cli_validates_summarizes_and_normalizes(tmp_path, plan, capsys):
    good = tmp_path / "good.fps.json"
    good.write_text(json.dumps(plan), encoding="utf-8")
    assert fps_cli(["validate", str(good)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    assert fps_cli(["summarize", str(good)]) == 0
    assert json.loads(capsys.readouterr().out)["n_distances"] == 3
    out = tmp_path / "out" / "canon.fps.json"
    assert fps_cli(["normalize", str(good), "-o", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["FlexFit"] == plan["FlexFit"]
    bad = tmp_path / "bad.fps.json"
    bad.write_text(json.dumps({"Positions": {}, "Distances": {"x": {"position1_name": "a"}}}),
                   encoding="utf-8")
    assert fps_cli(["validate", str(bad)]) == 1
    assert fps_cli(["validate", str(tmp_path / "missing.json")]) == 2


def test_pdb_ids_are_checked_before_anything_is_fetched():
    assert normalize_pdb_id(" 148L ") == "148l"
    with pytest.raises(ValueError):
        normalize_pdb_id("148")


def test_the_cli_module_loads_no_window_or_gpu():
    """``chimol-fps`` runs on a machine with no display: no GPU or window toolkit is imported."""
    code = ("import sys, chimol.plugins.labelling.fps_cli; "
            "bad=[m for m in sys.modules if m.split('.')[0] in ('wgpu', 'rendercanvas', 'glfw')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
