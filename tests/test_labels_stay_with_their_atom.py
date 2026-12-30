"""A label stays with the atom it was written for when atoms are removed or sorted.

The texts are kept by atom index. `remove` and `sort` moved everything else that is kept so, and not
the labels: after `remove resi 1` the text "ALA4" stood at an atom of residue 5, in the picture too.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("emtk")


@pytest.fixture
def app(tmp_path, monkeypatch):
    from chimol.hosts.native.app import ChimolApp
    from chimol.plugins.demos.catalog import DEMO_DIR

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    app.cmd.do(f"load {DEMO_DIR / 'solvated_fragment.pdb'}")
    app.cmd.do('label name CA, "%s%s" % (resn, resi)')
    yield app
    app.close()


def _labelled(app, name="CA"):
    """The atoms that carry a label: what the text says, and what the atom is."""
    state = next(iter(app.viewer.objects.values())).state
    atoms = state.atoms
    said = [state.labels[i] for i in sorted(state.labels)]
    truth = [f"{atoms['res_name'][i].strip()}{int(atoms['res_id'][i])}" for i in sorted(state.labels)]
    assert all(str(atoms["atom_name"][i]).strip() == name for i in state.labels)
    return said, truth, state


def test_a_label_stays_when_atoms_before_it_are_removed(app):
    before, truth, state = _labelled(app)
    assert before == truth and len(before) >= 4
    first = int(state.atoms["res_id"].min())
    app.cmd.do(f"remove resi {first}")
    after, truth, state = _labelled(app)
    assert after == truth
    assert after == before[1:], "the label of the removed residue is gone, the others are left"


def test_the_picture_writes_the_label_at_its_atom(app):
    state = _labelled(app)[2]
    app.cmd.do(f"remove resi {int(state.atoms['res_id'].min())}")
    state = _labelled(app)[2]
    drawn = {}
    for obj in app.viewer.get_current_scene().objects:
        if obj.geometry.kind == "text" and "labels" in (obj.geometry.meta or {}):
            drawn[obj.geometry.meta["labels"][0]] = np.asarray(obj.geometry.positions).reshape(-1, 3)[0]
    coords = np.asarray(app.viewer._all_atom_coords)
    for index, text in state.labels.items():
        assert np.linalg.norm(drawn[text] - coords[index]) == pytest.approx(
            min(np.linalg.norm(drawn[text] - coords, axis=1)), abs=1e-6)


def test_a_label_stays_when_the_atoms_are_sorted(app):
    app.cmd.do('label all, ""')
    app.cmd.do('label name CB, "%s%s" % (resn, resi)')
    before, _truth, state = _labelled(app, "CB")
    where = sorted(state.labels)
    app.cmd.do("sort")  # CB goes before C and O; CA would keep its place
    after, truth, state = _labelled(app, "CB")
    assert sorted(state.labels) != where, "the sort moved no labelled atom, so this shows nothing"
    assert after == truth and sorted(after) == sorted(before)


def test_the_two_functions_on_a_plain_state():
    from types import SimpleNamespace

    from chimol.analysis.atom_order import permute_atom_state, subset_atom_state

    state = SimpleNamespace(labels={0: "a", 2: "c", 3: "d"})
    subset_atom_state(state, np.array([False, True, True, True]))
    assert state.labels == {1: "c", 2: "d"}
    permute_atom_state(state, np.array([2, 0, 1]))  # the third atom comes first
    assert state.labels == {2: "c", 0: "d"}


def _label_boxes(labels):
    """The drawn box of each label, ``(left, top, right, bottom)``, all of them projected to one point."""
    from chimol.render.figure import label_quads

    def project(points):
        n = len(points)
        return np.full(n, 200.0), np.full(n, 100.0), np.linspace(0.1, 0.2, n), np.ones(n, dtype=bool)

    vertices, depths = label_quads(labels, project, size=14.0)
    boxes = []
    for depth in np.unique(depths):
        x, y = np.asarray(vertices)[depths == depth][:, :2].T
        boxes.append((x.min(), y.min(), x.max(), y.max()))
    return boxes


def test_values_of_measurements_do_not_lie_on_each_other():
    """The values of crossing distances were one unreadable spot; the label of an atom stays put."""
    from chimol.viewport.canvas import Label

    white = (1.0, 1.0, 1.0, 1.0)
    spread = _label_boxes([Label(np.zeros(3), t, white, spread=True) for t in ("45.7", "52.1", "38.0")])
    tops = sorted(box[1] for box in spread)
    assert len(spread) == 3 and min(np.diff(tops)) > 10
    assert max(tops) - min(tops) < 3 * 14 * 1.6  # still beside their dashes
    fixed = _label_boxes([Label(np.zeros(3), t, white) for t in ("45.7", "52.1", "38.0")])
    assert max(box[1] for box in fixed) - min(box[1] for box in fixed) < 3
