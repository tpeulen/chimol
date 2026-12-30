"""Tests for residue picking in Labelling Wizard."""
from __future__ import annotations

import pathlib
import numpy as np
import pytest

import chimol
from chimol.commands.command import Cmd
from chimol.core.viewer import Viewer
from chimol.hosts.base import ViewerHost
from chimol.viewport.headless import SceneSink

_PDB = pathlib.Path(chimol.__file__).resolve().parent / "data" / "demos" / "148l.pdb"


class FakeClickEvent:
    def __init__(self, x: float, y: float, button: int = 1, modifiers=None):
        self._x = float(x)
        self._y = float(y)
        self._button = int(button)
        self._modifiers = modifiers

    def pos(self):
        class _Pos:
            def __init__(self, x, y):
                self._x, self._y = x, y
            def x(self): return self._x
            def y(self): return self._y
        return _Pos(self._x, self._y)

    def x(self): return self._x
    def y(self): return self._y
    def button(self): return self._button
    def modifiers(self): return self._modifiers


def test_labelling_wizard_picking_and_selection():
    viewer = Viewer(renderer_factory=SceneSink)
    host = ViewerHost(viewer)
    cmd = Cmd(None)
    host.cmd = cmd
    cmd.set_window(host)
    cmd.do(f'load "{_PDB}"')

    obj_id = viewer.get_active_object_id()
    entry = viewer.objects[obj_id]
    coords = entry.state.all_atom_coords
    surface = viewer._pick_surface()
    sx, sy, vis = surface.project_to_screen(coords)

    # Start labelling wizard
    cmd.do("wizard labelling")
    assert viewer.wizard is not None
    assert viewer.wizard.name == "labelling"
    assert viewer.wizard.scene_wide_picks is True

    # 1. Click on atom 400 (GLY 51)
    ev = FakeClickEvent(sx[400], sy[400])
    viewer.handle_mouse_click(ev, action="+/-")

    res = viewer.wizard.residue
    assert res != (), "No residue was picked by labelling wizard"
    assert res[0] == obj_id
    assert res[3] in ("GLY", "MET", "ARG")  # Valid AA name
    # Viewer must have selected the residue
    assert len(viewer.selected_residues) == 1

    # 2. Test unpick
    cmd.do("wizard unpick")
    assert viewer.wizard.residue == ()
    assert len(viewer.selected_residues) == 0

    # 3. Pick again from sequence strip / selection change
    viewer.set_selected_residues([10])
    assert viewer.wizard.residue != ()
    assert viewer.wizard.residue[2] == int(entry.state.residue_ids[10])

    # 4. Attach dye and check picking when AV is active
    cmd.do("wizard dye, av1 20 0.5 3.5")
    cmd.do("wizard apply")
    assert len(viewer.wizard.created) == 1
    assert viewer.wizard.residue == ()
    assert len(viewer.selected_residues) == 0

    # Activate the AV object (coords=None)
    av_id = viewer.wizard.created[-1]
    viewer.set_active_object(av_id)
    assert viewer._coords is None

    # Clicking on structure atom should still pick the residue through scene-wide pick
    ev2 = FakeClickEvent(sx[200], sy[200])
    viewer.handle_mouse_click(ev2, action="+/-")
    assert viewer.wizard.residue != ()
    assert viewer.wizard.residue[0] == obj_id
