"""The line below the sequence strip names what the strip does not show, and only then stands there.

A row is one object with all its chains. The line subtracted the number of rows from the number of
chains: under 148L, whose two chains are both in the one row, it said "… and 1 more chains", and the
scroll bar moved below the strip.
"""
from __future__ import annotations

import pytest

pytest.importorskip("emtk")


class _Painter:
    """Notes the texts; every other call is accepted."""

    #: The font emtk notes on a painter; it is asked for by name.
    _emtk_font = (None, 0.0)

    def __init__(self):
        self.texts: list[str] = []

    def text(self, *args, **kwargs):
        self.texts += [a for a in args if isinstance(a, str)]

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.fixture
def app(tmp_path, monkeypatch):
    from chimol.hosts.native.app import ChimolApp

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    try:
        app = ChimolApp(size=(900, 600), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    app.cmd.do("set seq_view, 1")
    yield app
    app.close()


def _strip(app, names):
    """The strip with 148L loaded once per name: the panel, and the line that says what is missing."""
    from chimol.plugins.demos.catalog import DEMO_DIR

    for name in names:
        app.cmd.do(f"load {DEMO_DIR / '148l.pdb'}, {name}")
    app.sync_panel()
    gui = app.viewer.gui
    gui.layout(900, 600)
    painter = _Painter()
    gui._paint_sequence(painter)
    assert [row.name for row in gui.sequences] == list(names)
    track, strip = gui._seq_track, gui._seq_strip
    assert track.y + track.h <= strip.y + strip.h, "the scroll bar lies in the strip"
    return gui, [text for text in painter.texts if text.startswith("…")]


def test_nothing_is_missing_when_all_chains_are_in_the_row(app):
    gui, missing = _strip(app, ["lysozyme"])
    codes = gui.sequences[0].codes
    assert "E " in codes and "S " in codes, "both chains stand in the row"
    assert len(gui._seq_rows) == 1 and missing == []


@pytest.mark.parametrize("over, line", [(0, []), (1, ["… and 1 more object"]), (3, ["… and 3 more objects"])])
def test_the_line_counts_the_objects_that_have_no_row(app, over, line):
    app.viewer.gui.layout(900, 600)
    room = app.viewer.gui.max_sequence_rows()
    gui, missing = _strip(app, [f"copy{i}" for i in range(room + over)])
    assert len(gui._seq_rows) == room and missing == line
