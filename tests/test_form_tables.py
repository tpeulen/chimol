"""A view spec's tables are drawn by the form panel, and a busy panel keeps a page drawing."""
from __future__ import annotations

from chimol.hosts.base import panels_animating
from chimol.ui.panels.form import FormWindow

SPEC = {
    "title": "Results",
    "sections": [
        {"type": "value", "attr": "cutoff", "label": "Cutoff", "kind": "float"},
        {"type": "custom", "key": "data_table",
         "options": {"source": "rows", "selected_call": "picked",
                     "columns": [{"key": "name", "title": "Name"},
                                 {"key": "score", "title": "Score"}]}},
    ],
}


class _Model:
    def __init__(self):
        self.cutoff = 0.5
        self.rows = [{"name": "a", "score": 1.0}, {"name": "b", "score": 2.0}]
        self.chosen = None

    def picked(self, record):
        self.chosen = record


def test_tables_are_bound_and_settings_still_rows():
    form = FormWindow(SPEC, _Model())
    assert form.missing == []
    assert form.panel is not None
    assert [t.source for t in form.panel.tables] == ["rows"]
    assert [s.key for s in form.model.settings] == ["cutoff"]


def test_spec_without_tables_keeps_the_plain_editor():
    form = FormWindow({"sections": SPEC["sections"][:1]}, _Model())
    assert form.panel is None


def test_refresh_rebuilds_a_form_with_tables():
    model = _Model()
    form = FormWindow(SPEC, model)
    before = form.panel
    form.refresh()
    assert form.panel is not before and form.panel.tables[0].model is model


def test_table_form_routes_pointer_input_through_the_panel():
    form = FormWindow(SPEC, _Model())
    # Current emtk panels own their input through ImApp; no editor/_target
    # attributes exist. Exercise the actual input API rather than only rows.
    assert form.press(80, 120, None)
    assert any(form.panel.io.mouse_down)
    assert form.drag(90, 130, None)
    assert form.panel.io.mouse_pos == (90.0, 130.0)
    assert form.wheel(90, 130, 1, None)
    form.release()
    # emtk holds a release back until a frame has seen its press (a press and
    # release inside one frame must still be a click), so the
    # button is up after the next frame, not at the call.
    from emtk.quad_painter import QuadPainter

    form.panel.draw(QuadPainter(), 0.0, 0.0, 400.0, 300.0)
    assert not any(form.panel.io.mouse_down)


class _Busy:
    def __init__(self, busy):
        self.busy = busy

    def animating(self):
        return self.busy


class _Gui:
    def __init__(self, *panels):
        self.panels = {str(i): p for i, p in enumerate(panels)}


def test_a_busy_panel_asks_for_frames():
    assert not panels_animating(None)
    assert not panels_animating(_Gui(object(), _Busy(False)))
    assert panels_animating(_Gui(object(), _Busy(True)))
