"""An object that is gone does not stay in memory, and undo still brings it back as it was.

The change log kept 512 removed objects complete with their meshes, the undo list all of them, and
the renderer's bounds every geometry ever drawn: after fifteen demos all fifteen scenes were alive.
"""
from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest
from chimol.core.model import objects as model
from chimol.core.model.object_state import _MolViewObjectEntry
from chimol.core.model.objects import ObjectRegistry


def _entry(name="a", atoms=1000):
    entry = _MolViewObjectEntry(object_id=name, name=name)
    entry.state.coords = np.zeros((atoms, 3), dtype=np.float32)
    entry.built_scene_objects = [np.zeros(8)]
    return entry


def test_the_log_names_a_removed_object_and_does_not_keep_it():
    registry = ObjectRegistry({"a": _entry()})
    gone = weakref.ref(registry["a"])
    del registry["a"]
    assert [(c.kind, c.object_id, c.payload) for c in registry.history()] == [("remove", "a", None)]
    registry._undo.clear()
    gc.collect()
    assert gone() is None


def test_an_object_waits_for_undo_without_the_geometry_it_was_drawn_with():
    entry = _entry()
    registry = ObjectRegistry({"a": entry})
    registry["a"] = entry  # put back in place: it is still drawn
    assert entry.built_scene_objects is not None
    del registry["a"]
    assert entry.built_scene_objects is None and entry.built_fingerprint is None
    registry.undo()
    assert registry["a"] is entry and len(entry.state.coords) == 1000


def test_the_undo_list_is_limited_in_number(monkeypatch):
    monkeypatch.setattr(model, "UNDO_CHANGES", 3)
    registry = ObjectRegistry()
    for i in range(5):
        registry[str(i)] = _entry(str(i))
    registry.clear()
    assert [registry.undo().object_id for _ in range(3)] == ["4", "3", "2"]
    assert registry.undo() is None and list(registry) == ["2", "3", "4"]


def test_the_undo_list_is_limited_in_memory_and_keeps_the_newest(monkeypatch):
    size = _entry().held_bytes()
    assert size == 12000
    monkeypatch.setattr(model, "UNDO_BYTES", 2 * size)
    registry = ObjectRegistry({str(i): _entry(str(i)) for i in range(4)})
    registry["large"] = _entry("large", atoms=100_000)
    for key in ("0", "1", "2"):
        del registry[key]
    assert [c.object_id for c in registry._undo] == ["1", "2"]
    del registry["large"]
    assert [c.object_id for c in registry._undo] == ["large"], "the newest stays, however large"
    assert registry.undo().object_id == "large" and "large" in registry


def _open():
    from chimol.hosts.native.app import ChimolApp

    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    app.renderer._internal_gui._persist_enabled = False
    return app


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    app = _open()
    app.cmd.set_message_callback(lambda message: None)  # no message line in the picture
    yield app
    app.close()


def _settled(app):
    """The picture once the smoothing over several frames has come to rest."""
    last = None
    for _ in range(60):
        picture = np.asarray(app.renderer.draw_frame()).copy()
        if last is not None and np.array_equal(picture, last):
            return picture
        last = picture
    pytest.fail("the picture does not come to rest")


def test_undo_of_a_delete_gives_the_object_back_with_its_looks(app):
    from chimol.plugins.demos.catalog import DEMO_DIR

    for line in (f"load {DEMO_DIR / '148l.pdb'}", "as cartoon", "color orange", "show sticks, resi 20-40",
                 "color green, resi 20-40", "orient"):
        app.cmd.do(line)
    (key,) = app.viewer.objects
    before = _settled(app)
    assert np.ptp(before) > 100
    app.cmd.do("delete all")
    assert not np.array_equal(_settled(app), before)
    assert app.viewer.undo_objects().object_id == key
    app.cmd.do("orient")
    assert np.array_equal(_settled(app), before)


def test_the_bounds_of_a_geometry_go_with_it():
    from chimol.render.pack import PackedGeometry
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    try:
        renderer = WgpuMeshRenderer(64, 48)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    geom = PackedGeometry(kind="mesh", positions=np.eye(3, dtype=np.float32))
    lo, hi, _grow = renderer._geometry_bounds(geom)
    assert (lo == 0).all() and (hi == 1).all()
    assert renderer._geometry_bounds(geom)[0] is lo, "computed once"
    # another geometry on the same array has its own entry, and is not dropped with the first one
    other = PackedGeometry(kind="mesh", positions=geom.positions)
    kept = renderer._geometry_bounds(other)[0]
    gone = weakref.ref(geom)
    del geom
    assert gone() is None and renderer._geometry_bounds(other)[0] is kept
    del other
    assert renderer._bounds_cache == {}


@pytest.mark.parametrize("look", ["cartoon", "spheres", "sticks", "lines", "surface"])
def test_an_empty_viewport_keeps_no_geometry(app, look):
    """`delete all` frees what was drawn, in the graphics card's buffers and in Python."""
    from chimol.plugins.demos.catalog import DEMO_DIR
    from chimol.render.pack import PackedGeometry

    app.cmd.do(f"load {DEMO_DIR / '148l.pdb'}")
    app.cmd.do(f"as {look}")
    for _ in range(3):
        app.renderer.draw_frame()
    drawn = [weakref.ref(o.geometry) for o in app.renderer._packed.objects]
    assert drawn and isinstance(drawn[0](), PackedGeometry)
    app.cmd.do("delete all")
    app.renderer.draw_frame()
    gc.collect()
    assert [ref() for ref in drawn] == [None] * len(drawn)


def test_the_history_panel_marks_what_was_undone(app):
    from emtk import style

    from chimol.plugins.demos.catalog import DEMO_DIR
    from chimol.plugins.history import window

    app.cmd.do(f"load {DEMO_DIR / '148l.pdb'}")
    app.cmd.do("delete all")
    model_ = window._HistoryRows(app.viewer)
    app.viewer.undo_objects()
    model_.refresh()
    undone = [model_.row(i).text for i in range(model_.row_count()) if model_.row(i).colour == style.DIM]
    assert len(undone) == 1 and undone[0].startswith("remove")
