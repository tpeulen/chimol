"""The one density-resolution rule, and proof the two call sites follow it.

``_volview_for(None)`` (the volume gestures) and the density panel's
``_grid()`` used to carry the same answer under different rules -- active
then an open-order slot list, versus pinned, active, then a newest-object
scan -- and the space between them was the defect class PRD-126's review
named: a scene with a map, an active annotation object and two open
volumes let the crosshair read one volume while the panel edited another.
Both now call :func:`chimol.core.viewer.density.resolve_density`; these
tests pin the rule itself and the agreement of the two callers in exactly
the ambiguous scenes that caused the class.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.core.viewer.density import resolve_density
from chimol.render.vol import is_vol_view


class _Entry:
    """The least an entry can be: a state, maybe a density in it."""

    def __init__(self, density=None):
        self.state = type("State", (), {"volume": density})()


class _Grid:
    """A map grid stand-in (only identity matters here)."""


class _Vol:
    """A volume stand-in -- anything the stand-in predicate calls a volume."""


def test_active_object_owns_the_unqualified_reference():
    """Active density first -- a newer density does not out-shout it."""
    old, new = _Grid(), _Grid()
    objects = {"m": _Entry(old), "m2": _Entry(new)}
    assert resolve_density(objects, "m") == ("m", old)


def test_without_an_active_density_the_newest_one_answers():
    """The fallback is last in object-list order -- the order the user sees."""
    first, second = _Grid(), _Grid()
    objects = {"a": _Entry(first), "b": _Entry(), "c": _Entry(second)}
    assert resolve_density(objects, None) == ("c", second)
    assert resolve_density(objects, "zzz-missing") == ("c", second)


def test_the_predicate_narrows_candidates_never_the_rule():
    """A narrowing predicate skips a qualifying active map, then still asks active-first."""
    grid, view = _Grid(), _Vol()
    objects = {"map": _Entry(grid), "vol": _Entry(view)}
    volumes_only = lambda density: isinstance(density, _Vol)  # noqa: E731
    # The gestures mean a volume: the active map does not qualify, so the
    # newest *volume* answers -- the map is not drift, it is the narrowing.
    assert resolve_density(objects, "map", predicate=volumes_only) == (
        "vol", view)
    # The panel means any density: the active map wins outright.
    assert resolve_density(objects, "map") == ("map", grid)


def test_an_empty_scene_resolves_to_nothing():
    """No entries, no density, no vote -- and never a raise."""
    assert resolve_density({}, None) == (None, None)
    assert resolve_density({"m": _Entry()}, "m",
                           predicate=is_vol_view) == (None, None)


def _id_by_name(viewer, name):
    for oid, entry in viewer.objects.items():
        if getattr(entry, "name", "") == name:
            return oid
    raise AssertionError(f"no object named {name!r}")


def _assert_agree(viewer, model):
    """The two call sites name the same object, whatever the scene."""
    resolved = resolve_density(viewer.objects, viewer.get_active_object_id())
    grid = model._grid()
    assert grid is resolved[1]
    assert model._object_id == resolved[0]
    return grid


@pytest.fixture(scope="module")
def resolution(tmp_path_factory):
    """App, one map, two volumes -- the ambiguous scene, for real."""
    pytest.importorskip("wgpu")

    from chimol.core.model.volume import VolumeGrid
    from chimol.hosts.native.app import ChimolApp
    from chimol.plugins.density.model import VolumeViewModel
    from chimol.render.vol import build_volume

    application = ChimolApp(backend="offscreen", size=(800, 600))
    viewer = application.viewer
    rng = np.random.default_rng(11)
    viewer.add_volume(VolumeGrid.from_array(
        rng.normal(size=(16, 16, 16)).astype(np.float32), name="map"))

    folder = tmp_path_factory.mktemp("resolution")
    views = []
    for i in (1, 2):
        grid = VolumeGrid.from_array(
            (rng.normal(size=(16, 16, 16)) * 0.1).astype(np.float32),
            name=f"tomo{i}")
        path = build_volume(grid, folder / f"tomo{i}")
        viewer.open_volume(path)
        # The volume just opened is a real object entry, and active: that is
        # how the test takes its id (the name is the file's double stem).
        views.append(viewer.objects[viewer.get_active_object_id()].state.volume)
    return application, viewer, VolumeViewModel(viewer), views


def test_gestures_and_panel_agree_through_the_ambiguous_scenes(resolution):
    """Every activation the class of bugs lived in: one answer, both sites."""
    _application, viewer, model, views = resolution
    v1, v2 = views
    map_id = _id_by_name(viewer, "map")
    objects_after_open = list(viewer.objects)
    vol1_id, vol2_id = objects_after_open[1], objects_after_open[2]

    # The newest volume open, active: both sites answer it -- the same object.
    viewer.set_active_object(vol2_id)
    assert model._grid() is v2
    assert viewer._volview_for(None) is v2

    # The map active: the gestures still mean the newest volume (a map is
    # not one), while the panel -- densities include maps -- shows the map.
    viewer.set_active_object(map_id)
    assert viewer._volview_for(None) is v2
    assert model._grid() is not v2

    # The older volume active: both move to it, newest loses to active.
    viewer.set_active_object(vol1_id)
    assert viewer._volview_for(None) is v1
    assert _assert_agree(viewer, model) is v1

    # An object created after the volumes (a wizard's annotation entry)
    # carries no density: it must not steal the reference from either site.
    annotation = viewer.create_object(name="annotations")
    viewer.set_active_object(annotation.object_id)
    assert viewer._volview_for(None) is v2
    assert _assert_agree(viewer, model) is v2

    # Close the newest volume: both fall back together, to the older one.
    viewer.close_volume(v2)
    assert viewer._volview_for(None) is v1
    assert _assert_agree(viewer, model) is v1
    assert model._object_id == vol1_id
