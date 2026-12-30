"""A page offers the demos whose data it has. The desktop, which downloads the rest, offers all.

In a page thirteen of the twenty-seven demos ended in "not found": their models are downloaded, and
a page may not read them from another address.
"""
from __future__ import annotations

import types

import pytest
from chimol.plugins.demos import catalog
from chimol.ui.menus import bar

PETWORLD = {"flagellarmotor", "postsynmushroom", "postsynstubby", "presynapse", "sarscov2", "hiv",
            "synvesicle", "t7phage", "t7phageentry", "syngap", "gigastream"}


@pytest.fixture
def page(monkeypatch, tmp_path):
    """The catalogue as a page sees it: the packed files and nothing downloaded."""
    monkeypatch.setattr(catalog, "sys", types.SimpleNamespace(platform="emscripten"))
    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(tmp_path))
    monkeypatch.setattr(catalog, "_INJECTED_DIRS", [])


def _rows(entries):
    for entry in entries:
        yield entry
        yield from _rows(entry.children or ())


def test_the_desktop_offers_every_demo():
    assert catalog.available_demos() == catalog.DEMOS
    assert not [e for e in _rows(bar._demo_menu()) if e.label == catalog.LEFT_OUT_NOTE]


def test_a_page_leaves_out_what_it_would_have_to_download(page):
    offered = {key for key, _title, _note in catalog.available_demos()}
    left_out = {key for key, _title, _note in catalog.DEMOS} - offered
    assert left_out >= PETWORLD and catalog.missing_data("hiv") == "hiv_1.cif.gz"
    # a file that is computed on a desktop and packed as a frozen copy counts as there
    assert {"cartoon", "measure", "labelling", "npc_yeast_integrative", "biofilm", "npc_shareloc"} <= offered
    for key in left_out:
        assert catalog.missing_data(key), key


def test_a_volume_is_data_too(page, monkeypatch):
    """The tomogram is opened with `volume`, not with `load`."""
    monkeypatch.setattr(catalog, "_data_dirs", lambda: [])
    assert catalog.missing_data("cryoet") == "cryoet.tomo.pto"


def test_a_file_that_is_packed_makes_its_demo_available(page, tmp_path):
    folder = tmp_path / "packed"
    folder.mkdir()
    catalog.set_data_dirs(folder)
    (folder / "hiv_1.cif.gz").write_bytes(b"x")
    assert "hiv" in {key for key, _title, _note in catalog.available_demos()}


def test_a_page_shows_the_packed_pore_maps_even_with_imp_bff(page, monkeypatch):
    """ChiSurf's page has IMP.bff: it began to download and compute, and did not answer any more."""
    from chimol.plugins.smlm import average, frozen, material

    monkeypatch.setattr(material, "sys", types.SimpleNamespace(platform="emscripten"))
    monkeypatch.setattr(average, "require_smlm_backend", lambda: None)
    monkeypatch.setattr(material, "_source", lambda *a: pytest.fail("a page does not download"))
    for name in frozen.MEMBERS:
        assert catalog.pathlib.Path(catalog.resolve_structure(name)).stat().st_size > 1000


def test_a_desktop_without_h5py_shows_the_packed_nup62_map(monkeypatch, tmp_path):
    """ChiSurf's installers have no h5py: the demo loaded its other maps and then ended in an error."""
    import sys

    from chimol.plugins.smlm import average

    monkeypatch.setenv("CHIMOL_DEMO_CACHE", str(tmp_path))
    monkeypatch.setattr(average, "require_smlm_backend", lambda: None)
    monkeypatch.setitem(sys.modules, "h5py", None)
    path = catalog.pathlib.Path(catalog.resolve_structure("npc_nup62_average.mrc"))
    assert path.stat().st_size > 1000


def test_the_menu_of_a_page_ends_with_where_the_others_are(page):
    rows = list(_rows(bar._demo_menu()))
    commands = {row.command for row in rows}
    assert "demo cartoon" in commands and "demo hiv" not in commands
    (note,) = [row for row in rows if row.label == catalog.LEFT_OUT_NOTE]
    assert note.command is None and not note.children, "shown grey"


def test_the_command_lists_and_refuses_the_same_way(page, tmp_path, monkeypatch):
    from chimol.hosts.native.app import ChimolApp

    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path / "settings"))
    try:
        app = ChimolApp(size=(320, 240), backend="offscreen")
    except RuntimeError as exc:  # no WebGPU adapter on this machine
        pytest.skip(str(exc))
    said, wrong, ran = [], [], []
    app.cmd.set_message_callback(said.append)
    app.cmd.set_error_callback(wrong.append)
    monkeypatch.setattr(app.cmd.window, "run_demo", ran.append)
    try:
        app.cmd.do("demo")
        listed = [name for name, _note in app.renderer._internal_gui._info_items]
        assert "cartoon" in listed and "hiv" not in listed
        assert said[-1] == catalog.LEFT_OUT_NOTE
        app.cmd.do("demo hiv")
        assert ran == [] and "desktop program" in wrong[0]
        app.cmd.do("demo cartoon")
        assert ran == ["cartoon"]
    finally:
        app.close()
