"""Notebook snapshots preserve files, command order and the existing web host."""
from __future__ import annotations

import os
import base64
import io
import json
import pathlib
import subprocess
import sys
import zipfile
from html.parser import HTMLParser

import pytest

from chimol import NotebookViewer


class FrameParser(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "iframe":
            self.frame = dict(attrs)


def unpack(document):
    payload = document.split('<script id="emtk-config" type="application/json">', 1)[1]
    config = json.loads(payload.split("</script>", 1)[0])
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(config["archive"].split(",", 1)[1])))
    startup = json.loads(archive.read("chimol/hosts/notebook/startup.json"))
    return config, archive, startup["actions"]


@pytest.fixture
def small_bundle(tmp_path, monkeypatch):
    # Use the real emtk packer/HTML/loader, with a small app package for unit
    # tests. The opt-in browser test below bundles and executes the full app.
    from emtk.web.serve import Bundle

    from chimol.hosts.web import serve

    package = tmp_path / "chimol"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    demos = package / "data" / "demos"
    demos.mkdir(parents=True)
    (demos / "sample.txt").write_text("demo material", encoding="utf-8")
    tours = package / "plugins" / "demos" / "tours"
    tours.mkdir(parents=True)
    (tours / "sample.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(serve, "bundle", lambda: Bundle(
        app="chimol.hosts.web.page:make_app", packages=[package],
        pyodide_packages=["numpy", "Pillow"],
    ))


def test_portable_files_and_ordered_commands(small_bundle, tmp_path):
    # Windows has no double quote in a file name.
    source = tmp_path / ("a space, 'quoted'.pdb" if os.name == "nt" else 'a space, "quoted".pdb')
    source.write_bytes(b"ATOM\x00\xff\n")
    viewer = NotebookViewer(source, commands="as cartoon\ncolor red")
    source.unlink()  # kernel files are no longer needed
    viewer.load(data=b"\x00\xff\xfe", format="mrc", name="density")
    viewer.fetch("1crn", name="protein").do("bg_color white")
    config, archive, actions = unpack(viewer.to_html())
    assert config["app"] == "chimol.hosts.notebook.page:make_app"
    assert config["pyodide_packages"] == ["numpy", "Pillow"]
    assert config["mount"] is False
    assert [a["kind"] for a in actions] == ["load", "command", "command", "load", "fetch", "command"]
    assert archive.read("chimol/hosts/notebook/" + actions[0]["path"]) == b"ATOM\x00\xff\n"
    assert archive.read("chimol/hosts/notebook/" + actions[3]["path"]) == b"\x00\xff\xfe"
    assert actions[4] == {"kind": "fetch", "code": "1crn", "name": "protein", "type": ""}


def test_html_survives_quotes_and_script_terminators(small_bundle):
    viewer = NotebookViewer(width=720, height=420).do('print("</script><script>alert(1)</script>")')
    parser = FrameParser()
    parser.feed(viewer._repr_html_())
    assert parser.frame["srcdoc"] == viewer.to_html()
    assert parser.frame["style"] == "width:720px;height:420px;border:0"
    _, _, actions = unpack(parser.frame["srcdoc"])
    assert actions[0]["line"] == 'print("</script><script>alert(1)</script>")'
    assert '<script src="boot.js">' not in viewer.to_html()
    assert "URL.createObjectURL" in viewer.to_html()
    assert "callPromising" in viewer.to_html()


def test_changed_snapshot_rebuilds_and_exports(small_bundle, tmp_path):
    viewer = NotebookViewer().load(data="ATOM\n", format="cif")
    first = viewer.to_html()
    assert viewer.to_html() is first
    viewer.do("color blue")
    assert viewer.to_html() != first
    destination = viewer.save_html(tmp_path / "viewer.html")
    assert destination.read_text(encoding="utf-8") == viewer.to_html()


@pytest.mark.parametrize("include_demos", [False, True])
def test_demo_material_is_opt_in(small_bundle, include_demos):
    _, archive, _ = unpack(NotebookViewer(include_demos=include_demos).to_html())
    assert ("chimol/data/demos/sample.txt" in archive.namelist()) is include_demos
    assert ("chimol/plugins/demos/tours/sample.json" in archive.namelist()) is include_demos


@pytest.mark.parametrize(("minimal", "command_line", "expected_prompt"), [
    (False, None, True), (True, None, False), (True, True, True), (False, False, False),
])
def test_minimal_options_are_serialized(small_bundle, minimal, command_line, expected_prompt):
    viewer = NotebookViewer(minimal=minimal, command_line=command_line)
    config, archive, _ = unpack(viewer.to_html())
    startup = json.loads(archive.read("chimol/hosts/notebook/startup.json"))
    assert startup["minimal"] is minimal
    assert startup["command_line"] is expected_prompt
    assert config["minimal"] is minimal
    assert ("body.chimol-ready #bar" in viewer.to_html()) is minimal


@pytest.mark.parametrize("option", ["minimal", "command_line", "include_demos", "shared_runtime"])
def test_viewer_options_require_booleans(option):
    with pytest.raises(TypeError):
        NotebookViewer(**{option: "false"})


def test_changed_options_rebuild_the_cached_snapshot(small_bundle):
    viewer = NotebookViewer()
    full = viewer.to_html()
    viewer.minimal = True
    minimal = viewer.to_html()
    assert full != minimal
    _, archive, _ = unpack(minimal)
    assert json.loads(archive.read("chimol/hosts/notebook/startup.json"))["command_line"] is False
    viewer.command_line = True
    _, archive, _ = unpack(viewer.to_html())
    assert json.loads(archive.read("chimol/hosts/notebook/startup.json"))["command_line"] is True
    viewer.include_demos = True
    _, archive, _ = unpack(viewer.to_html())
    assert "chimol/data/demos/sample.txt" in archive.namelist()


def test_runtime_key_ignores_inputs_and_ui_but_tracks_source_changes(small_bundle, tmp_path):
    first = NotebookViewer().load(data="ATOM 1", name="first")
    second = NotebookViewer(minimal=True, include_demos=True).load(data="ATOM 2", name="second")
    first_key = unpack(first.to_html())[0]["runtime_key"]
    assert unpack(second.to_html())[0]["runtime_key"] == first_key
    (tmp_path / "chimol" / "__init__.py").write_text("CHANGED = True\n", encoding="utf-8")
    assert unpack(NotebookViewer().to_html())[0]["runtime_key"] != first_key


def test_independent_runtime_option(small_bundle):
    viewer = NotebookViewer(shared_runtime=False)
    assert unpack(viewer.to_html())[0]["shared_runtime"] is False
    viewer.shared_runtime = True
    assert unpack(viewer.to_html())[0]["shared_runtime"] is True


@pytest.mark.parametrize("kwargs", [
    {"width": 0}, {"width": True}, {"width": '100%;color:red'}, {"width": "0%"},
    {"height": -1}, {"height": True}, {"height": "600"},
    {"pyodide_url": "javascript:alert(1)"},
])
def test_invalid_dimensions_and_urls(kwargs):
    with pytest.raises(ValueError):
        NotebookViewer(**kwargs)


def test_invalid_inputs():
    viewer = NotebookViewer()
    for kwargs in [{}, {"path": "a.pdb", "data": "x"}, {"data": "x", "format": "../pdb"}]:
        with pytest.raises(ValueError):
            viewer.load(**kwargs)
    with pytest.raises(TypeError):
        viewer.load(data=123)
    with pytest.raises(TypeError):
        viewer.do(["as cartoon"])
    with pytest.raises(ValueError):
        viewer.fetch("")
    with pytest.raises(FileNotFoundError):
        viewer.load("/nonexistent/chimol-input.pdb")


def test_notebook_import_needs_no_kernel_or_toolkit():
    probe = '''
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'IPython', 'ipywidgets', 'rendercanvas', 'glfw', 'wgpu', 'numpy'}:
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
from chimol import NotebookViewer
assert NotebookViewer().do('as cartoon').height == 600
'''
    subprocess.run([sys.executable, "-c", probe], check=True, capture_output=True)


def test_explicit_display_does_not_emit_a_second_implicit_output(monkeypatch):
    ipython_display = pytest.importorskip("IPython.display")
    shown = []
    monkeypatch.setattr(ipython_display, "display", shown.append)
    viewer = NotebookViewer()
    assert viewer.display() is None
    assert shown == [viewer]


def test_startup_replays_through_the_existing_command_api(tmp_path, monkeypatch):
    from chimol.commands import Cmd
    from chimol.core.viewer import Viewer
    from chimol.hosts.notebook import page
    from chimol.hosts.web.page import BrowserHost
    from chimol.viewport.headless import SceneSink

    source = tmp_path / "molecule.pdb"
    source.write_bytes(pathlib.Path("chimol/data/demos/148l.pdb").read_bytes())
    (tmp_path / "startup.json").write_text(json.dumps([
        {"kind": "load", "path": source.name, "name": "notebook_protein"},
        {"kind": "command", "line": "as spheres; bg_color white"},
    ]), encoding="utf-8")
    monkeypatch.setattr(page, "__file__", str(tmp_path / "page.py"))
    surface = page.NotebookPage()
    surface.view = Viewer(renderer_factory=SceneSink)
    surface.cmd = Cmd(BrowserHost(surface.view))
    surface.startup()
    assert not any(entry.name == "notebook_protein" for entry in surface.view.objects.values())
    surface.initialize()
    assert any(entry.name == "notebook_protein" for entry in surface.view.objects.values())


@pytest.mark.parametrize("command_line", [False, True])
def test_minimal_chrome_stays_hidden_after_another_load(tmp_path, monkeypatch, command_line):
    import copy

    from chimol.commands import Cmd
    from chimol.core.settings.config import _DISPLAY_CONFIG
    from chimol.core.viewer import Viewer
    from chimol.hosts.notebook import page
    from chimol.hosts.web.page import BrowserHost
    from chimol.viewport.headless import SceneSink

    monkeypatch.setitem(_DISPLAY_CONFIG, "layout", copy.deepcopy(_DISPLAY_CONFIG["layout"]))
    source = pathlib.Path("chimol/data/demos/148l.pdb").resolve()
    (tmp_path / "startup.json").write_text(json.dumps({
        "minimal": True, "command_line": command_line, "include_demos": False,
        "actions": [{"kind": "load", "path": str(source), "name": "first"}],
    }), encoding="utf-8")
    monkeypatch.setattr(page, "__file__", str(tmp_path / "page.py"))
    surface = page.NotebookPage()
    surface.view = Viewer(renderer_factory=SceneSink)
    surface.sink = surface.view.renderer
    surface.sink.resize_viewport(800, 600)
    surface.gui = surface.view.gui
    surface.host = BrowserHost(surface.view)
    surface.cmd = Cmd(surface.host)
    surface.startup()
    surface.initialize()

    def assert_chrome():
        quads = surface.sink._chrome_quads()
        assert (quads is not None and quads.size > 0) is command_line
        assert surface.sink.scene_width() == 800
        assert surface.sink.scene_height() == 600
        assert not surface.view.info_visible
        assert not surface.gui.open_context_menu(100, 100)
        assert not surface.gui.has_menu()
        for x, y in [(10, 10), (790, 100), (790, 400)]:
            assert not surface.gui.hit_test(x, y).kind

    assert_chrome()
    surface.cmd.load(str(source), object="second")
    assert_chrome()
