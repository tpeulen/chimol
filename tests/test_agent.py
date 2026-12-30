"""chimol.agent: the session API, the CLI, the MCP server and the window bridge.

What an agent relies on, asserted end to end: a command's *value* reaches the
caller (not only its echo), an error makes ``ok`` false and the CLI exit 1, the
render is a real picture, MCP answers the handshake and returns an image, and a
call through the bridge runs on the scheduler it was given.
"""
from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PDB = ROOT / "chimol" / "data" / "demos" / "148l.pdb"


@pytest.fixture(scope="module")
def sink():
    """A session with no GPU: every command, no rendering."""
    from chimol.agent import Session

    s = Session(gpu=False)
    r = s.run(f"load {PDB}")
    assert r.ok, r.errors
    return s


@pytest.fixture(scope="module")
def gpu_session():
    pytest.importorskip("wgpu")
    pytest.importorskip("rendercanvas")
    from chimol.agent import Session

    s = Session(size=(320, 240))
    if not s.can_render:  # pragma: no cover - no adapter
        pytest.skip("no WebGPU adapter")
    assert s.run(f"load {PDB}; as cartoon; color ss; orient").ok
    return s


# -- the capture seam -----------------------------------------------------------

def test_capture_records_values_messages_and_errors(sink):
    with sink.cmd.capture() as heard:
        sink.cmd.do("count_atoms name CA; definitely_not_a_command")
    assert ("count_atoms", 165) in heard.values
    assert any("165" in m for m in heard.messages)
    assert len(heard.errors) == 1 and "definitely_not_a_command" in heard.errors[0]


def test_capture_still_feeds_the_prompt(sink):
    seen = []
    sink.cmd.set_message_callback(seen.append)
    try:
        with sink.cmd.capture():
            sink.cmd.do("count_atoms name CA")
    finally:
        sink.cmd.set_message_callback(None)
    assert any("165" in m for m in seen)


# -- Session ----------------------------------------------------------------------

def test_run_returns_structured_values(sink):
    r = sink.run("count_atoms name CA\nget_view")
    assert r.ok and r.errors == []
    assert r.values[0] == {"command": "count_atoms", "value": 165}
    assert r.values[1]["command"] == "get_view" and len(r.value) == 18
    json.dumps(r.to_dict())  # JSON-safe


def test_run_reports_errors_and_stops_when_asked(sink):
    r = sink.run("nope_one\ncount_atoms all", stop_on_error=True)
    assert not r.ok and r.values == []
    r = sink.run("nope_one\ncount_atoms all")
    assert not r.ok and r.value == 1363


def test_state_names_objects_and_selections(sink):
    assert sink.run("select hel, ss H").ok
    state = sink.state()
    json.dumps(state)
    (obj,) = [o for o in state["objects"] if o["name"] == "148l"]
    assert obj["atoms"] == 1363 and obj["visible"]
    assert state["selections"]["hel"]["atoms"] > 0
    assert len(state["view"]) == 18
    assert state["can_render"] is False


def test_catalog_and_describe(sink):
    rows = sink.commands()
    names = {r["name"] for r in rows}
    assert {"load", "fetch", "color", "png", "agent"} <= names
    assert all(r["summary"] for r in rows if r["name"] in ("load", "color"))
    d = sink.describe("png")
    assert d["parameters"][0]["name"] == "filename"
    assert any(p["name"] == "transparent" and p.get("keyword_only") for p in d["parameters"])
    assert sink.describe("no_such_command_at_all") is None


def test_jsonable_summarises_large_arrays():
    from chimol.agent.jsonable import MAX_ITEMS, jsonable

    small = jsonable(np.arange(5, dtype=np.float32))
    assert small == [0.0, 1.0, 2.0, 3.0, 4.0]
    big = jsonable(np.arange(MAX_ITEMS + 1.0))
    assert big["summary"] == "array" and big["shape"] == [MAX_ITEMS + 1] and big["max"] == MAX_ITEMS
    assert jsonable(float("nan")) == "nan"


def test_render_without_gpu_says_so(sink):
    with pytest.raises(RuntimeError, match="no GPU"):
        sink.render()


def test_render_is_a_picture(gpu_session, tmp_path):
    out = tmp_path / "v.png"
    image = gpu_session.render(out, 200, 150, supersample=1)
    assert image.shape == (150, 200, 3) and out.exists()
    # The molecule is there: a cartoon covers a real share of the frame, in colour.
    lit = (image.max(axis=-1) > 40).mean()
    assert 0.05 < lit < 0.95
    assert image.std(axis=(0, 1)).max() > 10


# -- protocol, MCP --------------------------------------------------------------

def test_protocol_errors_are_named(sink):
    from chimol.agent.protocol import ProtocolError, handle

    with pytest.raises(ProtocolError, match="unknown method"):
        handle(sink, "explode")
    with pytest.raises(ProtocolError, match="script"):
        handle(sink, "run", {})
    assert handle(sink, "ping")["pong"] is True


def _mcp_exchange(backend, messages):
    from chimol.agent.mcp import serve

    out = io.StringIO()
    serve(io.StringIO("".join(json.dumps(m) + "\n" for m in messages)), out, backend=backend)
    return [json.loads(line) for line in out.getvalue().splitlines()]


class _SessionBackend:
    def __init__(self, session):
        self.session = session

    def call(self, method, params):
        from chimol.agent.protocol import handle

        return handle(self.session, method, params)


def test_mcp_handshake_and_tools(sink):
    replies = _mcp_exchange(_SessionBackend(sink), [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "chimol_run", "arguments": {"script": "count_atoms name CA"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "chimol_run", "arguments": {"script": "nope_cmd"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "nonexistent/method"},
    ])
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5]  # the notification got no reply
    init = replies[0]["result"]
    assert init["protocolVersion"] == "2025-06-18" and "tools" in init["capabilities"]
    names = {t["name"] for t in replies[1]["result"]["tools"]}
    assert {"chimol_run", "chimol_render", "chimol_state", "chimol_commands",
            "chimol_describe", "chimol_status"} == names
    ran = replies[2]["result"]
    assert ran["isError"] is False
    assert json.loads(ran["content"][0]["text"])["values"][0]["value"] == 165
    assert replies[3]["result"]["isError"] is True
    assert replies[4]["error"]["code"] == -32601


def test_mcp_render_returns_an_image(gpu_session):
    replies = _mcp_exchange(_SessionBackend(gpu_session), [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "chimol_render",
                    "arguments": {"width": 120, "height": 90, "supersample": 1}}},
    ])
    content = replies[0]["result"]["content"]
    image = [c for c in content if c["type"] == "image"][0]
    assert image["mimeType"] == "image/png"
    assert base64.b64decode(image["data"])[:8] == b"\x89PNG\r\n\x1a\n"


# -- bridge -----------------------------------------------------------------------

def test_bridge_runs_calls_on_the_given_scheduler(sink, tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    from chimol.agent.bridge import BridgeClient, BridgeServer, discovery_path

    threads = []

    def schedule(fn):
        def on_gui():
            threads.append(threading.current_thread().name)
            fn()
        worker = threading.Thread(target=on_gui, name="fake-gui")
        worker.start()

    server = BridgeServer(sink, schedule).start()
    try:
        assert json.loads(discovery_path().read_text())["port"] == server.port
        client = BridgeClient.find()
        assert client is not None
        assert client.call("ping")["bridged"] is True
        result = client.call("run", {"script": "count_atoms name CA"})
        assert result["values"][0]["value"] == 165
        assert "fake-gui" in threads
        bad = BridgeClient(server.port, "wrong-token")
        with pytest.raises(Exception, match="bad token"):
            bad.call("ping")
        client.close()
        bad.close()
    finally:
        server.stop()
    assert not discovery_path().exists()
    assert BridgeClient.find() is None


def test_the_owner_of_a_window_is_asked_for_without_disturbing_it():
    """A running window is found on every system; ``os.kill(pid, 0)`` is Ctrl+C on Windows."""
    from chimol.agent.bridge import _pid_alive

    owner = subprocess.Popen(
        [sys.executable, "-c", "print('up', flush=True); input()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        assert owner.stdout.readline().strip() == b"up"
        assert _pid_alive(owner.pid)
        owner.communicate(b"\n", timeout=30)  # it still answers, and ends as it should
        assert owner.returncode == 0
    finally:
        owner.kill()
    assert not _pid_alive(owner.pid)
    assert not _pid_alive("no number")


def test_agent_command_toggles_the_bridge(sink, tmp_path, monkeypatch):
    monkeypatch.setenv("CHIMOL_SETTINGS_DIR", str(tmp_path))
    from chimol.agent.bridge import BridgeClient

    on = sink.run("agent on")
    assert on.ok and "listening" in on.value
    try:
        client = BridgeClient.find()
        assert client is not None and client.call("state")["objects"]
        client.close()
    finally:
        off = sink.run("agent off")
    assert off.ok and "stopped" in off.value


# -- the CLI ----------------------------------------------------------------------

def _chimol(*args, timeout=180):
    return subprocess.run([sys.executable, "-m", "chimol", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=timeout)


def test_cli_run_json_and_exit_codes():
    ok = _chimol("run", str(PDB), "-e", "count_atoms name CA", "--json", "--no-gpu")
    assert ok.returncode == 0, ok.stderr
    doc = json.loads(ok.stdout)
    assert doc["ok"] and doc["steps"][-1]["values"][0]["value"] == 165
    assert doc["state"]["objects"][0]["atoms"] == 1363
    bad = _chimol("run", str(PDB), "-e", "nope_cmd", "-e", "count_atoms", "--no-gpu")
    assert bad.returncode == 1 and "nope_cmd" in bad.stderr
    assert _chimol("run").returncode == 2


def test_cli_commands_and_describe():
    listed = _chimol("commands", "color", "--json")
    assert listed.returncode == 0
    assert "color" in {r["name"] for r in json.loads(listed.stdout)}
    described = _chimol("describe", "png")
    assert described.returncode == 0 and described.stdout.startswith("png ")
    assert _chimol("describe", "no_such_command_xyz").returncode == 1


def test_pymol_getters_return_values_and_keep_their_text(sink):
    seen = []
    sink.cmd.set_message_callback(seen.append)
    try:
        r = sink.run("get_names\nget_chains\nget_extent\nget_title 148l\nget_area resi 10")
    finally:
        sink.cmd.set_message_callback(None)
    assert r.ok, r.errors
    values = {v["command"]: v["value"] for v in r.values}
    assert "148l" in values["get_names"]
    assert values["get_chains"] == ["E", "S"]
    low, high = values["get_extent"]
    assert len(low) == 3 and all(a < b for a, b in zip(low, high))
    assert values["get_title"].endswith("148l.pdb")
    assert values["get_area"] > 0
    # The prompt's text is what it always was.
    assert "[E, S]" in seen and any(m.startswith("[[") for m in seen)
    assert any(m.startswith("get_area: ") and "A^2" in m for m in seen)


# -- writing files ------------------------------------------------------------------

def test_run_reports_the_files_it_wrote(sink, tmp_path):
    r = sink.run(f"save {tmp_path}/m.pdb\nsave {tmp_path}/m.cif, ss H\nsave {tmp_path}/m.xyz")
    assert r.ok, r.errors
    names = sorted(Path(f).name for f in r.files)
    assert names == ["m.cif", "m.pdb", "m.xyz"]
    assert all(Path(f).is_absolute() for f in r.files)


def test_paths_of_windows_are_paths():
    from chimol.agent.session import _PATH

    assert _PATH.findall(r"saved C:\Users\me\m.pdb and D:/out/n.cif") == [
        r"C:\Users\me\m.pdb", "D:/out/n.cif"]


def test_unwritable_molecular_formats_are_refused_not_mislabelled(sink, tmp_path):
    for ext in ("sdf", "mol2", "gro"):
        r = sink.run(f"save {tmp_path}/m.{ext}")
        assert not r.ok and "no ." + ext + " writer" in r.errors[0]
        assert not (tmp_path / f"m.{ext}").exists()


def test_xyz_round_trip(tmp_path):
    from chimol.agent import Session

    s = Session(gpu=False)
    assert s.run(f"load {PDB}; save {tmp_path}/a.xyz, resi 1-20").ok
    lines = (tmp_path / "a.xyz").read_text().splitlines()
    assert int(lines[0]) == len(lines) - 2 > 100
    r = s.run(f"delete all\nload {tmp_path}/a.xyz, back\ncount_atoms back")
    assert r.ok, r.errors
    assert r.value == int(lines[0])


def test_mesh_exports_obj_and_ply(sink, tmp_path):
    assert sink.run("as cartoon").ok
    r = sink.run(f"save {tmp_path}/m.obj\nsave {tmp_path}/m.ply")
    assert r.ok, r.errors
    obj = (tmp_path / "m.obj").read_text().splitlines()
    verts = [l for l in obj if l.startswith("v ")]
    faces = [l for l in obj if l.startswith("f ")]
    assert verts and faces and len(verts[0].split()) == 7  # x y z r g b
    blob = (tmp_path / "m.ply").read_bytes()
    head, body = blob.split(b"end_header\n", 1)
    nv = int(head.split(b"element vertex ")[1].split(b"\n")[0])
    nf = int(head.split(b"element face ")[1].split(b"\n")[0])
    assert (nv, nf) == (len(verts), len(faces))
    assert len(body) == nv * 15 + nf * 13
    sink.run("as cartoon")


def test_session_save_keeps_plugin_representations(tmp_path):
    from chimol.agent import Session

    s = Session(gpu=False)
    assert s.run(f"load {PDB}; as cartoon").ok
    saved = s.run(f"session_save {tmp_path}/s.cms")
    assert saved.ok and not any("not saved" in m for m in saved.messages), saved.messages
    back = Session(gpu=False)
    assert back.run(f"session_load {tmp_path}/s.cms").ok
    from chimol.core.services.representations import RepState

    (entry,) = back.viewer.objects.values()
    reps = entry.state.reps
    assert reps and all(isinstance(v, RepState) for v in reps.values())


def test_python_output_reaches_the_result(sink):
    r = sink.run("iterate name CA and resi 1-3, print(resn, resi)")
    assert r.ok and ["MET 1", "ASN 2", "ILE 3"] == [m for m in r.messages if m[:3].isupper() and m[3] == " "]


def test_set_color_accepts_list_and_tuple(sink):
    r = sink.run("set_color m1, [0.2, 0.4, 0.9]\nset_color m2, (51, 102, 230)\ncolor m1, chain E")
    assert r.ok, r.errors


def test_partial_colour_override_draws_no_nan(tmp_path):
    """`show sticks` then colouring a subset left the rest's colours NaN, and
    the whole scene failed to upload (the view froze)."""
    from chimol.agent import Session

    s = Session(gpu=False)
    assert s.run(f"load {PDB}; show sticks; color red, chain E; util.cbc").ok
    for obj in s.viewer.get_current_scene().objects:
        colors = getattr(obj.geometry, "colors", None)
        if colors is not None:
            assert np.isfinite(np.asarray(colors)).all(), obj.id


def test_ray_render(gpu_session, tmp_path):
    image = gpu_session.render(tmp_path / "r.png", 160, 120, ray=True)
    assert image.shape[:2] == (120, 160) and (tmp_path / "r.png").exists()
    assert (image[..., :3].max(axis=-1) > 30).mean() > 0.03


def test_skill_is_served_and_installable(tmp_path):
    from chimol.agent.mcp import respond

    text = respond(None, {"jsonrpc": "2.0", "id": 1, "method": "resources/read",
                          "params": {"uri": "chimol://skill"}})["result"]["contents"][0]["text"]
    assert text.startswith("---\nname: chimol\n")
    prompt = respond(None, {"jsonrpc": "2.0", "id": 2, "method": "prompts/get",
                            "params": {"name": "chimol"}})["result"]
    assert prompt["messages"][0]["content"]["text"] == text
    done = _chimol("skill", "--install", str(tmp_path))
    assert done.returncode == 0
    assert (tmp_path / "chimol" / "SKILL.md").read_text() == text


def _fresh_gpu(size=(240, 180)):
    pytest.importorskip("wgpu")
    pytest.importorskip("rendercanvas")
    from chimol.agent import Session

    s = Session(size=size)
    if not s.can_render:  # pragma: no cover
        pytest.skip("no WebGPU adapter")
    return s


def _changed(a, b):
    return int((np.abs(a.astype(int) - b.astype(int)).max(axis=-1) > 40).sum())


def test_selection_markers_stay_out_of_exports():
    s = _fresh_gpu()
    assert s.run(f"load {PDB}; as cartoon; select site, byres (resi 26 around 6); zoom site").ok
    marked = s.render(None, 240, 180, supersample=1)
    assert s.run("deselect").ok
    assert _changed(marked, s.render(None, 240, 180, supersample=1)) == 0


def test_set_view_reproduces_the_frame():
    """The view tuple has no radius; the depth cue is fitted around one. A
    view restored into a viewer framed on something else fogged differently."""
    a = _fresh_gpu()
    assert a.run(f"load {PDB}; as cartoon; zoom resi 26, 3").ok
    view = a.run("get_view").value
    b = _fresh_gpu()
    assert b.run(f"load {PDB}; as cartoon").ok
    assert b.run("set_view (" + ", ".join(map(str, view)) + ")").ok
    assert _changed(a.render(None, 240, 180, supersample=1),
                    b.render(None, 240, 180, supersample=1)) == 0


def test_session_reload_is_the_same_picture_and_selections(tmp_path):
    a = _fresh_gpu()
    assert a.run(f"load {PDB}; as cartoon; color ss; bg_color white; "
                 "select site, byres (resi 26 around 6); show sticks, site; zoom site, 3").ok
    before = a.render(None, 240, 180, supersample=1)
    assert a.run(f"session_save {tmp_path}/s.cms").ok
    b = _fresh_gpu()
    loaded = b.run(f"session_load {tmp_path}/s.cms")
    assert loaded.ok, loaded.errors
    assert b.run("count_atoms site").value == a.run("count_atoms site").value == 179
    assert _changed(before, b.render(None, 240, 180, supersample=1)) == 0


def test_measurements_and_listings_return_what_they_say():
    """A query that only printed its answer left a script with ``None``."""
    from chimol.agent import Session

    session = Session(gpu=False)
    assert session.run(f"load {PDB}").ok
    pair = "resi 1 and name CA, resi 2 and name CA"
    said = session.run(f"distance d1, {pair}")
    assert said.value == pytest.approx(3.724, abs=1e-3)
    assert len(said.messages) == 1, "the prompt repeats the answer"
    assert session.run(f"angle a1, {pair}, resi 3 and name CA").value == pytest.approx(
        float(session.run(f"angle a1, {pair}, resi 3 and name CA").messages[0].split()[-1]), abs=1e-3)
    many = session.run("distance d2, resi 1-3 and name CA, resi 4-6 and name CA, 20").value
    assert 3.0 < many < 20.0
    assert [m["name"] for m in session.run("measurement").value] == ["a1", "d1", "d2"]
    assert session.run("objects").value[0]["visible"] is True
    assert session.run("scene").value == []
    centre = session.run("measure_center").value
    weight = session.run("measure_weight").value
    inertia = session.run("measure_inertia").value
    assert len(centre) == 3 and inertia["mass"] == pytest.approx(weight)
    assert np.allclose(np.asarray(inertia["axes"]) @ np.transpose(inertia["axes"]), np.eye(3))


def test_the_command_line_draws(tmp_path, capsys):
    """``chimol cli`` ran on a stand-in viewer, where ``png`` wrote nothing."""
    pytest.importorskip("wgpu")
    pytest.importorskip("rendercanvas")
    from chimol.cli import _make_cmd

    cmd = _make_cmd()
    cmd.do(f"load {PDB}")
    cmd.do(f"png {tmp_path / 'a.png'}, 120, 90")
    assert (tmp_path / "a.png").stat().st_size > 1000


def test_a_python_expression_at_the_prompt_has_a_value(sink):
    """``x + 1`` ran and showed nothing, and a script got no value."""
    assert sink.run("/x = 41").values == []
    result = sink.run("x + 1")
    assert result.values == [{"command": "python", "value": 42}]
    assert result.messages == ["42"]
    counted = sink.run("/cmd.count_atoms('name CA')")
    assert counted.values[-1]["value"] == 165
    assert len(counted.messages) == 1, "the command says its answer, Python does not repeat it"


def test_a_window_that_draws_the_viewer_lends_its_thread():
    """Drawn offscreen inside another window the loop never runs: calls waited for nothing."""
    from types import SimpleNamespace

    from chimol.agent.bridge import schedule_for

    stub = SimpleNamespace(call_soon_threadsafe=lambda fn: None)
    offscreen = SimpleNamespace(_loop=stub, _backend_name="offscreen")
    assert schedule_for(SimpleNamespace(renderer=offscreen)) is None
    calls = []
    hosted = SimpleNamespace(renderer=offscreen, window_scheduler=calls.append)
    schedule_for(hosted)("work")
    assert calls == ["work"]
    window = SimpleNamespace(_loop=SimpleNamespace(call_soon_threadsafe=lambda fn: fn()), _backend_name="glfw")
    schedule_for(SimpleNamespace(renderer=window))(lambda: calls.append("glfw"))
    assert calls[-1] == "glfw"
