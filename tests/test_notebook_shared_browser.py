"""Shared startup, independent viewers and disposal in the real browser."""
from __future__ import annotations

import functools
import http.server
import os
import pathlib
import threading
import time

import pytest

from chimol import NotebookViewer

pytestmark = pytest.mark.skipif(os.environ.get("CHIMOL_TEST_BROWSER") != "1",
                                reason="set CHIMOL_TEST_BROWSER=1 for Pyodide/WebGPU integration")


def wait_ready(frame):
    frame.wait_for_function("() => globalThis.chimolNotebookReady || globalThis.emtkError", timeout=300_000)
    assert frame.evaluate("() => globalThis.chimolNotebookReady"), frame.evaluate("() => globalThis.emtkError")


def test_one_runtime_survives_the_first_output_and_keeps_viewers_independent(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    protein = pathlib.Path("chimol/data/demos/148l.pdb")
    first = NotebookViewer(minimal=True, width=800, height=500).load(protein, name="first")
    first.do("as cartoon; set_color local_color, 1, 0, 0")
    second = NotebookViewer(width=800, height=500).load(protein, name="second")
    second.do("as cartoon; bg_color black; set_color local_color, 0, 1, 0")
    third = NotebookViewer(minimal=True, width=800, height=500).load(protein, name="third")
    markup = '<!doctype html><meta charset="utf-8">' + first._repr_html_() + second._repr_html_()
    (tmp_path / "index.html").write_text(markup, encoding="utf-8")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(tmp_path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors = []
    try:
        with playwright.sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=[
                "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU",
                "--enable-gpu", "--ignore-gpu-blocklist",
            ])
            try:
                parent = browser.new_page(viewport={"width": 1000, "height": 1200})
                parent.on("pageerror", lambda error: errors.append(str(error)))
                began = time.perf_counter()
                parent.goto(f"http://127.0.0.1:{server.server_port}/", wait_until="domcontentloaded")
                a, b = parent.frames[1:]
                wait_ready(a)
                wait_ready(b)
                initial = time.perf_counter() - began
                assert parent.evaluate("() => __chimolNotebookRuntimes.size") == 1
                assert parent.evaluate("() => [...__chimolNotebookRuntimes.values()][0].starts") == 1
                assert parent.evaluate("""() => {
                    const frames = document.querySelectorAll('iframe');
                    return frames[0].contentWindow.emtkPyodide === frames[1].contentWindow.emtkPyodide;
                }""")
                assert not a.evaluate("() => emtkApp.gui.visible")
                assert b.evaluate("() => emtkApp.gui.visible")
                assert a.evaluate("() => emtkApp.sink.get_background_color().get(0)") == 1
                assert b.evaluate("() => emtkApp.sink.get_background_color().get(0)") == 0
                assert a.evaluate("() => emtkApp.cmd._user_colors.get('local_color').get(0)") == 1
                assert b.evaluate("() => emtkApp.cmd._user_colors.get('local_color').get(0)") == 0
                assert a.evaluate("() => emtkPage.DROP_DIR") != b.evaluate("() => emtkPage.DROP_DIR")
                camera_a = a.evaluate("() => Array.from(emtkApp.cmd.get_view())")
                camera_b = b.evaluate("() => Array.from(emtkApp.cmd.get_view())")

                # Suspend one Python stack while delivering real events to the
                # other. The shared gate must hold *all* Python entrypoints.
                parent.evaluate("() => { globalThis.chimolTestPause = () => new Promise(r => setTimeout(r, 250)); }")
                a.evaluate("""() => {
                    globalThis.pendingWork = emtkInvoke(async () => {
                        const command = emtkApp.cmd.do;
                        for (const line of ['python', 'import js',
                            'from pyodide.ffi import run_sync', 'run_sync(js.chimolTestPause())', 'python end']) {
                            await command.callPromising(line);
                        }
                        await command.callPromising('ray /tmp/shared-runtime.png, 80, 60');
                    });
                }""")
                parent.wait_for_function("() => [...__chimolNotebookRuntimes.values()][0].busy()")
                b.locator("#view").click(position={"x": 40, "y": 250})
                parent.keyboard.press("Enter")
                parent.keyboard.type("bg_color white", delay=5)
                parent.keyboard.press("Enter")
                a.evaluate("() => pendingWork")
                parent.wait_for_timeout(300)
                assert b.evaluate("() => emtkApp.sink.get_background_color().get(0)") == 1
                assert not a.evaluate("() => emtkApp.gui.visible")
                assert a.evaluate("() => emtkApp.sink.get_background_color().get(0)") == 1
                assert a.evaluate("() => emtkPyodide.FS.readFile('/tmp/shared-runtime.png').length") > 100
                box = b.locator("#view").bounding_box()
                parent.mouse.move(box["x"] + 350, box["y"] + 250)
                parent.mouse.down()
                parent.mouse.move(box["x"] + 410, box["y"] + 290, steps=5)
                parent.mouse.up()
                parent.wait_for_timeout(150)
                assert b.evaluate("() => Array.from(emtkApp.cmd.get_view())") != camera_b
                assert a.evaluate("() => Array.from(emtkApp.cmd.get_view())") == camera_a
                a.locator("#view").screenshot(path=str(tmp_path / "minimal.png"))
                b.locator("#view").screenshot(path=str(tmp_path / "full.png"))

                # Dispose a mounted directory without deleting its contents.
                a.evaluate("""async () => {
                    const storage = await navigator.storage.getDirectory();
                    const directory = await storage.getDirectoryHandle('chimol-test', {create: true});
                    const file = await directory.getFileHandle('keep.txt', {create: true});
                    const writer = await file.createWritable();
                    await writer.write('keep'); await writer.close();
                    await emtkMountDirectory(directory);
                    emtkPyodide.FS.writeFile(`${emtkPage.MOUNT_DIR}/keep.txt`, 'updated');
                }""")

                parent.locator("iframe").nth(0).evaluate("element => element.remove()")
                parent.wait_for_function("() => [...__chimolNotebookRuntimes.values()][0].clients.size === 1")
                assert parent.evaluate("""async () => {
                    const storage = await navigator.storage.getDirectory();
                    const directory = await storage.getDirectoryHandle('chimol-test');
                    const handle = await directory.getFileHandle('keep.txt');
                    return (await handle.getFile()).text();
                }""") == "updated"
                began = time.perf_counter()
                parent.evaluate("""html => {
                    const container = document.createElement('div');
                    container.innerHTML = html;
                    document.body.appendChild(container);
                }""", third._repr_html_())
                c = parent.frames[-1]
                wait_ready(c)
                reused = time.perf_counter() - began
                print(f"two concurrent viewers: {initial:.2f}s; subsequent viewer: {reused:.2f}s")
                assert parent.evaluate("() => [...__chimolNotebookRuntimes.values()][0].starts") == 1
                assert parent.evaluate("() => [...__chimolNotebookRuntimes.values()][0].clients.size") == 2
                assert c.evaluate("() => emtkApp.view.objects.get('obj2').name") == "third"
                assert b.evaluate("() => emtkApp.view.objects.get('obj2').name") == "second"
                await_command = "async () => { await emtkInvoke(() => emtkApp.cmd.do.callPromising('bg_color black')); emtkRedraw(); }"
                b.evaluate(await_command)
                assert b.evaluate("() => emtkApp.sink.get_background_color().get(0)") == 0
                assert c.evaluate("() => emtkApp.sink.get_background_color().get(0)") == 1

                # A failed factory is local to its output and releases its
                # imported modules, extracted files and parent client record.
                broken = third._repr_html_().replace("chimol.hosts.notebook.page:make_app",
                                                     "chimol.hosts.notebook.missing:make_app")
                parent.evaluate("""html => {
                    const container = document.createElement('div');
                    container.innerHTML = html; document.body.appendChild(container);
                }""", broken)
                failed = parent.frames[-1]
                failed.wait_for_function("() => globalThis.emtkError", timeout=30_000)
                assert parent.evaluate("() => [...__chimolNotebookRuntimes.values()][0].clients.size") == 2
                assert parent.evaluate("() => [...__chimolNotebookRuntimes.values()][0].starts") == 1
                b.evaluate(await_command)
                assert not errors, errors
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
