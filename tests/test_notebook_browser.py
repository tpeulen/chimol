"""Opt-in real notebook iframe rendering: CHIMOL_TEST_BROWSER=1 pytest this file.

Uses the full bundle and real DOM events, not the desktop window or a stand-in GPU.
"""
from __future__ import annotations

import functools
import http.server
import os
import pathlib
import threading

import pytest

from chimol import NotebookViewer

pytestmark = pytest.mark.skipif(os.environ.get("CHIMOL_TEST_BROWSER") != "1",
                                reason="set CHIMOL_TEST_BROWSER=1 for Pyodide/WebGPU integration")


@pytest.mark.parametrize(("minimal", "command_line", "background"), [
    (False, None, "white"), (True, None, "white"), (True, True, "white"),
    (True, None, "black"),
])
def test_notebook_iframe_draws_and_accepts_commands(tmp_path, minimal, command_line, background):
    playwright = pytest.importorskip("playwright.sync_api")
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    explicit_background = "bg_color black\n" if background == "black" else ""
    viewer = NotebookViewer(pathlib.Path("chimol/data/demos/148l.pdb"),
                            commands=f"as cartoon\n{explicit_background}ray /tmp/notebook-startup.png, 80, 60",
                            width=960, height=650, minimal=minimal, command_line=command_line)
    # Loading under srcdoc in a secure parent exercises notebook embedding,
    # unlike navigating directly to the exported document.
    (tmp_path / "index.html").write_text('<!doctype html><meta charset="utf-8">' + viewer._repr_html_(),
                                       encoding="utf-8")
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
                parent = browser.new_page(viewport={"width": 1000, "height": 720})
                parent.on("pageerror", lambda error: errors.append(str(error)))
                parent.goto(f"http://127.0.0.1:{server.server_port}/", wait_until="domcontentloaded")
                frame = parent.frames[1]
                frame.wait_for_function("() => globalThis.chimolNotebookReady || globalThis.emtkError",
                                        timeout=300_000)
                assert frame.evaluate("() => globalThis.chimolNotebookReady"), frame.evaluate(
                    "() => globalThis.emtkError")
                assert frame.evaluate("() => Array.from(emtkPyodide.FS.readFile('/tmp/notebook-startup.png').slice(0, 8))") == [
                    137, 80, 78, 71, 13, 10, 26, 10,
                ]
                before = tmp_path / "before.png"
                frame.locator("#view").screenshot(path=str(before))
                pixels = np.asarray(Image.open(before).convert("RGB")).astype(float)
                scene = pixels[80:500, :600]
                assert ((scene.max(axis=2) - scene.min(axis=2)) > 60).mean() > 0.005
                corner_mean = pixels[110:220, 20:120].mean()
                assert corner_mean > 245 if background == "white" else corner_mean < 5
                has_prompt = not minimal if command_line is None else command_line
                assert frame.locator("#bar").is_visible() is (not minimal)
                if minimal:
                    chrome_count = frame.evaluate("""() => {
                        const quads = emtkApp.sink._chrome_quads();
                        return quads === undefined || quads === null ? 0 : quads.size;
                    }""")
                    assert (chrome_count > 0) is has_prompt
                    # Menus stay suppressed after the DOM's double-click and
                    # right-click delivery orders, with no hidden UI grab.
                    frame.locator("#view").dblclick(position={"x": 30, "y": 250})
                    frame.locator("#view").click(button="right", position={"x": 30, "y": 250})
                    assert not frame.evaluate("() => emtkApp.gui.has_menu()")

                # The same viewport camera receives DOM drag/wheel gestures.
                box = frame.locator("#view").bounding_box()
                parent.mouse.move(box["x"] + 350, box["y"] + 280)
                parent.mouse.down()
                parent.mouse.move(box["x"] + 420, box["y"] + 330, steps=5)
                parent.mouse.up()
                parent.mouse.wheel(0, -120)
                parent.wait_for_timeout(250)
                moved = tmp_path / "moved.png"
                frame.locator("#view").screenshot(path=str(moved))
                moving_pixels = np.asarray(Image.open(moved).convert("RGB"))
                assert np.mean(np.abs(moving_pixels.astype(float) - pixels)) > 1

                # Real DOM click and Return/key path inside the iframe.
                frame.locator("#view").click(position={"x": 50, "y": 300})
                assert parent.evaluate("() => document.activeElement.tagName") == "IFRAME"
                assert frame.evaluate("() => document.activeElement.tagName") == "CANVAS"
                parent.keyboard.press("Enter")
                if not has_prompt:
                    assert "focused=0" in frame.evaluate("() => emtkApp.prompt_state()")
                    assert not errors, errors
                    return
                parent.keyboard.type("bg_color black", delay=5)
                parent.keyboard.press("Enter")
                parent.wait_for_timeout(750)
                after = tmp_path / "after.png"
                frame.locator("#view").screenshot(path=str(after))
                changed = np.asarray(Image.open(after).convert("RGB")).astype(float)
                assert changed[100:450, :500].mean() < pixels[100:450, :500].mean() - 50

                assert not frame.evaluate("() => globalThis.emtkError || ''")
                assert not errors, errors
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
