"""chimol imports no GUI toolkit, and its viewer is not a widget of one.

The import check runs in a fresh interpreter, so nothing earlier in the session
can decide it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]

#: Qt is the toolkit that must not come back.
_TOOLKITS = ("qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6")


def _run(script: str) -> subprocess.CompletedProcess:
    """Run *script* in a fresh interpreter with this checkout first on the path."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(_ROOT), env.get("PYTHONPATH", "")) if p
    )
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_the_engine_and_the_desktop_host_import_no_toolkit():
    """The viewer, the commands and the desktop host import no toolkit."""
    proc = _run(
        f"""
        import sys
        import chimol.core.viewer, chimol.commands, chimol.hosts.native.app  # noqa: F401
        from chimol.core.viewer import HeadlessViewer, Viewer
        assert HeadlessViewer is Viewer
        assert Viewer.uses_toolkit is False
        loaded = sorted(n for n in sys.modules if n.split(".")[0] in {_TOOLKITS!r})
        assert not loaded, loaded
        print("OK")
        """
    )
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-4000:])
    assert "OK" in proc.stdout


def test_a_viewer_with_no_renderer_factory_builds_scenes_into_the_sink():
    """``Viewer()`` alone is the scene-only sink: no window nobody hosts, no GPU."""
    from chimol.core.viewer import Viewer
    from chimol.viewport.headless import SceneSink

    viewer = Viewer()
    assert isinstance(viewer.renderer, SceneSink)
    assert viewer.view is None
